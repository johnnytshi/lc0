/*
  WMMA-accelerated Fused Multi-Head Attention for HIP/ROCm.
  Uses __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 via rocWMMA.
  fp32 accumulation throughout — softmax in fp32 shared memory.
*/

#include "hip_common.h"
#include <hip/hip_fp16.h>
#include <rocwmma/rocwmma.hpp>

namespace lczero {
namespace rocm_backend {

using namespace rocwmma;

using FragA      = fragment<matrix_a, 16, 16, 16, half, row_major>;
using FragB_Col  = fragment<matrix_b, 16, 16, 16, half, col_major>;  // For K in Q*K^T
using FragB_Row  = fragment<matrix_b, 16, 16, 16, half, row_major>;  // For V in attn*V
using FragAcc    = fragment<accumulator, 16, 16, 16, float>;

template <int DEPTH, bool HAS_BIAS>
__global__ __launch_bounds__(128)
void fusedMHA_wmma_kernel(half* __restrict__ output,
                          const half* __restrict__ Q,
                          const half* __restrict__ K,
                          const half* __restrict__ V,
                          const half* __restrict__ bias,
                          int batch_size, int num_heads,
                          float scale) {
  constexpr int SEQ = 64;
  constexpr int TILE = 16;
  constexpr int TILES_N = SEQ / TILE;        // 4
  constexpr int TILES_K_QK = DEPTH / TILE;   // 2 for depth=32
  constexpr int TILES_K_AV = SEQ / TILE;     // 4
  constexpr int TILES_N_V = DEPTH / TILE;    // 2 for depth=32

  const int d_model = DEPTH * num_heads;
  const int head = blockIdx.x % num_heads;
  const int batch = blockIdx.x / num_heads;
  const int warp_id = threadIdx.x / 32;
  const int base = batch * SEQ * d_model + head * DEPTH;

  // Shared memory: fp32 for softmax precision, fp16 for WMMA input
  // Layout: [0..16KB] fp32 attention scores, [16KB..24KB] fp16 attention for WMMA
  extern __shared__ char smem_raw[];
  float* attn_f32 = (float*)smem_raw;                    // [64][64] = 16KB
  half*  attn_f16 = (half*)(smem_raw + SEQ * SEQ * 4);   // [64][64] = 8KB

  // Step 1: Q*K^T using WMMA (fp16 in, fp32 accumulator)
  {
    int tm = warp_id;
    for (int tn = 0; tn < TILES_N; tn++) {
      FragAcc acc;
      fill_fragment(acc, 0.0f);

      for (int tk = 0; tk < TILES_K_QK; tk++) {
        FragA frag_q;
        FragB_Col frag_k;  // col_major: transposes K for Q*K^T
        load_matrix_sync(frag_q, Q + base + tm * TILE * d_model + tk * TILE, d_model);
        load_matrix_sync(frag_k, K + base + tn * TILE * d_model + tk * TILE, d_model);
        mma_sync(acc, frag_q, frag_k, acc);
      }

      // Scale accumulator
      for (int i = 0; i < acc.num_elements; i++)
        acc.x[i] *= scale;

      // Add bias if needed
      if (HAS_BIAS) {
        fragment<accumulator, 16, 16, 16, half, row_major> bias_h;
        const half* bias_ptr = bias + (batch * num_heads + head) * SEQ * SEQ +
                               tm * TILE * SEQ + tn * TILE;
        load_matrix_sync(bias_h, bias_ptr, SEQ);
        for (int i = 0; i < acc.num_elements; i++)
          acc.x[i] += __half2float(bias_h.x[i]);
      }

      // Store as fp32 to shared memory (NO fp16 truncation)
      // Need explicit layout for fp32 accumulator store
      store_matrix_sync(attn_f32 + tm * TILE * SEQ + tn * TILE, acc, SEQ,
                        layout_t::mem_row_major);
    }
  }
  __syncthreads();

  // Step 2: Softmax in fp32, then convert to fp16 for WMMA step 3
  if (threadIdx.x < SEQ) {
    int q = threadIdx.x;
    float max_val = -1e30f;
    for (int k = 0; k < SEQ; k++) {
      float v = attn_f32[q * SEQ + k];
      if (v > max_val) max_val = v;
    }
    float sum = 0.0f;
    for (int k = 0; k < SEQ; k++) {
      float v = __expf(attn_f32[q * SEQ + k] - max_val);
      attn_f32[q * SEQ + k] = v;
      sum += v;
    }
    float inv = 1.0f / sum;
    for (int k = 0; k < SEQ; k++) {
      float v = attn_f32[q * SEQ + k] * inv;
      attn_f16[q * SEQ + k] = __float2half(v);  // convert to fp16 for WMMA
    }
  }
  __syncthreads();

  // Step 3: attn * V using WMMA (attention weights fp16 from shared, V fp16 from global)
  {
    int tm = warp_id;
    for (int tn = 0; tn < TILES_N_V; tn++) {
      FragAcc acc;
      fill_fragment(acc, 0.0f);

      for (int tk = 0; tk < TILES_K_AV; tk++) {
        FragA frag_attn;
        FragB_Row frag_v;  // row_major: V is [key_pos, depth] in row-major
        load_matrix_sync(frag_attn, attn_f16 + tm * TILE * SEQ + tk * TILE, SEQ);
        load_matrix_sync(frag_v, V + base + tk * TILE * d_model + tn * TILE, d_model);
        mma_sync(acc, frag_attn, frag_v, acc);
      }

      // Store output as fp16
      fragment<accumulator, 16, 16, 16, half, row_major> out_h;
      for (int i = 0; i < acc.num_elements; i++)
        out_h.x[i] = __float2half(acc.x[i]);
      store_matrix_sync(output + base + tm * TILE * d_model + tn * TILE, out_h, d_model);
    }
  }
}

void fusedMHA(void* output, void* mha_q, void* mha_k, void* mha_v, void* skip,
              int batch_size, int num_heads, int depth, hipStream_t stream) {
  // Shared memory: 16KB fp32 attn scores + 8KB fp16 attn for WMMA = 24KB
  int smem = 64 * 64 * sizeof(float) + 64 * 64 * sizeof(half);
  float scale = 1.0f / sqrtf((float)depth);

  auto go = [&](auto fn) {
    if (smem > 48 * 1024)
      hipFuncSetAttribute((const void*)fn,
                          hipFuncAttributeMaxDynamicSharedMemorySize, smem);
    fn<<<batch_size * num_heads, 128, smem, stream>>>(
        (half*)output, (const half*)mha_q, (const half*)mha_k,
        (const half*)mha_v, (const half*)skip, batch_size, num_heads, scale);
    ReportHIPErrors(hipGetLastError());
  };

  #define CASE(D) case D: skip ? go(fusedMHA_wmma_kernel<D,true>) : go(fusedMHA_wmma_kernel<D,false>); break
  switch (depth) {
    CASE(16); CASE(32); CASE(48); CASE(64);
    default: break;
  }
  #undef CASE
}

}  // namespace rocm_backend
}  // namespace lczero
