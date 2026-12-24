/*
  hipBLASLt GEMM wrapper with descriptor caching.
  Uses COMPUTE_32F + scaleType=R_32F for fp32 accumulation accuracy.
  Stream is passed per-call to avoid race conditions with lc0's multi-stream.
*/
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#ifdef USE_HIPBLASLT
#include <hipblaslt/hipblaslt.h>
#endif

#include <mutex>
#ifdef USE_HIPBLASLT
#include <unordered_map>
#endif

#include "hip_common.h"

namespace lczero {
namespace rocm_backend {

#ifdef USE_HIPBLASLT
class HipBlasLtContext {
 public:
  static HipBlasLtContext& Get() {
    static HipBlasLtContext instance;
    return instance;
  }

  // Non-batched GEMM. Returns false if hipBLASLt can't handle it (caller falls back).
  bool Gemm(hipStream_t stream, hipblasOperation_t transA,
            hipblasOperation_t transB, int m, int n, int k, const float* alpha,
            const void* A, hipDataType dtA, int lda,
            const void* B, hipDataType dtB, int ldb, const float* beta,
            void* C, hipDataType dtC, int ldc) {
    if (!initialized_) return false;
    std::lock_guard<std::mutex> exec_lock(exec_mu_);
    auto key = MakeKey(transA, transB, m, n, k, lda, ldb, ldc, dtA, 1, 0, 0, 0);
    auto* c = GetOrCreate(key, transA, transB, m, n, k, lda, ldb, ldc,
                          dtA, dtB, dtC, 1, 0, 0, 0);
    if (!c) return false;
    return hipblasLtMatmul(handle_, c->desc, alpha, A, c->lA, B, c->lB, beta,
                           C, c->lC, C, c->lC, &c->algo, workspace_,
                           workspace_size_, stream) == HIPBLAS_STATUS_SUCCESS;
  }

  // Strided batched GEMM.
  bool GemmStridedBatched(hipStream_t stream, hipblasOperation_t transA,
                          hipblasOperation_t transB, int m, int n, int k,
                          const float* alpha, const void* A, hipDataType dtA,
                          int lda, long long sA, const void* B, hipDataType dtB,
                          int ldb, long long sB, const float* beta, void* C,
                          hipDataType dtC, int ldc, long long sC, int batch) {
    if (!initialized_) return false;
    std::lock_guard<std::mutex> exec_lock(exec_mu_);
    auto key = MakeKey(transA, transB, m, n, k, lda, ldb, ldc, dtA, batch,
                       sA, sB, sC);
    auto* c = GetOrCreate(key, transA, transB, m, n, k, lda, ldb, ldc,
                          dtA, dtB, dtC, batch, sA, sB, sC);
    if (!c) return false;
    return hipblasLtMatmul(handle_, c->desc, alpha, A, c->lA, B, c->lB, beta,
                           C, c->lC, C, c->lC, &c->algo, workspace_,
                           workspace_size_, stream) == HIPBLAS_STATUS_SUCCESS;
  }

 private:
  struct Cached {
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatrixLayout_t lA, lB, lC;
    hipblasLtMatmulAlgo_t algo;
  };

  struct Key {
    int tA, tB, m, n, k, lda, ldb, ldc, dt, bc;
    long long sA, sB, sC;
    bool operator==(const Key& o) const {
      return tA==o.tA && tB==o.tB && m==o.m && n==o.n && k==o.k &&
             lda==o.lda && ldb==o.ldb && ldc==o.ldc && dt==o.dt &&
             bc==o.bc && sA==o.sA && sB==o.sB && sC==o.sC;
    }
  };

  struct KeyHash {
    size_t operator()(const Key& k) const {
      size_t h = 0;
      auto c = [&h](auto v) {
        h ^= std::hash<decltype(v)>{}(v) + 0x9e3779b9 + (h << 6) + (h >> 2);
      };
      c(k.tA); c(k.tB); c(k.m); c(k.n); c(k.k); c(k.lda); c(k.ldb);
      c(k.ldc); c(k.dt); c(k.bc); c(k.sA); c(k.sB); c(k.sC);
      return h;
    }
  };

  Key MakeKey(hipblasOperation_t tA, hipblasOperation_t tB, int m, int n,
              int k, int lda, int ldb, int ldc, hipDataType dt, int bc,
              long long sA, long long sB, long long sC) {
    return {(int)tA, (int)tB, m, n, k, lda, ldb, ldc, (int)dt, bc, sA, sB, sC};
  }

  Cached* GetOrCreate(const Key& key, hipblasOperation_t tA,
                      hipblasOperation_t tB, int m, int n, int k, int lda,
                      int ldb, int ldc, hipDataType dtA, hipDataType dtB,
                      hipDataType dtC, int bc, long long sA, long long sB,
                      long long sC) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = cache_.find(key);
    if (it != cache_.end()) return &it->second;

    Cached e;
    // COMPUTE_32F is required for deep NN inference on gfx1151.
    // COMPUTE_16F + HIP_R_32F is per-GEMM correct but errors compound
    // across 30+ sequential layers, producing garbage output.
    auto st = hipblasLtMatmulDescCreate(&e.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
    if (st != HIPBLAS_STATUS_SUCCESS) return nullptr;
    hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA));
    hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB));

    int rA = (tA == HIPBLAS_OP_N) ? m : k, cA = (tA == HIPBLAS_OP_N) ? k : m;
    int rB = (tB == HIPBLAS_OP_N) ? k : n, cB = (tB == HIPBLAS_OP_N) ? n : k;

    hipblasLtMatrixLayoutCreate(&e.lA, dtA, rA, cA, lda);
    hipblasLtMatrixLayoutCreate(&e.lB, dtB, rB, cB, ldb);
    hipblasLtMatrixLayoutCreate(&e.lC, dtC, m, n, ldc);

    if (bc > 1) {
      for (auto* lay : {&e.lA, &e.lB, &e.lC})
        hipblasLtMatrixLayoutSetAttribute(*lay, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
      hipblasLtMatrixLayoutSetAttribute(e.lA, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, sizeof(sA));
      hipblasLtMatrixLayoutSetAttribute(e.lB, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, sizeof(sB));
      hipblasLtMatrixLayoutSetAttribute(e.lC, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, sizeof(sC));
    }

    hipblasLtMatmulPreference_t pref;
    hipblasLtMatmulPreferenceCreate(&pref);
    size_t ws = workspace_size_;
    hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));

    hipblasLtMatmulHeuristicResult_t res;
    int cnt = 0;
    st = hipblasLtMatmulAlgoGetHeuristic(handle_, e.desc, e.lA, e.lB, e.lC, e.lC, pref, 1, &res, &cnt);
    hipblasLtMatmulPreferenceDestroy(pref);

    if (st != HIPBLAS_STATUS_SUCCESS || cnt == 0) {
      hipblasLtMatrixLayoutDestroy(e.lA);
      hipblasLtMatrixLayoutDestroy(e.lB);
      hipblasLtMatrixLayoutDestroy(e.lC);
      hipblasLtMatmulDescDestroy(e.desc);
      return nullptr;
    }
    e.algo = res.algo;
    auto [ins, _] = cache_.emplace(key, e);
    return &ins->second;
  }

  HipBlasLtContext() {
    if (hipblasLtCreate(&handle_) != HIPBLAS_STATUS_SUCCESS) {
      initialized_ = false;
      return;
    }
    workspace_size_ = 128 * 1024 * 1024;
    if (hipMalloc(&workspace_, workspace_size_) != hipSuccess) {
      workspace_ = nullptr;
      workspace_size_ = 0;
    }
    initialized_ = true;
  }

  ~HipBlasLtContext() {
    for (auto& [k, e] : cache_) {
      hipblasLtMatrixLayoutDestroy(e.lA);
      hipblasLtMatrixLayoutDestroy(e.lB);
      hipblasLtMatrixLayoutDestroy(e.lC);
      hipblasLtMatmulDescDestroy(e.desc);
    }
    if (workspace_) hipFree(workspace_);
    if (initialized_) hipblasLtDestroy(handle_);
  }

  hipblasLtHandle_t handle_;
  void* workspace_ = nullptr;
  size_t workspace_size_;
  bool initialized_ = false;
  std::mutex mu_;
  std::mutex exec_mu_;
  std::unordered_map<Key, Cached, KeyHash> cache_;
};
#else
class HipBlasLtContext {
 public:
  static HipBlasLtContext& Get() {
    static HipBlasLtContext instance;
    return instance;
  }

  bool Gemm(hipStream_t, hipblasOperation_t, hipblasOperation_t, int, int, int,
            const float*, const void*, hipDataType, int, const void*,
            hipDataType, int, const float*, void*, hipDataType, int) {
    return false;
  }

  bool GemmStridedBatched(hipStream_t, hipblasOperation_t, hipblasOperation_t,
                          int, int, int, const float*, const void*, hipDataType,
                          int, long long, const void*, hipDataType, int,
                          long long, const float*, void*, hipDataType, int,
                          long long, int) {
    return false;
  }
};
#endif

}  // namespace rocm_backend
}  // namespace lczero
