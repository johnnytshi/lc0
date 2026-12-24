// Full WMMA GEMM — fast + medium (N-clamped) + safe
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

// FAST TN: M%32==0, N%32==0, K%16==0
static __global__ __launch_bounds__(128, 2)
void wmma_tn_fast(const half*A,const half*B,half*C,int M,int N,int K,int lda,int ldb,int ldc,float alpha,long long sA,long long sB,long long sC){
    const half*Ab=A+blockIdx.z*sA,*Bb=B+blockIdx.z*sB; half*Cb=C+blockIdx.z*sC;
    int bm=blockIdx.x*32,bn=blockIdx.y*32,w=threadIdx.x/32,l=threadIdx.x%32,l16=l%16;
    int tm=bm+(w/2)*16,tn=bn+(w%2)*16;
    float8 acc={};
    const half*Ap=Ab+(tm+l16)*lda,*Bp=Bb+(tn+l16)*ldb;
    for(int kk=0;kk+64<=K;kk+=64){half16 a0,b0,a1,b1,a2,b2,a3,b3;
        #pragma unroll
        for(int e=0;e<16;e++){a0[e]=(_Float16)Ap[kk+e];b0[e]=(_Float16)Bp[kk+e];a1[e]=(_Float16)Ap[kk+16+e];b1[e]=(_Float16)Bp[kk+16+e];a2[e]=(_Float16)Ap[kk+32+e];b2[e]=(_Float16)Bp[kk+32+e];a3[e]=(_Float16)Ap[kk+48+e];b3[e]=(_Float16)Bp[kk+48+e];}
        acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2,b2,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3,b3,acc);}
    for(int kk=((K/64)*64);kk+16<=K;kk+=16){half16 af,bf;for(int e=0;e<16;e++){af[e]=(_Float16)Ap[kk+e];bf[e]=(_Float16)Bp[kk+e];}acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af,bf,acc);}
    for(int i=0;i<8;i++)acc[i]*=alpha;
    for(int e=0;e<8;e++){int r=e*2+(l/16);Cb[(tn+l16)*ldc+tm+r]=__float2half(acc[e]);}
}

// MEDIUM TN: M%32==0, K%16==0, N anything — clamp B load, mask output
static __global__ __launch_bounds__(128, 2)
void wmma_tn_med(const half*A,const half*B,half*C,int M,int N,int K,int lda,int ldb,int ldc,float alpha,long long sA,long long sB,long long sC){
    const half*Ab=A+blockIdx.z*sA,*Bb=B+blockIdx.z*sB; half*Cb=C+blockIdx.z*sC;
    int bm=blockIdx.x*32,bn=blockIdx.y*32,w=threadIdx.x/32,l=threadIdx.x%32,l16=l%16;
    int tm=bm+(w/2)*16,tn=bn+(w%2)*16;
    if(tm>=M||tn>=N)return;
    float8 acc={};
    const half*Ap=Ab+(tm+l16)*lda;
    int nc=tn+l16; if(nc>=N) nc=N-1;  // clamp B read to valid range
    const half*Bp=Bb+nc*ldb;
    for(int kk=0;kk+64<=K;kk+=64){half16 a0,b0,a1,b1,a2,b2,a3,b3;
        #pragma unroll
        for(int e=0;e<16;e++){a0[e]=(_Float16)Ap[kk+e];b0[e]=(_Float16)Bp[kk+e];a1[e]=(_Float16)Ap[kk+16+e];b1[e]=(_Float16)Bp[kk+16+e];a2[e]=(_Float16)Ap[kk+32+e];b2[e]=(_Float16)Bp[kk+32+e];a3[e]=(_Float16)Ap[kk+48+e];b3[e]=(_Float16)Bp[kk+48+e];}
        acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2,b2,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3,b3,acc);}
    for(int kk=((K/64)*64);kk+16<=K;kk+=16){half16 af,bf;for(int e=0;e<16;e++){af[e]=(_Float16)Ap[kk+e];bf[e]=(_Float16)Bp[kk+e];}acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af,bf,acc);}
    for(int i=0;i<8;i++)acc[i]*=alpha;
    for(int e=0;e<8;e++){int r=e*2+(l/16),gm=tm+r,gn=tn+l16;if(gn<N)Cb[gn*ldc+gm]=__float2half(acc[e]);}
}

// SAFE TN: anything
static __global__ __launch_bounds__(128, 2)
void wmma_tn_safe(const half*A,const half*B,half*C,int M,int N,int K,int lda,int ldb,int ldc,float alpha,long long sA,long long sB,long long sC){
    const half*Ab=A+blockIdx.z*sA,*Bb=B+blockIdx.z*sB; half*Cb=C+blockIdx.z*sC;
    int bm=blockIdx.x*32,bn=blockIdx.y*32,w=threadIdx.x/32,l=threadIdx.x%32,l16=l%16;
    int tm=bm+(w/2)*16,tn=bn+(w%2)*16;
    if(tm>=M||tn>=N)return;
    float8 acc={};
    int mi=min(tm+l16,M-1),ni=min(tn+l16,N-1);
    const half*Ap=Ab+mi*lda,*Bp=Bb+ni*ldb;
    for(int kk=0;kk<K;kk+=16){half16 af,bf;for(int e=0;e<16;e++){af[e]=(kk+e<K)?(_Float16)Ap[kk+e]:(_Float16)0;bf[e]=(kk+e<K)?(_Float16)Bp[kk+e]:(_Float16)0;}acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af,bf,acc);}
    for(int i=0;i<8;i++)acc[i]*=alpha;
    for(int e=0;e<8;e++){int r=e*2+(l/16),gm=tm+r,gn=tn+l16;if(gm<M&&gn<N)Cb[gn*ldc+gm]=__float2half(acc[e]);}
}

// NN variant (output bounds checked)
static __global__ __launch_bounds__(128, 2)
void wmma_nn(const half*A,const half*B,half*C,int M,int N,int K,int lda,int ldb,int ldc,float alpha,long long sA,long long sB,long long sC){
    const half*Ab=A+blockIdx.z*sA,*Bb=B+blockIdx.z*sB; half*Cb=C+blockIdx.z*sC;
    int bm=blockIdx.x*32,bn=blockIdx.y*32,w=threadIdx.x/32,l=threadIdx.x%32,l16=l%16;
    int tm=bm+(w/2)*16,tn=bn+(w%2)*16;
    if(tm>=M||tn>=N)return;
    float8 acc={};
    int mi=min(tm+l16,M-1),ni=min(tn+l16,N-1);
    for(int kk=0;kk+64<=K;kk+=64){half16 a0,b0,a1,b1,a2,b2,a3,b3;
        for(int e=0;e<16;e++){a0[e]=(_Float16)Ab[(kk+e)*lda+mi];b0[e]=(_Float16)Bb[ni*ldb+kk+e];a1[e]=(_Float16)Ab[(kk+16+e)*lda+mi];b1[e]=(_Float16)Bb[ni*ldb+kk+16+e];a2[e]=(_Float16)Ab[(kk+32+e)*lda+mi];b2[e]=(_Float16)Bb[ni*ldb+kk+32+e];a3[e]=(_Float16)Ab[(kk+48+e)*lda+mi];b3[e]=(_Float16)Bb[ni*ldb+kk+48+e];}
        acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2,b2,acc);acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3,b3,acc);}
    for(int kk=((K/64)*64);kk+16<=K;kk+=16){half16 af,bf;for(int e=0;e<16;e++){af[e]=(_Float16)Ab[(kk+e)*lda+mi];bf[e]=(_Float16)Bb[ni*ldb+kk+e];}acc=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af,bf,acc);}
    for(int i=0;i<8;i++)acc[i]*=alpha;
    for(int e=0;e<8;e++){int r=e*2+(l/16),gm=tm+r,gn=tn+l16;if(gm<M&&gn<N)Cb[gn*ldc+gm]=__float2half(acc[e]);}
}

namespace lczero { namespace rocm_backend {

bool wmmaGemmBatched(hipblasOperation_t transA, hipblasOperation_t transB,
    int m,int n,int k,float alpha,const half*A,int lda,long long sA,const half*B,int ldb,long long sB,
    float beta,half*C,int ldc,long long sC,int bc,hipStream_t stream) {
    if(beta!=0.0f||transB!=HIPBLAS_OP_N)return false;
    dim3 grid((m+31)/32,(n+31)/32,bc),block(128);
    if(transA==HIPBLAS_OP_T){
        if(m%32==0&&n%32==0&&k%16==0) wmma_tn_fast<<<grid,block,0,stream>>>(A,B,C,m,n,k,lda,ldb,ldc,alpha,sA,sB,sC);
        else if(m%32==0&&k%16==0)      wmma_tn_med<<<grid,block,0,stream>>>(A,B,C,m,n,k,lda,ldb,ldc,alpha,sA,sB,sC);
        else                            wmma_tn_safe<<<grid,block,0,stream>>>(A,B,C,m,n,k,lda,ldb,ldc,alpha,sA,sB,sC);
        return true;
    } else if(transA==HIPBLAS_OP_N){
        wmma_nn<<<grid,block,0,stream>>>(A,B,C,m,n,k,lda,ldb,ldc,alpha,sA,sB,sC);
        return true;
    }
    return false;
}

bool wmmaGemm(hipblasOperation_t transA,hipblasOperation_t transB,int m,int n,int k,float alpha,
    const half*A,int lda,const half*B,int ldb,float beta,half*C,int ldc,hipStream_t stream){
    return (beta==0.0f) ? wmmaGemmBatched(transA,transB,m,n,k,alpha,A,lda,0,B,ldb,0,0.0f,C,ldc,0,1,stream) : false;
}

}}
