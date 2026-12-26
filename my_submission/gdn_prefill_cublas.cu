#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void sub_f16_kernel(
    const __half* __restrict__ u,
    const __half* __restrict__ ws,
    __half* __restrict__ vn,
    int total_h2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_h2) return;
    const __half2 u2 = reinterpret_cast<const __half2*>(u)[idx];
    const __half2 w2 = reinterpret_cast<const __half2*>(ws)[idx];
    reinterpret_cast<__half2*>(vn)[idx] = __hsub2(u2, w2);
}

__global__ void add_f16_kernel(
    const __half* __restrict__ qs,
    const __half* __restrict__ av,
    __half* __restrict__ o,
    int total_h2) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_h2) return;
    const __half2 q2 = reinterpret_cast<const __half2*>(qs)[idx];
    const __half2 a2 = reinterpret_cast<const __half2*>(av)[idx];
    reinterpret_cast<__half2*>(o)[idx] = __hadd2(q2, a2);
}

__global__ void update_state_and_cast_kernel(
    float* __restrict__ S,
    __half* __restrict__ S_f16,
    const __half* __restrict__ kv,
    const float* __restrict__ cd,
    int BH) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = BH * 16384; // 128 * 128
    if (idx >= total) return;
    const int bh = idx >> 14;
    float s_new = S[idx] * cd[bh] + __half2float(kv[idx]);
    S[idx] = s_new;
    S_f16[idx] = __float2half(s_new);
}

static cublasHandle_t get_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
        cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH);
    }
    return handle;
}

extern "C" int gdn_inter_chunk_cublas_launch(
    const void* qd_n,
    const void* kd_t_n,
    void* u_n,
    const void* w_n,
    const void* attn_n,
    const void* cd_n,
    void* o_n,
    void* S,
    void* S_f16,
    void* kv_buf,
    int n_chunks,
    int BH,
    void* stream) {
    cublasHandle_t handle = get_cublas_handle();
    cublasSetStream(handle, (cudaStream_t)stream);

    const float alpha = 1.0f;
    const float alpha_neg = -1.0f;
    const float beta = 0.0f;
    const float beta_one = 1.0f;
    const int chunk_elems_64_128 = BH * 64 * 128;
    const int s_elems            = BH * 128 * 128;

    cudaMemsetAsync(S, 0, (size_t)s_elems * sizeof(float), (cudaStream_t)stream);
    cudaMemsetAsync(S_f16, 0, (size_t)s_elems * sizeof(__half), (cudaStream_t)stream);

    const int blk = 256;
    const int grid_s = (s_elems + blk - 1) / blk;

    for (int i = 0; i < n_chunks; ++i) {
        const __half* w_i    = (const __half*)w_n + (size_t)i * chunk_elems_64_128;
        __half*       u_i    = (__half*)u_n + (size_t)i * chunk_elems_64_128;
        const __half* qd_i   = (const __half*)qd_n + (size_t)i * chunk_elems_64_128;
        const __half* kd_t_i = (const __half*)kd_t_n + (size_t)i * chunk_elems_64_128;
        const __half* attn_i = (const __half*)attn_n + (size_t)i * (size_t)BH * 64 * 64;
        const float*  cd_i   = (const float*)cd_n + (size_t)i * BH;
        __half*       o_i    = (__half*)o_n + (size_t)i * chunk_elems_64_128;

        // 1. vn = u - w @ S_f16, written in place over u_i
        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128,
            &alpha_neg, S_f16, CUDA_R_16F, 128, 128 * 128,
            w_i, CUDA_R_16F, 128, 64 * 128,
            &beta_one, u_i, CUDA_R_16F, 128, 64 * 128,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 2. o_i = qd @ S_f16
        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 128,
            &alpha, S_f16, CUDA_R_16F, 128, 128 * 128,
            qd_i, CUDA_R_16F, 128, 64 * 128,
            &beta, o_i, CUDA_R_16F, 128, 64 * 128,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 3. o_i += attn @ vn
        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, 128, 64, 64,
            &alpha, u_i, CUDA_R_16F, 128, 64 * 128,
            attn_i, CUDA_R_16F, 64, 64 * 64,
            &beta_one, o_i, CUDA_R_16F, 128, 64 * 128,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 4. kv = kd_t @ vn
        cublasGemmStridedBatchedEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, 128, 128, 64,
            &alpha, u_i, CUDA_R_16F, 128, 64 * 128,
            kd_t_i, CUDA_R_16F, 64, 128 * 64,
            &beta, (__half*)kv_buf, CUDA_R_16F, 128, 128 * 128,
            BH, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

        // 5. S = S * cd[i] + kv; S_f16 = (half)S
        update_state_and_cast_kernel<<<grid_s, blk, 0, (cudaStream_t)stream>>>(
            (float*)S, (__half*)S_f16, (const __half*)kv_buf, cd_i, BH);
    }
    return (int)cudaGetLastError();
}
