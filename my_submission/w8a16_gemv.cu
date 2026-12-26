#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// W8A16 GEMV for small batch decode (B <= 8):
// y[b, m] = scale[m] * sum_{k=0..K-1} x[b, k] * int8_weight[m, k]
// Grid: (ceil(M / 4), 1, 1), Block: 128 threads (4 warps, 1 warp per output row m).
// Each thread loads 16 int8 weights (int4 = 128-bit) per step -> 512 weights/step/warp.
template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_float(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float v) {
    return __float2half(v);
}

template <typename T, int B_MAX>
__global__ void w8a16_gemv_kernel(
    const T* __restrict__ x,          // [B, K]
    const int8_t* __restrict__ w_q,   // [M, K]
    const float* __restrict__ scale,  // [M]
    T* __restrict__ y,                // [B, M]
    int B, int M, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = blockIdx.x * 4 + warp_id;
    if (m >= M) return;

    const int8_t* w_row = w_q + (size_t)m * K;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    // K is a multiple of 512 (1024, 2048, 3584)
    for (int k = lane * 16; k < K; k += 512) {
        int4 w_raw = *reinterpret_cast<const int4*>(w_row + k);
        const int8_t* wb = reinterpret_cast<const int8_t*>(&w_raw);

        for (int b = 0; b < B; ++b) {
            const T* xb = x + (size_t)b * K + k;
            uint4 x0 = *reinterpret_cast<const uint4*>(xb);
            uint4 x1 = *reinterpret_cast<const uint4*>(xb + 8);
            const T* xp0 = reinterpret_cast<const T*>(&x0);
            const T* xp1 = reinterpret_cast<const T*>(&x1);

            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s += to_float<T>(xp0[i]) * (float)wb[i];
                s += to_float<T>(xp1[i]) * (float)wb[8 + i];
            }
            acc[b] += s;
        }
    }

    const float sc = scale[m];
    for (int b = 0; b < B; ++b) {
        float sum = acc[b];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            y[(size_t)b * M + m] = from_float<T>(sum * sc);
        }
    }
}

extern "C" int w8a16_gemv_bf16_launch(
    const void* x, const void* w_q, const void* scale, void* y,
    int B, int M, int K, void* stream) {
    dim3 block(128);
    dim3 grid((M + 3) / 4);
    if (B == 1) {
        w8a16_gemv_kernel<__nv_bfloat16, 1><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const int8_t*)w_q, (const float*)scale, (__nv_bfloat16*)y, B, M, K);
    } else {
        w8a16_gemv_kernel<__nv_bfloat16, 8><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const int8_t*)w_q, (const float*)scale, (__nv_bfloat16*)y, B, M, K);
    }
    return (int)cudaGetLastError();
}

extern "C" int w8a16_gemv_f16_launch(
    const void* x, const void* w_q, const void* scale, void* y,
    int B, int M, int K, void* stream) {
    dim3 block(128);
    dim3 grid((M + 3) / 4);
    if (B == 1) {
        w8a16_gemv_kernel<__half, 1><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __half*)x, (const int8_t*)w_q, (const float*)scale, (__half*)y, B, M, K);
    } else {
        w8a16_gemv_kernel<__half, 8><<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __half*)x, (const int8_t*)w_q, (const float*)scale, (__half*)y, B, M, K);
    }
    return (int)cudaGetLastError();
}
