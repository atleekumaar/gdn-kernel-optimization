#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Blocked inversion of (I + A) for N matrices of 64x64, A strictly lower triangular (fp32).
// Partitioned into 4x4 blocks of 16x16, 256 threads (8 warps):
//   Phase 1: invert the four 16x16 diagonal blocks (first 64 threads, one per column).
//   Phase 2: block forward substitution; each 64-thread group computes one 16x16 result
//            block with 4 consecutive output columns per thread (float4 shared loads).
__global__ void invert_tril_64_kernel(
    const float* __restrict__ A,
    __half* __restrict__ A_inv,
    int N) {
    const int cid = blockIdx.x;
    if (cid >= N) return;
    const int tid = threadIdx.x; // 0..255

    __shared__ float S_A[64][65];
    __shared__ float X[64][68];
    __shared__ float T[3][16][20];

    const float* A_c = A + (size_t)cid * 4096;
    #pragma unroll
    for (int v = tid; v < 1024; v += 256) {
        const float4 f = reinterpret_cast<const float4*>(A_c)[v];
        const int idx = v * 4;
        const int i = idx >> 6;
        const int j = idx & 63;
        S_A[i][j] = f.x;
        S_A[i][j + 1] = f.y;
        S_A[i][j + 2] = f.z;
        S_A[i][j + 3] = f.w;
    }
    const float4 zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int v = tid; v < 1024; v += 256) {
        const int r = v >> 4;
        const int c = (v & 15) * 4;
        *reinterpret_cast<float4*>(&X[r][c]) = zero4;
    }
    __syncthreads();

    // Phase 1: invert four diagonal 16x16 unit-lower blocks.
    if (tid < 64) {
        const int b = tid >> 4;
        const int j = tid & 15;
        const int base = b * 16;
        float col[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) col[i] = (i == j) ? 1.0f : 0.0f;
        for (int i = j + 1; i < 16; ++i) {
            float s = -S_A[base + i][base + j];
            for (int k = j + 1; k < i; ++k) {
                s -= S_A[base + i][base + k] * col[k];
            }
            col[i] = s;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) X[base + i][base + j] = col[i];
    }
    __syncthreads();

    // Phase 2: block forward substitution by diagonal offset.
    const int group = tid >> 6;   // 0..3
    const int lane = tid & 63;
    const int r = lane >> 2;      // 0..15
    const int cb = (lane & 3) * 4; // 0,4,8,12

    for (int d = 1; d <= 3; ++d) {
        const int npairs = 4 - d;
        const int jb = group;
        const int ib = group + d;
        if (group < npairs) {
            const int rbase = ib * 16;
            const int jbase = jb * 16;
            const int ar = rbase + r;
            float4 acc = zero4;
            for (int m = jb; m < ib; ++m) {
                const int mbase = m * 16;
                for (int k = 0; k < 16; ++k) {
                    const float a = S_A[ar][mbase + k];
                    const float4 xv = *reinterpret_cast<const float4*>(&X[mbase + k][jbase + cb]);
                    acc.x += a * xv.x;
                    acc.y += a * xv.y;
                    acc.z += a * xv.z;
                    acc.w += a * xv.w;
                }
            }
            *reinterpret_cast<float4*>(&T[group][r][cb]) = acc;
        }
        __syncthreads();
        if (group < npairs) {
            const int rbase = ib * 16;
            const int jbase = jb * 16;
            const int xr = rbase + r;
            float4 acc = zero4;
            for (int k = 0; k < 16; ++k) {
                const float x = X[xr][rbase + k];
                const float4 tv = *reinterpret_cast<const float4*>(&T[group][k][cb]);
                acc.x += x * tv.x;
                acc.y += x * tv.y;
                acc.z += x * tv.z;
                acc.w += x * tv.w;
            }
            acc.x = -acc.x; acc.y = -acc.y; acc.z = -acc.z; acc.w = -acc.w;
            *reinterpret_cast<float4*>(&X[xr][jbase + cb]) = acc;
        }
        __syncthreads();
    }

    __half* out_c = A_inv + (size_t)cid * 4096;
    #pragma unroll
    for (int v = tid; v < 1024; v += 256) {
        const int row = v >> 4;
        const int col = (v & 15) * 4;
        const float4 val = *reinterpret_cast<const float4*>(&X[row][col]);
        const __half2 h01 = __floats2half2_rn(val.x, val.y);
        const __half2 h23 = __floats2half2_rn(val.z, val.w);
        __half2* p = reinterpret_cast<__half2*>(out_c + row * 64 + col);
        p[0] = h01;
        p[1] = h23;
    }
}

extern "C" int invert_tril_64_launch(const void* A, void* A_inv, int N, void* stream) {
    dim3 block(256);
    dim3 grid(N);
    invert_tril_64_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const float*)A, (__half*)A_inv, N);
    return (int)cudaGetLastError();
}
