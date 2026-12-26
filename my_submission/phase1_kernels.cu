#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ============================================================================
// 1. gated_rmsnorm (D = 128): half-warp (16 threads) per row, 8 elements/thread
//    using 128-bit (uint4) vectorized loads/stores.
// ============================================================================
__global__ void gated_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_rows,
    float eps) {
    const int hw_id = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (hw_id >= n_rows) return;

    const int lane16 = threadIdx.x & 15;
    const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const size_t offset = (size_t)hw_id * 128 + (size_t)lane16 * 8;

    const uint4 xv_raw = *reinterpret_cast<const uint4*>(x + offset);
    const uint4 zv_raw = *reinterpret_cast<const uint4*>(z + offset);
    const float4 w0 = *reinterpret_cast<const float4*>(w + lane16 * 8);
    const float4 w1 = *reinterpret_cast<const float4*>(w + lane16 * 8 + 4);

    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv_raw);
    const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&zv_raw);

    float xf[8], zf[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 a = __bfloat1622float2(x2[i]);
        float2 b = __bfloat1622float2(z2[i]);
        xf[2 * i]     = a.x;
        xf[2 * i + 1] = a.y;
        zf[2 * i]     = b.x;
        zf[2 * i + 1] = b.y;
        ss += a.x * a.x + a.y * a.y;
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(mask, ss, off);
    }
    const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint4 out_raw;
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float z0 = zf[2 * i];
        float z1 = zf[2 * i + 1];
        float s0 = z0 / (1.0f + __expf(-z0));
        float s1 = z1 / (1.0f + __expf(-z1));
        float o0 = wf[2 * i]     * xf[2 * i]     * r * s0;
        float o1 = wf[2 * i + 1] * xf[2 * i + 1] * r * s1;
        y2[i] = __floats2bfloat162_rn(o0, o1);
    }

    *reinterpret_cast<uint4*>(y + offset) = out_raw;
}

// ============================================================================
// 2. conv1d_decode (K = 4): 1 thread per channel, 64-bit load/store on state
// ============================================================================
__global__ void conv1d_decode_k4_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int B,
    int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const size_t bc = (size_t)b * C + c;
    const size_t st_off = bc * 4;

    uint2 st_raw = *reinterpret_cast<const uint2*>(conv_state + st_off);
    uint2 w_raw  = *reinterpret_cast<const uint2*>(weight + (size_t)c * 4);
    __nv_bfloat16 x_new = x[bc];

    __nv_bfloat16* st_bf = reinterpret_cast<__nv_bfloat16*>(&st_raw);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_raw);

    // Shift left by 1 and append x_new (exact bf16 copy)
    st_bf[0] = st_bf[1];
    st_bf[1] = st_bf[2];
    st_bf[2] = st_bf[3];
    st_bf[3] = x_new;
    *reinterpret_cast<uint2*>(conv_state + st_off) = st_raw;

    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&st_raw);
    float2 sf0 = __bfloat1622float2(s2[0]);
    float2 sf1 = __bfloat1622float2(s2[1]);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);

    float acc = sf0.x * wf0.x + sf0.y * wf0.y + sf1.x * wf1.x + sf1.y * wf1.y;
    float out = acc / (1.0f + __expf(-acc));
    y[bc] = __float2bfloat16(out);
}

// ============================================================================
// 3. conv1d_prefill (K = 4):
//    Main kernel: 128 threads/block, 8 channels/thread -> 1024 channels/block?
//    Wait: C = 6144 -> 128 threads * 4 channels/thread = 512 channels/block (12 blocks in C)
//    OR 64 threads * 4 channels/thread = 256 channels/block (24 blocks in C)
//    OR 128 threads * 1 channel/thread? Let's use 128 threads * 4 channels/thread = 512 channels/block?
//    No, 32 threads * 8 channels/thread = 256 channels/block -> 24 blocks in C.
//    With T_CHUNK = 64, B=1, T=4096 -> 24 * 64 = 1536 blocks (38x T4's 40 SMs!).
//    And 128-bit (uint4) loads/stores for 8 channels per thread!
// ============================================================================
__global__ void conv1d_prefill_k4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    int B,
    int T,
    int C,
    int t_chunk) {
    // 64 threads/block * 8 channels/thread = 512? No: 32 threads/block * 8 channels/thread = 256 channels/block
    const int c_base = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int t0 = blockIdx.y * t_chunk;
    const int b = blockIdx.z;
    if (c_base >= C || t0 >= T || b >= B) return;

    const int t1 = min(t0 + t_chunk, T);
    const size_t batch_stride = (size_t)T * C;
    const __nv_bfloat16* xb = x + (size_t)b * batch_stride + c_base;
    __nv_bfloat16* yb = y + (size_t)b * batch_stride + c_base;

    // Load weights for 8 channels (each channel has K=4 bf16 weights)
    float w0[8], w1[8], w2[8], w3[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint2 wr = *reinterpret_cast<const uint2*>(weight + (size_t)(c_base + i) * 4);
        const __nv_bfloat162* w2p = reinterpret_cast<const __nv_bfloat162*>(&wr);
        float2 f0 = __bfloat1622float2(w2p[0]);
        float2 f1 = __bfloat1622float2(w2p[1]);
        w0[i] = f0.x; w1[i] = f0.y; w2[i] = f1.x; w3[i] = f1.y;
    }

    // Sliding window registers for 8 channels (s1, s2, s3 hold t-3, t-2, t-1)
    float s1[8], s2[8], s3[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s1[i] = 0.0f; s2[i] = 0.0f; s3[i] = 0.0f;
    }

    auto load8 = [&](int t_idx, float dst[8]) {
        if (t_idx >= 0) {
            uint4 raw = *reinterpret_cast<const uint4*>(xb + (size_t)t_idx * C);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(p[i]);
                dst[2 * i] = f.x;
                dst[2 * i + 1] = f.y;
            }
        }
    };

    load8(t0 - 3, s1);
    load8(t0 - 2, s2);
    load8(t0 - 1, s3);

    for (int t = t0; t < t1; ++t) {
        float cur[8];
        uint4 raw = *reinterpret_cast<const uint4*>(xb + (size_t)t * C);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(p[i]);
            cur[2 * i]     = f.x;
            cur[2 * i + 1] = f.y;
        }

        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int i0 = 2 * i, i1 = 2 * i + 1;
            float a0 = w0[i0] * s1[i0] + w1[i0] * s2[i0] + w2[i0] * s3[i0] + w3[i0] * cur[i0];
            float a1 = w0[i1] * s1[i1] + w1[i1] * s2[i1] + w2[i1] * s3[i1] + w3[i1] * cur[i1];
            float y0 = a0 / (1.0f + __expf(-a0));
            float y1 = a1 / (1.0f + __expf(-a1));
            o2[i] = __floats2bfloat162_rn(y0, y1);
            s1[i0] = s2[i0]; s2[i0] = s3[i0]; s3[i0] = cur[i0];
            s1[i1] = s2[i1]; s2[i1] = s3[i1]; s3[i1] = cur[i1];
        }
        *reinterpret_cast<uint4*>(yb + (size_t)t * C) = out_raw;
    }
}

__global__ void conv1d_prefill_state_k4_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ conv_state,
    int B,
    int T,
    int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= C || b >= B) return;

    const size_t batch_stride = (size_t)T * C;
    const __nv_bfloat16* xb = x + (size_t)b * batch_stride + c;
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);

    uint2 st_raw;
    __nv_bfloat16* st = reinterpret_cast<__nv_bfloat16*>(&st_raw);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int t = T - 4 + j;
        st[j] = (t >= 0) ? xb[(size_t)t * C] : zero;
    }
    *reinterpret_cast<uint2*>(conv_state + ((size_t)b * C + c) * 4) = st_raw;
}

// ============================================================================
// C launchers
// ============================================================================
extern "C" int gated_rmsnorm_launch(
    const void* x, const void* z, const void* w, void* y,
    int n_rows, float eps, void* stream) {
    const int rows_per_block = 16; // 16 * 16 = 256 threads/block
    dim3 block(256);
    dim3 grid((n_rows + rows_per_block - 1) / rows_per_block);
    gated_rmsnorm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)z, (const float*)w,
        (__nv_bfloat16*)y, n_rows, eps);
    return (int)cudaGetLastError();
}

extern "C" int conv1d_decode_k4_launch(
    const void* x, void* conv_state, const void* weight, void* y,
    int B, int C, void* stream) {
    dim3 block(64);
    dim3 grid((C + 63) / 64, B);
    conv1d_decode_k4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (__nv_bfloat16*)conv_state,
        (const __nv_bfloat16*)weight, (__nv_bfloat16*)y, B, C);
    return (int)cudaGetLastError();
}

extern "C" int conv1d_prefill_k4_launch(
    const void* x, const void* weight, void* y, void* conv_state,
    int B, int T, int C, void* stream) {
    const int t_chunk = (T >= 1024) ? 64 : ((T >= 128) ? 32 : T);
    // 32 threads * 8 channels/thread = 256 channels/block
    dim3 block(32);
    dim3 grid((C + 255) / 256, (T + t_chunk - 1) / t_chunk, B);
    conv1d_prefill_k4_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)weight,
        (__nv_bfloat16*)y, B, T, C, t_chunk);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 sblock(128);
    dim3 sgrid((C + 127) / 128, B);
    conv1d_prefill_state_k4_kernel<<<sgrid, sblock, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (__nv_bfloat16*)conv_state, B, T, C);
    return (int)cudaGetLastError();
}
