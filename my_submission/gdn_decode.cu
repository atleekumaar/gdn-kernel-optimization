#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Single-pass fused gdn_decode kernel (H = 16, D = 128, C = 6144).
// Grid: (4, H, B) -> 4 blocks per (b, h), each block handles 32 columns of V (v0..v0+31).
// Block: 128 threads (4 warps of 32 threads).
// Each thread holds 32 fp32 state elements in registers (s_reg[32]), reading and writing
// state[b, h, k, v] from HBM exactly once with 128-byte coalesced transactions.
__global__ void gdn_decode_kernel(
    const __nv_bfloat16* __restrict__ qkv,     // [B, 3*H*128]
    const __nv_bfloat16* __restrict__ a,       // [B, H]
    const __nv_bfloat16* __restrict__ b_in,    // [B, H]
    const float* __restrict__ A_log,           // [H]
    const float* __restrict__ dt_bias,         // [H]
    float* __restrict__ state,                 // [B, H, 128, 128]
    __nv_bfloat16* __restrict__ out,           // [B, H, 128]
    int B,
    int H) {
    const int v0 = blockIdx.x * 32;            // 0, 32, 64, 96
    const int h  = blockIdx.y;
    const int b  = blockIdx.z;
    const int tx = threadIdx.x;                // 0..127
    const int warp_id = tx >> 5;               // 0..3
    const int lane    = tx & 31;               // 0..31
    const int v_col   = v0 + lane;

    __shared__ float q_hat[128];
    __shared__ float k_hat[128];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ float q_red[4];
    __shared__ float k_red[4];
    __shared__ float kv_smem[4][32];
    __shared__ float o_smem[4][32];

    const int C = 3 * H * 128;
    const __nv_bfloat16* qkv_b = qkv + (size_t)b * C;
    const __nv_bfloat16* q_ptr = qkv_b + h * 128;
    const __nv_bfloat16* k_ptr = qkv_b + H * 128 + h * 128;
    const __nv_bfloat16* v_ptr = qkv_b + 2 * H * 128 + h * 128;

    // 1. Load q_raw[tx], k_raw[tx] and compute L2 norms across 128 threads
    float q_val = __bfloat162float(q_ptr[tx]);
    float k_val = __bfloat162float(k_ptr[tx]);

    float q2 = q_val * q_val;
    float k2 = k_val * k_val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, off);
        k2 += __shfl_xor_sync(0xffffffffu, k2, off);
    }
    if (lane == 0) {
        q_red[warp_id] = q2;
        k_red[warp_id] = k2;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sq = (lane < 4) ? q_red[lane] : 0.0f;
        float sk = (lane < 4) ? k_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
            sk += __shfl_xor_sync(0xffffffffu, sk, off);
        }
        if (lane == 0) {
            s_q_inv = rsqrtf(sq + 1e-6f) * 0.08838834764831844f;
            s_k_inv = rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();

    q_hat[tx] = q_val * s_q_inv;
    k_hat[tx] = k_val * s_k_inv;

    if (tx == 0) {
        float a_val = __bfloat162float(a[b * H + h]) + dt_bias[h];
        float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float g = -expf(A_log[h]) * sp;
        s_decay = expf(g);
        float b_val = __bfloat162float(b_in[b * H + h]);
        s_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();

    const float decay = s_decay;
    const float beta  = s_beta;
    float* S_base = state + (((size_t)b * H + h) * 128) * 128 + v_col;

    // 2. Single HBM read of S[k, v_col] into registers + decay + kv dot product
    float s_reg[32];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int k_idx = warp_id + i * 4;
        float s_val = S_base[k_idx * 128] * decay;
        s_reg[i] = s_val;
        kv_part += s_val * k_hat[k_idx];
    }
    kv_smem[warp_id][lane] = kv_part;
    __syncthreads();

    // 3. Compute delta[v_col]
    float kv_total = kv_smem[0][lane] + kv_smem[1][lane] + kv_smem[2][lane] + kv_smem[3][lane];
    float v_val = __bfloat162float(v_ptr[v_col]);
    float delta_v = (v_val - kv_total) * beta;

    // 4. Update S in registers, write back to HBM once, and accumulate o_part
    float o_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int k_idx = warp_id + i * 4;
        float s_new = s_reg[i] + k_hat[k_idx] * delta_v;
        S_base[k_idx * 128] = s_new;
        o_part += s_new * q_hat[k_idx];
    }
    o_smem[warp_id][lane] = o_part;
    __syncthreads();

    if (warp_id == 0) {
        float o_total = o_smem[0][lane] + o_smem[1][lane] + o_smem[2][lane] + o_smem[3][lane];
        out[((size_t)b * H + h) * 128 + v_col] = __float2bfloat16(o_total);
    }
}

// V_TILE = 16 variant: 8 blocks per (b, h) -> 128 blocks for B=1, H=16.
// Block: 128 threads. Each warp's low/high 16 lanes split K (8 K partitions total)
// and lane&15 selects the V column; each thread holds 16 fp32 state elements.
__global__ void gdn_decode_kernel_v16(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    __nv_bfloat16* __restrict__ out,
    int B,
    int H) {
    const int v0 = blockIdx.x * 16;
    const int h  = blockIdx.y;
    const int b  = blockIdx.z;
    const int tx = threadIdx.x;
    const int warp_id = tx >> 5;
    const int lane = tx & 31;
    const int v_lane = lane & 15;
    const int k_part = warp_id * 2 + (lane >> 4); // 0..7
    const int v_col = v0 + v_lane;

    __shared__ float q_hat[128];
    __shared__ float k_hat[128];
    __shared__ float s_decay;
    __shared__ float s_beta;
    __shared__ float s_q_inv;
    __shared__ float s_k_inv;
    __shared__ float q_red[4];
    __shared__ float k_red[4];
    __shared__ float kv_smem[4][16];
    __shared__ float o_smem[4][16];

    const int C = 3 * H * 128;
    const __nv_bfloat16* qkv_b = qkv + (size_t)b * C;
    const __nv_bfloat16* q_ptr = qkv_b + h * 128;
    const __nv_bfloat16* k_ptr = qkv_b + H * 128 + h * 128;
    const __nv_bfloat16* v_ptr = qkv_b + 2 * H * 128 + h * 128;

    float q_val = __bfloat162float(q_ptr[tx]);
    float k_val = __bfloat162float(k_ptr[tx]);
    float q2 = q_val * q_val;
    float k2 = k_val * k_val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        q2 += __shfl_xor_sync(0xffffffffu, q2, off);
        k2 += __shfl_xor_sync(0xffffffffu, k2, off);
    }
    if (lane == 0) {
        q_red[warp_id] = q2;
        k_red[warp_id] = k2;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sq = (lane < 4) ? q_red[lane] : 0.0f;
        float sk = (lane < 4) ? k_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 2; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
            sk += __shfl_xor_sync(0xffffffffu, sk, off);
        }
        if (lane == 0) {
            s_q_inv = rsqrtf(sq + 1e-6f) * 0.08838834764831844f;
            s_k_inv = rsqrtf(sk + 1e-6f);
        }
    }
    __syncthreads();

    q_hat[tx] = q_val * s_q_inv;
    k_hat[tx] = k_val * s_k_inv;

    if (tx == 0) {
        float a_val = __bfloat162float(a[b * H + h]) + dt_bias[h];
        float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
        float g = -expf(A_log[h]) * sp;
        s_decay = expf(g);
        float b_val = __bfloat162float(b_in[b * H + h]);
        s_beta = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();

    const float decay = s_decay;
    const float beta = s_beta;
    float* S_base = state + (((size_t)b * H + h) * 128) * 128 + v_col;

    float s_reg[16];
    float kv_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int k_idx = k_part + i * 8;
        float s_val = S_base[k_idx * 128] * decay;
        s_reg[i] = s_val;
        kv_part += s_val * k_hat[k_idx];
    }
    kv_part += __shfl_xor_sync(0xffffffffu, kv_part, 16);
    if (lane < 16) kv_smem[warp_id][lane] = kv_part;
    __syncthreads();

    float kv_total = kv_smem[0][v_lane] + kv_smem[1][v_lane] + kv_smem[2][v_lane] + kv_smem[3][v_lane];
    float v_val = __bfloat162float(v_ptr[v_col]);
    float delta_v = (v_val - kv_total) * beta;

    float o_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int k_idx = k_part + i * 8;
        float s_new = s_reg[i] + k_hat[k_idx] * delta_v;
        S_base[k_idx * 128] = s_new;
        o_part += s_new * q_hat[k_idx];
    }
    o_part += __shfl_xor_sync(0xffffffffu, o_part, 16);
    if (lane < 16) o_smem[warp_id][lane] = o_part;
    __syncthreads();

    if (warp_id == 0 && lane < 16) {
        float o_total = o_smem[0][lane] + o_smem[1][lane] + o_smem[2][lane] + o_smem[3][lane];
        out[((size_t)b * H + h) * 128 + v_col] = __float2bfloat16(o_total);
    }
}

extern "C" int gdn_decode_launch(
    const void* qkv, const void* a, const void* b,
    const void* A_log, const void* dt_bias, void* state, void* out,
    int B, int H, void* stream) {
    dim3 block(128);
    if (B <= 2) {
        dim3 grid(8, H, B);
        gdn_decode_kernel_v16<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
            (const float*)A_log, (const float*)dt_bias, (float*)state, (__nv_bfloat16*)out, B, H);
    } else {
        dim3 grid(4, H, B);
        gdn_decode_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)qkv, (const __nv_bfloat16*)a, (const __nv_bfloat16*)b,
            (const float*)A_log, (const float*)dt_bias, (float*)state, (__nv_bfloat16*)out, B, H);
    }
    return (int)cudaGetLastError();
}
