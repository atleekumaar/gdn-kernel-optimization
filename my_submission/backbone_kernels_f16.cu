#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// FP16 variants of FastBackbone kernels so Tesla T4 (sm_75) uses 65 TFLOPS FP16 Tensor Cores
// for all linear projections and attention, while keeping reductions/norms in fp32.

__global__ void rmsnorm_zc_1024_f16_kernel(
    const __half* __restrict__ x,
    const float* __restrict__ w_p1,
    __half* __restrict__ y,
    int n_rows,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tx = threadIdx.x;
    const int warp_id = tx >> 5;
    const int lane = tx & 31;

    const size_t off = (size_t)row * 1024 + tx * 8;
    const uint4 xv = *reinterpret_cast<const uint4*>(x + off);
    const float4 w0 = *reinterpret_cast<const float4*>(w_p1 + tx * 8);
    const float4 w1 = *reinterpret_cast<const float4*>(w_p1 + tx * 8 + 4);

    const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
    float xf[8], ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(x2[i]);
        xf[2 * i] = f.x;
        xf[2 * i + 1] = f.y;
        ss += f.x * f.x + f.y * f.y;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float smem[4];
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    const float r = smem[0];

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint4 out;
    __half2* y2 = reinterpret_cast<__half2*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        y2[i] = __floats2half2_rn(xf[2 * i] * r * wf[2 * i], xf[2 * i + 1] * r * wf[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(y + off) = out;
}

__global__ void add_rmsnorm_zc_1024_f16_kernel(
    const __half* __restrict__ r_in,
    const __half* __restrict__ x_in,
    const float* __restrict__ w_p1,
    __half* __restrict__ h_out,
    __half* __restrict__ y_out,
    int n_rows,
    float eps) {
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tx = threadIdx.x;
    const int warp_id = tx >> 5;
    const int lane = tx & 31;

    const size_t off = (size_t)row * 1024 + tx * 8;
    const uint4 rv = *reinterpret_cast<const uint4*>(r_in + off);
    const uint4 xv = *reinterpret_cast<const uint4*>(x_in + off);
    const float4 w0 = *reinterpret_cast<const float4*>(w_p1 + tx * 8);
    const float4 w1 = *reinterpret_cast<const float4*>(w_p1 + tx * 8 + 4);

    const __half2* r2 = reinterpret_cast<const __half2*>(&rv);
    const __half2* x2 = reinterpret_cast<const __half2*>(&xv);

    float hf[8], ss = 0.0f;
    uint4 hout_raw;
    __half2* h2 = reinterpret_cast<__half2*>(&hout_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 rf = __half22float2(r2[i]);
        float2 xf = __half22float2(x2[i]);
        float s0 = rf.x + xf.x;
        float s1 = rf.y + xf.y;
        h2[i] = __floats2half2_rn(s0, s1);
        hf[2 * i] = s0;
        hf[2 * i + 1] = s1;
        ss += s0 * s0 + s1 * s1;
    }
    *reinterpret_cast<uint4*>(h_out + off) = hout_raw;

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float smem[4];
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        float s = (lane < 4) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int o = 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 1024.0f) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint4 yout_raw;
    __half2* y2 = reinterpret_cast<__half2*>(&yout_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        y2[i] = __floats2half2_rn(hf[2 * i] * inv_rms * wf[2 * i], hf[2 * i + 1] * inv_rms * wf[2 * i + 1]);
    }
    *reinterpret_cast<uint4*>(y_out + off) = yout_raw;
}

__global__ void swiglu_f16_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    int n_rows,
    int I) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int row = blockIdx.y;
    if (col >= I || row >= n_rows) return;

    const __half* g_ptr = gate_up + (size_t)row * (2 * I) + col;
    const __half* u_ptr = g_ptr + I;
    const uint4 gv = *reinterpret_cast<const uint4*>(g_ptr);
    const uint4 uv = *reinterpret_cast<const uint4*>(u_ptr);

    const __half2* g2 = reinterpret_cast<const __half2*>(&gv);
    const __half2* u2 = reinterpret_cast<const __half2*>(&uv);

    uint4 out_raw;
    __half2* o2 = reinterpret_cast<__half2*>(&out_raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __half22float2(g2[i]);
        float2 uf = __half22float2(u2[i]);
        float y0 = (gf.x / (1.0f + __expf(-gf.x))) * uf.x;
        float y1 = (gf.y / (1.0f + __expf(-gf.y))) * uf.y;
        o2[i] = __floats2half2_rn(y0, y1);
    }
    *reinterpret_cast<uint4*>(out + (size_t)row * I + col) = out_raw;
}

__global__ void attn_decode_prep_f16_kernel(
    const __half* __restrict__ qkv_proj,
    const float* __restrict__ q_norm_p1,
    const float* __restrict__ k_norm_p1,
    const __half* __restrict__ cos_tab,
    const __half* __restrict__ sin_tab,
    const int64_t* __restrict__ pos_ptr,
    __half* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int B, int n_h, int n_kv, int D, int rd, int max_len, float eps) {
    const int hid = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= D) return;

    const int64_t pos = *pos_ptr;
    const int proj_stride = n_h * 2 * D + 2 * n_kv * D;
    const __half* base = qkv_proj + (size_t)b * proj_stride;

    const bool is_q = (hid < n_h);
    const int h = is_q ? hid : (hid - n_h);
    const __half* src = is_q
        ? (base + (size_t)h * 2 * D)
        : (base + (size_t)n_h * 2 * D + (size_t)h * D);
    const float* norm_w = is_q ? q_norm_p1 : k_norm_p1;

    if (!is_q) {
        const __half* v_src = base + (size_t)n_h * 2 * D + (size_t)n_kv * D + (size_t)h * D;
        size_t kv_idx = (((size_t)b * n_kv + h) * max_len + pos) * D + d;
        v_cache[kv_idx] = v_src[d];
    }

    float val = __half2float(src[d]);
    float ss = val * val;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float smem[8];
    const int warp_id = d >> 5;
    const int lane = d & 31;
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        int n_warps = D >> 5;
        float s = (lane < n_warps) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) smem[0] = rsqrtf(s / (float)D + eps);
    }
    __syncthreads();
    float normed = val * smem[0] * norm_w[d];

    __shared__ float s_normed[256];
    s_normed[d] = normed;
    __syncthreads();

    float out_v = normed;
    if (d < rd) {
        int half_rd = rd >> 1;
        float partner = (d < half_rd) ? -s_normed[d + half_rd] : s_normed[d - half_rd];
        float c = __half2float(cos_tab[pos * rd + d]);
        float s = __half2float(sin_tab[pos * rd + d]);
        out_v = normed * c + partner * s;
    }

    __half out_h = __float2half(out_v);
    if (is_q) {
        q_out[((size_t)b * n_h + h) * D + d] = out_h;
    } else {
        k_cache[(((size_t)b * n_kv + h) * max_len + pos) * D + d] = out_h;
    }
}

__global__ void attn_decode_gqa_f16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ qkv_proj,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int64_t* __restrict__ pos_ptr,
    __half* __restrict__ out,
    int B, int n_h, int n_kv, int D, int max_len, float scale) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= D) return;

    const int kv_h = h / (n_h / n_kv);
    const int len = (int)(*pos_ptr) + 1;
    const float q_d = __half2float(q[((size_t)b * n_h + h) * D + d]) * scale;

    const __half* kc = k_cache + ((size_t)b * n_kv + kv_h) * max_len * D + d;
    const __half* vc = v_cache + ((size_t)b * n_kv + kv_h) * max_len * D + d;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;

    __shared__ float smem[8];
    const int warp_id = d >> 5;
    const int lane = d & 31;
    const int n_warps = D >> 5;

    for (int t = 0; t < len; ++t) {
        float k_d = __half2float(kc[(size_t)t * D]);
        float dot = q_d * k_d;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) smem[warp_id] = dot;
        __syncthreads();
        if (warp_id == 0) {
            float s = (lane < n_warps) ? smem[lane] : 0.0f;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) smem[0] = s;
        }
        __syncthreads();
        float score = smem[0];

        float new_max = fmaxf(m_max, score);
        float exp_old = expf(m_max - new_max);
        float exp_cur = expf(score - new_max);
        float v_d = __half2float(vc[(size_t)t * D]);

        l_sum = l_sum * exp_old + exp_cur;
        acc = acc * exp_old + exp_cur * v_d;
        m_max = new_max;
    }

    const int proj_stride = n_h * 2 * D + 2 * n_kv * D;
    float g_val = __half2float(qkv_proj[(size_t)b * proj_stride + (size_t)h * 2 * D + D + d]);
    float sig_g = 1.0f / (1.0f + expf(-g_val));
    float res = (acc / l_sum) * sig_g;
    out[((size_t)b * n_h + h) * D + d] = __float2half(res);
}

extern "C" int rmsnorm_zc_1024_f16_launch(const void* x, const void* w_p1, void* y, int n_rows, float eps, void* stream) {
    rmsnorm_zc_1024_f16_kernel<<<n_rows, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const float*)w_p1, (__half*)y, n_rows, eps);
    return (int)cudaGetLastError();
}

extern "C" int add_rmsnorm_zc_1024_f16_launch(
    const void* r, const void* x, const void* w_p1, void* h_out, void* y_out,
    int n_rows, float eps, void* stream) {
    add_rmsnorm_zc_1024_f16_kernel<<<n_rows, 128, 0, (cudaStream_t)stream>>>(
        (const __half*)r, (const __half*)x, (const float*)w_p1,
        (__half*)h_out, (__half*)y_out, n_rows, eps);
    return (int)cudaGetLastError();
}

extern "C" int swiglu_f16_launch(const void* gate_up, void* out, int n_rows, int I, void* stream) {
    dim3 block(128);
    dim3 grid(((I / 8) + 127) / 128, n_rows);
    swiglu_f16_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
        (const __half*)gate_up, (__half*)out, n_rows, I);
    return (int)cudaGetLastError();
}

extern "C" int attn_decode_fused_f16_launch(
    const void* qkv_proj, const void* q_norm_p1, const void* k_norm_p1,
    const void* cos_tab, const void* sin_tab, const void* pos_ptr,
    void* q_tmp, void* k_cache, void* v_cache, void* out,
    int B, int n_h, int n_kv, int D, int rd, int max_len, float eps, float scale, void* stream) {
    dim3 grid1(n_h + n_kv, B);
    attn_decode_prep_f16_kernel<<<grid1, D, 0, (cudaStream_t)stream>>>(
        (const __half*)qkv_proj, (const float*)q_norm_p1, (const float*)k_norm_p1,
        (const __half*)cos_tab, (const __half*)sin_tab, (const int64_t*)pos_ptr,
        (__half*)q_tmp, (__half*)k_cache, (__half*)v_cache,
        B, n_h, n_kv, D, rd, max_len, eps);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    dim3 grid2(n_h, B);
    attn_decode_gqa_f16_kernel<<<grid2, D, 0, (cudaStream_t)stream>>>(
        (const __half*)q_tmp, (const __half*)qkv_proj,
        (const __half*)k_cache, (const __half*)v_cache,
        (const int64_t*)pos_ptr, (__half*)out,
        B, n_h, n_kv, D, max_len, scale);
    return (int)cudaGetLastError();
}

__global__ void attn_prefill_prep_f16_kernel(
    const __half* __restrict__ qkv_proj,
    const float* __restrict__ q_norm_p1,
    const float* __restrict__ k_norm_p1,
    const __half* __restrict__ cos_tab,
    const __half* __restrict__ sin_tab,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int B, int T, int n_h, int n_kv, int D, int rd, int max_len, float eps) {
    const int hid = blockIdx.x;
    const int t = blockIdx.y;
    const int b = blockIdx.z;
    const int d = threadIdx.x;
    if (d >= D) return;

    const int proj_stride = n_h * 2 * D + 2 * n_kv * D;
    const __half* base = qkv_proj + ((size_t)b * T + t) * proj_stride;

    const bool is_q = (hid < n_h);
    const int h = is_q ? hid : (hid - n_h);
    const __half* src = is_q
        ? (base + (size_t)h * 2 * D)
        : (base + (size_t)n_h * 2 * D + (size_t)h * D);
    const float* norm_w = is_q ? q_norm_p1 : k_norm_p1;

    if (is_q) {
        gate_out[((size_t)b * T + t) * (n_h * D) + (size_t)h * D + d] = base[(size_t)h * 2 * D + D + d];
    } else {
        const __half* v_src = base + (size_t)n_h * 2 * D + (size_t)n_kv * D + (size_t)h * D;
        v_cache[(((size_t)b * n_kv + h) * max_len + t) * D + d] = v_src[d];
    }

    float val = __half2float(src[d]);
    float ss = val * val;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float smem[8];
    const int warp_id = d >> 5;
    const int lane = d & 31;
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();
    if (warp_id == 0) {
        int n_warps = D >> 5;
        float s = (lane < n_warps) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) smem[0] = rsqrtf(s / (float)D + eps);
    }
    __syncthreads();
    float normed = val * smem[0] * norm_w[d];

    __shared__ float s_normed[256];
    s_normed[d] = normed;
    __syncthreads();

    float out_v = normed;
    if (d < rd) {
        int half_rd = rd >> 1;
        float partner = (d < half_rd) ? -s_normed[d + half_rd] : s_normed[d - half_rd];
        float c = __half2float(cos_tab[t * rd + d]);
        float s = __half2float(sin_tab[t * rd + d]);
        out_v = normed * c + partner * s;
    }

    __half out_h = __float2half(out_v);
    if (is_q) {
        q_out[(((size_t)b * n_h + h) * T + t) * D + d] = out_h;
    } else {
        k_cache[(((size_t)b * n_kv + h) * max_len + t) * D + d] = out_h;
    }
}

extern "C" int attn_prefill_prep_f16_launch(
    const void* qkv_proj, const void* q_norm_p1, const void* k_norm_p1,
    const void* cos_tab, const void* sin_tab,
    void* q_out, void* gate_out, void* k_cache, void* v_cache,
    int B, int T, int n_h, int n_kv, int D, int rd, int max_len, float eps, void* stream) {
    dim3 grid(n_h + n_kv, T, B);
    attn_prefill_prep_f16_kernel<<<grid, D, 0, (cudaStream_t)stream>>>(
        (const __half*)qkv_proj, (const float*)q_norm_p1, (const float*)k_norm_p1,
        (const __half*)cos_tab, (const __half*)sin_tab,
        (__half*)q_out, (__half*)gate_out,
        (__half*)k_cache, (__half*)v_cache,
        B, T, n_h, n_kv, D, rd, max_len, eps);
    return (int)cudaGetLastError();
}
