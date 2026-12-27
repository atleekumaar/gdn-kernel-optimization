import ctypes
import torch
import triton
import triton.language as tl

from gdnbench.cuda import ptr, stream

CHUNK = 64


@triton.jit
def _gdn_prepare_chunk_kernel(
    qkv_ptr, a_ptr, b_ptr, A_log_ptr, dt_bias_ptr,
    q_ptr, k_ptr, qd_ptr, kd_t_ptr, vb_ptr, kb_gc_ptr, gc_ptr, beta_ptr,
    B, T, n_chunks, H: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
):
    # Grid: (n_chunks, H, B). All outputs are chunk-major: [(cid*B + b)*H + h, ...]
    cid = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    base = (cid * B + b) * H + h

    tl_offs = tl.arange(0, 64)
    t_offs = cid * 64 + tl_offs
    t_mask = t_offs < T
    d_offs = tl.arange(0, D)

    ab_idx = b * T * H + t_offs * H + h
    a_val = tl.load(a_ptr + ab_idx, mask=t_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + ab_idx, mask=t_mask, other=0.0).to(tl.float32)
    A_log = tl.load(A_log_ptr + h).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + h).to(tl.float32)

    x_sp = a_val + dt_bias
    sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
    g = tl.where(t_mask, -tl.exp(A_log) * sp, 0.0)
    beta = tl.where(t_mask, 1.0 / (1.0 + tl.exp(-b_val)), 0.0)
    gc = tl.cumsum(g, axis=0)
    gc_last = tl.sum(g, axis=0)  # sum of chunk == last element of cumsum

    bh_t = base * 64 + tl_offs
    tl.store(gc_ptr + bh_t, gc)
    tl.store(beta_ptr + bh_t, beta)

    base_qkv = b * T * C + t_offs[:, None] * C + h * D + d_offs[None, :]
    q = tl.load(qkv_ptr + base_qkv, mask=t_mask[:, None], other=0.0).to(tl.float32)
    k = tl.load(qkv_ptr + base_qkv + H * D, mask=t_mask[:, None], other=0.0).to(tl.float32)
    v = tl.load(qkv_ptr + base_qkv + 2 * H * D, mask=t_mask[:, None], other=0.0).to(tl.float32)

    q = q * (tl.rsqrt(tl.sum(q * q, axis=1) + 1e-6) * 0.08838834764831844)[:, None]
    k = k * tl.rsqrt(tl.sum(k * k, axis=1) + 1e-6)[:, None]

    exp_gc = tl.exp(gc)
    qd = q * exp_gc[:, None]
    kd = k * tl.exp(gc_last - gc)[:, None]
    vb = v * beta[:, None]
    kb_gc = k * (beta * exp_gc)[:, None]

    out_offs = base * 64 * D + tl_offs[:, None] * D + d_offs[None, :]
    tl.store(q_ptr + out_offs, q.to(tl.float16))
    tl.store(k_ptr + out_offs, k.to(tl.float16))
    tl.store(qd_ptr + out_offs, qd.to(tl.float16))
    kd_offs = base * D * 64 + d_offs[:, None] * 64 + tl_offs[None, :]
    tl.store(kd_t_ptr + kd_offs, tl.trans(kd).to(tl.float16))
    tl.store(vb_ptr + out_offs, vb.to(tl.float16))
    tl.store(kb_gc_ptr + out_offs, kb_gc.to(tl.float16))


@triton.jit
def _gdn_decay_mask_kernel(
    scores_ptr, gc_ptr, beta_ptr,
    attn_ptr, A_ptr,
    n_chunks, B, H: tl.constexpr,
):
    # Grid: (n_chunks, H, B). scores = [n_chunks*BH, 128, 64] = [qk; kk] stacked.
    cid = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    base = (cid * B + b) * H + h

    idx = tl.arange(0, 64)
    bh_t = base * 64 + idx
    gc = tl.load(gc_ptr + bh_t)
    beta = tl.load(beta_ptr + bh_t)

    lower_eq = idx[:, None] >= idx[None, :]
    strict_lower = idx[:, None] > idx[None, :]
    decay = tl.where(lower_eq, tl.exp(gc[:, None] - gc[None, :]), 0.0)

    offs = idx[:, None] * 64 + idx[None, :]
    sbase = base * 8192
    qk = tl.load(scores_ptr + sbase + offs).to(tl.float32)
    kk = tl.load(scores_ptr + sbase + 4096 + offs).to(tl.float32)

    attn = (qk * decay).to(tl.float16)
    A = tl.where(strict_lower, (beta[:, None] * kk) * decay, 0.0)

    out_offs = base * 4096 + offs
    tl.store(attn_ptr + out_offs, attn)
    tl.store(A_ptr + out_offs, A)


@triton.jit
def _gdn_fused_chunks_kernel(
    qd_ptr, kd_t_ptr, u_ptr, w_ptr, attn_ptr, cd_ptr,
    o_ptr, S_ptr,
    n_chunks, BH,
    D: tl.constexpr, VT: tl.constexpr,
):
    # Grid: (BH, D // VT). Each program owns S[:, v_tile] in fp32 registers for the
    # whole chunk loop, so S never round-trips through HBM between chunks.
    bh = tl.program_id(0)
    vt = tl.program_id(1)
    v_offs = vt * VT + tl.arange(0, VT)
    k_offs = tl.arange(0, D)
    t_offs = tl.arange(0, 64)

    S_v = tl.zeros((D, VT), dtype=tl.float32)

    for ci in range(0, n_chunks):
        base = ci * BH + bh
        off_64xD = base * (64 * D)
        cd = tl.load(cd_ptr + base)

        S_h = S_v.to(tl.float16)
        w_tile = tl.load(w_ptr + off_64xD + t_offs[:, None] * D + k_offs[None, :])
        ws = tl.dot(w_tile, S_h).to(tl.float16)
        u_tile = tl.load(u_ptr + off_64xD + t_offs[:, None] * D + v_offs[None, :])
        vn = (u_tile - ws).to(tl.float16)

        qd_tile = tl.load(qd_ptr + off_64xD + t_offs[:, None] * D + k_offs[None, :])
        qs = tl.dot(qd_tile, S_h).to(tl.float16)
        attn = tl.load(attn_ptr + base * (64 * 64) + t_offs[:, None] * 64 + t_offs[None, :])
        av = tl.dot(attn, vn).to(tl.float16)
        o = (qs + av).to(tl.float16)
        tl.store(o_ptr + off_64xD + t_offs[:, None] * D + v_offs[None, :], o)

        kd_t = tl.load(kd_t_ptr + base * (D * 64) + k_offs[:, None] * 64 + t_offs[None, :])
        kv = tl.dot(kd_t, vn).to(tl.float16)
        S_v = S_v * cd + kv.to(tl.float32)

    tl.store(S_ptr + bh * (D * D) + k_offs[:, None] * D + v_offs[None, :], S_v)


def run_gdn_prefill(qkv, a, b, A_log, dt_bias, invert_fn, inter_cublas_fn=None):
    B, T, C = qkv.shape
    H = A_log.numel()
    D = C // (3 * H)
    n_chunks = (T + CHUNK - 1) // CHUNK
    T_pad = n_chunks * CHUNK
    dev = qkv.device

    BH = B * H
    q = torch.empty((n_chunks, BH, CHUNK, D), dtype=torch.float16, device=dev)
    k = torch.empty_like(q)
    qd = torch.empty_like(q)
    kd_t = torch.empty((n_chunks, BH, D, CHUNK), dtype=torch.float16, device=dev)
    vb = torch.empty_like(q)
    kb_gc = torch.empty_like(q)
    gc = torch.empty((n_chunks, BH, CHUNK), dtype=torch.float32, device=dev)
    beta = torch.empty_like(gc)

    _gdn_prepare_chunk_kernel[(n_chunks, H, B)](
        qkv, a, b, A_log, dt_bias,
        q, k, qd, kd_t, vb, kb_gc, gc, beta,
        B, T, n_chunks, H=H, D=D, C=C, num_warps=4,
    )

    # Single batched matmul for [qk; kk] = [q; k] @ k^T  (better GEMM utilization)
    qk_kk = torch.matmul(torch.cat((q, k), dim=2), k.transpose(-1, -2))  # [n, BH, 128, 64]

    attn = torch.empty((n_chunks, BH, CHUNK, CHUNK), dtype=torch.float16, device=dev)
    A_tmp = torch.empty((n_chunks * BH, CHUNK, CHUNK), dtype=torch.float32, device=dev)
    _gdn_decay_mask_kernel[(n_chunks, H, B)](
        qk_kk, gc, beta, attn, A_tmp,
        n_chunks, B, H=H, num_warps=4,
    )

    A_inv = torch.empty((n_chunks, BH, CHUNK, CHUNK), dtype=torch.float16, device=dev)
    err = invert_fn(ptr(A_tmp), ptr(A_inv), ctypes.c_int(n_chunks * BH), stream())
    if err:
        raise RuntimeError(f"CUDA error in invert_tril_64: {err}")

    u = torch.matmul(A_inv, vb)      # [n_chunks, BH, 64, 128] fp16
    w = torch.matmul(A_inv, kb_gc)   # [n_chunks, BH, 64, 128] fp16

    cd_n = gc[..., -1].exp().reshape(n_chunks, BH, 1, 1).contiguous()

    S = torch.empty((BH, D, D), dtype=torch.float32, device=dev)
    o_n = torch.empty((n_chunks, BH, CHUNK, D), dtype=torch.float16, device=dev)

    if torch.cuda.get_device_capability(dev)[0] >= 8:
        VT = 32
        _gdn_fused_chunks_kernel[(BH, D // VT)](
            qd, kd_t, u, w, attn, cd_n,
            o_n, S,
            n_chunks, BH,
            D=D, VT=VT, num_warps=4,
        )
    else:
        if inter_cublas_fn is None:
            raise RuntimeError("inter_cublas_fn required")
        S_f16 = torch.empty((BH, D, D), dtype=torch.float16, device=dev)
        kv_buf = torch.empty((BH, D, D), dtype=torch.float16, device=dev)
        err = inter_cublas_fn(
            ptr(qd), ptr(kd_t), ptr(u), ptr(w), ptr(attn), ptr(cd_n),
            ptr(o_n), ptr(S), ptr(S_f16), ptr(kv_buf),
            ctypes.c_int(n_chunks), ctypes.c_int(BH), stream(),
        )
        if err:
            raise RuntimeError(f"CUDA error in gdn_inter_chunk: {err}")

    o_out = o_n.view(n_chunks, B, H, CHUNK, D).permute(1, 0, 3, 2, 4).reshape(B, T_pad, H, D)[:, :T].to(qkv.dtype).contiguous()
    return o_out, S.view(B, H, D, D).contiguous()
