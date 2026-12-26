import ctypes
import os
import torch

from gdnbench import reference
from gdnbench.cuda import load_cuda, ptr, stream
from gdnbench.slots import Slots
from gdn_prefill import run_gdn_prefill
from backbone import FastBackbone

_HERE = os.path.dirname(os.path.abspath(__file__))
_lib = load_cuda(
    [
        os.path.join(_HERE, "phase1_kernels.cu"),
        os.path.join(_HERE, "gdn_decode.cu"),
        os.path.join(_HERE, "gdn_prefill_inv.cu"),
        os.path.join(_HERE, "gdn_prefill_cublas.cu"),
        os.path.join(_HERE, "backbone_kernels.cu"),
        os.path.join(_HERE, "backbone_kernels_f16.cu"),
        os.path.join(_HERE, "w8a16_gemv.cu"),
    ],
    name="my_kernels",
    extra_flags=["-lcublas"],
)

_lib.gated_rmsnorm_launch.restype = ctypes.c_int
_lib.conv1d_decode_k4_launch.restype = ctypes.c_int
_lib.conv1d_prefill_k4_launch.restype = ctypes.c_int
_lib.gdn_decode_launch.restype = ctypes.c_int
_lib.invert_tril_64_launch.restype = ctypes.c_int
_lib.gdn_inter_chunk_cublas_launch.restype = ctypes.c_int
_lib.rmsnorm_zc_1024_launch.restype = ctypes.c_int
_lib.add_rmsnorm_zc_1024_launch.restype = ctypes.c_int
_lib.swiglu_launch.restype = ctypes.c_int
_lib.attn_decode_fused_launch.restype = ctypes.c_int
_lib.attn_prefill_prep_bf16_launch.restype = ctypes.c_int
_lib.inc_pos_launch.restype = ctypes.c_int
_lib.rmsnorm_zc_1024_f16_launch.restype = ctypes.c_int
_lib.add_rmsnorm_zc_1024_f16_launch.restype = ctypes.c_int
_lib.swiglu_f16_launch.restype = ctypes.c_int
_lib.attn_decode_fused_f16_launch.restype = ctypes.c_int
_lib.attn_prefill_prep_f16_launch.restype = ctypes.c_int
_lib.w8a16_gemv_bf16_launch.restype = ctypes.c_int
_lib.w8a16_gemv_f16_launch.restype = ctypes.c_int


def conv1d_prefill(x, weight):
    """x [B,T,C] bf16, weight [C,K] bf16 -> (y [B,T,C] bf16, conv_state [B,C,K] bf16)."""
    B, T, C = x.shape
    K = weight.shape[1]
    if K != 4 or (C % 8 != 0) or x.dtype != torch.bfloat16:
        return reference.conv1d_prefill(x, weight)
    y = torch.empty_like(x)
    conv_state = torch.empty((B, C, K), dtype=x.dtype, device=x.device)
    err = _lib.conv1d_prefill_k4_launch(
        ptr(x), ptr(weight), ptr(y), ptr(conv_state),
        ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(C), stream()
    )
    if err:
        raise RuntimeError(f"CUDA error in conv1d_prefill: {err}")
    return y, conv_state


def conv1d_decode(x, conv_state, weight):
    """x [B,C] bf16, conv_state [B,C,K] bf16 (update in place), weight [C,K] bf16 -> y [B,C] bf16."""
    B, C = x.shape
    K = weight.shape[1]
    if K != 4 or x.dtype != torch.bfloat16 or conv_state.dtype != torch.bfloat16:
        return reference.conv1d_decode(x, conv_state, weight)
    y = torch.empty_like(x)
    err = _lib.conv1d_decode_k4_launch(
        ptr(x), ptr(conv_state), ptr(weight), ptr(y),
        ctypes.c_int(B), ctypes.c_int(C), stream()
    )
    if err:
        raise RuntimeError(f"CUDA error in conv1d_decode: {err}")
    return y


def gdn_prefill(qkv, a, b, A_log, dt_bias):
    """qkv [B,T,C] bf16, a/b [B,T,H] bf16, A_log/dt_bias [H] fp32 -> (o [B,T,H,D] bf16, state [B,H,D,D] fp32)."""
    H = A_log.numel()
    D = qkv.shape[-1] // (3 * H)
    if D != 128 or qkv.dtype != torch.bfloat16:
        return reference.gdn_prefill(qkv, a, b, A_log, dt_bias)
    return run_gdn_prefill(qkv, a, b, A_log, dt_bias, _lib.invert_tril_64_launch, _lib.gdn_inter_chunk_cublas_launch)


def gdn_decode(qkv, a, b, A_log, dt_bias, state):
    """qkv [B,C] bf16, a/b [B,H] bf16, A_log/dt_bias [H] fp32, state [B,H,D,D] fp32 (update in place) -> o [B,H,D] bf16."""
    B = qkv.shape[0]
    H = A_log.numel()
    D = qkv.shape[-1] // (3 * H)
    if D != 128 or qkv.dtype != torch.bfloat16 or state.dtype != torch.float32:
        return reference.gdn_decode(qkv, a, b, A_log, dt_bias, state)
    o = torch.empty((B, H, D), dtype=qkv.dtype, device=qkv.device)
    err = _lib.gdn_decode_launch(
        ptr(qkv), ptr(a), ptr(b), ptr(A_log), ptr(dt_bias), ptr(state), ptr(o),
        ctypes.c_int(B), ctypes.c_int(H), stream()
    )
    if err:
        raise RuntimeError(f"CUDA error in gdn_decode: {err}")
    return o


def gated_rmsnorm(x, z, weight, eps):
    """x/z [N,D] bf16, weight [D] fp32, eps float -> y [N,D] bf16."""
    if x.shape[-1] != 128 or x.dtype != torch.bfloat16 or z.dtype != torch.bfloat16:
        return reference.gated_rmsnorm(x, z, weight, eps)
    y = torch.empty_like(x)
    err = _lib.gated_rmsnorm_launch(
        ptr(x), ptr(z), ptr(weight), ptr(y),
        ctypes.c_int(x.shape[0]), ctypes.c_float(eps), stream()
    )
    if err:
        raise RuntimeError(f"CUDA error in gated_rmsnorm: {err}")
    return y


class Backbone(FastBackbone):
    def __init__(self, weights, dims):
        my_kernels = Slots(conv1d_prefill, conv1d_decode, gdn_prefill, gdn_decode, gated_rmsnorm)
        super().__init__(weights, dims, my_kernels, _lib)
