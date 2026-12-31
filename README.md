# Gated DeltaNet Kernel Optimization (`Qwen/Qwen3.5-0.8B`)

<p align="center">
  <img src="assets/gdn_kernel_infographic.jpg" alt="Gated DeltaNet Kernel Challenge Infographic — 5.21x End-to-End Speedup" width="760" />
</p>

High-performance CUDA C++ and Triton kernel implementations plus an optimized end-to-end `Backbone` for **Qwen3.5-0.8B** in the **Gated DeltaNet Kernel Challenge**.

- **Target Model:** `Qwen/Qwen3.5-0.8B` (Gated DeltaNet linear-attention + GQA hybrid architecture)
- **Evaluated On:** Kaggle **NVIDIA Tesla T4 (`sm_75`)**
- **Target Deployment Architecture:** Architecture-aware paths for both **`sm_75` (T4)** and **`sm_80+` / `sm_89` (L4 Ada Lovelace)**
- **Submission Entrypoint:** [`my_submission/solution.py`](my_submission/solution.py)

---

## Benchmark Results & Proof

All correctness and timing results below are verified using the challenge harness ([`evaluate.py`](evaluate.py)). The full verified JSON report is committed directly at [`my_submission/score.json`](my_submission/score.json).

### Part 1 — Individual Kernel Benchmarks (Kaggle Tesla T4, `sm_75`, Full Non-Quick Run)

| Kernel | Correctness | Geomean Speedup | Key Techniques | Source |
| :--- | :--- | :--- | :--- | :--- |
| `conv1d_prefill` | **10 / 10** passed | **26.42x** | Vectorized `float4`/half4 loads, register-cached causal 1D window, zero-padding fusion | [`my_submission/phase1_kernels.cu`](my_submission/phase1_kernels.cu) |
| `gated_rmsnorm` | **16 / 16** passed | **8.48x** | Single-pass warp/block reduction for RMSNorm + fused SiLU gate multiplication | [`my_submission/phase1_kernels.cu`](my_submission/phase1_kernels.cu) |
| `conv1d_decode` | **11 / 11** passed | **6.63x** | In-place ring/shift state update + 64-thread blocks tuned for SM occupancy | [`my_submission/phase1_kernels.cu`](my_submission/phase1_kernels.cu) |
| `gdn_decode` | **11 / 11** passed | **4.92x** | Single-pass register-resident recurrent state update (`H` stays in registers) | [`my_submission/gdn_decode.cu`](my_submission/gdn_decode.cu) |
| `gdn_prefill` | **10 / 10** passed | **3.80x** | Fused Triton prepare + cuBLAS FP16 intra-chunk + 256-thread 16×16 blocked `(I+A)^{-1}` + C++/cuBLAS inter-chunk recurrence (`gdn_inter_chunk_cublas_launch`) | [`my_submission/gdn_prefill.py`](my_submission/gdn_prefill.py), [`my_submission/gdn_prefill_cublas.cu`](my_submission/gdn_prefill_cublas.cu), [`my_submission/gdn_prefill_inv.cu`](my_submission/gdn_prefill_inv.cu) |

<details>
<summary>Verified Full T4 Run Log (<code>nvidia-smi</code> + <code>python evaluate.py my_submission</code>)</summary>

```text
NVIDIA-SMI 580.178.04 | Driver Version: 580.178.04 | CUDA Version: 13.0 | GPU 0/1: Tesla T4 (15360 MiB)

[e2e] correctness: top-1 agreement (tie-aware) 0.9947 over 1712 positions (9 mismatches; strict 0.9720), KL mean 9.42e-04 -> PASS
[e2e] prefill_b1_t4096   baseline   2848.95 ms   submission    741.30 ms     3.81x
[e2e] prefill_b8_t512    baseline   2428.39 ms   submission    390.61 ms     6.22x
[e2e] decode_b1_ctx512   baseline     40.94 ms   submission      6.58 ms     6.23x
[e2e] decode_b32_ctx256  baseline     99.51 ms   submission     19.87 ms     5.00x
[conv1d_prefill] correctness: 10/10 cases passed | 1x4096: 25.50x | 4x2048: 26.73x | 1x16384: 27.06x -> 26.42x
[conv1d_decode]  correctness: 11/11 cases passed | 1: 5.80x | 32: 6.02x | 256: 8.35x -> 6.63x
[gdn_prefill]    correctness: 10/10 cases passed | 1x4096: 3.59x | 4x2048: 3.96x | 1x16384: 3.85x -> 3.80x
[gdn_decode]     correctness: 11/11 cases passed | 1: 6.19x | 32: 4.46x | 256: 4.32x -> 4.92x
[gated_rmsnorm]  correctness: 16/16 cases passed | 16: 6.63x | 4096: 6.07x | 65536: 11.25x | 262144: 11.45x -> 8.48x
end-to-end       correct      5.21x   (geometric mean of 4 scenarios, 224.2 s)
```

</details>

---

### Part 2 — End-to-End `Backbone` Benchmarks (Kaggle Tesla T4, `sm_75`, Full Non-Quick Run)

Recorded in [`my_submission/score.json`](my_submission/score.json) (with INT8 W8A16 Decode GEMV + CUDA Graphs):

| Scenario | Baseline (ms) | Submission (ms) | Speedup | Accuracy / Quality |
| :--- | :--- | :--- | :--- | :--- |
| `prefill_b1_t4096` | 2848.95 | 741.30 | **3.81x** | Top-1 agreement: **0.9947** (9 / 1,712 mismatches) |
| `prefill_b8_t512` | 2428.39 | 390.61 | **6.22x** | Strict top-1: **0.9720** |
| `decode_b1_ctx512` | 40.94 | 6.58 | **6.23x** | KL mean: **9.42e-04** |
| `decode_b32_ctx256` | 99.51 | 19.87 | **5.00x** | Finite: **true** (`PASS`) |
| **E2E Geomean** | — | — | **5.21x** | — |

> Adding per-channel INT8 **W8A16 decode GEMV** (`B <= 8`) in [`my_submission/w8a16_gemv.cu`](my_submission/w8a16_gemv.cu) reduced `decode_b1_ctx512` latency from `10.01 ms` down to `6.58 ms` (**4.10x → 6.23x**) and lifted full non-quick E2E geomean from **4.44x → 5.21x**.

---

## Architecture & Optimization Highlights

1. **Architecture-Aware `FastBackbone` (`sm_75` vs `sm_80+` / L4 `sm_89`):**
   - In [`my_submission/backbone.py`](my_submission/backbone.py), `self.sm80 = torch.cuda.get_device_capability(self.device)[0] >= 8` dispatches native **BF16** + [`backbone_kernels.cu`](my_submission/backbone_kernels.cu) on `sm_80+` (including L4 `sm_89` Ada Tensor Cores) and **FP16** + [`backbone_kernels_f16.cu`](my_submission/backbone_kernels_f16.cu) on `sm_75` (T4).
   - In [`my_submission/gdn_prefill.py`](my_submission/gdn_prefill.py), `run_gdn_prefill()` (called by `solution.gdn_prefill()`) dispatches the verified cuBLAS FP16 + C++/cuBLAS inter-chunk recurrence path (`invert_tril_64_launch` + `gdn_inter_chunk_cublas_launch`) across both T4 and L4. (An experimental Triton `_gdn_fused_chunks_kernel` is also defined in `gdn_prefill.py`, but is not invoked in the active `run_gdn_prefill` dispatch path.)
2. **End-to-End `FastBackbone` ([`my_submission/backbone.py`](my_submission/backbone.py)):**
   - **Concatenated Projections:** Fuses QKV/gate/projection linear layers to reduce GEMM launch overhead.
   - **Fused Elementwise & Norm Kernels ([`backbone_kernels.cu`](my_submission/backbone_kernels.cu), [`backbone_kernels_f16.cu`](my_submission/backbone_kernels_f16.cu)):** Fused residual addition + RMSNorm, fused SwiGLU MLP activation, and fused prefill/decode attention preparation.
   - **CUDA-Graphed Decode:** Captures static decode execution graphs to eliminate Python/CUDA launch overhead on `B=1` and batched decode.
   - **W8A16 INT8 Decode GEMV ([`w8a16_gemv.cu`](my_submission/w8a16_gemv.cu)):** Cuts memory bandwidth traffic by ~2× on small-batch (`B <= 8`) decode steps.

---

## Part 3 — Technical Writeups (1-Page PDFs)

Every kernel and the end-to-end backbone has a dedicated 1-page technical writeup in [`my_submission/docs/`](my_submission/docs/):

- [`my_submission/docs/conv1d_prefill.pdf`](my_submission/docs/conv1d_prefill.pdf)
- [`my_submission/docs/conv1d_decode.pdf`](my_submission/docs/conv1d_decode.pdf)
- [`my_submission/docs/gdn_prefill.pdf`](my_submission/docs/gdn_prefill.pdf)
- [`my_submission/docs/gdn_decode.pdf`](my_submission/docs/gdn_decode.pdf)
- [`my_submission/docs/gated_rmsnorm.pdf`](my_submission/docs/gated_rmsnorm.pdf)
- [`my_submission/docs/backbone.pdf`](my_submission/docs/backbone.pdf)

---

## Repository Structure

```text
gdn_kernel_challenge/
├── evaluate.py                 # Official correctness & benchmark harness
├── profile_slots.py            # Per-slot profiling helper
├── CODEBASE.md                 # Challenge specification & kernel contracts
├── GDN_Kernel_Challenge.pdf    # Problem statement
├── gdnbench/                   # Reference model, benchmark, and timing suite
├── data/                       # Evaluation tokens and dev test set
├── examples/                   # Starter reference kernels
├── submission_template/        # Blank submission template
└── my_submission/              # Final optimized submission
    ├── solution.py             # Submission entrypoint (exports kernels + Backbone)
    ├── backbone.py             # FastBackbone (BF16/FP16, CUDA Graphs, W8A16)
    ├── phase1_kernels.cu       # conv1d_prefill, conv1d_decode, gated_rmsnorm
    ├── gdn_decode.cu           # Register-resident GDN decode kernel
    ├── gdn_prefill.py          # Triton prepare + chunked GDN prefill driver
    ├── gdn_prefill_inv.cu      # 256-thread 16x16 blocked (I+A)^-1 kernel
    ├── gdn_prefill_cublas.cu   # cuBLAS FP16 chunked matmul & recurrence
    ├── backbone_kernels.cu     # BF16 fused backbone CUDA kernels
    ├── backbone_kernels_f16.cu # FP16 fused backbone CUDA kernels
    ├── w8a16_gemv.cu           # INT8 weight-only W8A16 decode GEMV
    ├── score.json              # Full verified Kaggle T4 benchmark report
    └── docs/                   # 6 one-page technical PDFs
```

---

## How to Run Evaluation

```bash
pip install -r requirements.txt

# Run full kernel + end-to-end evaluation
python evaluate.py my_submission

# Run only Part 1 kernel benchmarks
python evaluate.py my_submission --kernels-only

# Run only Part 2 end-to-end Backbone benchmark
python evaluate.py my_submission --e2e-only
```
