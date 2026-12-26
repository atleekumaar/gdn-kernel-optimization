import ctypes
import math
import torch
import torch.nn.functional as F

from gdnbench.cuda import ptr, stream


class FastBackbone:
    """Optimized Qwen3.5-0.8B backbone with weight concatenation, fused CUDA ops, and CUDA-graphed decode."""

    def __init__(self, weights: dict, dims, slots, lib):
        self.dims = dims
        self.slots = slots
        self.lib = lib
        W = weights
        d = dims
        self.device = W["embed_tokens.weight"].device
        self.sm80 = torch.cuda.get_device_capability(self.device)[0] >= 8
        self.dtype = torch.bfloat16 if self.sm80 else torch.float16
        def cast_w(t):
            return t.contiguous() if self.sm80 else t.half().contiguous()

        def quant_w(t):
            tf = t.float()
            sc = (tf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8).contiguous()
            wq = torch.round(tf / sc[:, None]).clamp(-127, 127).to(torch.int8).contiguous()
            return wq, sc

        self.embed = cast_w(W["embed_tokens.weight"])
        self.embed_q, self.embed_sc = quant_w(W["embed_tokens.weight"])
        self.final_norm_p1 = (1.0 + W["norm.weight"].float()).contiguous()

        self.layers = []
        for i, t in enumerate(d.layer_types):
            p = f"layers.{i}."
            gu_cat = torch.cat([W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"]], dim=0)
            gu_q, gu_sc = quant_w(gu_cat)
            dn_q, dn_sc = quant_w(W[p + "mlp.down_proj.weight"])
            L = {
                "type": t,
                "in_norm_p1": (1.0 + W[p + "input_layernorm.weight"].float()).contiguous(),
                "post_norm_p1": (1.0 + W[p + "post_attention_layernorm.weight"].float()).contiguous(),
                "gate_up": cast_w(gu_cat),
                "gate_up_q": gu_q, "gate_up_sc": gu_sc,
                "down": cast_w(W[p + "mlp.down_proj.weight"]),
                "down_q": dn_q, "down_sc": dn_sc,
            }
            if t == "linear_attention":
                q = p + "linear_attn."
                in_cat = torch.cat([
                    W[q + "in_proj_qkv.weight"],
                    W[q + "in_proj_z.weight"],
                    W[q + "in_proj_b.weight"],
                    W[q + "in_proj_a.weight"],
                ], dim=0)
                in_q, in_sc = quant_w(in_cat)
                out_q, out_sc = quant_w(W[q + "out_proj.weight"])
                L.update(
                    in_all=cast_w(in_cat),
                    in_all_q=in_q, in_all_sc=in_sc,
                    out=cast_w(W[q + "out_proj.weight"]),
                    out_q=out_q, out_sc=out_sc,
                    conv_w=W[q + "conv1d.weight"].squeeze(1).contiguous(),
                    A_log=W[q + "A_log"].float().contiguous(),
                    dt_bias=W[q + "dt_bias"].float().contiguous(),
                    norm_w=W[q + "norm.weight"].float().contiguous(),
                )
            else:
                q = p + "self_attn."
                qkv_cat = torch.cat([
                    W[q + "q_proj.weight"],
                    W[q + "k_proj.weight"],
                    W[q + "v_proj.weight"],
                ], dim=0)
                qkv_q, qkv_sc = quant_w(qkv_cat)
                o_q, o_sc = quant_w(W[q + "o_proj.weight"])
                L.update(
                    qkv_proj=cast_w(qkv_cat),
                    qkv_proj_q=qkv_q, qkv_proj_sc=qkv_sc,
                    o=cast_w(W[q + "o_proj.weight"]),
                    o_q=o_q, o_sc=o_sc,
                    q_norm_p1=(1.0 + W[q + "q_norm.weight"].float()).contiguous(),
                    k_norm_p1=(1.0 + W[q + "k_norm.weight"].float()).contiguous(),
                )
            self.layers.append(L)

        # Precompute RoPE cos/sin table up to 4608 positions
        max_pos = 4608
        inv_freq = 1.0 / (d.rope_theta ** (torch.arange(0, d.rotary_dim, 2, dtype=torch.float, device=self.device) / d.rotary_dim))
        pos = torch.arange(0, max_pos, device=self.device, dtype=torch.float)
        freqs = pos[:, None] * inv_freq[None]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_tab = emb.cos().to(self.dtype).contiguous()
        self.sin_tab = emb.sin().to(self.dtype).contiguous()

        self._state = None
        self._graph = None
        self._graph_key = None

    def _alloc_state(self, B: int, max_len: int):
        d = self.dims
        n_gdn = len(d.gdn_layers)
        n_attn = len(d.attn_layers)
        if (
            self._state is not None
            and self._state["B"] == B
            and self._state["max_len"] >= max_len
        ):
            self._state["pos"].zero_()
            return
        self._graph = None
        self._graph_key = None
        self._state = None
        torch.cuda.empty_cache()

        alloc_len = max(max_len, 576) if B <= 32 else max_len
        self._state = {
            "B": B,
            "max_len": alloc_len,
            "pos": torch.zeros((1,), dtype=torch.int64, device=self.device),
            "conv": [torch.empty((B, d.conv_dim, d.conv_k), dtype=torch.bfloat16, device=self.device) for _ in range(n_gdn)],
            "ssm": [torch.empty((B, d.lin_heads, d.lin_dk, d.lin_dv), dtype=torch.float32, device=self.device) for _ in range(n_gdn)],
            "k_cache": [torch.zeros((B, d.n_kv_heads, alloc_len, d.head_dim), dtype=self.dtype, device=self.device) for _ in range(n_attn)],
            "v_cache": [torch.zeros((B, d.n_kv_heads, alloc_len, d.head_dim), dtype=self.dtype, device=self.device) for _ in range(n_attn)],
            "q_tmp": torch.empty((B, d.n_heads, d.head_dim), dtype=self.dtype, device=self.device),
            "decode_in": torch.empty((B,), dtype=torch.int64, device=self.device),
            "decode_logits": torch.empty((B, d.vocab), dtype=self.dtype, device=self.device),
        }

    def _rmsnorm_zc(self, x, w_p1):
        out = torch.empty_like(x)
        fn = self.lib.rmsnorm_zc_1024_launch if self.sm80 else self.lib.rmsnorm_zc_1024_f16_launch
        err = fn(
            ptr(x), ptr(w_p1), ptr(out),
            ctypes.c_int(x.numel() // 1024), ctypes.c_float(self.dims.eps), stream()
        )
        if err:
            raise RuntimeError(f"rmsnorm_zc error {err}")
        return out

    def _add_rmsnorm_zc(self, r, x, w_p1):
        h_out = torch.empty_like(r)
        y_out = torch.empty_like(r)
        fn = self.lib.add_rmsnorm_zc_1024_launch if self.sm80 else self.lib.add_rmsnorm_zc_1024_f16_launch
        err = fn(
            ptr(r), ptr(x), ptr(w_p1), ptr(h_out), ptr(y_out),
            ctypes.c_int(r.numel() // 1024), ctypes.c_float(self.dims.eps), stream()
        )
        if err:
            raise RuntimeError(f"add_rmsnorm_zc error {err}")
        return h_out, y_out

    def _swiglu(self, gate_up):
        n_rows = gate_up.numel() // (2 * self.dims.intermediate)
        out = torch.empty((*gate_up.shape[:-1], self.dims.intermediate), dtype=self.dtype, device=self.device)
        fn = self.lib.swiglu_launch if self.sm80 else self.lib.swiglu_f16_launch
        err = fn(
            ptr(gate_up), ptr(out),
            ctypes.c_int(n_rows), ctypes.c_int(self.dims.intermediate), stream()
        )
        if err:
            raise RuntimeError(f"swiglu error {err}")
        return out

    def _linear_decode(self, x, w_dense, w_q, w_sc):
        B, K = x.shape
        if B <= 8 and (K % 512 == 0):
            M = w_q.shape[0]
            out = torch.empty((B, M), dtype=self.dtype, device=self.device)
            fn = self.lib.w8a16_gemv_bf16_launch if self.sm80 else self.lib.w8a16_gemv_f16_launch
            err = fn(ptr(x), ptr(w_q), ptr(w_sc), ptr(out), ctypes.c_int(B), ctypes.c_int(M), ctypes.c_int(K), stream())
            if err:
                raise RuntimeError(f"w8a16_gemv error {err}")
            return out
        return F.linear(x, w_dense)

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
        d = self.dims
        B, T = input_ids.shape
        self._alloc_state(B, max_len)
        st = self._state

        h = F.embedding(input_ids, self.embed)
        gdn_idx = 0
        attn_idx = 0

        for L in self.layers:
            r = h
            x = self._rmsnorm_zc(h, L["in_norm_p1"])
            if L["type"] == "linear_attention":
                proj = F.linear(x, L["in_all"])
                c_dim = d.conv_dim
                z_dim = d.lin_heads * d.lin_dv
                if self.sm80:
                    qkv = proj[..., :c_dim].contiguous()
                    z = proj[..., c_dim:c_dim + z_dim].contiguous()
                    b = proj[..., c_dim + z_dim:c_dim + z_dim + d.lin_heads].contiguous()
                    a = proj[..., c_dim + z_dim + d.lin_heads:].contiguous()
                else:
                    qkv = proj[..., :c_dim].to(torch.bfloat16).contiguous()
                    z = proj[..., c_dim:c_dim + z_dim].to(torch.bfloat16).contiguous()
                    b = proj[..., c_dim + z_dim:c_dim + z_dim + d.lin_heads].to(torch.bfloat16).contiguous()
                    a = proj[..., c_dim + z_dim + d.lin_heads:].to(torch.bfloat16).contiguous()
                qkv, new_conv = self.slots.conv1d_prefill(qkv, L["conv_w"])
                st["conv"][gdn_idx].copy_(new_conv)
                o, new_ssm = self.slots.gdn_prefill(qkv, a, b, L["A_log"], L["dt_bias"])
                st["ssm"][gdn_idx].copy_(new_ssm)
                y = self.slots.gated_rmsnorm(o.reshape(-1, d.lin_dv).contiguous(), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
                if not self.sm80:
                    y = y.half()
                out = F.linear(y.reshape(B, T, -1), L["out"])
                gdn_idx += 1
            else:
                proj = F.linear(x, L["qkv_proj"]).contiguous()
                q = torch.empty((B, d.n_heads, T, d.head_dim), dtype=self.dtype, device=self.device)
                gate = torch.empty((B, T, d.n_heads * d.head_dim), dtype=self.dtype, device=self.device)
                fn = self.lib.attn_prefill_prep_bf16_launch if self.sm80 else self.lib.attn_prefill_prep_f16_launch
                err = fn(
                    ptr(proj), ptr(L["q_norm_p1"]), ptr(L["k_norm_p1"]),
                    ptr(self.cos_tab), ptr(self.sin_tab),
                    ptr(q), ptr(gate), ptr(st["k_cache"][attn_idx]), ptr(st["v_cache"][attn_idx]),
                    ctypes.c_int(B), ctypes.c_int(T), ctypes.c_int(d.n_heads), ctypes.c_int(d.n_kv_heads),
                    ctypes.c_int(d.head_dim), ctypes.c_int(d.rotary_dim), ctypes.c_int(st["max_len"]),
                    ctypes.c_float(d.eps), stream()
                )
                if err:
                    raise RuntimeError(f"attn_prefill_prep error {err}")
                k = st["k_cache"][attn_idx][:, :, :T]
                v = st["v_cache"][attn_idx][:, :, :T]
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True, scale=d.head_dim ** -0.5)
                attn_out = attn_out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate)
                out = F.linear(attn_out, L["o"])
                attn_idx += 1

            h, x = self._add_rmsnorm_zc(r, out, L["post_norm_p1"])
            mlp_out = F.linear(self._swiglu(F.linear(x, L["gate_up"])), L["down"])
            h = h + mlp_out

        st["pos"].fill_(T)
        h_last = self._rmsnorm_zc(h[:, -1:].contiguous(), self.final_norm_p1)[:, 0]
        return F.linear(h_last, self.embed)

    def _decode_step(self):
        d = self.dims
        st = self._state
        B = st["B"]
        max_len = st["max_len"]
        pos_ptr = ptr(st["pos"])

        h = F.embedding(st["decode_in"], self.embed)  # [B, 1024]
        gdn_idx = 0
        attn_idx = 0

        for L in self.layers:
            r = h
            x = self._rmsnorm_zc(h, L["in_norm_p1"])
            if L["type"] == "linear_attention":
                proj = self._linear_decode(x, L["in_all"], L["in_all_q"], L["in_all_sc"])
                c_dim = d.conv_dim
                z_dim = d.lin_heads * d.lin_dv
                if self.sm80:
                    qkv = proj[:, :c_dim].contiguous()
                    z = proj[:, c_dim:c_dim + z_dim].contiguous()
                    b = proj[:, c_dim + z_dim:c_dim + z_dim + d.lin_heads].contiguous()
                    a = proj[:, c_dim + z_dim + d.lin_heads:].contiguous()
                else:
                    qkv = proj[:, :c_dim].to(torch.bfloat16).contiguous()
                    z = proj[:, c_dim:c_dim + z_dim].to(torch.bfloat16).contiguous()
                    b = proj[:, c_dim + z_dim:c_dim + z_dim + d.lin_heads].to(torch.bfloat16).contiguous()
                    a = proj[:, c_dim + z_dim + d.lin_heads:].to(torch.bfloat16).contiguous()
                q1 = self.slots.conv1d_decode(qkv, st["conv"][gdn_idx], L["conv_w"])
                o = self.slots.gdn_decode(q1, a, b, L["A_log"], L["dt_bias"], st["ssm"][gdn_idx])
                y = self.slots.gated_rmsnorm(o.reshape(-1, d.lin_dv), z.reshape(-1, d.lin_dv), L["norm_w"], d.eps)
                if not self.sm80:
                    y = y.half()
                out = self._linear_decode(y.reshape(B, -1), L["out"], L["out_q"], L["out_sc"])
                gdn_idx += 1
            else:
                proj = self._linear_decode(x, L["qkv_proj"], L["qkv_proj_q"], L["qkv_proj_sc"])
                attn_out = torch.empty((B, d.n_heads * d.head_dim), dtype=self.dtype, device=self.device)
                fn = self.lib.attn_decode_fused_launch if self.sm80 else self.lib.attn_decode_fused_f16_launch
                err = fn(
                    ptr(proj), ptr(L["q_norm_p1"]), ptr(L["k_norm_p1"]),
                    ptr(self.cos_tab), ptr(self.sin_tab), pos_ptr,
                    ptr(st["q_tmp"]), ptr(st["k_cache"][attn_idx]), ptr(st["v_cache"][attn_idx]),
                    ptr(attn_out),
                    ctypes.c_int(B), ctypes.c_int(d.n_heads), ctypes.c_int(d.n_kv_heads),
                    ctypes.c_int(d.head_dim), ctypes.c_int(d.rotary_dim), ctypes.c_int(max_len),
                    ctypes.c_float(d.eps), ctypes.c_float(d.head_dim ** -0.5), stream()
                )
                if err:
                    raise RuntimeError(f"attn_decode_fused error {err}")
                out = self._linear_decode(attn_out, L["o"], L["o_q"], L["o_sc"])
                attn_idx += 1

            h, x = self._add_rmsnorm_zc(r, out, L["post_norm_p1"])
            gu = self._linear_decode(x, L["gate_up"], L["gate_up_q"], L["gate_up_sc"])
            mlp_out = self._linear_decode(self._swiglu(gu), L["down"], L["down_q"], L["down_sc"])
            h = h + mlp_out

        err = self.lib.inc_pos_launch(pos_ptr, stream())
        if err:
            raise RuntimeError(f"inc_pos error {err}")
        h_norm = self._rmsnorm_zc(h, self.final_norm_p1)
        st["decode_logits"].copy_(self._linear_decode(h_norm, self.embed, self.embed_q, self.embed_sc))

    @torch.no_grad()
    def decode(self, input_ids: torch.Tensor) -> torch.Tensor:
        st = self._state
        B = st["B"]
        key = (B, st["max_len"])
        st["decode_in"].copy_(input_ids)
        if self._graph is None or self._graph_key != key:
            # Warmup once before capture
            self._decode_step()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._decode_step()
            self._graph = g
            self._graph_key = key
            # Note: _decode_step already ran once for this token!
            return st["decode_logits"]
        self._graph.replay()
        return st["decode_logits"]
