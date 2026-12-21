#!/usr/bin/env python3
"""
Exact PyTorch implementation of the Qwen4-35B-A3B MTP head (`blk.40`),
matching `llama_model_qwen4exp::graph_mtp` in:
  - vendor/llama.cpp/src/models/qwen4exp.cpp
  - vendor/llama.cpp/src/llama-graph.cpp  (build_moe_ffn, build_rope_impl)
  - vendor/llama.cpp/ggml/src/ggml-cpu/ops.cpp (GGML_ROPE_TYPE_IMROPE)

Provides:
  1. `forward_step(tok_ids, h_in, pos_ids, kv_cache=None)`
       Exact single-step / sequential prefill+draft forward matching `llama.cpp`
       for numerical parity verification.
  2. `forward_unrolled(tok_ids, h_teacher, K=4)`
       Exact EAGLE-3 parallel K-step causal rollout for distillation training,
       using O(L^2) split-prefix + self-chain attention (mathematically identical
       to sequential `forward_step` for every position and every step k=0..K-1).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from gguf_io import load_mtp_gguf


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Qwen4MTPConfig:
    n_embd: int = 2048
    hc: int = 4
    hc_rank: int = 256
    n_head: int = 16
    n_head_kv: int = 2
    head_dim: int = 256
    n_rot: int = 64
    rope_freq_base: float = 1e7
    rms_eps: float = 1e-6
    n_expert: int = 256
    n_expert_used: int = 8
    n_ff_exp: int = 512
    n_ff_shexp: int = 512
    n_vocab: int = 248320
    expert_weights_scale: float = 0.0
    blk_idx: int = 40

    @property
    def hc_dim(self) -> int:
        return self.hc * self.n_embd

    @property
    def n_head_group(self) -> int:
        assert self.n_head % self.n_head_kv == 0
        return self.n_head // self.n_head_kv

    @classmethod
    def from_gguf_meta(cls, meta: Dict[str, Any], tensors: Optional[Dict[str, torch.Tensor]] = None) -> "Qwen4MTPConfig":
        arch = str(meta.get("general.architecture", "qwen4exp"))
        p = f"{arch}."

        n_vocab = 248320
        if tensors is not None and "output.weight" in tensors:
            n_vocab = int(tensors["output.weight"].shape[0])
        elif tensors is not None and "token_embd.weight" in tensors:
            n_vocab = int(tensors["token_embd.weight"].shape[0])
        elif "tokenizer.ggml.tokens" in meta:
            n_vocab = len(meta["tokenizer.ggml.tokens"])

        block_count = int(meta.get(f"{p}block_count", 41))
        n_ff_exp_raw = meta.get(f"{p}expert_feed_forward_length", 512)
        if isinstance(n_ff_exp_raw, list):
            n_ff_exp = int(n_ff_exp_raw[-1])
        else:
            n_ff_exp = int(n_ff_exp_raw)

        return cls(
            n_embd=int(meta.get(f"{p}embedding_length", 2048)),
            hc=int(meta.get(f"{p}hyper_connection.count", 4)),
            hc_rank=int(meta.get(f"{p}hyper_connection.low_rank", 256)),
            n_head=int(meta.get(f"{p}attention.head_count", 16)),
            n_head_kv=int(meta.get(f"{p}attention.head_count_kv", 2)),
            head_dim=int(meta.get(f"{p}attention.key_length", 256)),
            n_rot=int(meta.get(f"{p}rope.dimension_count", 64)),
            rope_freq_base=float(meta.get(f"{p}rope.freq_base", 1e7)),
            rms_eps=float(meta.get(f"{p}attention.layer_norm_rms_epsilon", 1e-6)),
            n_expert=int(meta.get(f"{p}expert_count", 256)),
            n_expert_used=int(meta.get(f"{p}expert_used_count", 8)),
            n_ff_exp=n_ff_exp,
            n_ff_shexp=int(meta.get(f"{p}expert_shared_feed_forward_length", 512)),
            n_vocab=n_vocab,
            expert_weights_scale=float(meta.get(f"{p}expert_weights_scale", 0.0)),
            blk_idx=block_count - 1,
        )


# ---------------------------------------------------------------------------
# Exact GGML-compatible primitive ops
# ---------------------------------------------------------------------------

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    GGML `ggml_rms_norm(x, eps) * weight`: reduces over the last dimension in FP32.
    """
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_rms * weight.float()).to(x.dtype)


def apply_imrope(
    x: torch.Tensor,
    pos_ids: torch.Tensor,
    inv_freq: torch.Tensor,
    n_rot: int,
) -> torch.Tensor:
    """
    Apply GGML `GGML_ROPE_TYPE_IMROPE` for 1D text positions (p_t = p_h = p_w = pos).

    Verified against vendor/llama.cpp/ggml/src/ggml-cpu/ops.cpp:
      - `GGML_ROPE_TYPE_IMROPE` calls `rotate_pairs(n_dims=n_rot, n_offset=n_rot/2, scale=2)`,
        which uses NeoX half-split pairing `(j, j + n_rot/2)` on `[0 : n_rot]`!
      - With `sections = [11, 11, 10, 0]` (`sum = 32 = n_rot/2`) and `p_t = p_h = p_w = pos`,
        `indep_sects = false`, every pair `j in 0..31` receives angle
        `theta_j = pos * freq_base^(-2*j / n_rot)`.
      - Channels `[n_rot : head_dim]` (`[64 : 256]`) are passed through unchanged.

    Args:
        x:        [B, H, T, D]
        pos_ids:  [T] or [B, T] integer positions
        inv_freq: [n_rot // 2] float32 inverse frequencies
        n_rot:    number of rotary dimensions (64)
    """
    half = n_rot // 2
    if pos_ids.dim() == 1:
        # [1, 1, T, half]
        angles = pos_ids.to(dtype=torch.float32, device=x.device)[None, None, :, None] * inv_freq[None, None, None, :]
    elif pos_ids.dim() == 2:
        # [B, 1, T, half]
        angles = pos_ids.to(dtype=torch.float32, device=x.device)[:, None, :, None] * inv_freq[None, None, None, :]
    else:
        raise ValueError(f"pos_ids must be 1D or 2D, got shape {tuple(pos_ids.shape)}")

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    x_rot = x[..., :n_rot].float()
    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]

    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    y_rot = torch.cat([y0, y1], dim=-1).to(x.dtype)

    if n_rot == x.shape[-1]:
        return y_rot
    return torch.cat([y_rot, x[..., n_rot:]], dim=-1)


# ---------------------------------------------------------------------------
# Qwen4 MTP Block (`blk.40`)
# ---------------------------------------------------------------------------

class Qwen4MTPBlock(nn.Module):
    """
    Exact PyTorch nn.Module for Qwen4-35B-A3B MTP head (`blk.40`), matching
    `llama_model_qwen4exp::graph_mtp`.

    Trainable parameters (~857.3M): all `blk.40.*` weights except `blk.40.indexer.*`.
    Frozen parameters: `token_embd.weight` and `output.weight` (`requires_grad=False`).
    Note: For sequence lengths <= 2048 (`indexer.top_k = 2048`), QSA selects every causal
    token, so dense causal attention is mathematically identical to `llama.cpp` QSA.
    """

    def __init__(self, cfg: Qwen4MTPConfig) -> None:
        super().__init__()
        self.cfg = cfg

        E = cfg.n_embd
        HC = cfg.hc
        HDIM = cfg.hc_dim
        HR = cfg.hc_rank
        NH = cfg.n_head
        NKV = cfg.n_head_kv
        D = cfg.head_dim
        NE = cfg.n_expert
        FE = cfg.n_ff_exp
        FS = cfg.n_ff_shexp
        V = cfg.n_vocab

        # Frozen shared tables (copied verbatim during GGUF export)
        self.token_embd = nn.Parameter(torch.empty(V, E), requires_grad=False)
        self.output_weight = nn.Parameter(torch.empty(V, E), requires_grad=False)

        # NextN input fusion: enorm(tok_embd) + hnorm(h) -> eh_proj
        self.nextn_enorm = nn.Parameter(torch.empty(E))
        self.nextn_hnorm = nn.Parameter(torch.empty(HDIM))
        self.nextn_eh_proj = nn.Parameter(torch.empty(E, 2 * E))

        # Attention Hyper-Connection mixer
        self.hc_attn_norm = nn.Parameter(torch.empty(HDIM))
        self.hc_attn_down_inject = nn.Parameter(torch.empty(HR + HC, HDIM))
        self.hc_attn_up = nn.Parameter(torch.empty(HDIM, HR))

        # Full Attention (Q packed with output gate: [q | gate] per head)
        self.attn_q = nn.Parameter(torch.empty(NH * 2 * D, E))
        self.attn_k = nn.Parameter(torch.empty(NKV * D, E))
        self.attn_v = nn.Parameter(torch.empty(NKV * D, E))
        self.attn_q_norm = nn.Parameter(torch.empty(D))
        self.attn_k_norm = nn.Parameter(torch.empty(D))
        self.attn_output = nn.Parameter(torch.empty(E, NH * D))

        # FFN Hyper-Connection mixer
        self.hc_ffn_norm = nn.Parameter(torch.empty(HDIM))
        self.hc_ffn_down_inject = nn.Parameter(torch.empty(HR + HC, HDIM))
        self.hc_ffn_up = nn.Parameter(torch.empty(HDIM, HR))

        # MoE FFN (256 routed experts, top-8, softmax + norm_w=True)
        self.ffn_gate_inp = nn.Parameter(torch.empty(NE, E))
        self.ffn_gate_exps = nn.Parameter(torch.empty(NE, FE, E))
        self.ffn_up_exps = nn.Parameter(torch.empty(NE, FE, E))
        self.ffn_down_exps = nn.Parameter(torch.empty(NE, E, FE))

        # Shared expert with sigmoid scalar gate
        self.ffn_gate_inp_shexp = nn.Parameter(torch.empty(E))
        self.ffn_gate_shexp = nn.Parameter(torch.empty(FS, E))
        self.ffn_up_shexp = nn.Parameter(torch.empty(FS, E))
        self.ffn_down_shexp = nn.Parameter(torch.empty(E, FS))

        # NextN output head Hyper-Connection mixer (no inject)
        self.nextn_hc_head_norm = nn.Parameter(torch.empty(HDIM))
        self.nextn_hc_head_down = nn.Parameter(torch.empty(HR, HDIM))
        self.nextn_hc_head_up = nn.Parameter(torch.empty(HDIM, HR))

        # Precompute IMRoPE inverse frequencies in float64 -> float32 (exact match to powf)
        half = cfg.n_rot // 2
        idx = torch.arange(half, dtype=torch.float64)
        inv_freq = (float(cfg.rope_freq_base) ** (-2.0 * idx / float(cfg.n_rot))).to(torch.float32)
        self.register_buffer("rope_inv_freq", inv_freq, persistent=False)

    # ------------------------------------------------------------------
    # GGUF <-> PyTorch parameter mapping
    # ------------------------------------------------------------------

    def gguf_param_map(self, include_frozen: bool = False) -> Dict[str, nn.Parameter]:
        """Map exact GGUF tensor names to module Parameters."""
        b = f"blk.{self.cfg.blk_idx}."
        mapping: Dict[str, nn.Parameter] = {
            f"{b}nextn.enorm.weight": self.nextn_enorm,
            f"{b}nextn.hnorm.weight": self.nextn_hnorm,
            f"{b}nextn.eh_proj.weight": self.nextn_eh_proj,
            f"{b}hc_attn_norm.weight": self.hc_attn_norm,
            f"{b}hc_attn_down_inject.weight": self.hc_attn_down_inject,
            f"{b}hc_attn_up.weight": self.hc_attn_up,
            f"{b}attn_q.weight": self.attn_q,
            f"{b}attn_k.weight": self.attn_k,
            f"{b}attn_v.weight": self.attn_v,
            f"{b}attn_q_norm.weight": self.attn_q_norm,
            f"{b}attn_k_norm.weight": self.attn_k_norm,
            f"{b}attn_output.weight": self.attn_output,
            f"{b}hc_ffn_norm.weight": self.hc_ffn_norm,
            f"{b}hc_ffn_down_inject.weight": self.hc_ffn_down_inject,
            f"{b}hc_ffn_up.weight": self.hc_ffn_up,
            f"{b}ffn_gate_inp.weight": self.ffn_gate_inp,
            f"{b}ffn_gate_exps.weight": self.ffn_gate_exps,
            f"{b}ffn_up_exps.weight": self.ffn_up_exps,
            f"{b}ffn_down_exps.weight": self.ffn_down_exps,
            f"{b}ffn_gate_inp_shexp.weight": self.ffn_gate_inp_shexp,
            f"{b}ffn_gate_shexp.weight": self.ffn_gate_shexp,
            f"{b}ffn_up_shexp.weight": self.ffn_up_shexp,
            f"{b}ffn_down_shexp.weight": self.ffn_down_shexp,
            f"{b}nextn.hc_head_norm.weight": self.nextn_hc_head_norm,
            f"{b}nextn.hc_head_down.weight": self.nextn_hc_head_down,
            f"{b}nextn.hc_head_up.weight": self.nextn_hc_head_up,
        }
        if include_frozen:
            mapping["token_embd.weight"] = self.token_embd
            mapping["output.weight"] = self.output_weight
        return mapping

    def load_from_gguf_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        """Copy loaded float32 GGUF tensors into this module."""
        mapping = self.gguf_param_map(include_frozen=True)
        with torch.no_grad():
            for gguf_name, param in mapping.items():
                if gguf_name not in tensors:
                    raise KeyError(f"Missing required GGUF tensor: {gguf_name}")
                src = tensors[gguf_name]
                if tuple(src.shape) != tuple(param.shape):
                    if src.numel() == param.numel():
                        src = src.reshape(param.shape)
                    else:
                        raise ValueError(
                            f"Shape mismatch for {gguf_name}: GGUF has {tuple(src.shape)}, "
                            f"model expects {tuple(param.shape)}"
                        )
                param.copy_(src.to(device=param.device, dtype=param.dtype))

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.float32,
    ) -> "Qwen4MTPBlock":
        """Instantiate and load Qwen4MTPBlock directly from an MTP GGUF file."""
        meta, tensors = load_mtp_gguf(
            gguf_path,
            skip_tensors=[
                "blk.40.indexer.k_norm.weight",
                "blk.40.indexer.k_proj.weight",
                "blk.40.indexer.q_norm.weight",
                "blk.40.indexer.q_proj.weight",
            ],
        )
        cfg = Qwen4MTPConfig.from_gguf_meta(meta, tensors)
        model = cls(cfg)
        model.load_from_gguf_tensors(tensors)
        if device is not None or dtype != torch.float32:
            model = model.to(device=device, dtype=dtype)
        return model

    def to_gguf_tensors(self, include_output: bool = False) -> Dict[str, torch.Tensor]:
        """
        Return `{gguf_tensor_name: cpu_float32_tensor}` for all 26 trainable `blk.40.*`
        tensors (and optionally `"output.weight"` when `include_output=True`), ready to
        pass straight to `gguf_io.export_mtp_gguf(...)`.
        """
        out = {
            name: param.detach().to(device="cpu", dtype=torch.float32).contiguous()
            for name, param in self.gguf_param_map(include_frozen=False).items()
        }
        if include_output:
            out["output.weight"] = self.output_weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
        return out

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self) -> Tuple[int, int]:
        """Return (trainable_params, total_params)."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return trainable, total

    # ------------------------------------------------------------------
    # Core sub-blocks (1-to-1 with qwen4exp.cpp)
    # ------------------------------------------------------------------

    def _eh_fuse(self, tok_ids: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
        """
        Matches qwen4exp::graph_mtp lines 737-748:
          - h_norm: RMSNorm over ALL 8192 elements * nextn.hnorm -> view [B, T, 4, 2048]
          - e_norm: RMSNorm over 2048 elements * nextn.enorm -> broadcast [B, T, 4, 2048]
          - eh_in = cat([e_norm, h_norm], dim=-1) -> eh_proj -> res_hc [B, T, 4, 2048]
        """
        B, T = tok_ids.shape
        E = self.cfg.n_embd
        HC = self.cfg.hc

        tok_embd = F.embedding(tok_ids, self.token_embd)               # [B, T, E]
        h_norm = rms_norm(h_in, self.nextn_hnorm, self.cfg.rms_eps)    # [B, T, HC*E]
        h_norm = h_norm.view(B, T, HC, E)

        e_norm = rms_norm(tok_embd, self.nextn_enorm, self.cfg.rms_eps)  # [B, T, E]
        e_norm = e_norm.unsqueeze(-2).expand(B, T, HC, E)

        eh_in = torch.cat([e_norm, h_norm], dim=-1)                    # [B, T, HC, 2*E]
        res_hc = F.linear(eh_in, self.nextn_eh_proj)                   # [B, T, HC, E]
        return res_hc

    def _hc_mix(
        self,
        res_hc: torch.Tensor,
        w_norm: torch.Tensor,
        w_up: torch.Tensor,
        w_down_inject: Optional[torch.Tensor] = None,
        w_down: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Matches qwen4exp::graph::build_hc_mix (lines 409-478):
          - Grouped RMSNorm per stream (dim=-1 of size 2048) * w_norm.view(4, 2048)
          - Flatten to 8192 -> linear(w_down_inject or w_down) * (1/hc)
          - lo = silu(lo), gate = linear(lo, w_up)
          - mixed = (xn_flat * sigmoid(gate)).view(B, T, hc, n_embd).mean(dim=-2)
        """
        B, T, HC, E = res_hc.shape
        inv_hc = 1.0 / float(HC)

        xn = rms_norm(res_hc, w_norm.view(HC, E), self.cfg.rms_eps)    # [B, T, HC, E]
        xn_flat = xn.reshape(B, T, HC * E)

        if w_down_inject is not None:
            lo_inject = F.linear(xn_flat, w_down_inject) * inv_hc      # [B, T, HR + HC]
            lo = F.silu(lo_inject[..., : self.cfg.hc_rank])            # [B, T, HR]
            inject: Optional[torch.Tensor] = lo_inject[..., self.cfg.hc_rank :]  # [B, T, HC]
        else:
            assert w_down is not None
            lo = F.silu(F.linear(xn_flat, w_down) * inv_hc)            # [B, T, HR]
            inject = None

        gate = F.linear(lo, w_up)                                      # [B, T, HC*E]
        gated = (xn_flat * torch.sigmoid(gate)).view(B, T, HC, E)
        mixed = gated.mean(dim=-2)                                     # [B, T, E]
        return mixed, inject

    @staticmethod
    def _hc_combine(res_hc: torch.Tensor, block_out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        """
        Matches qwen4exp::graph::build_hc_combine (lines 480-514):
          res_hc + block_out.unsqueeze(-2) * (2.0 * sigmoid(inject)).unsqueeze(-1)
        """
        w = 2.0 * torch.sigmoid(inject)                                # [B, T, HC]
        return res_hc + block_out.unsqueeze(-2) * w.unsqueeze(-1)

    def _project_qkv_gate(
        self,
        cur: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Matches qwen4exp::graph::build_layer_attn Q/K/V/gate projection, Q/K RMSNorm, and IMRoPE.
        Returns:
          q:    [B, n_head,    T, head_dim]
          k:    [B, n_head_kv, T, head_dim]
          v:    [B, n_head_kv, T, head_dim]
          gate: [B, T, n_head, head_dim]
        """
        B, T, _ = cur.shape
        NH = self.cfg.n_head
        NKV = self.cfg.n_head_kv
        D = self.cfg.head_dim

        q_full = F.linear(cur, self.attn_q).view(B, T, NH, 2 * D)
        q = q_full[..., :D]                                            # [B, T, NH, D]
        gate = q_full[..., D:]                                         # [B, T, NH, D]

        q = rms_norm(q, self.attn_q_norm, self.cfg.rms_eps)
        k = F.linear(cur, self.attn_k).view(B, T, NKV, D)
        k = rms_norm(k, self.attn_k_norm, self.cfg.rms_eps)
        v = F.linear(cur, self.attn_v).view(B, T, NKV, D)

        # Transpose to [B, H, T, D] for RoPE + attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_imrope(q, pos_ids, self.rope_inv_freq, self.cfg.n_rot)
        k = apply_imrope(k, pos_ids, self.rope_inv_freq, self.cfg.n_rot)

        return q, k, v, gate

    def _attn_gate_out(self, attn_out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """
        attn_out: [B, n_head, T, head_dim]
        gate:     [B, T, n_head, head_dim]
        Returns:  [B, T, n_embd]
        """
        B, NH, T, D = attn_out.shape
        out = attn_out.transpose(1, 2) * torch.sigmoid(gate)           # [B, T, NH, D]
        out = out.reshape(B, T, NH * D)
        return F.linear(out, self.attn_output)                         # [B, T, E]

    def _expand_kv(self, kv: torch.Tensor) -> torch.Tensor:
        """Expand KV heads [B, n_head_kv, ...] -> [B, n_head, ...] via group repetition."""
        g = self.cfg.n_head_group
        if g == 1:
            return kv
        return kv.repeat_interleave(g, dim=1)

    def _ffn(self, cur: torch.Tensor) -> torch.Tensor:
        """
        Matches qwen4exp::graph::build_layer_ffn + llama-graph.cpp::build_moe_ffn:
          - Router: softmax over 256 logits, top-8, norm_w=True (sum clamped >= 2^-14)
          - Fast token-sorted grouped expert dispatch (only runs GEMMs for active experts)
          - Shared expert: down(silu(gate(x)) * up(x)) * sigmoid(dot(x, ffn_gate_inp_shexp))
        """
        B, T, E = cur.shape
        N = B * T
        if N == 0:
            return cur

        x_flat = cur.reshape(N, E)
        K_exp = self.cfg.n_expert_used

        # Router (compute softmax & normalization in FP32 for exact parity with llama.cpp)
        router_logits = F.linear(x_flat, self.ffn_gate_inp)            # [N, n_expert]
        probs = F.softmax(router_logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=K_exp, dim=-1)          # [N, K_exp]

        # norm_w=True: llama-graph.cpp line 2745 clamps weights_sum to min F16 normal (2^-14)
        denom = topk_w.sum(dim=-1, keepdim=True).clamp(min=6.103515625e-5)
        topk_w = topk_w / denom
        if self.cfg.expert_weights_scale not in (0.0, 1.0):
            topk_w = topk_w * self.cfg.expert_weights_scale
        topk_w = topk_w.to(x_flat.dtype)

        # Vectorized token-sorted grouped expert dispatch:
        # Sort all (token, expert) pairs by expert ID, then execute all 256 experts in
        # 3 fused batched GEMMs (`torch.bmm`). Avoids PyTorch `SelectBackward0` per-expert
        # 1 GB zero-fill allocations (100x faster backward than `for e: self.w[e]`).
        flat_exp = topk_idx.reshape(-1)                                # [M] where M = N * K_exp
        flat_tok = torch.arange(N, device=x_flat.device).unsqueeze(1).expand(N, K_exp).reshape(-1)
        flat_w = topk_w.reshape(-1)                                    # [M]

        M = flat_exp.shape[0]
        order = torch.argsort(flat_exp, stable=True)
        sorted_exp = flat_exp[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        NE = self.cfg.n_expert
        counts = torch.bincount(sorted_exp, minlength=NE)              # [NE]
        max_c = int(counts.max().item())

        if N <= 8 or max_c > 512:
            # Tiny decode/parity batches (N <= 8) or pathological single-expert routing:
            # use `unbind(0)` (single UnbindBackward stack, zero SelectBackward0 overhead)
            gate_w = self.ffn_gate_exps.unbind(0)
            up_w = self.ffn_up_exps.unbind(0)
            down_w = self.ffn_down_exps.unbind(0)
            active_exps = torch.nonzero(counts, as_tuple=False).squeeze(-1).tolist()
            counts_list = counts.tolist()

            chunks: List[torch.Tensor] = []
            cursor = 0
            for e in active_exps:
                c = counts_list[e]
                end = cursor + c
                x_e = x_flat[sorted_tok[cursor:end]]                   # [c, E]
                g_e = F.linear(x_e, gate_w[e])                         # [c, FE]
                u_e = F.linear(x_e, up_w[e])                           # [c, FE]
                h_e = F.silu(g_e) * u_e
                out_e = F.linear(h_e, down_w[e])                       # [c, E]
                chunks.append(out_e * sorted_w[cursor:end].to(out_e.dtype).unsqueeze(-1))
                cursor = end
            all_out = torch.cat(chunks, dim=0)
        else:
            # Fast padded batched GEMM path: 3 single bmm launches for all 256 experts!
            # Compute within-expert slot index [0 .. counts[e]-1] without any Python loop.
            starts = torch.cumsum(counts, dim=0) - counts              # [NE]
            slot_idx = torch.arange(M, device=x_flat.device) - starts[sorted_exp]  # [M]

            # Gather into padded [NE, max_c, E] buffer (padded slots stay 0 -> exact zero grad)
            x_gathered = x_flat[sorted_tok]                            # [M, E]
            x_pad = x_flat.new_zeros((NE, max_c, E))
            x_pad[sorted_exp, slot_idx] = x_gathered

            # Match autocast dtype if active (torch.bmm doesn't auto-cast like F.linear)
            bmm_dtype = torch.get_autocast_dtype(x_flat.device.type) if torch.is_autocast_enabled(x_flat.device.type) else x_flat.dtype
            xp = x_pad.to(bmm_dtype)
            wg = self.ffn_gate_exps.to(bmm_dtype).transpose(1, 2)      # [NE, E, FE]
            wu = self.ffn_up_exps.to(bmm_dtype).transpose(1, 2)        # [NE, E, FE]
            wd = self.ffn_down_exps.to(bmm_dtype).transpose(1, 2)      # [NE, FE, E]

            g_pad = torch.bmm(xp, wg)                                  # [NE, max_c, FE]
            u_pad = torch.bmm(xp, wu)                                  # [NE, max_c, FE]
            h_pad = F.silu(g_pad) * u_pad                              # [NE, max_c, FE]
            o_pad = torch.bmm(h_pad, wd)                               # [NE, max_c, E]

            all_out = o_pad[sorted_exp, slot_idx] * sorted_w.to(o_pad.dtype).unsqueeze(-1)

        moe_out = torch.zeros(N, E, device=x_flat.device, dtype=all_out.dtype).index_add(0, sorted_tok, all_out)

        # Shared expert + sigmoid scalar gate
        sg = F.linear(x_flat, self.ffn_gate_shexp)                     # [N, FS]
        su = F.linear(x_flat, self.ffn_up_shexp)                       # [N, FS]
        shexp = F.linear(F.silu(sg) * su, self.ffn_down_shexp)         # [N, E]
        shared_gate = torch.sigmoid(F.linear(x_flat, self.ffn_gate_inp_shexp.unsqueeze(0)))  # [N, 1]

        return (moe_out + shexp * shared_gate).view(B, T, E)

    def _head_mix(self, res_hc: torch.Tensor) -> torch.Tensor:
        """Final HC head mixer: [B, T, hc, n_embd] -> [B, T, n_embd]."""
        head_out, _ = self._hc_mix(
            res_hc,
            w_norm=self.nextn_hc_head_norm,
            w_up=self.nextn_hc_head_up,
            w_down=self.nextn_hc_head_down,
        )
        return head_out

    def compute_logits(self, head_out: torch.Tensor, chunk_size: Optional[int] = None) -> torch.Tensor:
        """
        Project `head_out` [..., n_embd] through frozen `output.weight` [n_vocab, n_embd].
        Optionally chunks along the flattened token dimension for low-VRAM training.
        """
        if chunk_size is None:
            return F.linear(head_out, self.output_weight)
        orig_shape = head_out.shape[:-1]
        flat = head_out.reshape(-1, self.cfg.n_embd)
        outs = [
            F.linear(flat[i : i + chunk_size], self.output_weight)
            for i in range(0, flat.shape[0], chunk_size)
        ]
        return torch.cat(outs, dim=0).view(*orig_shape, self.cfg.n_vocab)

    # ------------------------------------------------------------------
    # Forward 1: Sequential step / prefill (for exact llama.cpp parity)
    # ------------------------------------------------------------------

    def forward_step(
        self,
        tok_ids: torch.Tensor,
        h_in: torch.Tensor,
        pos_ids: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Sequential forward pass matching `qwen4exp::graph_mtp` (`blk.40`).

        Args:
            tok_ids:  [B, T] int64 token ids
            h_in:     [B, T, 8192] float hidden state (target h_nextn or prior MTP h_out)
            pos_ids:  [T] or [B, T] int64 RoPE positions
            kv_cache: Optional (k_past, v_past), each [B, n_head_kv, S_past, head_dim]
            return_logits: If False, returns `head_out` ([B, T, 2048]) instead of vocab logits?
                           When True (default), returns full vocab logits [B, T, n_vocab].
                           When False, returns None for logits (saves 248k matmul).

        Returns:
            (logits, h_out, new_kv_cache) where:
              - logits:       [B, T, n_vocab] (or None if return_logits=False)
              - h_out:        [B, T, 8192] (`t_h_nextn`, fed as `h_in` to next draft step)
              - new_kv_cache: (k_full, v_full), each [B, n_head_kv, S_past + T, head_dim]
        """
        B, T = tok_ids.shape
        scale = 1.0 / math.sqrt(float(self.cfg.head_dim))

        # 1. Input fusion
        res_hc = self._eh_fuse(tok_ids, h_in)                          # [B, T, HC, E]

        # 2. Attention HC mix + GQA causal attention + HC combine
        attn_in, attn_inject = self._hc_mix(
            res_hc,
            w_norm=self.hc_attn_norm,
            w_up=self.hc_attn_up,
            w_down_inject=self.hc_attn_down_inject,
        )
        assert attn_inject is not None

        q, k_new, v_new, gate = self._project_qkv_gate(attn_in, pos_ids)

        if kv_cache is not None:
            k_past, v_past = kv_cache
            k_full = torch.cat([k_past, k_new], dim=2)
            v_full = torch.cat([v_past, v_new], dim=2)
            s_past = k_past.shape[2]
        else:
            k_full, v_full = k_new, v_new
            s_past = 0

        k_exp = self._expand_kv(k_full)                                # [B, NH, S_total, D]
        v_exp = self._expand_kv(v_full)

        if T == 1:
            # Single query token attends to all S_past + 1 keys (no mask needed)
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=scale)
        elif s_past == 0:
            # Pure causal prefill
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=scale)
        else:
            # Chunked continuation: query r attends to keys 0 .. s_past + r
            s_total = s_past + T
            q_pos = torch.arange(s_past, s_total, device=q.device)[:, None]
            k_pos = torch.arange(s_total, device=q.device)[None, :]
            attn_mask = k_pos <= q_pos                                 # [T, s_total] bool
            attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_mask, scale=scale)

        attn_proj = self._attn_gate_out(attn_out, gate)                # [B, T, E]
        res_hc = self._hc_combine(res_hc, attn_proj, attn_inject)

        # 3. FFN HC mix + MoE + shared expert + HC combine
        ffn_in, ffn_inject = self._hc_mix(
            res_hc,
            w_norm=self.hc_ffn_norm,
            w_up=self.hc_ffn_up,
            w_down_inject=self.hc_ffn_down_inject,
        )
        assert ffn_inject is not None
        ffn_out = self._ffn(ffn_in)
        res_hc = self._hc_combine(res_hc, ffn_out, ffn_inject)

        # 4. NextN hidden output & LM head
        h_out = res_hc.reshape(B, T, self.cfg.hc_dim)                  # [B, T, 8192]
        logits: Optional[torch.Tensor] = None
        if return_logits:
            head_out = self._head_mix(res_hc)                          # [B, T, 2048]
            logits = self.compute_logits(head_out)                     # [B, T, n_vocab]

        return logits, h_out, (k_full, v_full)

    # ------------------------------------------------------------------
    # Forward 2: EAGLE-3 parallel K-step causal rollout (for training)
    # ------------------------------------------------------------------

    def forward_unrolled(
        self,
        tok_ids: torch.Tensor,
        h_teacher: torch.Tensor,
        K: int = 4,
        pos_offset: int = 1,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Exact EAGLE-3 parallel K-step causal rollout for distillation training.

        Given `tok_ids [B, T]` and `h_teacher [B, T, 8192]` (where `h_teacher[:, t]` is
        the target model's `h_nextn` after `tok_ids[:, 0..t]`):
          Let `L = T - K` (requires `T > K`).
          - Step k = 0:
              Input:  `(tok_ids[:, 1 : L+1], h_teacher[:, 0 : L])`, RoPE pos `pos_offset .. pos_offset+L-1`
              Predicts `tok[t+2]` for each prefix index `t in 0..L-1`.
              Standard causal SDPA over `K_0, V_0 [B, 2, L, 256]`.
          - Step k >= 1 (k = 1 .. K-1):
              Input:  `(tok_ids[:, 1+k : L+1+k], h_out_{k-1})`, RoPE pos `pos_offset+k .. pos_offset+L-1+k`
              Predicts `tok[t+2+k]` for each prefix index `t in 0..L-1`.
              Query `i` attends to `K_0[0..i]` (causal prefix) PLUS its own draft chain
              `K_1[i], ..., K_k[i]`! Computed via exact O(L^2) split-prefix + self-chain
              joint softmax (NOT O(k*L^2)), mathematically identical to sequential drafting.

        Returns:
            (head_outs_list, h_outs_list):
              - head_outs_list: list of K tensors of shape [B, L, n_embd] (pre-LM-head)
              - h_outs_list:    list of K tensors of shape [B, L, 8192]
        """
        B, T = tok_ids.shape
        if K < 1:
            raise ValueError(f"K must be >= 1, got {K}")
        L = T - K
        if L < 1:
            raise ValueError(f"Sequence length T={T} must be strictly greater than K={K}")

        device = tok_ids.device
        scale = 1.0 / math.sqrt(float(self.cfg.head_dim))

        head_outs: List[torch.Tensor] = []
        h_outs: List[torch.Tensor] = []

        # Saved KV states across steps:
        # k0_exp, v0_exp: [B, NH, L, D] from step k=0
        # self_ks, self_vs: lists of [B, NKV, L, D] for k=1..K-1
        k0_exp: Optional[torch.Tensor] = None
        v0_exp: Optional[torch.Tensor] = None
        self_ks: List[torch.Tensor] = []
        self_vs: List[torch.Tensor] = []

        # Upper-triangular causal mask for step k >= 1: mask out j > i
        causal_upper_mask: Optional[torch.Tensor] = None
        if K > 1:
            causal_upper_mask = torch.triu(
                torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1
            )

        h_curr = h_teacher[:, :L, :]                                   # [B, L, 8192]

        for k in range(K):
            tok_k = tok_ids[:, 1 + k : L + 1 + k]                      # [B, L]
            pos_k = torch.arange(pos_offset + k, pos_offset + L + k, device=device, dtype=torch.long)

            # 1. Input fusion
            res_hc = self._eh_fuse(tok_k, h_curr)                      # [B, L, HC, E]

            # 2. Attention HC mix + QKV/gate projection + RoPE
            attn_in, attn_inject = self._hc_mix(
                res_hc,
                w_norm=self.hc_attn_norm,
                w_up=self.hc_attn_up,
                w_down_inject=self.hc_attn_down_inject,
            )
            assert attn_inject is not None
            q, k_new, v_new, gate = self._project_qkv_gate(attn_in, pos_k)

            if k == 0:
                k0_exp = self._expand_kv(k_new)                        # [B, NH, L, D]
                v0_exp = self._expand_kv(v_new)                        # [B, NH, L, D]
                # FlashAttention fast path for step 0
                attn_out = F.scaled_dot_product_attention(
                    q, k0_exp, v0_exp, is_causal=True, scale=scale
                )
            else:
                assert k0_exp is not None and v0_exp is not None and causal_upper_mask is not None
                self_ks.append(k_new)
                self_vs.append(v_new)

                # [B, NKV, L, k, D] -> GQA expand -> [B, NH, L, k, D]
                k_self = self._expand_kv(torch.stack(self_ks, dim=3))
                v_self = self._expand_kv(torch.stack(self_vs, dim=3))

                # O(L^2) exact joint attention over K_0[0..i] U {K_1[i], ..., K_k[i]}
                scores_0 = torch.matmul(q, k0_exp.transpose(-2, -1)) * scale        # [B, NH, L, L]
                scores_0 = scores_0.masked_fill(causal_upper_mask, float("-inf"))
                scores_self = torch.einsum("bhld,bhlkd->bhlk", q, k_self) * scale   # [B, NH, L, k]

                scores_all = torch.cat([scores_0, scores_self], dim=-1)             # [B, NH, L, L + k]
                probs_all = F.softmax(scores_all.float(), dim=-1).to(v0_exp.dtype)

                out_0 = torch.matmul(probs_all[..., :L], v0_exp)                    # [B, NH, L, D]
                out_self = torch.einsum("bhlk,bhlkd->bhld", probs_all[..., L:], v_self)
                attn_out = out_0 + out_self

            attn_proj = self._attn_gate_out(attn_out, gate)            # [B, L, E]
            res_hc = self._hc_combine(res_hc, attn_proj, attn_inject)

            # 3. FFN HC mix + MoE + shared expert + HC combine
            ffn_in, ffn_inject = self._hc_mix(
                res_hc,
                w_norm=self.hc_ffn_norm,
                w_up=self.hc_ffn_up,
                w_down_inject=self.hc_ffn_down_inject,
            )
            assert ffn_inject is not None
            ffn_out = self._ffn(ffn_in)
            res_hc = self._hc_combine(res_hc, ffn_out, ffn_inject)

            # 4. Save hidden state for next rollout step & compute pre-LM-head features
            h_out = res_hc.reshape(B, L, self.cfg.hc_dim)              # [B, L, 8192]
            head_out = self._head_mix(res_hc)                          # [B, L, 2048]

            h_outs.append(h_out)
            head_outs.append(head_out)
            h_curr = h_out

        return head_outs, h_outs
