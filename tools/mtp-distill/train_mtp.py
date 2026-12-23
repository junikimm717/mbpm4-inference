#!/usr/bin/env python3
"""Multi-GPU PyTorch DDP / single-GPU distillation trainer for Qwen4-35B-A3B MTP head (blk.40).

Distills the MTP head (`mtp-Qwen4-35B-A3B-Q8_0.gguf`) onto teacher hidden states and exact
full-vocab top-K probability distributions extracted from the 2-bit AD-IQ2_XS target model
by `teacher_extract --mode extract`.

============================================================================
INDEXING CONVENTION (1-to-1 with teacher_extract.cpp and mtp_model.py)
============================================================================
Each training sequence has length T = seq_len (e.g. 512):
  - tokens[t]    : input token ID at position t (t = 0..T-1)
  - h_teacher[t] : target model `h_nextn` AFTER processing tokens[0..t] (width 8192)
  - P_teacher[t] : exact full-vocab target distribution AFTER processing tokens[0..t],
                   predicting `tokens[t+1]` (stored as top-64 exact probs, NOT renormalized)

`model.forward_unrolled(tokens, h_teacher, K=4)` returns `(head_outs, h_outs)` of length K,
each tensor having sequence length L = T - K (e.g. 508):
  - Step k=0 (pos t+1): input (tokens[:, t+1], h_teacher[:, t])  -> predicts tokens[:, t+2]
                        -> supervised by P_teacher[:, 1 : 1+L] and h_teacher[:, 1 : 1+L]
  - Step k=1 (pos t+2): input (tokens[:, t+2], h_out_0[:, t])    -> predicts tokens[:, t+3]
                        -> supervised by P_teacher[:, 2 : 2+L] and h_teacher[:, 2 : 2+L]
  - Step k=2 (pos t+3): input (tokens[:, t+3], h_out_1[:, t])    -> predicts tokens[:, t+4]
                        -> supervised by P_teacher[:, 3 : 3+L] and h_teacher[:, 3 : 3+L]
  - Step k=3 (pos t+4): input (tokens[:, t+4], h_out_2[:, t])    -> predicts tokens[:, t+5]
                        -> supervised by P_teacher[:, 4 : 4+L] and h_teacher[:, 4 : 4+L]

In general, step k in {0..K-1} aligns with slice `[:, 1 + k : 1 + k + L]` of `top_ids`,
`top_probs`, and `h_teacher`.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

# Ensure sibling imports work regardless of CWD
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from gguf_io import export_mtp_gguf
from mtp_model import Qwen4MTPBlock


# ---------------------------------------------------------------------------
# Binary shard reader (matches ShardHeader in teacher_extract.cpp)
# ---------------------------------------------------------------------------

SHARD_MAGIC = b"Q4MTPD01"
SHARD_HEADER_FMT = "<8sIIIIII8I"
SHARD_HEADER_SIZE = struct.calcsize(SHARD_HEADER_FMT)
assert SHARD_HEADER_SIZE == 64


class ShardMeta:
    __slots__ = (
        "path",
        "seq_len",
        "n_seqs",
        "top_k",
        "n_embd_nextn",
        "n_vocab",
        "off_tokens",
        "off_h",
        "off_top_ids",
        "off_top_probs",
        "off_top_mass",
    )

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path, "rb") as f:
            raw = f.read(SHARD_HEADER_SIZE)
        if len(raw) != SHARD_HEADER_SIZE:
            raise ValueError(f"Truncated shard header in {path}")
        unpacked = struct.unpack(SHARD_HEADER_FMT, raw)
        magic, version, seq_len, n_seqs, top_k, n_embd_nextn, n_vocab = unpacked[:7]
        if magic != SHARD_MAGIC or version != 1:
            raise ValueError(f"Invalid shard magic/version in {path}: {magic!r} v{version}")
        self.seq_len = int(seq_len)
        self.n_seqs = int(n_seqs)
        self.top_k = int(top_k)
        self.n_embd_nextn = int(n_embd_nextn)
        self.n_vocab = int(n_vocab)

        n_pos = self.n_seqs * self.seq_len
        off = SHARD_HEADER_SIZE
        self.off_tokens = off
        off += n_pos * 4
        self.off_h = off
        off += n_pos * self.n_embd_nextn * 2
        self.off_top_ids = off
        off += n_pos * self.top_k * 4
        self.off_top_probs = off
        off += n_pos * self.top_k * 2
        self.off_top_mass = off
        off += n_pos * 2

        actual_size = os.path.getsize(path)
        if actual_size < off:
            raise ValueError(f"Shard {path} size {actual_size} < expected {off}")


class TeacherShardDataset(Dataset):
    """Zero-copy memmap dataset over `shard_*_chunk_*.bin` files."""

    def __init__(self, shard_dir: str, max_seqs: int = 0) -> None:
        paths = sorted(glob.glob(os.path.join(shard_dir, "shard_*_chunk_*.bin")))
        if not paths:
            # Also allow passing any *.bin directly if named differently
            paths = sorted(glob.glob(os.path.join(shard_dir, "*.bin")))
        if not paths:
            raise FileNotFoundError(f"No teacher shard .bin files found in {shard_dir}")

        self.shards: List[ShardMeta] = []
        self.index: List[Tuple[int, int]] = []  # (shard_idx, local_seq_idx)

        for p in paths:
            meta = ShardMeta(p)
            if self.shards:
                ref = self.shards[0]
                if (meta.seq_len, meta.top_k, meta.n_embd_nextn) != (
                    ref.seq_len,
                    ref.top_k,
                    ref.n_embd_nextn,
                ):
                    raise ValueError(f"Inconsistent shard geometry in {p}")
            sidx = len(self.shards)
            self.shards.append(meta)
            for local_i in range(meta.n_seqs):
                self.index.append((sidx, local_i))
                if max_seqs > 0 and len(self.index) >= max_seqs:
                    break
            if max_seqs > 0 and len(self.index) >= max_seqs:
                break

        self.seq_len = self.shards[0].seq_len
        self.top_k = self.shards[0].top_k
        self.n_embd_nextn = self.shards[0].n_embd_nextn
        self.n_vocab = self.shards[0].n_vocab

        # Per-worker lazy memmap handles (never pickled across fork/spawn)
        self._mmaps: Dict[int, Tuple[np.memmap, ...]] = {}

    def _get_mmaps(self, sidx: int) -> Tuple[np.memmap, ...]:
        mm = self._mmaps.get(sidx)
        if mm is not None:
            return mm
        m = self.shards[sidx]
        mm = (
            np.memmap(m.path, dtype=np.int32, mode="r", offset=m.off_tokens, shape=(m.n_seqs, m.seq_len)),
            np.memmap(m.path, dtype=np.float16, mode="r", offset=m.off_h, shape=(m.n_seqs, m.seq_len, m.n_embd_nextn)),
            np.memmap(m.path, dtype=np.int32, mode="r", offset=m.off_top_ids, shape=(m.n_seqs, m.seq_len, m.top_k)),
            np.memmap(m.path, dtype=np.float16, mode="r", offset=m.off_top_probs, shape=(m.n_seqs, m.seq_len, m.top_k)),
            np.memmap(m.path, dtype=np.float16, mode="r", offset=m.off_top_mass, shape=(m.n_seqs, m.seq_len)),
        )
        self._mmaps[sidx] = mm
        return mm

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sidx, local_i = self.index[idx]
        mm_tok, mm_h, mm_ids, mm_probs, mm_mass = self._get_mmaps(sidx)
        return {
            "tokens": torch.from_numpy(np.array(mm_tok[local_i], dtype=np.int64, copy=True)),
            "h_nextn": torch.from_numpy(np.array(mm_h[local_i], dtype=np.float16, copy=True)),
            "top_ids": torch.from_numpy(np.array(mm_ids[local_i], dtype=np.int64, copy=True)),
            "top_probs": torch.from_numpy(np.array(mm_probs[local_i], dtype=np.float16, copy=True)),
            "top_mass": torch.from_numpy(np.array(mm_mass[local_i], dtype=np.float16, copy=True)),
        }


# ---------------------------------------------------------------------------
# Sampler-matched teacher distribution (matches serve.sh top_k=20, top_p=0.95)
# ---------------------------------------------------------------------------

def build_sampler_matched_probs(
    top_probs: torch.Tensor,      # [..., K] descending exact full-vocab teacher probs
    top_k: int = 20,
    top_p: float = 0.95,
    blend: float = 0.65,
) -> torch.Tensor:
    """Compute exact `blend * P_sampled + (1 - blend) * P_raw` on GPU.

    `P_sampled` truncates the stored descending top-K distribution at `top_k`,
    renormalizes, applies nucleus (`top_p`) truncation keeping at least rank-0,
    and renormalizes again — matching llama.cpp's top-k -> top-p sampler chain.
    When `blend <= 0.0`, returns exact v1 raw `top_probs.float()` unchanged.
    """
    p_raw = top_probs.float().clamp(min=0.0)
    if blend <= 0.0:
        return p_raw

    K = p_raw.shape[-1]
    k_eff = min(max(1, int(top_k)), K)
    p_k = p_raw[..., :k_eff]
    p_k_norm = p_k / p_k.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    if top_p < 0.9999:
        cum_excl = torch.cumsum(p_k_norm, dim=-1) - p_k_norm
        keep = cum_excl < float(top_p)
        keep[..., 0] = True  # always keep at least top-1 token
        p_nuc = torch.where(keep, p_k_norm, torch.zeros_like(p_k_norm))
        p_nuc = p_nuc / p_nuc.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    else:
        p_nuc = p_k_norm

    if k_eff == K:
        p_sampled = p_nuc
    else:
        p_sampled = torch.zeros_like(p_raw)
        p_sampled[..., :k_eff] = p_nuc

    if blend >= 1.0:
        return p_sampled
    return float(blend) * p_sampled + (1.0 - float(blend)) * p_raw


# ---------------------------------------------------------------------------
# Memory-constant O(chunk_size * V) exact full-vocab sparse CE + JSD autograd
# ---------------------------------------------------------------------------

class _ChunkedSparseCEFn(torch.autograd.Function):
    """Exact full-vocab CE + optional Jensen-Shannon Divergence against sparse top-K teacher probs.

    For each token n (n = 0..N-1) with pre-LM-head feature x_n [E], output_weight W [V, E]
    (frozen OR unfrozen!), teacher top-K token ids I_n [K], and sparse teacher probs P_n [K]
    with total mass m_n = sum_j P_{n,j}:
        z_n = x_n @ W^T                                       (full-vocab logits [V])
        Q_n = softmax(z_n)                                    (full-vocab student probs [V])

        CE_n  = - sum_{j=1..K} P_{n,j} * log Q_{n, I_{n,j}}
        JSD_n = 0.5 * KL(P_hat_n || M_n) + 0.5 * KL(Q_n || M_n)
                where P_hat_n = P_n / m_n (sums to 1 on support I_n) and M_n = 0.5 * (P_hat_n + Q_n).

    Exact full-vocab closed form for JSD (every v not in I_n has P_hat_v = 0 -> M_v = 0.5 * Q_v,
    contributing 0.5 * Q_v * log(2)):
        JSD_n = log(2) - 0.5 * sum_{j: P_hat_{n,j} > 0} [
                    P_hat_{n,j} * softplus(log Q_{n,I_{n,j}} - log P_hat_{n,j})
                  + Q_{n,I_{n,j}} * softplus(log P_hat_{n,j} - log Q_{n,I_{n,j}})
                ]

    Exact closed-form gradient w.r.t. full-vocab logits z_n:
        dCE_n  / dz_{n,v} = m_n * Q_{n,v} - P_{n,v}
        dJSD_n / dz_{n,v} = Q_{n,v} * (Delta_{n,v} - bar_Delta_n)
            where Delta_{n,v} = -0.5 * softplus(log P_hat_{n,v} - log Q_{n,v}) if P_hat_{n,v} > 0 else 0,
                  bar_Delta_n = sum_{j=1..K} Q_{n, I_{n,j}} * Delta_{n, I_{n,j}}.

    Combining CE + jsd_weight * JSD requires ZERO extra [C, V] allocations:
        grad_z = Q * (m - jsd_weight * bar_Delta) + scatter_add(I, -P + jsd_weight * Q_I * Delta_I)

    When `w_out.requires_grad` is True (`--unfreeze-lm-head`), accumulates `grad_w_out += grad_z^T @ xc`
    chunk-by-chunk in FP32 with peak VRAM O(chunk_size * V).
    """

    @staticmethod
    def forward(
        ctx,
        x_flat: torch.Tensor,         # [N, E]
        w_out: torch.Tensor,          # [V, E] (frozen or trainable)
        top_ids: torch.Tensor,        # [N, K] int64
        top_probs: torch.Tensor,      # [N, K] float32
        chunk_size: int,
        jsd_weight: float,
        use_bf16: bool,
    ) -> torch.Tensor:
        N = x_flat.shape[0]
        ctx.save_for_backward(x_flat, w_out, top_ids, top_probs)
        ctx.chunk_size = chunk_size
        ctx.jsd_weight = float(jsd_weight)
        ctx.use_bf16 = bool(use_bf16)

        total_loss = torch.zeros((), device=x_flat.device, dtype=torch.float32)
        w_mat = w_out.to(torch.bfloat16) if (use_bf16 and w_out.dtype != torch.bfloat16) else w_out
        w_dtype = w_mat.dtype
        log2 = math.log(2.0)

        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                xc = x_flat[start:end].to(w_dtype)
                ic = top_ids[start:end]
                pc = top_probs[start:end].float()

                logits = F.linear(xc, w_mat).float()   # [C, V] in FP32
                lse = torch.logsumexp(logits, dim=-1)  # [C]
                gathered = logits.gather(-1, ic)       # [C, K]
                logq = gathered - lse.unsqueeze(-1)    # [C, K]
                ce_chunk = -(pc * logq).sum()

                if jsd_weight > 0.0:
                    mass = pc.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                    p_hat = pc / mass
                    p_pos = p_hat > 0.0
                    logp = torch.log(p_hat.clamp(min=1e-30))
                    q_k = torch.exp(logq)
                    term_p = torch.where(p_pos, p_hat * F.softplus(logq - logp), torch.zeros_like(p_hat))
                    term_q = torch.where(p_pos, q_k * F.softplus(logp - logq), torch.zeros_like(q_k))
                    jsd_tok = log2 - 0.5 * (term_p + term_q).sum(dim=-1)
                    total_loss += ce_chunk + float(jsd_weight) * jsd_tok.sum()
                else:
                    total_loss += ce_chunk

        return total_loss / float(N)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_flat, w_out, top_ids, top_probs = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        jsd_weight = ctx.jsd_weight
        use_bf16 = ctx.use_bf16
        N = x_flat.shape[0]

        need_grad_x = bool(ctx.needs_input_grad[0])
        need_grad_w = bool(ctx.needs_input_grad[1])

        grad_x = torch.empty_like(x_flat) if need_grad_x else None
        grad_w = torch.zeros(w_out.shape, device=w_out.device, dtype=torch.float32) if need_grad_w else None

        w_mat = w_out.to(torch.bfloat16) if (use_bf16 and w_out.dtype != torch.bfloat16) else w_out
        w_dtype = w_mat.dtype
        scale = grad_output.float() / float(N)

        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                xc = x_flat[start:end].to(w_dtype)
                ic = top_ids[start:end]
                pc = top_probs[start:end].float()

                logits = F.linear(xc, w_mat).float()              # [C, V]
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)  # [C, 1]
                probs_s = torch.exp(logits - lse)                 # [C, V]
                mass = pc.sum(dim=-1, keepdim=True)               # [C, 1]

                if jsd_weight > 0.0:
                    p_hat = pc / mass.clamp(min=1e-12)
                    p_pos = p_hat > 0.0
                    logp = torch.log(p_hat.clamp(min=1e-30))
                    logq = logits.gather(-1, ic) - lse            # [C, K]
                    q_k = torch.exp(logq)
                    delta_k = torch.where(
                        p_pos,
                        -0.5 * F.softplus(logp - logq),
                        torch.zeros_like(p_hat),
                    )
                    q_delta_k = q_k * delta_k                     # [C, K]
                    bar_delta = q_delta_k.sum(dim=-1, keepdim=True)  # [C, 1]

                    grad_z = probs_s * (mass - jsd_weight * bar_delta)
                    grad_z.scatter_add_(-1, ic, -pc + jsd_weight * q_delta_k)
                else:
                    grad_z = probs_s * mass
                    grad_z.scatter_add_(-1, ic, -pc)

                grad_z.mul_(scale)
                grad_z_mat = grad_z.to(w_dtype)

                if need_grad_x:
                    gx = torch.matmul(grad_z_mat, w_mat)          # [C, E]
                    grad_x[start:end] = gx.to(x_flat.dtype)       # type: ignore[index]

                if need_grad_w:
                    # [V, C] @ [C, E] -> [V, E], accumulated into FP32 grad_w
                    grad_w.add_(torch.matmul(grad_z_mat.t(), xc))  # type: ignore[union-attr]

        grad_w_out = grad_w.to(w_out.dtype) if need_grad_w else None  # type: ignore[union-attr]
        return grad_x, grad_w_out, None, None, None, None, None


def chunked_sparse_ce_loss(
    head_out: torch.Tensor,       # [B, L, E]
    output_weight: torch.Tensor,  # [V, E] frozen or trainable
    top_ids: torch.Tensor,        # [B, L, K]
    top_probs: torch.Tensor,      # [B, L, K]
    chunk_size: int = 64,
    jsd_weight: float = 0.0,
    use_bf16: bool = False,
) -> torch.Tensor:
    B, L, E = head_out.shape
    K = top_ids.shape[-1]
    return _ChunkedSparseCEFn.apply(
        head_out.reshape(B * L, E),
        output_weight,
        top_ids.reshape(B * L, K),
        top_probs.reshape(B * L, K).float(),
        chunk_size,
        float(jsd_weight),
        bool(use_bf16),
    )


@torch.no_grad()
def chunked_eval_step_metrics(
    head_out: torch.Tensor,       # [B, L, E]
    output_weight: torch.Tensor,  # [V, E]
    top_ids: torch.Tensor,        # [B, L, K]
    top_probs: torch.Tensor,      # [B, L, K]
    chunk_size: int = 64,
    sampler_top_k: int = 20,
    sampler_top_p: float = 0.95,
    sampler_blend: float = 0.0,
    use_bf16: bool = False,
) -> Tuple[float, float, float, float, float, float, int]:
    """Compute (sum_ce, sum_jsd, sum_teacher_H, sum_top1_hits, sum_top5_hits, sum_tvd_accept, count).

    `sum_tvd_accept` is the EXACT theoretical probabilistic rejection-sampling acceptance rate
    of llama.cpp's `spec_retune` `top_k=10` drafter against `serve.sh`'s `top_k=20, top_p=0.95`
    target: `sum_{v in top-10 of student} min(P_sampled(v), Q_top10(v))`.
    """
    B, L, E = head_out.shape
    N = B * L
    K = top_ids.shape[-1]
    x_flat = head_out.reshape(N, E)
    ids_flat = top_ids.reshape(N, K)
    probs_flat = top_probs.reshape(N, K).float()

    w_mat = output_weight.to(torch.bfloat16) if (use_bf16 and output_weight.dtype != torch.bfloat16) else output_weight
    w_dtype = w_mat.dtype
    k_eff = min(max(1, int(sampler_top_k)), K)
    s_k = min(10, int(output_weight.shape[0]))
    log2 = math.log(2.0)

    sum_ce = 0.0
    sum_jsd = 0.0
    sum_h = 0.0
    top1_hits = 0
    top5_hits = 0
    sum_tvd_accept = 0.0

    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        xc = x_flat[start:end].to(w_dtype)
        ic = ids_flat[start:end]
        pc_raw = probs_flat[start:end]

        pc_mix = build_sampler_matched_probs(
            pc_raw, top_k=sampler_top_k, top_p=sampler_top_p, blend=sampler_blend
        )
        p_sampled = build_sampler_matched_probs(
            pc_raw, top_k=sampler_top_k, top_p=sampler_top_p, blend=1.0
        )

        logits = F.linear(xc, w_mat).float()            # [C, V]
        lse = torch.logsumexp(logits, dim=-1)           # [C]
        gathered = logits.gather(-1, ic)                # [C, K]
        logq = gathered - lse.unsqueeze(-1)             # [C, K]

        sum_ce += float(-(pc_mix * logq).sum().item())
        sum_h += float(-(pc_mix * torch.log(pc_mix.clamp(min=1e-12))).sum().item())

        # Exact full-vocab JSD against normalized pc_mix
        p_hat = pc_mix / pc_mix.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        p_pos = p_hat > 0.0
        logp = torch.log(p_hat.clamp(min=1e-30))
        q_k = torch.exp(logq)
        term_p = torch.where(p_pos, p_hat * F.softplus(logq - logp), torch.zeros_like(p_hat))
        term_q = torch.where(p_pos, q_k * F.softplus(logp - logq), torch.zeros_like(q_k))
        jsd_tok = log2 - 0.5 * (term_p + term_q).sum(dim=-1)
        sum_jsd += float(jsd_tok.sum().item())

        # Student top-10 (also covers top-1 and top-5!)
        s_topk_vals, s_topk_ids = torch.topk(logits, k=s_k, dim=-1)   # [C, 10]
        teacher_top1 = ic[:, 0]                                       # [C]
        top1_hits += int((s_topk_ids[:, 0] == teacher_top1).sum().item())
        top5_hits += int((s_topk_ids[:, : min(5, s_k)] == teacher_top1.unsqueeze(-1)).any(dim=-1).sum().item())

        # Exact theoretical acceptance: sum_{v in student top-10} min(P_sampled(v), Q_top10(v))
        q_top10 = F.softmax(s_topk_vals, dim=-1)                      # [C, 10]
        match = s_topk_ids.unsqueeze(-1) == ic[:, :k_eff].unsqueeze(1)  # [C, 10, k_eff]
        p_at_s10 = (match.float() * p_sampled[:, :k_eff].unsqueeze(1)).sum(dim=-1)  # [C, 10]
        tvd_acc = torch.minimum(p_at_s10, q_top10).sum(dim=-1)        # [C]
        sum_tvd_accept += float(tvd_acc.sum().item())

    return sum_ce, sum_jsd, sum_h, float(top1_hits), float(top5_hits), sum_tvd_accept, N


# ---------------------------------------------------------------------------
# DDP wrapper (routes forward() -> rollout + chunked loss so DDP tracks ALL params
# including optionally unfrozen `output.weight` and overlaps grad allreduce!)
# ---------------------------------------------------------------------------

class MTPDistillWrapper(nn.Module):
    def __init__(self, mtp: Qwen4MTPBlock) -> None:
        super().__init__()
        self.mtp = mtp

    def forward(
        self,
        tok_ids: torch.Tensor,
        h_teacher: torch.Tensor,
        top_ids: torch.Tensor,
        top_probs: torch.Tensor,
        K: int,
        step_weights: List[float],
        h_loss_weight: float,
        lm_chunk_size: int,
        jsd_weight: float,
        sampler_top_k: int,
        sampler_top_p: float,
        sampler_blend: float,
        use_amp: bool,
    ) -> Tuple[torch.Tensor, float, float]:
        device = tok_ids.device
        L = tok_ids.shape[1] - K
        h_in = h_teacher.to(torch.bfloat16 if use_amp else torch.float32)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            head_outs, h_outs = self.mtp.forward_unrolled(tok_ids, h_in, K=K, pos_offset=1)

        loss_total = torch.zeros((), device=device, dtype=torch.float32)
        distill_log = 0.0
        h_log = 0.0
        w_out = self.mtp.output_weight
        w_sum = sum(step_weights)

        for k in range(K):
            sl = slice(1 + k, 1 + k + L)
            wk = step_weights[k] / w_sum

            p_target = build_sampler_matched_probs(
                top_probs[:, sl, :],
                top_k=sampler_top_k,
                top_p=sampler_top_p,
                blend=sampler_blend,
            )
            distill_k = chunked_sparse_ce_loss(
                head_outs[k],
                w_out,
                top_ids[:, sl, :],
                p_target,
                chunk_size=lm_chunk_size,
                jsd_weight=jsd_weight,
                use_bf16=use_amp,
            )
            h_k = F.smooth_l1_loss(h_outs[k].float(), h_teacher[:, sl, :].float(), beta=1.0)
            loss_total = loss_total + wk * (distill_k + h_loss_weight * h_k)
            distill_log += wk * float(distill_k.detach().item())
            h_log += wk * float(h_k.detach().item())

        return loss_total, distill_log, h_log


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_distributed() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group(backend="nccl")
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend="gloo")
        return rank, local_rank, world_size, device
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    return 0, 0, 1, device


def is_main(rank: int) -> bool:
    return rank == 0


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(
    model: nn.Module,
    raw_mtp: Qwen4MTPBlock,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    K: int,
    step_weights: List[float],
    h_loss_weight: float,
    chunk_size: int,
    world_size: int,
    jsd_weight: float = 0.0,
    sampler_top_k: int = 20,
    sampler_top_p: float = 0.95,
    sampler_blend: float = 0.0,
    max_val_batches: int = 0,
) -> Dict[str, object]:
    model.eval()

    # Accumulators per step k: [ce, jsd, teacher_H, top1, top5, tvd_accept, h_l1, count]
    stats = torch.zeros((K, 8), device=device, dtype=torch.float64)
    w_out = raw_mtp.output_weight

    for b_idx, batch in enumerate(val_loader):
        if max_val_batches > 0 and b_idx >= max_val_batches:
            break
        tokens = batch["tokens"].to(device, non_blocking=True)
        h_teacher = batch["h_nextn"].to(device, non_blocking=True)
        top_ids = batch["top_ids"].to(device, non_blocking=True)
        top_probs = batch["top_probs"].to(device, non_blocking=True)

        T = tokens.shape[1]
        L = T - K
        h_in = h_teacher.to(torch.bfloat16 if use_amp else torch.float32)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            head_outs, h_outs = raw_mtp.forward_unrolled(tokens, h_in, K=K, pos_offset=1)

        for k in range(K):
            sl = slice(1 + k, 1 + k + L)
            ce_s, jsd_s, h_ent_s, t1_s, t5_s, tvd_s, n_s = chunked_eval_step_metrics(
                head_outs[k],
                w_out,
                top_ids[:, sl, :],
                top_probs[:, sl, :],
                chunk_size=chunk_size,
                sampler_top_k=sampler_top_k,
                sampler_top_p=sampler_top_p,
                sampler_blend=sampler_blend,
                use_bf16=use_amp,
            )
            h_l1 = float(F.smooth_l1_loss(h_outs[k].float(), h_teacher[:, sl, :].float(), reduction="sum").item())
            # Normalize hidden SmoothL1 by number of elements per token so it's per-token mean
            h_l1_per_tok = h_l1 / float(h_teacher.shape[-1])
            stats[k, 0] += ce_s
            stats[k, 1] += jsd_s
            stats[k, 2] += h_ent_s
            stats[k, 3] += t1_s
            stats[k, 4] += t5_s
            stats[k, 5] += tvd_s
            stats[k, 6] += h_l1_per_tok
            stats[k, 7] += float(n_s)

    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    stats_cpu = stats.cpu().numpy()
    per_k = []
    w_sum = sum(step_weights)
    weighted_ce = 0.0
    weighted_jsd = 0.0
    weighted_kl = 0.0
    weighted_total = 0.0
    top1_list = []
    tvd_list = []

    for k in range(K):
        cnt = max(1.0, float(stats_cpu[k, 7]))
        ce = float(stats_cpu[k, 0]) / cnt
        jsd = float(stats_cpu[k, 1]) / cnt
        h_ent = float(stats_cpu[k, 2]) / cnt
        kl = max(0.0, ce - h_ent)
        t1 = float(stats_cpu[k, 3]) / cnt
        t5 = float(stats_cpu[k, 4]) / cnt
        tvd_acc = float(stats_cpu[k, 5]) / cnt
        hl1 = float(stats_cpu[k, 6]) / cnt
        wk = step_weights[k] / w_sum
        weighted_ce += wk * ce
        weighted_jsd += wk * jsd
        weighted_kl += wk * kl
        weighted_total += wk * (ce + jsd_weight * jsd + h_loss_weight * hl1)
        top1_list.append(t1)
        tvd_list.append(tvd_acc)
        per_k.append(
            {
                "k": k + 1,
                "ce": round(ce, 5),
                "jsd": round(jsd, 5),
                "kl_approx": round(kl, 5),
                "top1_pct": round(t1 * 100.0, 2),
                "top5_pct": round(t5 * 100.0, 2),
                "tvd_accept_pct": round(tvd_acc * 100.0, 2),
                "h_smooth_l1": round(hl1, 5),
            }
        )

    # Expected accepted draft length proxies assuming independent step probabilities
    exp_accept = 0.0
    prod_p = 1.0
    for t1 in top1_list:
        prod_p *= t1
        exp_accept += prod_p

    exp_tvd_accept = 0.0
    prod_tvd = 1.0
    for tv in tvd_list:
        prod_tvd *= tv
        exp_tvd_accept += prod_tvd

    model.train()
    return {
        "weighted_ce": round(weighted_ce, 5),
        "weighted_jsd": round(weighted_jsd, 5),
        "weighted_kl": round(weighted_kl, 5),
        "weighted_loss": round(weighted_total, 5),
        "mean_top1_pct": round(float(np.mean(top1_list)) * 100.0, 2),
        "tvd_accept_pct": round(float(np.mean(tvd_list)) * 100.0, 2),
        "expected_greedy_accept": round(exp_accept, 4),
        "expected_tvd_accept": round(exp_tvd_accept, 4),
        "per_k": per_k,
    }


# ---------------------------------------------------------------------------
# LR schedule & optimizer builder
# ---------------------------------------------------------------------------

def build_optimizer(
    raw_mtp: Qwen4MTPBlock,
    lr: float,
    weight_decay: float,
    device: torch.device,
    unfreeze_lm_head: bool = False,
    lm_head_lr_scale: float = 0.25,
) -> torch.optim.Optimizer:
    decay_params = []
    no_decay_params = []
    for name, p in raw_mtp.gguf_param_map(include_frozen=False).items():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "norm" not in name:
            decay_params.append(p)
        else:
            no_decay_params.append(p)

    groups: List[Dict[str, object]] = [
        {"params": decay_params, "weight_decay": weight_decay, "lr": lr, "lr_scale": 1.0},
        {"params": no_decay_params, "weight_decay": 0.0, "lr": lr, "lr_scale": 1.0},
    ]
    if unfreeze_lm_head and raw_mtp.output_weight.requires_grad:
        groups.append(
            {
                "params": [raw_mtp.output_weight],
                "weight_decay": weight_decay,
                "lr": lr * float(lm_head_lr_scale),
                "lr_scale": float(lm_head_lr_scale),
            }
        )

    use_fused = device.type == "cuda"
    try:
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
    except TypeError:
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


# ---------------------------------------------------------------------------
# Self-test for custom ChunkedSparseCE+JSD autograd backward (CPU, no GGUF needed)
# ---------------------------------------------------------------------------

def _naive_full_vocab_loss(
    x: torch.Tensor,
    w: torch.Tensor,
    top_ids: torch.Tensor,
    top_probs: torch.Tensor,
    jsd_weight: float,
) -> torch.Tensor:
    """Reference exact PyTorch autograd full-vocab CE + JSD over all V tokens."""
    logits = F.linear(x, w)                                   # [B, L, V]
    logq_full = F.log_softmax(logits, dim=-1)                 # [B, L, V]
    q_full = torch.exp(logq_full)                             # [B, L, V]

    # CE against sparse top_probs (non-renormalized)
    ce = -(top_probs * logq_full.gather(-1, top_ids)).sum(dim=-1)

    if jsd_weight <= 0.0:
        return ce.mean()

    # Scatter normalized teacher distribution P_hat into dense [B, L, V]
    p_hat_sparse = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    p_full = torch.zeros_like(q_full)
    p_full.scatter_add_(-1, top_ids, p_hat_sparse)

    m_full = 0.5 * (p_full + q_full)
    kl_pm = torch.where(p_full > 0, p_full * (torch.log(p_full.clamp(min=1e-30)) - torch.log(m_full.clamp(min=1e-30))), torch.zeros_like(p_full)).sum(dim=-1)
    kl_qm = torch.where(q_full > 0, q_full * (logq_full - torch.log(m_full.clamp(min=1e-30))), torch.zeros_like(q_full)).sum(dim=-1)
    jsd = 0.5 * (kl_pm + kl_qm)
    return (ce + float(jsd_weight) * jsd).mean()


def _self_test_chunked_ce() -> None:
    torch.manual_seed(0)
    B, L, E, V, K = 2, 11, 16, 128, 12

    teacher_logits = torch.randn(B, L, V, dtype=torch.float32) * 1.5
    teacher_probs_full = F.softmax(teacher_logits, dim=-1)
    top_probs_raw, top_ids = torch.topk(teacher_probs_full, k=K, dim=-1)

    # Case 1: Pure CE (v1 parity, frozen W)
    x1 = torch.randn(B, L, E, dtype=torch.float32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w_base = torch.randn(V, E, dtype=torch.float32) * 0.1

    loss_ref1 = _naive_full_vocab_loss(x1, w_base, top_ids, top_probs_raw, jsd_weight=0.0)
    loss_ref1.backward()
    loss_chk1 = chunked_sparse_ce_loss(x2, w_base, top_ids, top_probs_raw, chunk_size=5, jsd_weight=0.0, use_bf16=False)
    loss_chk1.backward()

    err_l1 = float((loss_ref1 - loss_chk1).abs().item())
    err_gx1 = float((x1.grad - x2.grad).abs().max().item())
    print(f"[self-test 1] Pure CE (frozen W):         loss_err={err_l1:.3e}, grad_x_err={err_gx1:.3e}")
    assert err_l1 < 1e-6 and err_gx1 < 1e-6

    # Case 2: CE + JSD (jsd_weight=0.35) + Sampler-matched probs (blend=0.65, top_k=6, top_p=0.95) + UNFROZEN W!
    p_mix = build_sampler_matched_probs(top_probs_raw, top_k=6, top_p=0.95, blend=0.65)
    # Also verify pure sampled (blend=1.0) has exact zeros past top_k and sums to 1.0
    p_samp = build_sampler_matched_probs(top_probs_raw, top_k=6, top_p=0.95, blend=1.0)
    assert float((p_samp.sum(dim=-1) - 1.0).abs().max().item()) < 1e-6
    assert float(p_samp[..., 6:].abs().max().item()) == 0.0

    for label, probs_in, jsd_w in [
        ("CE + JSD=0.35 + blend=0.65 (unfrozen W)", p_mix, 0.35),
        ("CE + JSD=0.35 + blend=1.00 (sparse zeros, unfrozen W)", p_samp, 0.35),
        ("Pure CE + unfrozen W", p_mix, 0.0),
    ]:
        xa = torch.randn(B, L, E, dtype=torch.float32, requires_grad=True)
        xb = xa.detach().clone().requires_grad_(True)
        wa = (torch.randn(V, E, dtype=torch.float32) * 0.1).requires_grad_(True)
        wb = wa.detach().clone().requires_grad_(True)

        l_ref = _naive_full_vocab_loss(xa, wa, top_ids, probs_in, jsd_weight=jsd_w)
        l_ref.backward()

        l_chk = chunked_sparse_ce_loss(xb, wb, top_ids, probs_in, chunk_size=5, jsd_weight=jsd_w, use_bf16=False)
        l_chk.backward()

        err_l = float((l_ref - l_chk).abs().item())
        err_gx = float((xa.grad - xb.grad).abs().max().item())
        err_gw = float((wa.grad - wb.grad).abs().max().item())
        print(f"[self-test] {label}: loss_err={err_l:.3e}, grad_x_err={err_gx:.3e}, grad_W_err={err_gw:.3e}")
        assert err_l < 1e-5, f"loss mismatch ({label}): {err_l}"
        assert err_gx < 1e-5, f"grad_x mismatch ({label}): {err_gx}"
        assert err_gw < 1e-5, f"grad_W mismatch ({label}): {err_gw}"

    # Case 3: Verify chunked_eval_step_metrics tvd_accept_pct against direct reference
    ce_s, jsd_s, _, t1_s, t5_s, tvd_s, n_s = chunked_eval_step_metrics(
        x1.detach(), w_base, top_ids, top_probs_raw, chunk_size=5,
        sampler_top_k=6, sampler_top_p=0.95, sampler_blend=0.65, use_bf16=False,
    )
    assert n_s == B * L
    tvd_mean = tvd_s / n_s
    assert 0.0 <= tvd_mean <= 1.0, f"Invalid tvd_accept: {tvd_mean}"
    # Verify exact match when student logits == teacher logits (perfect student on top-6 => tvd_accept ~ 1.0)
    logits_perf = F.linear(x1.detach(), w_base)
    s_v, s_i = torch.topk(logits_perf, k=10, dim=-1)
    q10 = F.softmax(s_v, dim=-1)
    p_s = build_sampler_matched_probs(top_probs_raw, top_k=6, top_p=0.95, blend=1.0)
    tvd_ref = 0.0
    for b in range(B):
        for l in range(L):
            pmap = {int(top_ids[b, l, j]): float(p_s[b, l, j]) for j in range(6)}
            tvd_ref += sum(min(pmap.get(int(s_i[b, l, j]), 0.0), float(q10[b, l, j])) for j in range(10))
    tvd_err = abs(tvd_s - tvd_ref)
    print(f"[self-test] eval tvd_accept_pct: mean={tvd_mean * 100:.2f}%, ref_err={tvd_err:.3e}, ce={ce_s/n_s:.4f}, jsd={jsd_s/n_s:.4f}")
    assert tvd_err < 1e-5, f"tvd_accept mismatch: {tvd_err}"
    print("[self-test] ALL CHECKS PASSED!")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="DDP distillation trainer for Qwen4-35B-A3B MTP head.")
    ap.add_argument("--mtp-gguf", type=str, default="", help="Template MTP GGUF (mtp-Qwen4-35B-A3B-Q8_0.gguf)")
    ap.add_argument("--train-dir", type=str, default="", help="Directory of training teacher shards")
    ap.add_argument("--val-dir", type=str, default="", help="Directory of validation teacher shards")
    ap.add_argument("--val-subset", action="append", default=[], help="Named validation shard dir (NAME=DIR, repeatable) for per-domain metrics")
    ap.add_argument("--out-gguf", type=str, default="mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf", help="Output distilled GGUF path")
    ap.add_argument("--work-dir", type=str, default="./train_work", help="Checkpoints & metrics log directory")
    ap.add_argument("--epochs", type=int, default=2, help="Number of epochs over training shards (default: 2)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full epochs)")
    ap.add_argument("--batch-size", type=int, default=2, help="Micro-batch size per GPU (default: 2)")
    ap.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4; 4 GPUs*2*4 = 32 seqs = 16K tok/step)")
    ap.add_argument("--lr", type=float, default=3e-5, help="Peak learning rate (default: 3e-5)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine min LR ratio (default: 0.1)")
    ap.add_argument("--warmup-ratio", type=float, default=0.05, help="Linear warmup fraction (default: 0.05)")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01)")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 norm clip (default: 1.0)")
    ap.add_argument("--K", type=int, default=4, help="Number of unrolled MTP draft steps (default: 4)")
    ap.add_argument("--step-weights", type=str, default="1.0,0.7,0.5,0.35", help="Comma-separated loss weights per step k=0..K-1")
    ap.add_argument("--h-loss-weight", type=float, default=0.05, help="Auxiliary hidden SmoothL1 loss weight (default: 0.05)")
    ap.add_argument("--lm-chunk-size", type=int, default=256, help="Token chunk size for full-vocab LM head loss (default: 256)")
    ap.add_argument("--sampler-top-k", type=int, default=20, help="Target sampler top-k for P_sampled (default: 20)")
    ap.add_argument("--sampler-top-p", type=float, default=0.95, help="Target sampler nucleus top-p for P_sampled (default: 0.95)")
    ap.add_argument("--sampler-blend", type=float, default=0.65, help="Blend weight on P_sampled vs P_raw (0.0 = v1 raw top-64, default: 0.65)")
    ap.add_argument("--jsd-weight", type=float, default=0.35, help="Exact full-vocab Jensen-Shannon divergence weight (0.0 = pure CE, default: 0.35)")
    ap.add_argument("--unfreeze-lm-head", action="store_true", help="Unfreeze output.weight (LM head) and export trained Q8_0 output.weight")
    ap.add_argument("--lm-head-lr-scale", type=float, default=0.25, help="LR multiplier for unfrozen output.weight (default: 0.25)")
    ap.add_argument("--save-every-eval", action="store_true", help="Export best GGUF & backup metrics at each improving eval")
    ap.add_argument("--s3-ckpt-prefix", type=str, default="", help="Optional S3 prefix (s3://bucket/path) for periodic checkpoint backup")
    ap.add_argument("--eval-every", type=int, default=100, help="Evaluate on val shards every N optimizer steps (default: 100)")
    ap.add_argument("--log-every", type=int, default=10, help="Log training metrics every N optimizer steps (default: 10)")
    ap.add_argument("--max-train-seqs", type=int, default=0, help="Optional cap on training sequences (for smoke tests)")
    ap.add_argument("--max-val-seqs", type=int, default=512, help="Max validation sequences (default: 512)")
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes per rank (default: 2)")
    ap.add_argument("--no-amp", action="store_true", help="Disable bfloat16 autocast")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--self-test", action="store_true", help="Run CPU autograd unit test for ChunkedSparseCE and exit")
    ap.add_argument("--vram-smoke-test", action="store_true", help="Run 2 synthetic fwd+bwd+opt steps on GPU to verify VRAM fits before extraction")
    ap.add_argument("--smoke-seq-len", type=int, default=512, help="Sequence length for --vram-smoke-test (default: 512)")
    args = ap.parse_args()

    if args.self_test:
        _self_test_chunked_ce()
        return

    if args.vram_smoke_test:
        if not args.mtp_gguf:
            ap.error("--mtp-gguf is required for --vram-smoke-test")
        step_weights = [float(x) for x in args.step_weights.split(",")]
        rank, local_rank, world_size, device = setup_distributed()
        use_amp = (not args.no_amp) and (device.type == "cuda")
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)
        raw_mtp = Qwen4MTPBlock.from_gguf(args.mtp_gguf, device=device, dtype=torch.float32)
        if args.unfreeze_lm_head:
            raw_mtp.output_weight.requires_grad_(True)
        if use_amp:
            with torch.no_grad():
                raw_mtp.token_embd.data = raw_mtp.token_embd.data.to(torch.bfloat16)
                if not args.unfreeze_lm_head:
                    raw_mtp.output_weight.data = raw_mtp.output_weight.data.to(torch.bfloat16)
        wrapper = MTPDistillWrapper(raw_mtp)
        if world_size > 1:
            smoke_model: nn.Module = DDP(
                wrapper,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
                find_unused_parameters=False,
                broadcast_buffers=False,
            )
        else:
            smoke_model = wrapper
        opt = build_optimizer(
            raw_mtp,
            lr=args.lr,
            weight_decay=args.weight_decay,
            device=device,
            unfreeze_lm_head=args.unfreeze_lm_head,
            lm_head_lr_scale=args.lm_head_lr_scale,
        )
        B, T, K_top = args.batch_size, args.smoke_seq_len, 64
        torch.manual_seed(args.seed + rank)
        toks = torch.randint(0, raw_mtp.cfg.n_vocab, (B, T), device=device, dtype=torch.long)
        # Correlated hidden states stress MoE expert skew more realistically than i.i.d. noise
        h_base = torch.randn(B, 1, raw_mtp.cfg.hc_dim, device=device, dtype=torch.float16) * 0.2
        h_t = h_base + torch.randn(B, T, raw_mtp.cfg.hc_dim, device=device, dtype=torch.float16) * 0.1
        ids = torch.randint(0, raw_mtp.cfg.n_vocab, (B, T, K_top), device=device, dtype=torch.long)
        probs = F.softmax(torch.randn(B, T, K_top, device=device), dim=-1).half()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss, _, _ = smoke_model(
                toks, h_t, ids, probs, args.K,
                step_weights, args.h_loss_weight, args.lm_chunk_size,
                args.jsd_weight, args.sampler_top_k, args.sampler_top_p,
                args.sampler_blend, use_amp,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_mtp.trainable_parameters(), args.grad_clip)
            opt.step()
        if world_size > 1:
            dist.barrier()
        if is_main(rank):
            if device.type == "cuda":
                peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                tot = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
                print(
                    f"[vram-smoke-test] PASSED! world={world_size} bs={B} T={T} lm_chunk={args.lm_chunk_size} "
                    f"unfreeze_lm={args.unfreeze_lm_head} | alloc={peak_alloc:.2f} GiB, reserved={peak_res:.2f} GiB / "
                    f"{tot:.2f} GiB ({tot - peak_res:.2f} GiB free)",
                    flush=True,
                )
            else:
                print(
                    f"[vram-smoke-test] PASSED (CPU)! world={world_size} bs={B} T={T} unfreeze_lm={args.unfreeze_lm_head}",
                    flush=True,
                )
        cleanup_distributed(world_size)
        return

    if not args.mtp_gguf or not args.train_dir:
        ap.error("--mtp-gguf and --train-dir are required (or pass --self-test)")

    step_weights = [float(x) for x in args.step_weights.split(",")]
    if len(step_weights) != args.K:
        raise ValueError(f"--step-weights length {len(step_weights)} != K={args.K}")
    w_sum = sum(step_weights)

    rank, local_rank, world_size, device = setup_distributed()
    use_amp = (not args.no_amp) and (device.type == "cuda")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if is_main(rank):
        os.makedirs(args.work_dir, exist_ok=True)
        out_dir = os.path.dirname(os.path.abspath(args.out_gguf))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        print(
            f"[train] world_size={world_size} device={device} amp_bf16={use_amp} "
            f"micro_bs={args.batch_size} grad_accum={args.grad_accum} "
            f"eff_bs={world_size * args.batch_size * args.grad_accum} seqs",
            flush=True,
        )

    # Load datasets
    train_ds = TeacherShardDataset(args.train_dir, max_seqs=args.max_train_seqs)
    val_ds = TeacherShardDataset(args.val_dir, max_seqs=args.max_val_seqs) if args.val_dir else None

    val_subset_loaders: Dict[str, DataLoader] = {}
    for spec in args.val_subset:
        if "=" not in spec:
            raise ValueError(f"Invalid --val-subset {spec!r}; expected NAME=DIR")
        sub_name, sub_dir = spec.split("=", 1)
        sub_ds = TeacherShardDataset(sub_dir, max_seqs=args.max_val_seqs)
        sub_sampler = (
            DistributedSampler(sub_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            if world_size > 1
            else None
        )
        val_subset_loaders[sub_name] = DataLoader(
            sub_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=sub_sampler,
            num_workers=min(2, args.num_workers),
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

    if is_main(rank):
        sub_info = (
            " | val_subsets: " + ", ".join(f"{k}={len(dl.dataset):,}" for k, dl in val_subset_loaders.items())
            if val_subset_loaders
            else ""
        )
        print(
            f"[train] train_ds: {len(train_ds):,} seqs (seq_len={train_ds.seq_len}, "
            f"{len(train_ds) * train_ds.seq_len / 1e6:.2f}M tok, top_k={train_ds.top_k})"
            + (f" | val_ds: {len(val_ds):,} seqs" if val_ds else " | val_ds: none")
            + sub_info,
            flush=True,
        )

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        if world_size > 1
        else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
        if (val_ds is not None and world_size > 1)
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=min(2, args.num_workers),
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        if val_ds is not None
        else None
    )

    # Load MTP model (trainable params stay FP32 master weights; frozen tables cast to bf16 on CUDA)
    t_load = time.time()
    raw_mtp = Qwen4MTPBlock.from_gguf(args.mtp_gguf, device=device, dtype=torch.float32)
    if args.unfreeze_lm_head:
        raw_mtp.output_weight.requires_grad_(True)
    if use_amp:
        # Keep frozen tables in bf16 to halve VRAM & speed up GEMMs; unfrozen output_weight stays FP32 master!
        with torch.no_grad():
            raw_mtp.token_embd.data = raw_mtp.token_embd.data.to(torch.bfloat16)
            if not args.unfreeze_lm_head:
                raw_mtp.output_weight.data = raw_mtp.output_weight.data.to(torch.bfloat16)

    n_train, n_total = raw_mtp.count_parameters()
    if is_main(rank):
        print(
            f"[train] loaded {args.mtp_gguf} in {time.time() - t_load:.1f}s: "
            f"trainable={n_train / 1e6:.2f}M / total={n_total / 1e6:.2f}M params "
            f"(unfreeze_lm_head={args.unfreeze_lm_head}, lm_head_lr_scale={args.lm_head_lr_scale})",
            flush=True,
        )

    wrapper = MTPDistillWrapper(raw_mtp)
    if world_size > 1:
        model: nn.Module = DDP(
            wrapper,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
            broadcast_buffers=False,
        )
    else:
        model = wrapper

    optimizer = build_optimizer(
        raw_mtp,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
        unfreeze_lm_head=args.unfreeze_lm_head,
        lm_head_lr_scale=args.lm_head_lr_scale,
    )
    trainable_params = raw_mtp.trainable_parameters()

    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    if is_main(rank):
        print(
            f"[train] schedule: epochs={args.epochs}, steps_per_epoch={steps_per_epoch}, "
            f"total_steps={total_steps}, warmup={warmup_steps}, lr={args.lr}, "
            f"step_weights={step_weights}, h_loss_weight={args.h_loss_weight}, "
            f"jsd_weight={args.jsd_weight}, sampler_blend={args.sampler_blend} "
            f"(top_k={args.sampler_top_k}, top_p={args.sampler_top_p}), lm_chunk={args.lm_chunk_size}",
            flush=True,
        )

    metrics_path = os.path.join(args.work_dir, "train_metrics.jsonl")
    best_ckpt_path = os.path.join(args.work_dir, "best_mtp_trainable.pt")
    best_gguf_live_path = os.path.join(args.work_dir, "best_mtp_latest.gguf")

    def log_record(rec: Dict[str, object]) -> None:
        if not is_main(rank):
            return
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _s3_upload(local_path: str, rel_name: str) -> None:
        if not args.s3_ckpt_prefix or not os.path.exists(local_path):
            return
        dst = args.s3_ckpt_prefix.rstrip("/") + "/" + rel_name
        try:
            subprocess.run(["aws", "s3", "cp", "--only-show-errors", local_path, dst], check=True)
            print(f"[ckpt] uploaded {local_path} -> {dst}", flush=True)
        except Exception as e:
            print(f"[ckpt] WARN: S3 upload failed ({dst}): {e}", file=sys.stderr, flush=True)

    def save_best_trainable(val_res: Dict[str, object], step: int, export_live: bool = False) -> None:
        if not is_main(rank):
            return
        state = raw_mtp.to_gguf_tensors(include_output=args.unfreeze_lm_head)
        torch.save({"step": step, "val": val_res, "tensors": state, "include_output": args.unfreeze_lm_head}, best_ckpt_path)
        if export_live and step > 0:
            t_ex = time.time()
            export_mtp_gguf(args.mtp_gguf, state, best_gguf_live_path)
            print(f"[ckpt] exported live best GGUF (step {step}) in {time.time() - t_ex:.1f}s", flush=True)
            _s3_upload(best_gguf_live_path, "best_mtp_latest.gguf")
            _s3_upload(metrics_path, "train_metrics.jsonl")

    def run_all_evals() -> Optional[Dict[str, object]]:
        if val_subset_loaders:
            subsets_res: Dict[str, Dict[str, object]] = {}
            for sub_name, sub_loader in val_subset_loaders.items():
                subsets_res[sub_name] = evaluate(
                    model, raw_mtp, sub_loader, device, use_amp, args.K,
                    step_weights, args.h_loss_weight, args.lm_chunk_size, world_size,
                    jsd_weight=args.jsd_weight,
                    sampler_top_k=args.sampler_top_k,
                    sampler_top_p=args.sampler_top_p,
                    sampler_blend=args.sampler_blend,
                )
            vals = list(subsets_res.values())
            n_sub = float(len(vals))
            combined: Dict[str, object] = {
                "weighted_ce": round(sum(float(v["weighted_ce"]) for v in vals) / n_sub, 5),
                "weighted_jsd": round(sum(float(v["weighted_jsd"]) for v in vals) / n_sub, 5),
                "weighted_kl": round(sum(float(v["weighted_kl"]) for v in vals) / n_sub, 5),
                "weighted_loss": round(sum(float(v["weighted_loss"]) for v in vals) / n_sub, 5),
                "mean_top1_pct": round(sum(float(v["mean_top1_pct"]) for v in vals) / n_sub, 2),
                "tvd_accept_pct": round(sum(float(v["tvd_accept_pct"]) for v in vals) / n_sub, 2),
                "expected_greedy_accept": round(sum(float(v["expected_greedy_accept"]) for v in vals) / n_sub, 4),
                "expected_tvd_accept": round(sum(float(v["expected_tvd_accept"]) for v in vals) / n_sub, 4),
                "subsets": subsets_res,
            }
            return combined
        if val_loader is not None:
            return evaluate(
                model, raw_mtp, val_loader, device, use_amp, args.K,
                step_weights, args.h_loss_weight, args.lm_chunk_size, world_size,
                jsd_weight=args.jsd_weight,
                sampler_top_k=args.sampler_top_k,
                sampler_top_p=args.sampler_top_p,
                sampler_blend=args.sampler_blend,
            )
        return None

    def print_eval_summary(tag: str, val_res: Dict[str, object], dt_sec: float) -> None:
        if not is_main(rank):
            return
        if "subsets" in val_res and isinstance(val_res["subsets"], dict):
            print(
                f"[eval {tag}] COMBINED w_loss={val_res['weighted_loss']:.4f} w_kl={val_res['weighted_kl']:.4f} "
                f"w_jsd={val_res['weighted_jsd']:.4f} mean_t1={val_res['mean_top1_pct']:.2f}% "
                f"tvd_acc={val_res['tvd_accept_pct']:.2f}% exp_tvd={val_res['expected_tvd_accept']:.3f} ({dt_sec:.1f}s)",
                flush=True,
            )
            for sname, sres in val_res["subsets"].items():
                k_str = " ".join(
                    f"k{p['k']}:t1={p['top1_pct']:.1f}%/tvd={p['tvd_accept_pct']:.1f}%/kl={p['kl_approx']:.3f}"
                    for p in sres["per_k"]
                )
                print(
                    f"  [{sname}] w_loss={sres['weighted_loss']:.4f} w_kl={sres['weighted_kl']:.4f} "
                    f"w_jsd={sres['weighted_jsd']:.4f} mean_t1={sres['mean_top1_pct']:.2f}% "
                    f"tvd_acc={sres['tvd_accept_pct']:.2f}% exp_tvd={sres['expected_tvd_accept']:.3f} | {k_str}",
                    flush=True,
                )
        else:
            k_str = " ".join(
                f"k{p['k']}:t1={p['top1_pct']:.1f}%/tvd={p['tvd_accept_pct']:.1f}%/kl={p['kl_approx']:.3f}"
                for p in val_res["per_k"]  # type: ignore[index]
            )
            print(
                f"[eval {tag}] w_loss={val_res['weighted_loss']:.4f} w_kl={val_res['weighted_kl']:.4f} "
                f"w_jsd={val_res['weighted_jsd']:.4f} mean_t1={val_res['mean_top1_pct']:.2f}% "
                f"tvd_acc={val_res['tvd_accept_pct']:.2f}% exp_tvd={val_res['expected_tvd_accept']:.3f} | "
                f"{k_str} ({dt_sec:.1f}s)",
                flush=True,
            )

    best_val_loss = float("inf")
    best_step = 0
    has_val = (val_loader is not None) or bool(val_subset_loaders)

    # Step 0 baseline evaluation (init MTP before any gradient step!)
    if has_val:
        t_ev = time.time()
        val0 = run_all_evals()
        assert val0 is not None
        best_val_loss = float(val0["weighted_loss"])
        best_step = 0
        save_best_trainable(val0, step=0, export_live=False)
        print_eval_summary("step 0 (INIT BASELINE)", val0, time.time() - t_ev)
        if is_main(rank):
            log_record({"type": "eval", "step": 0, "baseline": True, **val0})

    # Main training loop
    global_step = 0
    micro_step = 0
    running_loss = 0.0
    running_ce = 0.0
    running_h = 0.0
    steps_since_log = 0
    t_log = time.time()
    tokens_since_log = 0

    model.train()
    optimizer.zero_grad(set_to_none=True)

    stop_training = False
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        for batch in train_loader:
            if global_step >= total_steps:
                stop_training = True
                break

            micro_step += 1
            is_sync_step = (micro_step % args.grad_accum) == 0

            tokens = batch["tokens"].to(device, non_blocking=True)
            h_teacher = batch["h_nextn"].to(device, non_blocking=True)
            top_ids = batch["top_ids"].to(device, non_blocking=True)
            top_probs = batch["top_probs"].to(device, non_blocking=True)

            B, T = tokens.shape

            sync_ctx = (
                model.no_sync()  # type: ignore[attr-defined]
                if (world_size > 1 and not is_sync_step)
                else torch.enable_grad()
            )

            with sync_ctx:
                loss_total, ce_log, h_log = model(
                    tokens,
                    h_teacher,
                    top_ids,
                    top_probs,
                    args.K,
                    step_weights,
                    args.h_loss_weight,
                    args.lm_chunk_size,
                    args.jsd_weight,
                    args.sampler_top_k,
                    args.sampler_top_p,
                    args.sampler_blend,
                    use_amp,
                )
                scaled_loss = loss_total / float(args.grad_accum)
                scaled_loss.backward()

            running_loss += float(loss_total.detach().item()) / float(args.grad_accum)
            running_ce += ce_log / float(args.grad_accum)
            running_h += h_log / float(args.grad_accum)
            tokens_since_log += B * T * world_size

            if not is_sync_step:
                continue

            # Optimizer step
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
            cur_lr = cosine_lr(global_step, total_steps, warmup_steps, args.lr, args.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr * float(pg.get("lr_scale", 1.0))

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            steps_since_log += 1

            if global_step % args.log_every == 0 or global_step == 1:
                dt = max(1e-6, time.time() - t_log)
                tps = tokens_since_log / dt
                avg_loss = running_loss / max(1, steps_since_log)
                avg_ce = running_ce / max(1, steps_since_log)
                avg_h = running_h / max(1, steps_since_log)
                if is_main(rank):
                    print(
                        f"[step {global_step:4d}/{total_steps} ep {epoch+1}] "
                        f"loss={avg_loss:.4f} ce_jsd={avg_ce:.4f} h_l1={avg_h:.4f} "
                        f"gnorm={grad_norm:.3f} lr={cur_lr:.2e} | {tps:,.0f} tok/s",
                        flush=True,
                    )
                    log_record(
                        {
                            "type": "train",
                            "step": global_step,
                            "epoch": epoch + 1,
                            "loss": round(avg_loss, 5),
                            "ce": round(avg_ce, 5),
                            "h_l1": round(avg_h, 5),
                            "grad_norm": round(grad_norm, 4),
                            "lr": cur_lr,
                            "tok_per_sec": round(tps, 1),
                        }
                    )
                running_loss = 0.0
                running_ce = 0.0
                running_h = 0.0
                steps_since_log = 0
                tokens_since_log = 0
                t_log = time.time()

            # Periodic validation
            if has_val and (global_step % args.eval_every == 0 or global_step == total_steps):
                t_ev = time.time()
                val_res = run_all_evals()
                assert val_res is not None
                is_best = float(val_res["weighted_loss"]) < best_val_loss
                if is_best:
                    best_val_loss = float(val_res["weighted_loss"])
                    best_step = global_step
                    save_best_trainable(val_res, step=global_step, export_live=args.save_every_eval)
                elif args.save_every_eval and is_main(rank):
                    _s3_upload(metrics_path, "train_metrics.jsonl")
                print_eval_summary(
                    f"step {global_step:4d}{' *BEST*' if is_best else ''}",
                    val_res,
                    time.time() - t_ev,
                )
                if is_main(rank):
                    log_record({"type": "eval", "step": global_step, "is_best": is_best, **val_res})

        if stop_training:
            break

    # Export best weights to GGUF on rank 0
    if world_size > 1:
        dist.barrier()

    if is_main(rank):
        if os.path.exists(best_ckpt_path):
            ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            updated_tensors = ckpt["tensors"]
            print(
                f"[export] loading best checkpoint from step {ckpt['step']} "
                f"(include_output={ckpt.get('include_output', False)}, val={ckpt['val']})",
                flush=True,
            )
        else:
            updated_tensors = raw_mtp.to_gguf_tensors(include_output=args.unfreeze_lm_head)
            print(f"[export] exporting final weights from step {global_step}", flush=True)

        t_exp = time.time()
        export_mtp_gguf(args.mtp_gguf, updated_tensors, args.out_gguf)
        size_mb = os.path.getsize(args.out_gguf) / (1024 * 1024)
        print(
            f"[export] DONE: wrote {args.out_gguf} ({size_mb:.1f} MiB, best_step={best_step}) "
            f"in {time.time() - t_exp:.1f}s",
            flush=True,
        )

    if world_size > 1:
        dist.barrier()
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
