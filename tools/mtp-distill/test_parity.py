#!/usr/bin/env python3
"""
Numerical parity & round-trip test suite for the Qwen4-35B-A3B MTP head (`blk.40`).

Tests:
  (a) `forward_unrolled(..., K=4)` vs sequential `forward_step` (k = 0..3):
      Proves our parallel EAGLE-3 training rollout is mathematically identical
      to sequential KV-cached drafting to < 1e-4 on both `h_out` and `logits`,
      and verifies autograd backward through all 26 trainable parameters.
  (b) Real `llama.cpp` numerical parity (`--parity-dump` + `--gguf`):
      Loads a reference dump from `teacher_extract --verify-parity` and verifies
      `Qwen4MTPBlock` matches `llama.cpp`'s `h_nextn` and `logits` to < 1e-2
      with 100% top-1 token agreement.
  (c) GGUF export round-trip (`--gguf`):
      Exports `model.to_gguf_tensors()` via `export_mtp_gguf`, verifies binary
      header/KV + untouched-tensor byte identity, reloads the exported GGUF,
      and checks forward output equivalence.

Usage examples:
  # Fast synthetic test (no GGUF needed):
  python3 test_parity.py

  # Full test with real MTP GGUF (unrolled parity + GGUF round-trip):
  python3 test_parity.py --gguf ../../models/drafts/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf

  # Full test including real llama.cpp parity dump:
  python3 test_parity.py \
      --gguf ../../models/drafts/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
      --parity-dump /path/to/parity_dump.json
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from gguf_io import export_mtp_gguf, load_mtp_gguf, read_gguf_header, run_self_test
from mtp_model import Qwen4MTPBlock, Qwen4MTPConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _init_random_model(cfg: Qwen4MTPConfig, seed: int = 1234) -> Qwen4MTPBlock:
    g = torch.Generator().manual_seed(seed)
    model = Qwen4MTPBlock(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g, dtype=torch.float32))
            else:
                std = 1.0 / (p.shape[-1] ** 0.5)
                p.copy_(std * torch.randn(p.shape, generator=g, dtype=torch.float32))
    return model


def _load_array_field(spec: Any, base_dir: str, dtype: Any = np.float32) -> np.ndarray:
    """
    Load an array from either:
      - inline Python list / nested list
      - string path to a `.npy` or raw `.bin` file (relative to `base_dir`)
      - dict `{"path": "...", "shape": [...], "dtype": "float32"}`
    """
    if isinstance(spec, np.ndarray):
        return spec.astype(dtype, copy=False)
    if isinstance(spec, list):
        return np.asarray(spec, dtype=dtype)
    if isinstance(spec, str):
        full = spec if os.path.isabs(spec) else os.path.join(base_dir, spec)
        if full.endswith(".npy"):
            return np.load(full).astype(dtype, copy=False)
        return np.fromfile(full, dtype=dtype)
    if isinstance(spec, dict):
        p = spec["path"]
        full = p if os.path.isabs(p) else os.path.join(base_dir, p)
        dt = np.dtype(spec.get("dtype", dtype))
        if full.endswith(".npy"):
            arr = np.load(full).astype(dt, copy=False)
        else:
            arr = np.fromfile(full, dtype=dt)
        if "shape" in spec and spec["shape"] is not None:
            arr = arr.reshape(tuple(spec["shape"]))
        return arr
    raise TypeError(f"Unsupported array specification: {type(spec)}")


# ---------------------------------------------------------------------------
# Test (a): forward_unrolled vs sequential forward_step
# ---------------------------------------------------------------------------

def test_unrolled_vs_sequential(
    model: Qwen4MTPBlock,
    K: int = 4,
    T: int = 12,
    B: int = 2,
    tol: float = 1e-4,
    check_backward: bool = True,
) -> None:
    print(f"[test (a)] forward_unrolled (K={K}, B={B}, T={T}) vs sequential forward_step ...")
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    L = T - K

    g = torch.Generator(device="cpu").manual_seed(2026)
    tok_ids = torch.randint(0, model.cfg.n_vocab, (B, T), generator=g, dtype=torch.long).to(device)
    h_teacher = torch.randn((B, T, model.cfg.hc_dim), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)

    model.eval()
    with torch.no_grad():
        head_outs, h_outs = model.forward_unrolled(tok_ids, h_teacher, K=K, pos_offset=1)
        assert len(head_outs) == K and len(h_outs) == K

        max_h_diff = 0.0
        max_logit_diff = 0.0

        for i in range(L):
            # Step k = 0: prefill prefix [0..i] -> (tok_ids[:, 1:i+2], h_teacher[:, 0:i+1], pos=1..i+1)
            pos_0 = torch.arange(1, i + 2, device=device, dtype=torch.long)
            logits_0, h_0_seq, kv = model.forward_step(
                tok_ids[:, 1 : i + 2],
                h_teacher[:, 0 : i + 1, :],
                pos_0,
                kv_cache=None,
                return_logits=True,
            )
            assert logits_0 is not None
            h_curr = h_0_seq[:, -1:, :]
            logits_unrolled_0 = model.compute_logits(head_outs[0][:, i : i + 1, :])

            h_err_0 = float((h_outs[0][:, i : i + 1, :] - h_curr).abs().max().item())
            l_err_0 = float((logits_unrolled_0 - logits_0[:, -1:, :]).abs().max().item())
            max_h_diff = max(max_h_diff, h_err_0)
            max_logit_diff = max(max_logit_diff, l_err_0)

            # Steps k = 1 .. K-1: single-token autoregressive draft steps on KV cache
            for k in range(1, K):
                pos_k = torch.tensor([i + 1 + k], device=device, dtype=torch.long)
                tok_k = tok_ids[:, i + 1 + k : i + 2 + k]
                logits_k, h_k_seq, kv = model.forward_step(
                    tok_k, h_curr, pos_k, kv_cache=kv, return_logits=True
                )
                assert logits_k is not None
                logits_unrolled_k = model.compute_logits(head_outs[k][:, i : i + 1, :])

                h_err = float((h_outs[k][:, i : i + 1, :] - h_k_seq).abs().max().item())
                l_err = float((logits_unrolled_k - logits_k).abs().max().item())
                max_h_diff = max(max_h_diff, h_err)
                max_logit_diff = max(max_logit_diff, l_err)

                h_curr = h_k_seq

    print(f"  max_abs_diff(h_out)  = {max_h_diff:.3e} (tol={tol:.1e})")
    print(f"  max_abs_diff(logits) = {max_logit_diff:.3e} (tol={tol:.1e})")
    assert max_h_diff < tol, f"h_out mismatch: {max_h_diff} >= {tol}"
    assert max_logit_diff < tol, f"logits mismatch: {max_logit_diff} >= {tol}"

    # Verify autograd backward through all K unrolled steps
    if check_backward:
        model.train()
        model.zero_grad(set_to_none=True)
        head_outs_grad, _ = model.forward_unrolled(tok_ids[:1, : K + 3], h_teacher[:1, : K + 3, :], K=K)
        loss = sum(h.float().pow(2).mean() for h in head_outs_grad)
        loss.backward()

        assert model.token_embd.grad is None, "Frozen token_embd should not receive gradients"
        assert model.output_weight.grad is None, "Frozen output_weight should not receive gradients"
        n_with_grad = 0
        for name, p in model.gguf_param_map(include_frozen=False).items():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
                n_with_grad += 1
        assert n_with_grad == 26, f"Expected all 26 trainable params to receive grads, got {n_with_grad}"
        model.zero_grad(set_to_none=True)
        print(f"  [OK] Autograd verified: all {n_with_grad}/26 trainable params have finite gradients; frozen tables untouched.")

    print("[test (a)] PASSED!")


# ---------------------------------------------------------------------------
# Test (b): Parity against real llama.cpp dump (`teacher_extract --verify-parity`)
# ---------------------------------------------------------------------------

def _load_parity_dump(dump_path: str) -> Dict[str, Any]:
    """
    Load parity dump produced by `teacher_extract --mode parity`.
    Supports:
      - `.bin`  (64-byte `Q4PAR001` packed binary format from teacher_extract.cpp)
      - `.json` (Schema-1/2 JSON manifest with inline arrays or sibling `.bin`/`.npy` files)
      - `.npz`  (NumPy compressed archive)
    """
    if dump_path.endswith(".bin"):
        with open(dump_path, "rb") as f:
            hdr = f.read(64)
            if len(hdr) != 64 or hdr[:8] != b"Q4PAR001":
                raise ValueError(f"Invalid Q4PAR001 parity binary header in {dump_path}")
            version, n_tokens, prefill_len, n_steps, top_k, n_embd_nextn, n_vocab = struct.unpack(
                "<7I", hdr[8:36]
            )
            assert version == 1, f"Unsupported Q4PAR001 version {version}"
            tokens = np.frombuffer(f.read(n_tokens * 4), dtype="<i4").astype(np.int64)
            h_target = np.frombuffer(f.read(n_tokens * n_embd_nextn * 4), dtype="<f4").reshape(
                n_tokens, n_embd_nextn
            )
            mtp_h_out = np.frombuffer(f.read(n_steps * n_embd_nextn * 4), dtype="<f4").reshape(
                n_steps, n_embd_nextn
            )
            mtp_top_ids = np.frombuffer(f.read(n_steps * top_k * 4), dtype="<i4").reshape(
                n_steps, top_k
            ).astype(np.int64)
            mtp_top_logits = np.frombuffer(f.read(n_steps * top_k * 4), dtype="<f4").reshape(
                n_steps, top_k
            )

        # Build Schema-1 step list matching teacher_extract.cpp::run_parity:
        # Step 0: catch-up prefill positions 0..prefill_len-1 with [zeros, h_target[0..prefill_len-2]]
        prefill_h = np.zeros((prefill_len, n_embd_nextn), dtype=np.float32)
        if prefill_len > 1:
            prefill_h[1:] = h_target[: prefill_len - 1]
        steps: List[Dict[str, Any]] = [
            {
                "tokens": tokens[:prefill_len],
                "pos": np.arange(0, prefill_len, dtype=np.int64),
                "h_in": prefill_h,
            }
        ]
        # Steps 1..n_steps: draft steps at pos = prefill_len + k
        for k in range(n_steps):
            pos_cur = prefill_len + k
            step_dict: Dict[str, Any] = {
                "tokens": tokens[pos_cur : pos_cur + 1],
                "pos": np.asarray([pos_cur], dtype=np.int64),
                "h_out": mtp_h_out[k : k + 1],
                "top_ids": mtp_top_ids[k : k + 1],
                "top_logits": mtp_top_logits[k : k + 1],
            }
            if k == 0:
                step_dict["h_in"] = h_target[prefill_len - 1 : prefill_len]
            steps.append(step_dict)
        return {"steps": steps}

    if dump_path.endswith(".npz"):
        data = np.load(dump_path, allow_pickle=True)
        return {k: data[k] for k in data.files}
    with open(dump_path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_llama_cpp_parity(
    model: Qwen4MTPBlock,
    dump_path: str,
    h_tol: float = 1e-2,
    logit_tol: float = 1e-2,
    min_cos: float = 0.999,
) -> None:
    """
    Verify `Qwen4MTPBlock.forward_step` matches `llama.cpp`'s `graph_mtp` dump.

    Accepted dump schemas:
      Schema 1 (step-list):
        {
          "steps": [
            {
              "tokens": [int, ...],          # or "tok_ids"
              "pos": [int, ...],             # or "pos_ids" (optional; defaults to running counter)
              "h_in": <array [T, 8192]>,     # optional if step > 0 (chains prev h_out)
              "h_out": <array [T, 8192]>,    # or "h_nextn" (optional per step)
              "logits": <array [..., V]>,    # or "top_ids"/"top_logits"/"top1_id"
            }, ...
          ]
        }

      Schema 2 (flat sequence + optional draft chain):
        {
          "tokens": [int, ...],              # length T
          "pos": [int, ...],                 # optional, defaults to 0..T-1
          "h_in": <array [T, 8192]>,         # or "h_teacher" / "h_tgt"
          "h_out": <array [..., 8192]>,      # or "h_nextn" / "mtp_h_out"
          "logits": <array [..., V]>,        # or "mtp_logits"
          "top1_id": int or [int, ...],      # optional
          "top_ids": [int, ...],             # optional sparse logit comparison
          "top_logits": [float, ...],        # optional sparse logit comparison
        }
    """
    print(f"[test (b)] Verifying numerical parity against llama.cpp dump: {dump_path} ...")
    base_dir = os.path.dirname(os.path.abspath(dump_path))
    dump = _load_parity_dump(dump_path)

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.eval()

    if "steps" in dump:
        steps: List[Dict[str, Any]] = list(dump["steps"])
    else:
        steps = [dump]

    kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    prev_h_out: Optional[torch.Tensor] = None
    running_pos = 0

    worst_h_err = 0.0
    worst_logit_err = 0.0
    worst_cos = 1.0
    total_top1_checked = 0
    total_top1_matched = 0

    with torch.no_grad():
        for step_idx, st in enumerate(steps):
            tok_key = "tokens" if "tokens" in st else "tok_ids"
            toks_np = _load_array_field(st[tok_key], base_dir, dtype=np.int64).reshape(-1)
            T = int(toks_np.shape[0])

            if "pos" in st or "pos_ids" in st:
                pos_key = "pos" if "pos" in st else "pos_ids"
                pos_np = _load_array_field(st[pos_key], base_dir, dtype=np.int64).reshape(-1)
            else:
                pos_np = np.arange(running_pos, running_pos + T, dtype=np.int64)
            running_pos = int(pos_np[-1]) + 1

            h_in_key = next((k for k in ("h_in", "h_teacher", "h_tgt") if k in st), None)
            if h_in_key is not None:
                h_in_np = _load_array_field(st[h_in_key], base_dir, dtype=np.float32)
                if h_in_np.ndim == 1:
                    h_in_np = h_in_np.reshape(T, model.cfg.hc_dim)
                # If teacher provided T-1 rows (shifting pos 0 to zeros like llama.cpp process()), prepend zeros
                if h_in_np.shape[0] == T - 1:
                    h_in_np = np.concatenate(
                        [np.zeros((1, model.cfg.hc_dim), dtype=np.float32), h_in_np], axis=0
                    )
                h_in = torch.from_numpy(h_in_np).unsqueeze(0).to(device=device, dtype=dtype)
            elif prev_h_out is not None and T == 1:
                h_in = prev_h_out[:, -1:, :]
            else:
                raise KeyError(f"Step {step_idx} missing h_in/h_teacher and no prior h_out to chain")

            tok_t = torch.from_numpy(toks_np).unsqueeze(0).to(device=device)
            pos_t = torch.from_numpy(pos_np).to(device=device)

            need_logits = any(
                k in st for k in ("logits", "mtp_logits", "top1_id", "top1_ids", "top_ids", "top_logits")
            )
            logits_pt, h_out_pt, kv_cache = model.forward_step(
                tok_t, h_in, pos_t, kv_cache=kv_cache, return_logits=need_logits
            )
            prev_h_out = h_out_pt

            # Compare h_nextn / h_out
            h_ref_key = next((k for k in ("h_out", "h_nextn", "mtp_h_out") if k in st), None)
            if h_ref_key is not None:
                h_ref_np = _load_array_field(st[h_ref_key], base_dir, dtype=np.float32)
                if h_ref_np.ndim == 1:
                    h_ref_np = h_ref_np.reshape(-1, model.cfg.hc_dim)
                n_ref = h_ref_np.shape[0]
                h_ref = torch.from_numpy(h_ref_np).to(device=device, dtype=torch.float32)
                # Match last n_ref rows (e.g. n_ref == 1 for masked last-token output, or n_ref == T)
                h_cmp = h_out_pt[0, -n_ref:, :].float()
                diff = (h_cmp - h_ref).abs()
                max_err = float(diff.max().item())
                mean_err = float(diff.mean().item())
                cos_sim = float(F.cosine_similarity(h_cmp.reshape(-1), h_ref.reshape(-1), dim=0).item())
                worst_h_err = max(worst_h_err, max_err)
                worst_cos = min(worst_cos, cos_sim)
                print(
                    f"  step {step_idx} h_nextn ({n_ref} rows): "
                    f"max_abs_err={max_err:.6f}, mean_abs_err={mean_err:.6f}, cos={cos_sim:.7f}"
                )

            # Compare full logits if present
            logit_ref_key = next((k for k in ("logits", "mtp_logits") if k in st), None)
            if logit_ref_key is not None:
                assert logits_pt is not None
                l_ref_np = _load_array_field(st[logit_ref_key], base_dir, dtype=np.float32)
                if l_ref_np.ndim == 1:
                    l_ref_np = l_ref_np.reshape(-1, model.cfg.n_vocab)
                n_ref = l_ref_np.shape[0]
                l_ref = torch.from_numpy(l_ref_np).to(device=device, dtype=torch.float32)
                l_cmp = logits_pt[0, -n_ref:, :].float()
                diff = (l_cmp - l_ref).abs()
                max_err = float(diff.max().item())
                mean_err = float(diff.mean().item())
                worst_logit_err = max(worst_logit_err, max_err)

                pred_top1 = l_cmp.argmax(dim=-1)
                ref_top1 = l_ref.argmax(dim=-1)
                matched = int((pred_top1 == ref_top1).sum().item())
                total_top1_checked += n_ref
                total_top1_matched += matched
                print(
                    f"  step {step_idx} logits ({n_ref} rows): "
                    f"max_abs_err={max_err:.6f}, mean_abs_err={mean_err:.6f}, "
                    f"top1={matched}/{n_ref} (pt={pred_top1.tolist()}, ref={ref_top1.tolist()})"
                )

            # Compare sparse top-k logits if present
            if "top_ids" in st and "top_logits" in st:
                assert logits_pt is not None
                top_ids = _load_array_field(st["top_ids"], base_dir, dtype=np.int64)
                top_ref = _load_array_field(st["top_logits"], base_dir, dtype=np.float32)
                if top_ids.ndim == 1:
                    top_ids = top_ids[None, :]
                    top_ref = top_ref[None, :]
                n_ref = top_ids.shape[0]
                l_cmp = logits_pt[0, -n_ref:, :].float()
                idx_t = torch.from_numpy(top_ids).to(device=device)
                gathered = torch.gather(l_cmp, dim=-1, index=idx_t)
                ref_t = torch.from_numpy(top_ref).to(device=device)
                max_err = float((gathered - ref_t).abs().max().item())
                worst_logit_err = max(worst_logit_err, max_err)
                pred_top1 = l_cmp.argmax(dim=-1)
                ref_top1 = idx_t[:, 0]
                matched = int((pred_top1 == ref_top1).sum().item())
                total_top1_checked += n_ref
                total_top1_matched += matched
                print(
                    f"  step {step_idx} top-k logits ({n_ref} rows): "
                    f"max_abs_err={max_err:.6f}, top1={matched}/{n_ref}"
                )

            # Compare explicit top1_id / top1_ids if present (and full logits weren't already checked)
            elif logit_ref_key is None and ("top1_id" in st or "top1_ids" in st):
                assert logits_pt is not None
                k = "top1_id" if "top1_id" in st else "top1_ids"
                ref_ids = np.atleast_1d(np.asarray(st[k], dtype=np.int64))
                n_ref = int(ref_ids.shape[0])
                pred_ids = logits_pt[0, -n_ref:, :].argmax(dim=-1).cpu().numpy()
                matched = int((pred_ids == ref_ids).sum())
                total_top1_checked += n_ref
                total_top1_matched += matched
                print(f"  step {step_idx} top1: {matched}/{n_ref} (pt={pred_ids.tolist()}, ref={ref_ids.tolist()})")

    assert worst_h_err < h_tol, f"h_nextn max_abs_err {worst_h_err:.6f} >= tol {h_tol}"
    assert worst_logit_err < logit_tol, f"logits max_abs_err {worst_logit_err:.6f} >= tol {logit_tol}"
    assert worst_cos >= min_cos, f"h_nextn min cosine {worst_cos:.7f} < min_cos {min_cos}"
    if total_top1_checked > 0:
        assert total_top1_matched == total_top1_checked, (
            f"Top-1 agreement {total_top1_matched}/{total_top1_checked} < 100%"
        )
    print(
        f"[test (b)] PASSED! worst_h_err={worst_h_err:.6f}, "
        f"worst_cos={worst_cos:.7f}, "
        f"worst_logit_err={worst_logit_err:.6f}, "
        f"top1={total_top1_matched}/{total_top1_checked}"
    )


# ---------------------------------------------------------------------------
# Test (c): GGUF export round-trip + model reload check
# ---------------------------------------------------------------------------

def test_gguf_export_roundtrip(gguf_path: str, model: Optional[Qwen4MTPBlock] = None) -> None:
    print(f"[test (c)] GGUF export round-trip on {gguf_path} ...")
    # 1. Binary & Q8_0 self-test in gguf_io
    run_self_test(gguf_path)

    # 2. Export directly from Qwen4MTPBlock.to_gguf_tensors(), reload, and check forward parity
    if model is None:
        model = Qwen4MTPBlock.from_gguf(gguf_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "mtp_exported.gguf")
        export_mtp_gguf(gguf_path, model.to_gguf_tensors(), out_path)

        # Verify file parses cleanly and every tensor shape/type matches template
        h_orig = read_gguf_header(gguf_path)
        h_out = read_gguf_header(out_path)
        assert len(h_orig.tensors) == len(h_out.tensors)
        for t1, t2 in zip(h_orig.tensors, h_out.tensors):
            assert (t1.name, t1.ne, t1.ggml_type, t1.offset) == (t2.name, t2.ne, t2.ggml_type, t2.offset)

        # Reload exported model and verify identical outputs on a test step
        reloaded = Qwen4MTPBlock.from_gguf(out_path)
        g = torch.Generator().manual_seed(99)
        toks = torch.randint(0, model.cfg.n_vocab, (1, 4), generator=g, dtype=torch.long)
        h_in = torch.randn((1, 4, model.cfg.hc_dim), generator=g, dtype=torch.float32)
        pos = torch.arange(1, 5, dtype=torch.long)

        model.eval()
        reloaded.eval()
        with torch.no_grad():
            l1, h1, _ = model.forward_step(toks, h_in, pos)
            l2, h2, _ = reloaded.forward_step(toks, h_in, pos)
            assert l1 is not None and l2 is not None
            h_diff = float((h1 - h2).abs().max().item())
            l_diff = float((l1 - l2).abs().max().item())
            top1_agree = bool((l1.argmax(dim=-1) == l2.argmax(dim=-1)).all().item())

        print(f"  Exported model reload forward diff: h_out={h_diff:.6f}, logits={l_diff:.6f}, top1_agree={top1_agree}")
        assert h_diff < 1e-2, f"Reloaded h_out diff too large: {h_diff}"
        assert l_diff < 1e-2, f"Reloaded logits diff too large: {l_diff}"
        assert top1_agree, "Reloaded model changed top-1 token prediction!"

    print("[test (c)] PASSED!")


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B MTP head parity & GGUF test suite")
    parser.add_argument("--gguf", type=str, default=None, help="Path to mtp-Qwen4-35B-A3B-Q8_0.gguf")
    parser.add_argument(
        "--parity-dump",
        type=str,
        default=None,
        help="Path to reference dump JSON/NPZ produced by `teacher_extract --verify-parity`",
    )
    parser.add_argument("--skip-roundtrip", action="store_true", help="Skip full 2GB GGUF round-trip test")
    parser.add_argument("--h-tol", type=float, default=1e-2, help="Max abs error tolerance on h_nextn (default: 0.01)")
    parser.add_argument("--logit-tol", type=float, default=1e-2, help="Max abs error tolerance on logits (default: 0.01)")
    parser.add_argument("--min-cos", type=float, default=0.999, help="Min cosine similarity on h_nextn (default: 0.999)")
    args = parser.parse_args()

    # Always run fast synthetic test (a) first (proves EAGLE-3 K=4 unrolled == sequential + autograd)
    mini_cfg = Qwen4MTPConfig(
        n_embd=64,
        hc=4,
        hc_rank=16,
        n_head=8,
        n_head_kv=2,
        head_dim=32,
        n_rot=16,
        rope_freq_base=1e7,
        rms_eps=1e-6,
        n_expert=16,
        n_expert_used=4,
        n_ff_exp=32,
        n_ff_shexp=32,
        n_vocab=256,
    )
    mini_model = _init_random_model(mini_cfg)
    test_unrolled_vs_sequential(mini_model, K=4, T=12, B=2, tol=1e-4, check_backward=True)

    # If a real GGUF is provided, load full Qwen4MTPBlock and run full tests
    if args.gguf is not None:
        print(f"\nLoading full Qwen4MTPBlock from {args.gguf} ...")
        model = Qwen4MTPBlock.from_gguf(args.gguf)
        trainable, total = model.count_parameters()
        print(f"  Loaded: trainable={trainable:,} (~{trainable/1e6:.1f}M), total={total:,}")

        test_unrolled_vs_sequential(model, K=4, T=8, B=1, tol=1e-4, check_backward=False)

        if args.parity_dump is not None:
            test_llama_cpp_parity(
                model,
                args.parity_dump,
                h_tol=args.h_tol,
                logit_tol=args.logit_tol,
                min_cos=args.min_cos,
            )
        else:
            print("[test (b)] Skipped (pass --parity-dump <path> to verify against llama.cpp)")

        if not args.skip_roundtrip:
            test_gguf_export_roundtrip(args.gguf, model=model)
    elif args.parity_dump is not None:
        raise ValueError("--parity-dump requires --gguf to load the real MTP weights")

    print("\nALL REQUESTED TESTS PASSED!")


if __name__ == "__main__":
    main()
