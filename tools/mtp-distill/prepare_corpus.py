#!/usr/bin/env python3
"""Stream and build a balanced Qwen4-formatted distillation corpus (train + val + eval prompts).

Target mix:
  - ~35% Reasoning & Chat (OpenThoughts-114k + ultrachat_200k, Qwen4 <|im_start|> / <think> template)
  - ~35% Coding           (python_code_instructions + Evol-Instruct-Code + the-stack-smol / github-code-clean)
  - ~30% Prose / Edu      (fineweb-edu sample-10BT, fallback wikipedia)

Each dataset stream is wrapped in graceful error handling so an unavailable or slow HF dataset
automatically falls back to the remaining sources in the same bucket.

Outputs in --out-dir:
  - train.jsonl        : {"text": "...", "bucket": "...", "source": "..."}
  - val.jsonl          : held-out validation documents (~256K tokens default)
  - eval_prompts.jsonl : 40 held-out prompts ({"prompt": "...", "bucket": "..."}) for --mode eval
  - corpus_stats.json  : summary counts and estimated tokens per bucket/source
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Dict, Iterator, List, Optional, Tuple


# Conservative chars-per-token estimate (Qwen BPE averages ~3.7-4.0 chars/tok on English/code;
# using 3.4 ensures we collect ~10-15% extra tokens so teacher_extract always hits its target seqs).
CHARS_PER_TOK = 3.4


def est_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOK))


def fmt_qwen_turn(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n"


def fmt_qwen_chat(turns: List[Tuple[str, str]]) -> str:
    parts = [fmt_qwen_turn(r, c) for r, c in turns if c and c.strip()]
    return "".join(parts)


# ---------------------------------------------------------------------------
# Dataset-specific streaming adapters
# ---------------------------------------------------------------------------

def _iter_openthoughts(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield (full_text, prompt_prefix) from open-thoughts/OpenThoughts-114k."""
    from datasets import load_dataset

    # Try default config (conversations with <|begin_of_thought|> ... <|end_of_thought|>),
    # then metadata config (explicit problem / deepseek_reasoning / deepseek_solution).
    ds = None
    for cfg in ("default", "metadata"):
        try:
            ds = load_dataset("open-thoughts/OpenThoughts-114k", cfg, split="train", streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=2000)
            break
        except Exception as e:
            print(f"[corpus] OpenThoughts cfg={cfg} unavailable: {e}", file=sys.stderr, flush=True)
            ds = None
    if ds is None:
        return

    thought_re = re.compile(
        r"<\|begin_of_thought\|>\s*(.*?)\s*<\|end_of_thought\|>\s*<\|begin_of_solution\|>\s*(.*?)\s*<\|end_of_solution\|>",
        re.DOTALL,
    )

    for row in ds:
        user_msg = ""
        thought = ""
        answer = ""

        if "conversations" in row and isinstance(row["conversations"], list):
            for turn in row["conversations"]:
                role = (turn.get("from") or turn.get("role") or "").lower()
                val = (turn.get("value") or turn.get("content") or "").strip()
                if role in ("user", "human"):
                    user_msg = val
                elif role in ("assistant", "gpt"):
                    m = thought_re.search(val)
                    if m:
                        thought, answer = m.group(1).strip(), m.group(2).strip()
                    else:
                        answer = val
        elif "problem" in row:
            user_msg = (row.get("problem") or "").strip()
            thought = (row.get("deepseek_reasoning") or row.get("reasoning") or "").strip()
            answer = (row.get("deepseek_solution") or row.get("solution") or "").strip()

        if not user_msg or not (thought or answer):
            continue

        if thought:
            asst = f"<think>\n{thought}\n</think>\n{answer}".strip()
            prompt = fmt_qwen_turn("user", user_msg) + "<|im_start|>assistant\n<think>\n"
        else:
            asst = answer
            prompt = fmt_qwen_turn("user", user_msg) + "<|im_start|>assistant\n"

        full = fmt_qwen_chat([("user", user_msg), ("assistant", asst)])
        if len(full) >= 200:
            yield full, prompt


def _iter_ultrachat(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield (full_text, prompt_prefix) from HuggingFaceH4/ultrachat_200k."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)

    for row in ds:
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        turns: List[Tuple[str, str]] = []
        for m in msgs:
            role = (m.get("role") or "").strip().lower()
            content = (m.get("content") or "").strip()
            if role in ("system", "user", "assistant") and content:
                turns.append((role, content))
        if len(turns) < 2 or turns[0][0] != "user":
            continue
        full = fmt_qwen_chat(turns)
        prompt = fmt_qwen_turn("user", turns[0][1]) + "<|im_start|>assistant\n"
        if len(full) >= 200:
            yield full, prompt


def _iter_smoltalk(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Fallback chat/reasoning dataset: HuggingFaceTB/smoltalk."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        turns = [
            ((m.get("role") or "").strip().lower(), (m.get("content") or "").strip())
            for m in msgs
            if (m.get("role") or "").strip().lower() in ("system", "user", "assistant")
            and (m.get("content") or "").strip()
        ]
        if len(turns) < 2:
            continue
        full = fmt_qwen_chat(turns)
        prompt = fmt_qwen_turn(turns[0][0], turns[0][1]) + "<|im_start|>assistant\n"
        if len(full) >= 200:
            yield full, prompt


def _iter_python_alpaca(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield coding Q&A from iamtarun/python_code_instructions_18k_alpaca."""
    from datasets import load_dataset

    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        out = (row.get("output") or "").strip()
        if not instr or not out:
            continue
        user = f"{instr}\n\n{inp}".strip() if inp else instr
        full = fmt_qwen_chat([("user", user), ("assistant", out)])
        prompt = fmt_qwen_turn("user", user) + "<|im_start|>assistant\n"
        if len(full) >= 160:
            yield full, prompt


def _iter_evol_code(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield coding Q&A from nickrosh/Evol-Instruct-Code-80k-v1."""
    from datasets import load_dataset

    ds = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        out = (row.get("output") or "").strip()
        if not instr or not out:
            continue
        full = fmt_qwen_chat([("user", instr), ("assistant", out)])
        prompt = fmt_qwen_turn("user", instr) + "<|im_start|>assistant\n"
        if len(full) >= 160:
            yield full, prompt


def _iter_raw_code(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield clean source files from bigcode/the-stack-smol or codeparrot/github-code-clean."""
    from datasets import load_dataset

    candidates = [
        ("bigcode/the-stack-smol", None, "content"),
        ("codeparrot/github-code-clean", None, "code"),
        ("ise-uiuc/Magicoder-Evol-Instruct-110K", None, None),
    ]
    for repo, cfg, col in candidates:
        try:
            kwargs = {"split": "train", "streaming": True}
            if cfg:
                ds = load_dataset(repo, cfg, **kwargs)
            else:
                ds = load_dataset(repo, **kwargs)
            ds = ds.shuffle(seed=seed, buffer_size=1000)
            yielded = 0
            for row in ds:
                if col is None:
                    instr = (row.get("instruction") or "").strip()
                    out = (row.get("response") or "").strip()
                    if not instr or not out:
                        continue
                    text = fmt_qwen_chat([("user", instr), ("assistant", out)])
                    prompt = fmt_qwen_turn("user", instr) + "<|im_start|>assistant\n"
                else:
                    text = (row.get(col) or "").strip()
                    if len(text) < 250 or len(text) > 24000:
                        continue
                    prompt = None
                yielded += 1
                yield text, prompt
            if yielded > 0:
                return
        except Exception as e:
            print(f"[corpus] code source {repo} unavailable: {e}", file=sys.stderr, flush=True)


def _iter_fineweb_edu(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Yield educational prose from HuggingFaceFW/fineweb-edu sample-10BT."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) < 300:
            continue
        # Cap very long docs to avoid single-doc dominance while keeping multi-window context
        if len(text) > 16000:
            text = text[:16000]
        # Build a clean continuation prompt from the first ~400 chars
        first_para = text.split("\n")[0][:400].strip()
        prompt = (
            fmt_qwen_turn("user", f"Continue and expand on the following explanation in detail:\n\n{first_para}")
            + "<|im_start|>assistant\n"
        )
        yield text, prompt


def _iter_wikipedia(seed: int) -> Iterator[Tuple[str, Optional[str]]]:
    """Fallback prose dataset: wikimedia/wikipedia."""
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        if len(text) < 300:
            continue
        if len(text) > 16000:
            text = text[:16000]
        full = f"# {title}\n\n{text}" if title else text
        prompt = fmt_qwen_turn("user", f"Write a detailed encyclopedic overview of {title}.") + "<|im_start|>assistant\n" if title else None
        yield full, prompt


# ---------------------------------------------------------------------------
# Bucket collection with automatic failover & redistribution
# ---------------------------------------------------------------------------

def collect_bucket(
    bucket_name: str,
    target_tokens: int,
    sources: List[Tuple[str, float, callable]],
    seed: int,
    max_eval_prompts: int,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], Dict[str, int]]:
    """Stream documents from weighted sources until `target_tokens` is reached."""
    docs: List[Dict[str, str]] = []
    prompts: List[Dict[str, str]] = []
    source_toks: Dict[str, int] = {}

    total_toks = 0
    remaining_toks = target_tokens

    # First pass: draw each source up to its share; track working sources for spillover if any fails
    working_iters: List[Tuple[str, Iterator[Tuple[str, Optional[str]]]]] = []

    for idx, (src_name, weight, fn) in enumerate(sources):
        if remaining_toks <= 0:
            break
        quota = int(target_tokens * weight)
        if quota <= 0:
            continue
        got_toks = 0
        got_docs = 0
        t0 = time.time()
        print(f"[corpus] [{bucket_name}] streaming {src_name} (quota={quota:,} tok)...", flush=True)
        try:
            it = iter(fn(seed + idx * 101))
            for text, prompt in it:
                nt = est_tokens(text)
                docs.append({"text": text, "bucket": bucket_name, "source": src_name})
                if prompt and len(prompts) < max_eval_prompts and len(prompt) < 1200 and (got_docs % 25 == 0):
                    prompts.append({"prompt": prompt, "bucket": bucket_name, "source": src_name})
                got_toks += nt
                got_docs += 1
                if got_toks >= quota:
                    working_iters.append((src_name, it))
                    break
        except Exception as e:
            print(f"[corpus] WARN: source {src_name} failed after {got_toks:,} tok: {e}", file=sys.stderr, flush=True)

        source_toks[src_name] = got_toks
        total_toks += got_toks
        remaining_toks = max(0, target_tokens - total_toks)
        dt = time.time() - t0
        print(f"[corpus] [{bucket_name}] {src_name}: {got_docs:,} docs, ~{got_toks:,} tok in {dt:.1f}s", flush=True)

    # Top-up pass if any earlier source failed or ran short
    if remaining_toks > 0 and working_iters:
        print(f"[corpus] [{bucket_name}] topping up remaining {remaining_toks:,} tok from working sources...", flush=True)
        for src_name, it in working_iters:
            if remaining_toks <= 0:
                break
            extra_toks = 0
            try:
                for text, prompt in it:
                    nt = est_tokens(text)
                    docs.append({"text": text, "bucket": bucket_name, "source": src_name})
                    if prompt and len(prompts) < max_eval_prompts and len(prompt) < 1200:
                        prompts.append({"prompt": prompt, "bucket": bucket_name, "source": src_name})
                    extra_toks += nt
                    total_toks += nt
                    remaining_toks = max(0, target_tokens - total_toks)
                    if remaining_toks <= 0:
                        break
            except Exception as e:
                print(f"[corpus] WARN: top-up from {src_name} stopped: {e}", file=sys.stderr, flush=True)
            source_toks[src_name] = source_toks.get(src_name, 0) + extra_toks

    return docs, prompts, source_toks


def main() -> None:
    ap = argparse.ArgumentParser(description="Build balanced Qwen4 MTP distillation corpus (train/val/eval).")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for train.jsonl / val.jsonl")
    ap.add_argument("--max-tokens", type=int, default=16_000_000, help="Target estimated train tokens (default: 16M)")
    ap.add_argument("--val-tokens", type=int, default=256_000, help="Target estimated val tokens (default: 256K)")
    ap.add_argument("--eval-prompts", type=int, default=40, help="Number of held-out eval prompts (default: 40)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Add 15% safety headroom so teacher_extract always has plenty of packed 512-tok sequences
    total_target = int((args.max_tokens + args.val_tokens) * 1.15)
    reasoning_target = int(total_target * 0.35)
    coding_target = int(total_target * 0.35)
    prose_target = total_target - reasoning_target - coding_target

    print(
        f"[corpus] building corpus: train~{args.max_tokens:,} tok, val~{args.val_tokens:,} tok "
        f"(collecting ~{total_target:,} tok with headroom)",
        flush=True,
    )

    p_per_bucket = max(8, (args.eval_prompts + 2) // 3)

    reasoning_docs, reasoning_prompts, reasoning_stats = collect_bucket(
        "reasoning_chat",
        reasoning_target,
        sources=[
            ("openthoughts_114k", 0.55, _iter_openthoughts),
            ("ultrachat_200k", 0.45, _iter_ultrachat),
            ("smoltalk_fallback", 0.0, _iter_smoltalk),
        ],
        seed=args.seed + 1,
        max_eval_prompts=p_per_bucket + 6,
    )
    # If primary reasoning sources yielded < 50% of quota, invoke smoltalk fallback explicitly
    if sum(reasoning_stats.values()) < reasoning_target * 0.6:
        extra_docs, extra_prompts, extra_stats = collect_bucket(
            "reasoning_chat",
            reasoning_target - sum(reasoning_stats.values()),
            sources=[("smoltalk_fallback", 1.0, _iter_smoltalk)],
            seed=args.seed + 11,
            max_eval_prompts=p_per_bucket,
        )
        reasoning_docs.extend(extra_docs)
        reasoning_prompts.extend(extra_prompts)
        reasoning_stats.update(extra_stats)

    coding_docs, coding_prompts, coding_stats = collect_bucket(
        "coding",
        coding_target,
        sources=[
            ("evol_instruct_code_80k", 0.45, _iter_evol_code),
            ("python_code_alpaca_18k", 0.25, _iter_python_alpaca),
            ("raw_code_stack_github", 0.30, _iter_raw_code),
        ],
        seed=args.seed + 2,
        max_eval_prompts=p_per_bucket + 6,
    )

    prose_docs, prose_prompts, prose_stats = collect_bucket(
        "prose_edu",
        prose_target,
        sources=[
            ("fineweb_edu_10bt", 1.0, _iter_fineweb_edu),
        ],
        seed=args.seed + 3,
        max_eval_prompts=p_per_bucket + 6,
    )
    if sum(prose_stats.values()) < prose_target * 0.6:
        extra_docs, extra_prompts, extra_stats = collect_bucket(
            "prose_edu",
            prose_target - sum(prose_stats.values()),
            sources=[("wikipedia_fallback", 1.0, _iter_wikipedia)],
            seed=args.seed + 31,
            max_eval_prompts=p_per_bucket,
        )
        prose_docs.extend(extra_docs)
        prose_prompts.extend(extra_prompts)
        prose_stats.update(extra_stats)

    all_docs = reasoning_docs + coding_docs + prose_docs
    if not all_docs:
        print("[corpus] ERROR: collected 0 documents!", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(args.seed)
    rng.shuffle(all_docs)

    # Split val (first ~val_tokens * 1.15) and train (rest)
    val_cutoff = int(args.val_tokens * 1.15)
    val_docs: List[Dict[str, str]] = []
    train_docs: List[Dict[str, str]] = []
    val_toks = 0
    train_toks = 0

    for d in all_docs:
        nt = est_tokens(d["text"])
        if val_toks < val_cutoff:
            val_docs.append(d)
            val_toks += nt
        else:
            train_docs.append(d)
            train_toks += nt

    # Balance eval prompts across buckets
    eval_prompts: List[Dict[str, str]] = []
    for plist in (reasoning_prompts, coding_prompts, prose_prompts):
        rng.shuffle(plist)
        eval_prompts.extend(plist[:p_per_bucket])
    rng.shuffle(eval_prompts)
    eval_prompts = eval_prompts[: args.eval_prompts]

    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")
    eval_path = os.path.join(args.out_dir, "eval_prompts.jsonl")
    stats_path = os.path.join(args.out_dir, "corpus_stats.json")

    def write_jsonl(path: str, rows: List[Dict[str, str]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(train_path, train_docs)
    write_jsonl(val_path, val_docs)
    write_jsonl(eval_path, eval_prompts)

    stats = {
        "seed": args.seed,
        "train_docs": len(train_docs),
        "train_est_tokens": train_toks,
        "val_docs": len(val_docs),
        "val_est_tokens": val_toks,
        "eval_prompts": len(eval_prompts),
        "sources": {
            "reasoning_chat": reasoning_stats,
            "coding": coding_stats,
            "prose_edu": prose_stats,
        },
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"[corpus] DONE: train={len(train_docs):,} docs (~{train_toks:,} tok) | "
        f"val={len(val_docs):,} docs (~{val_toks:,} tok) | eval_prompts={len(eval_prompts)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
