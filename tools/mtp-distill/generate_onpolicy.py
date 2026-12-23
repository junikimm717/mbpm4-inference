#!/usr/bin/env python3
"""4-GPU batched on-policy rollout generator for Qwen4-35B-A3B AD-IQ2_XS MTP V2 distillation.

Spawns `N_GPUS` independent `llama-server` instances (one per GPU, ports 8100..8100+N-1)
serving the exact AD-IQ2_XS target model with production sampling parameters
(`temp=1.0, top_p=0.95, top_k=20, min_p=0.0, --jinja --reasoning-format deepseek`),
and keeps all `N_GPUS * concurrency_per_gpu` slots saturated using `asyncio` +
`ThreadPoolExecutor` + stdlib `urllib.request` (zero extra pip deps).

Reconstructs the EXACT Qwen4 chat-templated text (matching Qwen4's Jinja template):
  - System header: `<|im_start|>system\nReasoning effort is set to {high|off}.<|im_end|>\n`
  - User turn:     `<|im_start|>user\n{prompt}<|im_end|>\n`
  - Assistant turn:
      * thinking ON:  `<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n{content}<|im_end|>\n`
                      (if truncated inside `<think>`, omits closing `</think>` and `<|im_end|>`)
      * thinking OFF: `<|im_start|>assistant\n<think></think>{content}<|im_end|>\n`
                      (if truncated by `max_tokens`, omits `<|im_end|>`)

Mixes ~60% thinking-enabled and ~40% thinking-disabled rollouts so both reasoning/`pi`
and direct prose/code are covered on-policy.
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Built-in pi-style coding / debugging / reasoning / explanation prompts
# ---------------------------------------------------------------------------

BUILTIN_PI_PROMPTS: List[Tuple[str, str, Optional[bool]]] = [
    # (bucket, prompt, preferred_thinking: True/False/None)
    ("pi_debug", "A Python asyncio service has p99 latency spiking from 15ms to 800ms whenever a background cache refresh runs, while CPU stays below 40%. Diagnose the root causes and write a minimal fix using non-blocking handoff.", True),
    ("pi_debug", "A C++17 lock-free ring buffer passes single-threaded tests but intermittently drops items under 4 producers and 1 consumer on ARM64 (Apple Silicon) while working on x86-64. Explain the memory ordering bug and provide the fixed C++ implementation.", True),
    ("pi_debug", "Our PyTorch DDP training job on 4 GPUs hangs at the end of epoch 1 right after validation with no Python traceback. Walk through the exact causes and how to reproduce and fix each one.", True),
    ("pi_debug", "A PostgreSQL table with 200M rows has an index on (tenant_id, created_at DESC), yet `SELECT * FROM events WHERE tenant_id = $1 AND status = 'open' ORDER BY created_at DESC LIMIT 50` takes 4 seconds. Explain why the planner chooses a bad plan and give the exact index/query fix.", True),
    ("pi_debug", "A Metal compute shader on Apple Silicon produces slightly different floating-point sums every run on the same input tensor. Explain the causes (atomics, simdgroup reductions, non-associativity, race conditions) and how to make it deterministic.", True),
    ("pi_debug", "A Linux container running a Go HTTP server gets OOMKilled every 18 hours even though `go tool pprof` heap inuse stays flat at 250 MB. Explain what is consuming RSS outside the Go heap and how to prove it.", True),
    ("pi_code", "Write a complete, self-contained Python implementation of a B+ tree supporting insert, search, range scan, and delete, with type annotations and unit tests.", False),
    ("pi_code", "Implement a production-grade TypeScript LRU + TTL cache with O(1) get/set/delete, lazy expiration, periodic sweep, and clean unit tests without external libraries.", False),
    ("pi_code", "Write a clean C++17 implementation of a memory-mapped binary shard reader with bounds checks, endianness helpers, and an iterator over fixed-size records.", False),
    ("pi_code", "Implement a Rust CLI tool (single `main.rs`, stdlib only) that recursively searches files for a regex-free glob/substring pattern in parallel using a bounded thread pool and prints `path:line:text`.", False),
    ("pi_code", "Write a Python script that parses a git unified diff from stdin, extracts modified function names for Python and C++ hunks, and outputs a structured JSON summary.", True),
    ("pi_code", "Implement a PyTorch custom `autograd.Function` for memory-efficient chunked cross-entropy + Jensen-Shannon divergence over a 250K vocabulary, including exact backward for both inputs and weights.", True),
    ("pi_code", "Write a complete Python implementation of Myers' O(ND) diff algorithm that produces minimal unified diffs and handles empty files and trailing newlines properly.", True),
    ("pi_code", "Write a clean SQLite-backed job queue in Python supporting retries with exponential backoff, visibility timeouts, dead-lettering, and safe concurrent workers using WAL mode.", False),
    ("pi_code", "Implement a fast SIMD-friendly C++17 Q8_0 symmetric block quantizer and dequantizer (block size 32, fp16 scale) with round-half-away-from-zero semantics and a unit test verifying edge cases.", True),
    ("pi_code", "Write a TypeScript streaming JSONL parser that handles arbitrary chunk boundaries, multi-byte UTF-8 splits, and backpressure using Web Streams (`TransformStream`).", False),
    ("pi_refactor", "Refactor a monolithic 400-line Python CLI script that mixes argument parsing, HTTP retries, SQLite writes, and report formatting into a clean, testable modular design. Show the interfaces and concrete code for each module.", True),
    ("pi_refactor", "You are reviewing a PR that adds speculative decoding verification to a C++ inference engine. List the 8 most dangerous subtle bugs to check for (KV cache rollback, RoPE positions, recurrent state snapshots, RNG seeding, residual sampling, EOG handling, batch alignment, memory leaks).", True),
    ("pi_reasoning", "Prove that the total variation distance TVD(P, Q) satisfies TVD(P, Q)^2 <= 2 * JSD(P || Q) using Pinsker's inequality, and explain why JSD is often preferred over forward KL when distilling a speculative-decoding draft model.", True),
    ("pi_reasoning", "A speculative decoding draft head proposes K=4 tokens sequentially with per-step acceptance probabilities p1=0.80, p2=0.72, p3=0.65, p4=0.60. Derive the exact expected number of tokens generated per target verify step (including the bonus token) and compute the optimal K when drafting costs 1ms/token and verifying 1+K tokens costs 14 + 2.2*K ms.", True),
    ("pi_reasoning", "Suppose a Mixture-of-Experts layer has 256 experts and activates top-8 per token. Derive the expected number of distinct experts touched by a batch of B independent tokens under uniform routing, and evaluate for B=1, 2, 5, 16, 64. Explain what this implies for memory-bandwidth-bound speculative verification.", True),
    ("pi_reasoning", "You have two coins: one fair, one biased with P(H)=0.75. You pick one uniformly at random and flip it 6 times, observing 5 heads and 1 tail. Compute the exact posterior probability that you picked the biased coin, and the predictive probability that the 7th flip is heads.", True),
    ("pi_reasoning", "Design an exact O(L^2) parallel attention scheme for EAGLE-3 K-step multi-token prediction training so that every prefix position i attends to prefix keys 0..i plus its own K-step draft chain without leaking future ground-truth hidden states.", True),
    ("pi_explain", "Explain in detail how Gated DeltaNet (linear attention with recurrent state matrix S_t) differs from standard KV-cache softmax attention during prefill, decode, and speculative-decoding rollback.", False),
    ("pi_explain", "Explain how flash attention avoids materializing the N x N attention score matrix in HBM, walking through online softmax rescaling, tiling dimensions, and why causal masking gives roughly a 2x speedup.", False),
    ("pi_explain", "Compare TCP CUBIC and TCP BBR congestion control algorithms in detail: loss-based vs bottleneck-bandwidth/RTT probing, fairness when sharing a queue, bufferbloat behavior, and failure modes.", False),
    ("pi_explain", "Explain how Linux page cache, mmap, madvise(MADV_WILLNEED), and copy-on-write interact when multiple worker processes read the same multi-gigabyte binary dataset file.", False),
    ("pi_explain", "Give a clear, thorough technical explanation of how Apple Silicon unified memory, SLC (System Level Cache), and Metal threadgroup memory work together when running quantized LLM matrix-vector multiplications.", False),
    ("pi_explain", "Explain how BPE tokenization handles UTF-8 byte fallback, special control tokens, and why prompt boundary tokenization artifacts happen when concatenating strings without careful special-token boundaries.", False),
    ("pi_explain", "Explain how modern distributed consensus (Raft) guarantees log matching and leader completeness, including the subtle Figure 8 bug where a leader must not commit entries from previous terms by counting replicas alone.", True),
    ("pi_code", "Write a Bash script with strict error handling (`set -euo pipefail`) that manages a file-based GPU lock using `flock` or atomic `mkdir`, detects stale PIDs, traps SIGINT/SIGTERM cleanly, and runs a wrapped command.", False),
    ("pi_code", "Implement a minimal Python HTTP/1.1 client pool on top of `urllib.request` and `asyncio` that keeps N worker slots saturated against M local servers, tracks moving-window throughput, and shuts down subprocesses reliably on KeyboardInterrupt.", True),
    ("pi_debug", "A CUDA kernel for grouped top-k softmax runs 4x slower on L40S than roofline predicts. Walk through the exact Nsight Compute metrics to inspect (warp stall reasons, occupancy, L2 hit rate, bank conflicts, register spills) and how to fix each bottleneck.", True),
    ("pi_code", "Implement a complete Python recursive-descent expression parser and evaluator supporting +, -, *, /, ^ (right-associative), unary minus, parentheses, variables, and clear syntax error messages with column offsets.", False),
    ("pi_code", "Write a C++17 thread-safe work-stealing deque or bounded MPMC queue with clean shutdown semantics and a stress test spawning 8 threads.", True),
    ("pi_explain", "Explain the mechanics of Leviathan et al. probabilistic speculative decoding rejection sampling: why accepting with probability min(1, p(x)/q(x)) and resampling from norm(max(0, p - q)) on rejection preserves the exact target distribution p(x).", False),
    ("pi_reasoning", "Find all positive integers n such that n^2 + 3n + 11 is divisible by n + 2, and prove that your list is complete.", True),
    ("pi_code", "Write a Python utility that reads a GGUF v3 binary header without loading tensor weights, prints metadata key-value pairs and tensor shapes/types/byte offsets, and validates 32-byte alignment.", False),
    ("pi_explain", "Explain the differences between Q8_0, Q4_K_M, and IQ2_XS quantization schemes in ggml: block structure, scale factors, codebook/importance-matrix usage, and decode bandwidth vs compute trade-offs.", False),
    ("pi_debug", "An OpenAI-compatible inference server returns empty `content` and populated `reasoning_content` when `max_tokens` is reached mid-thought. Explain how downstream clients and training pipelines should handle `finish_reason == 'length'` so they neither crash nor corrupt chat transcripts.", True),
]


# ---------------------------------------------------------------------------
# Qwen4 chat formatting & OpenAI JSON response reconstruction
# ---------------------------------------------------------------------------

_THINK_PAIR_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>(.*)", re.DOTALL)


def format_qwen4_eval_prompt(
    user_prompt: str,
    enable_thinking: bool,
    system_prompt: str = "",
) -> str:
    """Build the EXACT Qwen4 prompt prefix matching Qwen4's Jinja chat template."""
    effort = "high" if enable_thinking else "off"
    parts = [f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"]
    if system_prompt and system_prompt.strip():
        parts.append(f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    header = "".join(parts)
    if enable_thinking:
        return header + "<think>\n"
    return header + "<think></think>"


def build_chat_request_payload(
    user_prompt: str,
    enable_thinking: bool,
    max_gen_tokens: int,
    temp: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    system_prompt: str = "",
) -> Dict[str, Any]:
    """Build an OpenAI `/v1/chat/completions` request payload matching `serve.sh`."""
    messages: List[Dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_prompt})
    payload: Dict[str, Any] = {
        "messages": messages,
        "max_tokens": int(max_gen_tokens),
        "temperature": float(temp),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "min_p": float(min_p),
        "cache_prompt": False,
    }
    if enable_thinking:
        payload["reasoning_effort"] = "high"
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        payload["reasoning_effort"] = "off"
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def extract_reasoning_and_content(
    choice: Dict[str, Any],
    enable_thinking: bool,
) -> Tuple[str, str, bool, str]:
    """Extract `(reasoning, content, thought_closed, finish_reason)` from an OpenAI choice dict.

    Handles BOTH:
      1. `llama-server --reasoning-format deepseek` returning separate `message.reasoning_content`
         and `message.content`.
      2. Inline `<think>...</think>...` (or truncated unclosed `<think>...`) inside `message.content`.
    """
    msg = choice.get("message") or {}
    finish_reason = str(choice.get("finish_reason") or "stop")

    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    reasoning_str = str(reasoning) if reasoning is not None else ""
    content_str = str(msg.get("content") or "")

    thought_closed = True

    if reasoning_str:
        # llama-server --reasoning-format deepseek separated reasoning_content.
        # If truncated by max_tokens before emitting any answer content, the model never closed </think>.
        if finish_reason == "length" and not content_str.strip():
            thought_closed = False
    else:
        # Check for inline <think>...</think> or unclosed <think>... inside content
        m_pair = _THINK_PAIR_RE.search(content_str)
        if m_pair:
            reasoning_str = m_pair.group(1)
            content_str = m_pair.group(2)
            thought_closed = True
        else:
            m_open = _THINK_OPEN_RE.search(content_str)
            if m_open:
                reasoning_str = m_open.group(1)
                content_str = ""
                thought_closed = False
            elif enable_thinking and finish_reason == "length" and not content_str.strip():
                thought_closed = False

    return reasoning_str.strip(), content_str.strip(), thought_closed, finish_reason


def reconstruct_qwen4_rollout(
    user_prompt: str,
    response_json: Dict[str, Any],
    enable_thinking: bool,
    system_prompt: str = "",
) -> Tuple[Optional[str], int, int]:
    """Reconstruct exact Qwen4 chat text from an OpenAI `/v1/chat/completions` response.

    Returns:
        `(full_text_or_none, prompt_tokens, completion_tokens)`
    """
    choices = response_json.get("choices")
    if not choices or not isinstance(choices, list):
        return None, 0, 0

    choice = choices[0]
    reasoning, content, thought_closed, finish_reason = extract_reasoning_and_content(
        choice, enable_thinking
    )

    if not reasoning and not content:
        return None, 0, 0

    effort = "high" if enable_thinking else "off"
    parts: List[str] = [
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n",
    ]
    if system_prompt and system_prompt.strip():
        parts.append(f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n")
    parts.extend([
        f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n",
        "<|im_start|>assistant\n",
    ])

    if reasoning:
        if thought_closed:
            parts.append(f"<think>\n{reasoning}\n</think>\n{content}")
        else:
            # Truncated mid-thought: do NOT emit a synthetic </think> or <|im_end|>
            parts.append(f"<think>\n{reasoning}")
    elif enable_thinking:
        # Thinking was enabled, model emitted empty thought + content
        if thought_closed:
            parts.append(f"<think>\n\n</think>\n{content}")
        else:
            parts.append(f"<think>\n{content}")
    else:
        # Thinking disabled: Qwen4 Jinja template prefills `<think></think>` before assistant content
        parts.append(f"<think></think>{content}")

    if finish_reason == "stop":
        parts.append("<|im_end|>\n")

    full_text = "".join(parts)

    usage = response_json.get("usage") or {}
    timings = response_json.get("timings") or {}
    prompt_toks = int(usage.get("prompt_tokens") or timings.get("prompt_n") or max(1, len(user_prompt) // 4))
    comp_toks = int(usage.get("completion_tokens") or timings.get("predicted_n") or max(1, (len(reasoning) + len(content)) // 4))

    return full_text, prompt_toks, comp_toks


# ---------------------------------------------------------------------------
# Prompt source streaming (HF datasets + optional JSONL + built-in pi prompts)
# ---------------------------------------------------------------------------

def _iter_prompts_from_jsonl(path: str) -> Iterator[Tuple[str, str, Optional[bool], Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            p = (obj.get("prompt") or obj.get("instruction") or obj.get("question") or obj.get("text") or "").strip()
            if len(p) < 15 or len(p) > 3500:
                continue
            bucket = str(obj.get("bucket") or "custom")
            pref = obj.get("enable_thinking")
            if not isinstance(pref, bool):
                pref = None
            meta: Dict[str, Any] = {}
            if isinstance(obj.get("force_thinking"), bool):
                meta["force_thinking"] = obj["force_thinking"]
            if isinstance(obj.get("system"), str) and obj["system"].strip():
                meta["system"] = obj["system"].strip()
            if isinstance(obj.get("temperature"), (int, float)):
                meta["temperature"] = float(obj["temperature"])
            if isinstance(obj.get("top_p"), (int, float)):
                meta["top_p"] = float(obj["top_p"])
            yield bucket, p, pref, meta


def _iter_hf_openthoughts(seed: int) -> Iterator[Tuple[str, str, Optional[bool]]]:
    from datasets import load_dataset

    ds = None
    for cfg in ("default", "metadata"):
        try:
            ds = load_dataset("open-thoughts/OpenThoughts-114k", cfg, split="train", streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=2000)
            break
        except Exception as e:
            print(f"[onpolicy] OpenThoughts cfg={cfg} unavailable: {e}", file=sys.stderr, flush=True)
    if ds is None:
        return

    for row in ds:
        user_msg = ""
        if "conversations" in row and isinstance(row["conversations"], list):
            for turn in row["conversations"]:
                role = (turn.get("from") or turn.get("role") or "").lower()
                if role in ("user", "human"):
                    user_msg = (turn.get("value") or turn.get("content") or "").strip()
                    break
        elif "problem" in row:
            user_msg = (row.get("problem") or "").strip()
        if 30 <= len(user_msg) <= 2200:
            yield "openthoughts", user_msg, True


def _iter_hf_evol_code(seed: int) -> Iterator[Tuple[str, str, Optional[bool]]]:
    from datasets import load_dataset

    ds = load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        if 30 <= len(instr) <= 2200:
            yield "evol_code", instr, None


def _iter_hf_python_alpaca(seed: int) -> Iterator[Tuple[str, str, Optional[bool]]]:
    from datasets import load_dataset

    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        p = f"{instr}\n\n{inp}".strip() if inp else instr
        if 30 <= len(p) <= 2200:
            yield "python_alpaca", p, None


def _iter_hf_magicoder(seed: int) -> Iterator[Tuple[str, str, Optional[bool]]]:
    from datasets import load_dataset

    ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        instr = (row.get("instruction") or "").strip()
        if 30 <= len(instr) <= 2200:
            yield "magicoder", instr, None


def _iter_hf_ultrachat(seed: int) -> Iterator[Tuple[str, str, Optional[bool]]]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for row in ds:
        msgs = row.get("messages")
        if not isinstance(msgs, list) or not msgs:
            continue
        first = msgs[0]
        if (first.get("role") or "").lower() != "user":
            continue
        p = (first.get("content") or "").strip()
        if 30 <= len(p) <= 2000:
            yield "ultrachat", p, None


def _iter_hf_fineweb_edu(seed: int) -> Iterator[Tuple[str, str, Optional[bool]]]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    templates = [
        "Explain the following topic clearly and thoroughly, expanding with concrete technical details and examples:\n\n{excerpt}",
        "Write a detailed, well-structured educational continuation of the following excerpt:\n\n{excerpt}",
        "Summarize the core ideas in the passage below and then dive deeper into the underlying mechanisms:\n\n{excerpt}",
    ]
    idx = 0
    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) < 250:
            continue
        excerpt = text.split("\n")[0][:500].strip()
        if len(excerpt) < 80:
            excerpt = text[:500].strip()
        p = templates[idx % len(templates)].format(excerpt=excerpt)
        idx += 1
        yield "fineweb_edu", p, False


def collect_prompt_pool(
    n_needed: int,
    seed: int,
    prompts_jsonl: str = "",
    include_builtin: bool = True,
) -> List[Tuple[str, str, Optional[bool], Dict[str, Any]]]:
    """Collect `n_needed` diverse prompts from custom JSONL, built-in pi prompts, and HF datasets."""
    rng = random.Random(seed)
    pool: List[Tuple[str, str, Optional[bool], Dict[str, Any]]] = []
    seen: set[int] = set()

    def add_item(item: Tuple[str, str, Optional[bool], Dict[str, Any]]) -> bool:
        h = hash(item[1][:200])
        if h in seen:
            return False
        seen.add(h)
        pool.append(item)
        return True

    # Include built-in English pi-style prompts unless disabled (e.g. for pure Korean/multilingual pools)
    if include_builtin:
        for b, p, pref in BUILTIN_PI_PROMPTS:
            add_item((b, p, pref, {}))

    if prompts_jsonl:
        print(f"[onpolicy] loading prompts from {prompts_jsonl} ...", flush=True)
        for item in _iter_prompts_from_jsonl(prompts_jsonl):
            add_item(item)
            if len(pool) >= n_needed:
                break
        if len(pool) >= n_needed or not include_builtin:
            rng.shuffle(pool)
            print(f"[onpolicy] loaded {len(pool):,} prompts from {prompts_jsonl} (no HF fallback)", flush=True)
            return pool[:n_needed]

    remaining = max(0, n_needed - len(pool))
    if remaining == 0:
        rng.shuffle(pool)
        return pool[:n_needed]

    # Weighted mix across HF datasets (reasoning + code + chat + prose)
    hf_sources = [
        ("openthoughts_114k", 0.24, _iter_hf_openthoughts),
        ("evol_instruct_code", 0.20, _iter_hf_evol_code),
        ("magicoder_110k", 0.16, _iter_hf_magicoder),
        ("python_alpaca_18k", 0.10, _iter_hf_python_alpaca),
        ("ultrachat_200k", 0.16, _iter_hf_ultrachat),
        ("fineweb_edu_10bt", 0.14, _iter_hf_fineweb_edu),
    ]

    working_iters: List[Tuple[str, Iterator[Tuple[str, str, Optional[bool]]]]] = []
    for idx, (name, weight, fn) in enumerate(hf_sources):
        quota = max(50, int(remaining * weight))
        got = 0
        t0 = time.time()
        print(f"[onpolicy] streaming prompts from {name} (quota={quota:,})...", flush=True)
        try:
            it = iter(fn(seed + idx * 131))
            for b, p, pref in it:
                if add_item((b, p, pref, {})):
                    got += 1
                if got >= quota:
                    working_iters.append((name, it))
                    break
        except Exception as e:
            print(f"[onpolicy] WARN: source {name} failed after {got:,} prompts: {e}", file=sys.stderr, flush=True)
        print(f"[onpolicy] {name}: collected {got:,} prompts in {time.time() - t0:.1f}s", flush=True)

    # Top up from working sources if any source failed or came up short
    if len(pool) < n_needed and working_iters:
        print(f"[onpolicy] topping up {n_needed - len(pool):,} prompts from working sources...", flush=True)
        for name, it in working_iters:
            if len(pool) >= n_needed:
                break
            try:
                for b, p, pref in it:
                    add_item((b, p, pref, {}))
                    if len(pool) >= n_needed:
                        break
            except Exception as e:
                print(f"[onpolicy] WARN: top-up from {name} stopped: {e}", file=sys.stderr, flush=True)

    rng.shuffle(pool)
    print(f"[onpolicy] total prompt pool ready: {len(pool):,} unique prompts", flush=True)
    return pool


# ---------------------------------------------------------------------------
# llama-server lifecycle management & HTTP client
# ---------------------------------------------------------------------------

def _http_get_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 300
    except Exception:
        return False


def _http_post_json(url: str, body: Dict[str, Any], timeout: float = 180.0) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def spawn_llama_servers(
    llama_server_bin: str,
    target_model: str,
    n_gpus: int,
    concurrency_per_gpu: int,
    base_port: int,
    log_dir: str,
) -> List[Tuple[int, subprocess.Popen, str]]:
    """Spawn `n_gpus` independent `llama-server` processes and wait for `/health`."""
    os.makedirs(log_dir, exist_ok=True)
    procs: List[Tuple[int, subprocess.Popen, str]] = []

    for g in range(n_gpus):
        port = base_port + g
        log_path = os.path.join(log_dir, f"llama_server_gpu{g}.log")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)

        ctx_sz = max(32768, concurrency_per_gpu * 2048)
        cmd = [
            llama_server_bin,
            "-m", target_model,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "999",
            "-fa", "on",
            "-ctk", "f16",
            "-ctv", "f16",
            "-c", str(ctx_sz),
            "-np", str(concurrency_per_gpu),
            "-b", "2048",
            "-ub", "1024",
            "--jinja",
            "--reasoning-format", "deepseek",
            "--temp", "1.0",
            "--top-p", "0.95",
            "--top-k", "20",
            "--min-p", "0.0",
        ]
        log_f = open(log_path, "wb")
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        log_f.close()
        procs.append((port, proc, log_path))
        print(f"[onpolicy] spawned GPU {g} llama-server pid={proc.pid} port={port} (-np {concurrency_per_gpu})", flush=True)

    # Wait for all servers to report /health OK (up to 240s)
    t0 = time.time()
    ready = [False] * n_gpus
    while not all(ready):
        if time.time() - t0 > 240.0:
            raise RuntimeError(f"Timed out waiting for llama-server workers to become healthy: ready={ready}")
        for idx, (port, proc, log_path) in enumerate(procs):
            if ready[idx]:
                continue
            rc = proc.poll()
            if rc is not None:
                tail = ""
                try:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
                        tail = "".join(lf.readlines()[-40:])
                except Exception:
                    pass
                raise RuntimeError(f"llama-server GPU {idx} (port {port}) exited early rc={rc}:\n{tail}")
            if _http_get_ok(f"http://127.0.0.1:{port}/health", timeout=2.0):
                ready[idx] = True
                print(f"[onpolicy] GPU {idx} port={port} healthy ({time.time() - t0:.1f}s)", flush=True)
        if not all(ready):
            time.sleep(1.0)

    return procs


def kill_llama_servers(procs: List[Tuple[int, subprocess.Popen, str]]) -> None:
    """Cleanly terminate (and SIGKILL fallback) all spawned llama-server workers."""
    for port, proc, _ in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
    deadline = time.time() + 10.0
    for port, proc, _ in procs:
        rem = max(0.1, deadline - time.time())
        try:
            proc.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Async batched rollout orchestration
# ---------------------------------------------------------------------------

async def run_rollouts_async(
    ports: List[int],
    concurrency_per_gpu: int,
    work_items: List[Tuple[str, str, bool, Dict[str, Any]]],
    max_gen_tokens: int,
    target_train_tokens: int,
    target_val_tokens: int,
    out_train_path: str,
    out_val_path: str,
    request_timeout: float = 180.0,
) -> Dict[str, Any]:
    """Keep all `len(ports) * concurrency_per_gpu` slots saturated until token budgets are met."""
    total_target = target_train_tokens + target_val_tokens
    queue: asyncio.Queue[Optional[Tuple[str, str, bool, Dict[str, Any]]]] = asyncio.Queue()

    # Fill queue (wrap around work_items with fresh randomness if somehow exhausted before token target)
    item_cursor = 0

    def enqueue_more(batch_n: int = 512) -> None:
        nonlocal item_cursor
        if not work_items:
            return
        for _ in range(batch_n):
            queue.put_nowait(work_items[item_cursor % len(work_items)])
            item_cursor += 1

    enqueue_more(max(2048, len(ports) * concurrency_per_gpu * 8))

    state = {
        "val_tokens": 0,
        "train_tokens": 0,
        "val_docs": 0,
        "train_docs": 0,
        "think_docs": 0,
        "nothink_docs": 0,
        "completed_reqs": 0,
        "failed_reqs": 0,
        "skipped_short": 0,
        "prompt_tokens_total": 0,
        "completion_tokens_total": 0,
        "done": False,
    }
    bucket_tokens: Dict[str, int] = {}

    for p in (out_train_path, out_val_path):
        d = os.path.dirname(os.path.abspath(p))
        if d:
            os.makedirs(d, exist_ok=True)

    f_train = open(out_train_path, "w", encoding="utf-8")
    f_val = open(out_val_path, "w", encoding="utf-8")

    loop = asyncio.get_running_loop()
    total_slots = len(ports) * concurrency_per_gpu
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=total_slots)
    t_start = time.time()

    async def progress_reporter() -> None:
        while not state["done"]:
            await asyncio.sleep(30.0)
            if state["done"]:
                break
            dt = max(1e-6, time.time() - t_start)
            got_toks = state["val_tokens"] + state["train_tokens"]
            gen_tps = state["completion_tokens_total"] / dt
            tot_tps = got_toks / dt
            rem_toks = max(0, total_target - got_toks)
            eta_s = (rem_toks / tot_tps) if tot_tps > 0 else 0.0
            pct = 100.0 * got_toks / max(1, total_target)
            print(
                f"[onpolicy] {got_toks:,}/{total_target:,} tok ({pct:.1f}%) | "
                f"total={tot_tps:,.0f} tok/s (gen={gen_tps:,.0f} tok/s) | "
                f"docs={state['train_docs'] + state['val_docs']:,} "
                f"(think={state['think_docs']:,}, no_think={state['nothink_docs']:,}, err={state['failed_reqs']}) | "
                f"ETA={eta_s / 60.0:.1f}m",
                flush=True,
            )

    async def worker(gpu_idx: int, slot_idx: int, port: int) -> None:
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        while not state["done"]:
            if queue.qsize() < total_slots * 2:
                enqueue_more(512)
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                await asyncio.sleep(0.05)
                continue
            if item is None:
                break

            bucket, prompt_text, enable_thinking, meta = item
            sys_prompt = str(meta.get("system") or "")
            req_temp = float(meta.get("temperature", 1.0))
            req_top_p = float(meta.get("top_p", 0.95))
            payload = build_chat_request_payload(
                user_prompt=prompt_text,
                enable_thinking=enable_thinking,
                max_gen_tokens=max_gen_tokens,
                temp=req_temp,
                top_p=req_top_p,
                system_prompt=sys_prompt,
            )

            resp: Optional[Dict[str, Any]] = None
            for attempt in range(2):
                try:
                    resp = await loop.run_in_executor(
                        executor, _http_post_json, url, payload, request_timeout
                    )
                    break
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
                    state["failed_reqs"] += 1
                    if attempt == 0:
                        await asyncio.sleep(1.0)
                    else:
                        if state["failed_reqs"] <= 20 or state["failed_reqs"] % 50 == 0:
                            print(
                                f"[onpolicy] WARN gpu={gpu_idx} slot={slot_idx} request failed ({e})",
                                file=sys.stderr,
                                flush=True,
                            )

            if resp is None or state["done"]:
                continue

            full_text, p_toks, c_toks = reconstruct_qwen4_rollout(
                prompt_text, resp, enable_thinking, system_prompt=sys_prompt
            )
            if full_text is None or c_toks < 8:
                state["skipped_short"] += 1
                continue

            doc_toks = p_toks + c_toks
            row = {
                "text": full_text,
                "bucket": bucket,
                "source": "onpolicy_ad_iq2_xs",
                "enable_thinking": enable_thinking,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
            }
            line = json.dumps(row, ensure_ascii=False) + "\n"

            # Route first target_val_tokens to val, rest to train (prompts are already shuffled)
            if state["val_tokens"] < target_val_tokens:
                f_val.write(line)
                state["val_tokens"] += doc_toks
                state["val_docs"] += 1
            else:
                f_train.write(line)
                state["train_tokens"] += doc_toks
                state["train_docs"] += 1

            state["completed_reqs"] += 1
            state["prompt_tokens_total"] += p_toks
            state["completion_tokens_total"] += c_toks
            if enable_thinking:
                state["think_docs"] += 1
            else:
                state["nothink_docs"] += 1
            bucket_tokens[bucket] = bucket_tokens.get(bucket, 0) + doc_toks

            if state["val_tokens"] >= target_val_tokens and state["train_tokens"] >= target_train_tokens:
                state["done"] = True
                break

    reporter_task = asyncio.create_task(progress_reporter())
    worker_tasks = [
        asyncio.create_task(worker(g, s, port))
        for g, port in enumerate(ports)
        for s in range(concurrency_per_gpu)
    ]

    try:
        await asyncio.gather(*worker_tasks)
    finally:
        state["done"] = True
        reporter_task.cancel()
        try:
            await reporter_task
        except asyncio.CancelledError:
            pass
        f_train.flush()
        f_val.flush()
        f_train.close()
        f_val.close()
        executor.shutdown(wait=False)

    dt = max(1e-6, time.time() - t_start)
    tot_toks = state["val_tokens"] + state["train_tokens"]
    stats = {
        **state,
        "elapsed_sec": round(dt, 1),
        "total_tokens": tot_toks,
        "total_tok_per_sec": round(tot_toks / dt, 1),
        "gen_tok_per_sec": round(state["completion_tokens_total"] / dt, 1),
        "bucket_tokens": bucket_tokens,
    }
    print(
        f"[onpolicy] DONE in {dt / 60.0:.1f}m: train={state['train_docs']:,} docs ({state['train_tokens']:,} tok) | "
        f"val={state['val_docs']:,} docs ({state['val_tokens']:,} tok) | "
        f"total={stats['total_tok_per_sec']:,.0f} tok/s (gen={stats['gen_tok_per_sec']:,.0f} tok/s)",
        flush=True,
    )
    return stats


# ---------------------------------------------------------------------------
# Self-test (CPU-only, no GPU / server needed)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    print("[self-test] Testing generate_onpolicy prompt formatting & OpenAI JSON parsing ...")

    # 1. Request payloads (thinking ON vs OFF)
    p_on = build_chat_request_payload("Explain TCP BBR.", enable_thinking=True, max_gen_tokens=768)
    assert p_on["reasoning_effort"] == "high"
    assert p_on["chat_template_kwargs"] == {"enable_thinking": True}
    assert p_on["temperature"] == 1.0 and p_on["top_p"] == 0.95 and p_on["top_k"] == 20 and p_on["min_p"] == 0.0

    p_off = build_chat_request_payload("Explain TCP BBR.", enable_thinking=False, max_gen_tokens=768)
    assert p_off["reasoning_effort"] == "off"
    assert p_off["chat_template_kwargs"] == {"enable_thinking": False}

    # 2. Separate reasoning_content + content (--reasoning-format deepseek, finish_reason=stop)
    resp_deepseek = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "First consider BBR pacing gain and bottleneck bandwidth.",
                    "content": "BBR estimates bottleneck bandwidth and minimum RTT.",
                },
            }
        ],
        "usage": {"prompt_tokens": 25, "completion_tokens": 60},
    }
    txt1, pt1, ct1 = reconstruct_qwen4_rollout("Explain TCP BBR.", resp_deepseek, enable_thinking=True)
    assert txt1 is not None and pt1 == 25 and ct1 == 60
    assert txt1 == (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\nExplain TCP BBR.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
        "First consider BBR pacing gain and bottleneck bandwidth.\n"
        "</think>\n"
        "BBR estimates bottleneck bandwidth and minimum RTT.<|im_end|>\n"
    ), f"Unexpected deepseek reconstruction:\n{txt1!r}"

    # 3. Inline <think>...</think> in content (fallback when reasoning_content is absent)
    resp_inline = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "<think>\nStep 1: check invariant.\n</think>\nThe answer is 42.",
                },
            }
        ],
        "usage": {"prompt_tokens": 18, "completion_tokens": 30},
    }
    txt2, _, _ = reconstruct_qwen4_rollout("Solve x.", resp_inline, enable_thinking=True)
    assert txt2 is not None
    assert "<think>\nStep 1: check invariant.\n</think>\nThe answer is 42.<|im_end|>\n" in txt2

    # 4. Truncated mid-thought (finish_reason == "length", empty content): MUST NOT add fake </think> or <|im_end|>
    resp_trunc_think = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Let me carefully derive step 1, step 2, step 3...",
                    "content": "",
                },
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 768},
    }
    txt3, _, _ = reconstruct_qwen4_rollout("Hard proof.", resp_trunc_think, enable_thinking=True)
    assert txt3 is not None
    assert "</think>" not in txt3 and "<|im_end|>\n<|im_start|>assistant\n<think>\nLet me carefully" in txt3
    assert not txt3.endswith("<|im_end|>\n"), "Truncated rollout must not append <|im_end|>"

    # 5. Inline unclosed <think> truncation
    resp_inline_trunc = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": "<think>\nStill thinking about edge cases...",
                },
            }
        ],
        "usage": {"prompt_tokens": 20, "completion_tokens": 768},
    }
    txt4, _, _ = reconstruct_qwen4_rollout("Edge cases.", resp_inline_trunc, enable_thinking=True)
    assert txt4 is not None and "</think>" not in txt4 and not txt4.endswith("<|im_end|>\n")

    # 6. Thinking disabled (enable_thinking=False): exact `<think></think>` prefix
    resp_nothink = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)",
                },
            }
        ],
        "usage": {"prompt_tokens": 15, "completion_tokens": 24},
    }
    txt5, _, _ = reconstruct_qwen4_rollout("Write fib in Python.", resp_nothink, enable_thinking=False)
    assert txt5 == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nWrite fib in Python.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)<|im_end|>\n"
    ), f"Unexpected no-think reconstruction:\n{txt5!r}"

    # 7. Custom system prompt + thinking OFF (matches PROFILE=translate / Qwen4 Jinja exactly)
    p_tr = build_chat_request_payload(
        "Translate from English to Korean:\nHello world.",
        enable_thinking=False,
        max_gen_tokens=256,
        temp=0.7,
        top_p=0.8,
        system_prompt="You are a professional translator.",
    )
    assert len(p_tr["messages"]) == 2 and p_tr["messages"][0]["role"] == "system"
    assert p_tr["temperature"] == 0.7 and p_tr["top_p"] == 0.8
    resp_tr = {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "안녕하세요, 세계."}}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 10},
    }
    txt6, _, _ = reconstruct_qwen4_rollout(
        "Translate from English to Korean:\nHello world.",
        resp_tr,
        enable_thinking=False,
        system_prompt="You are a professional translator.",
    )
    assert txt6 == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>system\nYou are a professional translator.<|im_end|>\n"
        "<|im_start|>user\nTranslate from English to Korean:\nHello world.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>안녕하세요, 세계.<|im_end|>\n"
    ), f"Unexpected system+nothink reconstruction:\n{txt6!r}"

    # 8. Eval prompt formatting
    ep_on = format_qwen4_eval_prompt("Test prompt", enable_thinking=True)
    ep_off = format_qwen4_eval_prompt("Test prompt", enable_thinking=False)
    ep_sys = format_qwen4_eval_prompt("Test prompt", enable_thinking=False, system_prompt="Be concise.")
    assert ep_on.endswith("<|im_start|>assistant\n<think>\n")
    assert ep_off.endswith("<|im_start|>assistant\n<think></think>")
    assert "<|im_start|>system\nBe concise.<|im_end|>\n" in ep_sys and ep_sys.endswith("<think></think>")
    assert len(BUILTIN_PI_PROMPTS) >= 35

    print(f"[self-test] ALL CHECKS PASSED! ({len(BUILTIN_PI_PROMPTS)} built-in pi prompts verified)")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="4-GPU batched on-policy rollout generator for Qwen4 MTP distillation.")
    ap.add_argument("--llama-server", type=str, default="", help="Path to llama-server binary")
    ap.add_argument("--target-model", type=str, default="", help="Path to AD-IQ2_XS target GGUF")
    ap.add_argument("--prompts-jsonl", type=str, default="", help="Optional custom prompts JSONL")
    ap.add_argument("--out-train", type=str, default="onpolicy_train.jsonl", help="Output train rollouts JSONL")
    ap.add_argument("--out-val", type=str, default="onpolicy_val.jsonl", help="Output val rollouts JSONL")
    ap.add_argument("--out-eval-prompts", type=str, default="eval_prompts.jsonl", help="Output held-out eval prompts JSONL")
    ap.add_argument("--target-tokens", type=int, default=16_000_000, help="Target train tokens (default: 16,000,000)")
    ap.add_argument("--val-tokens", type=int, default=300_000, help="Target val tokens (default: 300,000)")
    ap.add_argument("--eval-prompts", type=int, default=40, help="Number of held-out eval prompts (default: 40)")
    ap.add_argument("--n-gpus", type=int, default=4, help="Number of GPUs / llama-server workers (default: 4)")
    ap.add_argument("--concurrency-per-gpu", type=int, default=12, help="Parallel slots (-np) per GPU (default: 12)")
    ap.add_argument("--max-gen-tokens", type=int, default=768, help="Max generation tokens per rollout (default: 768)")
    ap.add_argument("--thinking-ratio", type=float, default=0.60, help="Fraction of rollouts with thinking ON (default: 0.60)")
    ap.add_argument("--no-builtin-prompts", action="store_true", help="Do not prepend built-in English pi prompts")
    ap.add_argument("--base-port", type=int, default=8100, help="Starting TCP port for llama-server workers (default: 8100)")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--dump-prompts-only", type=str, default="", help="Collect prompt pool to JSONL and exit (no GPU needed)")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only prompt & JSON parsing self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.dump_prompts_only:
        est_toks_per_rollout = max(250, int(args.max_gen_tokens * 0.65))
        n_prompts_needed = int(((args.target_tokens + args.val_tokens) / est_toks_per_rollout) * 1.45) + args.eval_prompts + 500
        pool = collect_prompt_pool(
            n_prompts_needed,
            seed=args.seed,
            prompts_jsonl=args.prompts_jsonl,
            include_builtin=not args.no_builtin_prompts,
        )
        d = os.path.dirname(os.path.abspath(args.dump_prompts_only))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(args.dump_prompts_only, "w", encoding="utf-8") as f:
            for bucket, text, pref, meta in pool:
                rec: Dict[str, Any] = {"prompt": text, "bucket": bucket}
                if pref is not None:
                    rec["enable_thinking"] = pref
                rec.update(meta)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[onpolicy] dumped {len(pool):,} prompts -> {args.dump_prompts_only}", flush=True)
        return

    if not args.llama_server or not args.target_model:
        ap.error("--llama-server and --target-model are required (or pass --self-test)")

    rng = random.Random(args.seed)

    # Estimate how many prompts we need (conservative ~350 tokens/rollout + 45% headroom)
    est_toks_per_rollout = max(250, int(args.max_gen_tokens * 0.50))
    n_prompts_needed = int(((args.target_tokens + args.val_tokens) / est_toks_per_rollout) * 1.45) + args.eval_prompts + 200
    print(
        f"[onpolicy] target_train={args.target_tokens:,} tok, val={args.val_tokens:,} tok, "
        f"n_gpus={args.n_gpus} x {args.concurrency_per_gpu} slots, max_gen={args.max_gen_tokens}, "
        f"thinking_ratio={args.thinking_ratio:.2f}, include_builtin={not args.no_builtin_prompts} "
        f"-> collecting ~{n_prompts_needed:,} prompts",
        flush=True,
    )

    pool = collect_prompt_pool(
        n_prompts_needed,
        seed=args.seed,
        prompts_jsonl=args.prompts_jsonl,
        include_builtin=not args.no_builtin_prompts,
    )
    if not pool:
        print("[onpolicy] ERROR: prompt pool is empty!", file=sys.stderr)
        sys.exit(1)

    # Assign thinking ON/OFF (respecting force_thinking strictly when present)
    assigned: List[Tuple[str, str, bool, Dict[str, Any]]] = []
    for bucket, text, pref, meta in pool:
        if "force_thinking" in meta and isinstance(meta["force_thinking"], bool):
            think = meta["force_thinking"]
        elif pref is True:
            think = rng.random() < min(0.95, args.thinking_ratio + 0.25)
        elif pref is False:
            think = rng.random() < max(0.10, args.thinking_ratio - 0.35)
        else:
            think = rng.random() < args.thinking_ratio
        assigned.append((bucket, text, think, meta))

    # Carve out held-out eval prompts (never used in rollouts)
    eval_slice = assigned[: args.eval_prompts]
    rollout_items = assigned[args.eval_prompts :]
    if not rollout_items:
        rollout_items = assigned

    if args.out_eval_prompts:
        ev_dir = os.path.dirname(os.path.abspath(args.out_eval_prompts))
        if ev_dir:
            os.makedirs(ev_dir, exist_ok=True)
        with open(args.out_eval_prompts, "w", encoding="utf-8") as ef:
            for bucket, text, think, meta in eval_slice:
                sys_p = str(meta.get("system") or "")
                ef.write(
                    json.dumps(
                        {
                            "prompt": format_qwen4_eval_prompt(text, enable_thinking=think, system_prompt=sys_p),
                            "bucket": bucket,
                            "enable_thinking": think,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"[onpolicy] wrote {len(eval_slice)} held-out eval prompts -> {args.out_eval_prompts}", flush=True)

    log_dir = os.path.join(os.path.dirname(os.path.abspath(args.out_train)), "onpolicy_server_logs")
    procs: List[Tuple[int, subprocess.Popen, str]] = []

    def _sig_handler(signum: int, _frame: Any) -> None:
        print(f"[onpolicy] received signal {signum}, shutting down llama-server workers...", file=sys.stderr, flush=True)
        kill_llama_servers(procs)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        procs = spawn_llama_servers(
            llama_server_bin=args.llama_server,
            target_model=args.target_model,
            n_gpus=args.n_gpus,
            concurrency_per_gpu=args.concurrency_per_gpu,
            base_port=args.base_port,
            log_dir=log_dir,
        )
        ports = [p for p, _, _ in procs]
        stats = asyncio.run(
            run_rollouts_async(
                ports=ports,
                concurrency_per_gpu=args.concurrency_per_gpu,
                work_items=rollout_items,
                max_gen_tokens=args.max_gen_tokens,
                target_train_tokens=args.target_tokens,
                target_val_tokens=args.val_tokens,
                out_train_path=args.out_train,
                out_val_path=args.out_val,
            )
        )
        stats_path = os.path.join(os.path.dirname(os.path.abspath(args.out_train)), "onpolicy_stats.json")
        with open(stats_path, "w", encoding="utf-8") as sf:
            json.dump(stats, sf, indent=2)
    finally:
        kill_llama_servers(procs)


if __name__ == "__main__":
    main()
