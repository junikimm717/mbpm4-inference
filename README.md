# Local Qwen4-35B-A3B on a 24 GB M4 Pro

A reproducible, heavily tuned `llama.cpp` server for
[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)
(`AD-IQ2_XS`, 100K context) on an Apple Silicon 24 GB MacBook Pro, paired with the `pi` coding agent and a custom
distilled MTP draft head.

## Quick start

```sh
make            # install deps, build patched llama.cpp, download & verify model (~27 GB)
make serve      # start OpenAI-compatible server on http://127.0.0.1:8080
make pi         # launch the pi coding agent against the local server
make bench      # run the benchmark suite
```

Useful variants:
- `PROFILE=prefill make serve` — turns off speculative decoding for ~10–14% faster bulk prompt ingestion.
- `make pi PI_ARGS=--no-session` — run `pi` without saving session history.
- `PI_LOAD_CONTEXT=1 make pi` — auto-inject `AGENTS.md` into `pi` on Turn 1 (disabled by default to keep Turn 1 fast).

All versions, commits, and model revisions are pinned in `config.env`.

## Speed at a glance

Measured on an M4 Pro (20-core GPU, 24 GB unified memory) with speculative decoding enabled and Qwen4's official
thinking-mode sampling (`temp=1.0, top_p=0.95, top_k=20`):

| Workload | Typical speed | Notes |
|---|---|---|
| **Open-ended chat in `pi`** | **~85 tok/s** | `temp=1.0`, thinking on; ~2.3 s time-to-first-token |
| **Long-context coding / analysis (38K–76K)** | **~102–114 tok/s** | Prefill ~567 tok/s, 3/3 needle recall, 16.8 GiB RSS |
| **Short-context writing & reasoning** | **~106 tok/s** | Up to ~128 tok/s on greedy code writing |
| **Code edits & rewrites** | **~195 tok/s** | Driven by n-gram copy from existing context |
| **Plain decode (no spec decoding)** | **~63.5 tok/s** | Prefill ~734 tok/s (up from 49.3 tok/s stock) |

Speculative decoding speed depends on how predictable the next tokens are: grounded coding, file analysis, and edits
accept more draft tokens per GPU step than freeform `temp=1.0` chat.

## What's under the hood

- **Fits 35B MoE + 100K context in 24 GB:** The main `AD-IQ2_XS` shard is 11.8 GiB, the `f16` KV cache adds only ~2 GB
  at full 100K (just 10 full-attention layers × 2 KV heads), and the 11.5 GB n-gram table streams lazily from SSD
  (`--lazy-mode on`). We keep `f16` KV because `q8_0` KV is severely bottlenecked on Metal at depth.
- **Custom distilled speculative drafter:** Uses an on-policy distilled `Q8_0` MTP head trained specifically on this
  2-bit uncensored target (`K=4` lookahead, matched to `temp=1.0, top_p=0.95, top_k=20`), verified with probabilistic
  rejection sampling (`--spec-draft-sampling probabilistic`, `p_min=0.6`) plus `ngram-mod` for fast edits.
- **46-patch Metal & runtime series (`patches/series/`):** Custom fused Metal kernels (hyper-connections, Gated-DeltaNet,
  MoE, 1-bit LM-head shortlist), async SSD prefetch for embeddings, depth-keyed graph caching, and zero-overhead command
  submission push GPU utilization to ~95%. Every optimization has an env-var kill switch.
- **Flat long-context attention:** Above 8K tokens, Metal switches to sparse `KV_ROWS` (`top_k_rows`) so attention only
  reads the ~2,048 QSA-selected rows rather than scanning the full cache—keeping decode above 100 tok/s even at 76K depth.
- **Lean `pi` agent setup:** A trimmed system prompt (`pi-agent/SYSTEM.md`) keeps Turn 1 around ~1K tokens (~2.3 s
  prefill), with live tok/s in the footer and `/tps` for turn history.

## Repo layout

```text
config.env              Pinned llama.cpp commit, HF revisions, quant, context size
scripts/                Build, download, serve, pi launcher, and benchmark scripts
patches/series/         46 patches applied onto llama.cpp (see patches/README.md for kill switches)
pi-agent/               Local pi config, trimmed SYSTEM.md, and tok/s footer extension
tools/                  A/B harness, GPU lock, roofline model, Metal disassembly, trace tools, MTP distillation
bench/                  Saved benchmark runs
docs/                   Engineering notes, profiling, and hardware deep dives
```

## Deep dives & contributor docs

- **`patches/README.md`** — One-line summary and kill switch for every shipped patch (`0001–0046`).
- **`docs/PERF-NOTES.md`** — Full roofline math, profiling breakdown, every shipped gain, and everything we tried that
  *didn't* work.
- **`AGENTS.md`** — Ground rules, benchmarking methodology, and playbooks in `skills/` (imported by `CLAUDE.md` and
  `GEMINI.md`).

## Caveats

- **RAM is tight at 100K context:** Expect ~17 GB RSS while serving; close heavy apps (especially GPU-heavy browsers)
  for consistent speed.
- **2-bit quantization trade-off:** `AD-IQ2_XS` is what fits 100K context on a 24 GB Mac (~80% top-1 agreement with
  BF16). On a 32 GB+ Mac, a larger quant like `IQ3_S` gives noticeably higher quality.
- **CPU spin-wait:** Metal sync spins one CPU core during active generation for lower latency; set
  `GGML_METAL_SPIN_WAIT=0` if you prefer lower CPU/power draw.
- **Reasoning levels:** Qwen4 supports `reasoning_effort` values `off`, `low`, `high`, and `xhigh` (mapped in
  `pi-agent/models.json`). For non-thinking chat (`off`), Qwen recommends `temp=0.7, top_p=0.80, presence_penalty=1.5`.
