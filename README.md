# Local Qwen4-35B-A3B (Uncensored) inference stack — M4 Pro 24 GB

Reproducible build of a tuned llama.cpp server for
[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)
(most-downloaded uncensored Qwen4-35B-A3B), 100K context, plus the `pi` coding agent wired to it.

```sh
make            # brew deps -> build pinned+patched llama.cpp -> download & sha256-verify model + drafts (~27 GB)
make serve      # OpenAI-compatible server on 127.0.0.1:8080 (model id: qwen4-35b-a3b-uncensored)
make pi         # pi coding agent against the local server (config in pi-agent/; footer shows tok/s, /tps for history)
                # make pi PI_ARGS=--no-session   to not save the session
make bench      # reproduce the numbers below
```

Everything is pinned in `config.env` (llama.cpp commit, HF repo revisions, quant, context).

**Current speed** (spec-decode server, mean over thinking/prose/code-writing at temp 0 and 1): **~106.4 tok/s**
(series 0001–0046 + V2 on-policy AD-IQ2_XS-distilled MTP head, peak 107.0; `write@0` 128.1, `think@0` 106.0,
`prose@0` 100.5); deep-context 4.5K–9K **~102.7 tok/s** (`9.0K` 104.7), **37.8K** `105.3–111.6 tok/s`, **75.8K** `567 pp` / `101.8–114.2 tok/s` (`O(2048)` Metal QSA `KV_ROWS`, 3/3 needle recall, 16.8 GiB RSS); code edits ~195–202 tok/s;
real chat in `pi` **~85.5 tok/s** (peak **88.9**, Turn-1 TTFT **2.3 s** via lean `pi-agent/SYSTEM.md` + `--no-context-files`; set `PI_LOAD_CONTEXT=1` to auto-inject `AGENTS.md`). For contributors/agents: `AGENTS.md` (rules, layout, how to
measure; CLAUDE.md/GEMINI.md import it), `docs/PERF-NOTES.md` (what was tried, what failed, open leads),
`skills/` (step-by-step playbooks).

## Choices

| Choice | Why |
|---|---|
| **AD-IQ2_XS** quant | Metal working-set limit is 18.2 GiB. Main shard is 11.8 GiB; IQ3_S (18.2 GiB) leaves no room for 100K KV + compute. The 11.5 GB n-gram (PLE/engram) table stays on SSD (`--lazy-mode on`), only touched rows are read. |
| **f16 KV cache** | q8_0 KV was catastrophic on Metal here: at 96K depth prefill 444→57 tok/s, decode 37→15. f16 KV is only ~2 GB at 100K (just 10 full-attention layers × 2 KV heads). |
| `-ub 1024` | Prefill sweep: 256→565, 512→630, **1024→638**, 2048→588, 4096→458 tok/s. |
| **Spec decoding: adaptive MTP (≤4 drafts, p-min 0.6) + ngram-mod, probabilistic verification** | Unsloth's MTP head (Q8_0) + model-free n-gram drafting. Draft chain stops when draft confidence < 0.6 (long drafts on code, short on prose). `--spec-draft-sampling probabilistic` (rejection sampling) instead of exact-match verification: thinking at temp 1 64→74–79 tok/s. See below. |
| `LLAMA_OUTPUT_SHORTLIST_K=1024` | 1-bit LM-head prefilter + exact rescoring of the top 1024 (PR #34304). With top_k=20 sampling, effectively lossless; ~+5% decode. Unset it in `serve.sh` for an exact LM head. |
| 11 upstream PRs patched in | `patches/` — +6% decode, +3% prefill, greedy output byte-identical to stock. |
| n=1 system patches (0020–0023) | Per-shape graph cache (spec-decode verify sizes vary, rebuild = 2.8 ms CPU), spin-wait GPU sync, PLE row prefetch during drafting. +6% served decode, byte-identical. Spin-wait uses one CPU core while generating (`GGML_METAL_SPIN_WAIT=0` to disable). |
| Custom fused Metal kernels | `patches/series/0013-0018`: hc residual stage, MoE gate+up / down+weighted-sum, Gated-DeltaNet conv/gating/norm chains, multi-token variants for spec-decode verify. +16% decode, 2–5-token verify steps −8 to −11%. Each has a `GGML_METAL_NO_FUSE_*` kill switch (see `patches/README.md`). |

## Results (M4 Pro 14-core, 24 GB, macOS 26.7)

Raw (llama-bench, no spec decoding), tok/s:

| | stock llama.cpp | + upstream PRs | + hc/MoE kernels (0013–14) | + GDN/verify kernels (0015–18, shipped) |
|---|---|---|---|---|
| prefill (pp1024) | 638 | 717 | 720 | **734** |
| decode (tg64) | 49.3 | 52.2 | 58.3 | **60.5** |
| prefill @ 32K depth | 529 | 527 | 541 | — |
| decode @ 32K depth | 44.0 | 45.2 | 49.9 | — |

(Interleaved quiet-machine A/B between adjacent columns; pp1024 at d0 is warm-up sensitive, first cold run excluded.)

**What to expect in practice:** decode speed depends on what the model writes. Prose and thinking/reasoning
text run at ~74–78 tok/s (temp 1, ~60–73% draft acceptance; was ~58–67 before probabilistic drafting). New code runs at ~80–87 tok/s,
and edits/rewrites of existing text at 140–190 tok/s (n-gram drafting copies the input). The ~110 "mean" below averages those three
tasks; it is not a typical chat number. pi's default thinking level is `high`, so a lot of agent output is thinking text.

**Draft verification and draft-head precision** (`bench/specq/`, 2 rounds, decode tok/s (acceptance), temp 0 / temp 1):

| | write | edit | prose | thinking | mean |
|---|---|---|---|---|---|
| Q4 head, greedy draft + exact-match verify (old default) | 91 / 84 (73/62%) | 186 / 146 | 79 / 72 (68/54%) | 77 / 64 (69/55%) | 99.8 |
| Q4 head, sampled draft + rejection sampling | 91 / 88 | 186 / 175 | 80 / 68 (68/48%) | 77 / 74 (69/68%) | 104.9 |
| Q8 head, greedy + exact match | 90 / 78 | 183 / 143 | 78 / 68 | 77 / 72 | 98.8 |
| **Q8 head, sampled draft + rejection sampling (shipped)** | **90 / 84** (74/63%) | **185 / 174** | **78 / 76** (68/58%) | **77 / 74** (71/73%) | **104.8** |
| same, no p-min cutoff | 90 / 75 | 186 / 145 | 70 / 64 | 64 / 69 | 95.4 |

llama.cpp's default (`--spec-draft-sampling greedy`) drafts the argmax and accepts only if the target samples that exact token;
at temp 1 that throws away most good drafts on flat (prose/thinking) distributions. `probabilistic` samples the draft and verifies
with standard speculative (rejection) sampling, which preserves the target distribution exactly. Temp 0 is unchanged (identical method).

Uncensored vs official weights (unsloth UD-IQ2_XS, same MTP draft head; `bench/official/`, 2 rounds, decode tok/s with draft acceptance;
temp 0 / temp 1):

| | write | edit | prose | thinking |
|---|---|---|---|---|
| uncensored, spec (shipped) | 93 / 85 (73/62%) | 188 / 149 (87/75%) | 81 / 74 (68/54%) | 78 / 66 (69/55%) |
| official, spec | 96 / 86 (76/64%) | 129 / 133 (68/68%) | 83 / 74 (73/55%) | 76 / 69 (69/54%) |
| uncensored, no spec | 69 / 69 | 66 / 65 | 68 / 68 | 69 / 69 |
| official, no spec | 64 / 63 | 60 / 60 | 62 / 62 | 62 / 62 |

The abliteration does not hurt draft acceptance: the official weights accept the same draft head at the same rate.
Acceptance was limited by the content and by temp-1 exact-match verification (fixed by probabilistic drafting, above).

Spec-decoding sweep (decode tok/s, real chat requests, thinking off, 512 tokens; temp 0 / temp 1):

| config | write code | edit existing code | prose | mean |
|---|---|---|---|---|
| none | 52 / 52 | 50 / 49 | 52 / 52 | 51 |
| built-in MTP n=1 | 62 / 60 | 64 / 62 | 58 / 58 | 60 |
| Unsloth MTP n=2 | 64 / 63 | 75 / 75 | 61 / 54 | 65 |
| DFlash2 Q8 n=3 | 60 / 56 | 59 / 59 | 50 / 46 | 55 |
| ngram-mod | 52 / 52 | 157 / 173 | 52 / 51 | 89 |
| MTP n=2 + ngram-mod + shortlist | 73 / 71 | 142–175 / 127–142 | 65 / 59 | 90–97 |
| MTP ≤4 p-min 0.6 + ngram-mod + shortlist (before fused kernels) | 79 / 71 | 180 / 181 | 65 / 58 | 105 |
| same, with hc/MoE kernels (0013–14) | 78 / 72 | 181 / 145 | 65 / 58 | 100 |
| **same, all fused kernels (0013–18, shipped), 2 runs** | **87 / 76, 86 / 80** | **182 / 138, 190 / 136** | **67 / 64, 66 / 67** | **103–104** |
| **+ n=1 system patches (0020–23, shipped), fixed prompts, 2 runs** | | | | **110.1 / 110.5** (vs 104.0 / 103.8 same prompts) |
| all fused kernels, MTP ≤6 drafts, 2 runs | 83 / 79, 80 / 82 | 149 / 127, 187 / 184 | 68 / 65, 64 / 65 | 95–110 |

Single runs; the edit column (ngram-driven) swings ±20% run to run and dominates the mean. The fused kernels
help single-token steps most (22.0→19.9 ms) and verify batches of 2–5 tokens only 2–6% (see below), so their
spec-decoding gain was within noise until the GDN/verify kernels (0015–18) sped up 2–5-token steps:
write-code and prose are now +10% and the mean is ~104 (edit stays noise-dominated).

DFlash/DFlash2 drafters underperform here (~40% acceptance vs ~75–85% for MTP): they were trained on the
unedited, higher-precision model. Deeper drafts (n≥3) cost more than they gain: verifying more tokens
activates more of the 256 experts.

Shipped config at full context (~95K-token prompt): **prefill 509 tok/s avg** (~3 min to fill), **decode 61 tok/s**,
83% draft acceptance, server RSS 17.5 GB. In pi agent loops: 74–79 tok/s decode, 84–92% acceptance,
incremental prefill via prompt cache.

`PROFILE=prefill make serve` disables spec decoding for ~10–14% faster prefill (batch/RAG ingestion).

## Where the remaining time goes

Per-step cost vs tokens verified (llama-bench pp1..8, ms):

| tokens | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| upstream PRs only | 22.0 | 27.3 | 31.0 | 34.2 | 36.2 | 44.3 |
| + fused kernels | 19.9 | 26.6 | 30.1 | 32.5 | 34.4 | 41.8 |
| + GDN/verify kernels (shipped) | 20.5 | 25.0 | 28.3 | 30.5 | 32.7 | 38.1 |

A single-token step must move ~2.1 GB (1.53 GB dense weights incl. hc/DeltaNet projections, 0.31 GB active
experts, 73 MB shortlisted output head, 126 MB DeltaNet state, ~45 MB KV): 8.0 ms at the measured 262 GB/s,
i.e. a 125 tok/s ceiling for plain decode (see `tools/roofline/`); the rest of a step is per-kernel overhead. Fused Metal kernels
for this graph are the next lever; MLX-based custom runtimes (e.g. mlx-lm discussion #2151) report ~77 tok/s
sampled / ~110 greedy on code on the same chip, but with official (not uncensored) weights and ≤12.5K verified context.

## Layout

```
config.env              pinned versions
Brewfile, Makefile
scripts/build-llama.sh  clone llama.cpp @ pin, apply patches/series/*, build (Metal)
scripts/download*.sh    pinned downloads + sha256 verification against Hub LFS hashes
scripts/serve.sh        tuned llama-server
scripts/pi.sh           pi with project-local config (pi-agent/)
scripts/bench*.py/sh, sweep_spec.sh, summarize_spec.py   benchmark harness
tools/                  ab_spec.sh (A/B), roofline/, metal-asm.sh, trace/, pi_tmux_bench.sh, gpu-lock.sh
patches/                upstream PR patch series (+ README with per-patch notes)
bench/                  raw benchmark outputs
```

## Notes / caveats

- Memory is tight at 100K: ~11% free system-wide while serving. Close heavy apps.
- 2-bit quant + abliteration costs quality (AtomicChat reports ~80% top-1 agreement with BF16 for AD-IQ2_XS).
  IQ3_S would be noticeably better but needs a ≥32 GB Mac.
- Chat template accepts `reasoning_effort` off/low/high/xhigh only; pi's levels are mapped in `pi-agent/models.json`.
