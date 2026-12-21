# Local Qwen4-35B-A3B stack (M4 Pro, 24 GB): agent guide

This is the single source of truth for any coding agent (Claude Code, Gemini CLI, Codex, Cursor, ...).
CLAUDE.md and GEMINI.md just import this file. Edit this one.

A pinned, patched llama.cpp serving AtomicChat's *uncensored* Qwen4-35B-A3B (AD-IQ2_XS, 2-bit) with
speculative decoding, plus the `pi` coding agent wired to it. The owner wants maximum tok/s on this
one machine for one user. **Don't switch to the official Qwen weights**: they were tested and don't help
draft acceptance (bench/official), and the owner explicitly doesn't want them.

Read first: README.md (what's shipped and why), docs/PERF-NOTES.md (what was tried, what failed, open leads),
patches/README.md (one row per shipped patch, with kill switches).

## Hard rules
- **GPU lock.** Wrap EVERY command that loads the model or times the GPU in `tools/gpu-lock.sh <cmd>`
  (llama-server, llama-bench, llama-cli, test-backend-ops, microbenchmarks). RAM fits ONE model instance.
- **The main server** (`make serve`, :8080, scripts/serve.sh) is the owner's live server. Before stopping it,
  check it's idle: `curl -s localhost:8080/slots` (every `is_processing` false). Restart it when you're done:
  `nohup ./scripts/serve.sh > server.log 2>&1 &`. Use ports 8095+ for test servers.
- **No persistent / spin-waiting GPU kernels.** A grid-barrier probe hung the GPU until a reboot (2026-12-19);
  user space can't kill a running Metal kernel. Every spin loop must exit the kernel on timeout.
- Don't change system settings (sysctl incl. iogpu.wired_limit_mb, power, xcode-select). Ask the owner.
- Never put the owner's name, email or other personal details into external requests.
- Keep notes and scripts you need later in the repo or a worktree, not in $TMPDIR: macOS clears it on reboot.
- **Remote AWS GPU jobs:** Follow `skills/aws-gpu-jobs/SKILL.md`. Prefer auto-terminating SageMaker jobs
  (`ml.g6e.12xlarge`, 4× L40S, live quota = 1) with explicit `MaxRuntimeInSeconds`, pre-stage HF datasets
  to S3 to avoid shared-AWS-IP `429` limits, persist expensive rollouts/checkpoints to S3 immediately,
  and verify `InProgress` jobs == `[]` when done.
- After stopping background agents/jobs, kill orphans: `pgrep -fl "llama-|test-backend|gpu-lock"`,
  and remove a stale `/tmp/qwen4-gpu.lock` only when its owner pid is dead.

## Layout
- `config.env`: every pin (llama.cpp commit e922afc, HF revisions, quant, context, draft head).
- `patches/series/NNNN-*.patch`: applied in order by `scripts/build-llama.sh` onto a clean clone →
  `vendor/llama.cpp` (shipped binaries in `vendor/llama.cpp/build/bin`). `patches/candidates/`: unshipped
  work with results (`patches/candidates/round2/RESULTS.md`).
- `vendor/wt-*`: git worktrees of llama.cpp used for development. `vendor/wt-n1` HEAD 828b413 = series
  0001–0025; branch `r2` in `vendor/wt-r2` starts at 0026 (1f4fb04). Create new work as
  `git -C vendor/wt-n1 worktree add ../wt-<name> -b <name> <base>`.
- `scripts/`: serve.sh (shipped flags), pi.sh, bench_spec_fixed.py (the benchmark), build/download scripts.
- `tools/`: ab_spec.sh (A/B harness), gpu-lock.sh, roofline/ (byte+FLOP floor model, hardware probe),
  metal-asm.sh (+REVIEW-GUIDE.md: registers/spills of a kernel), prof_summary.py, trace/ (GGML_TRACE analysis),
  pi_tmux_bench.sh (live pi test).
- `pi-agent/`: pi config; `extensions/tps.ts` puts tok/s in pi's footer (`/tps` for history).
- `bench/`: raw benchmark outputs, one directory per experiment.

## Measuring (the rules that keep results honest)
- **Headline metric = `main_tg_tps`**: mean decode tok/s over think/prose/write at temp 0 and 1
  (scripts/bench_spec_fixed.py). The `edit` task (~180 tok/s, n-gram copy) is reported separately; it
  inflates means.
- A/B with `tools/ab_spec.sh` (skill: `ab-benchmark`): shipped server flags, baseline vs candidate
  **interleaved**, ≥2 rounds, plus greedy-output identity. Absolute numbers drift ±2–3% with machine
  state (they ran high right after a reboot), so only compare within one interleaved run.
- llama-bench `-p 1,2,5 -n 0` gives per-step cost of 1/2/5-token verify steps. It does NOT exercise the
  server's spec-decode replay graph (LLAMA_BENCH_N_RS_SEQ=4 does) and uses random tokens (less MoE expert
  overlap than real text). Gains there don't always show up on the server.
- GGML_METAL_PROFILE serializes kernels and adds ~5 µs each: it inflates small kernels and mis-attributes
  time inside fused packs (the "184 µs router top-k" was really the expert gate/up kernel). Use it for
  attribution only; confirm with end-to-end timings or a knockout (make a kernel return early, time the step).

## Current numbers (2026-12-21, shipped = series 0001–0044 + V2 on-policy distilled AD-IQ2_XS MTP head)
main_tg_tps ≈ **106.4** (peak **107.0**; 2-round interleaved kill-switch A/B `bench/w4-ship44-ab` for 0043+0044:
`105.85 → 106.40` [+0.55 tok/s, 2/2 rounds `106.3/106.5` vs `105.8/105.9`], deterministic `T=0` `110.48 → 111.53` [+1.05 tok/s;
`write@0` `125.0 → 128.1`, `think@0` `104.8 → 106.0`], `edit` `196.9`, 100% bit-identical greedy `f33c97fa964c`;
prior 3-round V2 MTP A/B `bench/mtp-distill-v2-ab`: `100.70 stock → 102.87 v1 → 105.63 v2`, +4.93 tok/s over stock;
+18.7% compounded over 0026; real `pi` TUI `bench/mtp-distill-v2-pi/pi-tmux.jsonl`: **82.7 tok/s** over 3,088 tokens, peak 85.0 tok/s).
V2 distilled MTP head (`models/drafts/distilled/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf`, warm-started from V1 and trained via
`tools/mtp-distill/` on 4× L40S with `K=4` exact full-vocab CE+JSD on 25.73M tokens — 14M pure on-policy `AD-IQ2_XS` rollouts +
12M off-policy anchor — with exact `top_k=20, top_p=0.95` sampler-matched targets and frozen BF16 `output.weight`) is default in
`scripts/serve.sh` (`MTP_PATH=...` to override; V1 kept at `...-v1.gguf`).
Plain decode (no spec) 63.5 tok/s, prefill ~734 tok/s.
Memory-traffic floor: 8.0 ms per 1-token step, 14.4 ms per 5-token step; measured (GGML_TRACE) ~14.5 ms (1 tok),
~18.6 ms (2 tok), ~25.4 ms (5 tok); MTP draft 0.94 ms GPU; MTP process() 0.08 ms median; srv_accept 13–14 µs.
At 5 tokens the routed-expert kernels take ~8 ms and GPU busy is 94.6–94.8% (~95.5% steady state; `tok_embd` set_input
med 2.0 µs, `ple` med 3.7 µs, `n_splits=1` on both target and MTP graphs).

## Playbooks (skills/)
Step-by-step procedures, one folder each with a `SKILL.md` (YAML front matter `name` + `description`, then
plain Markdown). Any agent can read them. Before doing one of these tasks, open the matching file and
follow it:
| task | playbook |
|---|---|
| compare builds/flags, claim a speedup | skills/ab-benchmark/SKILL.md |
| write or tune Metal kernels / fusions | skills/metal-kernel-work/SKILL.md |
| ship a verified change into patches/series | skills/ship-patch/SKILL.md |
| measure real tok/s in the pi client | skills/pi-live-test/SKILL.md |
| run/monitor remote AWS SageMaker GPU jobs | skills/aws-gpu-jobs/SKILL.md |

Tool wiring: Claude Code discovers them as skills via the symlink `.claude/skills -> ../skills`. Other agents
use the table above. For a new tool that has its own skill/command directory, symlink it to `skills/` the
same way rather than copying.

## Long-running commands
Model loads take ~15 s, a server A/B ~2.5 min per config per round, a pi tmux test ~1–2 min per prompt.
Run them in the background or with a long timeout if your tool supports it, and don't poll in tight loops.
