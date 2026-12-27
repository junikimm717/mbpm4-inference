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
- `config.env`: every pin (llama.cpp commit e922afc, HF revisions, quant, context, distilled MTP heads).
- `patches/series/NNNN-*.patch`: 52 patches applied in order by `scripts/build-llama.sh` onto a clean clone →
  `vendor/llama.cpp` (shipped binaries in `vendor/llama.cpp/build/bin`).
- New llama.cpp worktrees: create via `git -C vendor/llama.cpp worktree add ../wt-<name> -b <name> HEAD` and prune when done (`rm -rf vendor/wt-<name> && git -C vendor/llama.cpp worktree prune`).
- `scripts/`: `serve.sh` (`PROFILE=fast|translate`), `gui.sh`, `pi.sh`, `bench_spec_fixed.py`, `bench.sh`, `build-llama.sh`, `download.sh`, `download-drafts.sh`.
- `chat-agent/`: Preact + Node web UI (`:8180`, `make gui`) auto-adapting to the active `:8080` profile (`Agent` or `Translate`).
- `tools/`: `ab_spec.sh` (A/B harness), `gpu-lock.sh`, `roofline/` (byte+FLOP floor model, hardware probe),
  `metal-asm.sh` (+ `REVIEW-GUIDE.md`), `prof_summary.py`, `trace/` (GGML_TRACE analysis), `pi_tmux_bench.sh`, `mtp-distill/`.
- `pi-agent/`: pi config; `extensions/tps.ts` puts tok/s in pi's footer (`/tps` for history).
- `bench/`: latest milestone A/B runs (`ship50-ab`, `ship49-ab`, `long-ctx-32k-64k`, `translate/bench_translate.py`).
- `models/`: active weights only (`AD-IQ2_XS` target shards + V2 & V3-KO distilled MTP heads, ~26 GB).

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

## Current numbers (2026-12-25, shipped = series 0001–0051 + V2/V3-KO on-policy distilled AD-IQ2_XS MTP heads)
Short-ctx `main_tg_tps` ≈ **111.9** (`0051` Cascade Receding-Horizon MPC / Dinkelbach adaptive MTP drafting `LLAMA_MTP_ADAPT=4, KAPPA=1.00, Q_BIAS=0, Q_SLOPE=1, n_max=7, p_min=0.0` + `FAST_N1`/`SYNC_CACHE`/`PREFIX_CACHE`/`PRE_TOPK`/`MIRROR_SAMPLER`/`TOOLS_GRAMMAR_AUTO=0` ported from `frame16-inference`: sandwiched 3-seed + 16K showdown `bench/adapt4-showdown` **`110.07 (ADAPT=2) → 111.91 (ADAPT=4)`** [`+1.84` over `ADAPT=2`, **~`+5.1` over `0050`**], `T=0` main **`117.25 → 118.07`** [`prose@0` 112.7, `write@0` 135.1], 3-seed `T=1` main **`102.89 → 105.76`** [`+2.87`: `think@1` 97.0, `prose@1` 98.1, `write@1` 122.2], 3-seed mixed `think↔code` **`90.89 → 92.70`** [`+1.81`], 16K deep-ctx `T=1` **`95.40 → 97.25`** [`+1.85`], `edit@0` **`201.6`**; 2-round `0050` vs `0051` A/B `bench/ship51-ab-fast` **`106.80 → 109.85`** [`ADAPT=2`], `pi` `tools_auto` **`94.45 → 96.65`**, bit-identical greedy `e4feac789d87`; `0050` Metal compute-encoder replay cache + zero-byte split-input sync fix + deferred UMA readbacks `bench/ship50-ab` **`+1.10 tok/s` / `+1.12%` 2/2**; `0049` Hadamard-512 `Q1_0` shortlist + shared MTP `Q6_K` `output.weight` `bench/ship49-ab` `+1.10 tok/s` 2/2, **−587 MiB wired RAM**; `0048` `ngram-sam` `edit@1` `186.6 → 196.0–199.4` [+5–7%], ~50 KB RAM).
Translate (`PROFILE=translate`, `0047–0051` + V3-KO MTP head + `n_max=4, p_min=0.6`, `bench/ship51-ab-trans` 2 reversed-order interleaved rounds):
**`104.05 t/s`**, med total **`453.4 ms`** (`454.6 → 453.4 ms`, 2/2, `18/18` identical outputs; EN `123.0`, KO `96.9`, ES `99.7`);
`MTP_TRANSLATE_FILE` (`...-v3-ko.gguf`, HF `junikimm717/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-MTP-GGUF`) is default for `PROFILE=translate`.
Deep-ctx 4.5K–9K (`bench/pi-ship46-ab`, 2 interleaved rounds, 0045+0046): **`96.04 → 102.65 tok/s`** (+6.61 / +6.9%;
`4.5K T0` `105.05 → 106.80` bit-identical `594f25c0235b`, `4.5K T1` `93.60 → 96.50`, `9.0K T0` `89.45 → 104.65` via Metal `KV_ROWS`).
Real `pi` TUI (`bench/pi-opt-pi/pi-tmux.jsonl`, lean `pi-agent/SYSTEM.md` + `--no-context-files`; `PI_LOAD_CONTEXT=1` to
auto-inject `AGENTS.md`): **85.5 tok/s** over 2,200 tokens (peak **88.9**), Turn-1 `1,023` tok / `2.26 s` TTFT (was `3,973` tok / `9.5 s`, `78.3–82.7 tok/s`).
V2 distilled MTP head (`models/drafts/distilled/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf`, 4× L40S on-policy `K=4` CE+JSD) is
default in `scripts/serve.sh` (`MTP_PATH=...` to override; V1 kept at `...-v1.gguf`). Plain decode 63.5 tok/s, prefill ~734 tok/s.
Memory floor: 8.0 ms (1 tok), 14.4 ms (5 tok); measured ~14.5 / 18.6 / 25.4 ms (1/2/5 tok); MTP draft 0.94 ms, `process()` 0.08 ms,
`srv_accept` 13–14 µs; GPU busy **95.7–95.9%** (`TARGET` CB 0 commit `21 µs`, `mtl_encode` `496 µs` target / `34 µs` draft, `gpu_set=0`, `gpu_rd=0`, `tok_embd` med 2.0 µs, `ple` med 3.7 µs, `n_splits=1`).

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
