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
- `patches/series/NNNN-*.patch`: 50 patches applied in order by `scripts/build-llama.sh` onto a clean clone →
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

## Current numbers (2026-12-24, shipped = series 0001–0050 + V2/V3-KO on-policy distilled AD-IQ2_XS MTP heads)
Short-ctx `main_tg_tps` ≈ **107.5–108.6** (peak **108+**; `0050` Metal compute-encoder replay cache + zero-byte split-input sync fix + deferred UMA readbacks `bench/ship50-ab` **`+1.10 tok/s` / `+1.12%` 2/2** [`T=0` `think +2.0%`, `prose +2.1%`, `write +1.6%`, `edit +2.9%`, bit-identical greedy `bdb8a6d235a9`]; `0049` Hadamard-512 `Q1_0` shortlist + shared MTP `Q6_K` `output.weight` `bench/ship49-ab` `+1.10 tok/s` 2/2 [`prose@1` `89.5 → 95.2` (+6.4%, accept `67.9% → 74.7%`), `write@1` `104.3 → 109.7` (+5.1%, accept `73.8% → 76.1%`), **−587 MiB wired RAM**]; `bench/w4-ship44-ab` `105.85 → 106.40`, `T=0` `110.48 → 111.53`, `write@0` `128.1`, `edit` `196.9`; `0048` `ngram-sam` `edit@1` `186.6 → 196.0–199.4` [+5–7%], accept `81.6% → 91.3–92.4%`, ~50 KB RAM; `bench/mtp-distill-v2-ab` `100.70 stock → 102.87 v1 → 105.63 v2`, +18.7% over 0026).
Translate (`PROFILE=translate`, `0047–0050` + V3-KO MTP head + `p_min=0.6`, `bench/ship49-ab` + `bench/ship50-ab`, 2 interleaved rounds):
`0049` decode `93.3 → 99.5 t/s` (`+6.6%`, KO `85.7 → 92.5 t/s` [+7.9%], accept `48.9% → 65.0%` [+16.1 pp], `18/18` exact match at `hdmd=512`), plus `0050` **`+1.50 t/s` (`+1.59%`, 2/2)** and **`−10.9 ms` median total** (`494.9 → 484.0 ms`, EN/KO/ES all faster 2/2);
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
