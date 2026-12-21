---
name: pi-live-test
description: Measure real-world tok/s in the pi coding agent TUI against the local server by driving it in tmux with chat prompts. Use when the owner asks how fast pi/chat actually is, or to sanity-check a shipped change in the real client.
---

# Live pi test in tmux

```sh
tools/pi_tmux_bench.sh                       # 5 default chat prompts → per-reply tok/s + overall
tools/pi_tmux_bench.sh out.jsonl "prompt 1" "prompt 2"
```
- Needs the live server on :8080 (`make serve`). Doesn't need the GPU lock (it uses the running server),
  but don't run it while a benchmark holds the lock.
- Runs `scripts/pi.sh --no-session` in tmux session `pitest` with PI_TPS_DEBUG, so
  pi-agent/extensions/tps.ts logs llama-server's `timings` for each model call. One row per model call;
  tool-use turns add rows.
- Takes ~1–2 min per prompt (pi thinks at effort "high", may read files first). Run it in the background
  or with a long timeout (≥15 min for the default 5 prompts).
- Watch it: `tmux attach -t pitest` (detach with Ctrl-b d). The footer shows the last turn's
  tok/s, prefill and draft acceptance; `/tps` shows history. Clean up with `tmux kill-session -t pitest`.

## Reading the numbers
- Baseline (2026-12-20, series 0001–0026): overall ≈ 69.5 tok/s, 51–59% draft acceptance on long
  replies, 80–105 tok/s on short or predictable ones.
- pi runs below the fixed benchmark (main_tg_tps ≈ 85): thinking on, temp 1, long conversational answers
  (lower acceptance), and 2–4K tokens of context.
- Few long temp-1 replies are noisy (±5%). Don't use this to judge changes under ~5%; use ab-benchmark.
- For non-interactive single prompts: `./scripts/pi.sh --no-session -p "..."` with PI_TPS_DEBUG=<file>.
