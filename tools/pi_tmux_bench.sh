#!/usr/bin/env bash
# Drive the real pi TUI in tmux with ordinary chat prompts and report per-reply decode tok/s
# (from llama-server's `timings`, logged by pi-agent/extensions/tps.ts via PI_TPS_DEBUG).
#
# usage: tools/pi_tmux_bench.sh [out.jsonl] [prompt ...]
#   needs the server on :8080 (make serve). Leaves the tmux session `pitest` running; attach with
#   `tmux attach -t pitest`, remove with `tmux kill-session -t pitest`.
# Takes ~1-2 min per prompt (pi thinks at effort "high" and may call tools first).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT=${1:-${TMPDIR:-/tmp}/pi-tmux.jsonl}; shift || true
PROMPTS=("$@")
[ ${#PROMPTS[@]} -gt 0 ] || PROMPTS=(
  "What's the difference between a process and a thread? Keep it conversational."
  "I'm trying to decide between learning Rust or Go next. What would you suggest and why?"
  "Explain how a hash map works to someone who knows basic programming."
  "Give me a few tips for writing better commit messages."
  "Why is the sky blue?")

curl -sf localhost:8080/health >/dev/null || { echo "server not up on :8080 (make serve)"; exit 1; }
rm -f "$OUT"; touch "$OUT"
tmux kill-session -t pitest 2>/dev/null || true
tmux new-session -d -s pitest -x 160 -y 45 "cd '$ROOT' && PI_TPS_DEBUG='$OUT' ./scripts/pi.sh --no-session"
sleep 6

busy() {
  # Check server slot + bottom status bar only (grepping the whole pane false-matches "working" in replies)
  curl -sf localhost:8080/slots 2>/dev/null | grep -q '"is_processing":true' && return 0
  tmux capture-pane -pt pitest | tail -n 6 | grep -qE "⠋|⠙|⠹|⠸|⠼|⠴|⠦|⠧|⠇|⠏|[Ww]orking"
}
for p in "${PROMPTS[@]}"; do
  n0=$(wc -l < "$OUT")
  tmux send-keys -t pitest -l "$p"; tmux send-keys -t pitest Enter
  # done = at least one new timings line, no new line for 6 s, and no spinner
  for _ in $(seq 1 300); do
    sleep 2; n=$(wc -l < "$OUT")
    if [ "$n" -gt "$n0" ]; then sleep 6; [ "$(wc -l < "$OUT")" -eq "$n" ] && ! busy && break; fi
  done
done

python3 - "$OUT" <<'EOF'
import json, sys
r = [json.loads(l) for l in open(sys.argv[1])]
for t in r:
    d = t.get('draft_n') or 0
    print(f"{1000*t['predicted_n']/t['predicted_ms']:6.1f} tok/s  {t['predicted_n']:4d} out  "
          f"prompt {t['prompt_n']:5d} new / {t.get('cache_n', 0)} cached  "
          f"draft {100*(t.get('draft_n_accepted') or 0)/d if d else 0:.0f}%")
n = sum(t['predicted_n'] for t in r); ms = sum(t['predicted_ms'] for t in r)
print(f"overall {1000*n/ms:.1f} tok/s over {n} tokens, {len(r)} replies (one per model call, incl. tool turns)")
EOF
