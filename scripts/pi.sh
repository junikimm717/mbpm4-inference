#!/usr/bin/env bash
# Run the pi coding agent against the local server, using this repo's pi-agent/ config dir.
# Passes --no-context-files by default so Turn 1 stays ~1,016 tokens (well below Qwen4's 2,048 QSA threshold);
# pi-agent/SYSTEM.md points to AGENTS.md on demand for repo tasks. Set PI_LOAD_CONTEXT=1 to disable.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXTRA=()
if [ "${PI_LOAD_CONTEXT:-0}" != "1" ]; then
  EXTRA+=(--no-context-files)
fi
# stdin from /dev/null in print mode (-p) so pi does not wait for piped input
if [[ " $* " == *" -p "* || " $* " == *" --print "* ]]; then exec pi --agent-dir "$ROOT/pi-agent" --provider local-llama --model qwen4-35b-a3b-uncensored "${EXTRA[@]}" "$@" < /dev/null; fi
exec pi --agent-dir "$ROOT/pi-agent" --provider local-llama --model qwen4-35b-a3b-uncensored "${EXTRA[@]}" "$@"
