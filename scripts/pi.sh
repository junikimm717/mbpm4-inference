#!/usr/bin/env bash
# Run the pi coding agent against the local server, using this repo's pi-agent/ config dir.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# stdin from /dev/null in print mode (-p) so pi does not wait for piped input
if [[ " $* " == *" -p "* || " $* " == *" --print "* ]]; then exec pi --agent-dir "$ROOT/pi-agent" --provider local-llama --model qwen4-35b-a3b-uncensored "$@" < /dev/null; fi
exec pi --agent-dir "$ROOT/pi-agent" --provider local-llama --model qwen4-35b-a3b-uncensored "$@"
