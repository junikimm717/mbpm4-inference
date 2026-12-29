#!/usr/bin/env bash
# Container entrypoint for the weight-free inference image.
#   Default (START_GUI=1): starts llama-server on :$PORT + chat-agent UI on :$GUI_PORT
#   Headless (START_GUI=0): execs ./scripts/serve.sh directly
#   Direct tool invocation: pass llama-server / llama-bench / llama-cli / bash / sh
set -euo pipefail
cd /app

if [[ $# -gt 0 ]]; then
  case "$1" in
    llama-server|llama-bench|llama-cli|bash|sh|node|python3)
      exec "$@"
      ;;
  esac
fi

source /app/config.env

MODEL_PATH="$MODEL_DIR/$MODEL_MAIN"
if [[ ! -f "$MODEL_PATH" ]]; then
  cat >&2 <<EOF
ERROR: Target model weights not found at: /app/$MODEL_PATH

This image intentionally does not bundle model weights. Mount your local models/ directory:

  docker run --rm -p 8080:8080 -p 8180:8180 \\
    -v /path/to/models:/app/models \\
    ghcr.io/junikimm717/mbpm4-inference:latest

Expected layout under /app/models:
  $MODEL_DIR/$MODEL_MAIN
  $MODEL_DIR/$MODEL_PLE
  $DRAFT_DIR/$MTP_DISTILLED_FILE
EOF
  exit 1
fi

if [[ "${START_GUI:-1}" == "0" ]]; then
  exec /app/scripts/serve.sh "$@"
fi

HOST="${HOST:-0.0.0.0}" PORT="${PORT:-8080}" PROFILE="${PROFILE:-fast}" \
  /app/scripts/serve.sh "$@" &
LLAMA_PID=$!

GUI_PID=""
cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  [[ -n "$GUI_PID" ]] && kill "$GUI_PID" 2>/dev/null || true
  kill "$LLAMA_PID" 2>/dev/null || true
  wait "$GUI_PID" 2>/dev/null || true
  wait "$LLAMA_PID" 2>/dev/null || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

GUI_PORT="${GUI_PORT:-8180}" \
GUI_UPSTREAM="${GUI_UPSTREAM:-http://127.0.0.1:${PORT:-8080}/v1}" \
GUI_MODEL="${GUI_MODEL:-qwen4-35b-a3b-uncensored}" \
  node /app/chat-agent/server/index.mjs "${GUI_PORT:-8180}" &
GUI_PID=$!

wait -n "$LLAMA_PID" "$GUI_PID"
