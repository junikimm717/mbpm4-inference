#!/usr/bin/env bash
# Launch the chat-agent GUI (vanilla chat interface over the local llama-server).
#   ./scripts/gui.sh                # start + open browser
#   ./scripts/gui.sh --port 8180    # custom port
#   ./scripts/gui.sh --no-open      # headless
#   ./scripts/gui.sh --upstream http://host:port/v1 --model my-model
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PORT=8180
OPEN_BROWSER=1
UPSTREAM="${GUI_UPSTREAM:-}"
MODEL="${GUI_MODEL:-qwen4-35b-a3b-uncensored}"

while [[ $# -gt 0 ]]; do
  case $1 in
    --port|-p) PORT="$2"; shift 2 ;;
    --no-open) OPEN_BROWSER=0; shift ;;
    --upstream|-u) UPSTREAM="$2"; shift 2 ;;
    --model|-m) MODEL="$2"; shift 2 ;;
    *) echo "unknown flag: $1"; exit 1 ;;
  esac
done

if command -v lsof &>/dev/null && lsof -i ":$PORT" -sTCP:LISTEN &>/dev/null; then
  echo "chat-agent already listening on :$PORT (PID $(lsof -ti ":$PORT" -sTCP:LISTEN))"
  [[ $OPEN_BROWSER -eq 1 ]] && command -v open &>/dev/null && open "http://localhost:$PORT"
  exit 0
fi

if [[ ! -f "$ROOT/chat-agent/dist/index.html" ]] || [[ -d "$ROOT/chat-agent/src" && -n "$(find "$ROOT/chat-agent/src" -type f -newer "$ROOT/chat-agent/dist/index.html" 2>/dev/null)" ]]; then
  if [[ ! -d "$ROOT/chat-agent/node_modules" ]]; then
    echo "Installing chat-agent dependencies..."
    npm --prefix "$ROOT/chat-agent" install
  fi
  echo "Building chat-agent frontend..."
  npm --prefix "$ROOT/chat-agent" run build
fi

echo "chat-agent starting on :$PORT  (upstream: ${UPSTREAM:-http://127.0.0.1:8080/v1})"
GUI_PORT="$PORT" GUI_UPSTREAM="$UPSTREAM" GUI_MODEL="$MODEL" \
  node "$ROOT/chat-agent/server/index.mjs" "$PORT" &

SERVER_PID=$!

if [[ $OPEN_BROWSER -eq 1 ]] && command -v open &>/dev/null; then
  sleep 0.5
  open "http://localhost:$PORT"
fi

echo "chat-agent PID $SERVER_PID"
wait $SERVER_PID