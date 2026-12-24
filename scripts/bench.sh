#!/usr/bin/env bash
# Quick benchmark against the live server (:8080) or standalone llama-bench when LIVE=0.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
if curl -sf "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
  python3 scripts/bench_spec_fixed.py --url "http://${HOST}:${PORT}" --tasks think prose write edit --label live
else
  tools/gpu-lock.sh vendor/llama.cpp/build/bin/llama-bench -m "$MODEL_DIR/$MODEL_MAIN" \
    -ngl 999 -fa 1 -lzm on -b 2048 -ub 1024 -p 1024 -n 64 -d 0,32768 -r 2 -o md
fi
