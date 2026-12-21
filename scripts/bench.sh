#!/usr/bin/env bash
# Reproduce the headline numbers: raw prefill/decode (llama-bench) + spec-decoding sweep of the shipped config.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
mkdir -p bench
vendor/llama.cpp/build/bin/llama-bench -m "$MODEL_DIR/$MODEL_MAIN" -ngl 999 -fa 1 -lzm on -b 2048 -ub 1024 \
  -p 1024 -n 64 -d 0,32768,98304 -r 2 -o md 2>/dev/null | tee bench/llama-bench.md
OUT=bench/spec-final ./scripts/sweep_spec.sh none mtpU2+ngrammod+SL
python3 scripts/summarize_spec.py bench/spec-final
