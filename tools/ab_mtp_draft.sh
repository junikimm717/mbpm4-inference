#!/usr/bin/env bash
# Interleaved A/B benchmark across MTP draft GGUFs and spec-decode draft flags
# on the shipped llama-server build (vendor/llama.cpp/build/bin).
#
# Usage (run under tools/gpu-lock.sh):
#   tools/ab_mtp_draft.sh <outdir> <rounds> "<tasks>" <tag:mtp_path:n_max:p_min> ...
#
# Example:
#   tools/gpu-lock.sh tools/ab_mtp_draft.sh bench/mtp-distill-sweep 1 "write prose think" \
#     stock_p60_n4:models/drafts/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf:4:0.6 \
#     dist_p35_n4:bench/mtp-distill/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf:4:0.35
set -euo pipefail

O=$1
R=$2
TASKS=$3
shift 3
mkdir -p "$O"

cd "$(dirname "$0")/.."
source config.env
BIN="vendor/llama.cpp/build/bin"

for r in $(seq 1 "$R"); do
  for spec in "$@"; do
    IFS=':' read -r tag mtp_path n_max p_min bin_override env_override <<< "$spec"
    bin_use="${bin_override:-$BIN}"
    extra_env=()
    if [ -n "${env_override:-}" ]; then
      IFS=';' read -ra extra_env <<< "$env_override"
    fi
    echo "[ab_mtp] round=$r tag=$tag n_max=$n_max p_min=$p_min bin=$bin_use env=${env_override:-none} mtp=$mtp_path"

    env LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 "${extra_env[@]}" \
      "$bin_use/llama-server" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 102400 -np 1 \
      -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
      -md "$mtp_path" --spec-type draft-mtp,ngram-mod \
      --spec-draft-n-max "$n_max" --spec-draft-p-min "$p_min" \
      --spec-draft-sampling probabilistic \
      --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 \
      --jinja --reasoning-format deepseek > "$O/$tag.server.log" 2>&1 &
    pid=$!

    ready=0
    for _ in $(seq 1 180); do
      if curl -sf http://127.0.0.1:8095/health >/dev/null 2>&1; then
        ready=1
        break
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "[ab_mtp] ERROR: llama-server ($tag) died early" >&2
        tail -n 30 "$O/$tag.server.log" >&2 || true
        exit 1
      fi
      sleep 1
    done
    if [ "$ready" -ne 1 ]; then
      echo "[ab_mtp] ERROR: llama-server ($tag) timed out" >&2
      kill "$pid" 2>/dev/null || true
      exit 1
    fi

    # shellcheck disable=SC2086
    python3 scripts/bench_spec_fixed.py --url http://127.0.0.1:8095 --label "$tag" --tasks $TASKS >> "$O/$tag.jsonl"

    if [ "$r" -eq 1 ]; then
      : > "$O/$tag.greedy.txt"
      for p in "Explain how a hash map works." "Write a Python function that merges two sorted lists, with tests."; do
        curl -s http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' \
          -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":300,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
          | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content']);print('=====')" >> "$O/$tag.greedy.txt"
      done
    fi

    tail -n 1 "$O/$tag.jsonl"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pmset -g batt | grep -E "InternalBattery" || true
  done
done
