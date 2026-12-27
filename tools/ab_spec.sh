#!/usr/bin/env bash
# A/B the shipped spec-decode server config across llama.cpp builds.
# usage: tools/gpu-lock.sh tools/ab_spec.sh <outdir> <rounds> <tag:bindir[:ENV=V,ENV2=V]> ...
O=$1; R=$2; shift 2; mkdir -p "$O"
cd "$(dirname "$0")/.."; source config.env
MTP_PATH="${MTP_PATH:-$DRAFT_DIR/$MTP_DISTILLED_FILE}"
for r in $(seq 1 "$R"); do for spec in "$@"; do
  tag=${spec%%:*}; rest=${spec#*:}; bin=${rest%%:*}; envs=""; [[ "$rest" == *:* ]] && envs=${rest#*:}; envs=${envs//,/ }
  env X=1 LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
      LLAMA_OUTPUT_SHORTLIST_HADAMARD=512 LLAMA_MTP_SHARE_OUTPUT=1 \
      LLAMA_MTP_ADAPT=4 LLAMA_MTP_ADAPT_KAPPA=1.00 LLAMA_MTP_ADAPT_Q_BIAS=0.0 LLAMA_MTP_ADAPT_Q_SLOPE=1.0 \
      LLAMA_TOOLS_GRAMMAR_AUTO=0 $envs \
    "$bin/llama-server" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 102400 -np 1 \
    -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
    -md "$MTP_PATH" --spec-type draft-mtp,ngram-sam --spec-draft-n-max 7 --spec-draft-p-min 0.0 \
    --spec-draft-sampling probabilistic --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 48 --spec-ngram-sam-n-max 64 \
    --cache-ram 4096 --jinja --reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    > "$O/$tag.server.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 180); do curl -sf localhost:8095/health >/dev/null && break; sleep 1; done
  python3 scripts/bench_spec_fixed.py --url http://127.0.0.1:8095 --label "$tag" --tasks think prose write edit >> "$O/$tag.jsonl"
  if [ "$r" = 1 ]; then : > "$O/$tag.greedy.txt"
    for p in "Explain how a hash map works." "Write a Python function that merges two sorted lists, with tests."; do
      curl -s localhost:8095/v1/chat/completions -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":300,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
        | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content']);print('=====')" >> "$O/$tag.greedy.txt"
    done
  fi
  tail -1 "$O/$tag.jsonl"; kill $pid; wait $pid 2>/dev/null
done; done
