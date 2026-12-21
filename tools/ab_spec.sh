#!/usr/bin/env bash
# A/B the shipped spec-decode server config across llama.cpp builds.
# usage: tools/ab_spec.sh <outdir> <rounds> <tag:bindir[:ENV=V,ENV2=V]> ...   (run under tools/gpu-lock.sh)
# per tag: <outdir>/<tag>.jsonl (bench_spec_fixed rows) and <outdir>/<tag>.greedy.txt (2 greedy completions)
O=$1; R=$2; shift 2; mkdir -p "$O"
cd "$(dirname "$0")/.."; source config.env
MTP_DEFAULT="$DRAFT_DIR/$MTP_DISTILLED_FILE"
[ -f "$MTP_DEFAULT" ] || MTP_DEFAULT="$DRAFT_DIR/unsloth/$MTP_FILE"
MTP_PATH="${MTP_PATH:-$MTP_DEFAULT}"
for r in $(seq 1 "$R"); do for spec in "$@"; do
  tag=${spec%%:*}; rest=${spec#*:}; bin=${rest%%:*}; envs=""; [[ "$rest" == *:* ]] && envs=${rest#*:}; envs=${envs//,/ }
  env X=1 LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 $envs "$bin/llama-server" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 102400 -np 1 \
    -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
    -md "$MTP_PATH" --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.6 \
    --spec-draft-sampling probabilistic --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 \
    --jinja --reasoning-format deepseek > "$O/$tag.server.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 180); do curl -sf localhost:8095/health >/dev/null && break; sleep 1; done
  python3 scripts/bench_spec_fixed.py --url http://127.0.0.1:8095 --label "$tag" --tasks write edit prose think >> "$O/$tag.jsonl"
  if [ "$r" = 1 ]; then : > "$O/$tag.greedy.txt"
    for p in "Explain how a hash map works." "Write a Python function that merges two sorted lists, with tests."; do
      curl -s localhost:8095/v1/chat/completions -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$p\"}],\"max_tokens\":300,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
        | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content']);print('=====')" >> "$O/$tag.greedy.txt"
    done
  fi
  tail -1 "$O/$tag.jsonl"; kill $pid; wait $pid 2>/dev/null
done; done
