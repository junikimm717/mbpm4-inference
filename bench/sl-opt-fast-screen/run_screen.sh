#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source config.env

BIN=vendor/wt-sl-opt/build/bin
MTP="$DRAFT_DIR/$MTP_DISTILLED_FILE"
OUT="bench/sl-opt-fast-screen"
mkdir -p "$OUT"
rm -f "$OUT"/*.jsonl "$OUT"/*.txt "$OUT"/*.log

pid=""
cleanup() { [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; }
trap cleanup EXIT

for cfg in \
  "base_raw1024:1024:0:0" \
  "h512_k1024_sh:1024:512:1" \
  "h512_k512_sh:512:512:1" \
  "h512_k256_sh:256:512:1" \
  "h128_k512_sh:512:128:1"; do
  IFS=":" read -r tag k hdmd sh <<< "$cfg"
  echo "=== [fast] $tag (K=$k, hdmd=$hdmd, share=$sh) ==="
  env LLAMA_OUTPUT_SHORTLIST_K="$k" \
      LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
      LLAMA_OUTPUT_SHORTLIST_HADAMARD="$hdmd" \
      LLAMA_MTP_SHARE_OUTPUT="$sh" \
    "$BIN/llama-server" \
    -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 102400 -np 1 \
    -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
    -md "$MTP" --spec-type draft-mtp,ngram-sam \
    --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
    --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 48 --spec-ngram-sam-n-max 64 \
    --cache-ram 4096 --jinja --reasoning-format deepseek \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    > "$OUT/${tag}.server.log" 2>&1 &
  pid=$!

  ready=0
  for _ in $(seq 1 90); do
    if curl -sf http://127.0.0.1:8095/health >/dev/null 2>&1; then ready=1; break; fi
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 1
  done
  if [ "$ready" -ne 1 ]; then
    echo "FAILED to start $tag" >&2
    tail -n 25 "$OUT/${tag}.server.log" >&2
    exit 1
  fi

  python3 scripts/bench_spec_fixed.py \
    --url http://127.0.0.1:8095 --label "$tag" --tasks think prose write edit \
    | tee -a "$OUT/summary.jsonl"

  curl -sf http://127.0.0.1:8095/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Write a concise Python function implementing union-find with path compression and union by rank."}],"temperature":0,"max_tokens":256,"seed":42}' \
    | python3 -c 'import sys, json; m = json.load(sys.stdin)["choices"][0]["message"]; print((m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or ""))' \
    > "$OUT/${tag}.greedy.txt"

  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  pid=""
done
