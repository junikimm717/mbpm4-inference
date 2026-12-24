#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source config.env

BIN_BASE="vendor/llama.cpp/build/bin/llama-server"
BIN_CAND="vendor/wt-sl-opt/build/bin/llama-server"
OUT="bench/ship49-ab"
mkdir -p "$OUT"
rm -f "$OUT"/*.jsonl "$OUT"/*.txt "$OUT"/*.log

pid=""
cleanup() { [ -n "$pid" ] && kill "$pid" 2>/dev/null || true; }
trap cleanup EXIT

wait_ready() {
  local log="$1"
  for _ in $(seq 1 90); do
    if curl -sf http://127.0.0.1:8095/health >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "FAILED to start ($log)" >&2
      tail -n 30 "$log" >&2
      return 1
    fi
    sleep 1
  done
  echo "TIMEOUT starting ($log)" >&2
  return 1
}

echo "=== PART 1: 2-Round Interleaved PROFILE=translate A/B ==="
for r in 1 2; do
  for tag in base cand; do
    echo "[translate] r=$r tag=$tag"
    if [ "$tag" = "base" ]; then
      env LLAMA_QWEN4_PLE_CACHE_MIB=1024 LLAMA_SERVER_SKIP_END_CHECKPOINT=1 \
          LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
        "$BIN_BASE" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 4096 -np 1 \
        -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
        -md "$DRAFT_DIR/$MTP_TRANSLATE_FILE" --spec-type draft-mtp,ngram-sam \
        --spec-draft-n-max 4 --spec-draft-p-min 0.5 --spec-draft-sampling probabilistic \
        --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 24 --spec-ngram-sam-n-max 48 \
        --cache-ram 1024 --jinja \
        --reasoning off --reasoning-effort off --reasoning-budget 0 --reasoning-format deepseek \
        --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 \
        > "$OUT/tr_${tag}_r${r}.server.log" 2>&1 &
    else
      env LLAMA_QWEN4_PLE_CACHE_MIB=1024 LLAMA_SERVER_SKIP_END_CHECKPOINT=1 \
          LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
          LLAMA_OUTPUT_SHORTLIST_HADAMARD=512 LLAMA_MTP_SHARE_OUTPUT=1 \
        "$BIN_CAND" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 4096 -np 1 \
        -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
        -md "$DRAFT_DIR/$MTP_TRANSLATE_FILE" --spec-type draft-mtp,ngram-sam \
        --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
        --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 24 --spec-ngram-sam-n-max 48 \
        --cache-ram 1024 --jinja \
        --reasoning off --reasoning-effort off --reasoning-budget 0 --reasoning-format deepseek \
        --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 \
        > "$OUT/tr_${tag}_r${r}.server.log" 2>&1 &
    fi
    pid=$!
    wait_ready "$OUT/tr_${tag}_r${r}.server.log"
    rss_kb=$(ps -o rss= -p "$pid" | tr -d ' ')
    echo "  RSS(${tag}_r${r}) = $((rss_kb / 1024)) MiB"
    python3 bench/translate/bench_translate.py \
      --url http://127.0.0.1:8095 --label "${tag}_r${r}" --warmup \
      --out "$OUT/tr_${tag}_r${r}.cases.jsonl" | tee -a "$OUT/translate_summary.jsonl"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=""
  done
done

echo "=== PART 2: 2-Round Interleaved PROFILE=fast A/B ==="
for r in 1 2; do
  for tag in base cand; do
    echo "[fast] r=$r tag=$tag"
    if [ "$tag" = "base" ]; then
      env LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
        "$BIN_BASE" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 102400 -np 1 \
        -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
        -md "$DRAFT_DIR/$MTP_DISTILLED_FILE" --spec-type draft-mtp,ngram-sam \
        --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
        --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 48 --spec-ngram-sam-n-max 64 \
        --cache-ram 4096 --jinja --reasoning-format deepseek \
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
        > "$OUT/fast_${tag}_r${r}.server.log" 2>&1 &
    else
      env LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
          LLAMA_OUTPUT_SHORTLIST_HADAMARD=512 LLAMA_MTP_SHARE_OUTPUT=1 \
        "$BIN_CAND" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 102400 -np 1 \
        -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
        -md "$DRAFT_DIR/$MTP_DISTILLED_FILE" --spec-type draft-mtp,ngram-sam \
        --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
        --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 48 --spec-ngram-sam-n-max 64 \
        --cache-ram 4096 --jinja --reasoning-format deepseek \
        --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
        > "$OUT/fast_${tag}_r${r}.server.log" 2>&1 &
    fi
    pid=$!
    wait_ready "$OUT/fast_${tag}_r${r}.server.log"
    rss_kb=$(ps -o rss= -p "$pid" | tr -d ' ')
    echo "  RSS(${tag}_r${r}) = $((rss_kb / 1024)) MiB"
    python3 scripts/bench_spec_fixed.py \
      --url http://127.0.0.1:8095 --label "${tag}_r${r}" --tasks think prose write edit \
      | tee -a "$OUT/fast_summary.jsonl"
    if [ "$r" -eq 1 ]; then
      curl -sf http://127.0.0.1:8095/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"Write a concise Python function implementing union-find with path compression and union by rank."}],"temperature":0,"max_tokens":256,"seed":42}' \
        | python3 -c 'import sys, json; m = json.load(sys.stdin)["choices"][0]["message"]; print((m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or ""))' \
        > "$OUT/fast_${tag}.greedy.txt"
    fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pid=""
  done
done
