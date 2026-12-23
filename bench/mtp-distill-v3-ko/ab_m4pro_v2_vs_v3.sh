#!/usr/bin/env bash
# Interleaved M4 Pro A/B: V2 vs V3-KO on both PROFILE=translate (18-case EN/KO/ES)
# and PROFILE=fast (English think/prose/write + greedy identity).
# Run wrapped in tools/gpu-lock.sh after stopping :8080.
set -euo pipefail
cd "$(dirname "$0")/../.."
source config.env

BIN="vendor/llama.cpp/build/bin"
V2="models/drafts/distilled/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf"
V3="models/drafts/distilled/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0-v3-ko.gguf"
OUT="bench/mtp-distill-v3-ko/m4pro-ab"
mkdir -p "$OUT"
rm -f "$OUT"/*.jsonl "$OUT"/*.txt "$OUT"/*.log

echo "=== PART 1: 2-Round Interleaved PROFILE=translate A/B (V2 vs V3-KO) ==="
for r in 1 2; do
  for pair in "v2:$V2" "v3ko:$V3"; do
    IFS=':' read -r tag mtp <<< "$pair"
    echo "[translate] round=$r tag=$tag"
    env LLAMA_QWEN4_PLE_CACHE_MIB=1024 \
        LLAMA_OUTPUT_SHORTLIST_K=1024 \
        LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
        LLAMA_SERVER_SKIP_END_CHECKPOINT=1 \
      "$BIN/llama-server" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 4096 -np 1 \
      -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
      -md "$mtp" --spec-type draft-mtp,ngram-mod \
      --spec-draft-n-max 4 --spec-draft-p-min 0.5 --spec-draft-sampling probabilistic \
      --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 24 --spec-ngram-mod-n-max 48 \
      --cache-ram 1024 --jinja \
      --reasoning off --reasoning-effort off --reasoning-budget 0 --reasoning-format deepseek \
      --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 \
      > "$OUT/tr_${tag}_r${r}.server.log" 2>&1 &
    pid=$!

    ready=0
    for _ in $(seq 1 180); do
      if curl -sf http://127.0.0.1:8095/health >/dev/null 2>&1; then
        ready=1
        break
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "ERROR: llama-server ($tag) exited early" >&2
        tail -n 30 "$OUT/tr_${tag}_r${r}.server.log" >&2 || true
        exit 1
      fi
      sleep 1
    done
    [ "$ready" -eq 1 ] || { kill "$pid" 2>/dev/null || true; exit 1; }

    python3 bench/translate/bench_translate.py \
      --url http://127.0.0.1:8095 \
      --label "${tag}_r${r}" \
      --warmup \
      --out "$OUT/tr_${tag}_r${r}.cases.jsonl" | tee -a "$OUT/translate_summary.jsonl"

    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    pmset -g batt | grep -E "InternalBattery|AC Power" || true
  done
done

echo "=== PART 2: 2-Round Interleaved PROFILE=fast English A/B (V2 vs V3-KO) ==="
bash tools/ab_mtp_draft.sh "$OUT/en-ab" 2 "think prose write" \
  "v2:${V2}:4:0.6" \
  "v3ko:${V3}:4:0.6"

echo "=== GREEDY IDENTITY CHECK ==="
if cmp -s "$OUT/en-ab/v2.greedy.txt" "$OUT/en-ab/v3ko.greedy.txt"; then
  echo "GREEDY_IDENTITY: BIT-IDENTICAL"
else
  echo "GREEDY_IDENTITY: DIFFERS (checking line diff)"
  diff -u "$OUT/en-ab/v2.greedy.txt" "$OUT/en-ab/v3ko.greedy.txt" | head -n 40 || true
fi
echo "=== DONE ==="
