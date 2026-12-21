#!/usr/bin/env bash
# Sweep speculative-decoding configs: start server per config, run bench_spec.py, stop it.
# Results: bench/spec/<name>.jsonl. Usage: sweep_spec.sh [config-name ...]  (default: all)
set -uo pipefail
cd "$(dirname "$0")/.."
source config.env
D=$DRAFT_DIR
PORT=8091
declare -a NAMES=(
  "none|"
  "mtp1|--spec-type draft-mtp --spec-draft-n-max 1"
  "mtp2|--spec-type draft-mtp --spec-draft-n-max 2"
  "mtp3|--spec-type draft-mtp --spec-draft-n-max 3"
  "mtpU2|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp --spec-draft-n-max 2"
  "mtpU3|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp --spec-draft-n-max 3"
  "dflash4|-md $D/unsloth/$DFLASH_FILE --spec-type draft-dflash --spec-draft-n-max 4"
  "dflash2q8-2|-md $D/dflash2-q8/$DFLASH2_FILE --spec-type draft-dflash2 --spec-draft-n-max 2"
  "dflash2q8-3|-md $D/dflash2-q8/$DFLASH2_FILE --spec-type draft-dflash2 --spec-draft-n-max 3"
  "dflash2q8-4|-md $D/dflash2-q8/$DFLASH2_FILE --spec-type draft-dflash2 --spec-draft-n-max 4"
  "dflash2q8-7|-md $D/dflash2-q8/$DFLASH2_FILE --spec-type draft-dflash2 --spec-draft-n-max 7"
  "dflash2q4-3|-md $D/dflash2-q4/$DFLASH2Q4_FILE --spec-type draft-dflash2 --spec-draft-n-max 3"
  "ngrammod|--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64"
  "dflash2q8-3+ngrammod|-md $D/dflash2-q8/$DFLASH2_FILE --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 3"
  "mtp3+ngrammod|--spec-type draft-mtp,ngram-mod --spec-draft-n-max 3"
  "mtpU1|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp --spec-draft-n-max 1"
  "mtpU1+ngrammod|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 1"
  "mtpU2+ngrammod|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2"
  "mtpU3+ngrammod|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3"
  "mtpU2+ngrammod16|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2 --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 32 --spec-ngram-mod-n-max 64"
  "mtpU2+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 2|LLAMA_OUTPUT_SHORTLIST_K=1024"
  "mtpU3p60+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3 --spec-draft-p-min 0.6|LLAMA_OUTPUT_SHORTLIST_K=1024"
  "mtpU4p60+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.6|LLAMA_OUTPUT_SHORTLIST_K=1024"
  "mtpU4p72+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.72|LLAMA_OUTPUT_SHORTLIST_K=1024"
  "mtpU4p80+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.8|LLAMA_OUTPUT_SHORTLIST_K=1024"
  "mtpU6p72+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 6 --spec-draft-p-min 0.72|LLAMA_OUTPUT_SHORTLIST_K=1024"
  "mtpU3+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 3|LLAMA_OUTPUT_SHORTLIST_K=1024"
  "mtpU4p60+ngrammod+SL+GU|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.6|LLAMA_OUTPUT_SHORTLIST_K=1024 GGML_METAL_FUSE_MOE_GATE_UP=1"
  "mtpU6p60+ngrammod+SL+GU|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 6 --spec-draft-p-min 0.6|LLAMA_OUTPUT_SHORTLIST_K=1024 GGML_METAL_FUSE_MOE_GATE_UP=1"
  "mtpU6p60+ngrammod+SL|-md $D/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 6 --spec-draft-p-min 0.6|LLAMA_OUTPUT_SHORTLIST_K=1024"
)
OUT=${OUT:-bench/spec}; mkdir -p $OUT
for entry in "${NAMES[@]}"; do
  name=${entry%%|*}; rest=${entry#*|}; args=${rest%%|*}; envs=; [[ $rest == *'|'* ]] && envs=${rest#*|}
  if [ $# -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then continue; fi
  log=$OUT/$name.server.log
  # shellcheck disable=SC2086
  env X=1 $envs "${BIN:-vendor/llama.cpp/build/bin}/llama-server" -m "$MODEL_DIR/$MODEL_MAIN" --port $PORT -c "$CTX" -np 1 \
    -ngl 999 -fa on -lzm on -b 2048 -ub 1024 --jinja --reasoning-format deepseek $args > "$log" 2>&1 &
  pid=$!
  for _ in $(seq 1 120); do curl -sf localhost:$PORT/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 2; done
  if curl -sf localhost:$PORT/health >/dev/null; then
    python3 scripts/bench_spec.py --url http://127.0.0.1:$PORT --label "$name" | tee $OUT/$name.jsonl | tail -1
  else
    echo "{\"label\":\"$name\",\"error\":\"server failed\"}" | tee $OUT/$name.jsonl; tail -5 "$log"
  fi
  kill $pid 2>/dev/null; wait $pid 2>/dev/null
done
