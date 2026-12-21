#!/usr/bin/env bash
# Start an OpenAI-compatible llama-server for the pinned model with the tuned config.
# Extra args are appended (later flags override earlier ones).
#   PROFILE=fast    (default) adaptive MTP (Q8 head, sampled drafts verified by rejection sampling; up to 4 drafts, stop below p=0.6) + ngram-mod spec decoding + LM-head shortlist: best decode
#   PROFILE=prefill no spec decoding, exact LM head: ~10-14% faster prefill, ~1.8x slower decode
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
BIN=vendor/llama.cpp/build/bin
PROFILE=${PROFILE:-fast}

SPEC=()
if [ "$PROFILE" = fast ]; then
  # Approximate 1-bit LM-head prefilter, exact rescoring of top 1024 (PR #34304 + 0025 + 0029 Q1_0 LUT). Unset to disable.
  export LLAMA_OUTPUT_SHORTLIST_K=${LLAMA_OUTPUT_SHORTLIST_K:-1024}
  export LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=${LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS:-8}
  # Prefer AD-IQ2_XS-distilled MTP head when present (override with MTP_PATH=... to compare against stock Unsloth MTP)
  MTP_DEFAULT="$DRAFT_DIR/$MTP_DISTILLED_FILE"
  [ -f "$MTP_DEFAULT" ] || MTP_DEFAULT="$DRAFT_DIR/unsloth/$MTP_FILE"
  MTP_PATH="${MTP_PATH:-$MTP_DEFAULT}"
  SPEC=(-md "$MTP_PATH" --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic
        --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64)
fi

exec "$BIN/llama-server" \
  -m "$MODEL_DIR/$MODEL_MAIN" \
  --alias qwen4-35b-a3b-uncensored \
  --host "$HOST" --port "$PORT" \
  -c "$CTX" -np 1 \
  -ngl 999 -fa on -ctk f16 -ctv f16 \
  -b 2048 -ub 1024 \
  --lazy-mode on \
  "${SPEC[@]}" \
  --cache-ram 4096 \
  --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --metrics \
  "$@"
