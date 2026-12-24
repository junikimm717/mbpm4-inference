#!/usr/bin/env bash
# Start an OpenAI-compatible llama-server for the pinned model with the tuned config.
# Extra args are appended (later flags override earlier ones).
#   PROFILE=fast      (default) agent/chat: 100K ctx, thinking on, adaptive MTP (V2 distilled Q8) + ngram-sam + shortlist
#   PROFILE=translate low-latency translation: 4K ctx, thinking off, 1 GiB PLE RAM cache, low temp, adaptive MTP + ngram-sam + shortlist
#   PROFILE=prefill   no spec decoding, exact LM head: ~10-14% faster prefill, ~1.8x slower decode
set -euo pipefail
cd "$(dirname "$0")/.."
_HOST=${HOST:-}
_PORT=${PORT:-}
source config.env
HOST=${_HOST:-$HOST}
PORT=${_PORT:-$PORT}
BIN=vendor/llama.cpp/build/bin
PROFILE=${PROFILE:-fast}

SPEC=()
MODE_ARGS=()
SERVE_CTX="$CTX"
CACHE_RAM=4096
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b-uncensored}"
MODEL_TAGS="${MODEL_TAGS:-}"
DISPLAY_NAME="${MODEL_DISPLAY_NAME:-$MODEL_ALIAS}"

# Prefer AD-IQ2_XS-distilled MTP head when present (V3-KO for translate, V2 for fast; override with MTP_PATH=...)
if [ "$PROFILE" = "translate" ] && [ -n "${MTP_TRANSLATE_FILE:-}" ] && [ -f "$DRAFT_DIR/$MTP_TRANSLATE_FILE" ]; then
  MTP_DEFAULT="$DRAFT_DIR/$MTP_TRANSLATE_FILE"
else
  MTP_DEFAULT="$DRAFT_DIR/$MTP_DISTILLED_FILE"
fi
[ -f "$MTP_DEFAULT" ] || MTP_DEFAULT="$DRAFT_DIR/unsloth/$MTP_FILE"
MTP_PATH="${MTP_PATH:-$MTP_DEFAULT}"

case "$PROFILE" in
  fast)
    # Approximate 1-bit LM-head prefilter (Hadamard-512 rotated Q1_0), exact rescoring of top 1024, shared with MTP draft (0005 + 0025 + 0029 + 0049).
    export LLAMA_OUTPUT_SHORTLIST_K=${LLAMA_OUTPUT_SHORTLIST_K:-1024}
    export LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=${LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS:-8}
    export LLAMA_OUTPUT_SHORTLIST_HADAMARD=${LLAMA_OUTPUT_SHORTLIST_HADAMARD:-512}
    export LLAMA_MTP_SHARE_OUTPUT=${LLAMA_MTP_SHARE_OUTPUT:-1}
    MODEL_TAGS="${MODEL_TAGS:-model=${DISPLAY_NAME},profile=agent,label=Agent,thinking}"
    SPEC=(-md "$MTP_PATH" --spec-type draft-mtp,ngram-sam
          --spec-draft-n-max "${DRAFT_N_MAX:-4}" --spec-draft-p-min "${DRAFT_P_MIN:-0.6}"
          --spec-draft-sampling "${DRAFT_SAMPLING:-probabilistic}"
          --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 48 --spec-ngram-sam-n-max 64)
    MODE_ARGS=(--reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  translate)
    # Low-latency short-context translation: shrink KV (~80 MB vs ~2 GB), give freed RAM to hot PLE n-grams, disable thinking.
    SERVE_CTX="${TRANSLATE_CTX:-4096}"
    CACHE_RAM="${TRANSLATE_CACHE_RAM:-1024}"
    export LLAMA_QWEN4_PLE_CACHE_MIB=${LLAMA_QWEN4_PLE_CACHE_MIB:-1024}
    export LLAMA_OUTPUT_SHORTLIST_K=${LLAMA_OUTPUT_SHORTLIST_K:-1024}
    export LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=${LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS:-8}
    export LLAMA_OUTPUT_SHORTLIST_HADAMARD=${LLAMA_OUTPUT_SHORTLIST_HADAMARD:-512}
    export LLAMA_MTP_SHARE_OUTPUT=${LLAMA_MTP_SHARE_OUTPUT:-1}
    export LLAMA_SERVER_SKIP_END_CHECKPOINT=${LLAMA_SERVER_SKIP_END_CHECKPOINT:-1}
    MODEL_TAGS="${MODEL_TAGS:-model=${DISPLAY_NAME},profile=translate,label=Translate,ui=translate,langs=en|ko|es,no-thinking}"
    SPEC=(-md "$MTP_PATH" --spec-type draft-mtp,ngram-sam
          --spec-draft-n-max "${DRAFT_N_MAX:-4}" --spec-draft-p-min "${DRAFT_P_MIN:-0.6}"
          --spec-draft-sampling "${DRAFT_SAMPLING:-probabilistic}"
          --spec-ngram-sam-n-match 16 --spec-ngram-sam-n-min 24 --spec-ngram-sam-n-max 48)
    MODE_ARGS=(--reasoning off --reasoning-effort off --reasoning-budget 0
               --reasoning-format deepseek
               --temp "${TRANSLATE_TEMP:-0.7}" --top-p "${TRANSLATE_TOP_P:-0.8}"
               --top-k "${TRANSLATE_TOP_K:-20}" --min-p 0.0)
    ;;
  prefill)
    MODEL_TAGS="${MODEL_TAGS:-model=${DISPLAY_NAME},profile=prefill,label=Prefill}"
    MODE_ARGS=(--reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  *)
    echo "unknown PROFILE: $PROFILE (expected: fast, translate, prefill)" >&2
    exit 1
    ;;
esac

exec "$BIN/llama-server" \
  -m "$MODEL_DIR/$MODEL_MAIN" \
  --alias "$MODEL_ALIAS" \
  --tags "$MODEL_TAGS" \
  --host "${HOST}" --port "${PORT}" \
  -c "$SERVE_CTX" -np "${N_PARALLEL:-1}" \
  -ngl 999 -fa on -ctk f16 -ctv f16 \
  -b 2048 -ub 1024 \
  --lazy-mode on \
  "${SPEC[@]}" \
  --cache-ram "$CACHE_RAM" \
  --jinja \
  "${MODE_ARGS[@]}" \
  --metrics \
  "$@"
