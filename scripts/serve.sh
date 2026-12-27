#!/usr/bin/env bash
# Start the tuned OpenAI-compatible llama-server on http://127.0.0.1:8080.
#   PROFILE=fast      (default) agent/chat: 100K ctx, thinking on, V2 distilled MTP + ngram-sam + Hadamard shortlist
#   PROFILE=translate low-latency translation: 4K ctx, thinking off, 1 GiB PLE RAM cache, V3-KO MTP + ngram-sam
# Extra args are appended (later flags override earlier ones).
set -euo pipefail
cd "$(dirname "$0")/.."
_HOST=${HOST:-}
_PORT=${PORT:-}
source config.env
HOST=${_HOST:-$HOST}
PORT=${_PORT:-$PORT}
BIN=vendor/llama.cpp/build/bin
PROFILE=${PROFILE:-fast}

SERVE_CTX="$CTX"
CACHE_RAM="${CACHE_RAM:-512}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4-35b-a3b-uncensored}"
MODEL_TAGS="${MODEL_TAGS:-}"
DISPLAY_NAME="${MODEL_DISPLAY_NAME:-$MODEL_ALIAS}"

if [ "$PROFILE" = "translate" ] && [ -f "$DRAFT_DIR/$MTP_TRANSLATE_FILE" ]; then
  MTP_DEFAULT="$DRAFT_DIR/$MTP_TRANSLATE_FILE"
else
  MTP_DEFAULT="$DRAFT_DIR/$MTP_DISTILLED_FILE"
fi
MTP_PATH="${MTP_PATH:-$MTP_DEFAULT}"

# Hadamard-512 1-bit LM-head shortlist + shared target Q6_K output.weight for MTP (0025 + 0029 + 0049)
export LLAMA_OUTPUT_SHORTLIST_K=${LLAMA_OUTPUT_SHORTLIST_K:-1024}
export LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=${LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS:-8}
export LLAMA_OUTPUT_SHORTLIST_HADAMARD=${LLAMA_OUTPUT_SHORTLIST_HADAMARD:-512}
export LLAMA_MTP_SHARE_OUTPUT=${LLAMA_MTP_SHARE_OUTPUT:-1}

case "$PROFILE" in
  fast)
    MODEL_TAGS="${MODEL_TAGS:-model=${DISPLAY_NAME},profile=agent,label=Agent,thinking}"
    # 0051: Cascade Receding-Horizon MPC / Dinkelbach adaptive MTP drafting up to n_max=7
    # using raw calibrated V2 MTP probabilities (Q_BIAS=0, Q_SLOPE=1, KAPPA=1.00).
    # (override with LLAMA_MTP_ADAPT=2 LLAMA_MTP_ADAPT_CONF=0.60 for fixed-threshold survival,
    #  or LLAMA_MTP_ADAPT=0 DRAFT_N_MAX=4 DRAFT_P_MIN=0.6 to revert to fixed-depth drafting)
    export LLAMA_MTP_ADAPT=${LLAMA_MTP_ADAPT:-4}
    export LLAMA_MTP_ADAPT_KAPPA=${LLAMA_MTP_ADAPT_KAPPA:-1.00}
    export LLAMA_MTP_ADAPT_Q_BIAS=${LLAMA_MTP_ADAPT_Q_BIAS:-0.0}
    export LLAMA_MTP_ADAPT_Q_SLOPE=${LLAMA_MTP_ADAPT_Q_SLOPE:-1.0}
    export LLAMA_TOOLS_GRAMMAR_AUTO=${LLAMA_TOOLS_GRAMMAR_AUTO:-0}
    SPEC=(-md "$MTP_PATH" --spec-type draft-mtp,ngram-sam
          --spec-draft-n-max "${DRAFT_N_MAX:-7}" --spec-draft-p-min "${DRAFT_P_MIN:-0.0}"
          --spec-draft-sampling "${DRAFT_SAMPLING:-probabilistic}"
          --spec-ngram-sam-n-match 48 --spec-ngram-sam-n-min 48 --spec-ngram-sam-n-max 64)
    MODE_ARGS=(--reasoning-format deepseek --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0)
    ;;
  translate)
    SERVE_CTX="${TRANSLATE_CTX:-4096}"
    CACHE_RAM="${TRANSLATE_CACHE_RAM:-1024}"
    export LLAMA_QWEN4_PLE_CACHE_MIB=${LLAMA_QWEN4_PLE_CACHE_MIB:-1024}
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
  *)
    echo "unknown PROFILE: $PROFILE (expected: fast, translate)" >&2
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
