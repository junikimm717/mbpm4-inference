#!/usr/bin/env bash
# Download the distilled Q8_0 MTP draft heads (V2 general + V3-KO translate).
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
mkdir -p "$DRAFT_DIR/distilled"
uvx --from 'huggingface_hub[hf_xet]' hf download "$MTP_HF_REPO" \
  --local-dir "$DRAFT_DIR/distilled" \
  "$(basename "$MTP_DISTILLED_FILE")" "$(basename "$MTP_TRANSLATE_FILE")"
