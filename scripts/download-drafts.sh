#!/usr/bin/env bash
# Download pinned speculative-decoding draft models (small: ~2.7 GB total).
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
HF="uvx --from huggingface_hub[hf_xet] hf download"
mkdir -p "$DRAFT_DIR"
$HF "$DFLASH2_REPO"   --revision "$DFLASH2_REV"   --local-dir "$DRAFT_DIR/dflash2-q8"   "$DFLASH2_FILE"
$HF "$DFLASH2Q4_REPO" --revision "$DFLASH2Q4_REV" --local-dir "$DRAFT_DIR/dflash2-q4"   "$DFLASH2Q4_FILE"
$HF "$UNSLOTH_REPO"   --revision "$UNSLOTH_REV"   --local-dir "$DRAFT_DIR/unsloth"      "$MTP_FILE" "$DFLASH_FILE"
shasum -a 256 "$DRAFT_DIR/dflash2-q8/$DFLASH2_FILE" | grep -qi 1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a && echo "OK  $DFLASH2_FILE"
shasum -a 256 "$DRAFT_DIR/dflash2-q4/$DFLASH2Q4_FILE" | grep -q a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac && echo "OK  $DFLASH2Q4_FILE"
