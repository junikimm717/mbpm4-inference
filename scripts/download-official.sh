#!/usr/bin/env bash
# Download the official (non-abliterated) Qwen4-35B-A3B UD-IQ2_XS from unsloth at the pinned revision, verify sha256.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
mkdir -p "$OFFICIAL_DIR"
uvx --from 'huggingface_hub[hf_xet]' hf download "$UNSLOTH_REPO" --revision "$UNSLOTH_REV" --local-dir "$OFFICIAL_DIR" \
  "$OFFICIAL_MAIN" "$OFFICIAL_PLE"
curl -fsSL "https://huggingface.co/api/models/$UNSLOTH_REPO/tree/$UNSLOTH_REV/$OFFICIAL_QUANT_DIR" | python3 -I -c '
import json, sys, hashlib, os
d, want = sys.argv[1], set(sys.argv[2:])
for f in json.load(sys.stdin):
    if f["path"] not in want: continue
    h = hashlib.sha256()
    with open(os.path.join(d, f["path"]), "rb") as fh:
        for c in iter(lambda: fh.read(1 << 24), b""): h.update(c)
    ok = h.hexdigest() == f["lfs"]["oid"]
    print(("OK  " if ok else "BAD ") + f["path"])
    if not ok: sys.exit(1)
' "$OFFICIAL_DIR" "$OFFICIAL_MAIN" "$OFFICIAL_PLE"
