#!/usr/bin/env bash
# Download the pinned GGUF shards (+ Repair LoRA) and verify sha256 against the repo's ple-shards/index.json.
set -euo pipefail
cd "$(dirname "$0")/.."
source config.env
mkdir -p "$MODEL_DIR"
uvx --from 'huggingface_hub[hf_xet]' hf download "$HF_REPO" \
  --revision "$HF_REVISION" --local-dir "$MODEL_DIR" \
  "$MODEL_MAIN" "$MODEL_PLE" "$REPAIR_LORA"
# Verify against the LFS sha256 recorded by the Hub at the pinned revision
# (the repo's ple-shards/index.json predates the v6 shard-1 update, so it is not used).
curl -fsSL "https://huggingface.co/api/models/$HF_REPO/tree/$HF_REVISION" | python3 -I -c '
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
' "$MODEL_DIR" "$MODEL_MAIN" "$MODEL_PLE" "$REPAIR_LORA"
