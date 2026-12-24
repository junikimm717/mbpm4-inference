#!/usr/bin/env bash
# 2-round interleaved M4 Pro A/B: shipped ngram-mod vs SamLookup (ngram-sam)
# alongside V2 distilled MTP on think / prose / write / edit (@ T=0 and T=1),
# plus greedy bit-identity check across all 4 tasks.
set -euo pipefail
cd "$(dirname "$0")/../.."
source config.env

BIN="vendor/wt-sam/build/bin"
MTP="$DRAFT_DIR/$MTP_DISTILLED_FILE"
OUT="bench/sam-ab"
mkdir -p "$OUT"
rm -f "$OUT"/*.jsonl "$OUT"/*.greedy.txt "$OUT"/*.server.log

run_cfg() {
  local tag="$1"
  local round="$2"
  shift 2
  echo "=== [sam-ab] round=${round} tag=${tag} ==="
  env LLAMA_OUTPUT_SHORTLIST_K=1024 LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8 \
    "$BIN/llama-server" -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c 16384 -np 1 \
    -ngl 999 -fa on -ctk f16 -ctv f16 -b 2048 -ub 1024 --lazy-mode on \
    -md "$MTP" \
    --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
    --cache-ram 4096 --jinja --reasoning-format deepseek \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    "$@" \
    > "$OUT/${tag}_r${round}.server.log" 2>&1 &
  local pid=$!

  local ready=0
  for _ in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8095/health >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: llama-server ($tag) exited early" >&2
      tail -n 30 "$OUT/${tag}_r${round}.server.log" >&2 || true
      exit 1
    fi
    sleep 1
  done
  [ "$ready" -eq 1 ] || { kill "$pid" 2>/dev/null || true; exit 1; }

  python3 scripts/bench_spec_fixed.py \
    --url http://127.0.0.1:8095 \
    --tasks think prose write edit \
    --temps 0.0 1.0 \
    --label "${tag}_r${round}" | tee -a "$OUT/${tag}.jsonl"

  if [ "$round" -eq 1 ]; then
    python3 - <<PY > "$OUT/${tag}.greedy.txt"
import json, urllib.request
for prompt in [
    "Write a Python function to compute the longest increasing subsequence in O(n log n) time with path reconstruction.",
    "Return this Python function unchanged except add type hints:\ndef add_all(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total\n",
]:
    req = urllib.request.Request(
        "http://127.0.0.1:8095/v1/chat/completions",
        data=json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 200, "temperature": 0.0, "seed": 42,
            "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": False,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        print(json.loads(r.read())["choices"][0]["message"]["content"])
        print("---SEP---")
PY
  fi

  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

for r in 1 2; do
  run_cfg "mod" "$r" \
    --spec-type draft-mtp,ngram-mod \
    --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64

  run_cfg "sam" "$r" \
    --spec-type draft-mtp,ngram-sam \
    --spec-ngram-sam-n-match 4 --spec-ngram-sam-n-min 4 --spec-ngram-sam-n-max 48
done

echo "=== GREEDY IDENTITY CHECK ==="
if cmp -s "$OUT/mod.greedy.txt" "$OUT/sam.greedy.txt"; then
  echo "GREEDY_IDENTITY: BIT-IDENTICAL"
else
  echo "GREEDY_IDENTITY: DIFFERS"
  diff -u "$OUT/mod.greedy.txt" "$OUT/sam.greedy.txt" | head -n 40 || true
fi
