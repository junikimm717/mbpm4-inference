#!/usr/bin/env bash
# usage: ab.sh <rounds> <tag:bindir:env1,env2> ...   fixed-prompt bench_spec (no timestamp), shipped server config
S=/private/tmp/claude-501/-Users-junikim-Documents-prog-ai/bae41387-ff59-438c-b205-e98fb56cf808/scratchpad/n1
cd /Users/junikim/Documents/prog/ai
source config.env
R=$1; shift
for r in $(seq 1 $R); do for spec in "$@"; do
tag=${spec%%:*}; rest=${spec#*:}; bin=${rest%%:*}; envs=${rest#*:}; envs=${envs//,/ }
env X=1 $envs LLAMA_OUTPUT_SHORTLIST_K=1024 $bin/llama-server -m "$MODEL_DIR/$MODEL_MAIN" --port 8095 -c "$CTX" -np 1 \
    -ngl 999 -fa on -lzm on -b 2048 -ub 1024 --jinja --reasoning-format deepseek \
    -md $DRAFT_DIR/unsloth/$MTP_FILE --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.6 \
    --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 > $S/ab-$tag.log 2>&1 &
pid=$!
for _ in $(seq 1 120); do curl -sf localhost:8095/health >/dev/null && break; sleep 1; done
python3 $S/bench_fixed.py --url http://127.0.0.1:8095 --label $tag >> $S/ab-$tag.jsonl
tail -1 $S/ab-$tag.jsonl
kill $pid; wait $pid 2>/dev/null
done; done
