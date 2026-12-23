#!/usr/bin/env bash
# End-to-end SageMaker entry script for Qwen4-35B-A3B MTP head distillation on ml.g6e.12xlarge (4x L40S).
#
# Executed inside AWS PyTorch 2.8 CUDA 12.9 DLC:
#   763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-training:2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker-v1.35
#
# Pipeline:
#   1. Install build & HF tools (cmake, ninja-build, huggingface_hub, datasets, hf_transfer)
#   2. Clone pinned llama.cpp (e922afc) + build CUDA (sm_89 Ada L40S) llama-server & teacher_extract
#   3. Download AD-IQ2_XS target (2 splits) + stock Unsloth MTP Q8_0 GGUF to fast local NVMe/SSD
#   4. HARD PARITY GATE: train_mtp.py --self-test + teacher_extract --mode parity + test_parity.py
#   5. Build balanced 16M-token Qwen4 corpus (train.jsonl, val.jsonl, eval_prompts.jsonl)
#   6. Extract teacher h_nextn + exact top-64 probs in parallel across all 4 L40S GPUs
#   7. Train MTP head with 4-GPU PyTorch DDP (torchrun) + export mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf
#   8. Before-vs-after acceptance-rate evaluation (teacher_extract --mode eval + llama-server bench_spec_fixed.py)
#   9. Copy final GGUF, eval_report.json, train_metrics.jsonl, and run log into /opt/ml/model/
set -euo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_OUT_DIR="${SM_MODEL_DIR:-/opt/ml/model}"
mkdir -p "$MODEL_OUT_DIR"

# Pick the largest writable local storage volume (NVMe / EBS)
pick_work_root() {
  local best_dir="/tmp/mtp_work"
  local best_kb=0
  for cand in /opt/dlami/nvme/mtp_work /opt/ml/input/mtp_work /opt/ml/output/mtp_work /tmp/mtp_work; do
    local parent
    parent="$(dirname "$cand")"
    if [ -d "$parent" ] && [ -w "$parent" ]; then
      local avail_kb
      avail_kb="$(df -Pk "$parent" | awk 'NR==2 {print $4}')"
      if [ "${avail_kb:-0}" -gt "$best_kb" ]; then
        best_kb="$avail_kb"
        best_dir="$cand"
      fi
    fi
  done
  echo "$best_dir"
}

WORK_ROOT="${WORK_ROOT:-$(pick_work_root)}"
mkdir -p "$WORK_ROOT"/{models,corpus,shards_train,shards_val,parity,train_work,eval,hf_cache,tmp}

export HF_HOME="$WORK_ROOT/hf_cache"
export HF_XET_HIGH_PERFORMANCE=1
export TMPDIR="$WORK_ROOT/tmp"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

LOG_FILE="$WORK_ROOT/sagemaker_run.log"
exec > >(tee -a "$LOG_FILE") 2>&1

# Always archive logs & metrics into /opt/ml/model on exit (even on error!)
archive_on_exit() {
  local rc=$?
  echo "[exit] archiving logs/metrics to $MODEL_OUT_DIR (exit code=$rc)..."
  cp -f "$LOG_FILE" "$MODEL_OUT_DIR/sagemaker_run.log" 2>/dev/null || true
  cp -f "$WORK_ROOT/train_work/train_metrics.jsonl" "$MODEL_OUT_DIR/train_metrics.jsonl" 2>/dev/null || true
  cp -f "$WORK_ROOT/corpus/corpus_stats.json" "$MODEL_OUT_DIR/corpus_stats.json" 2>/dev/null || true
  cp -f "$WORK_ROOT/corpus/onpolicy_stats.json" "$MODEL_OUT_DIR/onpolicy_stats.json" 2>/dev/null || true
  exit "$rc"
}
trap archive_on_exit EXIT

echo "============================================================================"
echo "[sagemaker] Qwen4-35B-A3B MTP Distillation started at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[sagemaker] CODE_DIR=$CODE_DIR WORK_ROOT=$WORK_ROOT MODEL_OUT_DIR=$MODEL_OUT_DIR"
echo "============================================================================"
nvidia-smi
df -h

# Load pinned repo/model config
source "$CODE_DIR/config.env"

# Parse SageMaker hyperparameters JSON if present (env vars still take precedence if set)
HP_JSON="/opt/ml/input/config/hyperparameters.json"
read_hp() {
  local key="$1"
  local default_val="$2"
  if [ -f "$HP_JSON" ]; then
    python3 - "$HP_JSON" "$key" "$default_val" <<'PY'
import json, sys
p, k, d = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    hp = json.load(open(p))
    v = hp.get(k, d)
    print(str(v).strip('"'))
except Exception:
    print(d)
PY
  else
    echo "$default_val"
  fi
}

PIPELINE_VERSION="${PIPELINE_VERSION:-$(read_hp pipeline_version v1)}"
WARM_START_S3="${WARM_START_S3:-$(read_hp warm_start_s3 '')}"
PROMPTS_S3="${PROMPTS_S3:-$(read_hp prompts_s3 '')}"
OFFPOLICY_S3="${OFFPOLICY_S3:-$(read_hp offpolicy_s3 '')}"
ONPOLICY_S3="${ONPOLICY_S3:-$(read_hp onpolicy_s3 '')}"
ONPOLICY_SAVE_S3="${ONPOLICY_SAVE_S3:-$(read_hp onpolicy_save_s3 '')}"
REPLAY_ONPOLICY_S3="${REPLAY_ONPOLICY_S3:-$(read_hp replay_onpolicy_s3 '')}"
REPLAY_TOKENS="${REPLAY_TOKENS:-$(read_hp replay_tokens 0)}"
NO_BUILTIN_PROMPTS="${NO_BUILTIN_PROMPTS:-$(read_hp no_builtin_prompts 0)}"
THINKING_RATIO="${THINKING_RATIO:-$(read_hp thinking_ratio 0.60)}"
ONPOLICY_TOKENS="${ONPOLICY_TOKENS:-$(read_hp onpolicy_tokens 0)}"
OFFPOLICY_TOKENS="${OFFPOLICY_TOKENS:-$(read_hp offpolicy_tokens 0)}"
MAX_TOKENS="${MAX_TOKENS:-$(read_hp max_tokens 16000000)}"
VAL_TOKENS="${VAL_TOKENS:-$(read_hp val_tokens 256000)}"
SEQ_LEN="${SEQ_LEN:-$(read_hp seq_len 512)}"
TOP_K="${TOP_K:-$(read_hp top_k 64)}"
BATCH_SEQS="${BATCH_SEQS:-$(read_hp batch_seqs 1)}"
EPOCHS="${EPOCHS:-$(read_hp epochs 2)}"
MAX_STEPS="${MAX_STEPS:-$(read_hp max_steps 0)}"
BATCH_SIZE="${BATCH_SIZE:-$(read_hp batch_size 2)}"
GRAD_ACCUM="${GRAD_ACCUM:-$(read_hp grad_accum 4)}"
LM_CHUNK_SIZE="${LM_CHUNK_SIZE:-$(read_hp lm_chunk_size 256)}"
LR="${LR:-$(read_hp lr 3e-5)}"
EVAL_EVERY="${EVAL_EVERY:-$(read_hp eval_every 100)}"
H_LOSS_WEIGHT="${H_LOSS_WEIGHT:-$(read_hp h_loss_weight 0.05)}"
JSD_WEIGHT="${JSD_WEIGHT:-$(read_hp jsd_weight 0.0)}"
SAMPLER_BLEND="${SAMPLER_BLEND:-$(read_hp sampler_blend 0.0)}"
SAMPLER_TOP_K="${SAMPLER_TOP_K:-$(read_hp sampler_top_k 20)}"
SAMPLER_TOP_P="${SAMPLER_TOP_P:-$(read_hp sampler_top_p 0.95)}"
UNFREEZE_LM_HEAD="${UNFREEZE_LM_HEAD:-$(read_hp unfreeze_lm_head 0)}"
LM_HEAD_LR_SCALE="${LM_HEAD_LR_SCALE:-$(read_hp lm_head_lr_scale 0.25)}"
SAVE_EVERY_EVAL="${SAVE_EVERY_EVAL:-$(read_hp save_every_eval 0)}"
S3_CKPT_PREFIX="${S3_CKPT_PREFIX:-$(read_hp s3_ckpt_prefix '')}"
ONPOLICY_CONCURRENCY="${ONPOLICY_CONCURRENCY:-$(read_hp onpolicy_concurrency 24)}"
ONPOLICY_MAX_GEN="${ONPOLICY_MAX_GEN:-$(read_hp onpolicy_max_gen 768)}"
N_GPUS="${N_GPUS:-$(nvidia-smi -L | wc -l)}"
N_CPUS="$(nproc)"

echo "[config] PIPELINE=$PIPELINE_VERSION N_GPUS=$N_GPUS N_CPUS=$N_CPUS MAX_TOKENS=$MAX_TOKENS VAL_TOKENS=$VAL_TOKENS"
echo "[config] ONPOLICY_TOKENS=$ONPOLICY_TOKENS OFFPOLICY_TOKENS=$OFFPOLICY_TOKENS REPLAY_TOKENS=$REPLAY_TOKENS BATCH_SEQS=$BATCH_SEQS"
echo "[config] NO_BUILTIN_PROMPTS=$NO_BUILTIN_PROMPTS THINKING_RATIO=$THINKING_RATIO REPLAY_ONPOLICY_S3=${REPLAY_ONPOLICY_S3:-none}"
echo "[config] SEQ_LEN=$SEQ_LEN TOP_K=$TOP_K EPOCHS=$EPOCHS MAX_STEPS=$MAX_STEPS BS=$BATCH_SIZE ACCUM=$GRAD_ACCUM LM_CHUNK=$LM_CHUNK_SIZE LR=$LR"
echo "[config] JSD=$JSD_WEIGHT SAMPLER_BLEND=$SAMPLER_BLEND (k=$SAMPLER_TOP_K,p=$SAMPLER_TOP_P) UNFREEZE_LM_HEAD=$UNFREEZE_LM_HEAD (lr_scale=$LM_HEAD_LR_SCALE)"
echo "[config] WARM_START_S3=${WARM_START_S3:-none} S3_CKPT_PREFIX=${S3_CKPT_PREFIX:-none}"

# ----------------------------------------------------------------------------
# Step 1: Install build tools & Python dependencies
# ----------------------------------------------------------------------------
echo "[step 1/8] Installing cmake, ninja-build, huggingface_hub, datasets, hf_transfer..."
if ! command -v cmake >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends cmake ninja-build git curl >/dev/null
fi
pip install -q --no-cache-dir "huggingface_hub>=0.25" "datasets>=2.20" "hf_transfer>=0.1.6"

# ----------------------------------------------------------------------------
# Step 2: Clone pinned llama.cpp (e922afc) + build CUDA (sm_89 Ada L40S)
# ----------------------------------------------------------------------------
LLAMA_DIR="$WORK_ROOT/llama.cpp"
TEACHER_BIN="$WORK_ROOT/teacher_extract"
CUDA_ARCH="${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')}"
if [ -z "$CUDA_ARCH" ]; then CUDA_ARCH="native"; fi
echo "[step 2/8] Cloning & building llama.cpp ($LLAMA_CPP_COMMIT) for CUDA sm_${CUDA_ARCH}..."

if [ ! -d "$LLAMA_DIR/.git" ]; then
  git init -q "$LLAMA_DIR"
  git -C "$LLAMA_DIR" remote add origin "$LLAMA_CPP_REPO"
fi
git -C "$LLAMA_DIR" fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"
git -C "$LLAMA_DIR" checkout -q --detach -f "$LLAMA_CPP_COMMIT"

cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON

cmake --build "$LLAMA_DIR/build" -j "$N_CPUS" --target llama-server llama
"$LLAMA_DIR/build/bin/llama-server" --version

chmod +x "$CODE_DIR/build_extractor.sh"
"$CODE_DIR/build_extractor.sh" "$LLAMA_DIR" "$TEACHER_BIN"

# ----------------------------------------------------------------------------
# Step 3: Download pinned target AD-IQ2_XS (2 splits) + Unsloth MTP Q8_0 GGUF
# ----------------------------------------------------------------------------
echo "[step 3/8] Downloading target AD-IQ2_XS and stock Unsloth MTP Q8_0 GGUF..."
python3 - "$WORK_ROOT/models" "$HF_REPO" "$HF_REVISION" "$MODEL_MAIN" "$MODEL_PLE" "$UNSLOTH_REPO" "$UNSLOTH_REV" "$MTP_FILE" <<'PY'
import os, sys, time
from huggingface_hub import hf_hub_download

out_dir, tgt_repo, tgt_rev, m_main, m_ple, u_repo, u_rev, mtp_file = sys.argv[1:9]
downloads = [
    (tgt_repo, tgt_rev, m_main, os.path.join(out_dir, "target")),
    (tgt_repo, tgt_rev, m_ple,  os.path.join(out_dir, "target")),
    (u_repo,   u_rev,   mtp_file, os.path.join(out_dir, "mtp")),
]
for repo, rev, fname, local_dir in downloads:
    t0 = time.time()
    p = hf_hub_download(repo_id=repo, revision=rev, filename=fname, local_dir=local_dir)
    sz = os.path.getsize(p) / (1024**3)
    print(f"[download] {repo}@{rev[:8]}:{fname} -> {p} ({sz:.2f} GiB in {time.time()-t0:.1f}s)", flush=True)
PY

TARGET_GGUF="$WORK_ROOT/models/target/$MODEL_MAIN"
STOCK_MTP_GGUF="$WORK_ROOT/models/mtp/$MTP_FILE"
V1_MTP_GGUF=""
INIT_MTP_GGUF="$STOCK_MTP_GGUF"
DISTILLED_MTP_GGUF="$WORK_ROOT/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf"

# Optional V2 warm-start: download v1 distilled GGUF from S3 model.tar.gz (or raw .gguf)
if [ -n "$WARM_START_S3" ]; then
  echo "[step 3/8] Downloading warm-start v1 MTP head from $WARM_START_S3 ..."
  mkdir -p "$WORK_ROOT/models/mtp_v1"
  V1_DL="$WORK_ROOT/models/mtp_v1/warm_start_dl"
  if command -v aws >/dev/null 2>&1; then
    aws s3 cp --only-show-errors "$WARM_START_S3" "$V1_DL"
  else
    python3 - "$WARM_START_S3" "$V1_DL" <<'PY'
import sys, boto3
uri, dst = sys.argv[1], sys.argv[2]
assert uri.startswith("s3://"), f"Expected s3:// URI, got {uri}"
bucket, key = uri[5:].split("/", 1)
boto3.client("s3").download_file(bucket, key, dst)
print(f"[download] boto3 s3://{bucket}/{key} -> {dst}", flush=True)
PY
  fi
  if [[ "$WARM_START_S3" == *.tar.gz ]] || [[ "$WARM_START_S3" == *.tgz ]]; then
    tar -xzf "$V1_DL" -C "$WORK_ROOT/models/mtp_v1"
    rm -f "$V1_DL"
    V1_FOUND="$(find "$WORK_ROOT/models/mtp_v1" -maxdepth 3 -name "*.gguf" | head -n 1)"
  else
    mv "$V1_DL" "$WORK_ROOT/models/mtp_v1/mtp_v1.gguf"
    V1_FOUND="$WORK_ROOT/models/mtp_v1/mtp_v1.gguf"
  fi
  if [ -z "$V1_FOUND" ] || [ ! -f "$V1_FOUND" ]; then
    echo "[step 3/8] ERROR: no .gguf found inside warm-start artifact $WARM_START_S3" >&2
    exit 1
  fi
  V1_MTP_GGUF="$V1_FOUND"
  INIT_MTP_GGUF="$V1_MTP_GGUF"
  echo "[step 3/8] Warm-start v1 MTP ready: $V1_MTP_GGUF"
fi

ls -lh "$TARGET_GGUF" "$STOCK_MTP_GGUF" ${V1_MTP_GGUF:+"$V1_MTP_GGUF"}

# ----------------------------------------------------------------------------
# Step 4: HARD PARITY GATE (must pass 100% before spending GPU time!)
# ----------------------------------------------------------------------------
echo "[step 4/8] Running HARD PARITY GATE (ChunkedSparseCE+JSD + onpolicy parser + llama.cpp vs PyTorch MTP)..."
python3 "$CODE_DIR/train_mtp.py" --self-test
if [ -f "$CODE_DIR/generate_onpolicy.py" ]; then
  python3 "$CODE_DIR/generate_onpolicy.py" --self-test
fi

CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
  --mode parity \
  -m "$TARGET_GGUF" \
  -md "$STOCK_MTP_GGUF" \
  --out "$WORK_ROOT/parity/parity_dump.bin" \
  --n-gpu-layers 999 \
  --threads 8

# Note: ggml-cuda uses integer dp4a (Q8_1 activation quantization) for Q8_0 matmuls,
# which introduces ~0.017 mean / ~0.33 max abs diff (cos >= 0.9985) vs FP32 PyTorch
# (compared to 0.0029 / cos 0.9999999 on Metal FP32 activations), while maintaining 4/4 top-1.
CUDA_VISIBLE_DEVICES=0 python3 "$CODE_DIR/test_parity.py" \
  --gguf "$STOCK_MTP_GGUF" \
  --parity-dump "$WORK_ROOT/parity/parity_dump.json" \
  --h-tol 0.5 \
  --logit-tol 1.0 \
  --min-cos 0.995

if [ "${BATCH_SEQS:-1}" -gt 1 ]; then
  echo "[step 4/8] Smoke-testing batched extraction (--batch-seqs $BATCH_SEQS) on CUDA..."
  python3 -c 'import json; [print(json.dumps({"text": "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n" * 45})) for _ in range(8)]' > "$WORK_ROOT/parity/smoke.jsonl"
  if ! CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" --mode extract -m "$TARGET_GGUF" \
      --input-jsonl "$WORK_ROOT/parity/smoke.jsonl" --out-dir "$WORK_ROOT/parity/smoke_shards" \
      --seq-len "$SEQ_LEN" --top-k "$TOP_K" --chunk-seqs 8 --batch-seqs "$BATCH_SEQS" \
      --max-seqs 4 --shard-idx 0 --num-shards 1 --n-gpu-layers 999 --threads 8; then
    echo "[step 4/8] WARN: --batch-seqs $BATCH_SEQS failed on CUDA; falling back to BATCH_SEQS=1" >&2
    BATCH_SEQS=1
  fi
  rm -rf "$WORK_ROOT/parity/smoke_shards" "$WORK_ROOT/parity/smoke.jsonl"
fi

echo "[step 4/8] Smoke-testing ${N_GPUS}-GPU DDP training VRAM fit (bs=$BATCH_SIZE, lm_chunk=$LM_CHUNK_SIZE, unfreeze_lm=$UNFREEZE_LM_HEAD)..."
SMOKE_TRAIN_ARGS=(
  --mtp-gguf "$INIT_MTP_GGUF"
  --vram-smoke-test
  --batch-size "$BATCH_SIZE"
  --lm-chunk-size "$LM_CHUNK_SIZE"
  --jsd-weight "$JSD_WEIGHT"
  --sampler-blend "$SAMPLER_BLEND"
  --sampler-top-k "$SAMPLER_TOP_K"
  --sampler-top-p "$SAMPLER_TOP_P"
)
if [ "$UNFREEZE_LM_HEAD" = "1" ] || [ "$UNFREEZE_LM_HEAD" = "true" ]; then
  SMOKE_TRAIN_ARGS+=(--unfreeze-lm-head --lm-head-lr-scale "$LM_HEAD_LR_SCALE")
fi
torchrun --standalone --nproc_per_node="$N_GPUS" "$CODE_DIR/train_mtp.py" "${SMOKE_TRAIN_ARGS[@]}"

echo "[step 4/8] HARD PARITY GATE PASSED!"

# Helper: S3 download / upload via awscli with boto3 fallback
s3_cp_down() {
  local src="$1" dst="$2"
  if command -v aws >/dev/null 2>&1; then
    aws s3 cp --only-show-errors "$src" "$dst"
  else
    python3 - "$src" "$dst" <<'PY'
import sys, boto3
uri, dst = sys.argv[1], sys.argv[2]
bucket, key = uri[5:].split("/", 1)
boto3.client("s3").download_file(bucket, key, dst)
PY
  fi
}

s3_cp_up() {
  local src="$1" dst="$2"
  if command -v aws >/dev/null 2>&1; then
    aws s3 cp --only-show-errors "$src" "$dst" || true
  else
    python3 - "$src" "$dst" <<'PY'
import sys, boto3
src, uri = sys.argv[1], sys.argv[2]
try:
    bucket, key = uri[5:].split("/", 1)
    boto3.client("s3").upload_file(src, bucket, key)
except Exception as e:
    print(f"[s3] WARN upload {src} -> {uri} failed: {e}", file=sys.stderr, flush=True)
PY
  fi
}

# ----------------------------------------------------------------------------
# Step 5: Prepare distillation corpus (V2/V3 on-policy + off-policy + optional replay, or V1)
# ----------------------------------------------------------------------------
HAS_DUAL_VAL=0
if [ "$PIPELINE_VERSION" = "v2" ] || [ "$PIPELINE_VERSION" = "v3" ] || [ "${ONPOLICY_TOKENS:-0}" -gt 0 ]; then
  if [ -n "$ONPOLICY_S3" ]; then
    echo "[step 5a/8] Downloading cached on-policy rollouts from $ONPOLICY_S3 ..."
    s3_cp_down "${ONPOLICY_S3%/}/onpolicy_train.jsonl.gz" "$WORK_ROOT/corpus/onpolicy_train.jsonl.gz"
    s3_cp_down "${ONPOLICY_S3%/}/val.jsonl" "$WORK_ROOT/corpus/val.jsonl"
    s3_cp_down "${ONPOLICY_S3%/}/eval_prompts.jsonl" "$WORK_ROOT/corpus/eval_prompts.jsonl"
    s3_cp_down "${ONPOLICY_S3%/}/onpolicy_stats.json" "$WORK_ROOT/corpus/onpolicy_stats.json" || true
    gunzip -f "$WORK_ROOT/corpus/onpolicy_train.jsonl.gz"
    ls -lh "$WORK_ROOT/corpus/onpolicy_train.jsonl" "$WORK_ROOT/corpus/val.jsonl" "$WORK_ROOT/corpus/eval_prompts.jsonl"
  else
    PROMPTS_ARG=()
    if [ -n "$PROMPTS_S3" ]; then
      echo "[step 5a/8] Downloading pre-staged prompt pool from $PROMPTS_S3 ..."
      s3_cp_down "$PROMPTS_S3" "$WORK_ROOT/corpus/prompts_pool.jsonl.gz"
      if [[ "$PROMPTS_S3" == *.gz ]]; then
        gunzip -f "$WORK_ROOT/corpus/prompts_pool.jsonl.gz"
      else
        mv "$WORK_ROOT/corpus/prompts_pool.jsonl.gz" "$WORK_ROOT/corpus/prompts_pool.jsonl"
      fi
      PROMPTS_ARG=(--prompts-jsonl "$WORK_ROOT/corpus/prompts_pool.jsonl")
    fi
    if [ "$NO_BUILTIN_PROMPTS" = "1" ] || [ "$NO_BUILTIN_PROMPTS" = "true" ]; then
      PROMPTS_ARG+=(--no-builtin-prompts)
    fi

    echo "[step 5a/8] Generating on-policy AD-IQ2_XS rollouts (${ONPOLICY_TOKENS} train + ${VAL_TOKENS} val tok) across $N_GPUS GPUs (-np $ONPOLICY_CONCURRENCY)..."
    python3 "$CODE_DIR/generate_onpolicy.py" \
      --llama-server "$LLAMA_DIR/build/bin/llama-server" \
      --target-model "$TARGET_GGUF" \
      "${PROMPTS_ARG[@]}" \
      --out-train "$WORK_ROOT/corpus/onpolicy_train.jsonl" \
      --out-val "$WORK_ROOT/corpus/val.jsonl" \
      --out-eval-prompts "$WORK_ROOT/corpus/eval_prompts.jsonl" \
      --target-tokens "$ONPOLICY_TOKENS" \
      --val-tokens "$VAL_TOKENS" \
      --eval-prompts 40 \
      --n-gpus "$N_GPUS" \
      --concurrency-per-gpu "$ONPOLICY_CONCURRENCY" \
      --max-gen-tokens "$ONPOLICY_MAX_GEN" \
      --thinking-ratio "$THINKING_RATIO" \
      --seed 42

    # Immediately persist generated on-policy corpus to S3 so we NEVER lose or re-generate it!
    if [ -n "$ONPOLICY_SAVE_S3" ]; then
      echo "[step 5a/8] Archiving on-policy rollouts to $ONPOLICY_SAVE_S3 ..."
      gzip -c "$WORK_ROOT/corpus/onpolicy_train.jsonl" > "$WORK_ROOT/corpus/onpolicy_train.jsonl.gz"
      s3_cp_up "$WORK_ROOT/corpus/onpolicy_train.jsonl.gz" "${ONPOLICY_SAVE_S3%/}/onpolicy_train.jsonl.gz"
      s3_cp_up "$WORK_ROOT/corpus/val.jsonl" "${ONPOLICY_SAVE_S3%/}/val.jsonl"
      s3_cp_up "$WORK_ROOT/corpus/eval_prompts.jsonl" "${ONPOLICY_SAVE_S3%/}/eval_prompts.jsonl"
      s3_cp_up "$WORK_ROOT/corpus/onpolicy_stats.json" "${ONPOLICY_SAVE_S3%/}/onpolicy_stats.json"
      rm -f "$WORK_ROOT/corpus/onpolicy_train.jsonl.gz"
      echo "[step 5a/8] Saved on-policy dataset permanently to $ONPOLICY_SAVE_S3"
    fi
  fi

  # Optional English anchor replay (e.g. V2 on-policy English rollouts + val_en + eval_prompts_en for $0!)
  REPLAY_TRAIN_FILE=""
  if [ -n "$REPLAY_ONPOLICY_S3" ]; then
    echo "[step 5b-replay/8] Downloading anchor replay on-policy corpus from $REPLAY_ONPOLICY_S3 (budget=${REPLAY_TOKENS} tok)..."
    mkdir -p "$WORK_ROOT/corpus_replay"
    s3_cp_down "${REPLAY_ONPOLICY_S3%/}/onpolicy_train.jsonl.gz" "$WORK_ROOT/corpus_replay/replay_train.jsonl.gz"
    s3_cp_down "${REPLAY_ONPOLICY_S3%/}/val.jsonl" "$WORK_ROOT/corpus/val_en.jsonl"
    s3_cp_down "${REPLAY_ONPOLICY_S3%/}/eval_prompts.jsonl" "$WORK_ROOT/corpus/eval_prompts_en.jsonl"
    gunzip -f "$WORK_ROOT/corpus_replay/replay_train.jsonl.gz"
    REPLAY_TRAIN_FILE="$WORK_ROOT/corpus_replay/replay_train.jsonl"
    HAS_DUAL_VAL=1
    ls -lh "$REPLAY_TRAIN_FILE" "$WORK_ROOT/corpus/val_en.jsonl" "$WORK_ROOT/corpus/eval_prompts_en.jsonl"
  fi

  OFF_TRAIN_FILE=""
  if [ "${OFFPOLICY_TOKENS:-0}" -gt 0 ]; then
    mkdir -p "$WORK_ROOT/corpus_offpolicy"
    OFF_OK=0
    if [ -n "$OFFPOLICY_S3" ]; then
      echo "[step 5b/8] Downloading pre-staged off-policy corpus from $OFFPOLICY_S3 ..."
      s3_cp_down "$OFFPOLICY_S3" "$WORK_ROOT/corpus_offpolicy/train.jsonl.gz"
      if [[ "$OFFPOLICY_S3" == *.gz ]]; then
        gunzip -f "$WORK_ROOT/corpus_offpolicy/train.jsonl.gz"
      else
        mv "$WORK_ROOT/corpus_offpolicy/train.jsonl.gz" "$WORK_ROOT/corpus_offpolicy/train.jsonl"
      fi
      OFF_OK=1
    else
      echo "[step 5b/8] Preparing off-policy anchor corpus (${OFFPOLICY_TOKENS} tok)..."
      if python3 "$CODE_DIR/prepare_corpus.py" \
          --out-dir "$WORK_ROOT/corpus_offpolicy" \
          --max-tokens "$OFFPOLICY_TOKENS" \
          --val-tokens 32768 \
          --eval-prompts 20 \
          --seed 1042; then
        OFF_OK=1
      else
        echo "[step 5b/8] WARN: off-policy HF streaming failed; continuing without off-policy!" >&2
      fi
    fi
    if [ "$OFF_OK" -eq 1 ] && [ -s "$WORK_ROOT/corpus_offpolicy/train.jsonl" ]; then
      OFF_TRAIN_FILE="$WORK_ROOT/corpus_offpolicy/train.jsonl"
    fi
  fi

  if [ -n "$OFF_TRAIN_FILE" ] || [ -n "$REPLAY_TRAIN_FILE" ]; then
    echo "[step 5c/8] Merging & shuffling train corpus (on-policy + off-policy + anchor replay)..."
    python3 - "$WORK_ROOT/corpus/onpolicy_train.jsonl" "${OFF_TRAIN_FILE}" "${REPLAY_TRAIN_FILE}" \
      "${REPLAY_TOKENS:-0}" "$WORK_ROOT/corpus/train.jsonl" "$WORK_ROOT/corpus/corpus_stats.json" \
      "$WORK_ROOT/corpus/onpolicy_stats.json" "$WORK_ROOT/corpus_offpolicy/corpus_stats.json" "$PIPELINE_VERSION" <<'PY'
import json, os, random, sys

on_path, off_path, replay_path, replay_tok_budget_s, out_path, stats_out, on_stats_p, off_stats_p, pipe_ver = sys.argv[1:10]
replay_tok_budget = int(replay_tok_budget_s)
rng = random.Random(42)

lines = []
n_on = 0
with open(on_path, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            lines.append(line)
            n_on += 1

n_off = 0
if off_path and os.path.exists(off_path):
    with open(off_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                lines.append(line)
                n_off += 1

n_replay = 0
replay_toks_used = 0
if replay_path and os.path.exists(replay_path):
    r_lines = [l for l in open(replay_path, "r", encoding="utf-8") if l.strip()]
    rng.shuffle(r_lines)
    for l in r_lines:
        if replay_tok_budget > 0 and replay_toks_used >= replay_tok_budget:
            break
        try:
            obj = json.loads(l)
            dt = int(obj.get("prompt_tokens", 0)) + int(obj.get("completion_tokens", 0))
            if dt <= 0:
                dt = max(1, len(obj.get("text", "")) // 4)
        except Exception:
            dt = 512
        lines.append(l)
        n_replay += 1
        replay_toks_used += dt

rng.shuffle(lines)
with open(out_path, "w", encoding="utf-8") as f:
    f.writelines(lines)

on_stats = json.load(open(on_stats_p)) if os.path.exists(on_stats_p) else {}
off_stats = json.load(open(off_stats_p)) if os.path.exists(off_stats_p) else {}
merged = {
    "pipeline": pipe_ver,
    "train_docs_total": len(lines),
    "train_docs_onpolicy": n_on,
    "train_docs_offpolicy": n_off,
    "train_docs_replay": n_replay,
    "replay_tokens_used": replay_toks_used,
    "onpolicy_stats": on_stats,
    "offpolicy_stats": off_stats,
}
with open(stats_out, "w", encoding="utf-8") as f:
    json.dump(merged, f, indent=2)
print(
    f"[corpus] merged {pipe_ver} train.jsonl: {n_on:,} on-policy + {n_off:,} off-policy + "
    f"{n_replay:,} replay ({replay_toks_used:,} tok) = {len(lines):,} docs",
    flush=True,
)
PY
  else
    cp -f "$WORK_ROOT/corpus/onpolicy_train.jsonl" "$WORK_ROOT/corpus/train.jsonl"
    cp -f "$WORK_ROOT/corpus/onpolicy_stats.json" "$WORK_ROOT/corpus/corpus_stats.json" 2>/dev/null || true
  fi
else
  echo "[step 5/8] Preparing balanced distillation corpus (v1)..."
  python3 "$CODE_DIR/prepare_corpus.py" \
    --out-dir "$WORK_ROOT/corpus" \
    --max-tokens "$MAX_TOKENS" \
    --val-tokens "$VAL_TOKENS" \
    --eval-prompts 40 \
    --seed 42
fi

# ----------------------------------------------------------------------------
# Step 6: Parallel 4-GPU teacher extraction (val + train shards)
# ----------------------------------------------------------------------------
echo "[step 6/8] Extracting teacher h_nextn & exact top-$TOP_K probs across $N_GPUS GPUs (batch_seqs=$BATCH_SEQS)..."

VAL_SEQS=$(( (VAL_TOKENS + SEQ_LEN - 1) / SEQ_LEN ))
CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
  --mode extract \
  -m "$TARGET_GGUF" \
  --input-jsonl "$WORK_ROOT/corpus/val.jsonl" \
  --out-dir "$WORK_ROOT/shards_val" \
  --seq-len "$SEQ_LEN" \
  --top-k "$TOP_K" \
  --chunk-seqs 256 \
  --batch-seqs "$BATCH_SEQS" \
  --max-seqs "$VAL_SEQS" \
  --shard-idx 0 \
  --num-shards 1 \
  --n-gpu-layers 999 \
  --threads 12

if [ "$HAS_DUAL_VAL" -eq 1 ] && [ -s "$WORK_ROOT/corpus/val_en.jsonl" ]; then
  mkdir -p "$WORK_ROOT/shards_val_en"
  echo "[step 6/8] Extracting English anchor validation shards (val_en.jsonl, $VAL_SEQS seqs)..."
  CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
    --mode extract \
    -m "$TARGET_GGUF" \
    --input-jsonl "$WORK_ROOT/corpus/val_en.jsonl" \
    --out-dir "$WORK_ROOT/shards_val_en" \
    --seq-len "$SEQ_LEN" \
    --top-k "$TOP_K" \
    --chunk-seqs 256 \
    --batch-seqs "$BATCH_SEQS" \
    --max-seqs "$VAL_SEQS" \
    --shard-idx 0 \
    --num-shards 1 \
    --n-gpu-layers 999 \
    --threads 12
fi

TOTAL_TRAIN_SEQS=$(( (MAX_TOKENS + SEQ_LEN - 1) / SEQ_LEN ))
SEQS_PER_SHARD=$(( (TOTAL_TRAIN_SEQS + N_GPUS - 1) / N_GPUS ))
THREADS_PER_WORKER=$(( N_CPUS / N_GPUS ))
if [ "$THREADS_PER_WORKER" -gt 12 ]; then THREADS_PER_WORKER=12; fi
if [ "$THREADS_PER_WORKER" -lt 4 ]; then THREADS_PER_WORKER=4; fi

echo "[extract] launching $N_GPUS parallel workers: $SEQS_PER_SHARD seqs/GPU ($TOTAL_TRAIN_SEQS total), batch_seqs=$BATCH_SEQS, $THREADS_PER_WORKER threads/worker"
PIDS=()
for (( g=0; g<N_GPUS; g++ )); do
  CUDA_VISIBLE_DEVICES="$g" "$TEACHER_BIN" \
    --mode extract \
    -m "$TARGET_GGUF" \
    --input-jsonl "$WORK_ROOT/corpus/train.jsonl" \
    --out-dir "$WORK_ROOT/shards_train" \
    --seq-len "$SEQ_LEN" \
    --top-k "$TOP_K" \
    --chunk-seqs 256 \
    --batch-seqs "$BATCH_SEQS" \
    --max-seqs "$SEQS_PER_SHARD" \
    --shard-idx "$g" \
    --num-shards "$N_GPUS" \
    --n-gpu-layers 999 \
    --threads "$THREADS_PER_WORKER" &
  PIDS+=($!)
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    echo "[extract] ERROR: worker pid=$pid failed!" >&2
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  exit 1
fi
du -sh "$WORK_ROOT/shards_train" "$WORK_ROOT/shards_val"

# ----------------------------------------------------------------------------
# Step 7: Multi-GPU PyTorch DDP distillation training + GGUF export
# ----------------------------------------------------------------------------
echo "[step 7/8] Running $N_GPUS-GPU PyTorch DDP MTP distillation (init=$INIT_MTP_GGUF)..."
EXTRA_TRAIN_ARGS=(
  --lm-chunk-size "$LM_CHUNK_SIZE"
  --jsd-weight "$JSD_WEIGHT"
  --sampler-blend "$SAMPLER_BLEND"
  --sampler-top-k "$SAMPLER_TOP_K"
  --sampler-top-p "$SAMPLER_TOP_P"
)
if [ "$UNFREEZE_LM_HEAD" = "1" ] || [ "$UNFREEZE_LM_HEAD" = "true" ]; then
  EXTRA_TRAIN_ARGS+=(--unfreeze-lm-head --lm-head-lr-scale "$LM_HEAD_LR_SCALE")
fi
if [ "$SAVE_EVERY_EVAL" = "1" ] || [ "$SAVE_EVERY_EVAL" = "true" ]; then
  EXTRA_TRAIN_ARGS+=(--save-every-eval)
fi
if [ -n "$S3_CKPT_PREFIX" ]; then
  EXTRA_TRAIN_ARGS+=(--s3-ckpt-prefix "$S3_CKPT_PREFIX")
fi
if [ "$HAS_DUAL_VAL" -eq 1 ] && [ -d "$WORK_ROOT/shards_val_en" ]; then
  EXTRA_TRAIN_ARGS+=(--val-subset "ko=$WORK_ROOT/shards_val" --val-subset "en=$WORK_ROOT/shards_val_en")
fi

torchrun --standalone --nproc_per_node="$N_GPUS" \
  "$CODE_DIR/train_mtp.py" \
  --mtp-gguf "$INIT_MTP_GGUF" \
  --train-dir "$WORK_ROOT/shards_train" \
  --val-dir "$WORK_ROOT/shards_val" \
  --out-gguf "$DISTILLED_MTP_GGUF" \
  --work-dir "$WORK_ROOT/train_work" \
  --epochs "$EPOCHS" \
  --max-steps "$MAX_STEPS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LR" \
  --h-loss-weight "$H_LOSS_WEIGHT" \
  --eval-every "$EVAL_EVERY" \
  --num-workers 2 \
  "${EXTRA_TRAIN_ARGS[@]}"

ls -lh "$DISTILLED_MTP_GGUF"

# ----------------------------------------------------------------------------
# Step 8: Evaluation on L40S (3-way Stock vs v1 vs v2 when warm-started, else 2-way)
# ----------------------------------------------------------------------------
echo "[step 8/8] Evaluating MTP heads on L40S..."

# 8a. Direct 40-prompt greedy + probabilistic acceptance eval via teacher_extract --mode eval
CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
  --mode eval \
  -m "$TARGET_GGUF" \
  -md "$STOCK_MTP_GGUF" \
  --input-jsonl "$WORK_ROOT/corpus/eval_prompts.jsonl" \
  --n-prompts 40 \
  --max-tokens 128 \
  --n-draft 4 \
  --p-min 0.6 \
  --n-gpu-layers 999 \
  --out "$WORK_ROOT/eval/eval_stock.json"

if [ -n "$V1_MTP_GGUF" ] && [ -f "$V1_MTP_GGUF" ]; then
  CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
    --mode eval \
    -m "$TARGET_GGUF" \
    -md "$V1_MTP_GGUF" \
    --input-jsonl "$WORK_ROOT/corpus/eval_prompts.jsonl" \
    --n-prompts 40 \
    --max-tokens 128 \
    --n-draft 4 \
    --p-min 0.6 \
    --n-gpu-layers 999 \
    --out "$WORK_ROOT/eval/eval_v1.json"
fi

CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
  --mode eval \
  -m "$TARGET_GGUF" \
  -md "$DISTILLED_MTP_GGUF" \
  --input-jsonl "$WORK_ROOT/corpus/eval_prompts.jsonl" \
  --n-prompts 40 \
  --max-tokens 128 \
  --n-draft 4 \
  --p-min 0.6 \
  --n-gpu-layers 999 \
  --out "$WORK_ROOT/eval/eval_distilled.json"

# Optional English anchor 40-prompt eval (when dual KO + EN val is active)
if [ "$HAS_DUAL_VAL" -eq 1 ] && [ -s "$WORK_ROOT/corpus/eval_prompts_en.jsonl" ]; then
  echo "[step 8/8] Evaluating English anchor 40 prompts (Stock vs Warm-Start vs Distilled)..."
  CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
    --mode eval \
    -m "$TARGET_GGUF" \
    -md "$STOCK_MTP_GGUF" \
    --input-jsonl "$WORK_ROOT/corpus/eval_prompts_en.jsonl" \
    --n-prompts 40 \
    --max-tokens 128 \
    --n-draft 4 \
    --p-min 0.6 \
    --n-gpu-layers 999 \
    --out "$WORK_ROOT/eval/eval_en_stock.json"

  if [ -n "$V1_MTP_GGUF" ] && [ -f "$V1_MTP_GGUF" ]; then
    CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
      --mode eval \
      -m "$TARGET_GGUF" \
      -md "$V1_MTP_GGUF" \
      --input-jsonl "$WORK_ROOT/corpus/eval_prompts_en.jsonl" \
      --n-prompts 40 \
      --max-tokens 128 \
      --n-draft 4 \
      --p-min 0.6 \
      --n-gpu-layers 999 \
      --out "$WORK_ROOT/eval/eval_en_warmstart.json"
  fi

  CUDA_VISIBLE_DEVICES=0 "$TEACHER_BIN" \
    --mode eval \
    -m "$TARGET_GGUF" \
    -md "$DISTILLED_MTP_GGUF" \
    --input-jsonl "$WORK_ROOT/corpus/eval_prompts_en.jsonl" \
    --n-prompts 40 \
    --max-tokens 128 \
    --n-draft 4 \
    --p-min 0.6 \
    --n-gpu-layers 999 \
    --out "$WORK_ROOT/eval/eval_en_distilled.json"
fi

# 8b. End-to-end llama-server + bench_spec_fixed.py + optional bench_translate.py
if [ -f "$CODE_DIR/bench_spec_fixed.py" ]; then
  BENCH_COPY="$WORK_ROOT/eval/bench_spec_fixed.py"
  cp "$CODE_DIR/bench_spec_fixed.py" "$BENCH_COPY"
  # Patch local Mac ROOT path so EDIT_SRC resolves to the cloned llama.cpp on SageMaker
  python3 - "$BENCH_COPY" "$LLAMA_DIR/gguf-py/gguf/lazy.py" <<'PY'
import sys
p, lazy_py = sys.argv[1], sys.argv[2]
txt = open(p).read()
txt = txt.replace('EDIT_SRC = os.path.join(ROOT, "vendor/llama.cpp/gguf-py/gguf/lazy.py")', f'EDIT_SRC = {lazy_py!r}')
open(p, "w").write(txt)
PY

  run_server_bench() {
    local label="$1"
    local mtp_file="$2"
    local out_jsonl="$3"
    local out_tr_json="${4:-}"
    local port=8096
    local srv_log="$WORK_ROOT/eval/server_${label}.log"

    CUDA_VISIBLE_DEVICES=0 "$LLAMA_DIR/build/bin/llama-server" \
      -m "$TARGET_GGUF" \
      -md "$mtp_file" \
      --host 127.0.0.1 --port "$port" \
      -c 16384 -np 1 \
      -ngl 999 -fa on -ctk f16 -ctv f16 \
      -b 2048 -ub 1024 --lazy-mode on \
      --spec-type draft-mtp \
      --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
      --jinja --reasoning-format deepseek \
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
      >"$srv_log" 2>&1 &
    local spid=$!

    local ready=0
    for _ in $(seq 1 120); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        ready=1
        break
      fi
      if ! kill -0 "$spid" 2>/dev/null; then
        echo "[bench] ERROR: llama-server ($label) exited early; tail:" >&2
        tail -n 40 "$srv_log" >&2 || true
        break
      fi
      sleep 1
    done

    if [ "$ready" -eq 1 ]; then
      python3 "$BENCH_COPY" \
        --url "http://127.0.0.1:${port}" \
        --gen 256 \
        --temps 0.0 1.0 \
        --tasks think prose write \
        --label "$label" | tee "$out_jsonl"
      if [ -n "$out_tr_json" ] && [ -f "$CODE_DIR/bench_translate.py" ]; then
        python3 "$CODE_DIR/bench_translate.py" \
          --url "http://127.0.0.1:${port}" \
          --label "$label" \
          --temp 0.7 --top-p 0.8 --thinking off --no-cache --warmup \
          | tee "$out_tr_json"
      fi
    fi

    kill "$spid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true
  }

  run_server_bench "stock" "$STOCK_MTP_GGUF" "$WORK_ROOT/eval/bench_stock.jsonl" "$WORK_ROOT/eval/translate_stock.json"
  if [ -n "$V1_MTP_GGUF" ] && [ -f "$V1_MTP_GGUF" ]; then
    run_server_bench "warmstart" "$V1_MTP_GGUF" "$WORK_ROOT/eval/bench_v1.jsonl" "$WORK_ROOT/eval/translate_v1.json"
    run_server_bench "distilled" "$DISTILLED_MTP_GGUF" "$WORK_ROOT/eval/bench_distilled.jsonl" "$WORK_ROOT/eval/translate_distilled.json"
  else
    run_server_bench "distilled" "$DISTILLED_MTP_GGUF" "$WORK_ROOT/eval/bench_distilled.jsonl" "$WORK_ROOT/eval/translate_distilled.json"
  fi
fi

# Combine all evaluation results into a single eval_report.json
python3 - "$WORK_ROOT" "$MODEL_OUT_DIR/eval_report.json" "$PIPELINE_VERSION" <<'PY'
import json, os, sys

work_root, out_path, pipeline_ver = sys.argv[1], sys.argv[2], sys.argv[3]

def load_json(p):
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None

def load_jsonl(p):
    if not os.path.exists(p):
        return []
    rows = []
    for line in open(p):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows

train_metrics = load_jsonl(os.path.join(work_root, "train_work/train_metrics.jsonl"))
eval_points = [r for r in train_metrics if r.get("type") == "eval"]

report = {
    "pipeline_version": pipeline_ver,
    "eval_40prompts_stock": load_json(os.path.join(work_root, "eval/eval_stock.json")),
    "eval_40prompts_warmstart": load_json(os.path.join(work_root, "eval/eval_v1.json")),
    "eval_40prompts_distilled": load_json(os.path.join(work_root, "eval/eval_distilled.json")),
    "eval_40prompts_en_stock": load_json(os.path.join(work_root, "eval/eval_en_stock.json")),
    "eval_40prompts_en_warmstart": load_json(os.path.join(work_root, "eval/eval_en_warmstart.json")),
    "eval_40prompts_en_distilled": load_json(os.path.join(work_root, "eval/eval_en_distilled.json")),
    "translate_bench_stock": load_json(os.path.join(work_root, "eval/translate_stock.json")),
    "translate_bench_warmstart": load_json(os.path.join(work_root, "eval/translate_v1.json")),
    "translate_bench_distilled": load_json(os.path.join(work_root, "eval/translate_distilled.json")),
    "server_bench_stock": load_jsonl(os.path.join(work_root, "eval/bench_stock.jsonl")),
    "server_bench_warmstart": load_jsonl(os.path.join(work_root, "eval/bench_v1.jsonl")),
    "server_bench_distilled": load_jsonl(os.path.join(work_root, "eval/bench_distilled.jsonl")),
    "val_baseline_step0": eval_points[0] if eval_points else None,
    "val_final": eval_points[-1] if eval_points else None,
    "val_best": min(eval_points, key=lambda r: r.get("weighted_loss", 1e9)) if eval_points else None,
    "corpus_stats": load_json(os.path.join(work_root, "corpus/corpus_stats.json")),
}

with open(out_path, "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print("[report] wrote", out_path)
summary = {
    "40p_primary_stock_prob": (report["eval_40prompts_stock"] or {}).get("probabilistic"),
    "40p_primary_warmstart_prob": (report["eval_40prompts_warmstart"] or {}).get("probabilistic"),
    "40p_primary_distilled_prob": (report["eval_40prompts_distilled"] or {}).get("probabilistic"),
    "40p_en_warmstart_prob": (report["eval_40prompts_en_warmstart"] or {}).get("probabilistic"),
    "40p_en_distilled_prob": (report["eval_40prompts_en_distilled"] or {}).get("probabilistic"),
    "translate_warmstart": (report["translate_bench_warmstart"] or {}).get("by_dst"),
    "translate_distilled": (report["translate_bench_distilled"] or {}).get("by_dst"),
}
print(json.dumps({k: v for k, v in summary.items() if v is not None}, indent=2, ensure_ascii=False))
PY

# ----------------------------------------------------------------------------
# Step 9: Stage final artifacts in /opt/ml/model for SageMaker S3 upload
# ----------------------------------------------------------------------------
echo "[step 9/9] Copying final distilled GGUF & reports to $MODEL_OUT_DIR..."
cp -f "$DISTILLED_MTP_GGUF" "$MODEL_OUT_DIR/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf"
cp -f "$WORK_ROOT/train_work/train_metrics.jsonl" "$MODEL_OUT_DIR/train_metrics.jsonl" 2>/dev/null || true
ls -lh "$MODEL_OUT_DIR"

echo "[sagemaker] ALL DONE at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
