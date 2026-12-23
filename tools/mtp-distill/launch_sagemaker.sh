#!/usr/bin/env bash
# Package tools/mtp-distill + scripts/bench_spec_fixed.py + config.env, upload to S3,
# and launch an AWS SageMaker training job on ml.g6e.12xlarge (4x L40S, 192 GB VRAM).
#
# Usage:
#   ./launch_sagemaker.sh [--v2] [--smoke-test] [--dry-run] [--job-name NAME]
#                         [--max-tokens N] [--epochs N] [--lr LR]
#                         [--max-runtime-sec SEC]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

REGION="${AWS_REGION:-us-east-1}"
BUCKET="${S3_BUCKET:-qwen4-mtp-distill-733136826454}"
ROLE_ARN="arn:aws:iam::733136826454:role/SageMakerQwen4DistillRole"
IMAGE_URI="763104351884.dkr.ecr.${REGION}.amazonaws.com/pytorch-training:2.8.0-gpu-py312-cu129-ubuntu22.04-sagemaker-v1.35"
INSTANCE_TYPE="ml.g6e.12xlarge"
VOLUME_GB=600

# Defaults (v1 16M-token distillation run; 4h hard safety cap; pass --v2 for V2 Phase 1 pipeline)
TS="$(date -u +%Y%m%d-%H%M%S)"
PIPELINE_VERSION="v1"
JOB_NAME="qwen4-mtp-distill-${TS}"
WARM_START_S3=""
PROMPTS_S3=""
OFFPOLICY_S3=""
ONPOLICY_S3=""
ONPOLICY_SAVE_S3=""
REPLAY_ONPOLICY_S3=""
REPLAY_TOKENS=0
NO_BUILTIN_PROMPTS=0
THINKING_RATIO="0.60"
ONPOLICY_CONCURRENCY=24
ONPOLICY_TOKENS=0
OFFPOLICY_TOKENS=0
MAX_TOKENS=16000000
VAL_TOKENS=256000
BATCH_SEQS=1
EPOCHS=2
MAX_STEPS=0
BATCH_SIZE=2
GRAD_ACCUM=4
LM_CHUNK_SIZE=256
LR="5e-5"
JSD_WEIGHT="0.0"
SAMPLER_BLEND="0.0"
SAMPLER_TOP_K=20
SAMPLER_TOP_P="0.95"
UNFREEZE_LM_HEAD=0
LM_HEAD_LR_SCALE="0.25"
SAVE_EVERY_EVAL=0
S3_CKPT_PREFIX=""
EVAL_EVERY=100
MAX_RUNTIME_SEC=14400
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --v2)
      PIPELINE_VERSION="v2"
      JOB_NAME="qwen4-mtp-distill-v2-${TS}"
      VOLUME_GB=900
      MAX_RUNTIME_SEC=21600
      WARM_START_S3="s3://${BUCKET}/output/qwen4-mtp-distill-20261220-171827/output/model.tar.gz"
      PROMPTS_S3="s3://${BUCKET}/datasets/v2-inputs/prompts_pool.jsonl.gz"
      OFFPOLICY_S3="s3://${BUCKET}/datasets/v2-inputs/offpolicy_train.jsonl.gz"
      ONPOLICY_SAVE_S3="s3://${BUCKET}/datasets/onpolicy-v2"
      ONPOLICY_CONCURRENCY=24
      ONPOLICY_TOKENS=14000000
      OFFPOLICY_TOKENS=12000000
      MAX_TOKENS=26000000
      VAL_TOKENS=300000
      BATCH_SEQS=4
      BATCH_SIZE=2
      GRAD_ACCUM=4
      LM_CHUNK_SIZE=256
      LR="4e-5"
      EPOCHS=2
      UNFREEZE_LM_HEAD=0
      LM_HEAD_LR_SCALE="0.25"
      JSD_WEIGHT="0.35"
      SAMPLER_BLEND="0.65"
      SAMPLER_TOP_K=20
      SAMPLER_TOP_P="0.95"
      SAVE_EVERY_EVAL=1
      EVAL_EVERY=100
      shift
      ;;
    --v3-ko)
      PIPELINE_VERSION="v3"
      JOB_NAME="qwen4-mtp-distill-v3-ko-${TS}"
      VOLUME_GB=900
      MAX_RUNTIME_SEC=25200
      WARM_START_S3="s3://${BUCKET}/warm-start/mtp-v2-Q8_0.gguf"
      PROMPTS_S3="s3://${BUCKET}/datasets/v3-ko-inputs/ko_prompts_pool.jsonl.gz"
      OFFPOLICY_S3="s3://${BUCKET}/datasets/v3-ko-inputs/ko_offpolicy_train.jsonl.gz"
      REPLAY_ONPOLICY_S3="s3://${BUCKET}/datasets/onpolicy-v2"
      REPLAY_TOKENS=10000000
      ONPOLICY_SAVE_S3="s3://${BUCKET}/datasets/onpolicy-v3-ko"
      NO_BUILTIN_PROMPTS=1
      THINKING_RATIO="0.50"
      ONPOLICY_CONCURRENCY=24
      ONPOLICY_TOKENS=14000000
      OFFPOLICY_TOKENS=4000000
      MAX_TOKENS=28000000
      VAL_TOKENS=300000
      BATCH_SEQS=4
      BATCH_SIZE=4
      GRAD_ACCUM=2
      LM_CHUNK_SIZE=384
      LR="3.5e-5"
      EPOCHS=2
      MAX_STEPS=2600
      UNFREEZE_LM_HEAD=0
      LM_HEAD_LR_SCALE="0.25"
      JSD_WEIGHT="0.35"
      SAMPLER_BLEND="0.65"
      SAMPLER_TOP_K=20
      SAMPLER_TOP_P="0.95"
      SAVE_EVERY_EVAL=1
      EVAL_EVERY=150
      shift
      ;;
    --smoke-test)
      JOB_NAME="qwen4-mtp-smoke-${TS}"
      MAX_TOKENS=2000000
      VAL_TOKENS=65536
      EPOCHS=1
      MAX_STEPS=80
      EVAL_EVERY=40
      MAX_RUNTIME_SEC=3600
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --job-name)         JOB_NAME="$2"; shift 2 ;;
    --instance-type)    INSTANCE_TYPE="$2"; shift 2 ;;
    --warm-start-s3)    WARM_START_S3="$2"; shift 2 ;;
    --prompts-s3)       PROMPTS_S3="$2"; shift 2 ;;
    --offpolicy-s3)     OFFPOLICY_S3="$2"; shift 2 ;;
    --onpolicy-s3)      ONPOLICY_S3="$2"; shift 2 ;;
    --onpolicy-save-s3) ONPOLICY_SAVE_S3="$2"; shift 2 ;;
    --replay-onpolicy-s3) REPLAY_ONPOLICY_S3="$2"; shift 2 ;;
    --replay-tokens)    REPLAY_TOKENS="$2"; shift 2 ;;
    --no-builtin-prompts) NO_BUILTIN_PROMPTS="$2"; shift 2 ;;
    --thinking-ratio)   THINKING_RATIO="$2"; shift 2 ;;
    --onpolicy-concurrency) ONPOLICY_CONCURRENCY="$2"; shift 2 ;;
    --onpolicy-tokens)  ONPOLICY_TOKENS="$2"; shift 2 ;;
    --offpolicy-tokens) OFFPOLICY_TOKENS="$2"; shift 2 ;;
    --max-tokens)       MAX_TOKENS="$2"; shift 2 ;;
    --val-tokens)       VAL_TOKENS="$2"; shift 2 ;;
    --batch-seqs)       BATCH_SEQS="$2"; shift 2 ;;
    --epochs)           EPOCHS="$2"; shift 2 ;;
    --max-steps)        MAX_STEPS="$2"; shift 2 ;;
    --batch-size)       BATCH_SIZE="$2"; shift 2 ;;
    --grad-accum)       GRAD_ACCUM="$2"; shift 2 ;;
    --lm-chunk-size)    LM_CHUNK_SIZE="$2"; shift 2 ;;
    --lr)               LR="$2"; shift 2 ;;
    --jsd-weight)       JSD_WEIGHT="$2"; shift 2 ;;
    --sampler-blend)    SAMPLER_BLEND="$2"; shift 2 ;;
    --unfreeze-lm-head) UNFREEZE_LM_HEAD="$2"; shift 2 ;;
    --lm-head-lr-scale) LM_HEAD_LR_SCALE="$2"; shift 2 ;;
    --s3-ckpt-prefix)   S3_CKPT_PREFIX="$2"; shift 2 ;;
    --eval-every)       EVAL_EVERY="$2"; shift 2 ;;
    --volume-gb)        VOLUME_GB="$2"; shift 2 ;;
    --max-runtime-sec)  MAX_RUNTIME_SEC="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if { [ "$PIPELINE_VERSION" = "v2" ] || [ "$PIPELINE_VERSION" = "v3" ]; } && [ -z "$S3_CKPT_PREFIX" ]; then
  S3_CKPT_PREFIX="s3://${BUCKET}/checkpoints/${JOB_NAME}"
fi

# Verify all required source files exist before packaging
REQUIRED_FILES=(
  "$SCRIPT_DIR/gguf_io.py"
  "$SCRIPT_DIR/mtp_model.py"
  "$SCRIPT_DIR/test_parity.py"
  "$SCRIPT_DIR/teacher_extract.cpp"
  "$SCRIPT_DIR/build_extractor.sh"
  "$SCRIPT_DIR/prepare_corpus.py"
  "$SCRIPT_DIR/generate_onpolicy.py"
  "$SCRIPT_DIR/train_mtp.py"
  "$SCRIPT_DIR/entry.py"
  "$SCRIPT_DIR/sagemaker_entry.sh"
  "$REPO_ROOT/config.env"
  "$REPO_ROOT/scripts/bench_spec_fixed.py"
  "$REPO_ROOT/bench/translate/bench_translate.py"
)
for f in "${REQUIRED_FILES[@]}"; do
  if [ ! -f "$f" ]; then
    echo "ERROR: missing required file: $f" >&2
    exit 1
  fi
done

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

cp "$SCRIPT_DIR/entry.py" \
   "$SCRIPT_DIR/gguf_io.py" \
   "$SCRIPT_DIR/mtp_model.py" \
   "$SCRIPT_DIR/test_parity.py" \
   "$SCRIPT_DIR/teacher_extract.cpp" \
   "$SCRIPT_DIR/build_extractor.sh" \
   "$SCRIPT_DIR/prepare_corpus.py" \
   "$SCRIPT_DIR/generate_onpolicy.py" \
   "$SCRIPT_DIR/train_mtp.py" \
   "$SCRIPT_DIR/sagemaker_entry.sh" \
   "$REPO_ROOT/config.env" \
   "$REPO_ROOT/scripts/bench_spec_fixed.py" \
   "$REPO_ROOT/bench/translate/bench_translate.py" \
   "$STAGE_DIR/"

chmod +x "$STAGE_DIR/entry.py" "$STAGE_DIR/sagemaker_entry.sh" "$STAGE_DIR/build_extractor.sh" "$STAGE_DIR/generate_onpolicy.py"

TAR_NAME="sourcedir-${JOB_NAME}.tar.gz"
TAR_LOCAL="$STAGE_DIR/$TAR_NAME"
tar -C "$STAGE_DIR" -czf "$TAR_LOCAL" \
  entry.py \
  gguf_io.py \
  mtp_model.py \
  test_parity.py \
  teacher_extract.cpp \
  build_extractor.sh \
  prepare_corpus.py \
  generate_onpolicy.py \
  train_mtp.py \
  sagemaker_entry.sh \
  config.env \
  bench_spec_fixed.py \
  bench_translate.py

S3_CODE_URI="s3://${BUCKET}/code/${TAR_NAME}"
S3_OUT_URI="s3://${BUCKET}/output/"

echo "[launch] packaged $TAR_NAME ($(du -h "$TAR_LOCAL" | awk '{print $1}'))"
echo "[launch] pipeline        = $PIPELINE_VERSION"
echo "[launch] job_name        = $JOB_NAME"
echo "[launch] instance        = $INSTANCE_TYPE (volume=${VOLUME_GB} GB, max_runtime=${MAX_RUNTIME_SEC}s)"
echo "[launch] image           = $IMAGE_URI"
echo "[launch] code_uri        = $S3_CODE_URI"
echo "[launch] output_uri      = $S3_OUT_URI"
echo "[launch] warm_start_s3   = ${WARM_START_S3:-none}"
echo "[launch] hyperparams     = max_tokens=$MAX_TOKENS (on=$ONPOLICY_TOKENS off=$OFFPOLICY_TOKENS) val=$VAL_TOKENS batch_seqs=$BATCH_SEQS epochs=$EPOCHS max_steps=$MAX_STEPS bs=$BATCH_SIZE accum=$GRAD_ACCUM lm_chunk=$LM_CHUNK_SIZE lr=$LR jsd=$JSD_WEIGHT blend=$SAMPLER_BLEND unfreeze_lm=$UNFREEZE_LM_HEAD"

HP_JSON="$(python3 - <<PY
import json
hp = {
    "sagemaker_program": "entry.py",
    "sagemaker_submit_directory": "${S3_CODE_URI}",
    "sagemaker_region": "${REGION}",
    "pipeline_version": "${PIPELINE_VERSION}",
    "onpolicy_concurrency": "${ONPOLICY_CONCURRENCY}",
    "onpolicy_tokens": "${ONPOLICY_TOKENS}",
    "offpolicy_tokens": "${OFFPOLICY_TOKENS}",
    "replay_tokens": "${REPLAY_TOKENS}",
    "no_builtin_prompts": "${NO_BUILTIN_PROMPTS}",
    "thinking_ratio": "${THINKING_RATIO}",
    "max_tokens": "${MAX_TOKENS}",
    "val_tokens": "${VAL_TOKENS}",
    "batch_seqs": "${BATCH_SEQS}",
    "epochs": "${EPOCHS}",
    "max_steps": "${MAX_STEPS}",
    "batch_size": "${BATCH_SIZE}",
    "grad_accum": "${GRAD_ACCUM}",
    "lm_chunk_size": "${LM_CHUNK_SIZE}",
    "lr": "${LR}",
    "jsd_weight": "${JSD_WEIGHT}",
    "sampler_blend": "${SAMPLER_BLEND}",
    "sampler_top_k": "${SAMPLER_TOP_K}",
    "sampler_top_p": "${SAMPLER_TOP_P}",
    "unfreeze_lm_head": "${UNFREEZE_LM_HEAD}",
    "lm_head_lr_scale": "${LM_HEAD_LR_SCALE}",
    "save_every_eval": "${SAVE_EVERY_EVAL}",
    "eval_every": "${EVAL_EVERY}",
}
if "${WARM_START_S3}":
    hp["warm_start_s3"] = "${WARM_START_S3}"
if "${PROMPTS_S3}":
    hp["prompts_s3"] = "${PROMPTS_S3}"
if "${OFFPOLICY_S3}":
    hp["offpolicy_s3"] = "${OFFPOLICY_S3}"
if "${ONPOLICY_S3}":
    hp["onpolicy_s3"] = "${ONPOLICY_S3}"
if "${ONPOLICY_SAVE_S3}":
    hp["onpolicy_save_s3"] = "${ONPOLICY_SAVE_S3}"
if "${REPLAY_ONPOLICY_S3}":
    hp["replay_onpolicy_s3"] = "${REPLAY_ONPOLICY_S3}"
if "${S3_CKPT_PREFIX}":
    hp["s3_ckpt_prefix"] = "${S3_CKPT_PREFIX}"
print(json.dumps(hp, indent=2))
PY
)"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[dry-run] Skipping S3 upload and SageMaker job submission."
  echo "[dry-run] Tarball contents:"
  tar -tzf "$TAR_LOCAL"
  echo "[dry-run] HyperParameters:"
  echo "$HP_JSON"
  exit 0
fi

echo "[launch] uploading code tarball to $S3_CODE_URI ..."
aws s3 cp --region "$REGION" "$TAR_LOCAL" "$S3_CODE_URI"

echo "[launch] submitting SageMaker training job $JOB_NAME ..."
aws sagemaker create-training-job \
  --region "$REGION" \
  --training-job-name "$JOB_NAME" \
  --role-arn "$ROLE_ARN" \
  --algorithm-specification "TrainingImage=${IMAGE_URI},TrainingInputMode=File" \
  --resource-config "InstanceType=${INSTANCE_TYPE},InstanceCount=1,VolumeSizeInGB=${VOLUME_GB}" \
  --stopping-condition "MaxRuntimeInSeconds=${MAX_RUNTIME_SEC}" \
  --output-data-config "S3OutputPath=${S3_OUT_URI}" \
  --hyper-parameters "$HP_JSON"

cat <<EOF

[launch] SUBMITTED: ${JOB_NAME}

Monitor status:
  aws sagemaker describe-training-job --region ${REGION} --training-job-name ${JOB_NAME} \\
    --query '{Status:TrainingJobStatus,Secondary:SecondaryStatus,BillableSec:BillableTimeInSeconds,Failure:FailureReason}'

Stream logs (once InProgress):
  aws logs tail /aws/sagemaker/TrainingJobs --region ${REGION} --log-stream-name-prefix ${JOB_NAME} --follow

Stop early (if needed):
  aws sagemaker stop-training-job --region ${REGION} --training-job-name ${JOB_NAME}

Download final model + eval_report.json when Completed:
  aws s3 cp --region ${REGION} s3://${BUCKET}/output/${JOB_NAME}/output/model.tar.gz ./model-${JOB_NAME}.tar.gz
EOF
