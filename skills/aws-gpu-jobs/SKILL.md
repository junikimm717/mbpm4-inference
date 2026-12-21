---
name: aws-gpu-jobs
description: Launch, monitor, debug, and harvest remote GPU training/distillation jobs on AWS SageMaker (4x L40S) safely and cost-effectively. Use before running any cloud GPU job, scaling datasets, or modifying tools/mtp-distill/.
---

# Remote GPU jobs on AWS (SageMaker)

Use AWS SageMaker training jobs (auto-terminating, no idle EC2 risk) for heavy GPU workloads such as
MTP drafter distillation (`tools/mtp-distill/`). All account-specific identifiers (bucket, IAM role,
DLC image) are kept in `tools/mtp-distill/launch_sagemaker.sh` — never put personal details in
external requests or public commits.

## 1. Compute & Budget Rules
- **Default instance:** `ml.g6e.12xlarge` (4× NVIDIA L40S, 192 GB VRAM total, ~$9.70/hr in `us-east-1`,
  live SageMaker quota = `1`; `ml.g6e.2xlarge` 1× L40S also has live quota = `1`).
- **Always enforce a hard runtime cap:** `--stopping-condition MaxRuntimeInSeconds=...` (e.g. `14400`
  for v1, `21600` for v2) so a hang can never burn unlimited credits.
- **Respect the user's stated budget:** estimate cost (`hours × $9.70`) before launching and keep a
  reserve for follow-up phases instead of spending everything in one shot.
- **Check active jobs before & after:** live quota is `1`, so wait until any previous/stopped job
  reaches `Stopped` before submitting a new one, and verify `[]` when done:
  ```sh
  aws sagemaker list-training-jobs --region us-east-1 --status-equals InProgress \
    --query 'TrainingJobSummaries[].TrainingJobName'
  ```

## 2. Pre-Flight Checks (Before Spending $1)
Run every local verification check before submitting a cloud job:
1. **Syntax & packaging:** `bash -n tools/mtp-distill/sagemaker_entry.sh`, `python3 -m py_compile ...`,
   and `./tools/mtp-distill/launch_sagemaker.sh [--v2] --dry-run`.
2. **Unit & autograd self-tests:** `train_mtp.py --self-test` (checks exact `ChunkedSparseCE+JSD`,
   `grad_x`, `grad_W`, and `tvd_accept_pct` against naive PyTorch autograd to `<1e-5`) and
   `generate_onpolicy.py --self-test`.
3. **C++ compile check:** `./tools/mtp-distill/build_extractor.sh` (0 errors, 0 warnings).
4. **Hard in-container parity + multi-GPU DDP VRAM smoke gate (Step 4):** The container MUST verify
   `llama.cpp` vs PyTorch MTP parity, smoke-test any new CUDA extraction path (`--batch-seqs 4` with
   fallback), AND run `torchrun --standalone --nproc_per_node=$N_GPUS train_mtp.py --vram-smoke-test`
   (2 full synthetic DDP fwd+bwd+AdamW steps with the real model, `DDP`, NCCL buckets, correlated
   hidden states for MoE skew, batch size, and `--unfreeze-lm-head` flag, printing `alloc / reserved /
   total GiB`) *before* starting multi-hour generation or extraction! Always export
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   *(Note: L40S usable VRAM is 44.39 GiB after ECC. Never test VRAM single-GPU only: 4-GPU DDP flat
   buckets + NCCL add ~8 GiB over single-GPU! Unfreezing the 508M FP32 `output.weight` adds ~13.9 GiB
   and OOMs 4-GPU DDP on L40S; keep `--unfreeze-lm-head 0` (frozen BF16 `output.weight`, ~21–24 GiB
   peak, ~20 GiB free headroom, ~30% faster — matching EAGLE-3).)*
   - **Metal vs CUDA parity note:** `ggml-metal` keeps `Q8_0` activations in FP32 (`cos ~0.9999999`,
     `max_abs_err ~0.003`), whereas `ggml-cuda` uses integer `dp4a` (`Q8_1` activation quantization:
     `cos ~0.9985–0.9998`, `max_abs_err ~0.33`). Use `--h-tol 0.5 --logit-tol 1.0 --min-cos 0.995`
     on CUDA while still enforcing 100% (`4/4`) top-1 agreement across all 4 sequential steps.

## 3. Hard-Won Traps (Do Not Repeat)
- **Wrap bash in `entry.py`:** AWS PyTorch DLC executes `.sh` `sagemaker_program` scripts with
  `/bin/sh` (`dash`), breaking bashisms. Always set `"sagemaker_program": "entry.py"` invoking
  `/usr/bin/env bash sagemaker_entry.sh`.
- **Zero HF Datasets API calls inside SageMaker:** Shared AWS NAT IPs hit HuggingFace `429 Too Many
  Requests` rate limits (even after 2 hours of successful GPU work!). Pre-stage prompt pools and
  off-policy corpora locally as `.jsonl.gz` in `s3://<bucket>/datasets/v2-inputs/` and download from
  S3 inside the container (`--prompts-s3`, `--offpolicy-s3`). Use `HF_XET_HIGH_PERFORMANCE=1` (not
  deprecated `HF_HUB_ENABLE_HF_TRANSFER`) for model weight downloads.
- **S3-first artifact persistence:** SageMaker wipes local EBS on failure or stop!
  - Immediately gzip & upload expensive generated datasets (`onpolicy_train.jsonl.gz`, `val.jsonl`,
    `eval_prompts.jsonl`) to `s3://<bucket>/datasets/...` right after generation finishes
    (`--onpolicy-save-s3`), and reuse them via `--onpolicy-s3` in future runs for $0.
  - Enable periodic S3 best-checkpoint backups during training (`--save-every-eval --s3-ckpt-prefix ...`)
    and keep `trap archive_on_exit EXIT` copying logs & `train_metrics.jsonl` into `/opt/ml/model`.
- **Disk / EBS sizing:** Extracted teacher shards (`h_nextn` 8192×fp16 + top-64 probs) take
  **~16.8 GB per 1M tokens** (16M tok ≈ 265 GB, 26M tok ≈ 436 GB, plus ~50 GB models/build). Size
  `VolumeSizeInGB` with ≥250 GB headroom (`600` GB for 16M, `900` GB for 26M+) and pick the largest
  writable mount (`pick_work_root`).
- **PyTorch MoE `SelectBackward0` trap:** Never slice a `[256, FE, E]` expert weight inside a Python
  `for e in active_exps:` loop (`self.w[e]`) during autograd — each slice allocates and zero-fills a
  1 GB grad tensor per expert (~13 TB/step, 73 s/step!). Use vectorized padded `torch.bmm` (with an
  `unbind(0)` fallback for tiny `N <= 8`).
- **Batch on-policy generation (`-np 24`):** On 48 GB L40S, `AD-IQ2_XS` (~23 GB) has plenty of VRAM
  headroom for `-np 24 -c 49152` (~2,450 tok/s across 4× L40S vs ~1,930 tok/s at `-np 12`).

## 4. Monitoring & Fast-Fail Protocol (Non-Blocking)
- **Never poll in tight loops.** Schedule coarse non-blocking checks aligned to phase boundaries so
  the user can keep chatting:
  1. **+12–15 min after submit:** verify container boot, CUDA build, warm-start download, hard parity
     gate, and Step 5a throughput/ETA.
  2. **Right after extraction/rollouts finish (training steps 1–20):** ALWAYS check early training
     `tok/s`, loss curve, and Step 0 baseline eval. If throughput is anomalous (e.g. `<2,000 tok/s`
     on 4× L40S), stop immediately with `aws sagemaker stop-training-job` rather than burning hours!
  3. **Mid-training & completion:** check periodic validation checkpoints (`w_kl`, `tvd_accept_pct`,
     `exp_acc`) and completion status.
- Standard monitoring commands:
  ```sh
  aws sagemaker describe-training-job --region us-east-1 --training-job-name <JOB> \
    --query '{Status:TrainingJobStatus,Secondary:SecondaryStatus,BillableSec:BillableTimeInSeconds,Failure:FailureReason}'
  aws logs tail /aws/sagemaker/TrainingJobs --region us-east-1 --log-stream-name-prefix <JOB> --since 10m
  ```

## 5. Harvesting & Local M4 Pro Validation
1. Download `s3://<bucket>/output/<JOB>/output/model.tar.gz` into `bench/<exp>/`, extract, inspect
   `eval_report.json` and `train_metrics.jsonl`, and delete the local `.tar.gz` once verified (S3
   keeps the backup).
2. **Never claim a win from cloud L40S numbers or val KL alone.** M4 Pro's non-linear MoE verify cost
   and `--spec-draft-p-min` calibration behave differently from L40S!
3. Check battery (`pmset -g batt`) and live `:8080` idle (`curl -s localhost:8080/slots`), then run an
   interleaved M4 Pro A/B wrapped in `tools/gpu-lock.sh` (`tools/ab_mtp_draft.sh` / `skills/ab-benchmark`)
   plus a live `pi` check (`skills/pi-live-test`) before updating `models/drafts/distilled/` and
   restarting `:8080`.
