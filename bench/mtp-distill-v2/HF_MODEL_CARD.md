---
license: apache-2.0
base_model:
  - AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
  - unsloth/Qwen4-35B-A3B-GGUF
tags:
  - gguf
  - llama.cpp
  - speculative-decoding
  - mtp
  - eagle-3
  - distillation
  - qwen4
  - moe
library_name: gguf
---

# Qwen4-35B-A3B-Uncensored (`AD-IQ2_XS`) — On-Policy Distilled MTP Draft Head (`Q8_0` GGUF)

A drop-in `Q8_0` Multi-Token Prediction (MTP) speculative-decoding draft head (`blk.40`) specifically distilled to match the **2-bit quantized target distribution** of [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (`AD-IQ2_XS`, revision `49f35b4c`).

Stock MTP heads (e.g., `unsloth/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`) were trained against the full-precision BF16 model, leaving ~20% top-1 distribution mismatch against 2-bit `AD-IQ2_XS` weights. This V2 head closes that quantization gap using **K=4 unrolled EAGLE-3-style distillation** on **on-policy `AD-IQ2_XS` rollouts** with **exact sampler-matched (`top_k=20, top_p=0.95`) full-vocab CE + JSD loss**.

## Files

| File | Quant | Size | SHA-256 |
|---|---|---:|---|
| `mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf` | `Q8_0` (`blk.40` + `output.weight` + `token_embd.weight`) | 1.91 GiB | `af1e4785df3ba5c6227ea5a1ac92c693935a5945190ca46d33903155c784adb9` |
| `eval_report.json` | Evaluation report (40-prompt on-policy + L40S server bench) | 12 KB | — |

## Benchmarks

### End-to-End `llama-server` Decode Speed (Apple M4 Pro 24 GB, 3-Round Interleaved A/B)

Tested with `llama.cpp` (`--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`):

| MTP Draft Head | `main_tg_tps` (mean of think/prose/write @ T0 & T1) | `think` T0 / T1 | `prose` T0 / T1 | `write` T0 / T1 | `edit` T0 / T1 (mean) |
|---|---:|---:|---:|---:|---:|
| Stock Unsloth MTP (`Q8_0`) | 100.70 | 98.7 / 95.6 | 94.8 / 83.6 | 122.2 / 109.3 | 203.5 / 171.6 (187.6) |
| V1 Distilled (off-policy KL) | 102.87 | 101.2 / 92.9 | 96.8 / 90.1 | 121.6 / 114.8 | 201.4 / 155.1 (178.2) |
| **V2 Distilled (this model)** | **105.63 (+4.9% vs stock)** | **104.9 / 97.6** | **100.4 / 91.6** | **125.6 / 113.9** | **201.8 / 187.6 (194.7)** |

### 40-Prompt On-Policy Acceptance Evaluation (`n_draft=4`, `p_min=0.6`, NVIDIA L40S)

| MTP Draft Head | Greedy Accept Rate | Greedy Per-Step Pos Accept (`k=1..4`) | Prob Accept Rate (`T=1, k=20, p=0.95`) | Prob Per-Step Pos Accept (`k=1..4`) |
|---|---:|---|---:|---|
| Stock Unsloth MTP | 78.48% | 89.8% / 89.0% / 88.2% / 85.2% | 73.18% | 84.3% / 86.2% / 87.2% / 84.6% |
| V1 Distilled | 83.64% | 91.9% / 90.7% / 89.4% / 90.0% | 79.78% | 88.9% / 86.7% / 88.9% / 85.8% |
| **V2 Distilled (this model)** | **86.43% (+8.0 pp)** | **92.3% / 91.9% / 94.3% / 92.1%** | **81.88% (+8.7 pp)** | **90.5% / 88.4% / 88.7% / 91.2%** |

### Real Interactive Agent Chat (`pi` TUI, 3,088 output tokens, `reasoning=high`)

- Stock Unsloth MTP: `79.7 tok/s` (56.6% draft acceptance)
- V1 Distilled: `81.0 tok/s` (68.8% draft acceptance)
- **V2 Distilled (this model):** **`82.7 tok/s`** (**70.2%** draft acceptance, peak reply **`85.0 tok/s`**)

## Training Summary

- **Initialization:** Warm-started from V1 distilled MTP (originally initialized from `unsloth/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`).
- **Trainable parameters:** `857.3M` parameters in `blk.40` (full FP32 master weights, BF16 autocast); `token_embd.weight` and `output.weight` kept frozen in BF16 (matching EAGLE-3).
- **Teacher & Corpus (25.73M tokens):**
  - **14.0M pure on-policy rollouts** generated directly by `AtomicChat/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS` (60% `<think>` reasoning / 40% direct, matching the Qwen4 chat template) across reasoning, coding, chat, and general-text prompts.
  - **12.0M off-policy anchor corpus** to prevent mode collapse.
  - Teacher hidden states (`h_nextn`, 8192-dim) and exact top-64 probabilities extracted directly from the `AD-IQ2_XS` GGUF (`mean_top64_mass = 0.953`).
- **Objective:** `K=4` unrolled EAGLE-3-style multi-step distillation (`step_weights = [1.0, 0.7, 0.5, 0.35]`) with exact full-vocab **Cross-Entropy + 0.35 × Jensen-Shannon Divergence** against a `0.65 / 0.35` blend of exact sampler-matched (`top_k=20, top_p=0.95`) and raw top-64 target probabilities, plus `0.05 × SmoothL1` auxiliary hidden-state alignment.
- **Optimization:** 4× NVIDIA L40S DDP, `2,400` optimizer steps (`39.3M` token-steps, `eff_bs = 32` seqs × 512 tokens), AdamW `lr = 4e-5` cosine to `4e-6`, exported back to `Q8_0` GGUF.
- **Validation progress (100% on-policy held-out set, V1 step 0 → V2 step 2,400):**
  - Weighted KL: `0.8067 → 0.6615` (−18.0% below V1)
  - Mean top-1 agreement (`k=1..4`): `68.05% → 71.81%` (+3.76 pp)
  - Exact TVD acceptance (`k=1..4`): `67.21% → 70.96%` (+3.75 pp)

## Usage with `llama-server`

```sh
llama-server \
  -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  -md mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf \
  -ngl 999 -fa on -ctk f16 -ctv f16 --lazy-mode on \
  --spec-type draft-mtp,ngram-mod \
  --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
  --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 \
  --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

> **Note:** Speculative decoding preserves the exact target model output distribution (with `--spec-draft-sampling probabilistic` rejection sampling). This draft head is tuned specifically for the `AD-IQ2_XS` quant of `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (and works best with `--spec-draft-n-max 4 --spec-draft-p-min 0.6`).
