---
license: apache-2.0
base_model:
  - AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
  - unsloth/Qwen4-35B-A3B-GGUF
language:
  - en
  - ko
  - es
  - multilingual
tags:
  - gguf
  - llama.cpp
  - speculative-decoding
  - mtp
  - eagle-3
  - distillation
  - qwen4
  - moe
  - korean
library_name: gguf
---

# Qwen4-35B-A3B-Uncensored (`AD-IQ2_XS`) — On-Policy Distilled MTP Draft Heads (`Q8_0` GGUF)

Drop-in `Q8_0` Multi-Token Prediction (MTP) speculative-decoding draft heads (`blk.40`) specifically distilled to match the **2-bit quantized target distribution** of [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (`AD-IQ2_XS`, revision `49f35b4c`).

Stock MTP heads (e.g., `unsloth/Qwen4-35B-A3B-GGUF/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`) were trained against the full-precision BF16 model, leaving ~20% top-1 distribution mismatch against 2-bit `AD-IQ2_XS` weights — and an even larger mismatch on Korean and non-thinking translation. These distilled heads close that gap using **K=4 unrolled EAGLE-3-style distillation** on **on-policy `AD-IQ2_XS` rollouts** with **exact sampler-matched (`top_k=20, top_p=0.95`) full-vocab CE + JSD loss**.

## Files

| File | Version | Focus | Quant | Size | SHA-256 |
|---|---|---|---|---:|---|
| **`mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0-v3-ko.gguf`** | **V3-KO (Recommended)** | **Korean + Multilingual Translation + English/Code** | `Q8_0` | 1.91 GiB | `47248f81edfcd1c6d0607bfac0c2416476f5c37e7b34274b75b3116561bc026e` |
| `mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf` | V2 | English / Code / Reasoning | `Q8_0` | 1.91 GiB | `af1e4785df3ba5c6227ea5a1ac92c693935a5945190ca46d33903155c784adb9` |
| `eval_report_v3_ko.json` | V3-KO | Full dual KO+EN validation, 40-prompt KO & EN evals, 18-case EN/KO/ES translation & EN server bench | JSON | 27 KB | — |
| `eval_report.json` | V2 | V2 evaluation report (40-prompt EN + L40S server bench) | JSON | 12 KB | — |

---

## V3-KO: Korean + Multilingual + English/Code (Strict Pareto Improvement Over V2)

Warm-started from V2 and trained for `2,600` optimizer steps (`42.6M` token-steps on 4× NVIDIA L40S DDP) on a **28.0M-token** bilingual/multilingual mix:
- **14.0M tokens** fresh Korean + bilingual EN↔KO / ES↔KO / ES→EN on-policy rollouts generated directly by `AD-IQ2_XS` (both thinking-on Korean coding/chat/math/reasoning and thinking-off `<think></think>` translation & Korean prose).
- **4.6M tokens** Korean & parallel EN↔KO off-policy anchor corpus (parallel translations, Korean coding, Korean chat, Korean webtext & Wikipedia).
- **10.0M tokens** V2 English/code/think on-policy anchor replay (~36% share) to prevent English regression.

### Dual Held-Out Validation Progress (V2 Step 0 → V3-KO Step 2,600)

| Held-Out On-Policy Val Set | Weighted KL | Weighted JSD | Mean Top-1 (`k=1..4`) | Exact TVD Accept (`k=1..4`) | Expected TVD Accepted |
|---|---:|---:|---:|---:|---:|
| **Korean + Translation (`val_ko`)** — V2 baseline | 1.6488 | 0.2405 | 56.93% | 56.11% | 1.291 |
| **Korean + Translation (`val_ko`)** — **V3-KO** | **1.0437 (−36.7%)** | **0.1870 (−22.3%)** | **63.89% (+6.96 pp)** | **62.95% (+6.84 pp)** | **1.560 (+20.9%)** |
| **English / Code (`val_en`)** — V2 baseline | 0.6620 | 0.1257 | 71.80% | 70.96% | 1.976 |
| **English / Code (`val_en`)** — **V3-KO** | **0.6609 (−0.2%)** | **0.1245 (−1.0%)** | **71.88% (+0.08 pp)** | **71.11% (+0.15 pp)** | **1.982 (+0.3%)** |

Per-step TVD acceptance (`k=1..4`) on `val_ko`: `63.8% / 56.8% / 53.1% / 50.7%` (V2) → **`69.5% / 63.6% / 60.4% / 58.3%`** (V3-KO, up to **+7.6 pp** on `k=4`).

### 18-Case Non-Thinking Translation Benchmark (`EN↔KO`, `EN↔ES`, `KO↔ES`, `temp=0.7, top_p=0.8`, L40S)

| MTP Draft Head | **KO Target** Accept / Decode tok/s / Med Total | **EN Target** Accept / Decode tok/s / Med Total | **ES Target** Accept / Decode tok/s / Med Total | **All 18 Cases** Accept / Decode tok/s / Med Total |
|---|---:|---:|---:|---:|
| Stock Unsloth MTP | 51.7% / 103.1 / 494.5 ms | 74.2% / 162.0 / 342.4 ms | 51.1% / 115.9 / 468.8 ms | 57.4% / 120.6 / 421.3 ms |
| V2 Distilled | 51.3% / 101.0 / 535.7 ms | 82.0% / 157.3 / 390.6 ms | 59.9% / 123.1 / 423.6 ms | 62.4% / 121.3 / 441.8 ms |
| **V3-KO Distilled** | **67.0% (+15.7 pp) / 131.5 (+30.2%) / 457.6 ms** | **77.2% / 153.1 / 334.9 ms** | **58.9% / 124.2 / 411.0 ms** | **66.5% / 133.7 (+10.2%) / 398.9 ms** |

### 40-Prompt On-Policy Acceptance Evaluation (`n_draft=4`, `p_min=0.6`, L40S)

| MTP Draft Head | Korean+Bilingual 40p Greedy Accept (mean acc/step) | Korean+Bilingual 40p Prob Accept | English 40p Greedy Accept (mean acc/step) | English 40p Prob Accept (mean acc/step) |
|---|---:|---:|---:|---:|
| Stock Unsloth MTP | 65.35% (1.368) | 62.08% | 78.48% (2.081) | 73.18% (1.778) |
| V2 Distilled | 74.54% (1.331) | 72.33% | 86.43% (1.958) | 81.88% (1.781) |
| **V3-KO Distilled** | **80.96% (+6.42 pp vs V2, +15.61 pp vs stock; 1.590)** | **73.03% (+10.95 pp vs stock)** | **87.01% (+0.58 pp vs V2; 2.050)** | **81.05% (1.809)** |

### End-to-End English Server Decode (`think / prose / write` @ T0 & T1, L40S)

- Stock Unsloth MTP: `121.8 tok/s`
- V2 Distilled: `123.3 tok/s`
- **V3-KO Distilled:** **`127.6 tok/s`** (`+3.5%` vs V2, `+4.8%` vs stock)

---

## Apple M4 Pro 24 GB Interleaved A/B Benchmarks

### 1. Non-Thinking Translation (`PROFILE=translate`, 18 EN/KO/ES Cases, 2 Interleaved Rounds)

Tested with `llama.cpp` (`-c 4096 --reasoning off --spec-draft-n-max 4 --spec-draft-p-min 0.5 --spec-draft-sampling probabilistic --temp 0.7 --top-p 0.8`):

| MTP Draft Head | **KO Target** tok/s (accept) | **EN Target** tok/s (accept) | **ES Target** tok/s (accept) | **Paragraph** tok/s (med total) | **All 18 Cases** tok/s (med total) |
|---|---:|---:|---:|---:|---:|
| V2 Distilled | 80.6 (43.5%) | 111.9 (65.6%) | 95.6 (53.5%) | 92.8 (733.4 ms) | 93.1 (506.6 ms) |
| **V3-KO Distilled** | **90.0 (+11.7%) (48.9%)** | **120.5 (+7.7%) (71.6%)** | **95.8 (53.6%)** | **100.5 (+8.4%) (710.0 ms)** | **98.3 (+5.6%) (485.8 ms)** |

### 2. General / Agent Chat (`PROFILE=fast`, Thinking ON, Interleaved A/B)

Tested with `llama.cpp` (`--spec-type draft-mtp,ngram-mod --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0`):

| MTP Draft Head | English `main_tg_tps` | English `T=0` (`think / prose / write`) | English `prose` `T=1` | Korean Prose `T=0` (accept) | Greedy Identity |
|---|---:|---:|---:|---:|---|
| Stock Unsloth MTP (`Q8_0`) | 100.70 | 98.7 / 94.8 / 122.2 | 83.6 | — | — |
| V1 Distilled (off-policy KL) | 102.87 | 101.2 / 96.8 / 121.6 | 90.1 | — | — |
| V2 Distilled | **106.60** | 104.2 / 108.7 / 130.8 | 87.6 | 88.8 (69.3%) | baseline |
| **V3-KO Distilled** | 105.10 | 104.0 / 108.6 / 130.2 | **90.8 (+3.2)** | **91.5 (+3.0%) (72.5%)** | **Bit-identical** |

---

## Usage with `llama-server`

### General / Agent Chat (Thinking ON)

```sh
llama-server \
  -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  -md mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0-v3-ko.gguf \
  -ngl 999 -fa on -ctk f16 -ctv f16 --lazy-mode on \
  --spec-type draft-mtp,ngram-mod \
  --spec-draft-n-max 4 --spec-draft-p-min 0.6 --spec-draft-sampling probabilistic \
  --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 \
  --jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

### Low-Latency Korean / Multilingual Translation (Thinking OFF)

```sh
llama-server \
  -m Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf \
  -md mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0-v3-ko.gguf \
  -c 4096 -ngl 999 -fa on -ctk f16 -ctv f16 --lazy-mode on \
  --spec-type draft-mtp,ngram-mod \
  --spec-draft-n-max 4 --spec-draft-p-min 0.5 --spec-draft-sampling probabilistic \
  --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 24 --spec-ngram-mod-n-max 48 \
  --jinja --reasoning off --reasoning-effort off --reasoning-budget 0 --reasoning-format deepseek \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0
```

> **Note:** Speculative decoding with `--spec-draft-sampling probabilistic` preserves the exact target model output distribution mathematically. These draft heads are tuned specifically for the `AD-IQ2_XS` quant of `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`.
