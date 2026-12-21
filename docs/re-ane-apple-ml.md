# Apple Non-Metal ML Stack Evaluation for Qwen4-35B-A3B (AD-IQ2_XS) + MTP on M4 Pro

Evidence-driven hardware and macOS 26.7.3 ML-stack audit evaluating whether ARMv9 SME/SME2 (Accelerate/BNNS), the Apple Neural Engine (CoreML / MLTensor / FoundationModels / E5RT), or MLX / Metal 4 kernel & weight-layout techniques offer any untapped tok/s for our local `Qwen4-35B-A3B` (`AD-IQ2_XS`, 100K context) + V2 distilled Q8_0 MTP stack (current baseline: **105.6 tok/s** `main_tg_tps`, ~29 ms/spec-cycle, 94.6–95.5% GPU busy, 17.5 GB RSS vs 18.2 GiB Metal working-set cap).

> **Methodology & boundaries:** Strictly read-only inspection of this host (`macOS 26.7.3` `25G342`, `Darwin 25.6.0`, `ARM64_T6041`), SDK 26.5 headers, static framework exports (`dyld_info -exports`), GGUF tensor headers, and `vendor/llama.cpp` sources. No model loading, no `:8080` interference, no private daemon calls, no system changes. Each claim is labeled **Observed** (direct local artifact/hardware read), **Derived** (roofline/byte/FLOP calculation), or **External** (published Apple/MLX/ANE specs).

---

## Executive Verdict Matrix

| Area / Candidate | Verdict | Est. `main_tg_tps` Impact | Binding Bottleneck |
|---|---|---|---|
| **1. CPU ARMv9 SME2 / Accelerate / BNNS** | **NO** | **0 tok/s** (−0.5 to −10 if forced) | Shared 273 GB/s LPDDR5X UMA bus (GPU already takes 95%), serial data deps, 30–100 µs GPU↔CPU sync |
| ↳ Output shortlist top-1024 Q6_K rescore | NO | −0.5 to 0 | 1.72 MB = 6.6 µs GPU floor < 30 µs sync barrier; strictly serial after Q1_0 top-k |
| ↳ Q1_0 1-bit shadow scan (`SME_BI32I32`) | NO | −1.5 to −0.5 | 71.5 MB (>4× P-cluster L2) → DRAM-bound at lower CPU BW (~160–200 vs 262 GB/s GPU); serial |
| ↳ GDN state recurrence (30 layers) | NO | −10 to −5 | 125.8 MB R+W (0.48 ms GPU floor); serial inside every layer → 60 sync barriers (~1.8 ms) |
| ↳ Router / `tok_embd` / PLE | NO (done) | 0 (`tok_embd`/PLE already shipped) | `tok_embd` (0035) & PLE (0033/0036/0041) already CPU-offloaded; router offload adds 80 barriers |
| ↳ MTP `blk.40` drafting on CPU SME2 | NO | −8 to −3 | 164.2 MB/draft (>5× L2), serial after target verify; CPU DRAM floor ~0.85–1.05 ms vs 0.94 ms GPU actual |
| **2. Apple Neural Engine / CoreML / FoundationModels** | **HARD NO** | **0 tok/s** (−5 to −25 if forced) | No dynamic top-8/256 MoE gather; ~0.5–2 ms CoreML dispatch + cross-engine sync > 0.94 ms MTP; lower DRAM BW & ~32 MiB SRAM spill |
| **3. Metal 4 Tensor Ops (`MTLTensor` / `int4b_format`)** | **NO (on M4)** | **0 tok/s** (M5/Apple10 only) | M4 Pro is `Apple9` (no M5 neural accelerators; `simdgroup_matrix` == FP32 == FP16 @ 7.4 TFLOPS) |
| **3b. MLX-style lossless scalar repack of `IQ2_XS`/`IQ2_S`** | **NO (24 GB)** | **Infeasible** (+3.27 GB RAM) | Vector codebooks pack 6 signed states into 2.00–2.25 data bpw; lossless scalar needs ≥3 bpw → 20.8 GB RSS > 18.2 GiB cap |
| **3c. `half yl[32]` + `constant half4` IQ2 grid in `moe.metal`** | **YES (test)** | **+2.5 to +6 tok/s** | Zero extra RAM, 0 shmem; frees 16/96 GPRs (`yl` float→half) & eliminates `0x64006400` unpack ALU on 8.6 ms/step routed experts |
| **3d. Load-time lossless SoA repack of dense `Q6_K`** | **YES (test)** | **+1.0 to +3.0 tok/s** | Zero extra RAM (1,173 MB); fixes `sizeof(block_q6_K)=210 ≡ 2 (mod 4)` unaligned 9×`ushort` loads → coalesced `uint4` loads |

*(Baseline sensitivity at 105.6 tok/s ≈ 3.06 accepted tokens / 29.0 ms spec cycle: every **1.0 ms saved per cycle ≈ +3.8 tok/s**.)*

---

## 1. M4 Pro CPU ARMv9 SME / SME2 & Accelerate / BNNS

### Observed Hardware & SDK Capabilities
- **Host topology** (`sysctl`, Observed): M4 Pro (`ARM64_T6041`), 14 CPU cores = 10 P-cores (2 clusters × 5 cores, 16 MiB L2 per cluster) + 4 E-cores (4 MiB L2), 24 GB LPDDR5X-8533 unified memory (273 GB/s theoretical peak; **258–268 GB/s** measured GPU streaming read in `tools/roofline/roof.m`).
- **ISA flags** (`sysctl hw.optional.arm.*`, Observed):
  - Present (`1`): `FEAT_SME`, `FEAT_SME2`, `FEAT_SME_F64F64`, `FEAT_SME_I16I64`, `SME_F32F32`, `SME_F16F32`, `SME_B16F32`, `SME_I8I32`, **`SME_BI32I32`** (1-bit binary outer-product accumulate `BMOPA`/`BMOPS`), `FEAT_BF16`, `FEAT_DotProd`, `FEAT_I8MM`.
  - Absent (`0`): `FEAT_SME_F16F16`, `FEAT_SME_B16B16`, `FEAT_SME2p1`.
- **SME Streaming Vector Length** (Observed via 1-instruction `rdsvl x0, #1` probe): **`SVL = 64 bytes (512 bits)`** → 16×16 FP32/INT32 ZA tiles per SME2 unit (~3.5–4.0 TFLOPS FP32, ~14–16 TOPS INT8 across the 2 P-core cluster SME2 units).
- **Accelerate / BNNS in macOS 26.5 SDK** (Observed in `BNNS/bnns_constants.h`, `bnns_structures.h`, `bnns_graph.h`, `cblas_new.h`, and `libBNNS.dylib` exports):
  - BNNS defines sub-byte integer types (`Int1/2/4`, `UInt1/2/3/4/6`) and LUT-indexed types (`Indexed1/2/4/8` via `BNNSNDArrayDescriptor.table_data`).
  - Standalone `BNNSLayerParametersBroadcastMatMul` is deprecated in macOS 15+ in favor of `BNNSGraph*` (`BNNSGraphCompileFromFile`, `BNNSGraphContextExecute`), which compiles MIL/CoreML graphs to CPU SME2.
  - Neither `BNNS` nor `cblas_new.h` (FP32/FP64 BLAS only) supports GGUF block-scaled K-quants (`Q6_K`, `Q5_K`, `IQ2_XS`, `IQ2_S`, `Q1_0`).

### Exact Workload Roofline & UMA Contention Analysis

From GGUF headers of `Qwen4-35B-A3B-Uncensored-AD-IQ2_XS` and `mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf` (Observed) and `BW_GPU = 262 GB/s` (Derived):

| Workload | Exact Bytes / Step | FLOPs / Token | GPU Floor @ 262 GB/s | Fits 16 MiB L2? | Parallel w/ GPU? | Why CPU SME2 Loses |
|---|---|---|---|---|---|---|
| Output shortlist top-1024 (`Q6_K`) | **1.72 MB** (`1024×2048`) | 4.19 MFLOP | **6.6 µs** | Yes | **No** (needs Q1_0 top-k IDs) | 30 µs `MTLSharedEvent` sync alone is 4.5× the entire GPU op |
| Q1_0 1-bit shadow scan | **71.52 MB** (`248320×2048`) | 1.017 GFLOP | **273 µs** | No (4.5×) | **No** (needs L39 hidden state) | Even with `SME_BI32I32`, DRAM-bound at CPU BW (~160–200 GB/s → 360–450 µs); patch 0029 GPU LUT is already faster |
| GDN state recurrence (30L R+W) | **125.83 MB** (4.2 MB/L) | 62.9 MFLOP | **480 µs** | Per-layer only | **No** (serial in every layer) | 60 GPU↔CPU round-trips/step ≈ **1.8 ms** sync tax; already fused into 6 GPU dispatches/layer (0026) |
| MoE routers (40L `F32`) | **83.89 MB** (2.1 MB/L) | 41.9 MFLOP | **320 µs** (8 µs/L) | Per-layer only | **No** (feeds `MUL_MAT_ID`) | 80 GPU↔CPU round-trips/step ≈ **2.4 ms** sync tax; GPU FP32 MMA (0038) has 0 spills |
| `token_embd` & PLE | 286 MB / 11.5 GB SSD | Lookup only | — | Sparse rows | **Yes (already done)** | Shipped in 0033/0035/0036/0041 (`tok_embd` 2.0 µs, `ple` 3.7 µs med) |
| MTP V2 draft step (`blk.40` `Q8_0`) | **164.22 MB** (59.5 dense + 26.7 exp + 73.8 out + 4.2 KV) | 1.18 GFLOP | **0.63 ms** (0.94 ms actual) | No (5× total L2) | **No** (serial after verify) | CPU DRAM floor ~0.85–1.05 ms (actual ~1.4–2.0 ms) with zero overlap |

**Why UMA kills concurrent CPU SME2 offload:** M4 Pro's CPU, GPU, and ANE share a single 256-bit LPDDR5X-8533 memory controller (273 GB/s peak). Because our target verify step keeps the GPU busy **94.6–95.5%** of the cycle and already saturates DRAM bandwidth on dense layers, any CPU SME2 workload larger than L2 (16 MiB/cluster) directly steals memory transactions from the GPU while adding cross-processor synchronization barriers. Every serial, sub-L2 op (`output` shortlist rescore, per-layer router, GDN state) has a GPU execution floor smaller than a single 30 µs GPU↔CPU sync.

**Verdict (Pillar 1): NO.** All viable CPU-parallel work (`tok_embd` host dequant, async PLE/`tok_embd` prefetch, shortlist CPU sampling) is already shipped.

---

## 2. Apple Neural Engine (ANE) & CoreML / MLTensor / FoundationModels

### How Apple's Own macOS 26.7 On-Device LLM Stack Works (Observed Static Evidence)
Static symbol inspection (`dyld_info -exports`) of macOS 26.7.3 system frameworks reveals the exact architecture behind Apple Intelligence / `FoundationModels.framework`:

1. **2-bit / Palettized / LUT Weights (`MIL.framework`, `Espresso.framework` / E5RT, `ANECompiler.framework`):**
   - `MIL.framework` implements native sub-byte packed storage types **`MIL::UInt2`**, **`MIL::UInt3`**, **`MIL::UInt4`**, and **`MIL::Int4`** (`PackUInt8Span<MIL::UInt2>`, `MakeUInt2Value`, etc.).
   - `MIL` `ios18` / `ios19` opsets provide **`ConstexprLutToDense`**, **`BlockwiseLutToDense`**, **`ConstexprLutToSparse`**, and **`ConstexprBlockwiseShiftScale`**, driven by **`MIL::Passes::PalettizationOptions`** (`GetNBits`, `GetInputChannelBlockSize`, `GetOutputChannelBlockSize`, `GetVectorSize`, `GetPalettizationMode`).
   - Apple's ~3B on-device model uses **2-bit QAT + grouped-channel LUT palettization** (mixed 2-bit/4-bit ≈ 3.5–3.7 bpw, External: Apple Foundation Models tech report) compiled offline/on-device through `E5RT::E5Compiler` into static **`ANECompiler`** (`_ANECCompile`, `_ANEProgramForEvaluation`) E5 bundles. LoRA/adapters hot-swap via `ANECGetMutableWeight` (`filterFunctionsByMutableWeightSymbols` in `TokenGenerationInference.framework`).
   - Hardware note (External: M4 ANE characterization): M4's 16-core ANE delivers 19 TFLOPS FP16 (marketed as "38 TOPS INT8"); sub-16-bit/LUT weights are dequantized to FP16 in the ANE datapath to save DRAM bandwidth, not to double MAC rate.

2. **Speculative & Draft Execution (`TokenGenerationInference.framework`):**
   - Directly observed classes and signatures:
     - **`SpeculativeStreamingLanguageModel`** (`init(baseLanguageModel:treeFactor:streamTokenIDs:)`): Apple's *Speculative Streaming* — fuses parallel draft streams + tree attention inside the **same** single-pass base model.
     - **`TwoStageSpeculativeDecoder`** (`init(draftModel:languageModel:behavior:sampler:stopTokenId:)`) and **`DraftingBehavior`** (`draftSteps`, `isAdaptive`, `treeFactor`, `secondaryTreeFactor`, `softMatchTolerance`, `speculativeSampling`, `earlyReturn`, `earlyReturnProbabilityThreshold`, `useMaximumLikelihoodTree`), plus `TokenSampling.pickToken(targetLogits:draftLogits:draftTokens:)`.
   - Crucially, Apple's ANE LLM runner (`cgm::token_generation_inference::ajax::ANEAJAXE5MLModel`, `EnumeratedShapeAJAXE5MLModel`) executes **monolithic static-shape compiled functions** (`isPromptFunctionName`, `isExtendFunctionName`, `switchExtendModule`, `alignContextForQueryLength`) for a **dense ~3B model** (~1–1.5 GB weights, no MoE) chained via `_ANEChainingRequest` and synchronized via `E5RT::AsyncEvent<IOSurfaceSharedEvent>`.

### Why ANE / CoreML Cannot Help Qwen4-35B-A3B + MTP
Four independent, non-negotiable hardware/runtime walls eliminate ANE offload for both `blk.40` (MTP head) and main-model dense projections:

1. **No dynamic top-8-of-256 MoE routing (`MUL_MAT_ID`):** `blk.40` holds **855.64 MB** of routed `Q8_0` experts (256 experts × 3 projections) of which only **26.74 MB** (8/256) are active per token. `ANECompiler` only supports static tensor shapes and contiguous slices (`ANECDynamicSliceLayer`); it cannot execute indirect 8-of-256 expert gather-matmul. Running static dense matmul on ANE would touch 32× the weights; bouncing back to Metal GPU for the MoE FFN forces **two Metal↔ANE handoffs per 0.94 ms draft step**.
2. **Dispatch & cross-engine sync latency exceeds the entire MTP step:** Our GPU MTP draft already takes **0.94 ms total** (floor 0.63 ms) and `process()` takes **0.08 ms** (`docs/PERF-NOTES.md`). CoreML adds **~0.5–2.0 ms** dispatch overhead per small invocation (External; even private `_ANEClient` has a ~0.095 ms dispatch floor and requires deep 16–64-layer graphs to amortize launch and achieve >30% utilization). Offloading `blk.40`'s 59.5 MB dense projections (GPU floor **0.23 ms**) to ANE would spend more time in dispatch + `MTLSharedEvent`↔`IOSurfaceSharedEvent` handoff than the GPU takes to finish them.
3. **Lower DRAM streaming bandwidth + ~32 MiB SRAM spill:** `CoreML.MLComputePlan.DeviceUsage.Reason.Category` explicitly exposes `weightFileSizeExceededLimit` and `liveTensorMemoryFootprintExceededLimit` (Observed). Both `blk.40` dense weights (59.5 MB) and target dense weights (1,173 MB `Q6_K`) spill past ANE's ~32 MiB internal SRAM and must stream over the **same 273 GB/s LPDDR5X bus**, where ANE achieves lower streaming throughput (~80–120 GB/s) than the 20-core GPU's measured 262 GB/s.
4. **Zero overlap + unusable public APIs:** MTP drafting is serially dependent on target verification; target dense layers are interleaved per-layer with GDN/QSA and dynamic MoE routing (80 cross-engine switches/step). Public `FoundationModels.framework` (Observed `.swiftinterface`) only exposes Apple's locked system model (`LanguageModelSession`, `Generable`, `Tool`); `MLTensor` routes through CoreML/MPSGraph with higher dispatch overhead than our fused Metal kernels.

**Verdict (Pillar 2): HARD NO.** Offloading `blk.40` or dense projections to ANE/CoreML would regress `main_tg_tps` by **−5 to −25 tok/s**.

---

## 3. MLX, Metal 4 Tensor Ops, and Concrete Offline Weight-Repack / Kernel Ideas

### 3a. Metal 4 `MTLTensor` & `MPPTensorOpsMatMul2d` (`int4b_format`): NO on M4 Pro
- **Observed (`MTLTensor.h`, `MPPTensorOpsMatMul2d.h` in macOS 26.5 SDK):** macOS 26.4 added `MTLTensorDataTypeInt4` / `UInt4` and `mpp::tensor_ops::matmul2d` supporting `half/bfloat/int8 × int4b_format` right operands.
- **Why it does not help on M4 Pro:**
  1. M4 Pro is **`MTLGPUFamilyApple9`** (not `Apple10` / M5, which adds per-core neural accelerators). `tools/roofline/roof.m` verified FP32 = FP16 = `simdgroup_half8x8` MMA at **7.1–7.6 TFLOPS** on this chip.
  2. `vendor/llama.cpp/ggml/src/ggml-metal/ggml-metal-device.m:1131-1143` (Observed) already implements `mpp::tensor_ops` (`mul_mm_tensor.metal`, `fa_tensor.metal`) and explicitly disables it for pre-M5 (`!Apple10`) GPUs because M4 / M4 Max showed *"no significant difference"* vs `simdgroup_matrix`.
  3. `int4b_format` is 4-bit (doubles expert footprint relative to 2.31 bpw `IQ2_XS`, exceeding the 18.2 GiB RAM cap). `MTL4MachineLearningCommandEncoder` dispatches compiled CoreML/MIL networks, not custom GGUF dequant kernels.
- **Verdict:** **NO (0 tok/s on M4 Pro; revisit only on M5/Apple10).**

### 3b. MLX Affine 2-bit/3-bit Bit-Packing vs `IQ2_XS` / `IQ2_S`: Why Lossless Scalar Repack Hits the 24 GB Wall
- **Observed in `vendor/llama.cpp/ggml/src/ggml-common.h`:**
  - Every entry in **`iq2xs_grid`** (512 8-element codewords) and **`iq2s_grid`** (1024 8-element codewords) draws from **only 3 unique magnitudes: `{8, 25, 43}`** (with sign bits → **6 discrete signed values: `{-43, -25, -8, +8, +25, +43}`**).
  - **`iq3xxs_grid`** (256 4-element codewords) draws from **8 unique magnitudes: `{4, 12, 20, 28, 36, 44, 52, 62}`** (16 signed values).
- **Information-theoretic RAM bound (Derived):**
  - `IQ2_XS` (`4,655.7 MB`, 16.11B weights, `2.3125 bpw`) and `IQ2_S` (`4,299.2 MB`, 13.42B weights, `2.5625 bpw`) pack 8 weights into 16 or 18 bits (`2.00` / `2.25` data bpw) by exploiting an 8D vector codebook.
  - Losslessly unpacking 6 signed states per weight into an MLX-style LUT-free scalar bit-pack or 3-bitplane format requires $\ge \lceil \log_2 6 \rceil = 3$ bits/weight (`3.3125 bpw` incl. scales), expanding `IQ2_XS + IQ2_S` from **8.95 GB → 12.23 GB (+3.27 GB)**. That pushes server RSS from **17.5 GB → 20.8 GB**, **exceeding the 18.2 GiB (19.54 GB) Metal working-set cap** at 100K context.
  - Lossy re-quantization to MLX 2-bit affine (4 states) destroys `IQ2_XS`'s E8-lattice quality and requires BF16 weights.
- **Verdict:** **NO** for LUT-free 3-bit/bitplane expansion on 24 GB RAM at 100K context.

### 3c. Actionable Idea #1 (YES — Zero Extra RAM): `half yl[32]` + `constant half4` IQ2 Grid in `moe.metal`
- **Observed evidence:**
  - Routed experts (`IQ2_XS` 30L gate/up + `IQ2_S` 10L gate/up & 30L down) take **8.6 ms (27% of a 5-token verify step)** and are **ALU-bound** at **5.6–6.5 instrs/weight** (~289 INT32 + 128 FP16 + 178 FP32 per 128 weights; `docs/kernel-review.md`).
  - The **96-GPR register cap** is the binding constraint (`moe_gate_up`: 88 GPRs, `moe_down`: 95 GPRs), and **`float yl[32]` alone consumes 32 of 96 GPRs (33%)**.
  - Previously, `wt-moe-lut` v2 cut ALU **−48%** with 0 spills using a pre-unpacked `half4` grid, **but failed (−22% `pp5`) because it placed the 10–16 KB grid in threadgroup shmem** (collapsing occupancy 14→4–6 sgs/core + bank conflicts). Patch `0031` moved the **raw `uint8`** grid to `constant` cache (0 shmem → +2–3% `pp5`), but left `float yl[32]` and the `0x00ff00ff | 0x64006400 - 1024.0h` + `float()` unpack hack intact (`moe.metal:28-33`).
- **Concrete proposal:**
  - Store `iq2xs_grid_h` (**8 KB** `constant half4[512][2]`, exact representation of `{8.0h, 25.0h, 43.0h}`) in **`constant` memory** (0 shmem!), and hold the 32-element activation slice in **`half yl[32]` (`half4[8]`, 16 GPRs instead of 32 GPRs — freeing 16 GPRs)**.
  - Accumulate each 16-weight sub-block in `half` (or `half2` dot with `select(y, -y, bit)` or XOR-sign mask, now feasible without hitting the 96-GPR wall!) and promote to `float` at the sub-block scale `db * (0.5f + sc)`.
  - Test `iq2_xs` (8 KB table, 30 layers) first; test whether `iq2_s` (16 KB table) fits Apple9 constant-cache L1 without thrashing.
- **Estimated impact:** Cutting ~30–40% of the 8.6 ms ALU-bound MoE time at B=5 → **~1.5–2.5 ms/verify step** → **+2.5 to +6 tok/s** on `main_tg_tps` (zero extra RAM, zero shmem; verify KLD/acceptance for FP16 activation rounding).

### 3d. Actionable Idea #2 (YES — Zero Extra RAM): MLX-Inspired Load-Time Lossless SoA Repack of Dense `Q6_K`
- **Observed evidence:**
  - Dense `Q6_K` matrices total **1,173.0 MB** (`attn_qkv_gate` 619 MB, `ssm_out` 206 MB, `attn_q` 138 MB, `attn_output` 69 MB, `shexp` 103 MB, `attn_k/v` 17 MB, `ple` 3.4 MB) — **64% of all non-expert target weights**.
  - MLX's quantized kernels achieve high bandwidth efficiency because weights, scales, and biases are stored as **16-byte-aligned Structure-of-Arrays (SoA)** contiguous `uint32` words.
  - By contrast, GGUF `block_q6_K` is **210 bytes (`210 % 4 == 2` — NOT 4-byte aligned!)** with split, half-interleaved `ql[128]`, `qh[64]`, `scales[16]`, `d[2]`. Consequently, `load_q6_K_mma_a_one` (`mul_mv_mma.metal:920-939`) must issue **9 separate 16-bit `ushort` loads** per 64 weights (`p_q1[0..1]`, `p_q2[0..1]`, `p_qh[0..1]`, `p_sc[0..3]`, `xb->d`), plus multi-shift bit reassembly.
  - `docs/kernel-review.md` measured `Q6_K` few-row MMA at **110–113 µs vs 80 µs floor (~25% headroom)** and proved it is bottlenecked by **data movement / layout structure**, not dequant ALU.
- **Concrete proposal:**
  - At model load (or offline GGUF repack, **0 extra bytes** — exact same 210 B / 256 weights), repack dense `Q6_K` tensors into **16-byte-aligned SoA planes** (or K-linearized 256-weight tiles): linear non-interleaved 4-bit `ql` (`uint4` aligned), linear 2-bit `qh` (`uint2` aligned), and contiguous `scales`/`d` (or 8-row tile-interleaved for `simdgroup_half8x8` MMA).
  - Turns 9 scattered `ushort` loads per 64 weights into **2 coalesced vector loads** + clean bitfield extraction, preserving bit-exact `Q6_K` values.
  - *(Note: `block_iq2_xs` [74 B ≡ 2 mod 4] and `block_iq2_s` [82 B ≡ 2 mod 4] suffer the same 2-byte misalignment; load-time splitting of their 64-byte `qs` payload from their 10-byte/18-byte headers is also 0-byte-overhead, though lower priority [~+0.3–0.8 tok/s] until Idea #1 removes the ALU bottleneck.)*
- **Estimated impact:** Recovering 10–18% of dense `Q6_K` time (~4.5–5.5 ms/step at B=2..5) → **~0.5–1.0 ms/step** → **+1.0 to +3.0 tok/s**, bit-exact math, 0 extra RAM.
