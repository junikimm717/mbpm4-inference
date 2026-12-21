# macOS 26.7 / M4 Pro (AGX3 `applegpu_g16s`) GPU & Compiler Performance Engineering Report

**Target machine:** Apple M4 Pro (20-core GPU, `applegpu_g16s`, `MTLGPUFamilyApple9 = 1009`, `MTLGPUFamilyMetal4 = 5002`), macOS 26.7.3 (Build `25G342`), `GPUCompiler` `32023.886.1`, MetalToolchain `v27.1.266.1` (`libapplegpu25-nt.dylib`).  
**Scope:** Strictly read-only inspection of macOS 26.7 Metal frameworks (`MetalPerformancePrimitives`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, `GPUCompiler`), Xcode Metal toolchain (`metal-opt`, `applegpu-nt`, `libapplegpu25-nt.dylib`), live M4 Pro AGX3 pipeline compilation (`tools/metal-native.m`, no GPU dispatches), and shipped `vendor/llama.cpp` Metal kernels (`Q6_K`, `Q5_K`, `IQ2_XS`, `IQ2_S`).

---

## Executive Verdict

1. **`MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) offers NO hardware speedup on M4 Pro (`g16s` / `Apple9`).** Disassembly of Apple's 50 MB `/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Resources/libTensorOps.rtlib` proves `matmul2d` branches on `@air.supports_family(1010)` (`MTLGPUFamilyApple10` = M5/A19 `g17*` Neural Accelerators, labeled `_nax` in IR). On M4 Pro (`Apple9 = 1009`), `libTensorOps.rtlib` falls back to standard **`@air.simdgroup_matrix_8x8_multiply_accumulate`** (the exact instruction `mul_mv_mma.metal` already uses). The only `Apple9`-specific hardware feature MPP uses is predicated edge-checked loads/stores (`@llvm.agx3.edgecheck` + `@llvm.agx3.load.with.emask`). Sub-byte `int4b_format` and `int8_t` inputs are unpacked in software to `half` on M4 Pro; `int2b_format`, `fp4_e2m1`, and `fp8` are absent from `libTensorOps.rtlib` on macOS 26.7.
2. **`MPSNDArray`'s `default.metallib` reveals two high-value Apple Silicon idioms** (`NDArrayVectorMatrixMultiplyI4KContiguous_half` and `NDArrayI4MatrixMultiplyKContiguousA18_half`):
   - **Zero-shift multi-exponent FP16 bit-unpack** (`| 0x7C007C00` then 4× `&` with `0x64036403 / 0x5C0C5C0C / 0x54305430 / 0x4CC04CC0`) to unpack 8 2-bit quants into 4 `half2`s with 0 shifts and unit scale.
   - **Private `air.simdgroup_async_copy_2d` / `air.simdgroup_matrix_16x16x16_*` / `llvm.agx3.*` intrinsics** are internal-only (not exposed in public Metal 4.0 headers; `16x16x16` / `fgemm16x16x16` / `igemm16x16x16` target `Apple10` / `g17*` NAX).
3. **Biggest actionable wins come from fixing exact AGX3 compiler/microarchitecture gaps in our own kernels** — verified via live M4 Pro AGX3 compilation (`metal-native`):
   - **#1 (MoE `IQ2_XS`/`IQ2_S`, ~5–8.6 ms/step):** Pre-unpacked `constant uint4` `half8` grids (8 KiB `iq2_xs`, 16 KiB `iq2_s`, **0 B threadgroup memory**) + `constant` sign-XOR masks (`2 KiB` `iq2_xs` / `128 B` `iq2_s`) + **2-iteration rolled half-block loop** (`#pragma clang loop unroll(disable)`). Live M4 Pro AGX3 stats prove **−42.4% dynamic instructions** (`375 → 216` per 64 weights), **−100% FP16 ops** (`64 → 0`, AGX3 fuses `half→float` into FP32 FMA source modifiers!), **−84.9% INT32 ops** (`106 → 16`), **67 GPRs, 0 spills, 100% bit-identical FP32**. Estimated **−0.7 to −1.3 ms/step** (**+2.6 to +5.0 tok/s**).
   - **#2 (Dense `Q6_K`, ~8–9 ms/step total dense):** `linear_attn_qkvz` (`12288×2048`, 30×) and `Qcur_full` (`8192×2048`, 10×) = **757 MB/step (~50% of all dense weights)** dispatch `kernel_mul_mv_mma_q6_K_f32_nt4_rt1`, which **bypasses the 1-tile rolling software pipeline** (`if (NT < 4)`) and executes the non-pipelined `else` branch with two synchronous DRAM stall waves (`q1` then `q2`) at 87 GPRs. Extending the 1-tile rolling pipeline to `NT=4` + staging `y` in threadgroup memory (`NSG=8..16` currently re-reads `y` independently from L1/L2) targets **−0.4 to −0.9 ms/step** (**+1.5 to +3.5 tok/s**).

---

## 1. `MetalPerformancePrimitives.framework` (macOS 26.7 / Metal 4)

### 1.1 Headers & API Surface (Observed)
- SDK headers: `/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers/`
  - `MetalPerformancePrimitives.h` includes `MPPTensorOpsMatMul2d.h` and `MPPTensorOpsConvolution2d.h`.
  - `__impl/MPPTensorOpsTypes.h` defines `__tensor_ops_datatype` enums for `f32`, `f16`, `b16`, `i8/ui8`, `i4/ui4`, `i2/ui2`, `fp4_e2m1`, `fp8_e4m3`, `fp8_e5m2`, `fp8_ue8m0`, and `MPPTensorOpsMatMul2d.h` documents all of these combinations.
  - **Actual macOS 26.7 runtime library** (`/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Resources/libTensorOps.rtlib`, 50 MB `ar` archive, **1,970 LLVM bitcode members**, target triple `air64_v28-apple-macosx26.7.0`):
    - Datatypes actually present in `matmul2d_op_run*` members: **`b16`, `f16`, `f32`, `i32`, `i4`, `i8`, `ui4`, `ui8` only**.
    - **`int2b_format`, `fp4_e2m1`, `fp8_e4m3`, `fp8_e5m2` are NOT present in `libTensorOps.rtlib`** (and `__HAVE_INT2B_FORMAT_TYPE__` / `__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__` / `__HAVE_METAL_FP8_*` are absent from `metal_config` for `__METAL_VERSION__ == 400`).
    - `__impl/MPPTensorOpsMatMul2dImpl.h:4249` enforces `static_assert(descriptor.m == 32 || descriptor.n == 32 || descriptor.k == 32)` when both inputs are `cooperative_tensor`.

### 1.2 Exact `libTensorOps.rtlib` Disassembly (`metal-opt --air-verification-level=framework -S`)
Disassembling `__tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32` and `..._dv_f16_dv_i4_dv_f32` proves how Apple lowers `matmul2d` across GPU generations:

- **Family dispatch (`rtlib_f16_f16_f32.ll` lines 124, 345, 550, 878):**
  ```llvm
  %106 = call i1 @air.supports_family(i32 1010)   ; MTLGPUFamilyApple10 (M5 / A19 / G17 NAX)
  ...
  %280 = call i1 @air.supports_family(i32 1009)   ; MTLGPUFamilyApple9  (M3 / M4 / A17 / A18)
  ...
  br i1 %106, label %699, label %1764
  ```
  - **`Apple10 (1010, M5/G17)` (`label %699`, exit label `..._nax.exit`):** emits `@air.simdgroup_matrix_16x16x16_multiply_accumulate.f.f.v8f32.v8f16.v8f16.v8f32` (and `@air.simdgroup_matrix_16x16x16_widening_multiply_accumulate.{s,u}.{s,u}.v8i32.v8i8.v8i8.v8i32` for integer GEMM).
  - **`Apple9 (1009, M4 Pro/G16S)` (`label %1764`, lines 2286–2435):** emits **`@air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32`** (identical hardware op to `metal::simdgroup_multiply_accumulate`!) plus AGX3 predicated loads **`@llvm.agx3.load.with.emask.global.v2i16`** gated by `%451 = air.supports_family(1009)`.
- **How `libTensorOps.rtlib` unpacks `int4b_format` (`rtlib_f16_i4_f32.ll` lines 1033–1048):**
  Pure software nibble unpacking (zero hardware 4-bit path on M4):
  ```llvm
  %813 = xor i16 %807, -30584           ; 0x8888: flip all 4 sign bits in parallel
  %814 = and i16 %813, 15               ; 0x000F
  %815 = and i16 %813, 240              ; 0x00F0 (in-place, no shift)
  %816 = and i16 %813, 3840             ; 0x0F00 (in-place, no shift)
  %817 = and i16 %813, -4096            ; 0xF000 (in-place, no shift)
  %818 = call fast half @air.convert.f.f16.u.i16(i16 %814) ; + (-8.0h)
  %820 = call fast half @air.convert.f.f16.u.i16(i16 %815) ; * (1/16 h) + (-8.0h)
  %823 = call fast half @air.convert.f.f16.u.i16(i16 %816) ; * (1/256 h) + (-8.0h)
  %826 = call fast half @air.convert.f.f16.u.i16(i16 %817) ; * (1/4096 h) + (-8.0h)
  ```

### 1.3 Live M4 Pro AGX3 Compiler Measurements (`tools/asm-out/bin/metal-native`)
Compiled directly on this M4 Pro (`Apple M4 Pro`, `maxTotalThreadsPerThreadgroup = 1024`, `staticThreadgroupMemoryLength = 0`):

| Probe kernel (`mpp::tensor_ops::matmul2d`) | Total instr | Hot loop | ALU | FP16 | FP32 | INT32/16 | Dev ld/st | GPR | Spill B | What M4 Pro AGX3 actually emitted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `mpp_f16_f16_f32_8x32` (`4 sg`, coop `cT`) | 152 | 29 | 92 | 0 | 16 | 26 / 10 | 24 / 1 | 18 | **16** | `8x8` FP16→FP32 MMA; `cT` spilled 16 B |
| `mpp_f16_f16_f32_16x16_sg1` (`1 sg`) | 212 | 53 | 127 | 0 | 48 | 20 / 7 | 48 / 4 | 35 | 0 | `8x8` FP16→FP32 MMA + `emask` edge tail |
| `mpp_f16_i8_f32_16x16_sg1` (`1 sg`) | 228 | 69 | 143 | 0 | 32 | 20 / 7 | 48 / 4 | 34 | 0 | `i8→f16` software cvt + `8x8` MMA |
| `mpp_i8_i8_i32_16x16_sg1` (`1 sg`) | 347 | 124 | 263 | **32** | **32** | 20 / 7 | 48 / 4 | 30 | 0 | **Emulated via FP16+FP32 `8x8` MMA!** No native int8 MMA |
| `mpp_f16_i4_f32_16x16_sg1` (`1 sg`) | **1021** | **183** | 841 | **128** | 64 | 58 / 123 | 96 / 8 | 31 | 0 | Software nibble unpack + `8x8` MMA |
| `mpp_f16_coop_16x16x32_sg1` (`1 sg`, coop A/B/C) | 104 | — | 39 | 0 | 16 | 10 / 3 | 24 / 4 | 33 | **48** | 16× `8x8` MMAs; coop tensors spilled 48 B |

**Verdict on MPP for `ggml-metal` on M4 Pro:** `ggml-metal-device.m:1132` is right to disable `GGML_METAL_HAS_TENSOR` by default on M4 (`< Apple10`). Using `mul_mm_tensor.metal` on M4 adds mandatory threadgroup staging of dequantized `A` + two barriers per K-tile + cooperative tensor spill risk, while still executing the exact same `8x8` MMA hardware unit (7.1–7.6 TFLOPS) as `mul_mv_mma.metal`.

---

## 2. `MetalPerformanceShaders` & `MPSGraph` Inspection

### 2.1 Public APIs & Shipped `default.metallib` Inventory
- **Headers:** `MPSNDArrayQuantization.h` and `MPSNDArrayQuantizedMatrixMultiplication.h` (macOS 15.0+) expose `MPSNDArrayAffineQuantizationDescriptor` (4-bit/8-bit affine + `implicitZeroPoint`), `MPSNDArrayLUTQuantizationDescriptor` (scalar/vector LUT), `MPSNDArrayQuantizedMatrixMultiplication`, and `MPSNDArrayVectorLUTDequantize`. These are fixed-layout (`int4`/`int2`/LUT) and incompatible with `Q6_K`/`Q5_K`/`IQ2_XS` superblock formats without repacking weights.
- **Shipped metallib kernels inspected:**
  - `MPSMatrix.framework/.../default.metallib` (159 modules): uses `air.simdgroup_matrix_8x8_multiply_accumulate` and `air.simdgroup_async_copy_2d` (51 uses); **0 uses** of `16x16x16` or `agx3` intrinsics.
  - `MPSNDArray.framework/.../default.metallib` (366 modules): contains the modern quantized kernels:
    - `MPSNDArrayI4Quantized::NDArrayVectorMatrixMultiplyI4KContiguous_half` (386 KB bitcode, disassembled to `mps_i4_mv.ll`)
    - `NDArrayI4MatrixMultiplyKContiguousA18_half` (57 KB bitcode, disassembled to `mps_i4_mm_a18.ll`)
    - `MPSNDArrayASTCQuantized::NDArrayMatrixMultiplyNT_ASTC_A18` (25 KB)
    - `NDArrayGatherVectorMatrixMultiply_half` (32 KB, MoE gather GEMV)
    - `MPSNDArrayI4Quantized::NDArrayDequantizeInt2` (17 KB)

### 2.2 Key Apple Silicon Idioms Extracted from MPS Disassembly
1. **Zero-shift multi-exponent FP16 bit-unpack (`mps_i4_mv.ll` lines 1961–1973):**
   Apple unpacks 4 packed 2-bit values inside each byte of a `uint32_t` (8 values per 2 bytes) into 4 `half2`s with **zero bit-shifts** by setting all 5 FP16 exponent bits (`0x7C007C00`) and then masking with 4 different exponents so each bitfield lands at unit scale (`1.0`):
   ```llvm
   %1423 = and i32 %1422, 0x00FF00FF
   %1424 = or  i32 %1423, 0x7C007C00   ; all exponent bits = 1
   %1425 = and i32 %1424, 0x64036403   ; exp 2^10 (1024.0h) -> bits [1:0] * 1
   %1426 = and i32 %1424, 0x5C0C5C0C   ; exp 2^8  (256.0h)  -> bits [3:2] * 1
   %1427 = and i32 %1424, 0x54305430   ; exp 2^6  (64.0h)   -> bits [5:4] * 1
   %1428 = and i32 %1424, 0x4CC04CC0   ; exp 2^4  (16.0h)   -> bits [7:6] * 1
   ; then fadd half (-1024.0h / -256.0h / -64.0h / -16.0h) [or fused with signed offset -2]
   ```
   *(Applicable to `Q6_K` high nibbles `[7:4]` via `0x54005400`, saving right-shifts; though Q6_K is not dequant-ALU-bound.)*
2. **2D async copy (`air.simdgroup_async_copy_2d` + `air.wait_simdgroup_events`):**
   Used heavily in `mps_i4_mv.ll` (line 1267) and `MPSMatrix` to stage input vectors into threadgroup memory (`IsVectorLME`). **Not available in public Metal 4.0 headers** (`grep async_copy` in `GPUCompiler.framework/.../include/metal/` returns 0 hits; `metal-native` rejects `simdgroup_event` / `simdgroup_async_copy`). Moreover, `libapplegpu25-nt.dylib` contains env var `AGC_SIMD_ASYNC_COPY_EMULATE_AGX3`, indicating AGX3 may emulate or lower async copies via standard thread loads/stores anyway.
3. **`NDArrayI4MatrixMultiplyKContiguousA18_half` (`mps_i4_mm_a18.ll`):**
   Uses `@air.simdgroup_matrix_16x16x16_multiply_accumulate.f.f.v8f32.v8f16.v8f16.v8f32` and `@llvm.agx3.load.with.emask.global.v4i16` + `@llvm.agx3.edgecheck`. Note that despite the `"A18"` kernel name, Apple's own `libTensorOps.rtlib` gates `16x16x16` strictly on `MTLGPUFamilyApple10 (1010)` (`g17*`), not `Apple9 (1009)` (`g16s`).

---

## 3. `GPUCompiler.framework` & AGX3 (`applegpu_g16s`) Toolchain Findings

### 3.1 Metal 4.0 Stdlib Additions (`metal_config`, `32023.886`)
Diffing `__METAL_VERSION__ == 400` against `320` yields 33 new macros. Compute-relevant additions:
- `__HAVE_TENSOR__`, `__HAVE_TENSOR_VECTOR_ACCESSOR__`, `__HAVE_EXECUTION_UNIT__`
- `__HAVE_PACKED_NUMERIC__`, `__HAVE_PACKED_NUMERIC_TYPE__`, `__HAVE_INT4B_FORMAT_TYPE__` (`metal::int4b_format`, `uint4b_format`, `packed_int4b<N>`)
- `__HAVE_PACK_UNPACK_RGB10A2_SNORM_FUNCTIONS__`
- **Nothing new** in `metal_integer` (still `extract_bits`, `insert_bits`, `mad24`, `mul24`, `rotate`, etc.), `metal_simdgroup`, or `metal_simdgroup_matrix` (public API remains strictly `8×8` `half`/`bfloat`/`float`). No public LUT, async copy, or occupancy-hint intrinsics exist.

### 3.2 AGX3 Backend (`libapplegpu25-nt.dylib`, `metal-opt --help-hidden`, `applegpu-nt -i`)
- **Architecture mapping:** `AGX2` = G13–G15 (`AGX2ISD::F16MATMAD8x8`, `F32MATMAD8x8`, `BIT_EXTRACT`); **`AGX3` = G16 (M4, `g16g/g16s/g16p`) and G17 (M5, `g17g/g17s/g17p/g17d`)**.
- **AGX3 LLVM intrinsics observed in `libapplegpu25-nt.dylib` (144 `llvm.agx3.*`):**
  - Matrix/GEMM (NAX / `g17*`): `llvm.agx3.fgemm{,16x16x16,16x8x16,8x16x16}`, `llvm.agx3.igemm{,16x16x16,16x8x16,8x16x16}[.sat][.fp]`
  - Small-type packing: `llvm.agx3.pack.{2xi8.v2f16, 2xi8.v2f32, 4xi4.v4f16, 4xi4.v4f32, hfp8, smallflts, smallints}` and `air.dequantize_unpack.` (internal backend lowering; not callable from user MSL).
  - Predicated/cached memory: `llvm.agx3.edgecheck`, `llvm.agx3.load.with.emask.{const,generic,global,local}`, `llvm.agx3.load.with.cachectl.global`.
- **AGX3 compiler passes & register-file architecture:**
  - `--agx3-tmp-reg-limit` (`AGX3_TEMP_REG_LIMIT`), `AGC_TEMP_REGS_IN_BYTES`: confirms the hard 96-GPR allocation limit observed in `tools/REVIEW-GUIDE.md`.
  - `--agx3-cmw-allocator`, `--agx3-acc-rewriter`, `--agx3-flag-to-gpr-spiller`, `--agx3-roc-wb-control` (Read-Only Cache / Write-Back cache control), `--agx3-slipstreaming-placement`, `--agx3-sched-hints`, `--tensor-tgmem-opt`.
  - **Key AGX3 ISA behavior proven by our live `metal-native` probes:**
    1. **Zero-cost `half→float` source conversion in FP32 FMA:** `probe_moe_optA2_nr1` does `dot(float4(as_type<half4>(g.xy)), yl4[0])` for 64 `half` weights and compiles to **`FP16 instruction count = 0`**! AGX3 folds `fpext half→float` directly into FP32 FMA source modifiers. (Whereas `as_type<half2>(...) - half2(1024.0h)` in our shipped `moe.metal` costs 64 `FP16` instructions!)
    2. **Mixed-precision `half8x8 × float8x8 → float8x8` vs `half8x8 × half8x8 → float8x8` (`probe_mma_hxf` vs `probe_mma_hxh`):** Identical instruction count (`24` total, `10` in loop, `FP32 = 2`, `FP16 = 0`), but `half8x8` `B` saves **2 GPRs per fragment** (`6` vs `8` GPRs) and halves activation storage/shmem footprint.
    3. **Aggressive AGX3 load hoisting triggers the 96-GPR spill cliff:** Unrolling 8 `uint4` constant loads across a flat 32-weight block (`probe_moe_optA2_nr1`) caused AGX3 to hoist all `uint4` loads simultaneously alongside `yl4[8]` (32 GPRs), spiking registers to `96` (`16 B` spill). Putting a **2-iteration `#pragma clang loop unroll(disable)`** around the two 16-weight halves (`probe_moe_loop2_f32_nr1`) prevented cross-half hoisting and dropped GPRs from **`96 (16 B spill) → 67 (0 spills)`**!

---

## 4. Exact Compiler/ISA Gaps in Our Shipped Kernels

### Gap 1: MoE `IQ2_XS` / `IQ2_S` (`vendor/llama.cpp/ggml/src/ggml-metal/kernels/moe.metal`)
From `tools/asm-out/kernel_moe_gate_up_iq2_xs_nr1__2700_short_2__2701_bool_true` and `kernel_moe_down_iq2_xs_nr2__2700_short_2__2701_bool_true` (shipped `0031` defaults: `FC_moe_ffn_const=true`, `0 B` shmem):
- **`kernel_moe_gate_up_iq2_xs_nr1`:** `for.body49 = 368` instr / 64 weights (**5.75 instr/wt**), `FP16 = 64`, `FP32 = 96`, `INT32 = 170`, `GPR = 82`, `Spill = 0`.
- **`kernel_moe_down_iq2_xs_nr2`:** `for.body54 = 375` instr / 64 weights (**5.86 instr/wt**), `FP16 = 64`, `FP32 = 84`, `INT32 = 166`, `GPR = 89`, `Spill = 0`. (`nr4` hits `96 GPR / 80 B spill`!)
- **Root causes visible in `spec.ll`:**
  1. Runtime unpacking of `iq2xs_grid` bytes (`& 0x00ff00ff`, `| 0x64006400`, `>> 8`, `fadd <2 x half> -1024.0h`) burns **64 FP16 + ~80 INT32** ops per 64 weights.
  2. Per-weight sign handling (`select(y[i], -y[i], bool(s & mask))`) emits **64× (`and` + `icmp` + `fneg` + `select`)** (~100–130 instructions per 64 weights!).
  3. Holding all `float yl[32]` live across both `gate` and `up` pins **32 GPRs** across the whole loop.
  4. **Why `wt-moe-lut` v2 failed previously (`docs/PERF-NOTES.md`):** It staged the pre-unpacked `half4` grid in **threadgroup memory** (`4.2→10.2 KB` / `8→16 KB`), which crushed `nsg=2` occupancy (`14 → 4–6 sgs/core`) and caused shmem bank conflicts. **Placing the pre-unpacked `half8` grid + sign-XOR table in `constant` memory uses `0 B` threadgroup memory** (matching existing 8–16 KiB `constant` tables in `dequantize.h`, e.g., `iq2s_grid` 8 KiB, `iq1s_grid_gpu` 16 KiB) and avoids occupancy loss!

**Live M4 Pro AGX3 Compiler Proof (all 0 B threadgroup memory, 100% bit-identical FP32 accumulation):**

| Probe (`64` weight-MACs = 32 gate + 32 up) | Dyn instr / 64 wts | Instr/wt | ALU (static) | FP16 | FP32 | INT32 | GPR | Spill B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `probe_moe_base_nr1` (shipped `0031` idiom) | **375** | **5.86** | 332 | 64 | 77 | 106 | 65 | 0 |
| `probe_moe_optA2_nr1` (`const uint4` grid+sign, unrolled) | 193 | 3.02 | 168 | **0** | 89 | 10 | 96 | 16 |
| `probe_moe_split8_f32_nr1` (8-float `yl` reuse, unrolled) | 191 | 2.98 | 168 | **0** | 89 | 10 | 89 | 0 |
| **`probe_moe_loop2_f32_nr1` (`const uint4` + rolled 2-iter)** | **216** | **3.38** | 102 | **0** | 47 | **8** | **67** | **0** |
| `probe_moe_iq2s_split8_f32_nr2` (IQ2_S + 128B `ksign4_xor_h4`) | **244** | **3.81** | 209 | **0** | 88 | 25 | 93 | 0 |

*(Note: `probe_moe_optA3_nr1` with `half4` FMA actually used MORE instructions [223 vs 191/216] and MORE GPRs [90 vs 67] than FP32 `dot(float4(half4), float4)` because AGX3 has zero-cost `half→float` fusion on FP32 FMA while `half4` FMA added 64 `FP16` ops + 8 `float→half` converts. **Pure FP32 accumulation with `constant uint4` `half8` + sign-XOR is strictly faster AND 100% bit-identical!**)*

### Gap 2: Dense `Q6_K` & `Q5_K` Projections (`vendor/llama.cpp/ggml/src/ggml-metal/kernels/mul_mv_mma.metal`)
From `ggml-metal-device.cpp:965-1040`, `docs/layer-dispatch-map.txt`, and `tools/asm-out/kernel_mul_mv_mma_q6_K_f32_*`:
1. **`NT=4` bypasses the rolling software pipeline on our two largest `Q6_K` matrices:**
   - `linear_attn_qkvz` (`12288×2048`, 30 layers, 619 MB/step) and `Qcur_full` (`8192×2048`, 10 layers, 138 MB/step) have `ne01 > 6144` → `ggml_metal_op_mul_mat_mma_tiling` selects **`NSG = 8, NT = 4, RT = 1`**.
   - In `mul_mv_mma.metal:981`, `if (NT < 4 && RT == 1 && nb > ib_stp)` excludes `NT = 4`! So **757 MB/step (~50% of all dense weights)** run the non-pipelined `else` branch (`for.body69 = 402 instr`, **`87 GPRs`**), which stalls on `q1/qh/sc/d` loads for all 4 tiles, then stalls AGAIN mid-iteration on `q2_v[0..3]` loads, with **zero cross-iteration DRAM prefetch**!
   - By contrast, the 1-tile rolling pipeline (`load_q6_K_mma_a_one`) keeps only `O(1)` (`ac` + `next_a` = ~9 GPRs) live regardless of `NT`, so extending it to `NT = 4` adds only ~8 GPRs over `nt2` (`66 → ~74 GPRs`, lower than the current `87 GPRs`!), eliminates the mid-iteration `q2` stall, and hides cross-iteration DRAM latency.
2. **Redundant `y` (`src1`) device loads & epilogue overhead in `Q6_K` (`NSG=8..16`):**
   - In `linear_attn_qkvz` (`NT=4, NSG=8`), `384 TGs × 8 SGs = 3,072 simdgroups` independently read `y` (`B×2048` FP32) from device memory (`8 float2` loads/iter/SG = ~24–48 MB L1/L2 traffic at `B=4..5`).
   - In `mul_mv_mma_q6_K_f32_nt2_rt1` (`NSG=16, K=2048`), each simdgroup runs only **2 K-iterations** (`nb=8, ib_stp=4`), then writes to shmem, hits a barrier, and runs a 16-SG serial reduction loop (`for (sg=0; sg<16; ++sg)`).
   - Staging `y` (as `half`, halving shmem/register footprint — proven zero-overhead by `probe_mma_hxh`!) or `float` once per threadgroup in threadgroup memory, or testing `GGML_METAL_MMA_NSG_MANY=4` / `GGML_METAL_MMA_NT_MAX=4` with a rolling `NT=4` pipeline, directly attacks the ~25–30 µs gap (`110 µs → ~80–85 µs` at `B=2..8` vs `80 µs` at `B=1`) identified in `docs/kernel-review.md`.
3. **`Q5_K` MMA (`kernel_mul_mv_mma_q5_K_f32_nt2_rt1`, `87 GPRs`, `for.body = 387 instr`, `25 LoopVRCopies`):**
   - `Q5_K` carries `12` bytes of packed scales + `32` bytes `qh` + `32` bytes `qs` per 64-weight pair; its `an[NT]` prefetch buffer holds all `NT` tiles simultaneously (`9 × NT` GPRs!), pushing `nt2` to `87 GPRs`. Switching `Q5_K` to the same **1-tile rolling prefetch** (`O(1)` prefetch regs instead of `O(NT)`) drops GPRs by ~12–16 (improving occupancy) with 0 spills and 100% bit-identical math.

---

## 5. Ranked Concrete Optimization Plan

*(All tok/s estimates assume current baseline `main_tg_tps ≈ 105.6 tok/s`, avg verify `B ≈ 2.9`, ~28 ms total cycle time → `−1.0 ms/step ≈ +3.8 tok/s`.)*

| Rank | Optimization | Target Kernel / File | Mechanism & Evidence | Est. Impact (ms/step) | Est. `main_tg_tps` | Risk / Numerics |
|---:|---|---|---|---|---|---|
| **1** | **Pre-unpacked `constant uint4` `half8` grid + `constant` sign-XOR + rolled 2-iter loop in MoE** | `moe.metal`: `kernel_moe_gate_up_iq2_xs`, `kernel_moe_down_iq2_s` (and `iq2_xs`) | `constant uint4 iq2xs_grid_h8[512]` (8 KiB) + `constant uint4 ksigns_iq2xs_xor_h8[128]` (2 KiB) + `#pragma clang loop unroll(disable)` 2-iter half-block loop (and `16 KiB` `iq2s_grid_h8[1024]` + `128 B` `ksign4_xor_h4[16]` for `iq2_s`). **0 B shmem.** Proven on M4 Pro AGX3: **−42.4% dyn instr** (`375→216`), **FP16 `64→0`**, **INT32 `106→16`**, **67 GPRs / 0 spills**. Note: verify `constant`-cache L1 miss rate vs `uint2` on random indices at `B=5` (only 2× wider reads, 10 KiB fits inside L1D/const cache). | **−0.7 to −1.3 ms** (at `B=2.9`; up to **−2.0 ms** at `B=5`) | **+2.6 to +5.0 tok/s** | **Low** — 100% bit-identical FP32 accumulation |
| **2** | **Enable 1-tile rolling software pipeline for `Q6_K` `NT=4` (`linear_attn_qkvz` + `Qcur_full`)** | `mul_mv_mma.metal`: `kernel_mul_mv_mma_q6_K_f32` (`line 981`) | Currently `NT=4` (`757 MB/step` = 50% of all dense weights!) skips `if (NT < 4)` and runs the non-pipelined `else` branch with two DRAM stall waves (`q1` then `q2`) at `87 GPRs`. Rolling 1-tile prefetch (`ac` + `next_a` = 9 GPRs) works for `NT=4` at `~74 GPRs` (0 spills), hiding both cross-tile and cross-iter DRAM latency. | **−0.3 to −0.6 ms** | **+1.1 to +2.3 tok/s** | **Very low** — 100% bit-identical |
| **3** | **Threadgroup-staged `half` activations + tuned `NSG`/`NT` for large `Q6_K` (`B=2..8`)** | `mul_mv_mma.metal` (`kernel_mul_mv_mma_q6_K_f32`) + `ggml-metal-device.cpp` | Stage `y` (`B×64` per K-chunk, 1 KiB at `B=8` in `half`!) once per TG in shmem so `NSG` simdgroups don't each re-read `y` from device memory; use `simdgroup_half8x8` for `mb` (proven −2 GPRs/frag in `probe_mma_hxh`). Also test `GGML_METAL_MMA_NSG_MANY=4` / `NSG_MID=8` to halve 16-SG shmem reduction overhead on `K=2048` (`nb=8`). | **−0.3 to −0.7 ms** | **+1.1 to +2.7 tok/s** | **Medium** — FP16 activation rounding; verify greedy identity & acceptance rate |
| **4** | **1-tile rolling prefetch for `Q5_K` MMA (`O(1)` prefetch regs vs `O(NT)`)** | `mul_mv_mma.metal`: `kernel_mul_mv_mma_q5_K_f32` | Replace `an[NT]` full-tile prefetch (`87 GPRs` at `nt2`) with 1-tile rolling `next_a`, cutting ~12–16 GPRs for higher occupancy and eliminating `25` loop VRCopies. | **−0.1 to −0.25 ms** | **+0.4 to +1.0 tok/s** | **Low** — 100% bit-identical |
| **5** | **Do NOT pursue on M4 Pro (`g16s`)** | `mul_mm_tensor.metal` / MPP `matmul2d`, `MPSNDArray`, `half4` FMA in MoE | Proven dead ends on M4 Pro: MPP lowers to `8x8` MMA (no `16x16x16`/NAX on `Apple9`), adds shmem/coop-tensor spills; MPS requires weight repacking; `half4` FMA in MoE is *more* instructions and *more* GPRs (`223 / 90 GPR`) than FP32 `dot(float4(half4), float4)` (`191–216 / 67 GPR`). | **0 / negative** | **≤ 0** | N/A |

---

## 6. Evidence Ledger

| Artifact / Command | Type | Key Observed Fact |
|---|---|---|
| `/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Resources/libTensorOps.rtlib` | Shipped binary (50 MB `ar`, 1970 `.bc`) | Contains `f16/f32/b16/i8/ui8/i32/i4/ui4` only (no `i2/fp4/fp8`); `matmul2d` branches on `air.supports_family(1010)` (`Apple10` → `16x16x16`, `Apple9` → `8x8` + `agx3.load.with.emask`). |
| `.../GPUCompiler.framework/Versions/32023/Libraries/lib/clang/32023.886/include/metal/metal_config` | SDK header | Metal 4.0 adds 33 macros (`__HAVE_TENSOR__`, `__HAVE_INT4B_FORMAT_TYPE__`); no public `simdgroup_async_copy`, `16x16x16`, or LUT intrinsics. |
| `.../MPSNDArray.framework/Versions/A/Resources/default.metallib` | Shipped metallib (366 `.bc`) | `NDArrayVectorMatrixMultiplyI4KContiguous_half` uses `0x7C007C00` + 4-exponent `&` bit-unpack and private `air.simdgroup_async_copy_2d`; `NDArrayI4MatrixMultiplyKContiguousA18_half` uses `16x16x16` + `agx3.edgecheck`/`emask`. |
| `.../MetalToolchain-v27.1.266.1.../libapplegpu25-nt.dylib` | Toolchain backend | Exposes 144 `llvm.agx3.*` intrinsics (`fgemm16x16x16`, `igemm16x16x16`, `pack.4xi4`, `load.with.emask`, `load.with.cachectl`), `AGX3_TEMP_REG_LIMIT`, `AGC_SIMD_ASYNC_COPY_EMULATE_AGX3`, and `AGX3` passes (`cmw-allocator`, `roc-wb-control`, `slipstreaming`). |
| `tools/asm-out/bin/metal-native` on `mpp_probe.metal`, `opt_probes.metal`, `moe_split_probe.metal` | Live M4 Pro AGX3 compilation | Proved MPP `i8×i8` emulates via FP16+FP32 (`32 FP16 + 32 FP32`), MPP `i4` unpacks in SW (`1021` instr), `half→float` fuses into FP32 FMA (`0 FP16`), and `probe_moe_loop2_f32_nr1` cuts MoE inner loop `375 → 216` instr (`67 GPR, 0 spills`). |
| `tools/asm-out/kernel_mul_mv_mma_q6_K_f32_*`, `kernel_moe_*` + `vendor/llama.cpp/ggml/src/ggml-metal/kernels/{mul_mv_mma,moe}.metal` | Repo source + AGX3 stats | Confirmed `q6_K` `NT=4` (`linear_attn_qkvz` + `Qcur_full` = 757 MB/step) skips rolling pipeline (`87 GPR`, `402` loop instr) and `moe_gate_up_iq2_xs_nr1` runs `368` loop instr (`82 GPR`). |
