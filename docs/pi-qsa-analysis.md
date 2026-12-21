# Qwen4-35B-A3B QSA (`depth > 2048`) on Metal — Root-Cause Analysis & Implementation

Branch: `pi-qsa` in `vendor/wt-pi-qsa` (base `9206490`, series 0001–0044).

## 1. Root Cause of the `depth > 2048` Slowdown

Live `pi` profiling (`depth 4.0K–5.8K`, `bench/pi-profile/prof_d4096_p3.log` vs `prof_d0_p3.log`, `B=3`) showed every verify step (`B=1..5`) slowed by `+1.04` to `+2.01 ms/step` once context crossed Qwen4's `2,048`-token QSA threshold (`indexer_top_k = 2048`, `indexer_kpool = 4`, `512` selected blocks + `3` tail cells = `2,051` cells/token across 10 target QSA layers + 1 MTP layer; `DK = DV = 256`, `n_head = 16`, `n_head_kv = 2`, `F16` KV cache).

### (a) Why `resolve_fused_ops` rejected "Flash Attention over K/V rows" on Metal
- `ggml-metal` **already implements** `GGML_OP_FLASH_ATTN_EXT` with `src[5]` (`kv_rows`):
  - `fa_vec` (`kernels/fa_vec_common.metal`) reads K/V rows directly through `kv_rows` (`FC_flash_attn_ext_vec_has_rows`) with zero gather copy.
  - Non-vec FA (`fa_f16` / `fa_tensor`) gathers referenced rows via `kernel_flash_attn_ext_rows` (`kernels/fa_aux.metal`).
- Every precondition in `ggml_metal_device_supports_op` for `GGML_OP_FLASH_ATTN_EXT` with `src[5]` passes for Qwen4-35B-A3B.
- However, `src/models/qwen4exp.cpp` tags both `sel_rows` (`I32`) and `sel` (`F16`) — created by `qsa_top_k_rows()` using `GGML_OP_CUSTOM` internal op `"ggml_internal_top_k_rows"` — with `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS`.
- CPU, CUDA, Vulkan, and SYCL all implement `"ggml_internal_top_k_rows"`, but **`ggml-metal` had no `GGML_OP_CUSTOM` handler**, so `resolve_fused_ops` placed those nodes on CPU and disabled `cparams.fused_kv_rows`.

### (b) Why `FLASH_ATTN_EXT` jumped `350 us -> 1,257 us` (+907 us at `B=3`, ~+1.4 ms at `B=5`)
With `fused_kv_rows = false`, `qwen4exp` fell back to the `n_kv`-wide mask path (`use_sparse = true`, `n_kv_max = 2051` -> `n_kv_max_padded = 2080`):
1. `FILL` (`f16[n_kv]`) + `TOP_K_MASK` (`f16[n_kv, B]`, 2 kernels + barrier) = **128 us** at `4K` (scales `O(n_kv * B)`).
2. `kernel_flash_attn_ext_vec_idx` scanned all `n_kv * B` mask entries + barrier (~**100 us** at `4K`, scales `O(n_kv * B)`).
3. `ggml_metal_op_flash_attn_ext` forced `use_sparse` onto `fa_vec_baseline_cfg(256, 256)` = **`{ Q = 1, NE = 1 }`**:
   - Lost `Q > 1` K/V reuse across consecutive speculative verify tokens (`B = 2..5` share >90–95% of their top-512 blocks, yet every query loaded `2,051` K/V rows separately: `B × 4.2 MB` logical reads/layer).
   - Lost `NE = 2` (Apple9 tuned choice even at `B = 1`).
4. In `kernels/fa_vec_common.metal`, the dynamically indexed `qk_t mqk[Q][C/NE]` array (`mqk[qq][tx]`) caused massive thread-private stack spills in AGX codegen whenever `Q > 1` or `NE > 1`:
   - `q1_ne2`: `96 regs, 32 B spilled`
   - `q2_ne2` (Apple9 tuned `B >= 2` kernel): `96 regs, 336 B spilled`
   - `q4_ne1`: `88 regs, 528 B spilled`
   - `q4_ne2`: `96 regs, 608 B spilled`
5. Latent bug in `ggml_metal_op_flash_attn_ext` for `has_rows` prefill (`ne01 = 2, ne03 = 512`): `extra_tmp` reserved `541 MB` and dispatch used `nwg = 32` (`262K` threadgroups) instead of `nwg = 1`.

### (c) QSA Indexer Breakdown (`prof_d4096_p3.log`, 10 target layers at `B=3`)
- `GET_ROWS gather_pooled` (`f16 -> f32 [128, n_pool]`): **155 us** at `4K` (~310 us @ `8K`, ~620 us @ `16K`, ~1.24 ms @ `32K`) — converts F16 pooled keys to F32 and writes 557 KB–4.2 MB/layer, only for `LIGHTNING_INDEXER` to immediately convert them right back to `half`!
- `FILL weights` (`f32[4, B]` constant `1/sqrt(128)`): **22 us** (10 dispatches + barriers).
- `LIGHTNING_INDEXER` (`[1088, 3]`): **105 us** (reading F32 instead of F16).
- `TOP_K` (`[1088 -> 512, 3]`): **92 us** — `kernel_top_k_f32_i32` runs 1024 threads (32 warps) per row (~1 element/thread at `4K`) and reads `src0_row` from device memory **6 times** (4 radix passes + count + write).

---

## 2. Implemented Optimizations (all behind env kill switches)

### 1. Metal `ggml_internal_top_k_rows` + Dual-Output Fusion (`GGML_METAL_TOP_K_ROWS`, `GGML_METAL_FUSE_TOP_K_ROWS`)
- Added `GGML_OP_CUSTOM` (`"ggml_internal_top_k_rows"`) support in `ggml-metal-device.m`, `ggml-metal-device.cpp`, `ggml-metal-ops.cpp`, `ggml-metal.cpp`, `kernels/misc.metal`.
- **Ungrouped (`n_group == 1`)**: `kernel_top_k_rows_ug_{i32,f16,f32}` — in-place ascending bitonic sort of `n_top` picks in threadgroup memory (100% identical to CPU `std::sort`), then coalesced write of `n_res` entries.
- **Grouped (`n_group > 1`)**: `kernel_top_k_rows_gr_{i32,f16,f32}` — bit-packs `rows_of` in threadgroup memory (`2/4/8/16/32` bits/pick for `n_group <= 2/4/8/16/32`, fitting up to `114K` picks at `n_group=2`, `57K` at `n_group=4`, `28K` at `n_group=8` in 28 KiB shmem = **zero device scratch traffic** up to >100K context), with automatic device-scratch fallback (`bpp = 0`, `ggml_metal_op_top_k_rows_extra`) for larger cases.
- **Dual-output fusion (`GGML_METAL_FUSION_TOP_K_ROWS_PAIR`)**: fuses adjacent `(I32 cell list, F16/F32 mask)` `ggml_internal_top_k_rows` pairs into a single kernel dispatch (`FC_TOP_K_ROWS + 3`).

### 2. `fa_vec` Spill Elimination + `has_rows` Prefill Fix + Spec-Decode Grouping (`LLAMA_KV_ROWS_DECODE_GROUP`, `GGML_METAL_FA_VEC_ROWS_Q4`)
- Eliminated `qk_t mqk[Q][C/NE]` in `kernels/fa_vec_common.metal` by writing `ss[qq*C + col]` directly from lane `tx == 0` inside each `cc` step (also removing the per-step `simd_shuffle` broadcast).
- Deferred `rows_list -> spidx` load in `fa_vec_common.metal` until after the all-`-INF` block skip (`if (!any_finite) continue;`).
- Fixed `has_rows` large-batch (`ne01 * ne03 > 32`) `nwg = 1` dispatch and capped `extra_tmp` at `min(ne01 * ne03, 32)` queries (16.9 MB instead of 541 MB on 1024-token prefill reserve). Passed `ne11_attn` to `fa_vec_pick`.
- Enabled decode token grouping in `qwen4exp.cpp` `sel_group` (`LLAMA_KV_ROWS_DECODE_GROUP`, default `4` for single-sequence `B = 2..8`; `1` reverts to ungrouped) paired with spill-free `{ Q = 4, NE = 1 }` (`GGML_METAL_FA_VEC_ROWS_Q4`, default `1`) when `has_rows && ne01 >= 3 && dk == dv == 256 && F16` — loading the shared top-k K/V rows **once** across up to 4 verify tokens.

### 3. Fused `GET_ROWS (gather_pooled) + [FILL weights] + LIGHTNING_INDEXER` (`GGML_METAL_FUSE_INDEXER_GATHER`)
- Added `FC_lightning_indexer_indexed` (`FC_LIGHTNING_INDEXER + 1`) and `FC_lightning_indexer_const_w` (`FC_LIGHTNING_INDEXER + 2`) to `kernel_lightning_indexer` (`kernels/fa_aux.metal`).
- Added `GGML_METAL_FUSION_LIGHTNING_INDEXER_GATHER` in `ggml-metal-fusion.cpp` and expanded `q` before `score` in `qwen4exp.cpp` `build_qsa_mask` so `GET_ROWS -> RESHAPE -> FILL -> LIGHTNING_INDEXER` stay adjacent.
- Reads F16 pooled keys directly from the indexer cache via `pool_cells`: **100% bit-identical** (`half -> half` == `half -> float -> half`), eliminates `GET_ROWS` and `FILL` dispatches/barriers, and halves K read bandwidth.

### 4. Register-Cached `TOP_K` for Medium Rows (`GGML_METAL_TOP_K_REG`)
- Added `kernel_top_k_f32_i32_reg` in `kernels/argsort.metal` (`ncols <= 2048` at `256` threads, `2048 < ncols <= 4096` at `512` threads; covers QSA up to `depth = 16,384`): caches up to 8 keys/thread in unrolled registers so `src0_row` is read **once** from device memory instead of 6 times, with 8–16-warp barriers instead of 32-warp barriers. Bit-identical to `kernel_top_k_f32_i32`.

---

## 3. Static Metal ASM Verification (`tools/metal-asm.sh`)

| Kernel | Before (Regs / Spills) | After (Regs / Spills) | Instrs |
|---|---:|---:|---:|
| `fa_vec_f16_dk256_dv256_q1_ne2` (rows) | 96 regs / **32 B** | **60 regs / 0 B** | 1920 |
| `fa_vec_f16_dk256_dv256_q2_ne1` (rows) | — | **54 regs / 0 B** | 3263 |
| `fa_vec_f16_dk256_dv256_q2_ne2` (rows) | 96 regs / **336 B** | 96 regs / 32 B | 3161 |
| `fa_vec_f16_dk256_dv256_q4_ne1` (rows) | 88 regs / **528 B** | **84 regs / 0 B** | 5359 |
| `kernel_top_k_rows_ug_f16` (both=1) | — | **35 regs / 0 B** | 364 |
| `kernel_top_k_rows_ug_i32` (both=0) | — | **30 regs / 0 B** | 341 |
| `kernel_top_k_rows_gr_f16` (bpp=4, both=1) | — | **30 regs / 0 B** | 606 |
| `kernel_top_k_rows_gr_i32` (bpp=2, both=0) | — | **23 regs / 0 B** | 484 |
| `kernel_top_k_rows_gr_f16` (bpp=0, dev) | — | **31 regs / 0 B** | 530 |
| `kernel_lightning_indexer_f16` (idx+cw) | — | **49 regs / 0 B** | 371 |
| `kernel_top_k_f32_i32_reg` | — | **57 regs / 0 B** | 850 |

---

## 4. Projected Per-Step Savings (10 Target QSA Layers)

| Depth | `B = 3` est. savings | `B = 5` est. savings | Main contributors |
|---|---:|---:|---|
| `4K` | **~0.9–1.1 ms/step** | **~1.2–1.5 ms/step** | `fa_vec` Q=4/0-spill + no `vec_idx`/`TOP_K_MASK`/`FILL` + fused `GET_ROWS+LI` + `TOP_K_REG` |
| `8K` | **~1.3–1.5 ms/step** | **~1.7–2.0 ms/step** | Above + 2× larger `TOP_K_MASK`/`vec_idx`/`GET_ROWS`/`TOP_K` avoided |
| `16K` | **~2.1–2.3 ms/step** | **~2.6–3.0 ms/step** | Above + 4× larger linear-depth ops eliminated |
| `32K` | **~3.4–3.6 ms/step** | **~4.2–4.6 ms/step** | Above + 8× larger linear-depth ops eliminated |

Plus ~80–120 us saved per MTP draft step (`B = 1` QSA layer).

## 5. Verification Plan (for GPU runner)
1. Correctness:
   ```sh
   tools/gpu-lock.sh ./vendor/wt-pi-qsa/build/bin/test-backend-ops -b MTL0 -o CUSTOM
   tools/gpu-lock.sh ./vendor/wt-pi-qsa/build/bin/test-backend-ops -b MTL0 -o FLASH_ATTN_EXT
   tools/gpu-lock.sh ./vendor/wt-pi-qsa/build/bin/test-backend-ops -b MTL0 -o LIGHTNING_INDEXER
   tools/gpu-lock.sh ./vendor/wt-pi-qsa/build/bin/test-backend-ops -b MTL0 -o TOP_K
   ```
2. Step-time A/B at `depth=4096` and `depth=8192` (`llama-bench -p 1,2,3,4,5 -n 0 -d 4096,8192`) and server A/B with greedy-output hash check (`LLAMA_KV_ROWS_DISABLE=1 GGML_METAL_FUSE_INDEXER_GATHER=0 GGML_METAL_TOP_K_REG=0` vs default, plus `LLAMA_KV_ROWS_DECODE_GROUP=1` vs `2` vs `4` and `GGML_METAL_FA_VEC_ROWS_Q4=0` vs `1`).
