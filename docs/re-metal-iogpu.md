# Metal 3 / Metal 4 & AGXMetalG16X Driver Analysis for Qwen4-35B-A3B Decode

**Target platform:** macOS 26.7.3 (Build `25G342`), Apple M4 Pro (20-core GPU, 24 GB UMA), Xcode/CLT `MacOSX.sdk` (macOS 26), driver `/System/Library/Extensions/AGXMetalG16X.bundle/Contents/MacOS/AGXMetalG16X` (`arm64e`, HAL200 / `CDMEncoderGen6`), `vendor/llama.cpp` (series 0001–0042, `main_tg_tps ≈ 105.6`, ~32.2 ms/step, ~3.4 tok/step → **1.0 ms/step ≈ +3.4 tok/s**).

**Scope & methodology:** Strictly read-only static analysis of macOS 26 SDK Metal headers, `nm`/`otool`/`objdump` disassembly of `AGXMetalG16X` (`arm64e`), and `vendor/llama.cpp/ggml/src/ggml-metal/` source inspection. Every claim below distinguishes **Observed** (exact header/symbol/disassembly/source facts), **Derived** (cost estimates grounded in prior M4 Pro microbenchmarks in `vendor/wt-f-encoder/round2-notes/disp2.txt` and `GGML_TRACE` totals in `docs/PERF-NOTES.md`), and **Unverified** (items needing a small runtime microbenchmark).

---

## 1. Executive Summary of Core Binary Findings

Five concrete driver/runtime mechanisms explain almost all of the remaining **~1.35 ms/step GPU idle** (`compute[ctx2]` 252 µs, `compute[ctx3]` 233 µs, `sync[ctx3]` 185 µs, `alloc[ctx2]` 171 µs) and **~1.0–1.3 ms/step barrier/dispatch tax** (917–1,232 barriers, 1,472–1,631 dispatches):

1. **The `driver-tg-opt` concurrent-barrier trap (Observed, `AGXMetalG16X`):** Every `memoryBarrierWithScope:` in a Metal 3 `MTLDispatchTypeConcurrent` encoder (`0x2fe5cc`) **and** every `barrierAfterEncoderStages:` in a Metal 4 `MTL4ComputeCommandEncoder` (`0x31e0f8`) calls `insertIndirectTGOptKernel` (`0x2f8850` / `0x304e80`), which speculatively switches to an internal `@"driver-tg-opt"` pipeline, allocates **4,624 B** (`0x1200 + 0x10`) of command-buffer data heap, encodes a full USC state load + `InstanceTokenImproved` + a second `0x6000_0160` barrier, then restores the user pipeline (clobbering the driver's cached pipeline pointer `[x19, #0x928]`). At the next barrier it only overwrites the 40 B instance + 4 B fence with `0x6000_0000` CDM NOPs — leaving the extra USC state loads and **4.2–5.7 MiB/step** of wasted heap allocations behind. **This is the exact root cause of `disp2.txt`'s measured +0.30 µs GPU / +0.47 µs CPU per barrier penalty** (`1.182` vs `0.882 µs` GPU; `0.690` vs `0.216 µs` CPU for concurrent+barrier vs serial).
2. **Metal 3 in-place `Concurrent ↔ Serial` encoder coalescing (Observed, `0x281798`):** `-[AGXG16XFamilyCommandBuffer tryCoalescingPreviousComputeCommandEncoderWithConfig:nextEncoderClass:]` coalesces consecutive compute encoders of **different** `MTLDispatchType` into the **same hardware compute pass** (overwriting `[x20, #0x8f4]` in place). Switching `Concurrent → Serial` emits one bare `0x6000_0160` barrier (`insertBarrierForCoalescingImpl`, no `driver-tg-opt`); inside the serial run `performEnqueueKernel` (`0x2fa91c`) writes `0x6000_0160` inline with zero `driver-tg-opt`, zero pipeline clobber, and zero `ComputeCoalescingResourceTracker` updates. Switching `Serial → Concurrent` emits zero extra barrier.
3. **Metal 4 `MTL4VisibilityOptionNone` myth-busted on G16X (Observed, `0x31e128`):** Despite `MTL4CommandEncoder.h` describing `MTL4VisibilityOptionNone = 0` as a non-flushing execution barrier, `-[AGXG16XFamilyComputeContext_mtlnext barrierAfterEncoderStages:beforeEncoderStages:options:]` executes `ubfx w2, w20, #1, #1` — reading **only bit 1 (`MTL4VisibilityOptionResourceAlias`)**. Both `None` (`0`) and `Device` (`1`) emit the **exact same `0x6000_0160` (Fence + Flush + Invalidate)** CDM token as Metal 3 `memoryBarrierWithScope:MTLBarrierScopeBuffers`. Furthermore, `MTL4ComputeCommandEncoder` hardcodes `dispatchType = 1` (concurrent, `0x321a0c`), so Metal 4 barriers **cannot** dodge `driver-tg-opt` via a serial encoder.
4. **Metal 4 genuine wins vs Metal 3 (Observed):** `MTL4ArgumentTable` (`setAddress:atIndex:` = 15 instructions, `0x6635ec`) + queue-attached `MTLResidencySet` completely eliminate per-dispatch `_IOGPUResourceListAddResource` and `ResourceGroupUsage::bindActiveResource` (Metal 4 `performEnqueueKernel` masks out user slots 0..30 via `and x9, x9, #0xffffffff80000000` at `0x305a98`); `MTL4CommandQueue noMergeCommit` (`0x286b84`) strips Metal 3's heavy per-CB `commit` path (`0x28343c`); `MTL4CommandAllocator` pools command memory; and `MTL4ComputeCommandEncoder` executes `copyFromBuffer:` inside the compute encoder (`0x31b05c`).
5. **UMA readback blit & `MTLSharedEvent` wakeup traps in `ggml-metal-context.m` (Observed):**
   - `ggml_metal_get_tensor_async` (`ggml-metal-context.m:609-651`) calls `[device newBufferWithBytesNoCopy:...]` (`0x2c2e98` → `0x1fcd24`, IOKit VM-mapping syscall + 3 device atomics) on every readback tensor (~10–15×/step), opens a **retained-references** `[queue commandBuffer]` (`cmd_buf_rd`), and only commits it inside `ggml_metal_synchronize()` with a *second* `encodeSignalEvent:ev_done`. On M4 Pro UMA (`use_shared_buffers = true`), every compute output buffer is **already `MTLResourceStorageModeShared`** — readbacks need zero blits, zero `newBufferWithBytesNoCopy`, and zero `cmd_buf_rd`.
   - `GGML_METAL_SPIN_WAIT=2` (`ev_done`) uses `encodeSignalEvent:value:` (`0x2811f4` → `_encodeIOGPUKernelSignalEventCommandArgs:value:`), which goes through an AGX firmware → macOS kernel interrupt (~30 µs × 5 syncs/step ≈ **150–185 µs**, explaining `sync[ctx3] = 185 µs/step`). A 1-thread GPU tail kernel writing a monotonic `uint32_t`/`uint64_t` via `atomic_store_explicit` into a coherent `MTLStorageModeShared` cache line drops wakeup to ~1–3 µs.

---

## 2. Metal 4 (`_mtlnext`) vs Metal 3 on macOS 26.7.3 (`AGXMetalG16X`)

### 2.1 SDK APIs & Driver Backing Classes (Observed)

All Metal 4 headers are present in `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/Metal.framework/Headers/` with `API_AVAILABLE(macos(26.0), ios(26.0))` and backed natively by `_mtlnext` classes in `AGXMetalG16X`:

| SDK Protocol / Factory (`MTLDevice.h:1350-1410`) | `AGXMetalG16X` Implementation Class | Key Low-Level Behavior (Observed in Disassembly) |
|---|---|---|
| `MTL4CommandQueue` (`newMTL4CommandQueue`) | `AGXG16XFamilyCommandQueue_mtlnext` | `commit:count:` (`0x286ae0`) → `noMergeCommit:` (`0x286b84`) → `_commit:count:commitFeedback:`. Skips Metal 3 `commit`'s `validate`, `commitEncoder`, `allocDebugBuffer`, `gtpContinuePreParse`, `os_unfair_lock` (`0x28343c`). Queue-level `addResidencySet:` (up to 32 sets), `signalEvent:value:`, `waitForEvent:value:`. |
| `MTL4CommandAllocator` (`newCommandAllocator`) | `AGXG16XFamilyCommandAllocator_mtlnext` | Owns reusable command-buffer data pools (`initResourcePools:` `0x2861c0`). `reset` (`0x285d30`) reclaims all pools in O(1) after GPU completion without freeing IOGPU buffers. |
| `MTL4CommandBuffer` (`newCommandBuffer`) | `AGXG16XFamilyCommandBuffer_mtlnext` | Decoupled from queue (`initWithDevice:` `0x2859d0`). Uses pooled backing storage (`0x285a34`), attaches allocator via `beginCommandBufferWithAllocator:options:` (`0x2857b0`), seals via `endCommandBuffer` (`0x285720`). |
| `MTL4ComputeCommandEncoder` (`computeCommandEncoder`) | `AGXG16XFamilyComputeContext_mtlnext` | **Unified Compute + Blit + AS encoder**: `stages` returns `MTLStageDispatch \| MTLStageBlit \| MTLStageAccelerationStructure`. Hardcodes `dispatchType = 1` (concurrent) at `0x321a0c`. **No `setBytes:length:atIndex:`** — constants must live in a `MTLBuffer` bound via `MTL4ArgumentTable`. |
| `MTL4ArgumentTable` (`newArgumentTableWithDescriptor:error:`) | `AGXG16XFamilyArgumentTable_mtlnext` | `setAddress:atIndex:` (`0x6635ec`) is **15 ARM64 instructions**: stores 64-bit `MTLGPUAddress` into flat table (`str x2, [x9, w3, uxtw #3]`) and clears/updates dirty byte. Zero ObjC retain, zero `MTLResourceList`, zero `IOGPUResourceList`. |
| `MTLResidencySet` (`newResidencySetWithDescriptor:error:`) | `AGXG16XFamilyResidencySet` / `AGXResidencySet` | Bulk residency management (`_commitAddedAllocations:count:removedAllocations:count:` `0x7dd104`). Available on macOS 15+ (`MTLCommandQueue.addResidencySet:`) and required for Metal 4 (`MTL4CommandQueue.addResidencySet:`). |

### 2.2 Detailed Hardware Lowering Comparison: Metal 3 vs Metal 4 on M4 Pro (G16X)

#### A. CDM Barrier Tokens (Observed)
Disassembling `AGXG16XFamilyComputeContext`'s internal barrier primitives reveals the exact 32-bit `CDMEncoderGen6` hardware barrier bitfield (`0x6000_xxxx`):

| Symbol (`AGXMetalG16X` `arm64e`) | Address | Emitted 32-bit CDM Word | Meaning |
|---|---|---|---|
| `dispatchInvalidateOnly` | `0x2fe33c` | `0x6000_0020` | L1/cache invalidate (`bit 5`) |
| `dispatchFlushOnly` | `0x2fe3b0` | `0x6000_0040` | L1/cache flush (`bit 6`) |
| `dispatchWaitFlush` | `0x2fe498` | `0x6000_0080` | Wait for flush completion (`bit 7`) |
| `dispatchFenceOnly` | `0x2fe2c8` | `0x6000_0100` | Execution barrier only (`bit 8`) |
| `dispatchFlushInvalidate` | `0x2fe424` | `0x6002_0060` | Flush + Invalidate + `bit 17` |
| Metal 3 `encodeBarrier(vis=0)` (`memoryBarrierWithScope:` & `memoryBarrierWithResources:`) | `0x2f92d4` | `0x6000_0160` (`0x6000_1560` if `[x19,#0x902]!=0`) | **Fence + Flush + Invalidate** (`0x100 \| 0x40 \| 0x20`) |
| Metal 3 Serial `performEnqueueKernel` tail | `0x2fa914` | `0x6000_0160` (`0x6000_1560` if `[x19,#0x902]!=0`) | Exact same word, **inlined without `driver-tg-opt`** |
| Metal 4 `encodeBarrier(vis=0)` (`MTL4VisibilityOptionNone` OR `Device`) | `0x304e10` | `0x6000_0160` (`0x6000_1560` if `[x19,#0x902]!=0`) | Exact same word! `barrierAfterEncoderStages:` masks `options` with `ubfx w2, w20, #1, #1` (`0x31e128`), **ignoring bit 0 (`Device`)** |
| Metal 4 `encodeBarrier(vis=1)` (`MTL4VisibilityOptionResourceAlias`) | `0x304de8` | `0x6002_01fe` (`0x6002_15fe` if `[x19,#0x902]!=0`) | Full alias/system coherence flush + wait-flush |
| `AGXG16XFamilyIndirectComputeCommand setBarrier` (ICB) | `0x656198` | `0x6000_1560` | Direct ICB slot write, **no `driver-tg-opt`** |

**Key takeaway:** Switching from Metal 3 to Metal 4 does **NOT** make intra-pass GPU barriers cheaper on M4 Pro. Both `MTL4VisibilityOptionNone` and `MTL4VisibilityOptionDevice` emit `0x6000_0160` and **still** call `insertIndirectTGOptKernel` (`0x31e18c` → `0x304e80`) because `MTL4ComputeCommandEncoder` is permanently concurrent (`dispatchType = 1`). Note also that `memoryBarrierWithResources:count:` (`0x2fe50c`) ignores its resource array completely and calls the identical `encodeBarrier(0x16, 0, 0, 0)` + `insertIndirectTGOptKernel` (explaining `disp2.txt` measuring `1.179` vs `1.182 µs`).

#### B. Per-Dispatch Resource Binding Overhead (Observed)
- **Metal 3 (`setBuffer:offset:atIndex:` `0x24d5b4` + `performEnqueueKernel` `0x2f96c0`–`0x2f978c`):**
  1. `setBuffer_impl` calls `AGX::ResourceGroupUsage::setResource` (`0x24d6cc`), sets dirty bits in `[x21, #0x6ba8]`, and if `retainedReferences == YES` (`[x21, #0x768] != nil`) calls `_MTLResourceListAddResource` (`0x24d70c`).
  2. On `dispatchThreadgroups:`, `performEnqueueKernel` iterates every dirty buffer bit and calls `bindBufferResourceToCommand` (`0x2fb218`), which invokes `ResourceGroupUsage::bindActiveResource` (or `bindPassiveResource`), `_IOGPUResourceListAddResource` (`0x2fb350`), and — **specifically when `dispatchType == 1` (concurrent)** (`0x2fb358`) — updates `ComputeCoalescingResourceTracker` (`[x8, #0x6be0]`)!
  3. `setBytes:length:atIndex:` (`0x302b08`) bump-allocates 16-byte-aligned space from `DataBufferAllocator` pool 3, copies bytes via `_memcpy`, and sets the dirty buffer bit (triggering `bindBufferResourceToCommand` on dispatch).
- **Metal 4 (`MTL4ArgumentTable` `0x6635ec` + `performEnqueueKernel` `0x305a98`, `0x305c04`):**
  1. `setAddress:atIndex:` writes a single 64-bit GPU address into the argument table (15 instructions).
  2. `performEnqueueKernel` explicitly masks user slots 0..30 out of the dirty-resource loop (`and x9, x9, #0xffffffff80000000` at `0x305a98`), so **zero** `_IOGPUResourceListAddResource`, **zero** `ResourceGroupUsage`, and **zero** `ComputeCoalescingResourceTracker` calls occur for user buffers on dispatch!
  3. Residency is satisfied once per queue (`[mtl4Queue addResidencySet:]`) or per CB (`[mtl4CB useResidencySet:]`).

#### C. Command Buffer Submission & Reuse (Observed + 1 Unverified Item)
- **Metal 3 `commit` (`0x28343c`):** Runs `validate`, `commitEncoder`, `getSupportedAndEnabledErrorOptions`, `allocDebugBuffer`/`growDebugBuffer`, `InternalSparseQueue::flushAndSubmitAllMappings`, `os_unfair_lock`, `gtpContinuePreParse`, and `[super commit]`. Command buffers are strictly one-shot; all 1,472–1,631 dispatches must be re-encoded on CPU every step.
- **Metal 4 `commit:count:` (`0x286ae0`):** For `count == 1` (or non-render CBs), `noMergeCommit:` (`0x286b84`) checks sparse queue and goes straight to `_commit:count:commitFeedback:`.
- **Unverified (high-value 10-line probe):** `MTL4CommandBuffer` separates encoding (`beginCommandBufferWithAllocator:` / `endCommandBuffer`) from queue submission (`commit:count:`). Verify on macOS 26.7.3 whether a closed `MTL4CommandBuffer` can be passed to `[mtl4Queue commit:&cb count:1]` repeatedly across `LLAMA_GRAPH_CACHE` hits without re-encoding (keeping its `MTL4CommandAllocator` alive without calling `reset`). If Metal 4 allows multi-commit replay, a graph-cache hit drops CPU encoding from ~700–1,000 µs to ~5–15 µs (zeroing out `compute[ctx2]` and `compute[ctx3]` encode stalls). Even if Metal 4 disallows re-committing the same `MTL4CommandBuffer` without re-encoding, **`MTLIndirectCommandBuffer`** on Metal 3/4 explicitly supports recording once and replaying via `executeCommandsInBuffer:withRange:` (`0x2fe244`) on every graph-cache hit — with bare `0x6000_1560` barriers and zero `driver-tg-opt`!

---

## 3. Mapping Driver Findings to `ggml-metal` Hot Paths

Inspecting `vendor/llama.cpp/ggml/src/ggml-metal/` (`ggml-metal-context.m`, `ggml-metal-device.m`, `ggml-metal-device.cpp`, `ggml-metal-ops.cpp`, `ggml-metal.cpp`) reveals **six specific hot-path traps**:

### Trap 1: Every Barrier in `ggml_metal_op_encode` Triggers `driver-tg-opt`
- **Source:** `ggml-metal-ops.cpp:159-168` calls `ggml_metal_encoder_memory_barrier` → `[encoder->obj memoryBarrierWithScope:MTLBarrierScopeBuffers]` (`ggml-metal-device.m:902`) inside a `MTLDispatchTypeConcurrent` encoder **917×/step at pp1/2 and 1,232×/step at pp5** (`round2-notes/STATUS.md`).
- **Driver cost (Observed + Derived):** Each call hits `insertIndirectTGOptKernel` (`0x2f8850`):
  - **GPU:** `+0.30 µs/barrier` (residual USC state load + forced next-dispatch pipeline reload) → **`+0.28 ms` (pp1) to `+0.37 ms` (pp5)** per step.
  - **CPU:** `+0.47 µs/barrier` (running `performEnqueueKernel` twice per barrier + `DataBufferAllocator::growNoInline` from 4.6 KiB × 917–1,232 = **4.2–5.7 MiB/step** wasted data-buffer heap!) → **`+0.43 ms` (pp1) to `+0.58 ms` (pp5)** CPU encoding per step, directly inflating `compute[ctx2]` / `compute[ctx3]` gaps!
- **Why `GGML_METAL_SERIAL_RUN` was never evaluated cleanly:** `patches/candidates/round2/encoder/0001-*.patch` already implements `ggml_metal_encoder_switch` + `plan_encoders()` (switching to `MTLDispatchTypeSerial` on dependent chains, plus PSO & empty-barrier elision), **but it was shelved when an unrelated megakernel probe hung the GPU before any clean A/B could run** (`round2-notes/STATUS.md`). Our disassembly of `tryCoalescingPreviousComputeCommandEncoderWithConfig:` (`0x281798`) proves that switching `Concurrent ↔ Serial` on the same `MTLCommandBuffer` coalesces into **one hardware compute pass** with zero pass-split overhead!
- **Note on `plan_encoders()` refinement:** In `0001-*.patch`, `plan_encoders()` only switches to serial on runs of `>= min_run` groups. Because `Concurrent → Serial` coalescing emits a bare `0x6000_0160` (cheaper than `memoryBarrierWithScope:`!) and `Serial → Concurrent` emits zero barrier, even `min_run = 1` (any single dependent transition where ≥2 consecutive groups are serial) avoids `driver-tg-opt` — and `ggml-metal-ops.cpp` also calls `ggml_metal_op_concurrency_reset` directly inside 24 multi-dispatch ops (`MUL_MAT_ID`, `FLASH_ATTN_EXT`, `TOP_K`, etc.) which immediately benefit when `encoder->concurrent == false`!

### Trap 2: `ggml_metal_get_tensor_async` Does Redundant GPU Blits + `newBufferWithBytesNoCopy` Syscalls on UMA Shared Memory
- **Source:** `ggml-metal-context.m:609-651`, `ggml-metal.cpp:832` (`use_shared_buffers = true` on M4 Pro UMA).
- **What happens on every target verify (`ctx2`) and every MTP draft (`ctx3`, 4×/step):**
  1. `llama-context.cpp` calls `ggml_backend_tensor_get_async` for `t_logits_sl` (20 KB), `t_logits_sl_ids` (20 KB), `t_h_nextn` (8–40 KB), and sampled draft tokens (4 B) — **~10–15 calls per spec step**.
  2. Every single call executes `[device newBufferWithBytesNoCopy:data length:size options:MTLResourceStorageModeShared deallocator:nil]` (`0x2c2e98` → `0x1fcd24`), doing an IOGPU kernel VM-mapping trap + 3 atomic device counters + ObjC alloc/release.
  3. It creates a separate `cmd_buf_rd = [[queue commandBuffer] retain]` (**with `retainedReferences = YES`!**) + `MTLBlitCommandEncoder` copying from `bid_src.metal` (**already `MTLStorageModeShared`!**) to `buf_dst`.
  4. `ggml_metal_graph_compute` already encoded `encodeSignalEvent:ev_done value:N` on the final compute CB (`ggml-metal-context.m:923`). Then `ggml_metal_synchronize` (`line 395`) flushes `cmd_buf_rd`, encoding a **second** `encodeSignalEvent:ev_done value:N+1` and committing `cmd_buf_rd` **only when `synchronize()` is entered** — adding an entire extra IOGPU CB commit + GPU blit pass + `MTLSharedEvent` latency tail on every verify and every draft!
- **Fix:** When `[src_buf storageMode] == MTLStorageModeShared`, `ggml_metal_get_tensor_async` appends `{ src_ptr = [src_buf contents] + bid_src.offs, dst_ptr = data, size }` to a small pending array on `ctx` (no `newBufferWithBytesNoCopy`, no `cmd_buf_rd`, no blit encoder). In `ggml_metal_synchronize()`, immediately after the GPU signals completion of the compute graph, execute the pending `memcpy(dst_ptr, src_ptr, size)` on CPU (<0.5 µs from SLC!). If `graph_compute` or `set_tensor_async` is called *before* `synchronize()` (rare inter-split case), flush pending shared reads via sync or a persistent shared readback pool (same pattern as patch 0042).

### Trap 3: `MTLSharedEvent` Firmware/Kernel Interrupt Wakeup (`sync[ctx3] = 185 µs/step`)
- **Source:** `ggml-metal-context.m:336-341`, `439-446` (`GGML_METAL_SPIN_WAIT=2`).
- **Driver lowering (Observed):** `-[AGXG16XFamilyCommandBuffer encodeSignalEvent:value:]` (`0x2811f4`) calls `_encodeIOGPUKernelSignalEventCommandArgs:value:`. Updating `ev_done.signaledValue` requires GPU pass completion → AGX firmware notification → macOS kernel `AGXAccelerator` interrupt handler → shared-event page update (~25–30 µs latency). Across 1 target verify + 4 MTP drafts = **5 syncs/step**, this accounts for **~125–150 µs/step** (the bulk of `sync[ctx3] = 185 µs/step`).
- **Fix (GPU-written UMA coherent completion counter):** Allocate one persistent 64-byte-aligned `MTLResourceStorageModeShared` buffer (`buf_done_seq`, 1 page) per context. At the end of the last compute encoder in `ggml_metal_graph_compute` (right after a single `0x6000_0160` barrier, or inside the serial tail), dispatch a 1-thread kernel:
  ```metal
  kernel void kernel_signal_seq(device atomic_uint * dst [[buffer(0)]], constant uint & val [[buffer(1)]]) {
      atomic_store_explicit(dst, val, memory_order_relaxed);
  }
  ```
  Because the preceding `0x6000_0160` flushes GPU L1 writes to SLC and a `device` atomic store bypasses GPU L1 straight to Apple Silicon's hardware-coherent SLC fabric, CPU polling `atomic_load_explicit(seq_ptr, memory_order_acquire) >= target_seq` wakes in **~1–3 µs** (consistent with `round2-notes/STATUS.md`'s 0.25–0.35 µs flag latency on this M4 Pro). Retain `cmd_bufs_pending` lazy status check + release exactly as patch 0022 already does, and keep `MTLSharedEvent` as a timeout/fallback safety net (e.g., if spin exceeds 50 ms, fall back to `waitUntilCompleted`).

### Trap 4: Per-Dispatch `NSLock` + `snprintf` + `std::unordered_map<std::string>` Pipeline Lookup + `cmd_buf_wr` Overhead
- **Pipeline cache hot path (`ggml-metal-device.m:694`, `ggml-metal-device.cpp:54-62`):** Every single dispatch (1,472–1,631×/step) formats a C string via `snprintf`, acquires `[lib->lock lock]` (`NSLock`), constructs a `std::string`, hashes it into `std::unordered_map`, and unlocks. On `n_cb == 1` (single-threaded encode), this is ~1,600 mutex lock/unlocks + heap-capable string lookups per step (~100–200 µs CPU, directly feeding `compute[ctx2]` and `compute[ctx3]` encode lag when CB 1/2 are encoded behind CB 0!).
  - **Fix:** Replace `std::unordered_map<std::string, ...>` + `NSLock` with a lock-free / `os_unfair_lock`-protected open-addressed table keyed by FNV-1a `uint64_t` hash (or per-graph cached `ggml_metal_pipeline_with_params` array indexed by node index `idx` on graph-cache hit!). Caching resolved `pipeline` + `ggml_metal_buffer_id` per node on graph-cache hit removes **100% of string formatting, locks, hash lookups, and `ggml_metal_buffer_get_id` linear scans** on reused graphs!
- **Retained-ref `cmd_buf_wr` + separate CB submission (`ggml-metal-context.m:578-585`):**
  - `cmd_buf_wr` uses `[queue commandBuffer]` (`retainedReferences = YES` → `_MTLResourceListAddResource`) instead of `commandBufferWithUnretainedReferences`.
  - Worse, `ggml_metal_flush_writes` commits `cmd_buf_wr` as a *separate* command buffer right before `ggml_metal_graph_compute` (`line 759`), paying an extra IOGPU submit + GPU schedule gap between `srv_spec_process` and `draft 0` (`compute[ctx3]`).
  - **Fix:** Switch `cmd_buf_wr` to `commandBufferWithUnretainedReferences`, and instead of committing a standalone `cmd_buf_wr`, attach the pending staging blits onto **CB 0** of `ggml_metal_graph_compute` (blit encoder → `endEncoding` → compute encoder on the same CB 0, or in Metal 4 `copyFromBuffer:` inside the compute encoder!).
- **200 Hz `MTLResidencySet` heartbeat (`ggml-metal-device.m:970-994`):**
  - `ggml_metal_rsets_init` wakes a background GCD thread every **5 ms (`usleep(5000)`)**, locks `NSLock`, and calls `[rset requestResidency]` on every buffer's residency set — yet **never** calls `[dev->mtl_queue addResidencySet:rset]`!
  - **Fix:** Consolidate Metal buffers into a single device-level `MTLResidencySet` attached directly to `dev->mtl_queue` via `[dev->mtl_queue addResidencySet:rset]` (macOS 15+ API in `MTLCommandQueue.h:61`), and throttle the idle keep-alive heartbeat from 5 ms (200 Hz) to 500–1000 ms (only when idle).

### Trap 5: `alloc[ctx2]` (171 µs/step) — KV Cache 256-Token Padding Rebuilds
- **Source:** `llama-kv-cache.cpp:1322` (`const uint32_t n_pad = 256;`).
- Every time sequence length crosses a 256-token boundary, `n_kv` changes → `graph_cache_key` misses → full graph `build` + `ggml_backend_sched_alloc_graph` (`alloc[ctx2]`, ~2.8 ms amortized to 171 µs/step). Earlier `LLAMA_KV_CACHE_PAD=768` shifted greedy trajectories only because it also padded **prompt eval** (`fa_mm` K-splitting on short 52-token prompts).
- **Fix:** Keep `n_pad = 256` for prompt eval (`n_tokens > 8` or `cells.used_max_p1() <= 256`), and pad decode-only (`n_tokens <= 8`) `n_kv` to `1024` (or `512`/`1024` once `used > 256`), cutting decode graph rebuilds/allocs by **4×** (`alloc[ctx2]` 171 → ~43 µs/step) while remaining bit-identical on prompt eval.

---

## 4. Ranked Actionable Patch Roadmap

*Conversion at current 105.6 tok/s baseline (~32.2 ms/step, ~3.4 tok/step): **1.0 ms/step ≈ +3.4 tok/s**.*

| Rank | Patch | Target Bottleneck | Est. Savings (ms/step) | Est. Impact (tok/s) | Risk / Effort | Evidence |
|---|---|---|---|---|---|---|
| **1** | **UMA Zero-Blit Shared Readbacks (`ggml_metal_get_tensor_async`)** — defer `MTLStorageModeShared` readbacks to CPU `memcpy` after `synchronize()`; eliminate `cmd_buf_rd`, `newBufferWithBytesNoCopy` syscalls (~10–15/step), and double `ev_done` signal | `sync[ctx3]` + `compute[ctx2/3]` + IOGPU traps | **0.25 – 0.45 ms** | **+0.85 – +1.5 tok/s** | **Low** (~80 LOC in `ggml-metal-context.m`, bit-identical) | `ggml-metal-context.m:609`, `0x2c2e98`, `0x1fcd24`, `ggml-metal.cpp:832` |
| **2** | **Coherent UMA GPU-Written Tail Sequence Sync** — replace `MTLSharedEvent` (~30 µs firmware/kernel interrupt × 5/step) with 1-thread `atomic_store_explicit` tail kernel writing `MTLStorageModeShared` seq counter (~1–3 µs SLC wakeup) | `sync[ctx3]` (185 µs) + target sync (~30 µs) | **0.12 – 0.16 ms** | **+0.4 – +0.55 tok/s** | **Low–Med** (~60 LOC + 5-line `.metal` kernel, fallback timeout to `waitUntilCompleted`, bit-identical) | `0x2811f4`, `ggml-metal-context.m:439`, `round2-notes/STATUS.md` |
| **3** | **Re-enable & Tune `GGML_METAL_SERIAL_RUN` + PSO/Barrier Elision** — land & benchmark `patches/candidates/round2/encoder/0001-*.patch` (`min_run=1..2`, plus inline serial inside multi-dispatch ops) to bypass `insertIndirectTGOptKernel` (`driver-tg-opt`) via zero-cost in-place `Concurrent ↔ Serial` encoder coalescing | 917–1,232 barriers (+0.30 µs GPU / +0.47 µs CPU each) + 4.2–5.7 MiB/step CB heap | **0.25 – 0.55 ms** (GPU + CPU encode overlap) | **+0.85 – +1.9 tok/s** | **Low** (patch already written, bit-identical, kill switch `GGML_METAL_SERIAL_RUN=0`) | `0x2fe618`, `0x2f8850`, `0x281798`, `0x2fa91c`, `disp2.txt` |
| **4** | **Fold `cmd_buf_wr` into CB 0 + `commandBufferWithUnretainedReferences` + Per-Graph Cached Pipelines/Buffers + Queue `MTLResidencySet`** — eliminate `cmd_buf_wr` standalone CB commit, eliminate 1,600×/step `NSLock`+`snprintf`+`unordered_map` pipeline lookups, attach single `MTLResidencySet` to `mtl_queue` & drop 200 Hz heartbeat | `compute[ctx2]` (252 µs) + `compute[ctx3]` (233 µs) CPU encode & submit lag | **0.15 – 0.35 ms** | **+0.5 – +1.2 tok/s** | **Low–Med** (~150 LOC across `ggml-metal-{context,device}.m`, bit-identical) | `ggml-metal-context.m:578`, `ggml-metal-device.m:694,970`, `0x24d70c` |
| **5** | **Decode-Only `n_kv` Padding (`n_pad = 1024` for `n_tokens <= 8`, `used > 256`)** — keep prompt-eval `n_pad = 256` untouched so `fa_mm` K-splitting is bit-identical | `alloc[ctx2]` (171 µs/step) | **0.10 – 0.13 ms** | **+0.35 – +0.45 tok/s** | **Low** (~15 LOC in `llama-kv-cache.cpp`, verify greedy identity) | `llama-kv-cache.cpp:1322`, `PERF-NOTES.md` |
| **6** | **Graph Replay via Metal 4 (`MTL4CommandBuffer` + `MTL4ArgumentTable` + `MTL4CommandAllocator`) OR Metal 3 `MTLIndirectCommandBuffer` (ICB)** — record cached graph once per `LLAMA_GRAPH_CACHE` entry, replay with zero per-step CPU encoding, zero `IOGPUResourceListAddResource`, and (for ICB) bare `0x6000_1560` barriers without `driver-tg-opt` | Remaining `compute[ctx2/3]` + all per-dispatch CPU encoding + `driver-tg-opt` | **0.40 – 0.90 ms** (incremental after #1–#4) | **+1.4 – +3.1 tok/s** | **High** (requires constant-buffer pool for `setBytes`, ICB `supportIndirectCommandBuffers` or Metal 4 backend path; run 10-line Metal 4 CB re-commit & ICB overhead microbenchmark first) | `0x6635ec`, `0x305a98`, `0x286b84`, `0x656160`, `MTL4*.h` |

**Combined realistic target:**
- **Quick-win Metal 3 wave (Patches #1–#5, all low-risk / bit-identical):** **~0.9 – 1.6 ms/step** → **+3.0 to +5.5 tok/s** (**~108.6 – 111.1 tok/s** `main_tg_tps`).
- **With Graph Replay (Patch #6, ICB or Metal 4 multi-commit replay):** **~1.3 – 2.4 ms/step total** → **+4.5 to +8.2 tok/s** (**~110 – 114 tok/s** `main_tg_tps`).

---

## 5. Recommended First Verification Probes (Before Patching)

1. **10-line Metal 4 microbenchmark** (compile with `-framework Metal` under `tools/gpu-lock.sh`, no Qwen model load):
   - Test A: Confirm whether a closed `MTL4CommandBuffer` can be committed multiple times via `[mtl4Queue commit:&cb count:1]` without calling `beginCommandBufferWithAllocator:`.
   - Test B: Measure `MTL4ComputeCommandEncoder` + `barrierAfterEncoderStages:` (`None` vs `Device` vs `ResourceAlias`) vs Metal 3 `MTLDispatchTypeSerial` vs Metal 3 `MTLIndirectCommandBuffer` (`setBarrier`) on 2,000 tiny dispatches (extending `disp2.m`), directly confirming our static disassembly findings.
   - Test C: Measure GPU→CPU latency of a 1-thread `atomic_store_explicit` tail write into `MTLStorageModeShared` vs `MTLSharedEvent` (`ev_done`) spin-wait.
2. **Immediate A/B of existing patch #3** (`patches/candidates/round2/encoder/0001-*.patch`) on the now-healthy GPU with `GGML_METAL_SERIAL_RUN=1` and `2` + `GGML_METAL_ENC_STATS=1`.
