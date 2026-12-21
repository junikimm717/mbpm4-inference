# Compiled-code review of the fused qwen4exp Metal kernels (M4 Pro, AGX g16s)

Source reviewed: `vendor/wt-int2` = patch series 0001-0018, HEAD aa150bf (the shipped build `vendor/llama.cpp`
has identical Metal sources). Experiments and fixes: `vendor/wt-review` (branch wt-review).
Method and tools: tools/REVIEW-GUIDE.md (`tools/metal-asm.sh` + `tools/metal-native.m` + `tools/agx-meta.py`).
Raw outputs per kernel: `tools/asm-out/<kernel>__<fcs>/`.

## Summary

- **Disassembly: none possible.** dougallj/applegpu (G13) does not decode G16 code: a 4-instruction test
  kernel decodes to garbage, and 36-54% of each reviewed kernel's bytes match some G13 encoding, never with a
  plausible instruction stream. No listing in this review comes from it.
  Instead, every number below comes from the AGX backend itself. The driver's compiler statistics
  (pipeline option bit 18, the data behind Xcode's shader profiler) give exact instruction counts and mix,
  load and store counts, registers, spills, backend remarks and per-basic-block instruction counts. The
  CompileReply metadata decoded from the native binary agrees with them.
- **The compiler did a good job on all reviewed kernels except one.** That kernel was
  `kernel_hc_pre_up_q5_K_ni1`, which kept a 40-byte struct on the stack (32 bytes of stack per thread).
  This is fixed in wt-review: stack 32 -> 0 B, 791 -> 773 instructions. The fix is bit-identical, but its
  measured effect is ~0: the isolated p50 was 13.2 us before and after, and end-to-end runs show no change
  within noise. All other kernels: no stack or spills, loads vectorized or merged as written, no failed
  unrolls, no extra barriers, and no unintended conversions.
- **MoE kernels (largest decode cost):** ALU-heavy by design, at 5.6 instructions per weight in the inner
  loop. Experiments bound what any change of the sign or grid handling can buy. Even dropping the signs
  entirely (a wrong result) gives only +6.7% at 4 tokens and 0% at 1 token. Two correct variants were
  slower: byte->float grid conversion (-13% instructions, but -3.5% to -5% end-to-end) and a sign-mask table
  (-8% instructions, but -16% at 4 tokens). The exponent trick the authors chose is the right one. No fix.
- **q6_K few-row MMA (main hotspot, 110-113 us at 2-8 tokens vs 80 us at 1 token):** this path is *not*
  dequant-ALU-bound. A dequantizer that keeps the loads but does almost no math is only 5% faster. A version
  that drops the weight loads altogether runs at 77 us. The extra time comes from the MMA kernel's data
  movement and structure, not from the arithmetic. Two quick mv-style multi-token prototypes were 10-60%
  slower at 2 tokens and far slower beyond that, because their activation re-reads scale with rows x tokens.
  Headroom is about 25% (110 -> ~80-85 us). Getting it needs a new tiling, with more weight rows per
  activation load or activations in threadgroup memory. That is not a compiler fix and not a quick win.

## Per-kernel numbers

Specializations as logged at runtime (`llama-bench -v`). In the table:
- "loop" is the instructions in the hottest loop body.
- "GPR" is temporary registers; the cap is 96.
- "ld/st" are device load/store *instructions* in the whole kernel.
- "tg ld" is threadgroup loads.
- "decode%" is the share of bytes matched by the G13 decoder, which is not meaningful.

| kernel (FCs) | code B | instr | loop | GPR | spill B | ld/st | tg ld | FP32/FP16/I32/I16 | decode% |
|---|---|---|---|---|---|---|---|---|---|
| hc_post_norm_f32 | 1308 | 149 | - | 20 | 0 | 4/2 | 1 | 24/0/55/16 | 37.9 |
| hc_pre_up_q5_K_ni1 (aa150bf) | 6482 | 791 | 320* | 71 | **32** | 21/3 | 16 | 246/0/138/33 | 44.6 |
| hc_pre_up_q5_K_ni1 (wt-review) | 6366 | 773 | 320* | 80 | 0 | 21/3 | 16 | 246/0/138/33 | 45.9 |
| hc_pre_up_q5_K_mt_nt2_ni1 (nsg 4) | 3772 | 425 | 273* | 82 | 0 | 11/2 | 16 | 139/0/70/25 | 53.3 |
| hc_pre_up_q5_K_mt_nt3_ni2 (nsg 4) | 6946 | 811 | 620* | 92 | 0 | 22/3 | 24 | 348/0/99/29 | 54.1 |
| moe_gate_up_iq2_xs_nr2 (nsg 2) | 8302 | 935 | 711 | 88 | 0 | 23/3 | 32 | 178/128/289/38 | 53.1 |
| moe_gate_up_iq2_s_nr2 (nsg 2) | 8484 | 956 | 750 | 87 | 0 | 30/3 | 16 | 178/128/304/58 | 52.2 |
| moe_down_iq2_xs_nr4 (nsg 4) | 7892 | 882 | 710 | 95 | 0 | 24/4 | 32 | 160/128/277/27 | 52.7 |
| moe_down_iq2_s_nr4 (nsg 4) | 8130 | 907 | 746 | 95 | 0 | 34/4 | 16 | 160/128/292/49 | 51.5 |
| gdn_conv_f32 (cols 0) | 2572 | 287 | 63 | 60 | 0 | 9/7 | 0 | 52/0/116/27 | 44.2 |
| gdn_conv_f32 (cols 1) | 2090 | 233 | 59 | 53 | 0 | 8/3 | 0 | 52/0/90/23 | 40.2 |
| gated_delta_net_f32_4 (128,1,1,0,1) | 2214 | 249 | 31 | 30 | 0 | 8/2 | 1 | 68/0/79/26 | 46.4 |
| rms_norm_mul_sigmoid_mul_f32_4 | 2754 | 313 | 37 | 40 | 0 | 4/1 | 1 | 77/0/122/24 | 44.6 |
| *stock* mul_mv_q5_K_f32 (nsg 2) | 3018 | 358 | 277 | 71 | 0 | 18/1 | 0 | 104/0/62/15 | 44.5 |
| *stock* mul_mv_q6_K_f32 (nsg 2) | 3770 | 400 | 310 | 51 | 0 | 20/2 | 0 | 42/0/100/55 | 35.6 |
| *stock* mul_mv_id_iq2_xs_f32 (nsg 2) | 4090 | 471 | 208 | 66 | 0 | 17/5 | 12 | 85/0/129/46 | 43.5 |
| *stock* mul_mv_mma_q6_K nt1 (nsg 16) | 2850 | 313 | 152 | 52 | 0 | 12/1 | 16 | 44/0/63/23 | 38.0 |
| *stock* mul_mv_mma_q6_K nt2 (nsg 8) | 3882 | 432 | 268 | 68 | 0 | 20/1 | 8 | 65/0/77/21 | 38.7 |
| *stock* mul_mv_mma_q6_K nt4 (nsg 8) | 6464 | 701 | 505 | 90 | 0 | 36/1 | 8 | 123/0/107/27 | 43.5 |

\* No loop: the work is fully unrolled after specialization; the number is the largest basic block.

`maxTotalThreadsPerThreadgroup` is 1024 and `threadExecutionWidth` is 32 for every pipeline above. On G16
this says nothing about registers: the backend caps at 96 GPRs and spills beyond (see the guide). The
`staticThreadgroupMemoryLength` is 0 everywhere, because all threadgroup memory is dynamic and set by the
host. Every kernel also shows a 32-48 byte stack in `agc.main.constant_program`. That is the
once-per-dispatch constant prolog, not per-thread stack.

## kernel_hc_post_norm_f32 (no FC)

- 149 instructions and 20 GPRs. No stack or spill.
- Loads: 3 `float4` device loads (x, residual, gate) and one scalar (the hc scale), all as written. There is
  one threadgroup barrier for the norm reduction.
- Verdict: nothing to improve at the code level. The kernel is tiny and launch/latency-bound.

## kernel_hc_pre_up_q5_K_ni1 (1 token) - finding F1 (fixed)

Evidence from aa150bf:
- Driver statistics: `Spilled bytes 32`, and the remark `StackSize Function: agc.main NumStackBytes: '32'`.
- spec.ll shows the cause. `hc_q5_K_dot_p` reads the bytes of the `uint2` members of the piece through a
  thread byte pointer:

```llvm
%wp = alloca [1 x %struct.hc_q5_K_piece], align 8          ; { <2 x i32> q1, q2, qh, i16 a0, a2, a4, <2 x half> dm }
%5 = bitcast <2 x i32>* %q237 to i8*
%6 = bitcast <2 x i32>* %qh38 to i8*
%arrayidx40 = getelementptr inbounds i8, i8* %6, i64 %idxprom
%26 = load i8, i8* %arrayidx40, align 1
```

That source was `thread const uint8_t * q1 = (thread const uint8_t *) &p.q1;`. The same pattern
(`float4[]` -> `float *`) is the one the authors already found makes multi-token kernels 3-10x slower.

Fix (wt-review 0a5b7c7, `patches/candidates/kernels/review/0001-*.patch`): extract the bytes with
`as_type<uchar4>(p.q1.x)` etc. The arithmetic is the same and the results are bit-identical.
- After the fix: `Spilled bytes 0`, no StackSize remark, 773 instructions, and GPRs 71 -> 80. In an isolated
  copy that keeps only the 1-token path, the instruction count went from 442 to 367.
- Correctness: `test-backend-ops -o QWEN4EXP_HC` passes 36/36, and `-o MUL_MAT -p type_a=q5_K` passes 117/117.
- Isolated timing used `GGML_METAL_PROFILE`. The group is `SCALE ... 4`, 720 instances per run, 2 runs each.
  The p50 was 13.25 / 13.37 us shipped and 13.21 / 13.25 us new. There is no measurable change: the kernel
  is bound by latency and memory, not by instructions. The bandwidth floor for 1.44 MB is ~5.3 us.
- End to end: no change beyond noise (table in "Measurements"). The fix is kept as hygiene, because it removes
  the only stack use in the reviewed set. The impact is about 0.

Inner loop (1 token): the 4 streams' blocks are read by 8-lane groups. Each lane loads three `uint2`, three
`ushort` and one `half2` per row. Native load count is 21 for the whole kernel, which matches what the
source asks for. The silu(lo) activations (`hc_load_y`, 32 scalar threadgroup reads per lane in
the source) become 16 threadgroup load instructions across both paths of the kernel, so the backend merged
them into vector loads. One barrier. There are no unintended conversions.

## kernel_hc_pre_up_q5_K_mt_nt2_ni1 / _mt_nt3_ni2 (FC 2600 nsg = 4)

- nt2_ni1: 425 instructions, 82 GPRs. nt3_ni2: 811 instructions, 92 GPRs. Neither has stack or spill.
  Everything is unrolled after specialization; there are no runtime loops left on the token axis.
- The activations come from threadgroup memory as `float4`: 8 `<4 x float>` threadgroup loads per token in
  spec.ll, and 16 / 24 native threadgroup load instructions. The weights come as `<2 x i32>` / `<2 x half>`
  device loads.
- nt3_ni2 at 92 GPRs is close to the cap. This is a tuning knob for the authors (ni / nsg via
  `GGML_METAL_HC_PRE_MT_*`); it is not a compiler issue.
- Verdict: good code.

## kernel_moe_gate_up_iq2_xs_nr2 / _iq2_s_nr2 (FC 2700 nsg = 2), kernel_moe_down_iq2_xs_nr4 / _iq2_s_nr4 (nsg = 4)

- 88-95 GPRs, with no stack or spill. The `yl[32]` and accumulator allocas visible in spec.ll are all
  promoted by the backend.
- Loads per inner iteration (one 32-weight sub-block per lane, NR rows, gate and up):
  - activations: 8 `float4` loads, as written;
  - `qs`: 4 x `u16` in AIR, merged by the backend (23 device loads in the whole gate_up kernel);
  - tables: 1 `uint2` grid load and 1 sign-byte load per 8 weights, from threadgroup memory.
- Inner loop: 711 / 750 / 710 / 746 instructions for 128 weight-MACs per lane, so about 5.6 instructions per
  weight. The stock `mul_mv_id_iq2_xs` needs about 3.3 per weight (208 for 64), but it reads each activation
  block once per row pair instead of once for both matrices. Its FP16 count of 128 per kernel is the
  half->float conversions of the 2^10-exponent trick.
- The "grid bytes to half" trick was questioned, since byte->float looks cheaper by instruction count.
  Experiments ran in a scratch tree under gpu-lock with
  `llama-bench -p 1,2,4,8 -n 32 -r 3` (and `-p 4 -n 32` for modes 1/3), 2 rounds, t/s. All variants are
  selected through a function constant in the same binary:

| variant | inner loop (gate_up iq2_xs) | GPR | p4 t/s | p8 t/s | tg t/s |
|---|---|---|---|---|---|
| shipped (half via 2^10 exponent, select for signs) | 711 | 88 | 130.0 / 130.2 | 206.7 / 207.6 | 60.2 / 59.9 |
| byte -> float, select (bit-identical) | 615 | 96 | 125.4 / 125.8 | 195.9 / 197.6 | 59.5 / 59.8 |
| sign masks from a threadgroup table, xor into the halves (bit-identical) | 651 | 96 | 109.6 / 109.7 | - | 59.2 / 59.1 |
| signs ignored (wrong result; upper bound of any sign trick) | 551 | 77 | 139.5 / 139.7 | - | 60.3 / 60.1 |

  The sign-table and signs-ignored rows come from a separate run in which the shipped build measured
  130.7 / 130.8 at p4 and 60.0 / 59.8 at tg.
  Fewer instructions lost here, because both correct variants push the kernel to the 96-GPR cap.
  A gain larger than about 7% at 4 tokens would need a different algorithm, not codegen fixes.
  At 1 token these kernels do not limit decode speed.
- Verdict: the compiler output is as intended, and the authors' conversion choice is confirmed by
  measurement. No fix. The experiment code is in `patches/candidates/kernels/review/experiments/` (not for
  merge).

## kernel_gdn_conv_f32 (FC 903 cols = 0 / 1)

- 287 / 233 instructions, 60 / 53 GPRs. No stack or spill, no barrier.
- Weights come in as `float4`. With cols = 1 the window columns are `float4`. With cols = 0 the state is
  3 floats per channel (12 contiguous floats per thread); the backend loads it in 4 pieces, and the store
  side is 4 x 3 floats. Merging this into 3 `float4` loads and stores would save about 6 memory instructions
  per thread, once per dispatch. The impact is negligible (a few KB per call).
- The token loop is 63 / 59 instructions. The `LoopSpillReloadCopies NumVRCopies 13-17` remark is the
  register rotation of the 3-column window (w0 <- w1 <- w2), not memory traffic.
- Verdict: good code.

## kernel_gated_delta_net_f32_4 (FC 1600 = 128, 1601 = 1, 1602 = 1, 1603 = false, 1604 = true)

- 249 instructions, 30 GPRs. No stack or spill. The per-token loop is 31 instructions.
- The state row (`ls[4]`, 4 contiguous floats per thread) and the q/k slices appear as scalar loads in AIR.
  The backend merges them: there are only 8 device load and 2 store instructions in the whole kernel.
- The gating value round-trips through threadgroup memory (1 threadgroup store and 1 load). This is
  deliberate and was left alone, as instructed: it stops `exp()` from being folded, which keeps the bits
  stable.
- Verdict: good code.

## kernel_rms_norm_mul_sigmoid_mul_f32_4 (FC 1700 = false)

- 313 instructions, 40 GPRs. No stack or spill. 4 `float4` loads and 1 store. 2 barriers, which the
  two-level reduction needs.
- Observation: 205 of the 313 instructions are in the block before the loop. That block holds six `srem`
  by runtime broadcast sizes (`i0x % nef[1|2]`), and integer modulo is expensive on the GPU.
  The loop body itself is only 37 instructions. This shape comes from the stock ggml code and is shared by
  all rms_norm fused variants.
- A fix would be `i < n ? i : i % n`, or skipping the modulo when there is no broadcast. It would save about
  150 instructions per thread per row. That is well under 1 us per call, and this kernel runs 30 times per
  token, so the impact is under 0.05% of a decode step. Not done.

## Stock reference kernels

- `kernel_mul_mv_q5_K_f32` and `kernel_mul_mv_q6_K_f32` at 1 token: 71 / 51 GPRs, loops of 277 / 310
  instructions (q6_K processes 2 rows x 16 weights per lane per iteration, about 9.7 instructions per weight).
  No stack. Both run at bandwidth: q6_K [2048 -> 12288] takes 79-80 us for 20.6 MB, about 260 GB/s.
- `kernel_mul_mv_id_iq2_xs_f32`: 66 GPRs, loop of 208 for 64 weight-MACs. Signs use `select`, and grid bytes
  are converted directly to float.

## kernel_mul_mv_mma_q6_K_f32_nt{1,2,4}_rt1 (2-8 tokens): is a better kernel feasible?

Native code: the loop is 152 / 268 / 505 instructions for nt1 / 2 / 4 (16 weights x nt tiles per lane per
64-weight chunk). GPRs are 52 / 68 / 90, with no spill. 38-67 register copies per loop iteration come from
building the simdgroup-matrix fragments (`LoopSpillReloadCopies NumVRCopies 22-66`). The generic
`dequantize_q6_K` makes up about 97 of the 152 loop instructions in nt1.

Isolated timings use `test-backend-ops perf`, MUL_MAT q6_K m = 12288, k = 2048, in us. Each value is the
mean of 2 rounds, and every variant ran in the same binary:

| n (src1 rows) | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| shipped (MMA from n = 2) | 80.1 | 110.1 | 111.0 | 111.7 | 112.4 | 113.4 |
| MMA, q6_K dequant replaced by "same loads, one convert" (wrong values) | - | 104.9 | 105.3 | 106.6 | 107.4 | 107.6 |
| MMA, no weight loads at all (wrong values) | - | 76.2 | 76.7 | 77.0 | 77.9 | 78.8 |
| MMA, exact q6_K via 2^10 exponent (same loop size) | - | 108.6 | 108.6 | 109.8 | 109.7 | 110.9 |
| no MMA: stock mv (n = 2, 3) / mul_mv_ext (n >= 4) | - | 143.7 | 213.6 | 340.9 | 416.8 | 674.7 |
| prototype multi-token mv (2 rows/simdgroup, n tokens streamed) | - | 120.9 | 193.1 | 345.7 | 451.9 | 517.7 |
| same, 1 row/simdgroup | - | 206.0 | 303.0 | 456.1 | 668.9 | 1240 |

- Removing almost all dequant arithmetic saves only about 5 us, so the path is not dequant-ALU-bound. The
  2-8 token kernel costs about 30 us more than the 1-token mat-vec. That cost tracks the MMA data path
  (fragment construction, the activation side, and per-chunk structure), not the arithmetic.
- The mv-style prototypes lose because each simdgroup re-reads all activations for every row pair: about
  50 MB of L1/L2 traffic per token for this shape. The MMA path shares one B fragment across 8 rows x nt tiles.
- Feasible, but not a compiler fix: a few-row kernel that loads activations once per threadgroup (into
  threadgroup memory), covers more weight rows per simdgroup, and keeps the bandwidth-efficient q6_K lane
  layout of the stock mv kernel. The realistic target is about 85 us at 2-8 tokens, against 110 now. That
  is about 25 us x ~30 large q6_K calls, roughly 0.7 ms per verify step. In the 1-token profile the q6_K mat-muls
  linear_attn_qkvz, linear_attn_out, Qcur_full and attn_output are 12.3, 5.5, 3.8 and 2.0 % of GPU time. This is a new kernel to design and tune, not a patch.

## Measurements (F1, end to end)

Command: `llama-bench -p 1,2,3,4,5,8 -n 0 -r 5 -fa 1 -lzm on -ngl 999`, plus `-p 0 -n 64 -r 5`, under
gpu-lock. Shipped = `vendor/llama.cpp/build/bin`, new = `vendor/wt-review/build/bin`. The runs were
interleaved: ship, new, ship, new. Values are t/s.

| test | ship r1 | new r1 | ship r2 | new r2 |
|---|---|---|---|---|
| pp1 | 47.6 | 49.1 | 48.9 | 49.3 |
| pp2 | 77.9 | 78.1 | 77.3 | 77.9 |
| pp3 | 106.2 | 104.8 | 105.6 | 105.6 |
| pp4 | 129.6 | 129.6 | 131.4 | 129.1 |
| pp5 | 153.1 | 151.2 | 153.9 | 151.1 |
| pp8 | 206.8 | 208.1 | 209.3 | 208.2 |
| tg64 | 60.08 | 60.03 | 60.04 | 59.76 |

All differences are within run-to-run noise (stddev 0.5-2 t/s). pp2..pp8 do not run the changed kernel.

## Not verifiable

- No instruction-level listing: there is no G16 disassembler (applegpu is G13-only, and Apple's tools have
  no AGX printer). Claims about instruction *kinds* rest on the backend's own counts (FP32/FP16/INT, load
  and store, per-block totals) and on AIR, not on reading machine code.
- Instruction latency and throughput of individual G16 ops are unknown, which is why every conclusion above
  is backed by a timing experiment rather than by instruction counts alone. The MoE results show that
  counts can mislead.
- The fused MoE gate_up kernel cannot be timed in isolation. `GGML_METAL_PROFILE` does not form
  MOE_GATE_UP, and `test-backend-ops perf` on whole-graph cases reports about 2 us/run, which is not the
  kernel time. Its experiments use end-to-end t/s.
