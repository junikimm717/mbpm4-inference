# Round 2 fusion results (2026-12-19, measured after the reboot; tools/ab_spec.sh, spec server, fixed prompts)

Run 1 (bench/round2, 2 rounds; absolute numbers ran high after reboot, compare within the run):
| branch | mean tok/s | vs base | numerics | verdict |
|---|---|---|---|---|
| base | 111.8 | | | |
| gdn | 115.4 | +3.2% | bit-identical | shipped as series/0026 |
| draft | 111.0 | -0.7% | bit-identical | no gain (untuned Q8 kernels) |
| encoder | 109.7 | -1.9% | bit-identical | no gain; tooling (GGML_METAL_ENC_STATS) useful |
| qsa | 107.2 | -4% | greedy differs | dropped |
| hc | 103.9 | -7% | acceptance shifts at temp 1 | dropped (spills at 5/8 tokens) |
| moe | 91.8 | -18% | identical | dropped: expert-grouped kernels slow (88.5 with them, ~107-108 off) |

Run 2 (bench/round2-verify, 2 interleaved rounds): base 108.3, gdn branch 110.4, shipped 110.0,
shipped with LLAMA_GDN_R2=0 108.4  ->  real gain ~+1.8%.

Findings worth keeping:
- The "184 us router top-k at 5 tokens" was a profiler attribution artefact: at >=4 tokens the top-k is
  packed with the fused MOE_GATE_UP, and the time belongs to the per-(token,slot) gate_up kernel (ALU-bound).
- Launch cost model (encoder/): barrier ~1.05 us GPU + 0.45 us CPU; serial encoder dependency ~0.3 us cheaper;
  pp1 graph 1472 dispatches / 917 barriers, already near the dependency-depth bound. Remaining gap to the
  memory floor is inside kernels, not in launches.
- Megakernel: not worth it, and a persistent kernel spinning on non-co-resident threadgroups hung the GPU
  until reboot (encoder/round2-notes in vendor/wt-f-encoder; mega.m marked DO-NOT-RUN).

## MoE tuning follow-up (main metric = mean tok/s over think/prose/write at temp 0 and 1)
- moe agent's grouped kernels: launch-shape sweep changes nothing; they're 20% slower even at 1 token
  (inner loop, 10-20 KB tables per threadgroup). Not tunable.
- shared-expert fusion alone (grouped off): llama-bench +1.5-2%, spec server neutral (85.4 vs 85.5). Not shipped.
- new grouped gate_up built from the 0014 kernel (patches/candidates/round2/moe-tuning, branch r2 in vendor/wt-r2):
  correct, but 82.7 vs 85.7 on real text, llama-bench pp5 149 vs 161. Real text gives only ~1.8 pairs per
  distinct expert at 5 tokens; fewer, uneven threadgroups and register pressure outweigh the saved decode.
- MUL_MAT_ID test-backend-ops segfaults on a 128-experts-per-token case (missing kernel_mul_mm_id_map0_ne20_128);
  pre-existing in the base build, unrelated to this model (top-8).

## Expert-decode experiments (vendor/wt-sign, patches/candidates/round2/moe-decode, not for merge)
- Knockout (kernels return immediately; wrong output, timing only), llama-bench d=4096:
  step 1 tok 18.7 ms -> experts 1.2 ms (7%); 2 tok 23.6 -> 1.0 ms (4%); 5 tok 31.3 -> 8.6 ms (27%: gate_up 5.9, down 2.4).
  The expert kernels are the hotspot only on 5-token verify steps; matches the ALU estimate (~7.8 ms).
- Sign masks by XOR on packed fp16 (bit-identical math): ALU 840 -> 797 per 128 weights, but pp5 160 -> 140 tok/s
  (bigger threadgroup tables, IQ2_S gate_up spills).
- Threadgroup shape sweep (nsg 1-8, rows/TG 8-64, gate_up and down): all within +-2% -> not occupancy-limited.
- Sign byte by parity instead of table: threadgroup loads 32 -> 16, but the compiler then spills 304 B in gate_up.
- Instruction mix per 128 weights (gate_up iq2_xs): ~289 INT32 (unpack/index/address) vs ~178 FP32 (math).
