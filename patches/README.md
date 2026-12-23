# Performance patch series

Applied in order by `scripts/build-llama.sh` on top of the pinned llama.cpp commit (`config.env`).
Each is an upstream llama.cpp PR not yet merged as of the pin. `candidates/` holds the original PR diffs;
`candidates/rebased/` holds hand-ported versions of PRs that no longer applied (promoted into `series/` once measured).

| Patch | PR | What | Lossless |
|---|---|---|---|
| 0001 | #34015 | PLE gather: cheaper per-token lookup | yes |
| 0002 | #34042 | Metal: dequantize only referenced quantized-KV rows | yes |
| 0003 | #34110 | Grouped MUL_MAT_ID kernel for ≥128 token-expert pairs (prefill) | yes |
| 0004 | #34279 | Coalesce Metal readbacks (MTP / spec decode) | yes |
| 0005 | #34304 | Opt-in 1-bit LM-head shortlist: `LLAMA_OUTPUT_SHORTLIST_K=1024` | no (approx. tail logits; off unless env set) |
| 0006 | #35013 | ssm_conv decode packing | yes |
| 0007 | #35118 | Drop attention-gate `cont` | yes |
| 0008 | #34959 | Finer K/V row lists for QSA prefill (tests hunk dropped) | yes |

Measured on M4 Pro 24 GB, AD-IQ2_XS, f16 KV, -ub 1024 (llama-bench, tok/s):

| | stock e922afc | + series | + shortlist env |
|---|---|---|---|
| pp1024 | 636 | 682 | 673 |
| tg64 | 49.3 | 51.0 | 53.7 |
| pp1024 @ 32K | 530 | 541 | 530 |
| tg64 @ 32K | 43.7 | 44.4 | 46.7 |
| 0009 | #33873 | Skip QSA indexer when all pools fit in top_k (hand-ported) | yes (selection identical) |
| 0010 | #30680 | Metal hc_post gate fusion (hand-ported, + 3-node pattern) | yes |
| 0011 | #33976 | PLE hot-row RAM cache + direct upload (hand-ported). `LLAMA_QWEN4_PLE_CACHE_MIB` (default 64), `LLAMA_QWEN4_PLE_CACHE=0` = old path | yes |
| 0012 | (local) | Per-kernel GPU profiler, `GGML_METAL_PROFILE=1` (off = no effect) | yes |
| 0013 | (local) | Fused qwen4exp hc stage: `kernel_hc_post_norm_f32` (hc_post+RMS norm, ≤8 tokens) and `kernel_hc_pre_up_q5_K` (scale+silu+w_up matvec+hc_pre, 1–3 tokens). Isolated 56→30 µs per stage ×80. Off: `GGML_METAL_NO_FUSE_HC_POST_NORM=1` / `GGML_METAL_NO_FUSE_HC_PRE_UP=1` | no: float reassociation; KLD vs unfused 0.0017, top-1 99.5% (same as toggling existing fusions) |
| 0014 | (local) | Fused MoE down + router-weighted sum (IQ2_XS/IQ2_S, decode batches), on; fused gate+up+SwiGLU for 4–15 tokens (made default-on by 0018). Also: fusion packer no longer splits a pattern at the span limit; `GGML_METAL_FUSION_MAX` 16→24. Off: `GGML_METAL_NO_FUSE_MOE_DOWN=1` | yes (greedy byte-identical) |
| 0015 | (local) | Fused Gated-DeltaNet chains: `kernel_gdn_conv_f32` (conv-state store + ssm_conv + silu + q/k l2 norm, ≤16 tokens), alpha/beta gating folded into `kernel_gated_delta_net` (FC 1604), `kernel_rms_norm_mul_sigmoid_mul_f32_4` (output norm + z-gate). Per GDN layer 62→29 µs (1 tok), 114→55 µs (8 tok). Off: `GGML_METAL_NO_FUSE_GDN_CONV` / `_GDN_GATE` / `_RMS_NORM_GATE` | yes (greedy + PPL identical) |
| 0016 | (local) | ssm_conv: row kernel instead of batched for 2–16 tokens (`GGML_METAL_SSM_CONV_BATCHED_MIN`, default 17) | yes |
| 0017 | (local) | GDN_CONV for the spec-decode replay/rollback graph | yes |
| 0018 | (local) | `kernel_hc_pre_up_q5_K_mt` (fused hc stage at 2–3 tokens, weights decoded once for all tokens); MOE_GATE_UP default-on (fix: shape checks also applied in STRUCTURAL fusion mode, so the optimizer no longer packs patterns that never fire). Off: `GGML_METAL_NO_HC_PRE_MT`, `GGML_METAL_NO_FUSE_MOE_GATE_UP` | no: KLD 0.0008–0.0014 vs 0015, below batch-size noise (0.0015) |
| 0019 | (local) | From the native-code review (`docs/kernel-review.md`): `kernel_hc_pre_up_q5_K_ni1` read weights through a byte view, leaving a 32-byte stack spill; now `as_type<uchar4>`. Spill 0, 791→773 instructions, no measurable speed change | yes (bit-identical) |
| 0020 | (local) | `GGML_TRACE=<file>`: non-serializing CPU/GPU event trace (command-buffer GPU times via completion handlers, sched/build/alloc/encode/sync, server spec phases). Analyze with `tools/trace/trace_summary.py`, `trace_gaps.py`. Off when unset | yes |
| 0021 | (local) | Multi-shape graph cache: keep graphs + child schedulers for up to 8 recent ubatch shapes (spec-decode verify sizes alternate 1..5; MTP alternates 5→1→1→1→5). Rebuild = ~2.8 ms CPU. Target rebuilds 99→33, MTP 458→38 per 512-token request. `LLAMA_GRAPH_CACHE=n` (default 8, 0 = off) | yes |
| 0022 | (local) | Metal: spin on a shared event in synchronize instead of `waitUntilCompleted` (returns ~30 µs after GPU end instead of 75–100 µs). Burns one CPU core while generating. `GGML_METAL_SPIN_WAIT=0` = old blocking wait | yes |
| 0023 | (local) | qwen4exp: MTP drafter prefetches (madvise) PLE n-gram rows for drafted tokens so SSD reads overlap drafting; PLE set_input 441→144 µs per verify. `LLAMA_QWEN4_PLE_PREFETCH_NEXT=0` = off | yes |
| 0024 | (local) | metal: multi-threadgroup TOP_K for ≤16 rows of ≥16K columns (vocab shortlist + sampling top-k ran on one GPU core, ~265 µs → ~50 µs). Deterministic, test-backend-ops TOP_K 534/534. Spec bench mean 104.3→107.4 tok/s, every task +2–4% (bench/topk). `GGML_METAL_TOP_K_MT=0` = off | yes |
| 0025 | (local) | llama: output shortlist for multi-token (verify) batches. Greedy output identical, but only +0.3% (noise): the 1-bit scan over 5 tokens is ALU-bound. Default off; `LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8` = on | yes (off) |
| 0026 | (local) | qwen4exp/metal: Gated-DeltaNet layer body of the spec-decode replay graph in 6 dispatches instead of ~20 (conv+history, gate+replay, store+norm fused; pending k/v/gates read from cache in place). Bit-identical output. Spec bench mean 108.3→110.1 tok/s (+1.8%, 2 interleaved rounds, bench/round2-verify). `LLAMA_GDN_R2=0` = off; Metal: `GGML_METAL_NO_FUSE_GDN_CONV_HIST/_GDN_GATE_REP/_GDN_STORE_NORM` | yes |
| 0027 | (local) | qwen4exp: MTP `process()` KV-only short-circuit when `n_outputs == 0` (skips Q, QSA scoring, FlashAttn, attn_out, entire Q8_0 MoE FFN, head_mix, output; `srv_spec_process` 1.3–1.6 ms → median 106 µs). Bit-identical. `LLAMA_MTP_KV_ONLY=0` = off | yes |
| 0028 | (local) | llama: MTP draft backend sampling directly over the `K=1024` output shortlist (`t_logits_sl`) and skipping `SET_ROWS` / `PAD(248K)` / second 248K `TOP_K`. Combined with 0027: `main_tg_tps` 86.95→89.25 (+2.65%, bench/mtp-spec-ab, 2 rounds, bit-identical). `LLAMA_DRAFT_SAMPLE_SHORTLIST=0` = off | yes |
| 0029 | (local) | metal: FP16 double-buffered 4-bit nibble LUT `Q1_0` matmul (`kernel_mul_mv_q1_0_lut_f32_b{1..8}`, default `B=2..8` via `GGML_METAL_Q1_LUT_MIN_B=2`, 0 spills, 1.38–2.14× faster on `n=2..5`). Makes `LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS=8` (now enabled in `serve.sh`) a net win: `main_tg_tps` 85.70→88.45 (+3.21%, bench/q1-lut-ab, 2 rounds, bit-identical). `GGML_METAL_NO_Q1_LUT=1` = off | yes |
| 0030 | (local) | metal: specialized `half8x8` MMA kernel for `Q6_K` (`kernel_mul_mv_mma_q6_K_f32`, 0 spills, −20% loop instrs, `VRCopies` 66→9, rolling pipeline on `nt1/nt2`, +13–16% isolated `Q6_K` perf on `n=2..8`, `llama-bench` pp2 +6.6%, pp5 +4.2%) + env-tunable MMA tiling (`GGML_METAL_MMA_NSG_*`/`_NT_MAX`). `GGML_METAL_NO_Q6K_MMA_SPEC=1` = off | no: minor float reassociation (greedy prompt 1 300/300 identical, prompt 2 diverges past tok ~200 on 1 docstring word; cleaner than 0013/0018) |
| 0031 | (local) | metal: 0-shmem `constant`-cache MoE kernels (`IQ2_XS`/`IQ2_S`) with alignment-safe packed vector `qs` loads and spill-free `nr=1` (`gate_up`, 80–82 GPRs) / `nr=2` (`down`, 87–89 GPRs, 0 idle simdgroups). Eliminates table copies and shmem occupancy caps; `llama-bench` pp5 +2–3%, stacked server A/B +0.5% on top of 0027–0030, bit-identical. `GGML_METAL_MOE_CONST=0` = off | yes |
| 0032 | (local) | llama: CPU target sampling directly over the `K=1024` output shortlist (`t_logits_sl`/`t_logits_sl_ids`), skipping 5 MB full-vocab readback + 248K CPU logit scan on safe completions (`srv_accept` 404→12.8 µs, idle 257→8 µs/step). Bit-identical greedy + identical temp-1 accept rates. `LLAMA_TARGET_SHORTLIST_SAMPLE=0` = off | yes |
| 0033 | (local) | qwen4exp: offload synchronous `madvise(MADV_WILLNEED)` in `ple_prefetch_next` to a model-owned background worker thread (512-entry ring, joined in `~llama_model_qwen4exp` before `munmap`; fixes trace bracketing). `ple_prefetch_next` avg 1.8 µs, `srv_draft` GPU-idle 456→61 µs/step. Bit-identical. `LLAMA_QWEN4_PLE_PREFETCH_ASYNC=0` = off | yes |
| 0034 | (local) | metal: early-commit CB 0 (`GGML_METAL_CB0_NODES=24`, ramping `24→96→256` on target, 2 CBs on draft) + skip dead `cb_start` pre-scan on `n_cb==1` + reserve exact chunk size in `ggml_metal_op`. Halves `mtl_encode→gpu0` lag (`129→68 µs` draft, `139→66 µs` target) with `0.62–0.67 µs` `CB0→CB1` gap; head-to-head +1.4–2.7 tok/s (`bench/wave2-cb0-ab`, 95.25→97.95). Bit-identical. `GGML_METAL_CB0_NODES=0` = off | yes |
| 0035 | (local) | llama: host-dequantize `tok_embd` on small batches (`n_tokens <= 16`, `LLAMA_HOST_TOK_EMBD_MAX_TOKENS`) for both target and MTP graphs, eliminating CPU `split 0` (`n_splits` 2→1 on `ctx2` and `ctx3`). Bit-identical. `LLAMA_HOST_TOK_EMBD=0` = off | yes |
| 0036 | (local) | qwen4exp: async `ple_row_cache` warm-up on `ple_prefetch_worker` (reads outside mutex) + skip redundant synchronous `madvise` in `ple::set_input` on decode (`n_tokens <= 8`); `ple::set_input` 35.7→9.8 ms (med 3.7 µs). Bit-identical. `LLAMA_QWEN4_PLE_PREFETCH_CACHE=0` = off | yes |
| 0037 | (local) | metal: fuse `shared_expert_gate` (`1×2048` F32) + `SIGMOID` + `MUL` + `ADD` (`kernel_shexp_gate_add_f32`, 33 GPRs, 0 spills, 1 barrier, 160→40 dispatches across 40 layers). `GGML_METAL_NO_FUSE_SHEXP_GATE=1` = off | no: minor FMA reassociation (greedy prompt 1 300/300 identical) |
| 0038 | (local) | metal: route F32 small-batch `MUL_MAT` (`B=2..8`) to exact-FP32 `simdgroup_float8x8` MMA (`rows_min` 6→2; fixes `ffn_moe_logits` router spilling 16–32 B at 96 GPRs on 64 sgs → 52 GPRs, 0 spills, 512 sgs). `GGML_METAL_F32_ROUTER_OPT=0` = off | no: minor FP32 reassociation |
| 0039 | (local) | metal: fused `half8x8 × float8x8` MMA `HC_PRE_UP` for `B=4..8` (`kernel_hc_pre_up_q5_K_mma`, 55 GPRs, 0 spills, kills 240 dispatches + 13 MB gate traffic/step, +2.5% `pp4/pp5`) + row-split short-K `Q8_0` matvec (`kernel_mul_mv[_id]_q8_0_f32_rs{2,4}`, 49 GPRs, 0 spills, 0 shmem/barriers, kills 50–75% idle threads in MTP `hc_gate-40` & `ffn_moe_down-40`). `GGML_METAL_NO_HC_PRE_MMA=1` / `GGML_METAL_NO_Q8_0_RS=1` = off | no: minor float reassociation |
| 0040 | (local) | llama: depth-keyed `graph_cache_key` (`n_kv`, `n_kv_rows`, QSA `n_pool`) and default `LLAMA_GRAPH_CACHE` 8→16 so short and long requests coexist without evicting each other. Bit-identical. | yes |
| 0041 | (local) | qwen4exp: async prefetch drafted `token_embd.weight` rows alongside PLE on `ple_prefetch_worker` (`row=-1`), slashing target `set_input` `tok_embd` NVMe faults 36.2→5.1 ms (med 178→2.0 µs, 89×) with zero RAM pressure. Bit-identical. `LLAMA_QWEN4_TOK_EMBD_PREFETCH=0` = off | yes |
| 0042 | (local) | metal: pre-allocated persistent 256 KiB shared staging pool for coalesced `ggml_metal_set_tensor_async` (`async_host_input_stages`), eliminating `srv_spec_process → draft 0` sync stall (`idle during compute[ctx3]` 401→233 µs/step, +0.75 tok/s). Bit-identical. `GGML_METAL_ASYNC_SPLIT_COPY=0` = off | yes |
| 0043 | (local) | llama: decode-only coarse KV padding (`LLAMA_KV_DECODE_PAD=1024`, only when `n_tokens <= 8 && used > 256` so prompt-eval `fa_mm` K-splitting is untouched), slashing `alloc[ctx2]` KV graph realloc storms during decode. Bit-identical. `LLAMA_KV_DECODE_PAD=0` = off | yes |
| 0044 | (local) | metal: fold staged `ggml_metal_set_tensor_async` blits (`pending_wrs`) directly onto unretained CB 0's blit encoder before compute encoding (and use `commandBufferWithUnretainedReferences` on standalone flush), removing the separate retained `cmd_buf_wr` and CB-to-CB handoff stall. Combined 0043+0044 (`bench/w4-ship44-ab`, 2 interleaved rounds): `main_tg_tps` 105.85→106.40 (+0.55, 2/2; deterministic `T=0` 110.48→111.53 [+1.05], `write@0` 125.0→128.1, `think@0` 104.8→106.0; peak 107.0). Bit-identical. `GGML_METAL_UNRETAINED_WR=0` = off | yes |
| 0045 | (local) | llama: decode-only coarse QSA k-pool padding (`LLAMA_KPOOL_DECODE_PAD=256`, `n_tokens <= 8`) + lockstep `n_kv` boundary alignment with 0043 (`LLAMA_KV_DECODE_PAD=1024`), eliminating every-256-token `ctx2` decode graph rebuilds and LRU `graph_cache` evictions at >2K depth (`bench/pi-depth-ab`: `95.25→96.98` [+1.73 tok/s] across 4.5K/9K). Bit-identical. `LLAMA_KPOOL_DECODE_PAD=0` = off | yes |
| 0046 | (local) | metal/qwen4exp: QSA deep-context stack — (1) `fa_vec_common.metal` register-spill fix (`q1_ne2` 32B→0B, `q4_ne1` 528B→0B, `q2_ne2` 336B→32B); (2) fused `GET_ROWS [+ FILL] + LIGHTNING_INDEXER` direct F16 pooled-key gather (`GGML_METAL_FUSE_INDEXER_GATHER=0` = off, bit-identical); (3) register-cached `kernel_top_k_f32_i32_reg` for `ncols <= 4096` (`GGML_METAL_TOP_K_REG=0` = off, 1× device load, 0 spills, bit-identical); (4) Metal `ggml_internal_top_k_rows` (`GGML_OP_CUSTOM`, ungrouped bitonic + grouped bit-packed shmem + adjacent I32+F16 pair fusion) unlocking `LLM_FUSED_OP_FLASH_ATTN_KV_ROWS` on Metal, gated at `LLAMA_KV_ROWS_MIN_KV=8192` (`LLAMA_KV_ROWS_DECODE_GROUP=1`, `LLAMA_KV_ROWS_DISABLE=1` = off). Combined 0045+0046 (`bench/pi-ship46-ab`, 2 interleaved rounds): `4.5K T0` `105.05→106.80` (bit-identical `594f25c0235b`), `4.5K T1` `93.60→96.50` (bit-identical `cefa50bb373c`), `9.0K T0` `89.45→104.65` (`+3.5%` prefill, `0/0` graph reallocs), mean **`96.04→102.65`** (+6.61 tok/s, +6.9%) | yes (<8K bit-identical; ≥8K minor FP reassociation in `KV_ROWS`) |
| 0047 | (local) | metal/llama/server: short-prompt TTFT optimizations — extend `GDN_CONV` (`GGML_METAL_GDN_CONV_MAX_NT=128`, was 16), `HC_POST_NORM` (`GGML_METAL_HC_POST_NORM_MAX_NT=128`, was 8), and host `tok_embd` (`LLAMA_HOST_TOK_EMBD_MAX_TOKENS=128`, was 16, eliminates `n_splits=2` on 17–128 tok prompts), plus opt-in `LLAMA_SERVER_SKIP_END_CHECKPOINT=1` (enabled in `PROFILE=translate`, skips the `prompt_len - 4` checkpoint split while keeping `is_user_start` system-prompt checkpoints). `llama-bench` `pp16` +5.2%, `pp32` +5.8%, `pp64` +8.6%, `pp128` +9.9% (`495→544 t/s`), `pp1024` 758 t/s untouched; 18-prompt EN/KO/ES translation A/B (`bench/translate/ttft-ab`, 2 interleaved rounds): median TTFT **`196.6→169.3 ms`** (−27.3 ms / −13.9%), short TTFT `177.2→154.9 ms` | yes (minor float reassociation in `HC_POST_NORM` for 9–128 tok prompts) |

Rejected: #30047 (few-row MUL_MAT_ID MMA; no effect for n<16, upstream regressions reported),
#28699 (obsolete: current master already caches pooled indexer keys).

Final quiet A/B, full series (tok/s): pp1024 638→657, tg64 49.3→52.1, pp@32K 529→528, tg@32K 44.0→45.3.
Greedy output (2 prompts × 200 tokens) byte-identical to stock.

With 0013–0014 (quiet interleaved A/B vs 0001–0012): tg64 52.2→58.3, tg@32K 45.2→49.9, pp1024 717→720, pp@32K 527→541.
0013/0014 came from `patches/candidates/kernels/{hc,moe}`; merged with one conflict fix (MoE function-constant base 2600→2700).
With 0015–0018 (quiet interleaved A/B vs 0001–0014, 2 rounds): verify-step ms at 1/2/3/4/5/8 tokens
20.4/26.5/30.4/32.6/34.4/41.6 → 20.5/25.0/28.3/30.5/32.7/38.1; tg64 58.6→60.5; pp1024 720→734.
0015–0017 from `patches/candidates/kernels/gdn`, 0018 from `.../verify` (merge conflict in pipeline getters, both kept).

With 0020–0023 (fixed-prompt server A/B, `scripts/bench_spec_fixed.py`, shipped config, 2 rounds): 104.0/103.8 → 110.1/110.5 tok/s.
llama-bench tg128 60.6 → 63.5. Greedy output byte-identical. GPU idle per spec step 9.0% → ~7%.
