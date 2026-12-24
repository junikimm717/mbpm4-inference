# Performance notes: what was tried, what worked, what didn't

Lab notebook for decode speed on the M4 Pro (20-core GPU, 24 GB). Read before starting any optimization so
dead ends aren't repeated. Newest first within each section. Raw data in bench/ and patches/candidates/.

## Where the time goes (measured)
- Hardware ceilings (tools/roofline/roof.m): DRAM streaming read 258–268 GB/s (~450 GB/s while the working
  set fits in the ~16 MiB on-chip cache); 7.1–7.6 TFLOPS, and fp32 = fp16 = simdgroup 8×8 MMA (no faster
  matrix path on M4; M5 adds one).
- Bytes per step (tools/roofline/model.py): 1 token = 2.1 GB (1.53 GB dense weights incl. hc + DeltaNet
  projections, 0.31 GB active experts, 73 MB shortlisted LM head, 126 MB DeltaNet fp32 state, ~60 MB KV +
  indexer) → 8.0 ms. 5 tokens = 3.8 GB → 14.4 ms. Context depth barely matters (QSA reads ~2051 cells).
- Measured (GGML_TRACE, not serialized, series 0001–0042): verify 1/2/3/4/5 tokens = 14.5/18.6/21.4/23.9/25.4 ms
  (was 15.7/22.3/28.3/30.5/30.1 ms at 0026); MTP `process()` median 0.08 ms (was 1.3–1.6 ms); one MTP draft token
  0.94 ms GPU (was 1.3 ms; floor 0.63 ms); `srv_accept` 13–14 µs (was 404 µs). GPU busy 94.6–94.8% (~95.5% steady state),
  idle ~1.25–1.6 ms/step (was 2.78 ms/step at 0031; `idle during compute[ctx3]` 401→233 µs/step, `tok_embd` set_input med 178→2.0 µs).
- Launch overhead is small: 1-token graph = 1472 dispatches, 917 barriers (within 4% of the
  dependency-depth bound). A barrier costs ~1.05 µs GPU + 0.45 µs CPU; a dispatch without one ~0.1–0.2 µs.
  Total ~1–1.3 ms per step. (vendor/wt-f-encoder/round2-notes, GGML_METAL_ENC_STATS=1)
- Knockout of the routed-expert kernels (llama-bench): 1 token 1.2 ms of 18.7 (7%), 2 tokens 1.0 of 23.6,
  5 tokens 8.6 of 31.3 ms (27%: gate_up 5.9, down 2.4). They're ALU-bound: ~5.6–6.5 instructions per weight
  for IQ2 decode, ~289 INT32 (unpack/index/address) vs ~178 FP32 per 128 weights.
- So the honest floor for a 5-token verify step is ~16 ms (experts' ALU + memory for the rest), not 14.4.

## Shipped wins (in patches/series; see patches/README.md for kill switches)
| change | gain | note |
|---|---|---|
| 0050 Metal compute-encoder replay cache (`GGML_METAL_REPLAY_CACHE=1`), zero-byte split-input sync fix (`ggml-backend.cpp`), and deferred UMA readbacks (`GGML_METAL_UMA_RD=1`) + `event_record` `ev_done` fix | `PROFILE=fast` `main_tg_tps` **98.00→99.10** (+1.10 / +1.12%, 2/2; `think@0 +2.0%`, `prose@0 +2.1%`, `write@0 +1.6%`, `edit@0 +2.9%`); `PROFILE=translate` **94.45→95.95 t/s** (+1.50 / +1.59%, 2/2), med total **494.9→484.0 ms** (−10.9 ms, EN/KO/ES all 2/2); **GPU busy `94.77%→95.73–95.94%`** (`1,814→1,422–1,499 µs/step` idle; `inner_mtl_wait 404→0`, `gpu_set 404→0`, `gpu_rd 1,506→0`, `TARGET` CB 0 commit `121→21 µs`, `mtl_encode` `1,834→496 µs`) | `bench/ship50-ab` (2 interleaved rounds `r1 base→cand`, `r2 cand→base`, 100% bit-identical greedy `bdb8a6d235a9` & draft/accept counts), `bench/trace-0049` vs `bench/trace-replay-v3`; graph scheduler itself (`graph_cache`) was already ~0 (`0.37%`, `99.5%` hit rate), while encoder replay + zero-byte `rs_s_copy` sync bug + `gpu_rd` blits were the real CPU/GPU-idle wins |
| 0049 Hadamard-512 `Q1_0` output shortlist (`LLAMA_OUTPUT_SHORTLIST_HADAMARD=512`) + shared target `Q6_K` `output.weight`/`output_q1_0` for `qwen4exp` MTP (`LLAMA_MTP_SHARE_OUTPUT=1`) + `PROFILE=translate` `DRAFT_P_MIN=0.6` | `PROFILE=fast` `main_tg_tps` **102.15→103.25** (+1.10 tok/s, 2/2; `prose@1` **89.5→95.2** [+6.4%], accept **67.9%→74.7%**; `write@1` **104.3→109.7** [+5.1%], accept **73.8%→76.1%**; `think@1` accept **70.3%→72.7%**); `PROFILE=translate` **93.30→99.45 tok/s** (+6.6%, 2/2), med total **510.4→479.4 ms** (mean **595.6→533.8 ms**), KO accept **48.9%→65.0%** (+16.1 pp, KO mean total **−140 ms**); **−587 MiB wired RAM** | `bench/ship49-ab` (2 interleaved rounds, bit-identical greedy `8090a11feaf0`), `bench/shortlist-ko-diag`, `bench/sl-opt-sweep`; fixes real raw-`Q1_0` Korean outlier corruption (`es-ko-short` 126-tok English-mixing runaway → exact 33–36 tok Korean, `18/18` exact match at `hdmd=512`) and removes `Q8_0` vs `Q6_K` LM-head mismatch (`mean_cos=0.999815`) |
| 0048 `ngram-sam` Suffix Automaton (`SamLookup`) speculative drafter (`--spec-type draft-mtp,ngram-sam`, `n_match=16`, `n_match_sampled=20`, `n_min=48`, `n_max=64`) | `edit_tg_tps` **191.65→195.4–197.75** (`edit@1` **186.6→196.0–199.4**, +5–7%; edit accept **81.6%→91.3–92.4%**, +10 pp); ~50 KB RAM vs 16 MB `ngram-mod` hash table; zero false positives on `think`/`prose`/`write` | `bench/sam-ab2` (2 interleaved rounds, bit-identical greedy) + `sam_16_20`; inspired by `chenwainuo/qwen4_fast` `SamLookup`, retuned from `min_match=4` (which caused false positives vs our fast MTP) to `16`/`20` |
| 0047 Short-prompt TTFT & `PROFILE=translate` stack (`GDN_CONV`/`HC_POST_NORM`/host `tok_embd` extended to `<=128` tok; `LLAMA_SERVER_SKIP_END_CHECKPOINT=1` in `PROFILE=translate`; `-c 4096`, `PLE_CACHE=1024 MiB`, thinking off, `T=0.7`) | `llama-bench` `pp16` +5.2%, `pp32` +5.8%, `pp64` +8.6%, `pp128` **+9.9%** (`495→544 t/s`), `pp1024` 758 t/s; 18-prompt EN/KO/ES translation med TTFT **196.6→169.3 ms** (−13.9%), med total **2,351→~500 ms** (4.7× faster than `PROFILE=fast` thinking) | `bench/translate/ttft-ab` (2 interleaved rounds); raising `MUL_MAT_ID` `use_mm` above 128 pairs hurt TTFT (+8–13 ms) and was dropped |
| 0045–0046 Deep-context QSA & `pi` stack (decode-only `LLAMA_KPOOL_DECODE_PAD=256` + 1:1 `n_kv` lockstep; `fa_vec` spill fix, fused `GET_ROWS+LIGHTNING_INDEXER`, reg-cached `TOP_K`, Metal `KV_ROWS` gated at `LLAMA_KV_ROWS_MIN_KV=8192` w/ `DECODE_GROUP=1`) + `pi` Option A prompt trim (`pi-agent/SYSTEM.md` + `--no-context-files`) | deep-ctx 4.5K–9K mean **96.04→102.65** (+6.61 / +6.9%: `4.5K T0` 105.05→106.80, `4.5K T1` 93.60→96.50, `9.0K T0` 89.45→104.65); **37.8K** `T1` 93.1→**105.3** (`T0` 110.0→111.6, `ms/step` −10.5%), **75.8K** `567.3 pp` / **114.2** `T0` / **101.8** `T1` (3/3 needles, 16.8 GiB RSS); live `pi` **82.7→85.5 tok/s** (peak **88.9**), Turn-1 **3,973→1,023 tok** / **9.5→2.3 s** TTFT | `bench/pi-ship46-ab` (2 interleaved rounds, bit-identical <8K `594f25c0235b` / `cefa50bb373c`), `bench/long-ctx-32k-64k`, `bench/pi-opt-pi/pi-tmux.jsonl`, `docs/pi-prompt-audit.md`, `docs/pi-qsa-analysis.md` |
| 0043–0044 Wave 4 submission & KV-pad stack (decode-only `LLAMA_KV_DECODE_PAD=1024`, fold staged `set_tensor_async` writes onto unretained CB 0 `GGML_METAL_UNRETAINED_WR=1`) | main **105.85→106.40** (2/2 rounds: 106.3/106.5 vs 105.8/105.9; peak 107.0 in `w4-uma-ab`); deterministic `T=0` **110.48→111.53** (+1.05 tok/s; `write@0` 125.0→128.1, `think@0` 104.8→106.0) | `bench/w4-ship44-ab` (2 interleaved rounds, 100% bit-identical greedy `f33c97fa964c`); kills `alloc[ctx2]` reallocs & separate retained `cmd_buf_wr` CB boundary |
| V2 on-policy distilled AD-IQ2_XS MTP head (`models/drafts/distilled/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf`, warm-started from V1, 4× L40S `K=4` exact full-vocab CE+JSD over 25.73M tok — 14M pure on-policy `AD-IQ2_XS` rollouts + 12M off-policy anchor — with `top_k=20, top_p=0.95` sampler-matched target & frozen BF16 `output.weight`) | main **100.70 stock → 102.87 v1 → 105.63 v2** (+2.77 / +2.69% over V1, +4.93 / +4.90% over stock, 3/3 rounds: 105.9/105.0/106.0); `think@0/1` 104.9/97.6, `prose@0/1` 100.4/91.6, `write@0/1` 125.6/113.9, `edit@1` 155.1→187.6; live `pi` **82.7 tok/s** | `bench/mtp-distill-v2-ab` (3 interleaved rounds) & `bench/mtp-distill-v2-pi`; on-policy val KL −18.0% below V1 (`0.8067→0.6615`), `tvd_acc` `67.2%→71.0%`; fixes V1's `think@1` & `edit@1` timidity; drop-in at `n_max=4, p_min=0.6` (V1 backed up as `-v1.gguf`) |
| V1 distilled AD-IQ2_XS MTP head (`...-v1.gguf`, 4× L40S EAGLE-3 `K=4` KL distillation on 15.5M off-policy tokens; `tools/mtp-distill/`) | main **100.80→102.83** (+2.03 tok/s, +2.02%, 3/3 rounds: 102.9/102.8/102.8 vs 100.6/100.9/100.9); `prose@1` 83.9→91.5 (+9.0%), `write@1` 108.9→114.6 (+5.3%), `think@0` 98.9→100.6 | `bench/mtp-distill-ab` (3 interleaved rounds); val KL −54.4% (`1.0947→0.4995`), accept rate +5.4 to +15.0 pp across all 6 main tasks; superseded by V2 |
| 0035–0042 Wave 3 stack (zero-split `tok_embd` + async PLE/tok_embd prefetch, fused `shexp_gate_add`, F32 router MMA, `B=4..8` MMA `HC_PRE_UP` + MTP short-K `Q8_0_RS`, depth-keyed graph cache, persistent async split staging) | main 97.20→99.95 (pk 100.2) / kill-switch 96.2→100.1 (+2.8–4.1%; `ms/step` −3.0%) | bench/wave3b-ab (2 interleaved rounds) & bench/wave3-ship; greedy prompt 1 300/300 identical, GPU busy 94.6–94.8%, `write@0` 122.0 tok/s |
| 0032–0034 Wave 2 GPU-idle elimination (target shortlist sampling, async PLE prefetch worker, early-commit CB 0) | main 94.65→97.95 / kill-switch 95.0→97.5 (+2.6–3.3%) | bench/wave2-ab, wave2-cb0-ab, wave2-ship; 100% bit-identical greedy + temp-1 accept rates; GPU idle 2.78→1.42 ms/step |
| 0027–0031 Wave 1 stack (MTP KV-only + draft shortlist, Q1_0 FP16 LUT + verify shortlist, Q6_K half8x8 MMA, 0-shmem MoE) | main 86.15→91.85 (+6.6%, peak 92.5) | bench/stack-ab, 2 interleaved rounds; 0027/28/29/31 bit-identical, 0030 minor reassociation |
| 0026 DeltaNet layer body in 6 dispatches (replay graph) | main 83.9→85.7 (+2.1%) | bit-identical |
| 0024 multi-threadgroup TOP_K for few long rows | old mean 104.3→107.4 (+3%) | vocab top-k ran on 1 core: 265→50 µs |
| Q8 MTP head + `--spec-draft-sampling probabilistic` | think@1 64→74–79 | default exact-match verification throws away good drafts at temp>0 |
| 0020–0023 n=1 system patches | +6% served | graph cache, spin-wait sync, PLE prefetch |
| 0013–0019 fused kernels round 1 | decode 52.2→60.5 | hc, MoE gate_up/down, GDN chains, verify kernels |
| 0001–0011 upstream PRs | decode 49.3→52.2 | |

## Tried and rejected (don't redo without a new idea)
- **Full-table MTP `token_embd.weight` prefault (`515 MiB`) + `LLAMA_QWEN4_PLE_CACHE_MIB=512` (`bench/trace-replay`)**: pushed 24 GB macOS unified memory into page-cache eviction pressure, spiking target `20llm_graph_input_embd` (`15.5→99.9 µs`, max `27.3 ms`) and `ple` (`83.5→162.4 µs`, max `11.7 ms`). Never bulk-prefault `tok_embd` tables on 24 GB RAM; use zero-RAM single-row async `MADV_WILLNEED` like `0041`.
- **`IQ3_XXS` `MOE_DOWN` fusion (`nr=1`, 75–82 GPRs, 0 spills, 1.1 KB shmem or constant tables)**: 10 layers (`0–2, 33–39`) use `iq3_xxs` for `ffn_moe_down`; `nr=2/4` spilled 48–64 B, while `nr=1` eliminated spills cleanly, yet 2-round interleaved `llama-bench -p 1,2,5` was `pp1 +1.1–1.8%` (`52.8→53.8`) and flat/slightly slower on `pp2/pp5` (`90.3→89.9`, `174.3→173.5`). Stock `mul_mv_id_iq3_xxs_split` already saturates DRAM on the 1.5× larger 3-bit weights concurrently with shared-expert matvecs. Reverted.
- **`qwen4_fast`-style `BT=4` grouped shared-`sX` `MUL_MAT_ID` (`vendor/wt-moe-sx`, `patches/candidates/qwen4_fast-moe-sx/`)**: 8 SGs (256 thr, 16 rows/TG, 4 KB `sX`, 0-shmem `constant` IQ tables, 46 GPRs, 0 spills, `test-backend-ops` 35/35 pass), yet slowed `pp16` `214→166` (−22%), `pp32` `246→170` (−31%), `pp64` `356→254` (−29%), `pp128` `495→298` (−40%). Our `0003` `kernel_mul_mm_id` (`64×32` `simdgroup_half8x8` MMA with `has_hi` upper-half skip) gets 4× better `sb` reuse, 4× fewer threadgroups, and coalesced 16-weight block loads.
- **Metal `KV_ROWS` decode grouping (`LLAMA_KV_ROWS_DECODE_GROUP=4`) & `< 8K` `KV_ROWS` (`bench/pi-depth-ab`)**: grouping 4 consecutive verify tokens into a unioned sparse row list slowed decode `95.25→88.48` (each token attends over the larger union). Even ungrouped (`DECODE_GROUP=1`), indirect `kv_rows` gather loses to sequential masked `fa_vec` below ~8K depth (`101.2` vs `104.8` at 4.5K) while winning decisively at ≥8K (`93.4–104.7` vs `89.0` at 9K, `O(2048)` flat out to 100K). Fixed in `0046` by gating `sel_group()` at `LLAMA_KV_ROWS_MIN_KV=8192` for both prefill and decode with `LLAMA_KV_ROWS_DECODE_GROUP=1`.
- **Fusion round 2** (six agents, patches/candidates/round2/, RESULTS.md): only gdn shipped. moe −18%
  (grouped kernels), hc −7% (spills at 5/8 tokens, numerics shift), qsa −4% (greedy differs), draft and
  encoder neutral. Fewer launches ≠ faster: fused kernels that spill, lose occupancy or parallelism are slower.
- **Expert grouping for verify batches** (decode each distinct expert once for all its tokens): three versions
  (agent's moe_grp, mine in wt-r2 `GGML_METAL_MOE_G_MIN`), all slower on real text (82.7 vs 85.7). Real text
  has only ~1.8 (token, slot) pairs per distinct expert at 5 tokens; fewer, uneven threadgroups + register
  pressure cost more than the saved decode.
- **Shared-expert fusion** (MOE_GU_SH/MOE_DN_SH): llama-bench +1.5–2%, server neutral.
- **Cheaper IQ2 sign handling** (vendor/wt-sign): XOR sign masks on packed fp16 → fewer instructions but
  pp5 160→140 (bigger tables, spills); parity-computed sign bytes → compiler spills 304 B. MoE threadgroup
  shape sweeps (nsg 1–8, rows 8–64) all within ±2%. The 96-register cap is the binding constraint.
- **Output shortlist for verify batches (0025 + 0029, now ON in serve.sh)**: previously +0.3% because
  generic `Q1_0` MMA was ALU-bound (1.3–1.7 ms). Fixed by 0029 (FP16 double-buffered 4-bit nibble LUT for B=2..8):
  +3.2% (`main_tg_tps` 85.7→88.5, bit-identical). `B=1` stays on stock `mul_mv_q1_0` (`MIN_B=2`).
- **Shmem-cached scalar few-row Q6_K / Q5_K kernels** (`wt-q6k-mt` v1): scalar FMAs reading shmem activations
  scaled linearly with `B` (`pp5` 156.2→148.0), losing to 8×8 MMA which stays flat across `B=2..8`. Pivoted
  to specialized pipelined `half8x8` `kernel_mul_mv_mma_q6_K_f32` (shipped as 0030, `pp2` +6.6%, `pp5` +4.2%).
- **Pre-unpacked `half4` shmem grid + XOR sign masks in `moe.metal`** (`wt-moe-lut` v2): cut ALU −48% with
  0 spills, yet slowed `pp5` 162.7→127.0 (−22%)! Expanding shmem 4.2→10.2 KB (`iq2_xs`) / 8→16 KB (`iq2_s`)
  crushed `nsg=2` occupancy (14→4–6 sgs/core) and random `uint4` shmem loads tripled TG traffic/bank conflicts.
  Flipping to 0-shmem `constant`-cache reads (`nr=1/2`, 0 spills) won +2–3% `pp5` (shipped as 0031).
- **Wave 4 RE hardware experiments (`docs/re-m4-gpu-mpp.md`, `docs/re-metal-iogpu.md`, `docs/re-ane-apple-ml.md`)**:
  - **24 KiB `constant uint4` `half8` MoE LUT (`wt-w4-moe-lut`)**: cut AGX3 dyn instr −43.8% (`368→207`), 0 spills, 0 B shmem, yet slowed `main_tg_tps` **105.8→95.1** (−10.7) — random-indexed 8+16 KiB tables thrash M4's tiny L1 constant cache.
  - **Rolled `Q6_K` `NT=4` pipeline & TG-staged `half` `y` (`wt-w4-q6k-pipe`)**: cut GPRs 87→68/55, yet slowed `main_tg_tps` **105.8→103.5 / 94.9** (branchless `select` mux & `NSG_K=4` shmem barriers cost more than shipped `0030`).
  - **Load-time 16B-aligned SoA `Q6_K` repack (`wt-w4-q6k-soa`, 1,176 MB, 0-ULP bit-exact, +0.003 GiB wired)**: cut `mul_mv` dev loads −40% (`20→12`) and `mul_mv_mma` −18% (`22→18`), yet `bench/w4-soa-ab2` was flat (`106.20` vs `105.90` off / `106.10` base, `T=0` `110.78` vs `110.68`) — proves M4 Pro's 128B L1/L2 coalescer already merges `ushort` loads at full DRAM bandwidth!
  - **In-place `Concurrent ↔ Serial` encoder switching (`wt-w4-serial-enc`, bypassing `AGXMetalG16X` `@"driver-tg-opt"`)**: slowed `main_tg_tps` **105.8→105.2** (`SERIAL_RUN=1`) and **106.5→104.6** (`SERIAL_RUN=3`) — ObjC encoder lifecycle churn outweighed `driver-tg-opt`.
  - **Mixed-quant V2 MTP heads (`Q4_0`/`Q5_K` on `blk.40` exps or full `blk.40`, `bench/w4-mtp-quant`)**: `102.6–104.9` vs `106.5` `Q8_0` (`T=1` acceptance dropped 3–6 pp). Keep V2 MTP at `Q8_0`.
  - **Metal 4 MPP (`libTensorOps.rtlib`), `MTL4VisibilityOptionNone`, CPU ARMv9 SME2/BNNS, and ANE/CoreML/FoundationModels**: all verified dead ends on M4 Pro (`Apple9` lacks M5 NAX; `MTL4VisibilityOptionNone` emits identical `0x6000_0160`; SME2/ANE share the saturated 273 GB/s UMA bus and ANE lacks dynamic top-8-of-256 MoE).
- **Draft-side `top_k=20, top_p=0.95` filter (`vendor/wt-spec-stop`, `LLAMA_SPEC_DRAFT_TOP_K/P`)**: helped slightly on V1 (`+0.4 tok/s`), but paired with V2 on 3-round interleaved A/B (`bench/mtp-distill-v2-ab`) it was slightly slower on main (`105.47` vs `105.63`) and hurt `edit` (`179.3` vs `194.7`). V2's sampler-matched CE+JSD distillation already learned the `top_k=20, top_p=0.95` sharpness natively in the weights; not shipped.
- **Probabilistic spec cutoff `KEEP_MIN_P=0.25..0.42` / V2 `p_min` & `n_max` sweeps** (bench/mtp-spec-ab, bench/wave3-ab3, bench/mtp-distill-v2-sweep/sweep2): `0.25` hurt `prose@1` (83.3→74.0); `0.42` hurt `think@1` (95.1→88.1). On V2, `p_min` peaks cleanly at `0.60` (`0.45→103.1`, `0.50→104.2`, **`0.60→106.0/105.9`**, `0.65→105.2`, `0.70→102.9`) and `n_max=4` beats `n_max=5` (`105.9` vs `105.6`). Keep `--spec-draft-n-max 4 --spec-draft-p-min 0.6`.
- **Superblock-granular `Q5_K` MMA (`q5_K_blk` for `w_di`)**: 0 spills, but 94 GPRs + 36 loop VRCopies cut occupancy vs stock 72-GPR `mul_mv_mma_q5_K`, costing −1.25% on `llama-bench pp5` (191.6→189.2). Dropped.
- **Fused shared-expert `Q6_K` `gate+up+SwiGLU` (`NSG=16`, 48 GPRs, 0 spills)**: neutral on `main_tg_tps` (99.90 vs 99.95) and +0.57 ms/step slower (`24.88` vs `24.31`) because separate `ffn_gate` + `ffn_up` (`nsg=16` each) already execute concurrently on Metal; splitting `NSG=16` into `8+8` halved K-parallelism per matrix. Dropped.
- **Full-table `token_embd.weight` prefault at load (801 MiB)** (`LLAMA_PREFAULT_TOK_EMBD`): pushed 24 GB macOS unified memory into page-cache eviction pressure (`ple` max latency spiked to 117 ms!). Replaced by zero-RAM per-token async row prefetch (`0041`, `tok_embd` set_input med 178→2.0 µs).
- **Coarse `LLAMA_KV_CACHE_PAD=768` during prompt eval**: changed `fa_mm` K-splitting on short 52-token prompts, shifting greedy trajectories and dropping `write@0` accept rate (73.1→59.2%). Kept only the bit-identical depth-keyed `graph_cache` (`0040`).
- **Per-step `MTLBuffer` allocation in `GGML_METAL_ASYNC_SPLIT_COPY` v1**: IOGPU allocation overhead ate the 150 µs overlap gain (`99.45` vs `100.05`). Fixed in `0042` with a persistent 256 KiB staging pool (+0.75 tok/s).
- **Megakernel / persistent kernel**: a grid barrier costs ~0.7–1.4 µs/phase vs ~0.9–1.2 µs for a dependent
  dispatch, works only up to ~160 threadgroups, and a mistake hangs the GPU until reboot. Not worth it.
- **Retraining a drafter / official weights**: official weights accept MTP drafts at the same rate; the
  2-bit target is the acceptance cap (~20% top-1 disagreement with BF16). DFlash drafters ~40% acceptance.
- **Bigger quant for better acceptance**: BF16 ~67 GiB, Q4 22 GiB main weights; GPU limit 18.2 GiB.
  IQ3_XXS (16 GiB) would leave ~10–20K context and decode ~25% slower per step.
- q8_0 KV cache: catastrophic on Metal at depth (README).

## Open leads (ranked by expected value)
1. **Remaining GPU-idle (~1.42–1.50 ms/step on 0050, GPU busy ~95.8–95.9%)**: `sync[ctx3]` (Metal `MTLSharedEvent` wakeup ~39 µs/draft), `set_inputs[ctx3]` (MTP `tok_embd` NVMe faults — single-row async `MADV_WILLNEED` without bulk prefault), `srv_update` (~107–124 µs/step).
2. **Dense `Q6_K` + MoE `IQ2_XS`/`IQ2_S` inner loops**: `linear_attn_qkvz` + `Qcur_full` + `attn_output` (~1.15 GB `Q6_K`) and routed experts (~8 ms ALU-bound at B=5) remain the bulk of GPU execution time.
3. **QSA small-op stragglers (10 layers)**: `RMS_NORM+ROPE` and `SIGMOID+MUL` attention gate.

## Known issues
- test-backend-ops `-o MUL_MAT_ID` segfaults on a 128-experts-per-token case (missing
  kernel_mul_mm_id_map0_ne20_128) in the base build too. Unrelated to this model (top-8).
- Spin-wait sync (0022) burns one CPU core while generating (`GGML_METAL_SPIN_WAIT=0`).
