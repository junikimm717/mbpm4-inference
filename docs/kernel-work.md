# Fused Metal kernels for Qwen4-35B-A3B decode (M4 Pro 24 GB)

## Context
- Repo root: /Users/junikim/Documents/prog/ai. llama.cpp base = branch `perf-base` (master e922afc + patches/series 0001-0012).
- Model: models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf
  (arch `qwen4exp`; dense weights Q6_K/Q5_K, routed experts IQ2_XS/IQ2_S/IQ3_XXS, router F32; n_embd 2048,
  40 layers = 10 x (3 Gated-DeltaNet + 1 sparse-attention), 256 experts top-8 + 1 shared expert (512 ffn),
  "hc" hyper-connection residual with 4 streams, low-rank 256).
- GPU: Apple M4 Pro (MTLGPUFamilyApple9, agx "g16s"), ~273 GB/s, no tensor API.
- Decode step (1 token) = 5392 graph nodes, ~3660 dispatch groups, ~19.6 ms. Weight bytes/token 2.30 GB
  -> bandwidth floor 8.4 ms (9.9 ms @85%). ~10 ms/token is overhead => fusion target.

## Tools
- Per-kernel GPU profiler (patch 0012): `GGML_METAL_PROFILE=1` makes every fused group its own command buffer
  and prints `PROF <i0> <n_fused> <op> <name> <src0type> <ne> <us>` + `PROFGRAPH ...` to stderr. Isolated timings.
  Example: `GGML_METAL_PROFILE=1 <bin>/llama-bench -m $MODEL -ngl 999 -fa 1 -lzm on -p 0 -n 6 -r 1 -d 4096 2> prof.log`
  then `python3 tools/prof_summary.py prof.log 45`.
- Bytes per token: tools/bytes_per_token.py (needs numpy: `uv run --with numpy --with pyyaml python ...` with gguf-py on sys.path).
- Compiled-output inspection: `tools/metal-asm.sh <module> <kernel> [FC=idx:type:value ...]` (driver compiler stats, specialized AIR, native binary); see tools/REVIEW-GUIDE.md and docs/kernel-review.md.
- **tools/gpu-lock.sh <cmd>**: MANDATORY wrapper for anything that loads the real model (llama-bench, llama-server,
  llama-cli, profiler runs). RAM fits one model instance. Never load the model without it. Keep each locked run short (<10 min).
- Build: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF && cmake --build build -j 6 --target llama-server llama-bench test-backend-ops`
  (-j 6 max; machine is shared).

## Baseline profile (isolated GPU us per decode token, layer = one linear-attn layer)
hc stage (x80/token: before attn and before ffn in every layer), per instance ~57 us:
  [hc_post of previous block: SIGMOID+SCALE+DSV4_HC_POST] -> RMS_NORM+MUL (w_norm) -> MUL_MAT q5_K 8192->260
  (w_down_inject, ~1.46 MB, 12.7 us) -> SCALE 1/4 -> view split lo[256] / inject[4] -> SILU(lo) ->
  MUL_MAT q5_K 256->8192 (hc_gate = w_up, ~1.44 MB, 26.4 us) -> DSV4_HC_PRE (sigmoid gate, mean over 4 streams).
  Code: src/models/qwen4exp.cpp build_hc_mix / build_hc_combine. Floor ~11 us per instance.
MoE FFN block (x40), per layer ~161 us, floor ~48 us:
  ffn_moe_logits MUL_MAT f32 (2048x256 router) 11.8 | SOFT_MAX x6 fused (probs/topk/weights) 7.9 |
  ffn_gate/ffn_up shared expert q6_K 8.6+8.2 | shared_expert_gate f32 3.8 | MUL_MAT_ID ffn_moe_gate iq2_xs 29.0 |
  ffn_moe_up iq2_xs 25.8 | SWIGLU 3.6 | SIGMOID 2.7 | moe SWIGLU 3.8 | ffn_shexp (down) q6_K 8.7 |
  MUL_MAT_ID ffn_moe_down iq2_s 31.1 | MUL 3.1 | MUL x8 (weighted sum) 2.8 | ADD 2.3.
  Expert matvecs run at ~30% of bandwidth (ffn_moe_gate: 2.4 MB in 29 us; floor 9 us).
  (10 of 40 layers use iq2_s gate/up and iq3_xxs down instead.)

## Rules
- Decode (n_tokens small: 1..8 for spec-decode verify) is the target; prefill must not regress (check pp1024).
- Every fusion behind a kill switch env var (e.g. `GGML_METAL_NO_FUSE_<NAME>=1`) and only taken when its
  preconditions hold; otherwise existing path.
- Correctness: add test-backend-ops / test-fusion cases (Metal vs CPU) covering the fused pattern, incl. n_tokens 1..8.
  Model-level: greedy 200-token outputs for 2 prompts must match the baseline build, or if float reassociation
  changes bits, report first divergence position and run `llama-perplexity` (KLD vs baseline) on a short text.
- Measure with the profiler (isolated us) AND llama-bench `-p 1024 -n 64 -d 0,32768 -r 3` (end-to-end), under gpu-lock.
- Deliverable: commits in your worktree on top of perf-base + `git format-patch perf-base` into
  patches/candidates/kernels/<area>/, and a short report: kernels written, design (threadgroup shape, rows/SIMD,
  memory access pattern), measured before/after (isolated + end-to-end), correctness evidence.
- Don't touch other worktrees, don't push, don't modify patches/series.
