# Fusion round 2: cut per-step kernel launches (Qwen4-35B-A3B decode/verify on M4 Pro)

## Why
Speculative decoding steps verify 1–5 tokens. Measured (GGML_TRACE, not serialized) vs. memory-traffic floor:

| step | measured | floor (bytes / 262 GB/s) |
|---|---|---|
| verify 1 token | 15.7 ms | 8.0 ms |
| verify 2 tokens | 22.3 ms | 10.6 ms |
| verify 5 tokens | 30.1 ms | 14.4 ms |
| 1 MTP draft token | ~1.3 ms GPU (+CPU) | 0.63 ms |

Compute is not a limit (6 GFLOP/token; GPU measured 7.1–7.6 TFLOPS, fp16 = fp32 = simdgroup MMA rate).
A target step has ~2100–2230 real dispatches (~55 per layer). The gap to the floor is launch/barrier overhead
and small kernels that never reach bandwidth. Goal: fewer, fatter kernels; every kernel near bandwidth.

Floor details: tools/roofline/model.py (per-step bytes), tools/roofline/roof.m (hardware ceilings).
Per-layer dispatch list of a real step: docs/layer-dispatch-map.txt. Raw profile of a spec-decode request
(serialized per-group timings, all graph types incl. MTP draft graphs): docs/prof-baseline-specstep.log.

## Context
- Repo root: /Users/junikim/Documents/prog/ai. llama.cpp base: commit 828b413 in worktree vendor/wt-n1
  (= master e922afc + patches/series 0001–0025). The shipped build vendor/llama.cpp/build/bin is identical:
  use it as the baseline binary. Previous fusion work and its design notes: patches/series 0013–0019,
  patches/README.md, docs/kernel-work.md (round 1 brief), docs/kernel-review.md, tools/REVIEW-GUIDE.md.
- Model: models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf (arch qwen4exp)
  Draft head: models/drafts/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf (all Q8_0, router F32, indexer BF16).
  Dense target weights Q6_K/Q5_K, experts IQ2_XS/IQ2_S/IQ3_XXS, router F32 [2048x256].
  40 layers = 10 x (3 Gated DeltaNet + 1 QSA sparse attention), MoE 256 experts top-8 + shared expert (ffn 512),
  hc hyper-connection residual (4 streams, low-rank 256), PLE n-gram table on layer 1.
- Graph code: src/models/qwen4exp.cpp (hc, QSA, PLE, GDN layer), src/models/delta-net-base.cpp (recurrent state
  replay), src/llama-graph.cpp (build_moe_ffn, output shortlist). Metal: ggml/src/ggml-metal/ggml-metal-fusion.cpp
  (fusion table, FULL vs STRUCTURAL checks), ggml-metal-ops.cpp, ggml-metal-device.cpp, kernels/*.metal.
- Shipped server flags: scripts/serve.sh (draft-mtp + ngram-mod, n-max 4, p-min 0.6, probabilistic,
  LLAMA_OUTPUT_SHORTLIST_K=1024, -c 102400, -fa on, f16 KV, --lazy-mode on).

## Setup (each agent)
    cd /Users/junikim/Documents/prog/ai/vendor/wt-n1
    git worktree add ../wt-f-<area> -b f-<area> 828b413
    cd ../wt-f-<area>
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
      -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build build -j 4 --target llama-server llama-bench llama-cli test-backend-ops
(-j 4 max: six agents share 14 cores.) Use your own scratch dir: $TMPDIR/f-<area>/.

## Hard rules
- **tools/gpu-lock.sh <cmd>** wraps EVERY command that loads the real model or runs GPU benchmarks/tests
  (llama-bench, llama-server, llama-cli, test-backend-ops perf, profiler runs, microbenchmarks). RAM fits one
  model instance; five other agents are waiting on the same lock. Keep each locked run short (< 5 min), never hold
  the lock while thinking/editing. For llama-server runs, start+request+kill inside ONE locked script.
  Use port 8095+<your index> for servers, never 8080.
- Don't touch other worktrees, vendor/llama.cpp, patches/series, config.env, scripts/. Don't push. Don't change
  system settings (sysctl, power, xcode-select).
- Every fusion/kernel change is behind a kill switch env var (`GGML_METAL_NO_FUSE_<NAME>=1` or similar) and is only
  taken when its preconditions hold; otherwise the existing path runs. Must not regress prefill (pp1024) or any
  n_tokens in 1..8.
- Correctness:
  1. test-backend-ops (Metal vs CPU) cases for every new kernel/fused pattern, including n_tokens 1..8
     (tests/test-backend-ops/*.cpp; fusion tests live in tests/test-backend-ops/fusion.cpp).
  2. Model-level: greedy (temp 0, thinking off) 300-token outputs for 2 prompts must match the baseline build.
     If float reassociation changes bits, report the first divergence position and run llama-perplexity KLD vs
     baseline on a short text (`--kl-divergence-base` from the baseline binary); mean KLD must be < 0.001.
- Measure end-to-end, not just serialized profiles (the profiler serializes groups and inflates small kernels):
  * `llama-bench -m $MODEL -ngl 999 -fa 1 -lzm on -b 2048 -ub 1024 -p 1,2,3,5 -n 64 -d 4096 -r 10`
    (pp1/pp2/pp5 ~= verify-step cost; tg64 = plain decode), baseline binary vs yours, interleaved, >= 2 rounds.
  * Draft-graph and server-level timing: `GGML_TRACE=<file>` on llama-server + tools/trace/trace_summary.py.
  * Profiler for attribution: `GGML_METAL_PROFILE=1 ... 2> prof.log`, tools/prof_summary.py.
- Inspect compiled output of new kernels (tools/metal-asm.sh: register count <= 96 / no spills, no stack).

## Deliverable
Commits on branch f-<area> in your worktree, `git format-patch 828b413 -o patches/candidates/round2/<area>/`,
and a report (<= 60 lines): what you fused/rewrote, dispatches per step before -> after (per layer type and B),
llama-bench pp1/pp2/pp5/tg before -> after, correctness evidence, kill switches, and anything you found
but did not do. Keep commits self-contained so they can be integrated with the other five areas: put new
kernels in new functions/files where possible, add fusion-table entries at the end, use FC_ indices from the
range assigned to you (to avoid collisions).
