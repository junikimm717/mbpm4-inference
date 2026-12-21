---
name: metal-kernel-work
description: Write, modify, or tune ggml Metal kernels/fusions in this repo's patched llama.cpp (Qwen4 qwen4exp graph on M4 Pro). Covers worktree setup, kill switches, correctness tests, register/spill review, cost attribution (knockout, profiler caveats), and GPU safety.
---

# Metal kernel work

Read docs/PERF-NOTES.md first: several plausible ideas (grouped experts, XOR signs, megakernels, broad fusion)
were already measured and rejected, with the reasons.

## Setup
```sh
git -C vendor/wt-n1 worktree add ../wt-<name> -b <name> <base>   # base: 1f4fb04 = series through 0026
cd vendor/wt-<name>
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j 10 --target llama-server llama-bench test-backend-ops
```
Code map: graph in src/models/qwen4exp.cpp (hc, QSA, PLE, GDN layer), src/models/delta-net-base.cpp
(recurrent replay), src/llama-graph.cpp (MoE, output shortlist). Metal: ggml/src/ggml-metal/
ggml-metal-fusion.cpp (pattern table, FULL vs STRUCTURAL checks), ggml-metal-ops.cpp (dispatch),
ggml-metal-device.cpp (pipelines, function constants), kernels/*.metal (moe.metal = expert kernels from 0014).
New libraries are listed in GGML_METAL_LIBS in ggml-metal-device.m and kernels/CMakeLists.

## Rules
- Every new kernel or fusion is behind an env kill switch and only taken when its preconditions hold.
  Prefer function constants (FC_* in ggml-metal-impl.h; pick an unused index range) over runtime branches.
- Target n_tokens 1..8 (spec-decode verify); don't regress prefill (pp1024).
- Correctness: test-backend-ops Metal vs CPU for every touched op, incl. 1..8 tokens, skipped and duplicate
  expert ids (`./build/bin/test-backend-ops -b MTL0 -o <OP>`, under tools/gpu-lock.sh). Then greedy
  identity on the server (ab-benchmark skill).
- **Never write persistent or spin-waiting kernels** (grid barriers, flag polling across threadgroups).
  A running Metal kernel can't be killed from user space; a hang degrades the GPU until reboot.

## Review compiled output before timing
```sh
TREE=vendor/wt-<name> tools/metal-asm.sh moe kernel_moe_gate_up_iq2_xs_nr2 FC=2700:short:2 FC=2701:bool:true
```
Check `Temporary register count` (cap 96), `Spilled bytes` (must be 0 in hot kernels), ALU and
threadgroup/device load counts, and the INT32 vs FP32 mix. Spills appear easily: the existing MoE kernels
sit at 88–96 registers, and small source changes flip the allocation.

## Cost attribution
- **Knockout** is the most reliable: add a temporary env that makes the op's dispatch return early (wrong
  output, timing only) and run llama-bench `-p 1,2,5 -n 0 -r 6 -d 4096`. The step-time drop is the op's real
  in-place cost, including overlap. Remove the switch before shipping.
- GGML_METAL_PROFILE=1 (+ tools/prof_summary.py) serializes every fused group: small kernels look ~5 µs
  slower, and fused packs attribute their time to the first node's name.
- GGML_TRACE=<file> (+ tools/trace/trace_summary.py, trace_gaps.py) gives true per-command-buffer GPU time
  and CPU gaps on a running server.
- GGML_METAL_ENC_STATS=1 (branch f-encoder) counts dispatches/barriers per graph.

## Done means
An interleaved server A/B shows a gain beyond noise with identical greedy output. Then use the ship-patch
skill. Otherwise record the result in docs/PERF-NOTES.md ("Tried and rejected") and save the branch as
`git format-patch` under patches/candidates/<topic>/.
