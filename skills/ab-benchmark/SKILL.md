---
name: ab-benchmark
description: A/B benchmark llama.cpp builds or env settings on the real spec-decode server workload (main_tg_tps over think/prose/write) with greedy-output identity. Use before claiming any speedup, shipping a patch, or comparing kernels/flags.
---

# A/B benchmark on the served workload

The only number that decides whether a change ships is `main_tg_tps` from an **interleaved** A/B on the
shipped server flags. llama-bench and profiler numbers are for attribution, not decisions.

## Steps
1. Build each candidate (its own worktree `vendor/wt-<name>/build/bin`). The baseline is the shipped build
   `vendor/llama.cpp/build/bin` (or a worktree at the shipped commit plus env to match).
2. Free the memory: check the live server is idle, then stop it.
   ```sh
   curl -s localhost:8080/slots | python3 -c "import json,sys;print([s.get('is_processing') for s in json.load(sys.stdin)])"
   pkill -f "llama-server.*--port 8080"
   ```
3. Run, interleaved, ≥2 rounds (each config ≈ 2.5 min per round):
   ```sh
   tools/gpu-lock.sh tools/ab_spec.sh bench/<experiment> 2 \
       base:vendor/llama.cpp/build/bin \
       new:vendor/wt-<name>/build/bin:ENV1=1,ENV2=0 \
       new-off:vendor/wt-<name>/build/bin:<KILL_SWITCH>=1
   ```
   Tag format `tag:bindir[:ENV=V,ENV=V]`. Include the candidate with its kill switch set: it must reproduce
   the baseline, which proves the switch works and catches build drift.
4. Read the results. Each config prints one `{"label", "main_tg_tps", "mean_tg_tps", "edit_tg_tps"}` line
   per round, plus per-task rows in `bench/<experiment>/<tag>.jsonl` (tg_tps, accept_rate). Check:
   - main_tg_tps difference vs the spread between rounds (noise is ~±1–2%).
   - `cmp bench/<exp>/base.greedy.txt bench/<exp>/new.greedy.txt`: greedy text must be identical, or
     explain why (float reassociation) and run a KLD check.
   - accept_rate per task: identical rates mean identical numerics. A changed temp-0 rate means the
     numerics changed. Lower acceptance can make a "faster kernel" slower end-to-end.
5. Restart the live server: `nohup ./scripts/serve.sh > server.log 2>&1 &`, wait for `/health`.

## Pitfalls
- Don't compare absolute numbers across separate runs. Machine state shifts everything by 2–3%
  (e.g. right after a reboot).
- One round at temp 1 is noisy (acceptance varies). Use ≥2 rounds for anything under ~5%.
- llama-bench `-p 1,2,5 -n 0` measures 1/2/5-token step cost but with random tokens and without the
  server's replay graph; treat it as a pre-filter only.
- If a baseline number looks absurd (e.g. pp2 ≈ 1 tok/s), stop: the GPU is unhealthy. Check
  `ioreg -r -c IOAccelerator -d 1 | grep "Device Utilization"` with nothing running, and
  `tools/roofline/roof.m` (expect ~260 GB/s, ~7.2 TFLOPS).
