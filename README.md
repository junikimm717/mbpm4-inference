# Local Qwen4-35B-A3B on a 24 GB M4 Pro

A reproducible, heavily tuned `llama.cpp` server for
[AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF)
(`AD-IQ2_XS`, 100K context) on an Apple Silicon 24 GB MacBook Pro, paired with custom distilled MTP draft heads,
a local web chat/translate UI (`chat-agent/`), and the `pi` coding agent.

## Quick start

```sh
make            # install deps, build patched llama.cpp, download model + distilled MTP heads (~26 GB)
make serve      # start Agent/chat server on http://127.0.0.1:8080 (100K ctx, thinking on)
make translate  # start Translate server on http://127.0.0.1:8080 (4K ctx, thinking off, V3-KO MTP)
make gui        # start local web UI on http://127.0.0.1:8180
make pi         # launch the pi coding agent against the local server
make stop       # stop local llama-server and chat-agent
make bench      # benchmark the live server (or standalone llama-bench if stopped)
```

All versions, commits, and model revisions are pinned in [config.env](file:///Users/junikim/Documents/prog/ai/config.env).
Only one `llama-server` profile fits in 24 GB unified memory at a time (`make stop` before switching between `serve` and `translate`).

## Speed at a glance

Measured on an M4 Pro (20-core GPU, 24 GB unified memory) with speculative decoding enabled:

| Workload | Typical speed | Notes |
|---|---|---|
| **Open-ended chat in `pi`** | **~85 tok/s** | `temp=1.0`, thinking on; ~2.3 s TTFT |
| **Translation (EN / KO / ES)** | **~100–104 tok/s** | `PROFILE=translate`, V3-KO MTP; ~166 ms TTFT, ~453 ms med total |
| **Long-context coding / analysis (38K–76K)** | **~102–114 tok/s** | Prefill ~567 tok/s, 3/3 needle recall, 16.8 GiB RSS |
| **Short-context writing & reasoning** | **~112 tok/s** | Cascade MPC adaptive MTP (`n_max=7`); up to ~135 tok/s on greedy code writing |
| **Code edits & rewrites** | **~200–203 tok/s** | Driven by `ngram-sam` suffix-automaton copy |
| **Plain decode (no spec decoding)** | **~63.5 tok/s** | Prefill ~734 tok/s (up from 49.3 tok/s stock) |

## What's under the hood

- **Fits 35B MoE + 100K context in 24 GB:** The main `AD-IQ2_XS` shard is 11.8 GiB, the `f16` KV cache adds ~2 GB at
  100K (10 full-attention layers × 2 KV heads), and the 11.5 GB n-gram table streams lazily from SSD (`--lazy-mode on`).
- **Custom distilled speculative drafters:** On-policy `K=4` distilled `Q8_0` MTP heads (`V2` general, `V3-KO`
  multilingual/translate) matched to the 2-bit target, sharing the target's `Q6_K` `output.weight` (−587 MiB RAM),
  paired with `ngram-sam` (~50 KB RAM) for copy-heavy edits.
- **52-patch Metal & runtime series (`patches/series/`):** Fused Metal kernels (hyper-connections, Gated-DeltaNet, MoE,
  Hadamard-512 1-bit LM-head shortlist), sparse Metal `KV_ROWS` above 8K depth, async SSD prefetch, recorded Metal
  compute-encoder replay cache, deferred UMA readbacks, adaptive MTP drafting (`n_max=7`), prompt-only `ngram-sam`,
  and fast `n=1` server/prefix caching push GPU busy to **~95.8%**. Every patch has an env-var kill switch.

## Prebuilt images (no weights)

GitHub Actions ([inference-image.yml](.github/workflows/inference-image.yml)) builds two weight-free targets on every push to `main`, `v*` tag, or manual dispatch:

- **macOS Apple Silicon Metal bundle (`.tar.gz` + `.dmg`):** native Metal `llama-server`/`llama-bench`/`llama-cli` (relocatable `@rpath`, zero Homebrew runtime deps) + prebuilt `chat-agent` UI + `scripts/` + `config.env`. Uploaded as a workflow artifact and attached to GitHub Releases on `v*` tags.
- **Linux Docker / OCI image (`ghcr.io/junikimm717/mbpm4-inference`):** multi-arch (`linux/amd64`, `linux/arm64`) with patched `llama.cpp` + prebuilt `chat-agent` UI (`START_GUI=1` by default, `:8080` API + `:8180` UI):
  ```sh
  docker run --rm -p 8080:8080 -p 8180:8180 \
    -v /path/to/models:/app/models \
    ghcr.io/junikimm717/mbpm4-inference:latest
  ```

## Repo layout

```text
Makefile                Top-level commands (build, model, serve, translate, gui, pi, stop, bench)
config.env              Pinned llama.cpp commit, HF repos/revisions, quant, context size
scripts/                Build, download, serve, gui, pi, and benchmark scripts (8 files)
patches/
  README.md             One-row summary + kill switch for every shipped patch (0001–0052)
  series/               52 ordered patches applied cleanly onto pinned llama.cpp
chat-agent/             Preact + Node local web UI (Agent chat + live Translate workspaces)
pi-agent/               Local pi coding agent config, lean SYSTEM.md, and tok/s footer extension
tools/                  A/B harness, GPU lock, roofline model, Metal/trace analysis, MTP distillation
bench/                  Latest verified A/B runs (ship49-ab, ship50-ab, long-ctx, translate runner)
docs/                   Engineering notes (PERF-NOTES.md, kernel-review.md, pi/hardware deep dives)
models/                 Active GGUF weights only (~26 GB: AD-IQ2_XS target + V2 & V3-KO MTP heads)
vendor/llama.cpp/       Patched & built llama.cpp binaries (gitignored)
skills/                 Agent playbooks (ab-benchmark, metal-kernel-work, ship-patch, pi-live-test, aws-gpu-jobs)
```

## Caveats

- **RAM is tight at 100K context:** Expect ~17 GB RSS while serving `PROFILE=fast`; close GPU-heavy apps for steady speed.
- **2-bit quantization trade-off:** `AD-IQ2_XS` is what fits 100K context in 24 GB (~80% top-1 agreement with BF16).
- **CPU spin-wait:** Metal sync spins one CPU core during active generation for lower latency (`GGML_METAL_SPIN_WAIT=0` to disable).
