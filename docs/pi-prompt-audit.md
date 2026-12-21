# `pi` Turn-1 Prompt Audit (Why Fresh Sessions Send ~3,973 Tokens)

**Date:** 2026-12-21  
**Target:** Local Qwen4-35B-A3B (`AD-IQ2_XS`, `qwen4exp.attention.indexer.top_k = 2048`) served via `scripts/serve.sh` (`-b 2048 -ub 1024`) and driven by `./scripts/pi.sh --no-session`.  
**Problem:** Fresh `pi` sessions send **3,752–3,973 prompt tokens** on Turn 1 (`bench/mtp-distill-v2-pi/pi-tmux.jsonl`: 3,752; `bench/pi-profile/pi.jsonl`: 3,973), immediately crossing Qwen4's **2,048-token QSA sparse-attention threshold** on message 1 and paying **~8.3–9.5 s** Turn-1 prefill plus **~5–8 tok/s** decode overhead on early turns.

---

## Executive Summary

1. **Single biggest culprit (`62.7%` of Turn 1): `AGENTS.md` is auto-loaded in full = `2,488` tokens.**  
   `AGENTS.md` alone (`2,446` tokens + `42` tokens XML wrapper) exceeds Qwen4's entire `2,048`-token QSA threshold by `440` tokens. Inside it, `## Current numbers` alone costs **`764` tokens** (`19.2%` of Turn 1) because Qwen4's pre-tokenizer (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, `\p{N}` rule) splits **every single digit into its own token** (`106.40`, `f33c97fa964c`, `25.73M`, etc.).
2. **Second biggest (`20.5%` of Turn 1): Built-in tool JSON schemas + Qwen4 `<tools>` template = `815` tokens.**  
   The 4 default coding tools (`read`, `bash`, `edit`, `write`) cost `715` tokens (`edit` alone is `279` tokens due to verbose nested descriptions), plus `100` tokens for the Qwen4 Jinja `<tools>` / `<tool_call>` wrapper and reasoning-effort header.
3. **Third biggest (`16.2%` of Turn 1): Base `pi` system instructions = `642` tokens**, over half of which (`336` tokens, `8.5%` of Turn 1) is the `<docs>` block listing three full Homebrew Cellar paths and a 13-file index of `pi`'s own harness documentation.
4. **Skills (`skills/*/SKILL.md`) currently contribute `0` tokens.**  
   `pi` only auto-discovers skills in `.pi/skills`, `.agents/skills`, `<agentDir>/skills`, and `~/.agents/skills` — not `.claude/skills`. (Wiring all 6 repo skills into `pi` would add another **`761` tokens**.)
5. **Fastest path below `2,048` (all coding tools + `<model>` + `<cwd>` intact):**
   - **Option 1 (zero changes to `AGENTS.md`):** Add a concise `pi-agent/SYSTEM.md` (`-493` tok, drops `<docs>`/`<tools>`/`<rules>`, preserves `<model>` and `<cwd>`) + pass `--no-context-files` in `scripts/pi.sh` with a 1-line pointer to read `AGENTS.md` when doing repo tasks -> **`1,016` tokens** (`-2,955` tok, **`1,032` tokens below 2,048**, fits in a single `ubatch=1024`!).
   - **Option 2 (keeps repo rules auto-loaded for all agents):** Trim `AGENTS.md` (`2,446 -> ~434` tok, moving `## Current numbers` to `README.md` / `docs/PERF-NOTES.md`) + `pi-agent/SYSTEM.md` -> **`1,466` tokens** (`-2,505` tok, **`582` tokens below 2,048**).
   - **Optional add-on (either option):** Compact the 4 tool schema descriptions via a small `before_provider_request` hook in `pi-agent/extensions/` -> saves another **`285` tokens** (`1,016 -> 731` tok for Option 1; `1,466 -> 1,181` tok for Option 2).

---

## 1. `pi` Installation & Prompt Construction Audit

- **Binary:** `/opt/homebrew/bin/pi -> ../Cellar/pi-coding-agent/1.10.0/bin/pi`
- **Package root:** `/opt/homebrew/Cellar/pi-coding-agent/1.10.0/libexec/lib/node_modules/@earendil-works/pi-coding-agent/`
- **Launch wrapper (`scripts/pi.sh`):**
  ```bash
  exec pi --agent-dir "$ROOT/pi-agent" --provider local-llama --model qwen4-35b-a3b-uncensored "$@"
  ```
- **How `pi` builds the system prompt (`dist/core/system-prompt.js`):**
  1. `buildSystemPromptSections()` builds structured XML sections in order:
     - `preamble` (plain text)
     - `<tools>` (short prose summary of active tools: `read`, `bash`, `edit`, `write`)
     - `<rules>` (deduped tool guidelines + general rules)
     - `<docs>` (Homebrew Cellar paths to `README.md`, `docs/`, `examples/` + 13 topic pointers)
     - `<addendum>` (only if `--append-system-prompt` or `APPEND_SYSTEM.md` exists)
     - `<project_context>` (every discovered `AGENTS.override.md` / `AGENTS.md` / `CLAUDE.md` file)
     - `<skills>` (XML list of discovered skills, if any)
     - `<model>` (`You are powered by the model ...`) — **important:** `system-prompt.js:117` explicitly comments:
       > `// Some models (Qwen4) reason far less on agent turns when the prompt does not name them.`
       Keep `<model>` intact in any optimization.
     - `<cwd>` (working directory)
  2. **Key behavior when `customPrompt` is set (`--system-prompt` or `<agentDir>/SYSTEM.md`):**
     `system-prompt.js:88-100` replaces `preamble` with `customPrompt` and **omits `<tools>`, `<rules>`, and `<docs>` completely**, while **still appending `<addendum>`, `<project_context>`, `<skills>`, `<model>`, and `<cwd>`**.
- **Context file discovery (`dist/core/resource-loader.js:107-170`):**
  - Checks `<agentDir>` (`pi-agent/`) and then walks from `cwd` up to `/` checking per directory (first match wins):
    `["AGENTS.override.md", "AGENTS.md", "AGENTS.MD", "CLAUDE.md", "CLAUDE.MD"]`
  - Because `AGENTS.md` matches first in `/Users/junikim/Documents/prog/ai`, `CLAUDE.md` and `GEMINI.md` are **not** loaded.
  - Controlled by CLI flag `--no-context-files` (`-nc`). (No equivalent key exists in `settings.json`.)
- **Skill discovery (`dist/core/package-manager.js:2190-2245`, `dist/core/skills.js`):**
  - Scans `.pi/skills`, ancestor `.agents/skills` (up to git root), `<agentDir>/skills`, and `~/.agents/skills`.
  - Controlled by `--no-skills` (`-ns`).
- **Tool selection & request hooks (`dist/core/settings-schema.js`, `dist/core/sdk.js:224-228`):**
  - Default active tools: `["read", "bash", "edit", "write"]` (configurable via `defaultTools` in `pi-agent/settings.json` or `--tools` / `--exclude-tools` / `--no-tools`).
  - Extensions in `pi-agent/extensions/` can hook `before_agent_start` (mutate prompt options) and `before_provider_request` (mutate final OpenAI-completions JSON payload, including `tools` descriptions).
- **Files in this repo auto-loaded by `pi` on startup:**
  | Path | Loaded? | Role / Impact |
  |---|---|---|
  | `pi-agent/settings.json` | Yes | Sets `defaultThinkingLevel: "high"` (no Turn-1 prompt bloat, but longer Turn-1 CoT pushes Turn 2 past 2,048 sooner) |
  | `pi-agent/models.json` | Yes | Defines `local-llama` (`127.0.0.1:8080/v1`, `reasoning: true`, `top_k=20`, `top_p=0.95`, `temp=1.0`) |
  | `pi-agent/extensions/tps.ts` | Yes | Footer throughput monitor; adds **0** prompt tokens and **0** tools |
  | `AGENTS.md` (7,486 B) | **Yes** | Injected verbatim into `<project_context>` (**`2,488` tokens**) |
  | `CLAUDE.md` / `GEMINI.md` | No | Shadowed by `AGENTS.md` (`CLAUDE.md`) or ignored (`GEMINI.md`) |
  | `.claude/skills -> ../skills` | No | Not in `pi`'s skill search paths (**`0` tokens**) |
  | `~/.agents/skills` | No | Directory does not exist (**`0` tokens**) |

---

## 2. Measurement Methodology (Zero-GPU Exact Ground Truth)

1. Captured the exact Turn-1 OpenAI-completions HTTP payload sent by `pi --agent-dir pi-agent --provider local-llama --model qwen4-35b-a3b-uncensored --no-session -p "What's the difference between a process and a thread? Keep it conversational."` using a temporary in-process `fetch`-intercepting extension (no network, no GPU, no `:8080` access).
2. Extracted the exact `tokenizer.chat_template`, `tokenizer.ggml.tokens` (248,320 vocab), `tokenizer.ggml.merges` (247,587 merges), and `tokenizer.ggml.token_type` directly from the GGUF header of `models/Qwen4-35B-A3B-Uncensored-GGUF/...-00001-of-00002.gguf` in pure Python.
3. Rendered the captured JSON through Qwen4's exact Jinja chat template and tokenized using Qwen4's exact BPE algorithm (`LLAMA_VOCAB_PRE_TYPE_QWEN35`, `ignore_merges = true`, control tokens `type == 3`).
4. **Validation against live `llama-server`:**
   - Live `bench/pi-profile/pi.jsonl` (captured Dec 21 08:15 on the same `AGENTS.md`): **`3,973` tokens**
   - Exact reconstructed tokenization (`sort_keys=True` / `sort_keys=False`): **`3,971` / `3,975` tokens** (`±0.05%` — exact match within JSON key-ordering).
   - Historical growth across `pi-tmux.jsonl` runs tracks `AGENTS.md` additions:
     - `bench/wave3-pi` (Dec 20 10:13): `3,445` tok
     - `bench/mtp-distill-pi` (Dec 20 15:27): `3,617` tok
     - `bench/mtp-distill-v2-pi` (Dec 21 04:27): `3,752` tok
     - `bench/pi-profile` (Dec 21 08:15): `3,973` tok

---

## 3. Exact Turn-1 Token Breakdown (`3,971` Reconstructed / `3,973` Measured)

### A. Top-Level Breakdown by Component

| Category / Section | Tokens | Chars | Share of Turn 1 | Notes |
|---|---:|---:|---:|---|
| **1. Auto-loaded Project Files (`AGENTS.md`)** | **2,488** | **7,627** | **62.7%** | **Exceeds 2,048 QSA threshold by itself** |
| &nbsp;&nbsp;`AGENTS.md` body | 2,446 | 7,444 | 61.6% | Full verbatim file contents |
| &nbsp;&nbsp;`<project_context>` + `<project_instructions>` XML wrapper | 42 | 183 | 1.1% | Path header + tags |
| **2. Built-in Tool JSON Schemas** | **715** | **2,952** | **18.0%** | Injected by Qwen4 Jinja `render_tools()` |
| &nbsp;&nbsp;`edit` JSON schema | 279 | 1,220 | 7.0% | Largest tool: long description + nested `edits[]` prose |
| &nbsp;&nbsp;`read` JSON schema | 185 | 712 | 4.7% | Long truncation/image/offset prose |
| &nbsp;&nbsp;`bash` JSON schema | 138 | 566 | 3.5% | Truncation + temp-file + timeout prose |
| &nbsp;&nbsp;`write` JSON schema | 113 | 454 | 2.8% | Compact |
| **3. Base `pi` System Instructions** | **638** | **2,541** | **16.1%** | Inside `messages[0]` (excluding `AGENTS.md`) |
| &nbsp;&nbsp;`<docs>` (pi harness documentation paths & index) | 336 | 1,355 | 8.5% | 3× full Homebrew Cellar paths + 13 doc links |
| &nbsp;&nbsp;`<rules>` (tool & style guidelines) | 131 | 591 | 3.3% | Partially duplicates tool schema prose |
| &nbsp;&nbsp;`<tools>` (1-line summary list of 4 tools) | 66 | 276 | 1.7% | Redundant with JSON tool schemas |
| &nbsp;&nbsp;`<model>` (model name/id/provider) | 61 | 146 | 1.5% | **Keep** (needed for Qwen4 agent reasoning) |
| &nbsp;&nbsp;`preamble` (coding assistant role) | 26 | 126 | 0.7% | Keep (short) |
| &nbsp;&nbsp;`<cwd>` (`/Users/junikim/Documents/prog/ai`) | 18 | 47 | 0.5% | Keep (short) |
| **4. Auto-loaded Skills (`<skills>`)** | **0** | **0** | **0.0%** | `.claude/skills` is not read by `pi` (6 skills would add `761` tok if wired) |
| **5. Chat Template Overhead & User Turn** | **130** | **579** | **3.3%** | |
| &nbsp;&nbsp;Reasoning header (`<|im_start|>system\nReasoning effort...`) | 11 | 51 | 0.3% | Qwen4 Jinja template |
| &nbsp;&nbsp;`# Tools` header + `<tools>` opening tag | 39 | 161 | 1.0% | Qwen4 Jinja template |
| &nbsp;&nbsp;`</tools>` + `<tool_call>` XML format instructions + `<|im_end|>` | 50 | 203 | 1.3% | Qwen4 Jinja template |
| &nbsp;&nbsp;System & user message delimiters (`<|im_start|>`, `<|im_end|>`) | 8 | 47 | 0.2% | 5 tok system + 3 tok user open |
| &nbsp;&nbsp;User prompt (`What's the difference between a process...`) | 16 | 77 | 0.4% | Example Turn-1 user message |
| &nbsp;&nbsp;Generation prompt (`<|im_end|>\n<|im_start|>assistant\n<think>`) | 6 | 40 | 0.2% | Fixed per request |
| **TOTAL (Turn 1)** | **3,971** | **13,699** | **100.0%** | **Measured live: `3,973` tok (`+1,925` over 2,048 QSA)** |

### B. Inside `AGENTS.md` (`2,488` Tokens = `62.7%` of Turn 1)

| `AGENTS.md` Section | Tokens | Chars | Chars/Tok | Share of Turn 1 | Why It's Heavy |
|---|---:|---:|---:|---:|---|
| `## Current numbers (2026-12-21, ...)` | **764** | 1,640 | **2.15** | **19.2%** | Dense numbers/hashes/paths; Qwen4 tokenizes every digit (`\p{N}`) separately |
| `## Hard rules` | **460** | 1,574 | 3.42 | **11.6%** | Safety rules + AWS SageMaker details |
| `## Layout` | **371** | 1,149 | 3.10 | **9.3%** | Directory & worktree inventory |
| `## Measuring (...)` | **324** | 1,162 | 3.59 | **8.2%** | Benchmarking caveats (already in `skills/ab-benchmark`) |
| `## Playbooks (skills/)` | **239** | 896 | 3.75 | **6.0%** | Markdown table of 5 skills |
| `# Local Qwen4-35B-A3B stack ...` (intro) | **222** | 787 | 3.55 | **5.6%** | Overview + read-first pointers |
| `## Long-running commands` | **66** | 236 | 3.58 | **1.7%** | Timing guidance |
| XML wrapper (`<project_context>` / `<project_instructions>`) | **42** | 183 | 4.36 | **1.1%** | Fixed wrapper when any context file loads |
| **Subtotal** | **2,488** | **7,627** | **3.07** | **62.7%** | |

---

## 4. Concrete Options to Get Turn 1 Well Below `2,048` Tokens

All options below were verified directly against `pi` 1.10.0 and tokenized with Qwen4's exact BPE tokenizer. **All coding-agent options preserve all 4 tools (`read`, `bash`, `edit`, `write`), `<model>`, and `<cwd>`.**

### Summary Comparison Table

| Configuration | Turn-1 Tokens | vs Baseline (`3,971`) | Margin Below `2,048` QSA | Prefill Ubatches (`ub=1024`) | Coding Tools | Auto-loaded Repo Rules |
|---|---:|---:|---:|---:|---|---|
| **Baseline** (`./scripts/pi.sh --no-session`) | **3,971** (live `3,973`) | — | **-1,923** (OVER) | 4 (~9.5 s) | All 4 | Full `AGENTS.md` |
| `pi-agent/SYSTEM.md` only | 3,478 | -493 (-12%) | -1,430 (OVER) | 4 | All 4 | Full `AGENTS.md` |
| `--no-context-files` (`-nc`) only | 1,483 | -2,488 (-63%) | **+565** | 2 (~3.0 s) | All 4 | Lazy (on demand) |
| **Option A:** `pi-agent/SYSTEM.md` + `-nc` (+ 1-line `AGENTS.md` pointer) | **1,016** | **-2,955 (-74%)** | **+1,032** | **1** (~1.8 s) | All 4 | Lazy pointer in `SYSTEM.md` |
| **Option B:** `pi-agent/SYSTEM.md` + lean `AGENTS.md` (~434 tok) | **1,466** | **-2,505 (-63%)** | **+582** | 2 (~2.8 s) | All 4 | Compact hard rules always loaded |
| **Option A + C:** Option A + compact tool schemas (`before_provider_request`) | **731** | **-3,240 (-82%)** | **+1,317** | **1** (~1.3 s) | All 4 | Lazy pointer in `SYSTEM.md` |
| **Option B + C:** Option B + compact tool schemas (`before_provider_request`) | **1,181** | **-2,790 (-70%)** | **+867** | 2 (~2.2 s) | All 4 | Compact hard rules always loaded |
| *Reference only:* `SYSTEM.md` + `-nc` + `--no-tools` (pure chat) | 188 | -3,783 (-95%) | +1,860 | 1 (~0.3 s) | None | None |

---

### Recommended Building Blocks

#### Lever 1: Add `pi-agent/SYSTEM.md` (`-493` tokens, zero CLI flags)
`pi` automatically discovers `<agentDir>/SYSTEM.md` (`pi-agent/SYSTEM.md`) and uses it as `customPrompt`, which strips the `336`-token `<docs>` block and redundant `<tools>`/`<rules>` sections while **automatically preserving `<model>`, `<cwd>`, `<project_context>`, and `<skills>`**.

A 66-token `pi-agent/SYSTEM.md`:
```markdown
You are a coding assistant in pi. Help inspect files, run commands, and edit code.

Rules:
- Use read for files, bash for ls/rg/find/commands, edit for targeted unique replacements (batch per file), write for new/rewritten files.
- Be concise; show file paths clearly.
```
- **Savings:** `559 -> 66` tokens (**`-493` tokens**).
- **Risk:** None for coding; only drops `pi`'s self-documentation paths (which users rarely ask the local model about).

#### Lever 2A (pi-only, zero impact on Claude/Gemini/Codex): Pass `--no-context-files` in `scripts/pi.sh` + lazy pointer (`-2,462` tokens)
In `scripts/pi.sh`, add `--no-context-files` (`-nc`) by default (or allow opting in with a flag) and append one line to `pi-agent/SYSTEM.md` (`+26` tokens):
```markdown
- When working on tasks inside this repository, read `AGENTS.md` first for repo rules, GPU-lock safety, and playbooks.
```
- **Savings:** `2,488 -> 26` tokens (**`-2,462` tokens**).
- **Why this works especially well:**
  - General chat / coding sessions started from the repo directory (including `tools/pi_tmux_bench.sh`) no longer pay `2,488` tokens of llama.cpp Metal-kernel notes on Turn 1.
  - Combined with Lever 1, Turn 1 drops to **`1,016` tokens** — **fitting inside a single `1024`-token prefill ubatch** and leaving **`1,032` tokens of headroom** before Qwen4's 2,048-token QSA sparse-attention threshold triggers.
  - Claude Code, Gemini CLI, and Codex are completely untouched.

#### Lever 2B (repo-wide, benefits all agents): Trim `AGENTS.md` to ~434 tokens (`-2,012` tokens)
If you want repo hard rules (`gpu-lock.sh`, `:8080` idle check, no spin-wait Metal kernels, AWS SageMaker guardrails) always present on Turn 1 without `-nc`:
1. **Move `## Current numbers` (`764` tokens!) out of `AGENTS.md`** into `README.md` or `docs/STATUS.md` — `README.md` already holds shipped status & numbers, and `AGENTS.md` already tells agents to read it first.
2. **Move detailed `## Measuring` caveats (`324` tokens)** into `skills/ab-benchmark/SKILL.md` (keeping a 1-line rule in `AGENTS.md`).
3. **Condense `## Layout`, `## Hard rules`, `## Playbooks`, intro, and `## Long-running commands`** from `1,358` tokens down to `~400` tokens while keeping every hard rule and playbook filename intact.
- **Savings:** `2,446 -> ~434` tokens (**`-2,012` tokens**).
- Combined with Lever 1 (`pi-agent/SYSTEM.md`), Turn 1 drops to **`1,466` tokens** (`+582` tokens of QSA headroom) with **no `--no-context-files` flag needed**.

#### Lever 3 (optional, `+285` extra tokens saved): Compact tool descriptions via `before_provider_request`
A ~25-line `pi` extension in `pi-agent/extensions/` hooking `pi.on("before_provider_request", ...)` can shorten the verbose prose in `payload.tools` descriptions while keeping the exact tool names, JSON schema types, and `required` fields identical:
- `edit`: `279 -> 148` tok (`-131`)
- `read`: `185 -> 111` tok (`-74`)
- `bash`: `138 -> 85` tok (`-53`)
- `write`: `113 -> 86` tok (`-27`)
- **Total savings:** `715 -> 430` tokens (**`-285` tokens**), pushing Option A down to **`731` tokens** (`+1,317` QSA headroom) or Option B down to **`1,181` tokens** (`+867` QSA headroom).

---

## 5. Additional Findings Worth Noting

1. **Multi-turn QSA crossing & `defaultThinkingLevel`:** `pi-agent/settings.json` sets `"defaultThinkingLevel": "high"`, and `llama-server` preserves prior-turn thinking by default (`preserve_thinking = true`, logged in `pi_server.log`). On `bench/pi-profile/pi.jsonl`, Turn 1 generated `747` output tokens. Starting Turn 1 at **`731–1,016` tokens** (Option A / A+C) keeps **all of Turn 1 and much of Turn 2** under the `2,048` QSA threshold even at `thinking=high`.
2. **Don't wire `skills/` into `.pi/skills` or `pi-agent/skills`:** Doing so would immediately inject **`+761` tokens** of `<available_skills>` XML into every Turn 1 (`reverse-engineer-anything` alone is `148` tokens, the 5 repo playbooks are `102–120` tokens each). Keeping playbooks discoverable by name/table only when needed avoids that overhead.
3. **Avoid `AGENTS.override.md` as a pi-only hack:** Although `pi` checks `AGENTS.override.md` before `AGENTS.md`, Codex also reads `AGENTS.override.md`, so using `pi-agent/SYSTEM.md` + `--no-context-files` (Option A) or trimming `AGENTS.md` cleanly (Option B) is much safer and cleaner.
