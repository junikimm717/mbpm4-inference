#!/usr/bin/env python3
"""Interleaved A/B benchmark: shipped SAM vs pure ADAPT=4 MTP vs slow-start SAM.

Measures:
  - Real boilerplate coding: exact CRUD prompt at T=0.0 (2048 tok) & T=0.6 (2500 tok)
  - Verbatim edit copy: bench_spec_fixed.py `edit` at T=0.0 & T=1.0 (512 tok)
  - Standard main tasks: write@0, think@1, prose@1 (512 tok)
  - Exact greedy SHA-256 identity + per-step SAM vs MTP breakdown via SSE timings.
"""
import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = "/Users/junikim/Documents/prog/ai"
PORT = 8097
URL = f"http://127.0.0.1:{PORT}"
EDIT_SRC = os.path.join(ROOT, "vendor/llama.cpp/gguf-py/gguf/lazy.py")
MODEL = os.path.join(ROOT, "models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf")
MTP = os.path.join(ROOT, "models/drafts/distilled/mtp-Qwen4-35B-A3B-AD-IQ2_XS-Q8_0.gguf")
OUT_DIR = os.path.join(ROOT, "bench/sam-ab3")
os.makedirs(OUT_DIR, exist_ok=True)

CRUD_PROMPT = (
    "Write a crud app that allows an admin to manage users in a group "
    "and allows them to check donations from each user from stripe"
)


def build_tasks():
    src = open(EDIT_SRC).read()
    return [
        ("crud_g0", CRUD_PROMPT, 0.0, False, 2048),
        ("crud_d06", CRUD_PROMPT, 0.6, False, 2500),
        ("edit_g0",
         "Return the following Python file in full, unchanged except: add a one-line "
         "docstring to every function and method that lacks one. Output only the code.\n\n"
         "```python\n" + src + "\n```",
         0.0, False, 512),
        ("edit_t1",
         "Return the following Python file in full, unchanged except: add a one-line "
         "docstring to every function and method that lacks one. Output only the code.\n\n"
         "```python\n" + src + "\n```",
         1.0, False, 512),
        ("write_g0",
         "Write a complete, well-commented Python implementation of a red-black tree "
         "with insert, delete, search and in-order traversal, plus unit tests.",
         0.0, False, 512),
        ("think_t1",
         "A Python web service's p99 latency doubled after upgrading from Python 3.11 "
         "to 3.12, but p50 is unchanged. List the most likely causes and how you would confirm each one.",
         1.0, True, 512),
        ("prose_t1",
         "Explain in detail how TCP congestion control works, covering slow start, "
         "congestion avoidance, fast retransmit, fast recovery, and CUBIC vs BBR.",
         1.0, False, 512),
    ]


CONFIGS = {
    "base": {
        "bin": os.path.join(ROOT, "vendor/llama.cpp/build/bin/llama-server"),
        "spec": [
            "-md", MTP, "--spec-type", "draft-mtp,ngram-sam",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
            "--spec-draft-sampling", "probabilistic",
            "--spec-ngram-sam-n-match", "16", "--spec-ngram-sam-n-min", "48", "--spec-ngram-sam-n-max", "64",
        ],
        "env": {},
    },
    "no-sam": {
        "bin": os.path.join(ROOT, "vendor/llama.cpp/build/bin/llama-server"),
        "spec": [
            "-md", MTP, "--spec-type", "draft-mtp",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
            "--spec-draft-sampling", "probabilistic",
        ],
        "env": {},
    },
    "sam-smart": {
        "bin": os.path.join(ROOT, "vendor/wt-sam-tune/build/bin/llama-server"),
        "spec": [
            "-md", MTP, "--spec-type", "draft-mtp,ngram-sam",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.0",
            "--spec-draft-sampling", "probabilistic",
            "--spec-ngram-sam-n-match", "24", "--spec-ngram-sam-n-min", "16", "--spec-ngram-sam-n-max", "64",
        ],
        "env": {
            "LLAMA_SPEC_SAM_SLOW_START": "1",
            "LLAMA_SPEC_SAM_MIN_MATCH": "24",
            "LLAMA_SPEC_SAM_MIN_MATCH_SAMPLED": "28",
            "LLAMA_SPEC_SAM_MIN_DRAFT": "16",
            "LLAMA_SPEC_SAM_COOLDOWN": "6",
        },
    },
}


def start_server(tag, cfg, log_path):
    env = os.environ.copy()
    env.update({
        "LLAMA_OUTPUT_SHORTLIST_K": "1024",
        "LLAMA_OUTPUT_SHORTLIST_MAX_TOKENS": "8",
        "LLAMA_OUTPUT_SHORTLIST_HADAMARD": "512",
        "LLAMA_MTP_SHARE_OUTPUT": "1",
        "LLAMA_MTP_ADAPT": "4",
        "LLAMA_MTP_ADAPT_KAPPA": "1.00",
        "LLAMA_MTP_ADAPT_Q_BIAS": "0.0",
        "LLAMA_MTP_ADAPT_Q_SLOPE": "1.0",
        "LLAMA_TOOLS_GRAMMAR_AUTO": "0",
    })
    env.update(cfg["env"])
    cmd = [
        cfg["bin"], "-m", MODEL,
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "16384", "-np", "1", "-ngl", "999",
        "-fa", "on", "-ctk", "f16", "-ctv", "f16",
        "-b", "2048", "-ub", "1024", "--lazy-mode", "on",
        *cfg["spec"],
        "--cache-ram", "512", "--jinja",
        "--reasoning-format", "deepseek",
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
    ]
    logf = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    for _ in range(180):
        if proc.poll() is not None:
            logf.close()
            raise RuntimeError(f"Server {tag} exited early ({proc.returncode}); check {log_path}")
        try:
            with urllib.request.urlopen(f"{URL}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, logf
        except Exception:
            pass
        time.sleep(0.5)
    proc.terminate()
    logf.close()
    raise RuntimeError(f"Server {tag} failed to become healthy")


def stop_server(proc, logf):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    logf.close()
    time.sleep(1.5)


def run_task(name, prompt, temp, thinking, max_tokens):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "top_k": 20,
        "seed": 42,
        "stream": True,
        "timings_per_token": True,
        "cache_prompt": False,
        **({"reasoning_effort": "high"} if thinking else
           {"reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}),
    }
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks_text = []
    chunks_reas = []
    prev_dn = 0
    prev_da = 0
    sam_steps = 0
    sam_dn = 0
    sam_da = 0
    mtp_steps = 0
    mtp_dn = 0
    mtp_da = 0
    last_t = None

    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                chunks_text.append(delta["content"])
            if delta.get("reasoning_content"):
                chunks_reas.append(delta["reasoning_content"])
            t = obj.get("timings")
            if t:
                last_t = t
                dn = t.get("draft_n") or 0
                da = t.get("draft_n_accepted") or 0
                if dn > prev_dn:
                    d_dn = dn - prev_dn
                    d_da = da - prev_da
                    prev_dn = dn
                    prev_da = da
                    if d_dn > 7:
                        sam_steps += 1
                        sam_dn += d_dn
                        sam_da += d_da
                    else:
                        mtp_steps += 1
                        mtp_dn += d_dn
                        mtp_da += d_da

    text = "".join(chunks_text) + "\n---\n" + "".join(chunks_reas)
    sha = hashlib.sha256(text.encode()).hexdigest()[:12]
    t = last_t or {}
    dn = t.get("draft_n") or 0
    da = t.get("draft_n_accepted") or 0
    pn = t.get("predicted_n") or 0
    pms = t.get("predicted_ms") or 1
    steps = max(1, pn - da)
    return {
        "task": name,
        "temp": temp,
        "gen": pn,
        "tg_tps": round(1000.0 * pn / pms, 2),
        "ms_step": round(pms / steps, 2),
        "tok_step": round(pn / steps, 2),
        "acc": round(100.0 * da / dn, 1) if dn else 0.0,
        "avg_dn": round(dn / steps, 2),
        "sam_steps": sam_steps,
        "sam_dn": sam_dn,
        "sam_acc": round(100.0 * sam_da / sam_dn, 1) if sam_dn else None,
        "mtp_steps": mtp_steps,
        "sha": sha,
    }


def main():
    tasks = build_tasks()
    rounds = [
        ["base", "no-sam", "sam-smart"],
        ["sam-smart", "no-sam", "base"],
    ]
    all_rows = []
    out_jsonl = os.path.join(OUT_DIR, "results.jsonl")
    with open(out_jsonl, "w") as outf:
        for ri, order in enumerate(rounds, 1):
            for tag in order:
                print(f"\n=== Round {ri} :: {tag} ===", flush=True)
                log_path = os.path.join(OUT_DIR, f"r{ri}-{tag}.log")
                proc, logf = start_server(tag, CONFIGS[tag], log_path)
                try:
                    # quick warmup (16 tok) so first timed request isn't cold Metal pipeline init
                    run_task("warmup", "Say hi.", 0.0, False, 16)
                    for name, prompt, temp, thinking, max_tok in tasks:
                        row = run_task(name, prompt, temp, thinking, max_tok)
                        row["round"] = ri
                        row["tag"] = tag
                        all_rows.append(row)
                        outf.write(json.dumps(row) + "\n")
                        outf.flush()
                        print(
                            f"  {name:9s} tps={row['tg_tps']:6.2f} ms/st={row['ms_step']:5.1f} "
                            f"t/st={row['tok_step']:4.2f} acc={row['acc']:5.1f}% dn={row['avg_dn']:4.2f} "
                            f"sam={row['sam_steps']:2d}({row['sam_acc'] if row['sam_acc'] is not None else '-'}%) "
                            f"sha={row['sha']}",
                            flush=True,
                        )
                finally:
                    stop_server(proc, logf)

    # Aggregate summary
    print("\n================ SUMMARY (2 reversed interleaved rounds) ================", flush=True)
    by_tag_task = {}
    for r in all_rows:
        by_tag_task.setdefault((r["tag"], r["task"]), []).append(r)

    task_names = [t[0] for t in tasks]
    for tn in task_names:
        parts = []
        shas = {}
        for tag in ["base", "no-sam", "sam-smart"]:
            rows = by_tag_task[(tag, tn)]
            mean_tps = statistics.mean(x["tg_tps"] for x in rows)
            sams = sum(x["sam_steps"] for x in rows) / len(rows)
            shas[tag] = set(x["sha"] for x in rows)
            parts.append(f"{tag}={mean_tps:6.2f} (sam={sams:.0f})")
        ident = ""
        if tn.endswith("_g0"):
            all_s = set().union(*shas.values())
            ident = f"  [greedy {'IDENTICAL ' + next(iter(all_s)) if len(all_s) == 1 else 'DIFF ' + str(shas)}]"
        print(f"  {tn:9s}: " + " | ".join(parts) + ident, flush=True)

    for grp_name, grp in [
        ("CRUD (g0+d06)", ["crud_g0", "crud_d06"]),
        ("MAIN (write+think+prose)", ["write_g0", "think_t1", "prose_t1"]),
        ("EDIT (g0+t1)", ["edit_g0", "edit_t1"]),
    ]:
        parts = []
        for tag in ["base", "no-sam", "sam-smart"]:
            vals = [statistics.mean(x["tg_tps"] for x in by_tag_task[(tag, tn)]) for tn in grp]
            r1 = statistics.mean(by_tag_task[(tag, tn)][0]["tg_tps"] for tn in grp)
            r2 = statistics.mean(by_tag_task[(tag, tn)][1]["tg_tps"] for tn in grp)
            parts.append(f"{tag}={statistics.mean(vals):6.2f} [r1={r1:.1f}, r2={r2:.1f}]")
        print(f"\n  {grp_name:24s}: " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
