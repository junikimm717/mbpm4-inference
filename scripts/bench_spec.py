#!/usr/bin/env python3
"""Decode-speed benchmark for speculative decoding configs, via /v1/chat/completions `timings`.

Tasks (realistic, chat-templated, thinking off so output is the measured content):
  write : write new code from scratch
  edit  : return an existing source file with small edits (draftless n-gram drafting shines here)
  prose : explain a concept in prose
Prints one JSON line per (task, temp) and a mean decode tok/s.
"""
import argparse, json, os, statistics, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDIT_SRC = os.path.join(ROOT, "vendor/llama.cpp/gguf-py/gguf/lazy.py")

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

def tasks():
    src = open(EDIT_SRC).read()
    return {
        "write": "Write a complete, well-commented Python implementation of a red-black tree with insert, delete, search and in-order traversal, plus unit tests.",
        "edit": "Return the following Python file in full, unchanged except: add a one-line docstring to every function and method that lacks one. Output only the code.\n\n```python\n" + src + "\n```",
        "prose": "Explain in detail how TCP congestion control works, covering slow start, congestion avoidance, fast retransmit, fast recovery, and CUBIC vs BBR.",
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--gen", type=int, default=512)
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--tasks", nargs="+", default=["write", "edit", "prose"])
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    T = tasks()
    out = []
    for temp in a.temps:
        for name in a.tasks:
            res = post(a.url + "/v1/chat/completions", {
                "messages": [{"role": "user", "content": f"[{time.time()}] " + T[name]}],
                "max_tokens": a.gen, "temperature": temp, "top_p": 0.95, "top_k": 20, "seed": 42,
                "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False},
                "cache_prompt": False})
            t = res["timings"]
            dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
            row = {"label": a.label, "task": name, "temp": temp, "prompt_n": t["prompt_n"],
                   "pp_tps": round(t["prompt_per_second"], 1), "gen": t["predicted_n"],
                   "tg_tps": round(t["predicted_per_second"], 1),
                   "draft_n": dn, "accepted": da, "accept_rate": round(da / dn, 3) if dn else None}
            out.append(row)
            print(json.dumps(row), flush=True)
    print(json.dumps({"label": a.label, "mean_tg_tps": round(statistics.mean(r["tg_tps"] for r in out), 1)}), flush=True)

if __name__ == "__main__":
    main()
