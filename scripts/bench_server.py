#!/usr/bin/env python3
"""Measure prefill and decode tok/s against a running llama-server via its `timings` field.

Usage: bench_server.py [--url URL] [--ctx-tokens N ...] [--gen N] [--runs R]
Prompt is synthetic code-like text sized to ~N tokens (measured with /tokenize), with a
random prefix per run so the prompt cache never hits.
"""
import argparse, json, random, string, sys, time, urllib.request

def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def make_text(url, n_tokens, seed):
    rnd = random.Random(seed)
    words = ["def", "return", "self", "value", "index", "buffer", "config", "parse", "token", "stream",
             "for", "in", "if", "else", "import", "class", "result", "error", "async", "await"]
    def chunk(k):
        lines = []
        for _ in range(k):
            name = "".join(rnd.choices(string.ascii_lowercase, k=6))
            lines.append(f"    {rnd.choice(words)} {name}_{rnd.randint(0,999)} = {rnd.choice(words)}({name}, {rnd.randint(0,99)})")
        return "\n".join(lines) + "\n"
    text = chunk(200)
    per = len(post(url + "/tokenize", {"content": text})["tokens"]) / 200
    text += chunk(max(0, int(n_tokens / per) - 200))
    return text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--ctx-tokens", type=int, nargs="+", default=[512, 8192, 32768, 98304])
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    rows = []
    for n in a.ctx_tokens:
        for r in range(a.runs):
            body_text = make_text(a.url, n, seed=1000 * n + r + int(time.time()))
            prompt = (f"<|run {r} {time.time()}|>\nHere is a long source file:\n" + body_text +
                      "\nNow write a detailed Python implementation of a red-black tree with insert, delete and search, with comments.")
            res = post(a.url + "/completion", {
                "prompt": prompt, "n_predict": a.gen, "temperature": 0.0, "top_k": 1,
                "cache_prompt": False, "ignore_eos": True})
            t = res["timings"]
            row = {"label": a.label, "ctx": t["prompt_n"], "pp_tps": round(t["prompt_per_second"], 1),
                   "gen": t["predicted_n"], "tg_tps": round(t["predicted_per_second"], 1),
                   "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows

if __name__ == "__main__":
    main()
