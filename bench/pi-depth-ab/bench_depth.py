#!/usr/bin/env python3
"""Deterministic real-text decode benchmark at realistic pi context depths (~4.5K and ~9K tokens)."""
import argparse, hashlib, json, urllib.request

def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

def build_context(target_chars):
    # Realistic coding/project context (AGENTS.md + README.md + PERF-NOTES.md repeated cleanly)
    parts = []
    for p in ("AGENTS.md", "README.md", "docs/PERF-NOTES.md", "patches/README.md"):
        try:
            parts.append(f"=== {p} ===\n" + open(p).read())
        except Exception:
            pass
    blob = "\n\n".join(parts)
    while len(blob) < target_chars:
        blob += "\n\n" + parts[0]
    return blob[:target_chars]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--label", default="")
    ap.add_argument("--gen", type=int, default=512)
    a = ap.parse_args()

    # ~4.5K tokens (~14,500 chars) and ~9K tokens (~29,000 chars)
    cases = [
        ("d4.5k_t0", 14500, 0.0),
        ("d4.5k_t1", 14500, 1.0),
        ("d9.0k_t0", 29000, 0.0),
    ]
    hashes = {}
    tgs = []
    for name, nchars, temp in cases:
        ctx = build_context(nchars)
        prompt = (
            "Given the project documentation above, explain how speculative decoding, "
            "the KV cache, and the Metal backend interact during a multi-turn coding session, "
            "and list the main performance bottlenecks at 4K-16K context depth."
        )
        res = post(a.url + "/v1/chat/completions", {
            "messages": [
                {"role": "system", "content": ctx},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": a.gen,
            "temperature": temp,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 42,
            "reasoning_effort": "high",
            "cache_prompt": False,
        })
        t = res["timings"]
        msg = res["choices"][0]["message"]
        txt = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
        h = hashlib.sha256(txt.encode()).hexdigest()[:12]
        if temp == 0.0:
            hashes[name] = h
        dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
        row = {
            "label": a.label, "case": name, "temp": temp,
            "prompt_n": t["prompt_n"], "pp_tps": round(t["prompt_per_second"], 1),
            "gen": t["predicted_n"], "tg_tps": round(t["predicted_per_second"], 1),
            "draft_n": dn, "accepted": da, "accept_rate": round(da / dn, 3) if dn else None,
            "sha": h,
        }
        tgs.append(row["tg_tps"])
        print(json.dumps(row), flush=True)
    print(json.dumps({
        "label": a.label,
        "mean_tg_tps": round(sum(tgs) / len(tgs), 2),
        "hashes": hashes,
    }), flush=True)

if __name__ == "__main__":
    main()
