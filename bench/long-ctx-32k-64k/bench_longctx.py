#!/usr/bin/env python3
"""Long-context (32K / 64K) decode, prefill, and needle-recall benchmark on diverse repo files."""
import argparse, glob, hashlib, json, urllib.request

NEEDLES = [
    ("NEEDLE_ALPHA", "cobalt-7319"),
    ("NEEDLE_BETA",  "amber-4821"),
    ("NEEDLE_GAMMA", "quartz-9054"),
]

def post(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

def build_diverse_context(target_chars):
    files = (
        ["README.md", "AGENTS.md", "patches/README.md"]
        + sorted(glob.glob("docs/*.md"))
        + sorted(glob.glob("scripts/*"))
        + sorted(glob.glob("tools/**/*.py", recursive=True))
        + sorted(glob.glob("patches/series/*.patch"))
    )
    parts = []
    cur = 0
    for f in files:
        if cur >= target_chars:
            break
        try:
            txt = open(f, errors="ignore").read()
        except Exception:
            continue
        chunk = f"\n\n===== FILE: {f} =====\n" + txt
        parts.append(chunk)
        cur += len(chunk)
    blob = "".join(parts)[:target_chars]
    # Insert 3 unique needles at 10%, 50%, 90% depth
    positions = [int(len(blob) * 0.10), int(len(blob) * 0.50), int(len(blob) * 0.90)]
    out = []
    prev = 0
    for pos, (k, v) in zip(positions, NEEDLES):
        out.append(blob[prev:pos])
        out.append(f"\n[CONFIG_TOKEN {k}={v}]\n")
        prev = pos
    out.append(blob[prev:])
    return "".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--label", default="")
    ap.add_argument("--depths", default="32k", help="comma-separated: 32k,64k")
    ap.add_argument("--gen", type=int, default=512)
    a = ap.parse_args()

    depth_chars = {
        "32k": 100000,
        "64k": 205000,
    }

    for d in [x.strip() for x in a.depths.split(",") if x.strip()]:
        ctx = build_diverse_context(depth_chars[d])
        prompts = [
            (
                f"{d}_t0", 0.0, False,
                "First, list the exact values of NEEDLE_ALPHA, NEEDLE_BETA, and NEEDLE_GAMMA "
                "from the CONFIG_TOKEN markers in the files above. Then concisely summarize "
                "the key Metal kernel and speculative decoding optimizations documented above."
            ),
            (
                f"{d}_t1", 1.0, True,
                "Give a thoughtful engineering analysis of the trade-offs between fused Metal "
                "kernels, register pressure, sparse attention (QSA), and speculative decoding "
                "draft length based on the files above."
            ),
        ]
        for case, temp, reuse, user_msg in prompts:
            res = post(a.url + "/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": ctx},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": a.gen,
                "temperature": temp,
                "top_p": 0.95,
                "top_k": 20,
                "seed": 42,
                "reasoning_effort": "high",
                "cache_prompt": True if reuse else False,
            })
            t = res["timings"]
            msg = res["choices"][0]["message"]
            txt = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
            h = hashlib.sha256(txt.encode()).hexdigest()[:12]
            dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
            found = [v for _, v in NEEDLES if v in txt] if temp == 0.0 else None
            row = {
                "label": a.label,
                "case": case,
                "temp": temp,
                "prompt_n": t["prompt_n"],
                "cache_n": t.get("cache_n", 0),
                "pp_tps": round(t["prompt_per_second"], 1),
                "gen": t["predicted_n"],
                "tg_tps": round(t["predicted_per_second"], 1),
                "draft_n": dn,
                "accepted": da,
                "accept_rate": round(da / dn, 3) if dn else None,
                "needles": f"{len(found)}/3" if found is not None else None,
                "sha": h,
            }
            print(json.dumps(row), flush=True)

if __name__ == "__main__":
    main()
