#!/usr/bin/env python3
"""Tabulate bench_spec.py results: python3 scripts/summarize_spec.py bench/spec2"""
import json, glob, sys
d0 = sys.argv[1] if len(sys.argv) > 1 else "bench/spec"
cols = [(t, T) for T in (0.0, 1.0) for t in ("write", "edit", "prose")]
print(f"{'config':22} " + " ".join(f"{t[:5]}@{T:.0f}".rjust(8) for t, T in cols) + "     mean  acc%  pp(edit)")
for f in sorted(glob.glob(f"{d0}/*.jsonl")):
    rows = [json.loads(l) for l in open(f) if '"task"' in l]
    if not rows: print(f, "FAILED"); continue
    d = {(r["task"], r["temp"]): r for r in rows}
    acc = [r["accept_rate"] for r in rows if r["accept_rate"] is not None]
    mean = sum(r["tg_tps"] for r in rows) / len(rows)
    pp = [r["pp_tps"] for r in rows if r["task"] == "edit"]
    print(f"{rows[0]['label']:22} " + " ".join(f"{d[c]['tg_tps']:8.1f}" if c in d else " " * 8 for c in cols)
          + f"  {mean:7.1f}  " + (f"{100*sum(acc)/len(acc):4.0f}" if acc else "   -") + f"  {sum(pp)/len(pp):7.0f}")
