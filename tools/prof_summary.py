#!/usr/bin/env python3
"""Aggregate GGML_METAL_PROFILE=1 output (last decode graph). Usage: prof_summary.py LOG [N_TOP]"""
import sys, re, collections
lines = open(sys.argv[1]).read().splitlines()
top = int(sys.argv[2]) if len(sys.argv) > 2 else 40
# take the last complete graph
ends = [i for i, l in enumerate(lines) if l.startswith("PROFGRAPH end")]
begin = max(i for i, l in enumerate(lines[:ends[-1]]) if l.startswith("PROFGRAPH begin"))
rows = []
for l in lines[begin + 1:ends[-1]]:
    if not l.startswith("PROF "): continue
    f = l.split(); i0, nf, op = f[1], f[2], f[3]; us, ne, t = f[-1], f[-2], f[-3]; name = "_".join(f[4:-3])
    base = re.sub(r"-\d+$", "", name)
    rows.append((int(i0), int(nf), op, base, t, ne, float(us)))
tot = sum(r[-1] for r in rows)
print(f"groups(dispatch units)={len(rows)}  nodes={sum(r[1] for r in rows)}  gpu_sum={tot/1000:.2f} ms  mean/group={tot/len(rows):.1f} us")
print(f"groups < 10us: {sum(1 for r in rows if r[-1] < 10)}   min group us={min(r[-1] for r in rows):.1f}")
agg = collections.defaultdict(lambda: [0, 0.0, 0])
for i0, nf, op, base, t, ne, us in rows:
    k = (op, base, t)
    agg[k][0] += 1; agg[k][1] += us; agg[k][2] += nf
print(f"\n{'op':16} {'tensor':34} {'src0':8} {'count':>6} {'nodes':>6} {'total ms':>9} {'%':>5} {'us/each':>8}")
for k, (c, us, nf) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:top]:
    print(f"{k[0]:16} {k[1][:34]:34} {k[2]:8} {c:6d} {nf:6d} {us/1000:9.2f} {100*us/tot:5.1f} {us/c:8.1f}")
