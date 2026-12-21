#!/usr/bin/env python3
"""Per-token weight bytes read during decode (dense + top-k active experts) for a GGUF."""
import sys, collections, re
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
n_exp, used = 256, 8
dense = exp = 0; agg = collections.defaultdict(int)
for t in r.tensors:
    b = int(t.n_bytes); name = t.name
    if name.startswith(('per_layer_token_embd', 'token_embd')) or 'nextn' in name: continue
    key = re.sub(r'blk\.\d+\.', 'blk.N.', name) + f' [{t.tensor_type.name}]'
    if '_exps' in name: exp += b*used/n_exp; agg[key + ' (8/256)'] += b*used/n_exp
    else: dense += b; agg[key] += b
tot = dense + exp
print(f"bytes/token: dense {dense/1e9:.3f} GB + active experts {exp/1e9:.3f} GB = {tot/1e9:.3f} GB")
print(f"floor @273 GB/s: {tot/273e9*1e3:.2f} ms; @85% eff: {tot/(0.85*273e9)*1e3:.2f} ms")
for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:16]:
    print(f"  {k:58} {v/1e6:8.1f} MB {v/273e9*1e6:7.0f} us")
