import sys, re
sys.path.insert(0,'vendor/llama.cpp/gguf-py')
from gguf import GGUFReader
MAIN='models/Qwen4-35B-A3B-Uncensored-GGUF/Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-00001-of-00002.gguf'
MTP='models/drafts/unsloth/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'
BW=262e9; FL=7.4e12; MiB=2**20
def inv(p, skip_layer=None):
    d={'dense':0,'exp':0,'out':0,'pd':0,'pe':0,'po':0,'expl':{}}
    for t in GGUFReader(p).tensors:
        n=t.name; b=int(t.n_bytes); ne=1
        for x in t.shape: ne*=int(x)
        m=re.match(r'blk\.(\d+)\.',n); L=int(m.group(1)) if m else None
        if L is not None and L==skip_layer: continue
        if n.startswith(('token_embd','per_layer_token_embd')): continue
        if n=='output.weight': d['out']=b; d['po']=ne; d['vocab']=int(t.shape[1]); continue
        if '_exps' in n: d['exp']+=b; d['pe']+=ne; d['expl'][L]=d['expl'].get(L,0)+b; continue
        d['dense']+=b; d['pd']+=ne
    return d
M=inv(MAIN, skip_layer=40); D=inv(MTP)
q1 = M['vocab']*(2048//128)*18          # Q1_0 shadow scan
row_q6 = 2048//256*210; row_q8 = 2048//32*34
def experts(d, B):   # expected bytes of distinct experts touched by B tokens (independent routing)
    return sum(b*(1-(1-8/256)**B) for b in d['expl'].values())
gdn = 30*2*(128*128*32*4)              # f32 state read + write
kv_cell = 2*2*256*2                    # K+V, 2 kv heads, 256 dim, f16
def step(B, depth, kv_per_tok=True):
    w = M['dense'] + experts(M,B) + (q1 + 1024*row_q6 if B==1 else M['out'])
    sel = min(depth, 2048+3)
    kv  = 10*sel*kv_cell*(B if kv_per_tok else 1)
    idx = 10*(depth/4)*128*2 if depth > 2048 else 0     # pooled indexer keys, f16, read once
    return w, gdn, kv, idx
def draft(depth):
    w = D['dense'] + D['exp']*8/256 + q1 + 1024*row_q8
    return w + min(depth,2051)*kv_cell + ((depth/4)*256 if depth>2048 else 0)
act = (M['pd'] + M['pe']*8/256)          # active params / token (target, excl. output head)
print(f"target weights: dense {M['dense']/MiB:.0f} MiB, experts total {M['exp']/MiB:.0f} MiB, output {M['out']/MiB:.0f} MiB")
print(f"active params/token {act/1e9:.2f} B (+ output {M['po']/1e9:.2f} B); draft step bytes @4K {draft(4096)/1e6:.0f} MB")
print(f"GDN state traffic/step {gdn/1e6:.0f} MB; Q1_0 scan {q1/1e6:.1f} MB")
print(f"\nhardware: {BW/1e9:.0f} GB/s, {FL/1e12:.1f} TFLOPS\n")
for depth in (4096, 32768, 100000):
    print(f"== context depth {depth}")
    print(f"{'B':>2} {'weights':>8} {'gdn':>5} {'kv':>5} {'idx':>5} {'total MB':>9} {'mem ms':>7} {'GFLOP':>6} {'cmp ms':>7}")
    for B in (1,2,3,4,5):
        w,g,kv,ix = step(B, depth); tot=w+g+kv+ix
        fl = B*2*(act + (M['po'] if B>1 else 1024*2048 + M['vocab']*2048/16)) + B*10*(min(depth,2051)*16*256*4 + (depth/4)*4*128*2)
        print(f"{B:2d} {w/1e6:8.0f} {g/1e6:5.0f} {kv/1e6:5.0f} {ix/1e6:5.0f} {tot/1e6:9.0f} {1e3*tot/BW:7.2f} {fl/1e9:6.1f} {1e3*fl/FL:7.2f}")
    print(f"   draft step {draft(depth)/1e6:.0f} MB = {1e3*draft(depth)/BW:.2f} ms")

print("\n== speculative decoding bound @32K (iid per-draft acceptance a, best fixed draft length n<=4)")
def best(a, fix=False, depth=32768):
    r=[]
    for n in range(0,5):
        w,g,kv,ix = step(n+1, depth)
        if fix and n>0: w -= M['out'] - (q1 + (n+1)*1024*row_q6)   # shortlist for verify steps too
        t = (w+g+kv+ix)/BW + n*draft(depth)/BW
        r.append(((1-a**(n+1))/(1-a) if a<1 else n+1)/t)
    i=max(range(5), key=lambda k:r[k]); return r[i], i
print(f"{'a':>5} {'bound tok/s':>12} {'n':>2} {'w/ verify shortlist':>20}")
for a in (0.5,0.6,0.7,0.8,0.9,1.0):
    b,n=best(a); bf,nf=best(a,True)
    print(f"{a:5.2f} {b:12.0f} {n:2d} {bf:14.0f} (n={nf})")
pf = 2*act + 10*(2051*16*256*4) + 30*(128*128*4+64*256*2)*32
print(f"\nprefill compute floor: {pf/1e9:.2f} GFLOP/token -> {FL/pf:.0f} tok/s at short context")
for d in (32768, 100000):
    pf2 = pf + 10*(d/2/4)*4*128*2   # average indexer cost over a fill to depth d
    print(f"  avg over a fill to {d}: {FL/pf2:.0f} tok/s")
