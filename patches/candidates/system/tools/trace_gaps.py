import sys
ev=[]
for l in open(sys.argv[1]):
    p=l.split(); ev.append((p[0],int(p[1]),int(p[2]),int(p[3]),int(p[4])))
ev.sort(key=lambda e:e[1])
acc=[i for i,e in enumerate(ev) if e[0]=='srv_accept']
k=int(sys.argv[2]) if len(sys.argv)>2 else 100
w0=ev[acc[k]][1]; w1=ev[acc[k+1]][1]
G=sorted([(e[1],e[2],e[0]) for e in ev if e[0].startswith('gpu') and e[2]>w0-50_000_000 and e[1]<w1])
ce=None; tot=0
cpu=[e for e in ev if not e[0].startswith('gpu') and e[0] not in('split_start','mtl_chunk_commit','set_input_i')]
for a,b,n in G:
    if ce is not None and a-ce>5000 and a>w0:
        # events starting in the gap
        inside=[f"{e[0]}({(e[1]-ce)/1e3:.0f}+{(e[2]-e[1])/1e3:.0f})" for e in cpu if ce-1000<=e[1]<a]
        print(f"gap {(ce-w0)/1e3:8.1f} .. {(a-w0)/1e3:8.1f} = {(a-ce)/1e3:6.1f} us before {n}: {' '.join(inside)[:300]}")
        tot+=a-ce
    ce=b if ce is None else max(ce,b)
print('step', (w1-w0)/1e3, 'us, idle', tot/1e3)
