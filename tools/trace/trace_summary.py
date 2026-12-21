import sys, collections
f=sys.argv[1]
ev=[]
for l in open(f):
    p=l.split()
    if len(p)!=5: continue
    ev.append((p[0],int(p[1]),int(p[2]),int(p[3]),int(p[4])))
ev.sort(key=lambda e:e[1])
# requests: windows of srv_update activity separated by >1s gaps, with srv_accept inside
acc=[e for e in ev if e[0]=='srv_accept']
wins=[]; cur=None
for e in acc:
    if cur and e[1]-cur[1] < 1e9: cur[1]=e[2]
    else:
        cur=[e[1],e[2]]; wins.append(cur)
for wi,(w0,w1) in enumerate(wins):
    E=[e for e in ev if e[1]>=w0 and e[2]<=w1]
    wall=(w1-w0)/1e6
    print(f"== request {wi}: gen window {wall:.1f} ms, spec steps {sum(1 for e in E if e[0]=='srv_accept')}")
    st=collections.defaultdict(lambda:[0,0.0])
    for e in E:
        if e[0] in ('gpu','gpu_rd','gpu_set','mtl_chunk_commit'): continue
        k=(e[0],e[3]) if e[0] in ('build','alloc','set_inputs','compute','reuse','decode','sync') else (e[0],)
        st[k][0]+=1; st[k][1]+=(e[2]-e[1])/1e6
    for k in sorted(st): print(f"  {str(k):28s} n={st[k][0]:5d} total={st[k][1]:8.1f} ms  avg={st[k][1]/st[k][0]*1000:7.1f} us")
    # gpu busy union
    G=sorted([(e[1],e[2]) for e in E if e[0].startswith('gpu')])
    busy=0; idle=[]; ce=w0
    for a,b in G:
        if a>ce: idle.append((ce,a))
        if b>ce: busy+=b-max(a,ce); ce=b
    if w1>ce: idle.append((ce,w1))
    print(f"  GPU busy {busy/1e6:.1f} ms ({100*busy/(w1-w0):.1f}%), idle {(w1-w0-busy)/1e6:.1f} ms in {len(idle)} gaps")
    # attribute idle time to the innermost CPU span active (priority list)
    prio=['build','alloc','set_inputs','compute','sync','srv_accept','yield_pre','yield_post','srv_draft','srv_spec_process','srv_tgt_decode','decode','yield_work','srv_update']
    spans={k:sorted([(e[1],e[2],e[3]) for e in E if e[0]==k]) for k in prio}
    attr=collections.defaultdict(float)
    import bisect
    # sample idle time at 5us resolution
    step=5000
    for a,b in idle:
        t=a
        while t<b:
            lab='other'
            for k in prio:
                L=spans[k]
                i=bisect.bisect_right(L,(t,1<<62,0))-1
                # check few previous spans
                hit=None
                for j in range(i,max(i-3,-1),-1):
                    if L[j][0]<=t<L[j][1]: hit=L[j];break
                if hit:
                    lab=k+(f"[ctx{hit[2]}]" if k in('build','alloc','set_inputs','compute','sync','decode') else '')
                    break
            attr[lab]+=min(step,b-t)
            t+=step
    for k,v in sorted(attr.items(), key=lambda x:-x[1]): print(f"    idle during {k:24s} {v/1e6:8.1f} ms  ({1e3*v/1e6/max(1,sum(1 for e in E if e[0]=='srv_accept')):.0f} us/step)")
