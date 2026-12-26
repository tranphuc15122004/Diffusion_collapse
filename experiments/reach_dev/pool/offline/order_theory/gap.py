exec(open('heads.py').read().split("print('questions'")[0])
EOS={126081,126348}; rng=np.random.default_rng(0); bi=rng.integers(0,len(qs),(4000,len(qs)))
R={k:v[0] for k,v in logs.items()}
def ntok(ids): return next((i for i,t in enumerate(ids) if t in EOS),64)
# 1. order freedom and co-committed content tokens
for a in arms:
    n=[];co=[];within=collections.defaultdict(lambda:[[],[]])
    for s in seeds:
        for q in qs:
            r=R[(s,q,a)]
            for d in range(8):
                k=ntok(r['ids'][d]); n.append(k); o=r['order'][d][:k]; c=len(set(o))<len(o); co.append(c)
                if k>1: within[(q,k)][int(c)].append(r['groups'][d] is not None)
    m=[(np.mean(v[1])-np.mean(v[0]),min(len(v[0]),len(v[1]))) for v in within.values() if v[0] and v[1]]
    n=np.array(n); print(f'{a:9s} content length median {np.median(n):.0f} mean {n.mean():.1f} P(len=1) {np.mean(n==1):.2f} P(len>=5) {np.mean(n>=5):.2f} | draws co-committing two content tokens {np.mean(co):.2f}; same question+length acc diff {100*np.average([x for x,_ in m],weights=[w for _,w in m]) if m else float("nan"):+.1f} ({len(m)} cells)')
# 2. head law when the nearest committed stop token first comes within m positions of the head
def lawgap(a,m):
    out=[];st=[]
    for q in qs:
        D=collections.defaultdict(float)
        for s in seeds:
            z=Z[(s,q,a)];r=R[(s,q,a)]
            for d in range(8):
                o=np.array(r['order'][d]);e=np.array([t in EOS for t in r['ids'][d]]);c=com(z,d); near=o[1:m+1][e[1:m+1]] if m else np.array([]); t=min(int(near.min()) if len(near) else c,c) ; st.append(t); add(D,z['ids'][t,d],z['sample'][t,d],1.)
        N=sum(D.values()); out.append({k:v/N for k,v in D.items()})
    return np.array([score(q,D) for q,D in zip(qs,out)]),np.mean(st),np.mean([ent(D) for D in out])
ent=lambda D:-sum(v*np.log(v) for v in D.values() if v>0)
ref={a:np.array([score(q,law[(q,a)]) for q in qs]) for a in arms}
ci=lambda x:np.percentile(x[bi].mean(1),[2.5,97.5])
for a in ('det','prefix17'):
    print(a,'history: open the head as soon as a stop token is committed within m positions')
    for m in (63,48,32,16,12,8,6,5,4,3,2,1,0):
        v,t,h=lawgap(a,m); d=v-ref['det']; l=v-ref['lfstart2']
        print(f'  m={m:2d} step {t:4.1f} H {h:.2f} Acc {v[:,0].mean():.1f} groups {v[:,1].mean():.3f} | vs det {d[:,0].mean():+.1f} {ci(d[:,0]).round(1)} / {d[:,1].mean():+.3f} {ci(d[:,1]).round(2)} | vs lfstart2 {l[:,0].mean():+.1f} {ci(l[:,0]).round(1)} / {l[:,1].mean():+.3f} {ci(l[:,1]).round(2)}')
print('commit order inversions det: order[0]-order[1..4] mean', [round(np.mean([np.array(R[(s,q,"det")]["order"][d])[0]-np.array(R[(s,q,"det")]["order"][d])[j] for s in seeds for q in qs for d in range(8)]),2) for j in (1,2,3,4,8,16)])
