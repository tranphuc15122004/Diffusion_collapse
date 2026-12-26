"""What does the wall remove? Head law at wall distance d versus far (>=6), by typical answer length and by correctness. Laws pooled over tlc10+lfstart2+det."""
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
import pickle
STOP={126081,126348}; rng=np.random.default_rng(7)
Y={k:v[0]/v[1] for k,v in table.items() if v[1]>0}
# answer length per head, measured only on draws whose head was committed with the wall far away (egi/lfstart2/tlc10/prefix17)
ln=collections.defaultdict(list)
for (s,q,a),(r,f) in logs.items():
    for ids,o in zip(r['ids'],r['order']):
        st=np.array(o); stop=np.array([i in STOP for i in ids]); w=[p for p in range(1,64) if stop[p] and st[p]<st[0]]
        if (min(w) if w else 64)>=6: ln[q,ids[0]].append(int(np.argmax(stop)) if stop.any() else 64)
L={k:float(np.median(v)) for k,v in ln.items()}
law=collections.defaultdict(lambda:collections.defaultdict(list))
for arm in ('det','tlc10','lfstart2'):
    for q in qs:
        for s in seeds:
            r,f=logs[(s,q,arm)]; z=np.load(f); S,I,M=z['sample'],z['ids'],z['masked']
            for d in range(8):
                st=np.array(r['order'][d]); stop=np.array([i in STOP for i in r['ids'][d]]); c=st[0]-1; seen=set()
                for t in range(c,-1,-1):
                    vis=st<=t; vis[0]=False
                    if (vis&~stop).any(): continue
                    w=np.nonzero(vis&stop)[0]; b=int(w.min()) if len(w) else 64; b=b if b<=3 else (4 if b<=5 else 6)
                    if b in seen: continue
                    seen.add(b); p=S[t,d].astype(float); k=p>0; law[q][b].append(dict(zip(I[t,d][k].tolist(),(p[k]/p[k].sum()).tolist())))
def mean(q,b):
    o=collections.Counter()
    for l in law[q][b]:
        for k,v in l.items(): o[k]+=v/len(law[q][b])
    return o
K=8
use=[q for q in qs if all(law[q][b] for b in (2,3,4,6))]; print('questions with laws at 2,3,4-5,>=6:',len(use))
def ev(o,q): 
    y=np.array([Y.get((q,t),0) for t in o]); p=np.array(list(o.values())); return (p*y).sum()*100,(y*(1-(1-p)**K)).sum(), p.max()
print('mass by typical length (1,2,3,4+ tokens) and quality of the head law at each distance')
for b in (6,4,3,2,1):
    Q=[q for q in use if law[q][b]]; R=[]; m=np.zeros(4)
    for q in Q:
        o=mean(q,b); R.append(ev(o,q))
        for t,p in o.items():
            if (q,t) in L: m[min(int(max(L[q,t],1)),4)-1]+=p
    print(f'  d={b if b<6 else ">=6"}: q={len(Q)} acc {np.mean([r[0] for r in R]):.1f} groups@8 {np.mean([r[1] for r in R]):.2f} top mass {np.mean([r[2] for r in R]):.2f} length mass',(m/m.sum()).round(2))
print('survival p(d=2)/p(far) of heads with far mass>=1%, by length and correctness')
G=collections.defaultdict(list)
for q in use:
    f,n=mean(q,6),mean(q,2)
    for t,p in f.items():
        if p>=.01 and (q,t) in L: G[min(int(max(L[q,t],1)),4), Y.get((q,t),0)>=.5].append((p,n.get(t,0)))
for k in sorted(G): a=np.array(G[k]); print(f'  length {k[0]}{"+" if k[0]==4 else ""} {"correct" if k[1] else "wrong  "}: heads {len(a):3d} far mass {a[:,0].sum():5.2f} near mass {a[:,1].sum():5.2f} ratio {a[:,1].sum()/a[:,0].sum():.2f}')
def mixrep(name,bs,w):
    r=[]
    for q in use:
        E=[ev(mean(q,b),q) for b in bs]; o=collections.Counter()
        for b,x in zip(bs,w):
            for t,p in mean(q,b).items(): o[t]+=x*p
        r.append((sum(x*e[0] for x,e in zip(w,E)),sum(x*e[1] for x,e in zip(w,E)),ev(o,q)[1]))
    r=np.array(r); d=r[:,2]-r[:,1]; ix=rng.integers(0,len(r),(3000,len(r))); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5]); print(f'  mix {name}: acc {r[:,0].mean():.1f} chord {r[:,1].mean():.2f} mixture {r[:,2].mean():.2f} gain {d.mean():+.2f} [{lo:+.2f},{hi:+.2f}]')
mixrep('half far, half d=2',(6,2),(.5,.5)); mixrep('d=2,3,far',(2,3,6),(1/3,)*3)
pickle.dump((dict((q,{b:dict(mean(q,b)) for b in law[q]}) for q in qs),L,Y),open('walllaw.pkl','wb'))
