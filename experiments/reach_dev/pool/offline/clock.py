"""Commit-time replay on the Det path: the head law at step t is known exactly for every t up to Det's own commit.
Independent draws, token law untouched; only the time of committing position 0 changes. Exploratory."""
exec(open('ceiling2.py').read().split("cells=[]")[0])
from scipy.stats import norm
lab=lambda q,t: Y2.get((q,t),0.)
Y2={k:v[0]/v[1] for k,v in table.items() if v[1]>0}
rng=np.random.default_rng(5); K=8; host=sys.argv[1] if len(sys.argv)>1 else 'det'
# P[q][t] = vector over heads of mean sampling probability at step t along the host path (draws still masked)
stat={}
for q in qs:
    toks={}; L=[]
    for s in seeds:
        z=np.load(logs[(s,q,host)][1])
        for d in range(8): L.append((z,d,int(np.nonzero(z['masked'][:,d])[0].max())))
    P=np.zeros((32,3000)); n=np.zeros(32)
    for z,d,c in L:
        for t in range(c+1):
            n[t]+=1
            for i,p in zip(z['ids'][t,d].tolist(),z['sample'][t,d].astype(float).tolist()):
                if p>0: P[t,toks.setdefault(i,len(toks))]+=p
    ok=n>=16*.9; P=P[:,:len(toks)]; P[ok]/=P[ok].sum(1,keepdims=True); stat[q]=(P,ok,np.array([lab(q,t) for t in toks]))
last=min(int(np.nonzero(stat[q][1])[0].max()) for q in qs); T0=list(range(0,last+1)); print(host,'common steps 0..',last)
def ev(ps,y):  # ps: K x heads (law of each draw)
    return (ps@y).mean()*100, (y*(1-np.prod(1-ps,axis=0))).sum()   # heads with y in (0,1) counted by expected correctness (approx.)
acc=np.zeros((50,len(T0))); grp=np.zeros((50,len(T0)))
for a,q in enumerate(qs):
    P,ok,y=stat[q]
    for t in T0: acc[a,t],grp[a,t]=ev(np.repeat(P[t][None],K,0),y)
print('fixed step: '+' '.join(f'{t}:{acc[:,t].mean():.1f}/{grp[:,t].mean():.2f}' for t in T0 if t%2==0 or t==last))
def boot(d): ix=rng.integers(0,50,(4000,50)); return np.percentile(d[ix].mean(1),[2.5,97.5])
def compare(name,w):  # w: distribution over steps
    w=np.array(w,float); w/=w.sum(); r=[]
    c=np.cumsum(w); 
    for a,q in enumerate(qs):
        P,ok,y=stat[q]; mix=w@P[:len(w)]
        strat=[np.maximum(0,np.minimum(c,(k+1)/K)-np.maximum(c-w,k/K))*K@P[:len(w)] for k in range(K)]
        r.append((w@acc[a,:len(w)], w@grp[a,:len(w)], ev(np.repeat(mix[None],K,0),y)[1], ev(np.array(strat),y)[1]))
    r=np.array(r); d=r[:,2]-r[:,1]; e=r[:,3]-r[:,2]
    print(f'{name:26s} acc {r[:,0].mean():.1f} | chord {r[:,1].mean():.2f} random clock {r[:,2].mean():.2f} (gain {d.mean():+.3f} [{boot(d)[0]:+.3f},{boot(d)[1]:+.3f}]) stratified clock {r[:,3].mean():.2f} (gain {e.mean():+.3f} [{boot(e)[0]:+.3f},{boot(e)[1]:+.3f}])')
n=len(T0)
compare('uniform all steps',np.ones(n)); compare('uniform 2..last',[t>=2 for t in T0]); compare('uniform 8..last',[t>=8 for t in T0])
compare('two points 4,last',[t in(4,last) for t in T0]); compare('two points 8,last',[t in(8,last) for t in T0]); compare('geometric .05 from 2',[0 if t<2 else .95**(t-2)*(.05 if t<last else 1) for t in T0])
np.savez(f'clock_{host}.npz',acc=acc,grp=grp)
