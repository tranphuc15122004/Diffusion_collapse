"""Is survival near the wall a correctness signal (a genuine second look)? Within-question AUC on heads with far mass >= 1%."""
import pickle,collections,numpy as np
laws,L,Y=pickle.load(open('walllaw.pkl','rb')); rng=np.random.default_rng(3); rows=[]
for q,b in laws.items():
    f=b[6]; m=max(f,key=f.get)
    for t,p in f.items():
        if p<.01 or (q,t) not in Y: continue
        g=lambda d:np.log(b[d].get(t,0)+1e-3)
        rows.append(dict(q=q,y=Y[q,t]>=.5,mode=t==m,len=L.get((q,t),1),far=np.log(p),d2=g(2),d3=g(3),d4=g(4),s2=g(2)-g(6),s3=g(3)-g(6),s4=g(4)-g(6),short=-L.get((q,t),1)))
def rep(n,sub):
    print(n,len(sub),'correct %.2f'%np.mean([r['y'] for r in sub]))
    for f in ('far','d2','d3','d4','s2','s3','s4','short'):
        by=collections.defaultdict(list)
        for r in sub: by[r['q']].append(r)
        a=[(sum((x[f]>z[f])+.5*(x[f]==z[f]) for x in l for z in l if x['y'] and not z['y']),sum(x['y'] for x in l)*sum(not x['y'] for x in l)) for l in by.values()]; a=np.array([x for x in a if x[1]]); v=a[:,0]/a[:,1]; b=np.percentile(v[rng.integers(0,len(v),(3000,len(v)))].mean(1),[2.5,97.5])
        print(f'   {f:6s} {v.mean():.3f} [{b[0]:.3f},{b[1]:.3f}] pooled {a[:,0].sum()/a[:,1].sum():.3f} q={len(v)}')
rep('all',rows); rep('non-modal',[r for r in rows if not r['mode']]); rep('non-modal, length>=2',[r for r in rows if not r['mode'] and r['len']>=2])
