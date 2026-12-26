"""Canvas length as the only source of diversity: draw k reads the head law with the stop wall at its own distance. Labels: few-shot heads."""
import numpy as np, pickle
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
z=np.load('../wall/wall.npz'); names=[str(n) for n in z['names']]; rng=np.random.default_rng(5); Y={k:v[0]/v[1] for k,v in table.items() if v[1]>0}
def law(i,p):
    p=p.astype(float); q=(p/p.sum())**(1/.6); q/=q.sum(); o=np.argsort(-q); c=np.cumsum(q[o]); k=o[:int(np.searchsorted(c,.95))+1]; r=q[k]/q[k].sum(); return dict(zip(i[k].tolist(),r.tolist()))
m='unified_fewshot'; Q=sorted({k.split('|')[1] for k in z.files if k.startswith(m)}); A={q:{n:law(z[f'{m}|{q}|ids'][i],z[f'{m}|{q}|p'][i]) for i,n in enumerate(names)} for q in Q}
def ev(plan):
    out=[]
    for q in Q:
        miss={}; acc=[]
        for n in plan:
            l=A[q][n]; s=sum(p for t,p in l.items() if (q,t) in Y); acc.append(sum(p*Y.get((q,t),0) for t,p in l.items())/max(s,1e-9)*100)
            for t,p in l.items(): miss[t]=miss.get(t,1.)*(1-p)
        out.append((np.mean(acc),sum(Y.get((q,t),0)*(1-v) for t,v in miss.items())))
    return np.array(out)
def show(n,plan,ref=None):
    r=ev(plan); s=f'{n:34s} {r[:,0].mean():.1f} / {r[:,1].mean():.2f}'
    if ref is not None:
        d=r-ref; ix=rng.integers(0,len(d),(4000,len(d))); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5],axis=0); s+=f'   vs no wall: acc {d[:,0].mean():+.1f} [{lo[0]:+.1f},{hi[0]:+.1f}] groups {d[:,1].mean():+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]'
    print(s); return r
base=show('no wall x8',['none']*8)
show('one3 x8',['one3']*8,base); show('nl2 x8',['nl2']*8,base)
show('lengths 2,2,3,3,4,4,none,none',['one2']*2+['one3']*2+['one4']*2+['none']*2,base)
show('lengths 3,3,4,4,6,6,none,none',['one3']*2+['one4']*2+['one6']*2+['none']*2,base)
show('lengths 2,3,4,5,6,8,16,none',['one2','one3','one4','one5','one6','one8','one16','none'],base)
show('one3 x4 + none x4',['one3']*4+['none']*4,base); show('nl2 x4 + none x4',['nl2']*4+['none']*4,base)
