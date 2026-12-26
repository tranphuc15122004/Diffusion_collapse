"""Read-out of PREREG_M3PLUS.md. Input: slim jsonl. Order is the 1-based commit step."""
import json, sys, collections, numpy as np
rows=[json.loads(l) for f in sys.argv[2:] for l in open(f)]; ref=sys.argv[1]; rng=np.random.default_rng(0)
seeds=sorted({r['seed'] for r in rows}); arms=[a for a in ('m3','m3_left','m3_floor','m3_both','m3_guard','m3_v','m3b_s','m3b_v','lf_hnr','lfstart2','tlc10','det') if any(r['arm']==a for r in rows)]
D={(r['arm'],r['seed'],r['id']):r for r in rows}; Q=sorted({r['id'] for r in rows}); assert len(D)==len(rows)==len(arms)*len(seeds)*len(Q),(len(D),len(rows),len(arms),len(seeds),len(Q))
def m(r):
    g=[x for x in r['groups'] if x is not None]; n=len(set(g)); return [len(g)/8*100, n/r['gold_count']*100, n, len(g)]
M={a:np.array([[m(D[a,s,q]) for s in seeds] for q in Q],float) for a in arms}  # q, seed, metric
def eh(r,k):  # expected groups among k random hits
    from math import comb
    g=[x for x in r['groups'] if x is not None]; n=len(g); c=collections.Counter(g); return sum(1-(comb(n-v,k)/comb(n,k) if n-v>=k else 0) for v in c.values()) if k else 0.
def boot(v): b=v[rng.integers(0,len(v),(5000,len(v)))].mean(1); return np.percentile(b,[2.5,97.5])
f=lambda v:(lambda b:f'{v.mean():+.2f} [{b[0]:+.2f},{b[1]:+.2f}]{"*" if b[0]>0 or b[1]<0 else " "}')(boot(v))
print(len(Q),'questions, seeds',seeds,'reference',ref); print(f'{"arm":9s} acc  recall groups | minus {ref}: accuracy | recall | groups | equal-hit | seconds')
for a in arms:
    x=M[a].mean((0,1)); d=(M[a]-M[ref]).mean(1); e=np.array([np.mean([(lambda k:eh(D[a,s,q],k)-eh(D[ref,s,q],k))(int(min(M[a][i,j,3],M[ref][i,j,3]))) for j,s in enumerate(seeds)]) for i,q in enumerate(Q)])
    print(f'{a:9s} {x[0]:.1f} {x[1]:.2f} {x[2]:.2f}', '' if a==ref else f'| {f(d[:,0])} | {f(d[:,1])} | {f(d[:,2])} | {f(e)}', f"| {np.median([D[a,s,q]['seconds'] for s in seeds for q in Q]):.1f}")
    if len(seeds)>1 and a!=ref: print('          per seed:',' '.join(f'{s}: acc {(M[a]-M[ref])[:,j,0].mean():+.1f} rec {(M[a]-M[ref])[:,j,1].mean():+.2f}' for j,s in enumerate(seeds)))
print('\nstop distance when the first token is written (share of draws / accuracy)')
for a in arms:
    c=collections.defaultdict(list)
    for s in seeds:
        for q in Q:
            r=D[a,s,q]
            for o,st,g in zip(r['order'],r['stop'],r['groups']):
                t=o[0]; S=set(st); w=[p for p in S if p>0 and o[p]<t]; con=any(o[p]<t for p in range(1,64) if p not in S); b=min(w) if w else 64
                c['content first' if con else '1' if b==1 else '2' if b==2 else '3' if b==3 else '4-5' if b<=5 else '>=6'].append(g is not None)
    n=sum(map(len,c.values())); print(f'{a:9s}',' '.join(f'{k}: {len(c[k])/n:.2f}/{np.mean(c[k])*100 if c[k] else float("nan"):.0f}' for k in ('1','2','3','4-5','>=6','content first')))
