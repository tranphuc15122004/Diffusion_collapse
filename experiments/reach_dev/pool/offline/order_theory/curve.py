exec(open('heads.py').read().split("print('questions'")[0])
rng=np.random.default_rng(0); bi=rng.integers(0,len(qs),(4000,len(qs)))
def at(a,t):   # mean sampling law of the head if every draw of arm a opened it at step t (history = arm a, head still masked)
    out=[]
    for q in qs:
        D=collections.defaultdict(float)
        for s in seeds:
            z=Z[(s,q,a)]
            for d in range(8): add(D,z['ids'][min(t,com(z,d)),d],z['sample'][min(t,com(z,d)),d],1.)
        n=sum(D.values()); out.append({k:v/n for k,v in D.items()})
    return out
ev=lambda L:np.array([score(q,D) for q,D in zip(qs,L)])
for a in ('det','tlc10'):
    C={t:at(a,t) for t in range(0,32)}; E={t:ev(C[t]) for t in C}
    print(a,'history; open head at step t: Acc / groups'); print('  '.join(f'{t}:{E[t][:,0].mean():.1f}/{E[t][:,1].mean():.2f}' for t in (0,1,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,31)))
    U=[{k:np.mean([C[t][i].get(k,0) for t in C]) for k in {k for t in C for k in C[t][i]}} for i in range(len(qs))]; u=ev(U); ch=np.mean([E[t] for t in C],axis=0)
    g=(u-ch)[:,1]; print(f'  uniform random opening step per draw: Acc {u[:,0].mean():.1f} groups {u[:,1].mean():.3f}; mean of components {ch[:,1].mean():.3f}; gap {g.mean():+.3f} {np.percentile(g[bi].mean(1),[2.5,97.5]).round(3)}')
    for ref in ('lfstart2','tlc10','det'):
        r=np.array([score(q,law[(q,ref)]) for q in qs]); d=u-r; print(f'  vs {ref}: dAcc {d[:,0].mean():+.1f} {np.percentile(d[bi].mean(1)[:,0],[2.5,97.5]).round(1)} dGroups {d[:,1].mean():+.3f} {np.percentile(d[bi].mean(1)[:,1],[2.5,97.5]).round(3)}')
