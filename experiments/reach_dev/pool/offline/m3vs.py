import json,glob,collections
from math import comb
import numpy as np
D=collections.defaultdict(dict); src=collections.defaultdict(set)
for f in glob.glob('experiments/reach_dev/colab_runs/**/cells/*.json',recursive=True):
    r=json.load(open(f)); 
    if 'groups' not in r or 'arm' not in r: continue
    D[r['arm']].setdefault((r['seed'],r['id']),r); src[r['arm']].add(f.split('colab_runs/')[1].split('/cells')[0])
m=D['m3']; seeds=sorted({s for s,_ in m}); print('m3 cells',len(m),'seeds',seeds, src['m3'])
hit=lambda g:sum(x is not None for x in g)
def eh(g,k):
    h=[x for x in g if x is not None];H=len(h); return 0. if k==0 else sum(1-comb(H-h.count(v),k)/comb(H,k) for v in set(h))
rng=np.random.default_rng(42)
for a in D:
    ks=sorted(set(D[a])&set(m))
    if len(ks)<len(m)*.95: continue
    q=collections.defaultdict(list)
    for k in ks:
        x,y=D[a][k]['groups'],m[k]['groups']; n=min(hit(x),hit(y)); G=m[k]['gold_count']; u=lambda g:len({v for v in g if v is not None})
        q[k[1]].append((hit(x)/8*100-hit(y)/8*100,(u(x)-u(y))/G*100,u(x)-u(y),eh(x,n)-eh(y,n),hit(x)/8*100,u(x)))
    A=np.array([np.mean(v,0) for v in q.values()]); ix=rng.integers(0,len(A),(5000,len(A))); lo,hi=np.percentile(A[ix].mean(1),[2.5,97.5],axis=0); M=A.mean(0)
    print(f'{a:22s} acc {M[4]:.1f} grp {M[5]:.2f} | minus m3: acc {M[0]:+.1f} [{lo[0]:+.1f},{hi[0]:+.1f}] recall {M[1]:+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}] EH {M[3]:+.2f} [{lo[3]:+.2f},{hi[3]:+.2f}]')
