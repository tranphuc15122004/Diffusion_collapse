"""RQ3a from stored runs: does a law-preserving change of order alone change coverage at equal hits? LLaDA, few-shot, 50 dev/val questions."""
import json,glob,gzip,collections,numpy as np
from math import comb
B='experiments/reach_dev/'; D={}
for f in glob.glob(B+'headstrat/cells/*.json')+glob.glob(B+'headstrat/headlog/**/*.json',recursive=True):
    n=f.split('/')[-1][:-5].split('_'); arm='_'.join(n[3:]); r=json.load(open(f))
    if 'groups' not in r: continue
    src='new2' if '/new2/' in f else 'headlog' if '/headlog/' in f else 'cells'
    D[(src,n[0]),{'lf_iid':'lfstart2'}.get(arm,arm),r['id']]=r['groups']
for f in glob.glob(B+'pool/m3plus/*.jsonl.gz'):
    for l in gzip.open(f,'rt'): r=json.loads(l); D[('pool',str(r['seed'])),r['arm'],r['id']]=r['groups']
runs=collections.defaultdict(set); [runs[k[1]].add(k[0]) for k in D]; print({a:sorted(v) for a,v in runs.items()})
def eh(g,m):
    g=[x for x in g if x is not None]; n=len(g); return sum(1-(comb(n-v,m)/comb(n,m) if n-v>=m else 0) for v in collections.Counter(g).values()) if m else 0.
rng=np.random.default_rng(0)
def cmp(a,b):
    R=sorted(runs[a]&runs[b]); 
    if not R: return
    Q=sorted({k[2] for k in D if k[0]==R[0]}); E,A,G=[],[],[]
    for q in Q:
        e=[];ac=[];gr=[]
        for r in R:
            x,y=D[r,a,q],D[r,b,q]; h=[sum(t is not None for t in z) for z in (x,y)]; m=min(h); e.append(eh(x,m)-eh(y,m)); ac.append((h[0]-h[1])/8*100); gr.append(len({t for t in x if t is not None})-len({t for t in y if t is not None}))
        E.append(np.mean(e));A.append(np.mean(ac));G.append(np.mean(gr))
    I=rng.integers(0,len(Q),(20000,len(Q))); f=lambda v:(lambda v:'%+.2f [%+.2f, %+.2f]'%(v.mean(),*np.percentile(v[I].mean(1),[2.5,97.5])))(np.array(v))
    s=rng.choice([-1,1],(100000,len(Q))); e=np.array(E); p=(np.abs((s*e).mean(1))>=abs(e.mean())-1e-12).mean()
    print(f'{a:9s} - {b:6s} {len(R)} runs {len(Q)} q | equal-hit {f(E)} sign-flip p={p:.5f} | groups {f(G)} | accuracy {f(A)}')
for a in ('lfstart2','m3','m3_left','m3_floor','m3_both','m3_guard','tlc10'): cmp(a,'det')
