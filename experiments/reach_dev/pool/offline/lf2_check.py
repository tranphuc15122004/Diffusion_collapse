"""LFstart2 and HeadStrat against Det, TLC, EGI on development data only (test_unseen not read)."""
import gzip,json,glob,collections,numpy as np
from math import comb
import os; os.chdir(os.path.dirname(os.path.abspath(__file__))); B='../../headstrat/'
D={}
size={}
for f in glob.glob(B+'cells/*.json')+glob.glob(B+'headlog/**/*.json',recursive=True):
    n=f.split('/')[-1][:-5].split('_'); r=json.load(open(f))
    if 'groups' not in r: continue
    D['fewshot',n[0],{'lf_iid':'lfstart2'}.get('_'.join(n[3:]),'_'.join(n[3:])),r['id']]=r['groups']; size[r['id']]=r.get('n_groups') or r.get('total') 
for l in gzip.open('chat_dev.gz','rt'):
    a,s,q,g,n=json.loads(l); D['chat30',str(s),a,q]=g; size[q]=n
print({k:sum(1 for x in D if x[0]==k) for k in {x[0] for x in D}}, 'questions without size', sum(v is None for v in size.values()))
def eh(g,m):
    g=[x for x in g if x is not None]; n=len(g); return sum(1-(comb(n-v,m)/comb(n,m) if n-v>=m else 0) for v in collections.Counter(g).values()) if m else 0.
rng=np.random.default_rng(0)
def cmp(w,a,b):
    S=sorted({k[1] for k in D if k[0]==w and k[2]==a}&{k[1] for k in D if k[0]==w and k[2]==b})
    if not S: return
    Q=sorted({k[3] for k in D if k[0]==w and k[1]==S[0]}); E,A,G=[],[],[]
    for q in Q:
        e,ac,gr=[],[],[]
        for s in S:
            x,y=D[w,s,a,q],D[w,s,b,q]; h=[sum(t is not None for t in z) for z in (x,y)]; m=min(h)
            e.append(eh(x,m)-eh(y,m)); ac.append((h[0]-h[1])/8*100); gr.append(len(set(x)-{None})-len(set(y)-{None}))
        E.append(np.mean(e));A.append(np.mean(ac));G.append(np.mean(gr))
    I=rng.integers(0,len(Q),(20000,len(Q))); f=lambda v:(lambda v:'%+.2f [%+.2f, %+.2f]'%(v.mean(),*np.percentile(v[I].mean(1),[2.5,97.5])))(np.array(v))
    print(f'{w:8s} {a:9s}- {b:10s} {len(S)} seeds {len(Q)} q | acc {f(A)} | groups {f(G)} | equal-hit {f(E)}')
for w,bs in (('fewshot',('det','tlc10','egi','prefix17')),('chat30',('det','tlc_off32','egi_paper'))):
    for b in bs: cmp(w,'lfstart2',b)
for b in ('lfstart2','det','tlc10','egi'): cmp('fewshot','lf_strat',b)
