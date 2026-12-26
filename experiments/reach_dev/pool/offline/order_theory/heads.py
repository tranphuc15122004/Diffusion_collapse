# Exploratory, DEV/val head logs only (seeds 1414/1515). A: Jensen gap of independent order mixtures. B: drift of the raw head law caused by earlier commits.
import collections,glob,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parents[3]/'headstrat'
logs={}
for f in glob.glob(str(H/'headlog/*.json')):
    r=json.load(open(f))
    if 'arm' in r: logs[(r['seed'],r['id'],r['arm'])]=(r,f[:-5]+'.npz')
qs=sorted({i for _,i,_ in logs}); seeds=sorted({s for s,_,_ in logs}); arms=('det','prefix17','tlc10','egi','lfstart2')
man=json.load(open(H.parents[2]/'configs/split_manifest.json'))['splits']['coverageqa']; assert not set(qs)&set(man['test_unseen'])
lab=collections.defaultdict(lambda:[0,0])
for d in [H/'cells',H/'headlog']+[Path(p) for p in glob.glob(str(H.parent/'colab_runs/**/cells'),recursive=True)]:
    for f in glob.glob(f'{d}/*.json'):
        r=json.load(open(f))
        if r.get('id') in qs and 'ids' in r and 'groups' in r:
            for ids,g in zip(r['ids'],r['groups']): t=lab[(r['id'],ids[0])]; t[0]+=g is not None; t[1]+=1
y=lambda q,t:(lab[(q,t)][0]/lab[(q,t)][1]) if lab[(q,t)][1] else 0.
Z={k:np.load(v[1]) for k,v in logs.items()}
def com(z,d): return int(np.nonzero(z['masked'][:,d])[0].max())
def add(D,ids,p,w):
    for t,v in zip(ids.tolist(),p.astype(float).tolist()):
        if v>0: D[t]+=w*v
law={}; step={}
for q in qs:
    for a in arms:
        D=collections.defaultdict(float); S=[]
        for s in seeds:
            z=Z[(s,q,a)]
            for d in range(8): c=com(z,d); S.append(c); add(D,z['ids'][c,d],z['sample'][c,d],1/(8*len(seeds)))
        n=sum(D.values()); law[(q,a)]={t:v/n for t,v in D.items()}; step[(q,a)]=np.mean(S)
def score(q,D): 
    c=np.array([v*y(q,t) for t,v in D.items()]); return 100*c.sum(),(1-(1-c)**8).sum()
print('questions',len(qs),'seeds',seeds)
base={a:np.array([score(q,law[(q,a)]) for q in qs]) for a in arms}
for a in arms: print(f'{a:9s} head step {np.mean([step[(q,a)] for q in qs]):.1f}  Acc {base[a][:,0].mean():.1f}  E[groups@8] {base[a][:,1].mean():.3f}')
rng=np.random.default_rng(0)
for i,a in enumerate(arms):
    for b in arms[i+1:]:
        m=np.array([score(q,{t:.5*law[(q,a)].get(t,0)+.5*law[(q,b)].get(t,0) for t in {*law[(q,a)],*law[(q,b)]}}) for q in qs]); gap=m-(base[a]+base[b])/2
        bs=gap[rng.integers(0,len(qs),(2000,len(qs))),1].mean(1); print(f'mix {a}+{b}: Acc {m[:,0].mean():.1f} groups {m[:,1].mean():.3f} gap above chord {gap[:,1].mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]')
ent=lambda D:-sum(v*np.log(v) for v in D.values() if v>0)
def norm(D): n=sum(D.values()); return {t:v/n for t,v in D.items()}
print('\nB. raw head law, averaged over draws, step 0 -> own commit step (16 draws)')
for a in arms:
    R=[]
    for q in qs:
        P0=collections.defaultdict(float); P1=collections.defaultdict(float); h1=[]; cov=[]
        for s in seeds:
            z=Z[(s,q,a)]
            for d in range(8):
                c=com(z,d); add(P0,z['ids'][0,d],z['raw'][0,d],1/16); add(P1,z['ids'][c,d],z['raw'][c,d],1/16); u=collections.defaultdict(float); add(u,z['ids'][c,d],z['raw'][c,d],1); h1.append(ent(norm(u))); cov.append(z['raw'][0,d].sum())
        P0,P1=norm(P0),norm(P1); tv=.5*sum(abs(P0.get(t,0)-P1.get(t,0)) for t in {*P0,*P1})
        R.append((ent(P0),ent(P1),np.mean(h1),tv,max(P0.values()),max(P1.values()),100*sum(v*y(q,t) for t,v in P0.items()),100*sum(v*y(q,t) for t,v in P1.items()),np.mean(cov)))
    R=np.array(R); m=R.mean(0); d=R[:,1]-R[:,0]; e=R[:,7]-R[:,6]; bi=rng.integers(0,len(qs),(2000,len(qs))); ci=lambda x:np.percentile(x[bi].mean(1),[2.5,97.5]).round(2)
    print(f'{a:9s} H(step0) {m[0]:.2f}  H(mean law at commit) {m[1]:.2f} diff {d.mean():+.2f} {ci(d)}  mean H per draw {m[2]:.2f}  TV {m[3]:.2f}  top mass {m[4]:.2f}->{m[5]:.2f}  correct mass {m[6]:.1f}->{m[7]:.1f} diff {e.mean():+.1f} {ci(e)}  logged mass {m[8]:.2f}')
