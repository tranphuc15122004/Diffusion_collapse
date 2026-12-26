import json, math, sys, warnings, numpy as np
warnings.filterwarnings('ignore')
from experiments.reach_dev.pool.lfcode import fit_budget as F
P='experiments/reach_dev/pool/lfcode/night/peek.json'
D=F.load(P); A=[d for d in D if d['data']=='newq']; B=[d for d in D if d['data']=='newq2']; names=('log p','yes token','yes whole')
y=lambda S:np.concatenate([d['y'] for d in S]); f=lambda S:F.fit(F.matrix(S,names),y(S)); W=dict(newq=f(B),newq2=f(A)); full=f(D)
def share(z,keep):  # one draft for every kept option, the rest to the best
    o=np.argsort(-z,kind='stable'); m=int(keep.sum()); w=np.zeros(len(z)); w[o[1:m]]=1/8; w[o[0]]=1-(m-1)/8; return w
score=lambda d,w:w[0]+np.stack([F.FEATURES[n](d) for n in names],1)@w[1:]
s=lambda x:1/(1+np.exp(-x))
def rule(kind,t):
    def g(d,w=None):
        z=score(d,W[d['data']] if w is None else w); b=z.max()
        k={'ratio':lambda:s(z)>=t*s(b),'gap':lambda:z>=b-t,'loss':lambda:s(z)>=s(b)-t}[kind](); return share(z,k)
    return g
raw=[r for r in json.load(open(P)) if r['data']=='infchat']; I=[]
for r in raw:
    p=dict(zip(r['ids'],r['p'])); inside=set(r['ids'][:len(F.nucleus(np.array(r['p'])))]); k=[i for i,t in enumerate(r['heads']) if t in inside][:8]
    I.append(dict(p=np.array([p[r['heads'][i]] for i in k]),token=np.array([r['token'][i] for i in k]),whole=np.array([r['whole'][i] or 0. for i in k])))
cells=[(a,m) for a in ('newq','newq2') for m in ('unified_fewshot','chat_template')]; part=lambda c:[d for d in D if (d['data'],d['mode'])==c]
ref=[F.score(part(c),F.reference).mean(0) for c in cells]; print('LFstart2 own law ',' | '.join(f'{r[0]:.1f} {r[1]:.2f}' for r in ref)); op=[F.score(part(c),lambda d:d['p']**.5*d['token']**4).mean(0) for c in cells]
print('first version     ',' | '.join(f'{r[0]:.1f} {r[1]:.2f}' for r in op),'| open-ended first tokens 3.58')
for kind,ts in (('ratio',(.8,)),('gap',(.8,1.,1.2,1.4,1.6,1.8)),('loss',(.1,.15,.2,.25,.3))):
    for t in ts:
        r=[F.score(part(c),rule(kind,t)).mean(0) for c in cells]; n=np.mean([(rule(kind,t)(d,full)>0).sum() for d in I]); ok=all(a[0]>=b[0] for a,b in zip(r,ref))
        print(f'{kind:6s}{t:4.2f}        ',' | '.join(f'{x[0]:.1f} {x[1]:.2f}' for x in r),f'| all {np.mean([x[0] for x in r]):.1f} {np.mean([x[1] for x in r]):.2f} | open-ended first tokens {n:.2f}','ok' if ok else '')
