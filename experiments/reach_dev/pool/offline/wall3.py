"""Frontier of independent, law-preserving policies: choose only the distribution over the wall distance at which the head is committed."""
import pickle,itertools,collections,numpy as np
laws,L,Y=pickle.load(open('walllaw.pkl','rb')); qs=sorted(laws); rng=np.random.default_rng(11); K=8; B=(2,3,4,6)
W=[np.array(w)/4 for w in itertools.product(range(5),repeat=4) if sum(w)==4]
def pol(q,w,strat=False):
    toks=sorted({t for b in B for t in laws[q][b]}); P=np.array([[laws[q][b].get(t,0) for t in toks] for b in B]); y=np.array([Y.get((q,t),0) for t in toks]); p=w@P
    if not strat: return (p*y).sum()*100,(y*(1-(1-p)**K)).sum()
    c=np.r_[0,np.cumsum(p)]; miss=np.ones(len(p))
    for k in range(K): miss*=1-np.clip(np.minimum(c[1:],(k+1)/K)-np.maximum(c[:-1],k/K),0,None)*K
    return (p*y).sum()*100,(y*(1-miss)).sum()
R=np.array([[pol(q,w) for q in qs] for w in W]); S=np.array([[pol(q,w,True) for q in qs] for w in W]); M=R.mean(1)
far=[i for i,w in enumerate(W) if w[3]==1][0]
print('pure and best mixtures (w over distances 2,3,4-5,>=6): acc / groups iid / groups with one stratified uniform')
o=[i for i in range(len(W)) if not any((M[j]>=M[i]).all() and (M[j]>M[i]).any() for j in range(len(W)))]
for i in sorted(o,key=lambda i:-M[i,0]): print('  ',W[i],'%.1f / %.2f / %.2f'%(*M[i],S[i].mean(0)[1]))
u=[i for i,w in enumerate(W) if (w==.25).all()][0]
def cmp(n,A,B_):
    d=A-B_; ix=rng.integers(0,50,(4000,50)); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5],axis=0); print(f'  {n}: dAcc {d[:,0].mean():+.1f} [{lo[0]:+.1f},{hi[0]:+.1f}] dGroups {d[:,1].mean():+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]')
print('uniform over the four distances (no tuning): %.1f / %.2f'%tuple(M[u])); cmp('uniform - far only',R[u],R[far])
# leave-one-question-out choice of w for groups + lam*acc
for lam in (.03,.05,.1):
    pick=[int(np.argmax((np.delete(R,i,1)@np.array([lam,1])).mean(1))) for i in range(50)]; X=np.array([R[p,i] for i,p in enumerate(pick)]); print(f'LOQO lam {lam}: {X[:,0].mean():.1f} / {X[:,1].mean():.2f}, choices',collections.Counter(tuple(W[p]) for p in pick).most_common(2)); cmp('LOQO - far only',X,R[far])
