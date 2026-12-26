"""Same question, but with each draw's own commit step and nucleus from the LFstart2 log (as the real HNR sees them)."""
import pickle, collections, glob, json, sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm
exec(open('feat.py').read().split('rows = []')[0].split('EPS = 1e-6')[0])
T,G=.6,64/7
rows=pickle.load(open('rows.pkl','rb')); Y={(r['q'],r['t']):float(r['lab'] or 0) for r in rows}
X=np.array([[np.log(r['w']+1e-4), r['mode']] for r in rows]); yy=np.array([Y[r['q'],r['t']]>=.5 for r in rows]); Q=np.array([r['q'] for r in rows]); LO={}
for q in qs:
    m=Q!=q; p=LogisticRegression().fit(X[m],yy[m]).predict_log_proba(X[Q==q])
    for r,l in zip([r for r in rows if r['q']==q],p): LO[q,r['t']]=l[1]-l[0]
cells=[]
for s in seeds:
    for q in qs:
        z=np.load(logs[(s,q,'lfstart2')][1]); C=[int(np.nonzero(z['masked'][:,d])[0].max()) for d in range(8)]
        laws=[]
        for d in range(8):
            p=z['sample'][C[d],d].astype(float); k=p>0; laws.append((z['ids'][C[d],d][k].tolist(),p[k]/p[k].sum()))
        cells.append((q,[laws[d] for d in np.argsort(C,kind='stable')]))
rng=np.random.default_rng(2)
def sim(g,d=None,tau=0.,R=30):
    out=[]
    for q,laws in cells:
        for _ in range(R):
            sc={}; cnt=collections.Counter(); hits=0; got=set()
            for ids,p in laws:
                w=p*np.exp(-g*np.array([cnt[t] for t in ids])/T)
                if d is not None:
                    for t in ids:
                        if t not in sc:
                            sc[t]=1/(1+np.exp(-(LO.get((q,t),-2)+d*((Y.get((q,t),0)>=.5)*d+rng.standard_normal())-d*d/2)))
                    ok=np.array([sc[t]>=tau for t in ids]); post=np.array([sc[t] for t in ids])
                    w = w*ok if ok.any() else (post==post.max())*1.
                    if w.sum()<=0: w=p*ok
                i=rng.choice(len(ids),p=w/w.sum()); t=ids[i]; cnt[t]+=1; y=Y.get((q,t),0); hits+=y
                if y>=.5: got.add(t)
            out.append((hits/8*100,len(got)))
    return np.mean(out,axis=0)
b=sim(0); h=sim(G); print('host acc %.1f groups %.2f | HNR acc %.1f groups %.2f'%(*b,*h))
for auc in (.5,.55,.6,.65,.7,.75,.8,.9):
    d=norm.ppf(auc)*2**.5; P=np.array([sim(G,d,t,12) for t in (0,.15,.3,.4,.5,.6,.7)]); o=np.argsort(P[:,0]); f=lambda A: np.interp(A,P[o,0],P[o,1]) if P[:,0].max()>=A else float('nan')
    print(f'AUC {auc:.2f}: groups at host acc {f(b[0]):.2f}, at HNR acc {f(h[0]):.2f} | '+' '.join(f'{a:.1f}/{g:.2f}' for a,g in P),flush=True)
