"""Question level: which label-free feature tells how correct the NON-modal heads are, and what would an oracle question gate give?"""
import pickle, collections, numpy as np
from scipy.stats import spearmanr
rows=pickle.load(open('rows.pkl','rb')); by=collections.defaultdict(list)
for r in rows: r['y']=float(r['lab'] or 0); by[r['q']].append(r)
F=[]; 
for q,l in sorted(by.items()):
    w=np.array([r['w'] for r in l]); w/=w.sum(); y=np.array([r['y'] for r in l]); m=int(np.argmax(w)); non=np.arange(len(l))!=m
    if not non.any() or w[non].sum()<.02: continue
    P={k:np.exp([r[k] for r in l]) for k in ('lp','lp0','ldet','ltlc','legi','lpre')}; N={k:v/v.sum() for k,v in P.items()}
    js=lambda a,b:.5*sum(a*np.log((a+1e-12)/((a+b)/2+1e-12)))+.5*sum(b*np.log((b+1e-12)/((a+b)/2+1e-12)))
    F.append(dict(y_non=(w*y)[non].sum()/w[non].sum(), y_mode=y[m], p_top=w[m], n=len(l), ent=-(w*np.log(w)).sum(), mass=P['lp'].sum(), mass0=P['lp0'].sum(), js_det=js(N['lp'],N['ldet']), js_egi=js(N['lp'],N['legi']), js_0=js(N['lp'],N['lp0']), js_pre=js(N['lp'],N['lpre']), agree=sum(int(np.argmax(v))==m for v in N.values()), sd=np.mean([r['sd'] for r in l]), psd=np.mean([r['psd'] for r in l]), pmi=(w*np.array([r['pmi'] for r in l])).sum(), pmi_non=np.mean([r['pmi'] for r in l if not r['mode']])))
print('questions',len(F),'mean non-modal correctness %.2f, quartiles'%np.mean([f['y_non'] for f in F]),np.percentile([f['y_non'] for f in F],[0,25,50,75,100]).round(2))
for k in F[0]:
    if k.startswith('y_'): continue
    a=spearmanr([f[k] for f in F],[f['y_non'] for f in F]); print(f'  {k:8s} rho with non-modal correctness {a[0]:+.2f} (p={a[1]:.2f})')
print('  modal correct vs non-modal correct rho %.2f p=%.3f'%spearmanr([f['y_mode'] for f in F],[f['y_non'] for f in F]))
