import pickle, collections, numpy as np
rows=[r for r in pickle.load(open('rows.pkl','rb')) if r['lab'] is not None]
for r in rows:
    r['y']=r['lab']>=.5
    r['det_lf']=r['ldet']-r['lp']; r['tlc_lf']=r['ltlc']-r['lp']; r['egi_lf']=r['legi']-r['lp']; r['grow']=r['lp']-r['lp0']
    r['neg_sd']=-r['sd']; r['neg_psd']=-r['psd']; r['neg_growabs']=-abs(r['grow'])
    r['minall']=min(r['lp'],r['lp0'],r['ldet'],r['ltlc'],r['legi'],r['lpre']); r['meanall']=np.mean([r['lp'],r['lp0'],r['ldet'],r['ltlc'],r['legi'],r['lpre']])
F=['lp','lp0','ldet','ltlc','legi','lpre','minall','meanall','mn','innuc','neg_sd','neg_psd','grow','neg_growabs','det_lf','tlc_lf','egi_lf','pmi']
rng=np.random.default_rng(0)
def qauc(sub,f):
    out={}
    by=collections.defaultdict(list)
    for r in sub: by[r['q']].append(r)
    for q,l in by.items():
        P=[r[f] for r in l if r['y']]; N=[r[f] for r in l if not r['y']]
        if P and N: out[q]=(sum((p>n)+.5*(p==n) for p in P for n in N), len(P)*len(N))
    return out
def ci(d):
    a=np.array(list(d.values())); m=a[:,0].sum()/a[:,1].sum(); w=(a[:,0]/a[:,1]).mean()
    b=[]; 
    for _ in range(2000):
        s=a[rng.integers(0,len(a),len(a))]; b.append((s[:,0]/s[:,1]).mean())
    return m,w,*np.percentile(b,[2.5,97.5]),len(a)
for name,sub in [('all heads',rows),('non-modal heads',[r for r in rows if not r['mode']]),('non-modal, mass>=2%',[r for r in rows if not r['mode'] and r['w']>=.02])]:
    print(f'\n{name}: n={len(sub)} correct={np.mean([r["y"] for r in sub]):.2f} mass-weighted correct={sum(r["w"]*r["lab"] for r in sub)/sum(r["w"] for r in sub):.2f}')
    for f in F:
        m,w,lo,hi,n=ci(qauc(sub,f)); print(f'  {f:12s} question-mean AUC {w:.3f} [{lo:.3f},{hi:.3f}]  pooled pairs {m:.3f}  q={n}')
