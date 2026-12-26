"""Read-out of PREREG_VERIFY.md."""
import json,sys,collections,numpy as np
R=json.load(open(sys.argv[1])); rng=np.random.default_rng(2); by=collections.defaultdict(list); [by[r['q']].append(r) for r in R]
sig=['base','views','views_min','contrast','yesno','yesno_open','back']
for q,v in by.items():
    m=max(v,key=lambda r:r['base'])
    for r in v: r['mode']=r is m
    for s in sig:
        x=np.array([r[s] for r in v]); z=(x-x.mean())/(x.std()+1e-9)
        for r,a in zip(v,z): r['z_'+s]=a
    for r in v: r['combo']=np.mean([r['z_'+s] for s in ('yesno','back','views')]); r['combo_all']=np.mean([r['z_'+s] for s in ('yesno','back','views','base')])
def auc(rows,s):
    b=collections.defaultdict(list); [b[r['q']].append(r) for r in rows]; o=[]
    for v in b.values():
        p=[r[s] for r in v if r['y']]; n=[r[s] for r in v if not r['y']]
        if p and n: o.append((sum((a>c)+.5*(a==c) for a in p for c in n),len(p)*len(n)))
    o=np.array(o); a=o[:,0]/o[:,1]; ci=np.percentile(a[rng.integers(0,len(a),(4000,len(a)))].mean(1),[2.5,97.5]); return a.mean(),ci,o[:,0].sum()/o[:,1].sum(),len(a)
for n,sub in (('non-modal',[r for r in R if not r['mode']]),('all',R),('non-modal, first token mass >= 1%',[r for r in R if not r['mode'] and r['base']>np.log(.01)])):
    print(n,len(sub),'candidates, correct %.2f'%np.mean([r['y'] for r in sub]))
    for s in sig+['combo','combo_all']:
        a,ci,p,k=auc(sub,s); print(f'   {s:11s} {a:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] pooled {p:.3f} (questions {k})')
print('yes rate %.2f'%np.mean([r['yesno']>0 for r in R]),'| accuracy of yes/no as is: correct->yes %.2f wrong->yes %.2f'%(np.mean([r['yesno']>0 for r in R if r['y']]),np.mean([r['yesno']>0 for r in R if not r['y']])))
X=np.array([[r['z_'+s] for s in sig] for r in R]); print('correlation with base:',dict(zip(sig,np.corrcoef(X.T)[0].round(2))))
