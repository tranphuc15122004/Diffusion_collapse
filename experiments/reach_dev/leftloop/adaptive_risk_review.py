"""Select on the saved 404 bank only. Counterfactual labels are evaluation-only."""
import csv,sys,json,hashlib
from pathlib import Path
import numpy as np
from .adaptive_opt_screen import robust,load,replay
from .adaptive_screen import read,save,archive
from .adaptive_opt_coverage import Coverage
from .fused_metrics import exact,lower,hits,groups,metrics

def stress(bank,rows,base):
    # Reuse a single vectorized causal replay per question. The random tapes
    # and the metric definition match adaptive_opt_screen.stress exactly.
    u=np.random.default_rng(42871).random((30,2048,8))
    scores=[];specs=[json.loads(r['spec']) for r in rows]
    for j,z in enumerate(bank):
        _,_,_,obs,y,b=z
        _,_,w,_,_=replay(z,specs)
        actions=(u[j][None,:,None,:]>w.cumsum(1)[:,None,:-1,:]).sum(2)
        g=y[actions,np.arange(8)]
        m=metrics(g,b['egi'],y[0])[...,:3]
        m[...,1]*=100/obs[9]['gold_count']
        scores.append(m)
    for r,v in zip(rows,np.stack(scores,axis=2)):
        avg=v.mean(1)
        assert np.allclose(avg.mean(0)*[12.5,1,1],[r['expAcc'],r['expRec'],r['expEH']],atol=.15)
        a3=(lower(v[:,:,0]-base[:,0],12.5/30)>=-3)&(avg[:,1]>base[:,1].mean()+1.e-10)
        eh=avg[:,2]>1.e-10;rec=avg[:,1]>base[:,2].mean()+1.e-10
        r.update(pass_rate=(a3&eh&rec).mean(),a3_rate=a3.mean(),eh_rate=eh.mean(),rec_rate=rec.mean())
    rows.sort(key=lambda r:-r['pass_rate'])

def audit_grid(stage,bank,dest):
    src=Path('clock'+str(stage));z=np.load(src/'values.npz')
    laws={}
    for r in csv.DictReader((src/'grid.csv').open()):
        if r['gate']!='True' or r['stable']!='True' or float(r['peak_share'])>.80:continue
        for key in ('minR','minEH','expAcc','expRec','expEH','lo','acc','rec','eh'):r[key]=float(r[key])
        r.update(i=int(r['i']),stage=stage)
        laws[r['law']]=r
    rows=robust(list(laws.values()),z['avg'],z['base'])
    assert len(rows)==read(src/'counts.json')['robust']
    if not rows:return dict(stage=stage,robust=0,safer=0,efficient=0,durable=0,promotable=0)
    specs=[json.loads(r['spec']) for r in rows];n=len(rows)
    # Keep the entire design fixed, switch off only the constraint.
    raw=[dict(s,loss_signal='off') for s in specs]
    unique,indices=np.unique([json.dumps(dict(s,loss_cap=1.,release=0.),sort_keys=True) for s in raw],return_inverse=True)
    allspec=specs+[json.loads(s) for s in unique];indices=indices.reshape(-1)
    harm=[];null=[];matched=[];changes=[]
    for j,item in enumerate(bank):
        _,_,_,obs,y,b=item
        f,_,w,_,_=replay(item,allspec)
        un=w[n:];raw_e=exact(un,y,b['egi']);raw_e[:,0]*=12.5;raw_e[:,1]*=100/obs[9]['gold_count']
        null.append(raw_e[indices])
        changes.append((f[:n]!=f[n:][indices]).sum(1))
        det=y[0]>=0;hit=y>=0
        loss=(w*(det&~hit)).sum((1,2))/8;rescue=(w*(~det&hit)).sum((1,2))/8
        intervention=1-w[:,0].mean(1)
        a=np.column_stack([loss,rescue,intervention])
        harm.append(a[:n]);matched.append(a[n:][indices])
    h=np.stack(harm);u=np.stack(matched)
    x=h.mean(0);y=u.mean(0);ref=np.stack(null)
    exp=np.stack([[r[t] for t in ('expAcc','expRec','expEH')] for r in rows])
    assert np.allclose(exp[:,0],z['base'][:,0].mean()*12.5+100*(x[:,1]-x[:,0]))
    assert np.allclose(ref.mean(0)[:,0],z['base'][:,0].mean()*12.5+100*(y[:,1]-y[:,0]))
    for i,r in enumerate(rows):
        r.update(loss=100*x[i,0],rescue=100*x[i,1],fire=x[i,2],freeLoss=100*y[i,0],freeRescue=100*y[i,1],
            freeFire=y[i,2],loss100=100*x[i,0]/x[i,2],freeLoss100=100*y[i,0]/y[i,2],
            worstNet=100*np.min(h[:,i,1]-h[:,i,0]),freeWorstNet=100*np.min(u[:,i,1]-u[:,i,0]),
            changed=int(np.sum(changes,axis=0)[i]))
        for key,v in zip(('gainAcc','gainRec','gainEH'),exp[i]-ref[:,i].mean(0)):r[key]=v
    # Require a real reduction in expected loss of >=0.10 pp and non-worse expected accuracy.
    safe=[r for r in rows if r['freeLoss']-r['loss']>=.1 and r['gainAcc']>=-1.e-9 and r['changed']>0]
    eff=[r for r in safe if r['loss100']<r['freeLoss100']-1.e-9]
    # Select in both strata so efficiency and absolute-risk control can be distinguished.
    def key(r):return min(r['minEH']/.07,r['minR']/.4,(r['expLo']+3)/1.0)
    pool=[]
    for subset in (eff,safe):
        for r in sorted(subset,key=lambda r:(key(r),r['minEH']),reverse=True)[:12]:
            if r not in pool:pool.append(r)
    for r in rows:r.update(pass7=-1,worst7lo=None,worst7rec=None,worst7eh=None)
    if pool:
        loo=[]
        for item in bank:
            _,_,_,obs,Y,b=item
            _,_,w,_,_=replay(item,[json.loads(r['spec']) for r in pool])
            block=[]
            for i in range(8):
                a=Y.copy();e=b['egi'].copy();t=b['tlc10'].copy()
                a[:,i]=-1;e[i]=-1;t[i]=-1
                v=exact(w,a,e)
                v[:,0]=(v[:,0]-hits(a[0]))*100/7
                v[:,1]=(v[:,1]-groups(t))*100/obs[9]['gold_count']
                block.append(v)
            loo.append(block)
        v=np.array(loo).transpose(2,1,0,3)
        lo=lower(v[:,:,:,0].reshape(-1,30),1/30).reshape(len(pool),8)
        dr=v[:,:,:,1].mean(2);eh=v[:,:,:,2].mean(2)
        for i,r in enumerate(pool):
            r.update(pass7=int(((lo[i]>=-3)&(dr[i]>0)&(eh[i]>0)).sum()),
                     worst7lo=lo[i].min(),worst7rec=dr[i].min(),worst7eh=eh[i].min())
    save(dest/f'contrast{stage}.csv',rows)
    finalists=sorted([r for r in pool if r['pass7']>=6],key=lambda r:(r['pass7'],key(r)),reverse=True)
    if finalists:
        stress(bank,finalists,z['base'])
        save(dest/f'stress{stage}.csv',finalists)
    good=[r for r in finalists if r['pass_rate']>=.40]
    return dict(stage=stage,robust=n,safer=len(safe),efficient=len(eff),durable=len(finalists),promotable=len(good))

def run(stages):
    dst=Path('risk_review'+str(stages[0]));dst.mkdir(exist_ok=True)
    bank=load();result=[]
    for stage in stages:
        r=audit_grid(stage,bank,dst)
        result.append(r);print(r,flush=True)
        save(dst/'summary.csv',result)
    archive(dst)
if __name__=='__main__':run([int(i) for i in sys.argv[1:]])
