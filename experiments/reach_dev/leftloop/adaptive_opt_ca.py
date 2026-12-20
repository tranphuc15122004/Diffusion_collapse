"""Causal, training-free token correctness surrogates for the occupancy objective."""
import numpy as np

def signals(p):
    # Each row contains only the top 32 lexical IDs. The history is left-exclusive.
    n=len(p);s=p.cumsum(0)
    past=np.vstack([p[:1],s[:-1]/np.arange(1,n)[:,None]])
    prev=np.vstack([p[:1],p[:-1]])
    freq=np.vstack([(p[:1]>0).astype(float),(p>0).cumsum(0)[:-1]/np.arange(1,n)[:,None]])
    initial=np.broadcast_to(p[0],p.shape)
    rel=lambda x:x/np.maximum(x.max(1,keepdims=True),1e-12)
    overlap=np.minimum(prev,p)
    return dict(prob=p,first=initial,history=past,relative=rel(p),support=freq,
        agree=np.sqrt(p*past),base=np.sqrt(p*initial),persist=overlap,
        floor=np.minimum(p,past),retained=overlap/np.maximum(p,1.e-12),
        consensus=np.sqrt(rel(p)*rel(past)),geometric=np.cbrt(p*past*initial))

def run_diagnostics():
    from .adaptive_opt_screen import load
    from .adaptive_screen import save,archive
    from pathlib import Path
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    out=Path('ca_probe');out.mkdir(exist_ok=True)
    def rank(y,v):
        if y.max()==y.min():return np.nan
        n=int(y.sum());return (rankdata(v)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
    block=[];nmiss=0;nvalid=0
    for j,z in enumerate(load()):
        _,(x,lex,_),_,obs,y,_=z
        for i in range(8):
            ids=lex[:,i,:,0].astype(int);v=lex[:,i,:,1]
            labels,idx=np.unique(ids[v>0],return_inverse=True)
            p=np.zeros((32,len(labels)+1));p[np.nonzero(v>0)[0],idx.reshape(-1)]=v[v>0]
            p/=np.maximum(1,p.sum(1,keepdims=True))
            scores=signals(p)
            for t in range(1,31):
                if not x[t,i,1]:continue
                nvalid+=1
                token=obs[t+1]['ids'][i][0]
                jj=np.flatnonzero(labels==token)
                k=jj[0] if len(jj) else -1
                if p[t,k]<=0:nmiss+=1
                block.append((j,t,i,y[t+1,i]>=0,[s[t,k] for s in scores.values()],
                    [np.dot(p[t],s[t]) for s in scores.values()]))
    a,t,i,y,features,masses=map(np.array,zip(*block))
    rows=[]
    for h,key in enumerate(scores):
        pred=features[:,h];mass=masses[:,h]
        def avg(vals):return float(np.nanmean(vals))
        def stratify(group,score):
            return avg([rank(y[group==j],score[group==j]) for j in np.unique(group)])
        # Five folds grouped by question. Fit diagnostic frequency bins outside
        # each test fold. No fitted probabilities are read by the sampler.
        prob=np.zeros(len(y));null=np.zeros(len(y))
        for fold in range(5):
            test=a%5==fold;train=~test;base=y[train].mean()
            bins=np.unique(np.quantile(pred[train],np.linspace(0,1,11)[1:-1]))
            label=np.searchsorted(bins,pred)
            count=np.bincount(label[train],minlength=len(bins)+1)
            tot=np.bincount(label[train],weights=y[train],minlength=len(bins)+1)
            prob[test]=((tot+20*base)/(count+20))[label[test]];null[test]=base
        rows.append(dict(signal=key,valid=nvalid,unseen=nmiss,hitrate=y.mean(),
              auc=roc_auc_score(y,pred),promptAUC=stratify(a,pred),sameStepAUC=stratify(100*a+t,pred),
              timeAUC=stratify(8*a+i,mass),brierOof=np.mean((prob-y)**2),nullBrier=np.mean((null-y)**2)))
    save(out/'probe.csv',rows);archive(out)
    for r in rows:print(r['signal'],*[round(r[k],4) for k in ('promptAUC','sameStepAUC','timeAUC','brierOof')])
if __name__=='__main__':run_diagnostics()

def credit(p,feature):
    # Accept a prefix only. The last entry is the omitted residual bucket.
    _,signal,exponent=feature.split(':')
    p=p/np.maximum(1.,p.sum(axis=1,keepdims=True))
    if signal=='none':return p
    mode,sep,key=signal.partition('_')
    r=np.ones_like(p) if key=='none' else signals(p)[key if sep else signal]
    q=p*np.clip(r,0.,1.)**float(exponent)
    if not sep:return q
    # Factor the joint proxy exactly into a mass and a conditional law.
    # A null row receives no credit. For vanishing overlap with positive
    # lexical mass use the original conditional law as a neutral fallback.
    h=q.sum(1,keepdims=True)
    total=p.sum(1,keepdims=True)
    base=np.divide(p,total,out=np.zeros_like(p),where=total>0)
    if mode=='shape':return np.divide(q,h,out=base,where=h>0)
    if mode=='mass':return base*h
    raise ValueError(signal)

def ca_grid(stage):
    from .adaptive_opt_coverage import make
    from itertools import product
    schedules=[([6,12,20],[4,6,2]),([6,12,20],[2,6,4]),([6,12,20],[1,1,1]),
               ([8,12,16],[5,6,1]),([8,12,20],[4,6,2])]
    if stage in (32,33,34,35):
        signal=['prob','persist','floor','consensus'][stage-32]
        for (l,w),B,m,eta,risk,anchor,price,exponent in product(schedules,[.75,.9,.98],[4,8],[16.,64.],
                [0.,.5,1.],['first','history'],[0.,1.],[.25,.5,1.]):
            yield make(l,w,B,m,eta,risk,f'ca:{signal}:{exponent}',anchor,True,price=price)
    elif stage in (36,37):
        for signal,w,B,m,eta,risk,anchor,slack in product(['prob','persist','floor','consensus'],
                [[4,6,2],[2,6,4],[1,1,1]],[.75,.9,.98],[4,6,8],[16.,64.],[0.,.5],
                ['first','history'],[0.,.002,.01]):
            yield make([6,12,20],w,B,m,eta,risk,f'ca:{signal}:0.5',anchor,True,
                       slack=slack,solver='exact' if stage==37 else 'mm')
    elif stage in (38,39):
        # Identical designs for the two factors. The shape-only objective
        # is a local normalized forecast, not a ratio of forecast mixtures.
        mode='shape' if stage==38 else 'mass'
        for signal,w,B,m,eta,risk,anchor,exponent in product(
                ['persist','prob','consensus'],[[4,6,2],[2,6,4],[1,1,1]],
                [.75,.9,.98],[4,6,8],[16.,64.],[0.,.5],
                ['first','history'],[.25,.5,1.]):
            yield make([6,12,20],w,B,m,eta,risk,f'ca:{mode}_{signal}:{exponent}',anchor,True)
    elif stage in (40,41):
        # Normalize AFTER aggregating the joint forecast over stopping times.
        # The guard is in original hit-mass units, even for the transformed solve.
        for signal,w,B,m,eta,risk,anchor,slack in product(
                ['persist','prob','consensus'],[[4,6,2],[2,6,4],[1,1,1]],
                [.75,.9,.98],[4,6,8],[16.,64.],[0.,.5],
                ['first','history'],[0.,.01,1.]):
            yield make([6,12,20],w,B,m,eta,risk,f'ca:{signal}:0.5',anchor,True,
                       conditional=True,slack=slack,solver='exact' if stage==41 else 'mm')
    else:raise ValueError(stage)

def conditional_update(q,d,m,centre,alpha,upper,penalty,exact,slack):
    """Solve for z = (x-centre)*h0/h(x) so the normalized law is affine.

    The linear cost and trust region are defined in z. At zero dz/dx=1.
    A degenerate forecast with no conditional law retains the original prior.
    """
    from .adaptive_opt_coverage import update
    b=d.sum(1);h=q.sum(1)
    span=np.divide(slack,np.abs(b),out=np.full_like(h,np.inf),where=b!=0)
    left=np.where(b>0,np.maximum(-centre,-span),-centre)
    right=np.where(b<0,np.minimum(upper-centre,span),upper-centre)
    idx=np.flatnonzero((alpha>0)&(np.minimum(h+b*left,h+b*right)>1.e-9))
    x=centre.copy()
    if not len(idx):return x
    k=idx;rate=b[k]/h[k]
    p=q[k]/h[k,None]
    tangent=(d[k]-b[k,None]*p)/h[k,None]
    lo=left[k]/(1+rate*left[k]);hi=right[k]/(1+rate*right[k])
    z=lo+update(p,tangent,m[k],-lo,alpha[k],hi-lo,penalty[k],exact[k])
    x[k]+=np.clip(z/(1-rate*z),left[k],right[k])
    assert np.allclose((q[k]+(x[k]-centre[k])[:,None]*d[k])/
                       (h[k]+(x[k]-centre[k])*b[k])[:,None],p+z[:,None]*tangent,atol=1.e-8)
    return x
