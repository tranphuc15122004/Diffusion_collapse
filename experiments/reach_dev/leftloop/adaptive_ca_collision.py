"""DEV404 diagnostic. Can forecasts rank two timings by correct-group collision?
All hindsight labels and all cross-draw comparisons are restricted to this audit.
"""
import numpy as np
from scipy.stats import rankdata
from itertools import combinations
from pathlib import Path
from .adaptive_opt_screen import load
from .adaptive_opt_ca import credit
from .adaptive_screen import save,archive
from .fused_metrics import draws

def auc(labels,scores):
    n=labels.sum()
    if n==0 or n==len(labels):return np.nan
    return (rankdata(scores)[labels].sum()-n*(n+1)/2)/(n*(len(labels)-n))

def main():
    reports=[];out=Path('ca_collision');out.mkdir(exist_ok=True)
    features=['none','prob','persist','floor','consensus']
    for j,(idx,(x,lex,_),_,obs,y,_) in enumerate(load()):
        assert j==idx
        # The union only provides a common column index to compare forecasts.
        ids=lex[:,:,:,0].astype(int);v=lex[:,:,:,1]
        labels=np.unique(ids[v>0]);forecasts=[]
        for i in range(8):
            p=np.zeros((32,len(labels)));t,r=np.nonzero(v[:,i]>0)
            p[t,np.searchsorted(labels,ids[t,i,r])]=v[t,i,r]
            q=np.stack([credit(p,'ca:'+s+':0.5') for s in features])
            h=q.sum(-1,keepdims=True)
            assert np.all(h[:,1:31][:,x[1:31,i,1]>0]>0)
            forecasts.append(q/np.maximum(h,1.e-14))
        pairs=[];tab=np.zeros((2,2),int)
        for a,b in combinations(range(8),2):
            def hits(i):
                return 1+np.flatnonzero((x[1:31,i,1]>0)&(y[2:32,i]>=0))
            s=hits(a);t=hits(b)
            if not len(s) or not len(t):continue
            g=(y[s+1,a,None]==y[t+1,b]).ravel()
            va=np.array([obs[i+1]['ids'][a][0] for i in s])
            vb=np.array([obs[i+1]['ids'][b][0] for i in t])
            same=(va[:,None]==vb).ravel()
            np.add.at(tab,(same.astype(int),g.astype(int)),1)
            scores=forecasts[a][:,s]@forecasts[b][:,t].transpose(0,2,1)
            if g.any() and not g.all():
                pairs.append([auc(g,z.ravel()) for z in scores]+[auc(g,same)])
        rec=dict(prompt=j,n=len(pairs),distinctBoth=tab[0,0],split=tab[0,1],merge=tab[1,0],sameBoth=tab[1,1])
        names=features+['observedID']
        rec.update(zip(names,np.mean(pairs,axis=0) if pairs else [np.nan]*len(names)))
        reports.append(rec)
    save(out/'prompts.csv',reports)
    result=[]
    for key in names:
        x=np.array([r[key] for r in reports]);base=np.array([r['none'] for r in reports])
        avg=np.nanmean(x);delta=x-base
        lo,hi=np.nanquantile(np.nanmean(delta[draws],axis=1),[.025,.975])
        result.append(dict(signal=key,questions=int(np.isfinite(x).sum()),strata=sum(r['n'] for r in reports),
            auc=avg,gain=np.nanmean(delta),lo=lo,hi=hi))
    save(out/'summary.csv',result)
    save(out/'counts.csv',[{k:sum(r[k] for r in reports) for k in ('distinctBoth','split','merge','sameBoth')}])
    archive(out);print(result)
if __name__=='__main__':main()
