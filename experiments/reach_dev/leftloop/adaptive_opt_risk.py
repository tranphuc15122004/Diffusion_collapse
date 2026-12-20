"""Per-draw loss-risk proxies. No labels, fitted weights or future tokens at inference."""
import numpy as np

def costs(p):
    # Coordinates aligned by token id, with no credit for omitted mass.
    p=p/np.maximum(1,p.sum(1,keepdims=True))
    t=p[-1];initial=p[0];hist=p[:-1].mean(0)
    top=int(initial.argmax());a=initial[top];b=t.max();h=hist.max()
    c0=initial@initial;ct=t@t
    overlap=np.minimum(initial,t).sum()
    v=1-b
    return dict(uncertain=v,initial=1-a,drop=max(0.,a-t[top]),
        turnover=1-overlap,ambiguity=4*a*(1-a),dispersion=1-ct,
        independent=a*v,frechet=min(a,v),past=h*v,
        collision=c0*(1-ct),displace=a*(1-t[top]),lostmass=a*(1-overlap),
        disagreement=1-initial@t,instability=1-np.minimum(hist,t).sum(),
        head=b,static=a,concentrated=ct,fragile=(1-a)*v,
        middle=4*b*v,flip=float(t.argmax()!=top),reserve=1.-min(b,h))

def diagnostics():
    from .adaptive_opt_screen import load
    from .adaptive_screen import save,archive
    from scipy.stats import rankdata
    from pathlib import Path
    def auc(y,s):
        k=int(y.sum())
        if k==0 or k==len(y):return np.nan
        return (rankdata(s)[y].sum()-k*(k+1)/2)/(k*(len(y)-k))
    data=[]
    for j,z in enumerate(load()):
        _,(x,lex,_),_,_,y,_=z
        for i in range(8):
            v=lex[:,i,:,1];ids=lex[:,i,:,0].astype(int)
            labels,idx=np.unique(ids[v>0],return_inverse=True)
            p=np.zeros((32,len(labels)+1));p[np.nonzero(v>0)[0],idx.reshape(-1)]=v[v>0]
            for t in range(1,31):
                if x[t,i,1]==0:continue
                vals=costs(p[:t+1]);vals['drift']=x[t,i,2];vals['clock']=x[t,i,3]
                data.append((j,i,t,y[0,i]>=0,y[t+1,i]>=0,*vals.values()))
    a=np.array(data);j,i,t=a[:,:3].T
    det,hit=a[:,3:5].T.astype(bool)
    loss=det&~hit;rescue=~det&hit
    rows=[]
    for key,r in zip(vals,a[:,5:].T):
        def strat(g,mask):
            s=np.array([auc(loss[(g==u)&mask],r[(g==u)&mask]) for u in np.unique(g)])
            return float(np.nanmean(s)),int(np.isfinite(s).sum())
        within,n=strat(8*j+i,det)
        # Estimate bin frequencies only out of fold by prompt. No fit is exported.
        pred=np.empty_like(r);null=pred.copy()
        for f in range(5):
            test=(j%5==f);tr=~test
            edges=np.unique(np.quantile(r[tr],np.arange(1,6)/6))
            idx=np.searchsorted(edges,r);prior=loss[tr].mean()
            fr=(np.bincount(idx[tr],weights=loss[tr],minlength=len(edges)+1)+50*prior)/(np.bincount(idx[tr],minlength=len(edges)+1)+50)
            pred[test]=fr[idx[test]];null[test]=prior
        rows.append(dict(signal=key,valid=len(j),loss=int(loss.sum()),rescue=int(rescue.sum()),
            jointAUC=auc(loss,r),lossIfCorrect=auc(loss[det],r[det]),within=within,informative=n,
            rescueAUC=auc(rescue,r),direction=auc(loss[loss|rescue],r[loss|rescue]),
            oofBrier=np.mean((pred-loss)**2),nullBrier=np.mean((null-loss)**2),
            p10=np.quantile(r,.1),p50=np.median(r),p90=np.quantile(r,.9)))
    dst=Path('redc_probe');dst.mkdir(exist_ok=True)
    save(dst/'signals.csv',rows);archive(dst)
    print('risks',len(j),loss.sum(),rescue.sum(),flush=True)
if __name__=='__main__':diagnostics()

# Caps are in units of a bounded forecast statistic, not calibrated error rates.
FAMILIES={
  42:('dispersion',[.20,.30,.40,.48,.55,.62,.69,.76]),
  43:('uncertain',[.12,.20,.28,.36,.44,.52,.60,.68]),
  44:('fragile',[.035,.07,.11,.16,.22,.28,.36,.45]),
  45:('past',[.06,.09,.12,.15,.18,.21,.24,.27]),
  46:('initial',[.12,.20,.28,.36,.44,.52,.60,.68]),
  47:('disagreement',[.20,.30,.40,.48,.55,.62,.69,.76]),
}

def risk_grid(stage):
    from .adaptive_opt_coverage import make
    from itertools import product
    if stage not in FAMILIES:raise ValueError(stage)
    signal,caps=FAMILIES[stage]
    for tau,pace,B,w,k,risk,shape in product(caps,[0.,.5,1.],[.9,.98],
            [[2,6,4],[4,6,2],[1,1,1]],[4,6,8],[.25,.5,1.],['guard','joint','cond']):
        conditional=shape=='cond'
        feat='ca:floor:0.5' if shape!='cond' else 'ca:persist:0.5'
        yield make([6,12,20],w,B,k,64.,risk,feat,'first' if conditional else 'history',True,
            slack=0. if shape=='guard' else 1.,solver='exact' if conditional else 'mm',
            conditional=conditional,loss_signal=signal,loss_cap=tau,release=pace)

class RiskBudget:
    def __init__(self,specs):
        self.labels=np.array([s.get('loss_signal','off') for s in specs])
        self.active=np.any(self.labels!='off')
        self.cap=np.array([s.get('loss_cap',1.) for s in specs])
        self.release=np.array([s.get('release',0.) for s in specs])
        assert np.all((self.cap>=0)&(self.cap<=1)&(self.release>=0)&(self.release<=1))
        self.spent=np.zeros((len(specs),8));self.tight=np.zeros((len(specs),8),int)
        self.keys={key:np.flatnonzero(self.labels==key) for key in set(self.labels)}
    def bound(self,p,i,future):
        vals=costs(p)
        vals.update(off=0.,unit=1.)
        r=np.zeros(len(self.cap))
        for key,k in self.keys.items():r[k]=vals[key]
        r=np.clip(r,0.,1.)
        remaining=np.maximum(0,self.cap*(1-self.release*future)-self.spent[:,i])
        return np.divide(remaining,r,out=np.ones_like(r),where=r>0),r
    def debit(self,i,x,r):
        self.spent[:,i]+=r*x
        assert np.all(self.spent[:,i]<=self.cap+1e-10)
