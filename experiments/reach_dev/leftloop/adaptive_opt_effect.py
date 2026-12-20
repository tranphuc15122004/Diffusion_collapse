"""404 only. Intervene on the *allocation rule*, not on any final answer.
Control for the reference prior and measure true answer collisions by integrating
the independent hazards conditional on fixed matched token tapes.
"""
import numpy as np,json,sys
from pathlib import Path
from .adaptive_opt import grid,replay
from .adaptive_opt_screen import load
from .adaptive_screen import save,archive,read
from .fused_metrics import exact,draws
def paired_dot(p):
    return ((p.sum(axis=0)**2).sum()-(p**2).sum())/56

def analyze(phase):
    out=Path(phase+'_proxy');out.mkdir(exist_ok=True)
    arms=read(Path(phase+'.json'))['arms']
    rules={'SpreadFlatDrift':next(grid(11)),**arms}
    for name,s in arms.items():
        if s['eta']>0:rules[name+'_prior']=dict(s,eta=0.,risk=0.)
        if s['kind']=='relative':rules[name+'_prior']=dict(s,invtemp=0.)
    names=list(rules);ss=list(rules.values());rows=[];mat=[]
    bank=load()
    for j,z in enumerate(bank):
        _,(_,lex,gram),_,obs,y,b=z
        _,_,w,_,_=replay(z,ss)
        # time index 0 in the kernel is the proxy for abstention.
        assert np.all(w[:,1]==0)
        k=np.concatenate([w[:,:1],w[:,2:]],axis=1)
        proxy=np.einsum('nti,itj,nji->n',k,gram[:,:31,:31],k)/8
        levels=np.unique(y[y>=0])
        group=np.einsum('nki,kig->nig',w,(y[:,:,None]==levels).astype(float))
        success=group.sum(2,keepdims=True)
        both=np.array([paired_dot(g) for g in success])
        equal=np.array([paired_dot(g) for g in group])
        time=np.array([paired_dot(p.T) for p in w])
        expected=exact(w,y,b['egi'])
        expected[:,0]*=12.5;expected[:,1]*=100/obs[9]['gold_count']
        for i,a in enumerate(names):
            rows.append(dict(id=obs[9]['id'],arm=a,Ptime=time[i],proxy=proxy[i],bothCorrect=both[i],
              sameGroup=equal[i],differentCorrect=both[i]-equal[i],acc=expected[i,0],rec=expected[i,1],eh=expected[i,2]))
        mat.append(np.column_stack([time,proxy,both,equal,both-equal,expected]))
    save(out/'questions.csv',rows)
    mat=np.stack(mat)
    cols=['time','proxy','bothCorrect','sameGroup','differentCorrect','acc','rec','eh']
    table=[];diffs=[]
    for i,a in enumerate(names):
        v=mat[:,i].mean(0)
        table.append(dict(arm=a,**dict(zip(cols,v)),sameGivenCorrect=v[3]/v[2]))
        for control in ['SpreadFlatDrift',a+'_prior']:
            if control not in names or a==control:continue
            d=mat[:,i]-mat[:,names.index(control)]
            lo,hi=np.quantile(d[draws].mean(1),[.025,.975],axis=0)
            diffs.append(dict(arm=a,control=control,**{c+suffix:val for j,c in enumerate(cols) for suffix,val in [('',d[:,j].mean()),('Lo',lo[j]),('Hi',hi[j])]}))
    save(out/'summary.csv',table);save(out/'pairs.csv',diffs);archive(out)
    for r in table:print(r['arm'],[round(float(r[k]),4) for k in ['time','proxy','sameGivenCorrect','acc','rec','eh']])
if __name__=='__main__':analyze(sys.argv[1])
