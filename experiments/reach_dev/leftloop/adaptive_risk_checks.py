"""Pathwise ledger checks on the complete 404 bank, independent of screening."""
import numpy as np
from pathlib import Path
import json,sys
from .adaptive_screen import archive,save,read
from .adaptive_opt_screen import load,replay
from .adaptive_opt_coverage import Coverage,history
from .adaptive_opt_risk import costs

def audit(phase):
    names=read(Path(phase+'.json'))['arms']
    ss=list(names.values())
    root=Path('lf19')/phase
    out=Path(phase+'_risk');out.mkdir(exist_ok=True)
    null=[dict(s,loss_signal='off',release=0.,loss_cap=1.) for s in ss]
    zero=[dict(s,loss_signal='unit',release=1.,loss_cap=0.) for s in ss]
    loose=[dict(s,loss_cap=1.,release=0.) for s in ss]
    tests=0;worst=0.;diag=[]
    for j,z in enumerate(load()):
        _,(x,lex,_),_,_,y,_=z
        f,_,w,_,_=replay(z,ss)
        off=replay(z,null)[2];wide=replay(z,loose)[2]
        assert np.allclose(off,wide,atol=1.e-11,rtol=0.)
        assert np.all(replay(z,zero)[2][:,0]==1)
        for a,(name,s) in enumerate(names.items()):
            r=read(root/'direct404'/f'404_{j:02}_{name}.json')
            assert np.array_equal(r['replay']['times'],f[a])
            for i in range(8):
                prefix=0.;spend=0.;mass=0.;logged=0.
                for t in range(31):
                    if t and x[t,i,1]:prefix+=1-(1-np.clip(x[t,i,3],0,1))**8
                    dt=w[a,t+1,i]
                    if dt>0:
                        v=history(lex[:t+1,i], 'ca:none:1')
                        signal=costs(v)[s['loss_signal']]
                        spend+=dt*signal
                        future=sum(v for v,k in zip(s['weights'],s['levels']) if k>prefix)/sum(s['weights'])
                        assert spend<=s['loss_cap']*(1-s['release']*future)+1.e-9
                    if f[a,i]<0 or t<=f[a,i]:
                        logged=spend
                        assert abs(r['fused_trace'][t][i][0]*(1-mass)-dt)<1.e-9
                    mass+=dt
                assert abs(mass+w[a,0,i]-1)<1.e-9
                err=abs(logged-r['loss_budget']['spent'][i]);worst=max(err,worst)
                assert err<1.e-9
                tests+=1
                actual=np.dot(w[a,:,i],(y[0,i]>=0)&(y[:,i]<0))
                diag.append((name,spend,actual,mass))
    checks=dict(trajectories=tests,maxDebitError=worst,zeroAndLoose=True)
    (out/'checks.json').write_text(json.dumps(checks))
    rows=[]
    for name in names:
        a=np.array([r[1:] for r in diag if r[0]==name])
        rows.append(dict(arm=name,cap=names[name]['loss_cap'],meanSpend=a[:,0].mean(),
             maxSpend=a[:,0].max(),harm=a[:,1].mean(),intervene=a[:,2].mean()))
    save(out/'budget.csv',rows)
    effects=[]
    for name in [*names,'GuardFloor']:
        p=root if name in names else Path('lf19/targets_adaptive10')
        for tag,seeds in [('screen404',[404]),('new505',[505]),('new606',[606]),('current',[505,606]),('three',[404,505,606])]:
            total=loss=rescue=diff=fired=0
            for seed in seeds:
                folder=Path('round2') if seed!=606 else Path('lf19/fresh')
                for j in range(30):
                    det=read(folder/'cells'/f'{seed}_{j:02}_det.json')
                    z=read(p/('direct404' if seed==404 else 'cells')/f'{seed}_{j:02}_{name}.json')
                    assert z['id']==det['id'] and z['item_seed']==det['item_seed']
                    if name in names:assert max(z['loss_budget']['spent'])<=names[name]['loss_cap']+1e-9
                    for a,b,t in zip(z['groups'],det['groups'],z['replay']['times']):
                        if t<0:assert a==b
                        fired+=int(t>=0);total+=1
                        loss+=int(a is None and b is not None)
                        rescue+=int(a is not None and b is None)
                        diff+=int(a is not None and b is not None and a!=b)
            effects.append(dict(arm=name,split=tag,n=total,fired=fired,loss=loss,rescue=rescue,switch=diff,
                loss100=100*loss/fired if fired else None,rescue100=100*rescue/fired if fired else None))
    save(out/'damage.csv',effects);archive(out);print(checks)
if __name__=='__main__':audit(sys.argv[1])
