"""Numerical checks of the causal update, using 404 only."""
import json,numpy as np
from .adaptive_opt import Policy,grid,replay
from .adaptive_opt_screen import load
from pathlib import Path
def check(partial):
    bank=load(partial)
    rules=[list(grid(k))[i] for k,i in [(11,0),(12,22),(12,107),(13,57),(13,383),
        (15,754),(16,144),(17,528),(17,534),(18,78),(18,228)]]
    error=0.;violation=0.;n=0;terminal=0;reserve_error=0.
    for z in bank:
        j,(x,lex,K),_,obs,y,b=z
        f,idx,w,cost,_=replay(z,rules)
        full=Policy(rules)
        for t,frame in enumerate(x):
            _,v,d,m,p=frame.T
            full.step(t,v,np.zeros(8),d,m,p,kern=K)
        take=full.reserve & (full.area>=16.)
        assert np.all((full.cdf<=np.maximum(0,full.limit)+1e-10)|~full.reserve)
        terminal+=int(take.sum())
        reserve_error=max(reserve_error,float(np.max(np.abs(full.cdf[take]-full.limit[take]),initial=0)))
        for h,s in enumerate(rules):
            state=Policy([s]);live=np.ones(8,dtype=bool)
            for t,frame in enumerate(x):
                u,v,d,m,p=frame.T
                a,c=state.step(t,v*live,np.zeros(8),d,m,p,lex=lex[t])
                hit=u<a[0]
                assert np.array_equal(hit,f[h]==t)
                if t<31:
                    error=max(error,float(np.max(np.abs(state.flow[-1][0,live]-w[h,t+1,live]),initial=0)))
                live&=~hit
            assert np.allclose(state.cdf[0],cost[h])
            n+=8
        # Compare each optimized action with a dense grid for its exact state.
        for h,s in enumerate(rules):
            if s['eta']==0 or s['kind']=='reserve':continue
            _,_,prior,_,_=replay(z,[dict(s,eta=0.)])
            for i in [0,3]:
                mat=K[i];mix=np.eye(32)[0]
                for t in range(1,31):
                    x0=prior[0,t+1,i]
                    if x0==0:continue
                    q=w[h,t+1,i]
                    cumulative=w[h,1:t+1,i].sum()
                    drift=x[t,i,2]
                    cap=min(s['budget']-cumulative,(1-cumulative)*s['eps']/max(drift,1e-15))
                    direction=np.eye(32)[t]-np.eye(32)[0]
                    def obj(a):
                        agg=mix+a[:,None]*direction
                        return .5*((agg@mat)*agg).sum(1)+s['risk']*drift*a+(a-x0)**2/(2*s['eta']*x0)
                    violation=max(violation,float(obj(np.array([q]))[0]-obj(np.linspace(0,max(cap,0),501)).min()))
                    mix=mix+q*direction
    # Test the KL tilt including nearly saturated odds on a dense grid.
    grid_u=np.linspace(0,1,2001)
    for a in [1/6,1/4,8/9,9/10]:
        for tilt in np.linspace(-40,40,161):
            u=a*np.exp(-tilt)/(1-a+a*np.exp(-tilt))
            def value(v):
                return v*tilt+v*np.log(np.maximum(v,1e-300)/a)+(1-v)*np.log(np.maximum(1-v,1e-300)/(1-a))
            violation=max(violation,float(value(u)-value(grid_u).min()))
    assert error<1e-9 and violation<1e-8 and reserve_error<1e-9
    info=dict(paths=n,flowError=error,gridAdvantage=violation,klTests=644,
              reachedLast=terminal,terminalBudgetError=reserve_error)
    print(info)
    if not partial:Path('clockcheck.json').write_text(json.dumps(info))
if __name__=='__main__':
    import sys
    check('partial' in sys.argv)
