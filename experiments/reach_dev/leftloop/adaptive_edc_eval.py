"""DEV404-only: held-fixed timing priors, full occupancy metrics and numerical checks."""
from .adaptive_opt_screen import load
from .adaptive_opt_coverage import Coverage,history,update,replay,utility
from .adaptive_screen import save,archive,read
from .fused_metrics import exact,draws
from math import comb
from pathlib import Path
import numpy as np,sys,json

def occupancy(p,m):
    # p: method x draw x group. Uniform subset of m of the eight independent tapes.
    a=np.zeros((p.shape[0],m+1,p.shape[2]));a[:,0]=1.
    for i in range(8):
        a[:,1:]+=a[:,:-1]*(1-p[:,i,None,:])
    return (1-a[:,m]/comb(8,m)).sum(1)

def lexical(lex,w,feat):
    # At abstention use the same initial forecast for ALL rules for comparison.
    # Align columns across draws here only to measure token occupancy after replay.
    ids=np.unique(lex[:,:,:,0][lex[:,:,:,1]>0])
    p=np.zeros((len(w),8,len(ids)+1))
    for i in range(8):
        a=lex[:,i];local=np.unique(a[:,:,0][a[:,:,1]>0])
        ix=np.r_[np.searchsorted(ids,local),len(ids)]
        H=history(a,feat)
        p[:,i,ix]=w[:,:1,i]*H[0]+w[:,1:,i]@H[:31]
    return p

def numerical():
    rng=np.random.default_rng(32434);n=640
    a,b,c=rng.dirichlet(np.ones(9)*.3,size=(3,n))
    r=rng.random(n)*.85+.1;cap=r*rng.random(n)
    centre=cap*rng.random(n);d=a-b
    q=(1-r[:,None])*c+r[:,None]*b+centre[:,None]*d
    m=rng.choice([2,4,6,8],size=(n,1))
    alpha=rng.uniform(.05,40,n);cost=rng.uniform(0,.1,n)
    def score(x):
        return utility(q+(x-centre)[:,None]*d,m)-cost*x-(x-centre)**2/(2*alpha)
    mm=update(q,d,m,centre,alpha,cap,cost,np.zeros(n,bool))
    opt=update(q,d,m,centre,alpha,cap,cost,np.ones(n,bool))
    grid=np.max([score(cap*t) for t in np.linspace(0,1,501)],axis=0)
    gain=score(mm)-score(centre);err=grid-score(opt)
    assert gain.min()>-1e-10 and err.max()<1e-9 and (score(opt)>=score(mm)-1.e-9).all()
    assert np.allclose(mm[m[:,0]==2],opt[m[:,0]==2],atol=1e-9)
    rho=rng.uniform(.1,.95,n)
    def thin(x):
        return utility((q+(x-centre)[:,None]*d)*rho[:,None],m)/rho-cost*x-(x-centre)**2/(2*alpha)
    a1=update(q,d,m,centre,alpha,cap,cost,np.zeros(n,bool),rho)
    a2=update(q,d,m,centre,alpha,cap,cost,np.ones(n,bool),rho)
    gap=np.max([thin(cap*t) for t in np.linspace(0,1,501)],axis=0)-thin(a2)
    assert (thin(a1)>=thin(centre)-1.e-10).all() and gap.max()<1.e-9
    return dict(n=n,minGain=float(gain.min()),maxGridAdvantage=float(err.max()),
                thinningTests=n,thinningGridAdvantage=float(gap.max()))

def run(phase):
    arms=read(Path(phase+'.json'))['arms'];out=Path(phase+'_edc');out.mkdir(exist_ok=True)
    names=list(arms);specs=list(arms.values());n=len(names)
    ss=specs+[dict(s,distinct=2) for s in specs]+[dict(s,eta=0.,risk=0.) for s in specs]
    vals=[];checks=numerical();tests=0;maxflow=0;nonzero=[]
    for j,z in enumerate(load()):
        _,(x,lex,_),_,obs,y,b=z
        f,idx,w,cost,_=replay(z,ss)
        for h,name in enumerate(names):
            saved=read(Path('lf19')/(phase+'_dev')/'cells'/f'404_{j:02}_{name}.json')
            assert f[h].tolist()==saved['replay']['times']
            assert all(obs[t][k][i]==saved[k][i] for i,t in enumerate(idx[h]) for k in ['groups','ids','texts','order'])
            if j in [0,5,10,15,20,25]:
                state=Coverage([specs[h]]);live=np.ones(8,bool)
                for t,frame in enumerate(x):
                    u,v,d,m,p=frame.T
                    zz,_=state.step(t,v*live,np.zeros(8),d,m,p,lex=lex[t])
                    fired=(u<zz[0])&live
                    assert np.array_equal(fired,f[h]==t)
                    if t<31:
                        maxflow=max(maxflow,float(np.max(np.abs(state.flow[-1][0,live]-w[h,t+1,live]),initial=0)))
                    live&=~fired
                assert np.allclose(state.cdf[0],cost[h])
                tests+=8
        metrics=exact(w,y,b['egi']);metrics[:,:2]*=[12.5,100/obs[9]['gold_count']]
        labels=np.unique(y[y>=0])
        pg=np.einsum('nki,kig->nig',w,(y[:,:,None]==labels).astype(float))
        assert np.allclose(occupancy(pg,8)*100/obs[9]['gold_count'],metrics[:,1])
        tok=lexical(lex,w,'raw')
        v=[*metrics.T,occupancy(pg,4),occupancy(pg,8),occupancy(tok,4),occupancy(tok,8),1-w[:,0].mean(1)]
        vals.append(np.stack(v,axis=1))
        nonzero.append((np.abs(w[:n]-w[n:2*n]).sum(1)>.00001).sum(1))
    checks.update(onlineTapes=tests,reconstructed=30*8*n,maxFlowError=maxflow)
    assert maxflow<1e-8
    v=np.array(vals);rows=[]
    fields=['acc','rec','eh','correct4','correct8','token4','token8','mass']
    for i,name in enumerate(names):
        for tag,offset in [('own',0),('pair',n),('prior',2*n)]:
            p=v[:,i];delta=p-v[:,i+offset]
            lo,hi=np.quantile(delta[draws].mean(1),[.025,.975],axis=0)
            cur=p if not offset else delta
            rows.append(dict(arm=name,contrast=tag,**dict(zip(fields,cur.mean(0))),
                loEH=lo[2],hiEH=hi[2],changedVsPair=int(np.sum(nonzero,0)[i])))
    save(out/'ablation.csv',rows);(out/'checks.json').write_text(json.dumps(checks))
    archive(out);print(checks)
if __name__=='__main__':run(sys.argv[1])
