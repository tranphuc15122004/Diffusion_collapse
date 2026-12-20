"""DEV404-only, matched ablations and leave-one-token-tape-out sensitivity."""
from pathlib import Path
import csv,json,sys,numpy as np
from .adaptive_opt_screen import load,replay
from .adaptive_screen import save,archive
from .fused_metrics import exact,groups,hits,lower
from .adaptive_opt_coverage import Coverage,utility,update
from .adaptive_opt_ca import conditional_update,credit

def check_opt():
    rng=np.random.default_rng(414)
    n=500;dim=14
    U=rng.uniform(.05,.92,n);start=rng.random(n)*U;alpha=rng.uniform(.1,18,n)
    a,b,c=[rng.dirichlet(np.ones(dim)*.3,size=n)*rng.uniform(.25,1,(n,1)) for _ in range(3)]
    d=b-a;forecast=c*(1-U[:,None])+U[:,None]*a+start[:,None]*d
    k=rng.choice([4,6,8],size=(n,1));g=d.sum(1);slack=rng.choice([0.,.002,.01,1.],size=n)
    price=rng.choice([0.,.5,1.],size=n);tv=rng.uniform(0,.25,n)
    fee=tv-price*g
    def proj(x):
        bad=((x-start)*g < -slack)
        x[bad]=start[bad]-slack[bad]/g[bad]
        return x
    def obj(x):
        y=forecast+(x-start)[:,None]*d
        return utility(y,k)+price*y.sum(1)-tv*x-(x-start)**2/(2*alpha)
    mid=proj(update(forecast,d,k,start,alpha,U,fee,np.zeros(n,bool)))
    opt=proj(update(forecast,d,k,start,alpha,U,fee,np.ones(n,bool)))
    lo=proj(np.zeros(n));hi=proj(U.copy())
    best=np.max([obj(lo+(hi-lo)*f) for f in np.linspace(0,1,1001)],axis=0)
    advantage=float(np.max(best-obj(opt)));gain=float(np.min(obj(mid)-obj(start)))
    assert advantage<1.e-9 and gain>=-1.e-9 and np.all(obj(opt)>=obj(mid)-1.e-9)
    # Evaluate the normalized objective on a dense grid in the original x,
    # independently of the solver's fractional change of variable.
    h=forecast.sum(1)
    def cond_obj(x):
        y=forecast+(x-start)[:,None]*d
        mass=y.sum(1);z=(x-start)*h/mass
        return utility(y/mass[:,None],k)-fee*z-z*z/(2*alpha)
    def solve(flag):
        return conditional_update(forecast,d,k,start,alpha,U,fee,np.full(n,flag),slack)
    a1=solve(False);a2=solve(True)
    for x in (a1,a2):
        assert np.all((x>=-1.e-10)&(x<=U+1.e-10)&((x-start)*g>=-slack-1.e-10))
    grid=np.max([cond_obj(lo+(hi-lo)*f) for f in np.linspace(0,1,1001)],axis=0)
    gap=float(np.max(grid-cond_obj(a2)));gain2=float(np.min(cond_obj(a1)-cond_obj(start)))
    assert gap<1.e-9 and gain2>=-1.e-9 and np.all(cond_obj(a2)>=cond_obj(a1)-1.e-9)
    p=c.copy();p[::13]=0
    for signal in ('persist','prob','consensus'):
        full,shape,mass=[credit(p,'ca:'+prefix+signal+':0.5') for prefix in ('','shape_','mass_')]
        assert np.allclose(full,shape*mass.sum(1,keepdims=True))
    return dict(tests=n,denseAdvantage=advantage,minMMGain=gain,
                conditionalTests=n,conditionalAdvantage=gap,conditionalMinMMGain=gain2)

def evaluate(stages,sweep=False):
    from .adaptive_opt_screen import robust,stress
    folder=Path(('ca_sweep' if sweep else 'ca_review')+str(stages[0]));folder.mkdir(exist_ok=True)
    rows=[]
    for stage in stages:
        if sweep:
            root=Path(f'clock{stage}')
            z=np.load(root/'values.npz')
            good={}
            for r in csv.DictReader((root/'grid.csv').open()):
                if r['gate']!=r['stable'] or r['gate']!='True' or float(r['peak_share'])>.8:continue
                r.update(stage=stage,i=int(r['i']),minR=float(r['minR']),minEH=float(r['minEH']))
                good[r['law']]=r
            part=robust(list(good.values()),z['avg'],z['base'])
            assert len(part)==json.loads((root/'counts.json').read_text())['robust']
            rows.extend(part)
            continue
        path=Path(f'clock{stage}/stress.csv')
        for r in csv.DictReader(path.open()):
            r['stage']=stage;rows.append(r)
    assert rows
    specs=[json.loads(r['spec']) for r in rows]
    n=len(rows)
    # Matched control: remove only correctness, keep lexical alphabet, solver,
    # prior weights, temperature, drift cost and trust-region parameters.
    allspec=specs+[dict(s,feature='ca:shape_none:1' if s['feature'].startswith('ca:shape_')
                        else 'ca:none:1') for s in specs]+[dict(s,price=0.,slack=np.inf) for s in specs]+[dict(s,eta=0.) for s in specs]
    records=[];loo=[];changed=[]
    bank=load()
    for j,z in enumerate(bank):
        _,_,_,obs,y,b=z;gold=obs[9]['gold_count']
        f,idx,w,_,_=replay(z,allspec)
        m=exact(w,y,b['egi']);m[:,0]*=12.5;m[:,1]*=100/gold
        changed.append((f[:n]!=f[n:2*n]).sum(1))
        records.append(m.reshape(4,n,3))
        block=[]
        for i in range(8):
            Y=y.copy();E=b['egi'].copy();T=b['tlc10'].copy()
            Y[:,i]=-1;E[i]=-1;T[i]=-1
            z7=exact(w[:n],Y,E)
            z7[:,0]=(z7[:,0]-hits(Y[0]))*100/7
            z7[:,1]=(z7[:,1]-groups(T))*100/gold
            block.append(z7)
        loo.append(block)
    v=np.array(records);mean=v.mean(0);q=np.array(loo).transpose(2,1,0,3)
    lo=lower(q[:,:,:,0].reshape(-1,30),1/30).reshape(n,8)
    dr=q[:,:,:,1].mean(2);eh=q[:,:,:,2].mean(2)
    for i,r in enumerate(rows):
        assert np.allclose(mean[0,i],[float(r[key]) for key in ['expAcc','expRec','expEH']])
        for k,tag in enumerate(['raw','free','prior'],1):
            for col,x in zip('ARE',mean[0,i]-mean[k,i]):r[tag+col]=float(x)
        r.update(minTapeLo=lo[i].min(),minTapeR=dr[i].min(),minTapeEH=eh[i].min(),
            pass7=int(((lo[i]>=-3)&(dr[i]>0)&(eh[i]>0)).sum()),
            changed=int(np.array(changed)[:,i].sum()))
    save(folder/'contrast.csv',rows)
    summary=[]
    for stage in stages:
        part=[r for r in rows if r['stage']==stage]
        summary.append(dict(stage=stage,n=len(part),positiveR=sum(r['rawR']>1.e-10 for r in part),
            positiveEH=sum(r['rawE']>1.e-10 for r in part),positiveAll=sum(min(r['raw'+k] for k in 'ARE')>1.e-10 for r in part),
            all7=sum(r['pass7']==8 for r in part),top7=max([r['pass7'] for r in part],default=0)))
        if sweep:
            # Apply the extra gate BEFORE drawing any secondary position noise.
            keep=[r for r in part if r['pass7']==8 and min(r['raw'+k] for k in 'ARE')>1.e-10]
            summary[-1]['joint']=len(keep)
            best=sorted(keep,key=lambda r:(r['minTapeEH'],r['minTapeR'],r['minTapeLo']),reverse=True)[:8]
            if best:
                for r in best:
                    for key in ('expAcc','expRec','expEH'):r[key]=float(r[key])
                stress(bank,best,np.load(f'clock{stage}/values.npz')['base'])
                save(folder/f'stress{stage}.csv',best)
                print(stage,[(r['i'],r['pass_rate']) for r in best])
    save(folder/'summary.csv',summary);(folder/'checks.json').write_text(json.dumps(check_opt()))
    archive(folder);print(summary)
if __name__=='__main__':evaluate([int(i) for i in sys.argv[1:] if i!='--sweep'],'--sweep' in sys.argv)
