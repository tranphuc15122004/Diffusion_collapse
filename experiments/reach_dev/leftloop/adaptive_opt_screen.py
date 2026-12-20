"""Strict paired 404-only screen. Never expose branch outcomes to Policy."""
from pathlib import Path
import numpy as np, csv,json,hashlib,tarfile,sys
from .adaptive_screen import dataset,save,archive,read,enc
from .adaptive_opt import gram,grid,replay as previous_replay,Policy,spec
from . import adaptive_opt_coverage as coverage
from itertools import product
from .adaptive_eos_screen import load as previous
from .fused_metrics import metrics,hits,groups,exact,lower
root=Path('lf19/clock404')
def replay(z,ss):
    if ss[0].get('edc'):
        assert all(s.get('edc') for s in ss)
        return coverage.replay(z,ss)
    return previous_replay(z,ss)
def load(partial=False):
    old=previous()
    bank=[];checks=0
    ver=read(root/'config.json')['ver']
    for pos,(j,row,y0,refs) in enumerate(dataset()):
        if partial and not (root/f'stats_{j:02}.json').exists():continue
        r=read(root/f'stats_{j:02}.json');assert r['id']==row['id']
        x=np.array(r['series']);lex=np.array(r['lexical'])
        j_old,x_old,steps,old_obs,_,_=old[pos]
        assert j==j_old and np.allclose(x,x_old,atol=1e-8)
        obs=[row['branches'][str(t)] for t in range(-1,8)]
        assert np.all(x[1:8,:,1]==1) and np.all(x[31,:,1]==0)
        for t in range(8,31):
            a=read(root/'direct404'/f'404_{j:02}_force{t}.json')
            assert a['ver']==ver and a['spec']['force']==t and a['seed']==404 and a['id']==r['id']
            assert np.array_equal(a['replay']['times'],np.where(x[t,:,1],t,-1))
            obs.append(a)
        for h,v in enumerate(steps):
            for i,t in enumerate(v):
                assert all(obs[t+1][k][i]==old_obs[h+1][k][i] for k in ('order','ids','texts','groups')),(j,h,i,t)
                checks+=1
        y=np.stack([enc(a['groups']) for a in obs])
        z=j,(x,lex,gram(lex)),np.arange(31),obs,y,refs
        f,idx,w,_,_=replay(z,[next(grid(11))])
        ref=read(Path('lf19/targets_adaptive3/direct404')/f'404_{j:02}_SpreadFlatDrift.json')
        assert f[0].tolist()==ref['replay']['times']
        assert all(obs[h][k][i]==ref[k][i] for i,h in enumerate(idx[0]) for k in ['groups','ids','texts','order'])
        bank.append(z)
    print('Verified old actions',checks,'SpreadFlatDrift draws',len(bank)*8,flush=True)
    return bank

def stress(bank,rows,base):
    u=np.random.default_rng(42871).random((30,2048,8))
    for r in rows:
        scores=[];s=json.loads(r['spec'])
        for j,z in enumerate(bank):
            _,_,_,obs,y,b=z
            _,_,w,_,_=replay(z,[s])
            chosen=(u[j][:,None,:]>w[0].cumsum(0)[None,:-1]).sum(1)
            g=y[chosen,np.arange(8)]
            m=metrics(g,b['egi'],y[0])[:,:3];m[:,1]*=100/obs[9]['gold_count']
            scores.append(m)
        v=np.stack(scores,axis=1);avg=v.mean(1)
        assert np.allclose(avg.mean(0)*[12.5,1,1],[r['expAcc'],r['expRec'],r['expEH']],atol=.15)
        a3=(lower(v[:,:,0]-base[:,0],12.5/30)>=-3)&(avg[:,1]>base[:,1].mean()+1e-10)
        eh=avg[:,2]>1e-10;rec=avg[:,1]>base[:,2].mean()+1e-10
        r.update(pass_rate=float((a3&eh&rec).mean()),a3_rate=a3.mean(),eh_rate=eh.mean(),rec_rate=rec.mean())
    rows.sort(key=lambda r:-r['pass_rate'])

def robust_grid(stage):
    """Check sensitivity to the clock itself and to spending early vs late."""
    if stage>=22:
        yield from coverage.grid(stage)
    elif stage==19:
        for centre,gap,weights,scale,beta,B in product([9,10,11,12,13,14,15],[2,3,4,5,6],
                [[2,9,1],[3,8,1],[1,2,1],[1,1,1]],['std','range'],[1.,2.,4.],[.8,.9,.98]):
            yield spec([centre-gap,centre,centre+gap],weights,B,1.,.1,kind='relative',
                       signal='uncertainty',invtemp=beta,scale=scale)
    elif stage==20:
        for levels,weights,k,beta,B,cap in product([[6,12,16],[8,12,16],[8,12,18],[8,12,20],[6,12,20],[4,12,20]],
                [[2,9,1],[3,8,1],[4,6,2],[1,2,1]], [4,6,8,10,12,16],[1.,2.,3.],[.75,.85,.95],[.1,.4]):
            yield spec(levels,weights,B,1.,cap,k=k,kind='relative',
                       signal='uncertainty',invtemp=beta,scale='std')
    elif stage==21:
        # Neighbourhood of the only robust candidate from rounds 19 and 20.
        # Keep the evidence clock fixed. Probe flatter and sharper odds.
        for first,last,weights,beta,B in product([5,6,7],[18,19,20,21,22],
                [[4,6,2],[4,5,3],[3,6,3],[5,5,2],[3,7,2]], [.5,.75,1.,1.25,1.5],[.65,.7,.75,.8,.85,.9]):
            yield spec([first,12,last],weights,B,1.,.1,kind='relative',
                       signal='uncertainty',invtemp=beta,scale='std')
    else:
        yield from grid(stage)

def screen(stage):
    bank=load();ss=list(robust_grid(stage));n=len(ss)
    out=Path('clock'+str(stage));out.mkdir(exist_ok=True)
    base=np.zeros((30,3));x=np.zeros((n,30,5));ex=np.zeros((n,30,3))
    times=np.zeros((n,31));collision=np.zeros((n,30))
    actions=np.zeros((n,30,8),dtype=np.int8)
    sig=[hashlib.sha256() for _ in ss]
    for j,z in enumerate(bank):
        _,_,_,obs,y,b=z
        f,idx,w,_,_=replay(z,ss)
        for i,row in enumerate(w):sig[i].update(row.tobytes())
        actions[:,j]=f;times+=w[:,1:].sum(2)
        collision[:,j]=((w.sum(2)**2).sum(1)-(w*w).sum((1,2)))/56
        gold=obs[9]['gold_count']
        base[j]=[hits(y[0]),100*groups(y[0])/gold,100*groups(b['tlc10'])/gold]
        g=y[idx,np.arange(8)]
        uniq,inv=np.unique(g,axis=0,return_inverse=True);inv=inv.reshape(-1)
        x[:,j,:4]=metrics(uniq,b['egi'],b['rcd05'])[inv];x[:,j,1]*=100/gold
        x[:,j,4]=metrics(uniq,b['v2'],y[0])[inv,2]
        active=np.flatnonzero(w.sum((0,2))>0)
        sub=w[:,active]
        uq,inv=np.unique(sub.reshape(n,-1),axis=0,return_inverse=True)
        ex[:,j]=exact(uq.reshape(-1,len(active),8),y[active],b['egi'])[inv.reshape(-1)]
        ex[:,j,1]*=100/gold
    lo=lower(x[:,:,0]-base[:,0],12.5/30)
    ref=base.mean(0)
    rows=[]
    for i,s in enumerate(ss):
        m=x[i].mean(0);e=ex[i].mean(0)
        t=times[i]/max(1e-12,times[i].sum())
        gate=lo[i]>=-3 and m[1]>max(ref[1:])+1e-10 and m[2]>1e-10
        stable=e[1]>max(ref[1:])+1e-10 and e[2]>1e-10
        dr=ex[i,:,1]-base[:,2];dh=ex[i,:,2]
        rows.append(dict(i=i,acc=12.5*m[0],rec=m[1],eh=m[2],dR=m[1]-ref[2],lo=lo[i],
            vs05=m[3],vsv2=m[4],expAcc=e[0]*12.5,expRec=e[1],expEH=e[2],
            gate=bool(gate),stable=bool(stable),peak_share=t.max(),collision=collision[i].mean(),avg_t=t@np.arange(31),
            fired=int((actions[i]>=0).sum()),minR=(dr.sum()-dr.max())/29,minEH=(dh.sum()-dh.max())/29,
            law=sig[i].hexdigest()[:20],path=hashlib.sha256(actions[i].tobytes()).hexdigest()[:20],
            spec=json.dumps(s,sort_keys=True)))
    save(out/'grid.csv',rows)
    np.savez_compressed(out/'values.npz',obs=x,avg=ex,times=times,base=base,actions=actions,collision=collision)
    good=[r for r in rows if r['gate'] and r['stable'] and r['peak_share']<=.80]
    laws=list({r['law']:r for r in good}.values())
    summary=dict(stage=stage,n=n,passed=sum(r['gate'] for r in rows),conditional=sum(r['stable'] for r in rows),
                 eligible=len(good),unique=len(laws),loo=int(sum(min(r['minR'],r['minEH'])>0 for r in laws)))
    print(summary,flush=True);(out/'counts.json').write_text(json.dumps(summary))
    def score(r):return min(r['eh'],r['expEH'])+.02*r['lo']+.03*(r['expAcc']-71)+.02*(r['expRec']-8)
    best=sorted(laws,key=score,reverse=True)[:22]
    if stage>=19:
        best=robust(laws,ex,base)
        summary['robust']=len(best)
        if stage in (30,31):
            original=read(Path('lf19/targets_adaptive7_dev/selection.json'))
            targets={key:max(float(original[n][key]) for n in ('Hist6','Distinct90'))
                     for key in ('expLo','expAcc','expRec','expEH')}
            best=[r for r in best if all(r[key]>=v for key,v in targets.items())]
            summary['dominatesParents']=len(best)
        (out/'counts.json').write_text(json.dumps(summary))
        best=best[:22]
    if stage==11:best.append(rows[0])
    if best:
        stress(bank,best,base)
        save(out/'stress.csv',best)
        for r in best[:4]:print(r['i'],[round(float(r[k]),4) for k in ['acc','rec','eh','lo','expAcc','expRec','expEH','pass_rate']],r['spec'])
    archive(out)

def robust(laws,ex,base):
    if not laws:return []
    idx=[r['i'] for r in laws]
    lo=lower(ex[idx,:,0]-base[:,0],12.5/30)
    for r,v in zip(laws,lo):r['expLo']=float(v)
    keep=[r for r in laws if r['expLo']>=-3 and min(r['minR'],r['minEH'])>1e-10]
    return sorted(keep,key=lambda r:(r['minEH'],r['minR'],r['expLo']),reverse=True)

def sensitivity(last):
    rows=[];out=Path('clock_sensitivity');out.mkdir(exist_ok=True)
    for k in range(11,last+1):
        stage=Path(f'clock{k}')
        values=np.load(stage/'values.npz')
        eligible=[r for r in csv.DictReader((stage/'grid.csv').open())
                  if r['gate']==r['stable']=='True' and float(r['peak_share'])<=.8]
        for r in eligible:
            r['i']=int(r['i'])
            for key in ['minR','minEH']:r[key]=float(r[key])
        n=len(robust(eligible,values['avg'],values['base']))
        rows.append(dict(stage=k,eligible=len(eligible),expectedA3=sum(r['expLo']>=-3 for r in eligible),
                   bestLower=max((r['expLo'] for r in eligible),default=None),robust=n))
    save(out/'sensitivity.csv',rows);archive(out)

def lock(phase,choices):
    assert phase.startswith('targets_adaptive') and phase[16:].isdigit()
    def choose(key):
        stage,i=key
        rows=csv.DictReader((Path('clock'+str(stage))/'stress.csv').open())
        return next(r for r in rows if int(r['i'])==i)
    chosen={a:choose(k) for a,k in choices.items()}
    if any('loss_signal' in json.loads(r['spec']) for r in chosen.values()):
        from .adaptive_risk_pick import eligible
        assert all(eligible(r) for r in chosen.values())
        assert len({r['path'] for r in chosen.values()})==len(chosen)
    assert all(r['gate']=='True' and r['stable']=='True' and float(r['peak_share'])<=.8 for r in chosen.values())
    assert all(int(choices[name][0])<19 or (float(r['expLo'])>=-3 and min(float(r['minR']),float(r['minEH']))>0)
               for name,r in chosen.items())
    arms={a:dict(adaptive=True,**json.loads(r['spec'])) for a,r in chosen.items()}
    dst=Path('lf19')/(phase+'_dev')
    (dst/'cells').mkdir(exist_ok=True,parents=True)
    ver=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('adaptive_opt.py').read_bytes()+
                       Path(coverage.__file__).read_bytes()+Path(__file__).with_name('adaptive_opt_ca.py').read_bytes()+
                       Path(coverage.__file__).with_name('adaptive_opt_risk.py').read_bytes()+
                       (root/'config.json').read_bytes()).hexdigest()
    def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False))
    plan=dict(phase=phase,arms=arms,seeds=[505,606],partners=['rcd05','v2'],aggregate=dict(screen404=[404],new505=[505],new606=[606],three=[404,505,606]))
    if Path(phase+'.json').exists():assert read(Path(phase+'.json'))==plan
    write(dst/'config.json',dict(plan=dict(phase=dst.name,arms=arms,seeds=[404]),ver=ver))
    write(dst/'selection.json',chosen);write(Path(phase+'.json'),plan)
    for z in load():
        j,_,_,obs,_,_=z
        f,idx,w,q,_=replay(z,list(arms.values()))
        for i,(name,spec) in enumerate(arms.items()):
            r={k:obs[9][k] for k in ['id','revision','seed','nfe','item_seed','gold_count']}
            r.update(arm=name,spec=spec,ver=ver,replay=dict(times=f[i].tolist(),budget_used=q[i].tolist(),solver_gap=0.))
            for k in ['ids','texts','order','groups']:
                r[k]=[obs[h][k][d] for d,h in enumerate(idx[i])]
            write(dst/'cells'/f'404_{j:02}_{name}.json',r)
    with tarfile.open(phase+'_lock.tgz','w:gz') as ar:
        ar.add(dst);ar.add(phase+'.json',arcname='plans/'+phase+'.json')
    print('LOCKED',arms)
if __name__=='__main__':
    if sys.argv[1]=='probe':load(True)
    elif sys.argv[1]=='sensitivity':sensitivity(int(sys.argv[2]))
    elif sys.argv[1]=='lock':lock(sys.argv[2],json.loads(sys.argv[3]))
    else:
        for stage in sys.argv[1:]:screen(int(stage))
