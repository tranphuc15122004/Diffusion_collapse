"""Evaluate one stopping rule per draw from the full EOS-only prefix on DEV404."""
from pathlib import Path
import numpy as np
import hashlib,json,csv,tarfile,sys
from .adaptive_screen import dataset,save,archive,read,enc
from .adaptive_eos import grid,probes,Crossing,amount
from .fused_metrics import exact,lower,metrics,hits,groups
root=Path('lf19/eos404')
def load():
    bank=[]
    ver=read(root/'config.json')['ver']
    for j,row,y,refs in dataset():
        series=read(root/f'stats_{j:02}.json')
        assert series['id']==row['id']
        stats=np.array(series['series'])
        assert stats.shape==(32,8,5) and np.isfinite(stats).all()
        old=np.array(row['stats'])
        assert np.allclose(stats[:8,:,:2],old[:,:,:2],atol=1e-10)
        assert np.allclose(stats[:8,:,2],old[:,:,5],atol=1e-7)
        assert np.allclose(stats[:8,:,3],old[:,:,42:].sum(2),atol=1e-7)
        assert np.allclose(stats[:8,:,4],old[:,:,6],atol=1e-7)
        obs=[row['branches']['-1']]
        fire=[]
        for a,spec in probes().items():
            r=read(root/'direct404'/f'404_{j:02}_{a}.json')
            assert r['ver']==ver and r['spec']==spec
            assert all(row[k]==r[k] for k in ['id','revision','item_seed','nfe','gold_count','seed'])
            state=Crossing(spec)
            steps=np.full(8,-1)
            for t,frame in enumerate(stats):
                u,v,d,m,peak=frame.T
                q,_=state.step(t,v,np.zeros(8),d,m,peak)
                steps[u<q[0]]=t
            assert steps.tolist()==r['replay']['times']
            for i,t in enumerate(steps):
                for k in ['ids','order','groups','texts']:
                    if t<8:assert r[k][i]==row['branches'][str(t)][k][i]
                    if t>=0:assert r['order'][i][0]==t+1
            obs.append(r);fire.append(steps)
        bank.append((j,stats,np.array(fire),obs,np.array([enc(r['groups']) for r in obs]),refs))
    return bank

def replay(z,ss):
    if ss[0].get('spread'):
        from .adaptive_spread import replay as spread
        return spread(z,ss)
    if ss[0].get('ladder'):
        from .adaptive_records import replay as recorded
        assert all(s.get('ladder') for s in ss)
        return recorded(z,ss)
    j,x,steps,obs,y,b=z
    h=np.array([s['probe'] for s in ss])
    t=steps[h]
    u,ok,d,m,peak=x[t.clip(min=0),np.arange(8)].transpose(2,0,1)
    q=amount(ss,m.clip(0,1),d,peak)*(t>=0)
    index=(u<q)*(h[:,None]+1)
    f=np.where(index>0,t,-1)
    w=np.zeros((len(ss),len(y),8))
    w[:,0]=1-q
    w[np.arange(len(ss)),h+1]=q
    assert np.allclose(w.sum(1),1)
    return f,index,w,q,t

def screen(records=False,guard=False,spread=False):
    dest=Path('eos_spread' if spread else 'eos_guard' if guard else 'eos_records' if records else 'eos_screen')
    dest.mkdir(exist_ok=True)
    from .adaptive_records import grid as record_grid
    from .adaptive_eos import guard_grid
    from .adaptive_spread import grid as spread_grid
    bank=load();ss=list(spread_grid() if spread else guard_grid() if guard else record_grid() if records else grid());n=len(ss)
    base=np.zeros((30,3));x=np.zeros((n,30,6));ex=np.zeros((n,30,3));timing=np.zeros((n,32))
    actions=np.full((n,30,8),-1,dtype=np.int8)
    sig=[hashlib.sha256() for _ in ss]
    diag=[]
    for k,z in enumerate(bank):
        j,stats,steps,obs,y,b=z
        f,idx,w,q,t=replay(z,ss)
        for i,row in enumerate(w):sig[i].update(row.tobytes())
        actions[:,k]=f
        for h,ts in enumerate(steps):
            np.add.at(timing,(np.arange(n)[:,None],ts.clip(min=0)),w[:,h+1])
        gold=obs[1]['gold_count']
        base[k]=[hits(y[0]),100*groups(y[0])/gold,100*groups(b['tlc10'])/gold]
        g=y[idx,np.arange(8)]
        uniq,inv=np.unique(g,axis=0,return_inverse=True);inv=inv.reshape(-1)
        x[:,k,:4]=metrics(uniq,b['egi'],b['rcd05'])[inv]
        x[:,k,1]*=100/gold
        x[:,k,4]=metrics(uniq,b['v2'],y[0])[inv,2]
        x[:,k,5]=metrics(uniq,b['DeferredLeft-M'],y[0])[inv,2]
        uniq,inv=np.unique(w.reshape(n,-1),axis=0,return_inverse=True)
        ex[:,k]=exact(uniq.reshape(-1,len(y),8),y,b['egi'])[inv.reshape(-1)]
        ex[:,k,1]*=100/gold
        for i,spec in enumerate(probes().values()):
            v=metrics(y[i+1:i+2],b['egi'],y[0])[0]
            diag.append(dict(id=obs[1]['id'],probe=i,hits=v[0],recall=v[1]*100/gold,eh=v[2],
                switched=int(((y[i+1]!=y[0])&(y[i+1]>=0)&(y[0]>=0)).sum()),
                rescued=int(((y[i+1]>=0)&(y[0]<0)).sum()),lost=int(((y[i+1]<0)&(y[0]>=0)).sum()),
                times=steps[i].tolist()))
    save(dest/'probes.csv',diag)
    lo=lower(x[:,:,0]-base[:,0],12.5/30)
    ref=base.mean(0)
    rows=[]
    for i,s in enumerate(ss):
        m=x[i].mean(0);e=ex[i].mean(0)
        a=timing[i]/max(1e-12,timing[i].sum())
        gate=lo[i]>=-3 and m[1]>max(ref[1:])+1e-10 and m[2]>1e-10
        stable=e[1]>max(ref[1:])+1e-10 and e[2]>1e-10
        rows.append(dict(i=i,probe=s['probe'],family=s['gate'],acc=12.5*m[0],rec=m[1],eh=m[2],dR=m[1]-ref[2],lo=lo[i],
            vs05=m[3],vsv2=m[4],vsM=m[5],expAcc=e[0]*12.5,expRec=e[1],expEH=e[2],
            gate=bool(gate),stable=bool(stable),peak_share=a.max(),late=a[8:].sum(),avg_t=a@np.arange(32),
            fired=int((actions[i]>=0).sum()),law=sig[i].hexdigest()[:20],path=hashlib.sha256(actions[i].tobytes()).hexdigest()[:20],
            spec=json.dumps(s,sort_keys=True)))
    save(dest/'grid.csv',rows)
    np.savez_compressed(dest/'values.npz',obs=x,avg=ex,times=timing,base=base,actions=actions)
    pool={}
    for i in range(len(probes())):
        r=[a for a in rows if a['probe']==i];ok=[a for a in r if a['gate']]
        good=[a for a in ok if a['stable'] and a['peak_share']<=.8]
        print('probe',i,len(r),len(ok),len(good),flush=True)
        pool.update({a['law']:a for a in good})
    candidates=sorted(pool.values(),key=lambda a:-(min(a['expEH'],a['eh'])+.02*a['lo']+.01*a['expRec']))
    use=candidates[:48]
    for h in range(len(probes())):
        extras=[a for a in candidates if a['probe']==h][:3]
        use.extend([a for a in extras if a not in use])
    print('QUALIFIED',len(candidates),'stress',len(use),flush=True)
    u=np.random.default_rng(42871).random((30,2048,8))
    for r in use:
        scores=[]
        for j,z in enumerate(bank):
            _,_,_,obs,y,b=z
            _,_,w,q,t=replay(z,[ss[r['i']]])
            chosen=(u[j][:,None,:]>w[0].cumsum(0)[None,:-1]).sum(1)
            g=y[chosen,np.arange(8)]
            m=metrics(g,b['egi'],y[0])[:,:3];m[:,1]*=100/obs[1]['gold_count']
            scores.append(m)
        v=np.stack(scores,axis=1);avg=v.mean(1)
        assert np.allclose(avg.mean(0)*[12.5,1,1],[r['expAcc'],r['expRec'],r['expEH']],atol=.15)
        r['pass_rate']=float(((lower(v[:,:,0]-base[:,0],12.5/30)>=-3)&(avg[:,1]>max(ref[1:])+1e-10)&(avg[:,2]>1e-10)).mean())
    if use:
        use.sort(key=lambda a:-a['pass_rate'])
        save(dest/'stress.csv',use)
        for r in use[:6]:print(r['i'],r['spec'],r['pass_rate'],r['late'])
    archive(dest)

def lock(names,phase):
    assert phase.startswith('targets_adaptive') and phase[16:].isdigit()
    def choose(i):
        if i>=200000:
            return next(r for r in csv.DictReader(Path('eos_spread/stress.csv').open()) if int(r['i'])==i-200000)
        if i>=100000:
            return next(r for r in csv.DictReader(Path('eos_guard/stress.csv').open()) if int(r['i'])==i-100000)
        path=Path('eos_records' if i<0 else 'eos_screen')/'stress.csv'
        return next(r for r in csv.DictReader(path.open()) if int(r['i'])==(i if i>=0 else -i-1))
    choices={a:choose(i) for a,i in names.items()}
    assert all(r['gate']=='True' and r['stable']=='True' and float(r['peak_share'])<=.8 for r in choices.values())
    arms={a:dict(adaptive=True,**json.loads(r['spec'])) for a,r in choices.items()}
    dst=Path('lf19')/(phase+'_dev')
    (dst/'cells').mkdir(exist_ok=True,parents=True)
    ver=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('adaptive_eos.py').read_bytes()+(root/'config.json').read_bytes()).hexdigest()
    def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False))
    plan=dict(phase=phase,arms=arms,seeds=[505,606],partners=['rcd05','v2'],aggregate=dict(screen404=[404],new505=[505],new606=[606],three=[404,505,606]))
    write(dst/'config.json',dict(plan=dict(phase=dst.name,arms=arms,seeds=[404]),ver=ver))
    write(dst/'selection.json',choices)
    write(Path(phase+'.json'),plan)
    for z in load():
        j,_,_,obs,_,_=z
        for name,spec in arms.items():
            f,idx,w,q,t=replay(z,[spec])
            i=0
            r={k:obs[1][k] for k in ['id','revision','seed','nfe','item_seed','gold_count']}
            r.update(arm=name,spec=spec,ver=ver,replay=dict(times=f[i].tolist(),budget_used=q[i].tolist(),solver_gap=0.))
            for k in ['ids','texts','order','groups']:
                r[k]=[obs[h][k][d] for d,h in enumerate(idx[i])]
            write(dst/'cells'/f'404_{j:02}_{name}.json',r)
    with tarfile.open(phase+'_lock.tgz','w:gz') as f:
        f.add(dst);f.add(phase+'.json',arcname='plans/'+phase+'.json')
    print('LOCKED',arms,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:screen()
    elif sys.argv[1]=='records':screen(True)
    elif sys.argv[1]=='guard':screen(guard=True)
    elif sys.argv[1]=='spread':screen(spread=True)
    else:lock(json.loads(sys.argv[2]),sys.argv[1])
