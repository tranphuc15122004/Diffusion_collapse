"""Resample position noise only. Select candidates before looking at new seeds."""
from pathlib import Path
import numpy as np, csv,json,sys
from .adaptive_screen import dataset,archive,save
from .adaptive import simulate
from .fused_metrics import metrics,lower,groups,hits
def assess(stage_ids,dst):
    dst.mkdir(exist_ok=True)
    allrows=[];pool=[]
    for stage in stage_ids:
        d=Path('adaptive'+str(stage))
        rows=list(csv.DictReader((d/'grid.csv').open()))
        times=np.load(d/'values.npz')['times']
        for i,r in enumerate(rows):
            a=times[i]/max(1e-12,times[i].sum())
            r.update(stage=stage,peak_share=a.max(),peak_step=a.argmax(),effective=1/max(1e-12,a@a) if a.sum()>0 else 0)
            allrows.append(r)
            if r['gate']=='True' and r['positive']=='True' and r['peak_share']<=.80 and (a>=.10).sum()>=2:pool.append(r)
    dedup=list({r['law']:r for r in pool}.values())
    def count(rows):return dict(n=len(rows),law=len({x['law'] for x in rows}),paths=len({x['path'] for x in rows}),outcomes=len({x['outcome'] for x in rows}))
    summary=dict(all=count(allrows),passes=count([r for r in allrows if r['gate']=='True']),conditional=count([r for r in allrows if r['gate']=='True' and r['positive']=='True']),adaptive=count(pool))
    print(summary,flush=True);(dst/'counts.json').write_text(json.dumps(summary,indent=2))
    if not dedup:return
    bank=dataset()
    n=2048
    u=np.random.default_rng(42871).random((30,n,1,8))
    ctrl=np.array([[hits(y[0]),groups(y[0])*100/row['gold_count'],groups(b['tlc10'])*100/row['gold_count']] for _,row,y,b in bank])
    for r in dedup:
        obs=np.zeros((n,30,3))
        spec=json.loads(r['spec'])
        for j,(_,row,y,b) in enumerate(bank):
            _,w,_=simulate(row['stats'],[spec])
            branch=(u[j]>w[0].cumsum(0)[None,:-1]).sum(1)
            g=y[branch,np.arange(8)]
            obs[:,j]=metrics(g,b['egi'],y[0])[:,:3];obs[:,j,1]*=100/row['gold_count']
        m=obs.mean(1)
        a3=(lower(obs[:,:,0]-ctrl[:,0],12.5/30)>=-3)&(m[:,1]>ctrl[:,1].mean())
        dr=m[:,1]>ctrl[:,2].mean()+1e-10;eh=m[:,2]>1e-10
        r.update(trials=n,pass_rate=(a3&dr&eh).mean(),a3_rate=a3.mean(),rec_rate=dr.mean(),eh_rate=eh.mean())
        assert np.allclose(m.mean(0)*[12.5,1,1],[float(r[k]) for k in ['expAcc','expRec','expEH']],atol=.15)
    dedup.sort(key=lambda r:-r['pass_rate'])
    save(dst/'stress.csv',dedup)
    for r in dedup[:8]:print(r['stage'],r['i'],r['mode'],[round(float(r[k]),4) for k in ['acc','rec','eh','lo','expAcc','expRec','expEH','peak_share','pass_rate']])
    archive(dst)
if __name__=='__main__':assess(list(map(int,sys.argv[2:])),Path(sys.argv[1]))
