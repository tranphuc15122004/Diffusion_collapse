"""Cross-check 404 replay, direct runs, paired inference and the selection gap."""
from pathlib import Path
import sys,csv,numpy as np
from .adaptive_screen import read,save,archive,enc
from .fused_metrics import metrics,draws

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def rankcorr(x,y):
    # Ranks with midranks for ties, without a scipy runtime dependency.
    def ranks(a):
        v=np.round(a,9)
        return (v[:,None]>v).sum(1)+.5*(v[:,None]==v).sum(1)
    a,b=map(ranks,(x,y))
    if not a.std() or not b.std():return None
    return np.corrcoef(a,b)[0,1]

def seed_gap(root,owners,obs,out):
    """Symmetric descriptive decomposition of the change in the EH margin.
    Cross-seed pairs change the hit count too. Never used as benchmark wins.
    """
    names=list(owners)
    vals=[]
    for j in range(30):
        def fetch(d,seed,arm):
            sub='direct404' if seed==404 and arm!='egi' else 'cells'
            x=read(d/sub/f'{seed}_{j:02}_{arm}.json')
            assert x['seed']==seed and x['arm']==arm
            return x['id'],enc(x['groups'])
        e={};g={}
        for s in (404,505,606):
            q,e[s]=fetch(root/'baselines',s,'egi')
            rows=[fetch(owners[name],s,name) for name in names]
            assert all(k==q for k,_ in rows)
            if s==404:id404=q
            assert id404==q
            g[s]=np.stack([v for _,v in rows])
        def gap(a,b):return metrics(g[a],e[b],e[b])[:,2]
        base=gap(404,404)
        per=[]
        for s in (505,606):
            new,ma,ref=gap(s,s),gap(s,404),gap(404,s)
            ca=(ma-base+new-ref)/2
            ce=(ref-base+new-ma)/2
            assert np.allclose(ca+ce,new-base)
            per.append(np.stack([base,new,new-base,ca,ce],axis=1))
        vals.append(np.mean(per,axis=0))
    v=np.stack(vals)
    entries=[]
    for i,name in enumerate(names+['mean']):
        x=v[:,i] if i<len(names) else v.mean(1)
        avg=x.mean(0)
        if i<len(names):
            assert np.allclose(avg[:2],[float(obs[tag,name]['dEH_egi']) for tag in ('screen404','current')])
        lo,hi=np.quantile(x[draws].mean(1),[.025,.975],axis=0)
        entries.append(dict(arm=name,dev=avg[0],new=avg[1],gap=avg[2],
                    method=avg[3],methodLo=lo[3],methodHi=hi[3],
                    egi=avg[4],egiLo=lo[4],egiHi=hi[4]))
    save(out/'seed_gap.csv',entries)

def run(n,start=10):
    out=Path(('ca_summary' if start==10 else 'redc_summary')+str(n));out.mkdir(exist_ok=True)
    base=Path('clock_report'+str(n));root=Path('lf19')
    names=[];sel={};partner={};owners={}
    for j in range(start,n+1):
        d=root/f'targets_adaptive{j}'
        cfg=read(d/'config.json');plan=cfg['plan'];k=len(plan['arms'])
        assert 'A100' in cfg['device'] and plan['seeds']==[505,606]
        assert read(d/'progress.json')==dict(state='DONE',phase=d.name,matched404=k*30,n=k*60,total=k*60)
        controls=read(d/'controls.json')
        assert len(controls)==90 and all(v['match'] for v in controls.values())
        names.extend(plan['arms']);sel.update(read(root/(d.name+'_dev')/'selection.json'))
        owners.update(dict.fromkeys(plan['arms'],d))
        for row in rows(d/'analysis/partners.csv'):
            if row['arm'] in plan['arms']:partner[row['set'],row['arm']]=row
    assert len(names)==len(set(names))==len(sel)
    obs={(r['split'],r['arm']):r for r in rows(base/'all.csv')}
    seed_gap(root,owners,obs,out)
    for name in names:
        z=obs['screen404',name]
        assert z['gate']=='True' and all(np.isclose(float(z[k]),float(sel[name][u]))
            for k,u in [('accuracy','acc'),('recall','rec'),('dEH_egi','eh'),('loAcc_det','lo')])
    counts=[];gap=[];short=[]
    for key in ['screen404','new505','new606','current','three']:
        batch=[obs[key,a] for a in names];short.extend(batch)
        ok=[r['arm'] for r in batch if r['gate']=='True']
        assert all(partner[key,a]['gate']==obs[key,a]['gate'] for a in names)
        counts.append(dict(split=key,n=len(batch),A3=sum(z['A3']=='True' for z in batch),
            recall=sum(float(z['dRec_tlc10'])>1.e-10 for z in batch),
            eh=sum(float(z['dEH_egi'])>1.e-10 for z in batch),
            triple=sum(partner[key,a]['triple_both']=='True' for a in names),gate=len(ok),passed='|'.join(ok)))
    for key in ('accuracy','recall','dEH_egi','loAcc_det'):
        a,b=[np.array([float(obs[tag,name][key]) for name in names]) for tag in ('screen404','current')]
        p=[float(sel[name]['pass_rate']) for name in names]
        e=[float(sel[name][{'accuracy':'expAcc','recall':'expRec','dEH_egi':'expEH','loAcc_det':'expLo'}[key]]) for name in names]
        gap.append(dict(metric=key,screen404=a.mean(),replication=b.mean(),gap=(b-a).mean(),
                        rank404=rankcorr(a,b),rankExpected=rankcorr(e,b),rankStress=rankcorr(p,b)))
    save(out/'counts.csv',counts);save(out/'replication.csv',gap);save(out/'arms.csv',short)
    save(out/'partners.csv',[partner[r['split'],r['arm']] for r in short])
    for f in ('duplicates','tokens','diagnostics','prompts'):
        save(out/(f+'.csv'),[r for r in rows(base/(f+'.csv')) if r['arm'] in names])
    archive(out);print(counts)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
