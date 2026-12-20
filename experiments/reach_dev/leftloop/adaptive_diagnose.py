"""Decompose equal-hit vs raw counts and inspect realized admission across seeds."""
import numpy as np
from pathlib import Path
from .adaptive_screen import read,save,archive,enc
from .fused_metrics import metrics,groups
from .adaptive_eos_screen import load,replay
from .adaptive import simulate
from .adaptive_screen import dataset
out=Path('adaptive_diag');out.mkdir(exist_ok=True)
rows=[];shares=[]
bank=load()
dev=dataset()
for phase in ['targets_adaptive1','targets_adaptive2','targets_adaptive3']:
    path=Path('lf19')/phase
    if phase=='targets_adaptive3' and (not (path/'progress.json').exists() or read(path/'progress.json')['state']!='DONE'):
        continue
    plan=read(path/'config.json')['plan']
    for a,spec in plan['arms'].items():
        measures=[]
        for k,z in enumerate(bank):
            j,x,steps,obs,_,_=z
            assert dev[k][0]==j
            if spec['mode']=='eos':
                _,_,w,q,_=replay(z,[spec]);prob=q[0]
            else:
                _,w,_=simulate(dev[k][1]['stats'],[spec])
                prob=1-w[0,0]
            seq=[];check=[]
            for s in [404,505,606]:
                folder=path/('direct404' if s==404 else 'cells')
                r=read(folder/f'{s}_{j:02}_{a}.json')
                e=read(Path('lf19/baselines/cells')/f'{s}_{j:02}_egi.json')
                ref=Path('round2/cells') if s!=606 else Path('lf19/fresh/cells')
                d=read(ref/f'{s}_{j:02}_det.json')
                assert r['id']==e['id']==d['id']==obs[1]['id']
                f=np.array(r['replay']['times']);g=enc(r['groups']);b=enc(e['groups']);det=enc(d['groups'])
                if spec['mode']=='eos' and not spec.get('spread'):
                    check.append(np.array(r['replay']['budget_used']))
                v=metrics(g[None,:],b,det)[0];delta=v[1]-groups(b)
                gold=r['gold_count']
                seq.append([delta,v[2],delta-v[2],100*delta/gold,100*v[2]/gold,100*(delta-v[2])/gold,
                    (f>=0).sum(),((g>=0)&(det<0)).sum(),((g<0)&(det>=0)).sum(),((g>=0)&(det>=0)&(g!=det)).sum(),
                    groups(g)-groups(det),v[3]])
            measures.append(seq)
            if check:
                shares.append(dict(arm=a,id=r['id'],mean404=prob.mean(),max_deviation=float(np.max(np.abs(np.stack(check)-prob))),min404=float(prob.min()),max404=float(prob.max())))
        m=np.stack(measures)
        for label,ix in [('404',[0]),('505',[1]),('606',[2]),('new',[1,2]),('three',[0,1,2])]:
            v=m[:,ix].mean(1)
            names=['dGroups','dEH','extraHitsTerm','dRecall','dRecallAtEqualHits','dRecallExtraHitsTerm','actions','rescued','lost','switched','dGroupsDet','dEHDet']
            rows.append(dict(arm=a,split=label,**dict(zip(names,v.mean(0))),win=int((v[:,1]>1e-10).sum()),loss=int((v[:,1]<-1e-10).sum())))
save(out/'decomposition.csv',rows);save(out/'admission.csv',shares)
for a in sorted(set(r['arm'] for r in shares)):
    part=[r for r in shares if r['arm']==a]
    print(a,'same across 24 draws',sum(r['max_deviation']<=1e-8 and r['max404']-r['min404']<=1e-8 for r in part),'of',len(part))
archive(out)
