"""Paired ablation for a one-intervention decoder, scored on Colab.
Disabling a last opportunity recovers Det for late-only trajectories. Disabling
early opportunities does not in general admit the same reconstruction.
"""
import csv,json,tarfile,sys
from pathlib import Path
import numpy as np
from .fused_metrics import metrics,hits,groups,draws
root=Path('lf19')
read=lambda p:json.loads(p.read_text())
enc=lambda g:np.array([-1 if v is None else int(v) for v in g])
out=root/'deadline_effect'
out.mkdir(exist_ok=True)
def write(name,rows):
    with (out/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def analyze(a,folder):
    ablations=[];effects=[];exposures=[]
    for s in [404,505,606]:
        items=[]
        for i in range(30):
            def fetch(d,k):
                return read(d/f'{s}_{i:02}_{k}.json')
            loc=root/folder
            r=fetch(loc/('direct404' if s==404 else 'cells'),a)
            d=fetch((root/'fresh' if s==606 else Path('round2'))/'cells','det')
            e=fetch(root/'baselines/cells','egi')
            t=fetch(root/'baselines/cells','tlc10')
            assert all(all(r[k]==v[k] for v in [d,e,t]) for k in ['id','gold_count','revision','item_seed','nfe'])
            f=np.array(r['replay']['times'])
            assert set(f)<=set([-1,1,2,7])
            trace=np.array(r['fused_trace'])
            assert trace.shape==(32,8,3) and np.all(trace[:,:,1].sum(0)<=1)
            assert np.array_equal(f,np.where(trace[:,:,1].sum(0),trace[:,:,1].argmax(0),-1))
            assert np.all(trace[:,:,2]<=.9+1e-9)
            for k in ['order','ids','texts','groups']:
                assert all(r[k][b]==d[k][b] for b in range(8) if f[b]==-1),(s,i,k)
            det=enc(d['groups']);full=enc(r['groups']);egi=enc(e['groups'])
            gold=r['gold_count'];tlc=100*groups(enc(t['groups']))/gold
            no=np.where(f==7,det,full)
            if s==404:
                bank=read(root/'bank404/records'/f'{i:02}.json')
                assert np.array_equal(no,enc([bank['branches'][str(k if k in [1,2] else -1)]['groups'][b] for b,k in enumerate(f)]))
            def score(g):
                m=metrics(g[None,:],egi,det)[0]
                return np.array([m[0]*12.5,100*m[1]/gold,m[2],100*m[1]/gold-tlc,
                    m[1],int(m[1]==1 and m[0]>=2),int(m[0]==0)])
            # Masks are immutable after the first action. These are paired direct contrasts.
            steps=np.array([[(f==k).sum(),((f==k)&(det<0)&(full>=0)).sum(),
                             ((f==k)&(det>=0)&(full<0)).sum(),((f==k)&(full>=0)&(det>=0)&(full!=det)).sum()]
                         for k in [-1,1,2,7]])
            items.append((r['id'],np.stack([score(g) for g in [det,no,full]]),steps))
        items.sort(key=lambda x:x[0])
        scores=np.stack([z[1] for z in items])
        exposures.append((s,scores,np.stack([z[2] for z in items])))
    for tag,seeds in [('404',[404]),('505',[505]),('606',[606]),('new',[505,606]),('three',[404,505,606])]:
        v=np.stack([x for s,x,_ in exposures if s in seeds]).mean(0)
        counts=np.stack([x for s,_,x in exposures if s in seeds]).sum((0,1))
        for j,policy in enumerate(['Det','no_deadline','full']):
            x=v[:,j].mean(0)
            ablations.append(dict(set=tag,arm=a,variant=policy,acc=x[0],rec=x[1],eh=x[2],dR=x[3],groups=x[4],repeat_pct=100*x[5],zero_pct=100*x[6]))
        x=v[:,2]-v[:,1]
        line=dict(set=tag,arm=a,unchanged=int(counts[0,0]))
        for step,c in zip([1,2,7],counts[1:]):
            line.update({f't{step}_{k}':int(val) for k,val in zip(['fired','rescue','loss','switched_group'],c)})
        for k,nm in enumerate(['acc','rec','eh']):
            lo,hi=np.quantile(x[draws,k].mean(1),[.025,.975])
            line.update({nm:x[:,k].mean(),nm+'_lo':lo,nm+'_hi':hi})
        effects.append(line)
    write(folder+'_ablation.csv',ablations)
    write(folder+'_effects.csv',effects)
    print(a,'verified no-action controls and online action traces',flush=True)
analyze('DeferredLeft','targets_fused3')
if (root/'targets_majority3/progress.json').exists() and read(root/'targets_majority3/progress.json')['state']=='DONE':
    analyze('DeferredLeft-M','targets_majority3')
with tarfile.open('deadline_effect.tgz','w:gz') as f:f.add(out,arcname='deadline_effect')
