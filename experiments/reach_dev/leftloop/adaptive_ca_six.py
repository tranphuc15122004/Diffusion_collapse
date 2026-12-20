"""Independent six-seed cross-check and paired confidence intervals on Colab."""
from pathlib import Path
import numpy as np
from .adaptive_ca_extend import locked,root,phase,read
from .adaptive_screen import enc,save,archive
from .fused_metrics import metrics,draws,groups

def run():
    plan=locked();path=root/phase
    cfg=read(path/'config.json');assert cfg['plan']==plan and 'A100' in cfg['device']
    assert read(path/'progress.json')['state']=='DONE'
    control=read(path/'controls.json')
    assert len(control)==90 and all(v['match'] for v in control.values())
    assert len(list((root/'v2fill707/cells').glob('707_*_v2.json')))==30
    audit=read(path/'analysis/audit.json')
    out=Path('ca_six');out.mkdir(exist_ok=True)
    rows=[];actions=[];by_prompt=[]
    names=list(plan['arms'])
    refs=['det','egi','tlc10','rcd05','v2']
    scores={}
    for s in plan['aggregate']['all']:
        d=Path('cells') if s in (101,202) else Path('round2/cells') if s in (404,505) else root/'fresh/cells'
        ref=d if s in (101,202) else root/'baselines/cells'
        partner=root/'v2fill707/cells' if s==707 else root/'v2fill/cells' if s==606 else d
        for j in range(30):
            def get(folder,name):return read(folder/f'{s}_{j:02}_{name}.json')
            det,e,t,r,v=[get(f,a) for f,a in zip((d,ref,ref,d,partner),refs)]
            for name in names:
                actual=path if s in plan['seeds'] else root/plan['sources'][name]
                z=get(actual/('direct404' if s==404 else 'cells'),name)
                assert all(all(y[k]==det[k] for k in ('revision','item_seed','id','nfe','seed','gold_count')) for y in (e,t,r,v,z))
                assert z['nfe']==32 and z['spec']==plan['arms'][name]
                f=np.array(z['replay']['times']);trace=np.array(z['fused_trace'])
                assert trace.shape==(32,8,3) and (trace[:,:,1].sum(0)<=1).all()
                assert np.array_equal(f,np.where(trace[:,:,1].sum(0),trace[:,:,1].argmax(0),-1))
                for i,step in enumerate(f):
                    if step==-1:assert all(z[k][i]==det[k][i] for k in ('texts','groups','order','ids'))
                    else:
                        assert z['order'][i][0]==step+1
                        mask=np.array(det['order'][i])<=step
                        assert np.array_equal(np.array(det['ids'][i])[mask],np.array(z['ids'][i])[mask])
                g,h,l,eg,rc,v2=[enc(y['groups']) for y in (z,det,t,e,r,v)]
                m=metrics(g[None,:],eg,h)[0];p=metrics(g[None,:],rc,v2)[0]
                gold=z['gold_count']
                scores[s,j,name]=np.array([m[0]*12.5,m[1]*100/gold,(m[0]-(h>=0).sum())*12.5,
                      (m[1]-groups(h))*100/gold,(m[1]-groups(l))*100/gold,m[2],p[2],p[3]])
                actions.append(dict(seed=s,arm=name,prompt=z['id'],fired=int((f>=0).sum()),
                    rescue=int(((g>=0)&(h<0)).sum()),loss=int(((g<0)&(h>=0)).sum()),
                    switch=int(((g>=0)&(h>=0)&(g!=h)).sum())))
    for tag,seeds in dict(current=plan['seeds'],**plan['aggregate']).items():
        for name in names:
            v=np.array([[scores[s,j,name] for s in seeds] for j in range(30)]).mean(1)
            avg=v.mean(0);lo,hi=np.quantile(v[draws].mean(1),[.025,.975],axis=0)
            a=audit[tag]['pairs'][name]
            assert np.allclose([avg[2],lo[2],avg[4],avg[5],avg[6],avg[7]],[100*a['det']['acc'][0],100*a['det']['acc'][1],
                  100*a['tlc10']['rec'][0],a['egi']['eq'][0],a['rcd05']['eq'][0],a['v2']['eq'][0]])
            A3=lo[2]>=-3 and avg[3]>0
            loo=(v.sum(0)-v)/29
            rows.append(dict(split=tag,arm=name,acc=avg[0],recall=avg[1],dAcc=avg[2],loAcc=lo[2],hiAcc=hi[2],
                    dRecDet=avg[3],A3=A3,dRec=avg[4],loRec=lo[4],hiRec=hi[4],dEH=avg[5],loEH=lo[5],hiEH=hi[5],
                    dEHrcd05=avg[6],dEHv2=avg[7],gate=A3 and min(avg[4],avg[5])>1.e-10,
                    minDropEH=loo[:,5].min(),maxDropEH=loo[:,5].max(),minDropRec=loo[:,4].min()))
            for j,line in enumerate(v):
                by_prompt.append(dict(split=tag,arm=name,prompt=get_prompt(actions,name,j),
                    dAcc=line[2],dRec=line[4],dEH=line[5]))
    save(out/'results.csv',rows);save(out/'actions.csv',actions);save(out/'prompts.csv',by_prompt)
    freeze_actions=[]
    for tag,seeds in dict(current=plan['seeds'],**plan['aggregate']).items():
        for name in names:
            chosen=[z for z in actions if z['arm']==name and z['seed'] in seeds]
            freeze_actions.append(dict(split=tag,arm=name,draws=len(chosen)*8,
                **{key:sum(z[key] for z in chosen) for key in ('fired','rescue','loss','switch')}))
    save(out/'effects.csv',freeze_actions);archive(out)
    print('Verified',len(scores)*8,'direct draws')
def get_prompt(actions,name,j):
    return [r['prompt'] for r in actions if r['arm']==name and r['seed']==101][j]
if __name__=='__main__':run()
