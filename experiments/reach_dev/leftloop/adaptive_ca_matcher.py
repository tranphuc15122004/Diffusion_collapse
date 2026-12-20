"""Post-hoc sensitivity on six DEV seeds. Never edits the official matcher."""
from pathlib import Path
import numpy as np,json
from src.metrics.knowledge import match_coverageqa_group as match
from .adaptive_screen import enc,save,archive,read
from .fused_metrics import metrics,draws,groups
from .adaptive_ca_extend import phase,root

def main():
    out=Path('ca_matcher');out.mkdir(exist_ok=True)
    data={q['id']:q for q in map(json.loads,Path('data/frozen/coverageqa.jsonl').read_text().splitlines())}
    plan=read(root/phase/'config.json')['plan']
    report=[];changes=[];values={}
    for s in plan['aggregate']['all']:
        d=Path('cells') if s in (101,202) else Path('round2/cells') if s in (404,505) else root/'fresh/cells'
        ref=d if s in (101,202) else root/'baselines/cells'
        partner=root/'v2fill707/cells' if s==707 else root/'v2fill/cells' if s==606 else d
        for j in range(30):
            rows=[]
            for name,path in [('det',d),('egi',ref),('tlc10',ref),('rcd05',d),('v2',partner)]+[
                    (name,(root/phase if s in plan['seeds'] else root/plan['sources'][name])/('direct404' if s==404 else 'cells')) for name in plan['arms']]:
                z=read(path/f'{s}_{j:02}_{name}.json')
                q=data[z['id']];cat=q['category'];gold=q['answers']
                assert z['groups']==[match(t,gold,cat) for t in z['texts']]
                if rows:assert q['id']==qid
                qid=q['id']
                alt=[match(t,gold,None if cat=='athlete' else cat) for t in z['texts']]
                for i,(a,b) in enumerate(zip(z['groups'],alt)):
                    if a!=b:changes.append(dict(arm=name,prompt=qid,seed=s,draw=i,text=z['texts'][i],
                        official=a,sensitivity=b,originalAliases=gold[a] if a is not None else None))
                rows.append([enc(z['groups']),enc(alt)])
            for k in (0,1):
                h,e,t,r,v,*g=np.array(rows)[:,k]
                x=metrics(np.array(g),e,h);y=metrics(np.array(g),r,v)
                values[k,s,j]=np.column_stack([x[:,0]*12.5,x[:,1]*100/len(gold),
                    (x[:,0]-(h>=0).sum())*12.5,(x[:,1]-groups(h))*100/len(gold),
                    (x[:,1]-groups(t))*100/len(gold),x[:,2],y[:,2:]])
    for tag in ('all','excluding404','three'):
        for k in (0,1):
            arr=np.array([[values[k,s,j] for s in plan['aggregate'][tag]] for j in range(30)]).mean(1)
            for i,name in enumerate(plan['arms']):
                z=arr[:,i];a=z.mean(0);lo=np.quantile(z[draws].mean(1),.025,axis=0)
                report.append(dict(split=tag,arm=name,rule=['official','noSurnameFallback'][k],
                     acc=a[0],recall=a[1],dAcc=a[2],loAcc=lo[2],dRecDet=a[3],dRec=a[4],dEH=a[5],
                     dEHrcd05=a[6],dEHv2=a[7],gate=lo[2]>=-3 and min(a[3:6])>1.e-10))
    save(out/'results.csv',report);save(out/'changes.csv',changes)
    archive(out);print('Changed labels',len(changes))
if __name__=='__main__':main()
