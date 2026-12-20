"""Post-hoc fork check. A skipped intervention has exactly the risk law at t=1."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from .analyze import summarize, effects, paired


def read(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines()]
    assert len(rows)==len({r['id'] for r in rows})==30
    return {r['id']:r for r in rows}

def main():
    left,right=read('fork.jsonl'),read('first.jsonl')
    assert left.keys()==right.keys()
    result={'first_vs_risk_eligible':summarize('first.jsonl')}
    counts=Counter()
    ds=[]
    breakdown={}
    for i,a in left.items():
        b=right[i]
        assert a['seed']==b['seed'] and a['revision']==b['revision']
        assert a.get('step',1)==b.get('step',1)==1
        if 'risk' in a and 'risk' in b:
            assert a['risk']==b['risk']
        reference=a.get('risk',b.get('risk'))
        if reference is None:
            counts['both_skip']+=1
            ds.append(np.zeros((5,3)))
            continue
        x=a.get('candidate',reference)
        y=b.get('candidate',reference)
        counts['same_target']+=int(a.get('target')==b.get('target'))
        counts['same_action_law']+=int(a.get('target')==b.get('target') and a.get('weight')==b.get('weight'))
        counts['same_sampled_slots']+=int(x['slots']==y['slots'])
        counts['same_text_draws']+=sum(l==r for l,r in zip(x['texts'],y['texts']))
        counts['same_group_draws']+=sum(l==r for l,r in zip(x['groups'],y['groups']))
        n=a['gold_count']
        pac,first,risk=x['groups'],y['groups'],reference['groups']
        gap=paired(pac,first,n)[:3]
        zeros=np.zeros(3)
        ma=effects(a)[1,:3] if 'risk' in a else zeros
        mb=effects(b)[1,:3] if 'risk' in b else zeros
        ds.append(np.stack([gap,paired(pac,risk,n)[:3],paired(first,risk,n)[:3],ma,mb]))
        if x!=y or a.get('target')!=b.get('target'):
            breakdown[i]=dict(target=[a.get('target'),b.get('target')],w=[a.get('weight'),b.get('weight')],pac=pac,first=first,risk=risk)
    ds=np.stack(ds)
    boots=ds[np.random.default_rng(42).integers(30,size=(5000,30))].mean(axis=1)
    for j,name in enumerate(['pac_minus_first','pac_minus_risk','first_minus_risk','mixture_pac_risk','mixture_first_risk']):
        result[name]={m:dict(mean=float(ds[:,j,h].mean()),ci95=np.quantile(boots[:,j,h],[.025,.975]).tolist()) for h,m in enumerate(('accuracy','recall8','equal_hit'))}
    result['counts']=dict(counts)
    result['different']=breakdown
    Path('compare_first.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for k,v in result.items():
        if k!='first_vs_risk_eligible':
            print(k,v)

if __name__=='__main__':
    main()
