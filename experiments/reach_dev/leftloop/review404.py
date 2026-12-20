"""Run inside Colab after targets11. Never feed branch outcomes back to decoding."""
from pathlib import Path
import csv, hashlib, json
from collections import Counter
from math import comb
import numpy as np

root=Path('/content/pac18/lf19')
load=lambda p: json.loads(p.read_text())
def signature(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
rows=[]
summary={}
for i in range(1,12):
    d=root/('targets'+(str(i) if i>1 else ''))
    p=load(d/'config.json')['plan']
    assert p['seeds']==[404]
    x=load((root/'targets5' if i<=4 else d)/'analysis/audit.json')['previous' if i<=4 else 'current']
    assert x['n']==30 and x['seeds']==[404]
    for a,h in p['arms'].items():
        data=[load(d/'cells'/f'404_{j:02}_{a}.json') for j in range(30)]
        assert all(r['arm']==a and r['seed']==404 and r['spec']==h for r in data)
        assert len({r['id'] for r in data})==30
        path=signature([(r['id'],r['ids'],r['order']) for r in data])
        group=signature([(r['id'],r['groups']) for r in data])
        y=x['arms'][a]
        v=x['pairs'][a]
        det,e,t=v['det'],v['egi'],v['tlc10']
        A=det['acc'][1]>=-.03 and det['rec'][0]>0
        E=e['eq'][0]>1e-10
        R=t['rec'][0]>1e-10
        r=dict(round=i,arm=a,acc=100*y['acc'][0],rec=100*y['rec'][0],lo=100*det['acc'][1],
               dEH=e['eq'][0],dRec=100*t['rec'][0],A3=A,EH=E,R=R,ER=E and R,AR=A and R,AE=A and E,gate=A and R and E,
               partners=v['rcd05']['triple'] and v['v2']['triple'],minEH=e['loo_min'][2],minRec=100*t['loo_min'][1],
               EH28=e['other28'][3],Rec28=100*t['other28'][2],rescued=det['rescued'],lost=det['lost'],
               path_hash=path,group_hash=group)
        for ref in ['rcd05','v2']:
            for k in ['acc','rec','eq']:
                r[k+'_'+ref]=v[ref][k][0]*(1 if k=='eq' else 100)
        rows.append(r)
assert len(rows)==len({r['arm'] for r in rows})
for i in range(12):
    rs=[r for r in rows if i==0 or r['round']==i]
    c={k:sum(r[k] for r in rs) for k in ['A3','EH','R','ER','AR','AE','gate','partners']}
    c.update(n=len(rs),paths=len({r['path_hash'] for r in rs}),groups=len({r['group_hash'] for r in rs}),
             unique_partner_groups=len({r['group_hash'] for r in rs if r['partners']}))
    summary[str(i) if i else 'all']=c
if any(r['ER'] for r in rows):
    best=max(r['lo'] for r in rows if r['ER'])
    summary['best_lower_when_ER']=[r['arm'] for r in rows if r['ER'] and abs(r['lo']-best)<1e-8]
summary['stable_ER']=[r['arm'] for r in rows if r['minEH']>1e-10 and r['minRec']>1e-10]
summary['AR']=[r['arm'] for r in rows if r['AR']]
summary['pass']=[r['arm'] for r in rows if r['gate']]
with (root/'all_results.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
# Matched effect of actually forcing one change, rather than conditioning on
# the policy having chosen to change. Ineligible draws must match Det.
forks=[]
def hits(groups):
    return [g for g in groups if g is not None]
def richness(h,m):
    return sum(1-comb(len(h)-count,m)/comb(len(h),m) for count in Counter(h).values())
refs={}
for a in ['egi','tlc10']:
    paths=[p for d in [root.parent/'cells',root.parent/'round2/cells',*root.glob('*/cells')]
           for p in d.glob(f'404_*_{a}.json')]
    assert len(paths)==30
    refs[a]={r['id']:r for r in map(load,paths)}
boot=np.random.default_rng(42).integers(30,size=(5000,30))
for t in range(8):
    n=gain=loss=novel=diff=0
    prompts={}
    for path in sorted((root/'bank404/records').glob('*.json')):
        b=load(path)
        det=b['branches']['-1']['groups']
        alt=b['branches'][str(t)]['groups']
        e,r=[refs[k][b['id']] for k in ('egi','tlc10')]
        assert b['item_seed']==r['item_seed']==e['item_seed']
        a1,e1,r1=map(hits,(alt,e['groups'],r['groups']))
        m=min(len(a1),len(e1))
        prompts[b['id']]=[(len(a1)-len(hits(det)))*12.5,richness(a1,m)-richness(e1,m),
                           100*(len(set(a1))-len(set(r1)))/b['gold_count']]
        diff+=len(set(alt)-{None})-len(set(det)-{None})
        for j,(u,v) in enumerate(zip(det,alt)):
            if not b['stats'][t][j][1]:
                assert u==v
                continue
            n+=1
            gain+=u is None and v is not None
            loss+=u is not None and v is None
            novel+=v is not None and v not in det
    x=np.array([prompts[q] for q in sorted(prompts)])
    assert x.shape==(30,3)
    forks.append(dict(t=t,eligible=n,rescued=gain,lost=loss,new_hit_draws=novel,net_groups=diff,
                      dAcc=x[:,0].mean(),lo=np.quantile(x[boot,0].mean(1),.025),dEH=x[:,1].mean(),dRec=x[:,2].mean()))
summary['forced']=forks
(root/'review.json').write_text(json.dumps(summary,indent=2))
print(summary)
