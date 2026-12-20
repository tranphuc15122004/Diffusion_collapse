"""Colab diagnostic only. Integrate position noise conditional on fixed token RNG.
Never used to choose a token, position or seed. Excludes any dependent K-draw policy.
"""
import csv, json, sys
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path
import numpy as np
import torch
from .record import Record

torch.set_num_threads(1)
root=Path('lf19')
read=lambda f: json.loads(f.read_text())

def weights(stats,s):
    state=Record(s)
    flow=torch.ones(8,dtype=torch.double)
    law=[]
    for v in torch.tensor(stats,dtype=torch.double):
        _,ok,left,gap,_,tv,peak=v[:,:7].unbind(1)
        z=state.step(ok,left,tv,v[:,42:].sum(1),v[:,10:41].sum(1),peak,gap)
        law.append(flow*z)
        flow=flow*(1-z)
    out=torch.stack([flow,*law]).numpy()
    assert np.allclose(out.sum(0),1) and out.min()>=0 and flow.min()>=1-s['budget']-1e-9
    return out

def richness(h,m):
    return sum(1-comb(len(h)-c,m)/comb(len(h),m) for c in Counter(h).values())

def score(w,branches,reference):
    # w[b,j] is P(branch b in draw j), shared token tapes are fixed.
    labels=sorted({g for row in branches for g in row if g is not None})
    if not labels:return np.zeros(3)
    code=np.array([[(-1 if g is None else g) for g in b] for b in branches])
    pg=(w[None,:,:]*(code[None,:,:]==np.array(labels)[:,None,None])).sum(1)
    hit=pg.sum(0)
    miss=np.clip(1-hit,0,1)
    assert np.allclose(hit+miss,1)
    n=len(hit)
    # Axis k counts all hits. Axis m counts selected hits avoiding focal group g.
    dp=np.zeros((len(labels),n+1,n+1))
    dp[:,0,0]=1.
    for j in range(n):
        nxt=dp*miss[j]
        nxt[:,1:,:]+=dp[:,:-1,:]*hit[j]
        nxt[:,1:,1:]+=dp[:,:-1,:-1]*(hit[j]-pg[:,j,None,None])
        dp=nxt
    assert abs(dp[0,:,0].sum()-1)<1e-10
    delta=0.
    for k in range(1,n+1):
        m=min(k,len(reference))
        if not m:continue
        pk=dp[0,k,0]
        delta+=pk*(len(labels)-richness(reference,m))-dp[:,k,m].sum()/comb(k,m)
    return np.array([hit.mean(),(1-np.prod(1-pg,axis=1)).sum(),delta])

def checks():
    rng=np.random.default_rng(410)
    maxerr=0.
    for n in range(1,7):
        for trials in range(12):
            branches=[[None if x<0 else int(x) for x in rng.integers(-1,4,size=n)] for _ in range(3)]
            ref=rng.integers(0,3,size=trials%8).tolist()
            law=rng.dirichlet(np.ones(3),size=n).T
            exact=np.zeros(3)
            for path in product(range(3),repeat=n):
                h=[branches[b][j] for j,b in enumerate(path) if branches[b][j] is not None]
                m=min(len(h),len(ref))
                exact+=np.prod(law[list(path),range(n)])*np.array([len(h)/n,len(set(h)),richness(h,m)-richness(ref,m)])
            maxerr=max(maxerr,abs(exact-score(law,branches,ref)).max())
    assert maxerr<1e-10
    return maxerr

def main(phase):
    d=root/phase
    cfg=read(d/'config.json')['plan']
    assert cfg['seeds']==[404] and cfg['engine']=='record'
    audit=read(d/'analysis/audit.json')['current']
    rows=[]
    err=checks()
    saved=[]
    for i in range(30):
        row=read(root/'bank404/records'/f'{i:02}.json')
        e,t=[read(root/'baselines/cells'/f'404_{i:02}_{b}.json') for b in ['egi','tlc10']]
        for r in [e,t]:
            assert (row['id'],row['item_seed'],row['gold_count'])==(r['id'],r['item_seed'],r['gold_count'])
        ref=[g for g in e['groups'] if g is not None]
        tlc=len(set(t['groups'])-{None})
        branches=[row['branches'][str(t)]['groups'] for t in range(-1,8)]
        saved.append((row,branches,ref,tlc))
    for arm,spec in cfg['arms'].items():
        realized=[]
        integrated=[]
        for j,(row,branches,ref,tlc) in enumerate(saved):
            rec=read(d/'cells'/f'404_{j:02}_{arm}.json')
            assert rec['id']==row['id']
            obs=np.zeros((9,8))
            obs[np.array(rec['replay']['times'])+1,range(8)]=1
            for dest,law in [(integrated,weights(row['stats'],spec)),(realized,obs)]:
                ac,g,eh=score(law,branches,ref)
                dest.append([100*ac,100*(g-tlc)/row['gold_count'],eh])
        observed=np.mean(realized,axis=0)
        exact=np.mean(integrated,axis=0)
        v=audit['pairs'][arm]
        benchmark=[100*audit['arms'][arm]['acc'][0],100*v['tlc10']['rec'][0],v['egi']['eq'][0]]
        err=max(err,abs(observed-benchmark).max())
        assert err<1e-9
        rows.append([arm,*observed,*exact])
    with (d/'analysis/conditional.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow('arm obsAcc obsRecDelta obsEHDelta meanAcc meanRecDelta meanEHDelta'.split())
        w.writerows(rows)
    result=dict(arms=len(rows),enumeration_tests=72,realized_cells=len(rows)*30,max_error=float(err),
        positive_observed=sum(r[2]>1e-10 and r[3]>1e-10 for r in rows),
        positive_conditional=sum(r[5]>1e-10 and r[6]>1e-10 for r in rows),
        joint=sum(min(r[2],r[3],r[5],r[6])>1e-10 for r in rows))
    (d/'analysis/conditional.json').write_text(json.dumps(result,indent=2,default=int))
    print(result)
if __name__=='__main__':main(sys.argv[1])
