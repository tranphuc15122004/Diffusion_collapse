"""Colab only. Re-score stored generations under one frozen set of references."""
from pathlib import Path
from collections import defaultdict,Counter
from math import comb
import csv, json, tarfile
import numpy as np

base=Path('/content/pac18')
root=base/'lf19'
out=root/'history_review'
out.mkdir(exist_ok=True)
data=defaultdict(dict)
def ingest(d):
    for p in d.glob('*.json'):
        r=json.loads(p.read_text())
        k=(r['seed'],r['id'])
        assert k not in data[r['arm']]
        assert r['nfe']==32 and len(r['groups'])==8 and all(len(v)==64 and 126336 not in v for v in r['ids'])
        data[r['arm']][k]=r
for d in [base/'cells',base/'timed18/cells',base/'sweep18/cells',base/'round2/cells',
          *[root/f/'cells' for f in ['explore','refine','replicate','fresh','baselines']]]:ingest(d)
refnames={'det','egi','tlc10','pl15','m3','risk','rcd05','v2'}
old=sorted(set(data)-refnames)
qs=sorted(set(q for s,q in data['det']))
assert len(qs)==30
boot=np.random.default_rng(42).integers(30,size=(5000,30))
def hits(g):return [v for v in g if v is not None]
def u(h,m):return sum(1-comb(len(h)-n,m)/comb(len(h),m) for n in Counter(h).values())
def eh(l,r):
    m=min(len(l),len(r))
    return u(l,m)-u(r,m)
def avail(a,seeds):
    return all((s,q) in data[a] for s in seeds for q in qs)
def get(a,s,q):
    r=data[a][s,q]
    d=data['det'][s,q]
    assert all(r[k]==d[k] for k in ('revision','item_seed','gold_count'))
    return r['groups']
def num(g):return len(set(g)-{None})
def calc(g,s,q):
    a=hits(g)
    ref=lambda b: hits(get(b,s,q))
    gold=data['det'][s,q]['gold_count']
    a0=100*len(a)/8
    r0=100*num(g)/gold
    ans=[a0,r0,a0-100*len(ref('det'))/8,r0-100*num(ref('det'))/gold,
         eh(a,ref('egi')),r0-100*num(ref('tlc10'))/gold]
    for b in ['rcd05','v2']:
        if (s,q) not in data[b]:ans.extend([np.nan]*3);continue
        h=ref(b)
        ans.extend([a0-len(h)*12.5,r0-100*num(h)/gold,eh(a,h)])
    return ans
def summary(a,seeds,getter):
    arr=np.array([[calc(getter(s,q),s,q) for s in seeds] for q in qs])
    vals=arr.mean(1)
    m=vals.mean(0)
    per=arr.mean(0)
    lo=np.quantile(vals[boot,2].mean(1),.025)
    ok=lo>=-3 and m[3]>0
    return [a,'+'.join(map(str,seeds)),len(seeds),*m[:6],lo,ok,bool(ok and m[4]>1e-10 and m[5]>1e-10),
       int((per[:,4]>1e-10).sum()),int((per[:,5]>1e-10).sum()),*m[6:],
       float(((vals.sum(0)-vals)/29)[:,4].min()),float(((vals.sum(0)-vals)/29)[:,5].min())]
header='arm seeds n Acc Rec dAcc dRecDet dEH dRec lo A3 gate EHseeds Rseeds dAcc05 dR05 dEH05 dAccV2 dRV2 dEHV2 minEH minR'.split()
def write(name,head,rows):
    with (out/name).open('w') as f:
        w=csv.writer(f);w.writerow(head)
        for row in rows:w.writerow([('' if np.isnan(x) else round(x,7)) if isinstance(x,(np.floating,float)) else x for x in row])
s2=[101,202];s4=s2+[404,505];s6=s4+[606,707]
groups=[s2,[404,505],[606,707],s4,s6,[404,505,606,707],[404]]
summary_rows=[]
for seeds in groups:
    for a in old:
        if avail(a,seeds):
            summary_rows.append(summary(a,seeds,lambda s,q:get(a,s,q)))
write('history.csv',header,summary_rows)
print('OLD',len(old),[(s,len([a for a in old if avail(a,s)])) for s in groups],flush=True)
# Confirm the earlier six-seed report independently.
report=list(csv.DictReader((root/'paper/analysis/summary.csv').open())) if (root/'paper/analysis/summary.csv').exists() else []
for v in summary_rows:
    if v[2]!=6:continue
    for entry in report:
        if entry['set']=='all' and entry['arm']==v[0]:
            assert abs(float(entry['Acc_pct'])-v[3])<1e-5 and abs(float(entry['dEH_egi'])-v[7])<1e-5
with tarfile.open(base/'history_review.tar.gz','w:gz') as t:t.add(out,arcname='history_review')
