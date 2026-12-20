"""Unified conditional 404 audit, without reusing validation outcomes for selection."""
from pathlib import Path
import csv,json,hashlib,tarfile
from collections import Counter
from math import comb
import numpy as np
base=Path('/content/pac18')
root=base/'lf19'
out=root/'rank_all'
out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
refs=['det','egi','tlc10','rcd05','v2']
traces={}
sources={}
qs=sorted(read(base/'configs/split_manifest.json')['splits']['coverageqa']['dev_touched'])
assert len(qs)==30
for folder in [base/'round2/cells',*sorted(root.glob('*/cells'))]:
    for p in folder.glob('404_*.json'):
        r=read(p);a=r['arm'];q=r['id']
        assert r['seed']==404 and r['nfe']==32 and len(r['groups'])==8
        if a in ('pl15','risk','m3'):continue
        assert q not in traces.setdefault(a,{})
        traces[a][q]=r
        sources[a]=folder.parent.name
for a in traces:
    assert sorted(traces[a])==qs
    for q in qs:
        assert all(traces[a][q][k]==traces['det'][q][k] for k in ('revision','item_seed','gold_count'))
rows={a:[traces[a][q]['groups'] for q in qs] for a in traces}
gold=np.array([traces['det'][q]['gold_count'] for q in qs])
boot=np.random.default_rng(42).integers(30,size=(5000,30))
def hits(g):return [k for k in g if k is not None]
def acc(g):return np.array([12.5*len(hits(z)) for z in g])
def recall(g):return np.array([100*len(set(hits(z))) for z in g])/gold
def u(h,m):return sum(1-comb(len(h)-c,m)/comb(len(h),m) for c in Counter(h).values())
def eh(g,h):
    a,b=hits(g),hits(h);m=min(len(a),len(b))
    return u(a,m)-u(b,m)
def eq(x,y):return np.array([eh(a,b) for a,b in zip(x,y)])
def loo(x):return (x.sum()-x.max())/29
def sig(g):return hashlib.sha256(json.dumps(g).encode()).hexdigest()
screen={}
for a,g in rows.items():
    if a in refs:continue
    x=acc(g);r=recall(g)
    da=x-acc(rows['det']);de=eq(g,rows['egi']);dr=r-recall(rows['tlc10'])
    lo=np.quantile(da[boot].mean(1),.025)
    gate=lo>=-3 and r.mean()>recall(rows['det']).mean() and min(de.mean(),dr.mean())>1e-10
    screen[a]=dict(arm=a,source=sources[a],acc=x.mean(),rec=r.mean(),lo=lo,dEH=de.mean(),dR=dr.mean(),
       gate=gate,minEH=loo(de),minR=loo(dr),largeEH=de[gold>15].mean(),group_hash=sig(g))
    for b in ['rcd05','v2']:
        screen[a].update({b+'_acc':(x-acc(rows[b])).mean(),b+'_rec':(r-recall(rows[b])).mean(),b+'_eh':eq(g,rows[b]).mean()})
def save(name,items):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
save('all404.csv',list(screen.values()))
passed=[a for a,r in screen.items() if r['gate']]
winner="DeferredLeft"
assert winner in passed
comparisons=[]
for a in [*passed,'Early3P10L100','S24wait','LFstart2','LFrise','rcd05','v2','egi','tlc10','det']:
    if a==winner:continue
    x=rows[winner];y=rows[a]
    line=dict(A=winner,B=a)
    for k,v in [('acc',acc(x)-acc(y)),('rec',recall(x)-recall(y)),('eh',eq(x,y))]:
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975])
        line.update({k:v.mean(),k+'_lo':lo,k+'_hi':hi,k+'_wins':sum(v>1e-10),k+'_losses':sum(v< -1e-10)})
    comparisons.append(line)
save('direct.csv',comparisons)
report=dict(n=len(screen),unique_group_arrays=len({r['group_hash'] for r in screen.values()}),passed=passed,lead=winner,
            counts=dict(Counter(r['source'] for r in screen.values())))
(out/'counts.json').write_text(json.dumps(report,indent=2))
print(report)
with tarfile.open(base/'rank_all.tar.gz','w:gz') as t:t.add(out,arcname='rank_all')
