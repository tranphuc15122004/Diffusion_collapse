"""Run at Diffusion_collapse root with PYTHONPATH=.  Offline development A only.
Reference labels are used after selection for counting gold answer groups.
A recorded run has the 16-answer early stop, retained even for the larger pool.
Uses rounded log probabilities. No model, judgement, or performance claims.
"""
from pathlib import Path
from collections import Counter
from math import exp
import json, csv
from experiments.reach_dev.pool.next import choose as C
C.open_half('A')
out=Path(__file__).resolve().parent
def read(name,m):
    return {r['id']:r for r in map(json.loads,(C.N/f'b200/gop/{name}_{m}.jsonl').open())}
def candidate_set(a,limit):
    mass=Counter(); best={}
    for f in a['tree']:
        k=C.key(f['text'])
        if not f['ended'] or not k or f['used']>limit: continue
        mass[k]+=exp(f['logp'])
        if k not in best or best[k]['logp']<f['logp']:best[k]=f
    return [best[k]['text'] for k,v in mass.most_common()]
def groups(i,ts):
    return {C.right(i,t) for t in ts} - {-1}
summary=[]
for m in C.MODELS:
    A,J=read('a1',m),read('a2',m)
    assert set(A)==set(J)==set(C.GOLD) and len(A)==301
    cnt={}
    for i,a in A.items():
        j=J[i]
        if not a['short'] or 'X16' not in j['lists']:continue
        original=[j['say'][k] for k in j['lists']['X16']['at']]
        end=a['ends']['16']
        stop=min(a['rounds'][-1],112 if end is None else end,112)
        full=candidate_set(a,stop)
        assert groups(i,original)==groups(i,full[:16])
        short=candidate_set(a,min(stop,96))
        for label,ts,rows in [('X16',original,stop),('all_before_cut',full,stop),('112/24',full[:24],stop),('96/16',short[:16],min(stop,96)),('96/24',short[:24],min(stop,96)),('96/32',short[:32],min(stop,96))]:
            g=groups(i,ts)
            before=groups(i,original)
            c=cnt.setdefault(label,Counter())
            c.update(n=1,answers=len(g),hit=int(bool(g)),multi=int(len(g)>=2),gain=len(g-before),loss=len(before-g),
                     oracle_R8=100*min(8,len(g))/len(C.GOLD[i]['answers']),
                     rows_search_plus_single=rows+len(ts),more_rows=int(rows+len(ts)>stop+len(original)))
            if label=='96/24' and not before and g:
                print(m,i,C.GOLD[i]['question'],[(k+1,t) for k,t in enumerate(ts) if C.right(i,t)>=0])
    for name,v in cnt.items():
        for k in ['oracle_R8','rows_search_plus_single']: v[k]=round(v[k]/v['n'],3)
        summary.append(dict(model=m,plan=name,**v))
with (out/'candidate_A.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
