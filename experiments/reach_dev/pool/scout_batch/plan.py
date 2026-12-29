"""The complete SCOUT batch. No inference dependencies for the manifest check."""
import csv,hashlib,json
from functools import lru_cache
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200_plan as base
D=Path(__file__).parent
MODELS=('llada','dream')
T_ARMS=('early_visible','early_hidden','late_visible','late_hidden')
SIZES={'P-A':640,'P-Q':320,'R':996,'T':570,'A':9648,'B':2412,'F':2280,'Q':6400,'E':3216,'C':1440}
def hashkey(x): return hashlib.sha256(str(x).encode()).hexdigest()
def key(r): return tuple(r[k] for k in ('model','data','arm','seed','id'))
@lru_cache(None)
def items():
    rows=[json.loads(l) for l in (D/'items.jsonl').open()]
    mapping={r['id']:r for r in rows}
    assert len(rows)==len(mapping)==1005
    return mapping
@lru_cache(None)
def specs():
    rows=list(csv.DictReader((D/'runs.csv').open(encoding='utf-8-sig')))
    assert len(rows)==len(SIZES) and {r['id'] for r in rows}==set(SIZES)
    return {r['id']:r for r in rows}
def ids(level):
    if level in ('C','F','T'):
        xx=sorted(base.ids('covtest'),key=lambda x:hashkey('scout-v1|'+x))
        assert len(xx)==95
        return xx[:40] if level=='C' else xx
    def keep(r):
        if level=='R': return r.get('shared',False)
        if level=='E': return 'evidence' in r
        if r.get('shared') or (r['split']=='pilot')!=level.startswith('P-'): return False
        return bool(r['pair'])==(level in ('P-A','A','B'))
    return [i for i,r in items().items() if keep(r)]
def cells(level):
    s=specs()[level]
    ix=ids(level)
    assert len(ix)==int(s['questions'])
    arms=['timing_grid'] if level=='T' else s['conditions'].split('|')
    jobs=[]
    for m in MODELS:
        for seed in map(int,s['seeds_or_repeats'].split('|')):
            for i in ix:
                order=sorted(arms,key=lambda a:hashkey(f'{m}|{seed}|{i}|{a}')) if level=='C' else arms
                jobs.extend((m,level,a,seed,i) for a in order)
    assert len(jobs)==SIZES[level] and len(jobs)*(5 if level=='T' else 1)==int(s['jobs'])
    return jobs
def check():
    rows=[c for k in SIZES for c in cells(k)]
    assert len(rows)==len(set(rows))==27922, len(rows)
    for k in SIZES: print(f'{k:4} {SIZES[k]:5} jobs')
    assert set(ids('A'))==set(ids('B')) and set(ids('E'))<set(ids('A'))
    assert not set(ids('P-A')) & set(ids('A')) and not set(ids('P-Q')) & set(ids('Q'))
    assert all(len(items()[i]['evidence'])==5 for i in ids('E'))
    assert len({items()[i]['pair'] for i in ids('A')})==201
    print('27,922 checkpoints. T combines 5 paths per job. 30,202 conditions, 30,682 batches of 8 including K=16.')
if __name__=='__main__': check()
