"""Local only. From the repo root, python -m experiments.reach_dev.pool.next.b200.report_x16 RESULTS.tar.gz"""
import hashlib
import json
import sys
import tarfile
from pathlib import Path
import numpy as np
from src.metrics.knowledge import match_coverageqa_group
from experiments.reach_dev.pool.lfcode import run_night
from experiments.reach_dev.pool.m3lf.open_text import score
from . import checkpoint
from .bundle import HERE, contents, sha

SEEDS = dict(covtest=(404,505,606,707,808), inftest=(404,505,606,707,808), covsentence=(505,606))
MODELS = ('llada','dream')


def load(path):
    rule = json.loads((HERE/'passed.json').read_text())['rule']
    files = contents(rule)
    with tarfile.open(path) as t:
        def read(name):
            return t.extractfile('ket_qua_branch_test/'+name).read()
        if read('package.sha256').decode().strip() != sha(files['SHA256SUMS']) or read('SHA256SUMS') != files['SHA256SUMS']:
            raise ValueError('Different build. Check the package before scoring.')
        if not json.loads(read('status.json')).get('full_complete'):
            raise ValueError('Only the completed full run can be scored.')
        sims = json.loads(read('sims.json'))
        lines = read('cells.jsonl').splitlines(keepends=True)
    want = {(m,d,'branch',0,json.loads(line)['id']) for d in SEEDS for m in MODELS
            for line in files[d+'_prompts.jsonl'].splitlines()}
    if len(want)!=480 or len(lines)!=480 or checkpoint.scan(lines,want,seeds=SEEDS)!=want:
        raise ValueError('Missing or duplicate question/model cells')
    rows = list(map(json.loads,lines))
    if len(sims)!=1000:
        raise ValueError('Missing Infinity-Chat similarities')
    for r in rows:
        seeds = set(map(str, SEEDS[r['data']]))
        if any(set(r[k])!=seeds for k in ('scout','drafts')) or r['timing_seed']!=SEEDS[r['data']][0]:
            raise ValueError('Unexpected seed schedule')
        if not all(np.isfinite(r[k]) and r[k]>0 for k in ('seconds','scout_seconds')):
            raise ValueError('Invalid timing')
    return rows, sims


def metrics(r, arm, gold, sims):
    values = []
    for s,texts in r[arm].items():
        if r['data']=='inftest':
            key = f"{r['model']}|inftest|{arm}|{s}|{r['id']}"
            matrix = np.asarray(sims[key])
            if matrix.shape!=(8,8) or not np.isfinite(matrix).all() or not np.allclose(matrix,matrix.T,atol=.0002):
                raise ValueError(key)
            v = score(texts,matrix)
            values.append([v[k] for k in ('svp','distinct','both_valid','rep4','words')])
        else:
            g = gold[r['id']]
            hits = [match_coverageqa_group(t.strip(),g['answers'],g.get('category')) if t.strip() else None for t in texts]
            correct = [h for h in hits if h is not None]
            values.append([12.5*len(correct), len(set(correct)),100*len(set(correct))/len(g['answers'])])
    return np.mean(values,axis=0)


def report(rows,sims):
    gold = {r['id']:r for r in run_night.load('covtest')}
    result = {}
    for model in MODELS:
        for d in SEEDS:
            units = sorted((r for r in rows if r['model']==model and r['data']==d), key=lambda r:r['id'])
            ref, new = (np.asarray([metrics(r,arm,gold,sims) for r in units]) for arm in ('scout','drafts'))
            rng = np.random.default_rng(0)
            ix = rng.integers(len(units),size=(20000,len(units)))
            lo,hi = np.quantile((new-ref)[ix].mean(1), [.025,.975],axis=0)
            names = ['svp','distinct','both_valid','rep4','words'] if d=='inftest' else ['Acc','answers','R@8']
            timing = [float(np.median([r[k] for r in units])) for k in ('scout_seconds','seconds')]
            result[model+'/'+d] = dict(n=len(units), seeds=SEEDS[d], tree=sum(r['table'] is not None for r in units),
                median_seconds=dict(SCOUT=timing[0],X16=timing[1],speedup=timing[0]/timing[1]),
                metrics={k:dict(SCOUT=a,X16=b,delta=b-a,ci95=[l,h])
                         for k,a,b,l,h in zip(names,ref.mean(0),new.mean(0),lo,hi)})
    return result


if __name__ == '__main__':
    path = Path(sys.argv[1])
    result = report(*load(path))
    out = json.dumps(dict(source=hashlib.sha256(path.read_bytes()).hexdigest(),scores=result),indent=2,allow_nan=False)
    path.with_suffix('.report.json').write_text(out+'\n')
    print(out)
