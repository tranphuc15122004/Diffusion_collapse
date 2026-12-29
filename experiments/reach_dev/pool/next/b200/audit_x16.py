"""Independent scalar replay of the locked X16 formula on the already confirmed split.
No candidate selection. Run from the project root after score.confirm."""
import collections
import json
import math
import statistics
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next.branch import key, plain, CAP

here = Path(__file__).parent
rule = json.loads((here / 'B_opened.json').read_text())['rule']
assert rule == json.loads((here / 'passed.json').read_text())['rule']
assert rule == dict(rows=112, most=16, T=4, beta=2.5, gate='G1', write='straight', judge='conditions~+list:4')
gold = {r['id']:r['answers'] for r in map(json.loads, (here.parent/'gold_dev.jsonl').open()) if r['half']=='B'}


def replay(a, v, ref, answers):
    lookup = {plain(t):j for j, g in reversed(list(enumerate(answers))) for t in g}
    def worth(texts, weights=None):
        mass = collections.Counter()
        for t, p in zip(texts, weights if weights is not None else [1/8]*8):
            if plain(t) in lookup:
                mass[lookup[plain(t)]] += p
        n = sum(1 - (1-min(1,p))**8 for p in mass.values()) if weights is not None else len(mass)
        return [100*sum(mass.values()),n,100*n/len(answers)]
    baseline = worth(ref['texts'])
    table = worth(a['scout']['said'],a['scout']['w']) if a['kind']=='closed' else baseline
    if not a['short'] or 'X16' not in v['lists']:
        return baseline, table, baseline, False
    group = v['lists']['X16']
    texts = [v['say'][i] for i in group['at']]
    stop = a['ends']['16']
    mass = collections.Counter()
    for t in a['tree']:
        if t['ended'] and t['used'] <= (112 if stop is None else min(112,stop)):
            mass[key(t['text'])] += math.exp(t['logp'])
    cap = lambda x: min(CAP,max(-CAP,x))
    scores = [(cap(x)+cap(statistics.mean(y)))/2 for x,y in zip(group['even']['conditions~'],zip(*group['odds'][:4]))]
    weights = [mass[key(t)]**.25*math.exp(2.5*s) for t,s in zip(texts,scores)]
    assert len(weights)==len(texts) and min(weights)>0
    return baseline, table, worth(texts,[w/sum(weights) for w in weights]), True


def main():
    report = {}
    for m in ('llada','dream'):
        def read(k):
            return {r['id']:r for r in map(json.loads,(here/'gop_B'/f'{k}_{m}.jsonl').open())}
        a,j,s = map(read, ('a1','a2','s1'))
        assert set(a)==set(j)==set(s)==set(gold) and len(a)==325
        b,t,x,active = zip(*(replay(a[i], j[i], s[i],gold[i]) for i in sorted(gold)))
        b,t,x = map(np.array, (b,t,x))
        base = np.where(b.mean(0)>=t.mean(0),b,t)
        assert np.allclose(base,b)
        d = x-base
        ix = np.random.default_rng(0).integers(len(d),size=(10000,len(d)))
        bounds = np.quantile(d[ix].mean(1),[.025,.975],axis=0)
        assert (bounds[0]>0).all()
        report[m] = dict(n=len(x),tree=sum(active),SCOUT=base.mean(0).tolist(),X16=x.mean(0).tolist(),
                         delta=d.mean(0).tolist(),ci95=bounds.tolist())
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
