"""What the first-token table knows, each model on its own: how often the likeliest option starts a right answer, how often the best self-checked one does, how well the self-check separates right from wrong inside a question, what is lost after the first token.
Descriptive, computed after the runs; nothing in the method was chosen from it.
usage: python -m experiments.reach_dev.pool.lfcode.first_facts tables.jsonl.gz cells.jsonl.gz data"""
import collections, gzip, json, sys
import numpy as np
from experiments.reach_dev.pool.lfcode.final_report import interval
from src.metrics.knowledge import match_coverageqa_group

lines = lambda p: [json.loads(l) for l in gzip.open(p, 'rt') if l.strip()]


def main(tables, cells, data, arm='openfirst'):
    from experiments.reach_dev.pool.lfcode import run_night
    G = {r['id']: r for r in run_night.load(data)}; T = {(t['model'], t['id']): t for t in lines(tables) if t['arm'] == arm and t['data'] == data}; R = [r for r in lines(cells) if r['arm'] == arm and r['data'] == data]; res = {}
    for m in ('llada', 'dream'):
        X = collections.defaultdict(list); kinds = collections.Counter()
        for (mm, q), t in T.items():
            if mm != m: continue
            kinds[t['kind']] += 1
            if t['kind'] != 'closed' or not t.get('said'): continue
            g = [match_coverageqa_group(s.strip(), G[q]['answers'], G[q].get('category')) if s.strip() else None for s in t['said']]; ok = np.array([x is not None for x in g]); odds = np.array(t['odds']); w = np.array(t['w'])
            X['likeliest option right'].append(100. * ok[0]); X['best self-checked option right'].append(100. * ok[int(odds.argmax())]); X['any option right'].append(100. * ok.any()); X['options'].append(len(ok)); X['right options, share'].append(100. * ok.mean())
            X['different right answers among the options'].append(len({x for x in g if x is not None})); X['p of the likeliest'].append(t['p'][0]); X['weight on right options'].append(100 * w[ok].sum()); p = np.array(t['p']); X['model law on right options'].append(100 * p[ok].sum() / p.sum()); f = p ** .25; X['flat law on right options'].append(100 * f[ok].sum() / f.sum())
            if ok.any() and (~ok).any(): X['AUC of the self-check'].append(float(np.mean((odds[ok][:, None] > odds[~ok][None]) + .5 * (odds[ok][:, None] == odds[~ok][None]))))
        n = lost = won = tot = 0
        for r in R:
            t = T.get((m, r['id']))
            if r['model'] != m or not t or t['kind'] != 'closed' or not t.get('said'): continue
            at = {a: j for j, a in enumerate(t['tokens'])}
            for h, g1 in zip(r['head'], r['groups']):
                tot += 1; j = at.get(h)
                if j is None: n += 1; continue
                ok = match_coverageqa_group(t['said'][j].strip(), G[r['id']]['answers'], G[r['id']].get('category')) is not None if t['said'][j].strip() else False
                lost += ok and g1 is None; won += (not ok) and g1 is not None
        if not X: continue
        print(f'\n{m}, {data}: {len(X["options"])} questions, kinds {dict(kinds)}'); res[m] = {k: interval(v) if k != 'options' else (float(np.mean(v)),) * 3 for k, v in X.items()}
        for k, v in res[m].items(): print(f'  {k:44s} %.2f [%.2f; %.2f]' % tuple(v))
        if tot: print(f'  after the first token: right answer lost in {100 * lost / tot:.1f}% of drafts, won in {100 * won / tot:.1f}%; ended at the first cell {100 * n / tot:.1f}%')
    return res


if __name__ == '__main__':
    main(*sys.argv[1:])
