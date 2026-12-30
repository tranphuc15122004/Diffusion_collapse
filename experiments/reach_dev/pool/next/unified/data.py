"""Writes the data files of the package from those of b200_cuoi. Runs on the author's computer only, from the project root: python -m experiments.reach_dev.pool.next.unified.data
questions.jsonl   as before, and ten open development prompts to measure seconds      gold.json, stored.jsonl.gz   as before
clock.json   the seconds of the run before
stored_long.json  Infinity-Chat: the scores of the other methods for each prompt, five seeds averaged      have.jsonl.gz   cells that the run before has finished"""
import collections, gzip, json, math, tarfile
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.m3lf.open_text import score
HERE, OLD, NIGHT = Path(__file__).parent, Path(__file__).parent.parent / 'final', Path('experiments/reach_dev/pool/lfcode/night/b200/gop')
LAST = Path('acl2027_paper/ket_qua_b200/ket_qua_cuoi_day_du_3012.tar.gz'); LONG = ('svp', 'both_valid', 'distance', 'distinct', 'rep4', 'words')


def main():
    more = [dict(set='clocklong', id=r['id'], query=r['query']) for r in map(json.loads, open(HERE.parent / 'open_dev.jsonl'))][:10]
    (HERE / 'questions.jsonl').write_text((OLD / 'questions.jsonl').read_text(encoding='utf-8') + ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in more), encoding='utf-8')
    for f in ('gold.json', 'stored.jsonl.gz'): (HERE / f).write_bytes((OLD / f).read_bytes())
    sims, V = json.loads((NIGHT / 'sims.json').read_text()), collections.defaultdict(list)
    for r in map(json.loads, gzip.open(NIGHT / 'cells_slim.jsonl.gz', 'rt')):
        if r['data'] == 'inftest' and r['model'] in ('llada', 'dream') and r['arm'] in 'det_post eoser srd taps tct daedal tlc_off32 egi_paper openfirst'.split(): x = score(r['texts'], sims[f"{r['model']}|inftest|{r['arm']}|{r['seed']}|{r['id']}"]); V[r['model'], r['arm'], r['id']].append([x[k] for k in LONG])
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (m, a, i), x in V.items():
        x = np.array(x, float); v = [float(np.nanmean(c)) if not np.isnan(c).all() else math.nan for c in x.T]; out[m][a][i] = {k: None if math.isnan(y) else round(y, 6) for k, y in zip(LONG, v)}
    assert all(len(d) == 50 for v in out.values() for d in v.values()); (HERE / 'stored_long.json').write_text(json.dumps(out)); print({m: {a: round(float(np.mean([x['svp'] for x in d.values()])), 3) for a, d in v.items()} for m, v in out.items()})
    n = 0
    with tarfile.open(LAST) as t, open(HERE / 'have.jsonl.gz', 'wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z:
        for l in t.extractfile('ket_qua_cuoi/cells.jsonl'):
            if l.endswith(b'\n'): json.loads(l); z.write(l); n += 1
        g = collections.defaultdict(list)
        for r in map(json.loads, t.extractfile('ket_qua_cuoi/timing.jsonl')): g[f"{r['model']}|{r['arm']}"].append(r['seconds'])
    (HERE / 'clock.json').write_text(json.dumps(g)); print(n, 'finished cells')


if __name__ == '__main__': main()
