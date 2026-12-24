"""PREREG.md, K4: does the answer obey a short-answer prompt (partner's 24 prompts), and does text repeat itself. usage: python -m experiments.reach_dev.pool.m3lf.compliance cells.gz"""
import gzip, json, sys
import numpy as np
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.short_answer import evaluate_short_answer_compliance

items = {r['id']: r for r in map(json.loads, filter(str.strip, open('data/short_answer_suite.jsonl')))}
D = {}
for f in sys.argv[1:]:
    for r in map(json.loads, filter(str.strip, gzip.open(f, 'rt'))):
        if r['data'] == 'short':
            e = [evaluate_short_answer_compliance(t or '', items[r['id']]) for t in r['texts']]
            D.setdefault(r['arm'], {})[r['seed'], r['id']] = [100 * np.mean([x['compliant'] for x in e]), 100 * np.mean([x['overshoot'] for x in e]), np.mean([per_sample_fourgram_repeat(t or '') for t in r['texts']]),
                                                             np.mean([x['word_len'] for x in e]), len({t.strip().lower() for t in r['texts']})]
for a, v in sorted(D.items()):
    x = np.array(list(v.values())); print(f'{a:10s} cells {len(x)}  compliance {x[:, 0].mean():.2f}  too long {x[:, 1].mean():.2f}  rep4 {x[:, 2].mean():.4f}  words {x[:, 3].mean():.1f}  distinct strings {x[:, 4].mean():.2f}')
ids = sorted(items); I = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids)))
for a in ('m3_lf', 'tlc_lf', 'lfstart2'):
    if a in D and 'm3' in D and a != 'm3':
        s = sorted({k[0] for k in D[a]}); d = np.array([np.mean([D[a][z, q][0] - D['m3'][z, q][0] for z in s]) for q in ids]); lo, hi = np.percentile(d[I].mean(1), [2.5, 97.5])
        print(f'{a} - m3 compliance {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]')
