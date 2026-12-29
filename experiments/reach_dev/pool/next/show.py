"""Reads the first trial (job b0): for every question the answers of SCOUT's table and of the tree with their chances, and the eight drafts of both. A star marks an accepted answer (half A only).
usage, from the project root: PYTHONPATH=. ~/bienkieu_env/bin/python -W ignore experiments/reach_dev/pool/next/show.py [folder]"""
import json, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.next.choose import N, WHICH as which, key, open_half
from experiments.reach_dev.pool.qampari.questions import plain
open_half('A'); folder = Path(sys.argv[1]) if len(sys.argv) > 1 else N / 'gpu/out'
for m in ('llada', 'dream'):
    if not (folder / f'b0_{m}.jsonl').exists(): continue
    R = [json.loads(l) for l in open(folder / f'b0_{m}.jsonl')]; Q = [r for r in R if r['arm'] != 'open']; O = [r for r in R if r['arm'] == 'open']; print(f'===== {m}')
    for r in Q:
        star = lambda t: ('*' if which[r['id']].get(plain(t)) is not None else ' ') + t.strip().rstrip('.')
        if r['arm'] == 'scout':
            o = r['options']; print(f"\n{r['question']}\n  SCOUT {r['kind']}, {r['look_rows']} rows, {r['seconds']} s | " + ' | '.join(f'{star(t)} {w:.2f}' for w, t in sorted(zip(o['w'], o['said']), reverse=True)[:10]))
        else:
            t = r['table']; print(f"  tree  {r['kind']}, {r['look_rows']} rows, {r['seconds']} s | " + ('SCOUT answered' if t is None else ' | '.join(f"{star(a)} {q:.2f} (s {s:.1f}, at {','.join(map(str, at))})" for q, a, s, at in sorted(zip(t['q'], t['said'], t['s'], t['at']), reverse=True)[:14])))
        print('     drafts: ' + ' | '.join(star(x) for x in r['texts']))
    for a in ('scout', 'branch'):
        g = [[k for k in (which[r['id']].get(plain(t)) for t in r['texts']) if k is not None] for r in Q if r['arm'] == a]
        if g: print(f"{m} {a}: accuracy {12.5 * np.mean([len(x) for x in g]):.1f}, different right answers {np.mean([len(set(x)) for x in g]):.2f}, seconds {np.mean([r['seconds'] for r in Q if r['arm'] == a]):.1f} (six questions: no result, only a look)")
    if O: print(f'{m}: open-ended prompts with two or more finished answers in 64 rows of the tree: {sum(len({key(t) for t, used in r["finished"] if used <= 64} - {""}) > 1 for r in O)} of {len(O)}; finished answers {sorted(len(r["finished"]) for r in O)}')
