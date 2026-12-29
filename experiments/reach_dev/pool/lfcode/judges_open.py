"""Three blinded judges of the open drafts. The analysis was fixed in night/blind_judges_plan.md before the second and third judge had rated anything.
usage: python -m experiments.reach_dev.pool.lfcode.judges_open night_folder [judge=ratings.json ...]
ratings.json: [{"request": 1..50, "A": 1..5, ..., "F": 1..5}, ...], letters as in blind_sheet_1..5.md. New ratings are stored in night_folder/judges, away from the files that paper_tables.py reads."""
import itertools, json, re, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import interval

MODELS, OURS, EGI = ('llada', 'dream'), 'openfirst', 'egi_paper'


def store(night, judge, file):
    first = json.loads((night / 'blind_open_claude_opus_5_6.json').read_text()); key = json.loads((night / 'blind_key.json').read_text()); assert first['items'] == key['items']
    rows = {r['request']: [r[c] for c in 'ABCDEF'] for r in json.loads(Path(file).read_text())}
    assert sorted(rows) == list(range(1, 51)) and all(isinstance(x, int) and 1 <= x <= 5 for v in rows.values() for x in v), 'every request needs six ratings from 1 to 5'
    (night / 'judges').mkdir(exist_ok=True); out = night / 'judges' / f"blind_open_{re.sub('[^a-z0-9]+', '_', judge.lower())}.json"
    out.write_text(json.dumps(dict(judge=judge, about=first['about'], items=key['items'], scores={i: rows[n + 1] for n, i in enumerate(key['ids'])})))


def ranks(v):
    """average ranks, ties shared"""
    v = np.asarray(v); u, back, count = np.unique(v, return_inverse=True, return_counts=True); return (np.cumsum(count) - (count - 1) / 2)[back]


def kappa(a, b):
    """quadratic weighted kappa on the scale 1 to 5"""
    a, b = np.asarray(a) - 1, np.asarray(b) - 1; seen = np.zeros((5, 5)); np.add.at(seen, (a, b), 1); chance = np.outer(seen.sum(1), seen.sum(0)) / len(a); w = np.subtract.outer(range(5), range(5)) ** 2
    return 1 - (w * seen).sum() / (w * chance).sum()


def load(night):
    files = [night / 'blind_open_claude_opus_5_6.json', *sorted((night / 'judges').glob('blind_open_*.json'), reverse=True)]; J = [json.loads(f.read_text()) for f in files]; assert all(j['items'] == J[0]['items'] for j in J)
    return {j['judge']: {(m, a, i): s for i, items in j['items'].items() for (m, a, *_), s in zip(items, j['scores'][i])} for j in J}


def analyse(night):
    S = load(night); keys = sorted(next(iter(S.values()))); assert len(keys) == 300; ids = sorted({k[2] for k in keys}); S['mean of the judges'] = {k: float(np.mean([s[k] for s in S.values()])) for k in keys}; out = {}
    for judge, s in S.items():
        for name, ms in (*((m, (m,)) for m in MODELS), ('both', MODELS)):
            ours, egi = (np.array([np.mean([s[m, a, i] for m in ms]) for i in ids]) for a in (OURS, EGI)); out[judge, name] = ours.mean(), egi.mean(), *interval(ours - egi)
    pairs = {(a, b): (float(np.corrcoef(ranks([S[a][k] for k in keys]), ranks([S[b][k] for k in keys]))[0, 1]), float(kappa([S[a][k] for k in keys], [S[b][k] for k in keys]))) for a, b in itertools.combinations([*S][:-1], 2)}
    return out, pairs, S


if __name__ == '__main__':
    night = Path(sys.argv[1])
    for x in sys.argv[2:]: store(night, *x.split('=', 1))
    out, pairs, S = analyse(night)
    for (judge, name), v in out.items(): print(f'{judge:22s} {name:6s} OpenFirst {v[0]:.3f}  EGI {v[1]:.3f}  difference {v[2]:+.3f} [{v[3]:+.3f}, {v[4]:+.3f}]')
    for (a, b), (r, k) in pairs.items(): print(f'{a} / {b}: Spearman {r:.3f}, quadratic weighted kappa {k:.3f}')
