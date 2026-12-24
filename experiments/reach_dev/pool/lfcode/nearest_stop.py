"""How many options does the first token keep, given where the nearest stop token stands? Development questions, LLaDA. Every state is compared with the empty canvas of the same question; "options" = exp(entropy) of the model's own law over content tokens.
(1) natural decoding: headstrat/headlog, 50 questions x 2 seeds, few-shot prompt, five writing orders, only states with no content token written yet; (2) stop tokens placed by hand on an empty canvas: wall/wall.npz, the same 50 questions, both prompts, one stop at d or stops at d..63.
(3) with a second argument: the same two measurements made in the night of 2026-12-24 for both models with the chat prompt (arms hand, log_det, log_lfstart2 of run_night.py).
usage: python -m experiments.reach_dev.pool.lfcode.nearest_stop [out.json [night_cells.jsonl.gz]]"""
import collections, glob, json, sys
import numpy as np

STOPS = (126081, 126348)
BINS = ((1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 63), (64, 64))
FINE = (*((d, d) for d in range(1, 9)), (9, 12), (13, 20), (21, 32), (33, 63))
ARMS = ('det', 'tlc10', 'lfstart2', 'prefix17', 'egi')


def eff(p):
    p = p[p > 0]; p = p / p.sum() if p.sum() else p; return float(np.exp(-(p * np.log(p)).sum())) if len(p) else np.nan


def states():
    for f in sorted(glob.glob('experiments/reach_dev/headstrat/headlog/*.npz')):
        z, r = np.load(f), json.load(open(f[:-3] + 'json')); m, ids, raw = z['masked'], z['ids'], z['raw']
        for k in range(8):
            order, x = np.array(r['order'][k]), np.array(r['ids'][k]); stop = np.isin(x, STOPS); law = lambda s: eff(np.where(np.isin(ids[s, k], STOPS), 0, raw[s, k]).astype(float)); full = law(0)
            for s in range(m.shape[0]):
                if not m[s, k]: break
                there = order < s + 1; near = np.where(there & stop)[0]; yield r['arm'], r['id'], int(near.min()) if len(near) else 64, int((there & ~stop)[1:].sum()), float(np.log(law(s) / full)), int((there & stop).sum())  # orders are stored from step 1


def ratio(rows, seed=0):
    """geometric mean over questions of the share of options left, 95% bootstrap interval, number of questions"""
    q = collections.defaultdict(list); [q[r[1]].append(r[4]) for r in rows]; v = np.array([np.mean(x) for x in q.values()]); I = np.random.default_rng(seed).integers(0, len(v), (20000, len(v)))
    return [float(np.exp(v.mean())), *map(float, np.exp(np.percentile(v[I].mean(1), [2.5, 97.5]))), len(v)]


def placed():
    z = np.load('experiments/reach_dev/pool/wall/wall.npz', allow_pickle=True); names = [str(n) for n in z['names']]; out = {}
    for mode in ('unified_fewshot', 'chat_template'):
        q = sorted({k.split('|')[1] for k in z.files if k.startswith(mode)}); law = lambda i, c: eff(np.where(np.isin(z[f'{mode}|{i}|ids'][c], STOPS), 0, z[f'{mode}|{i}|p'][c]).astype(float))
        out[mode] = {n: ratio([(None, i, None, None, float(np.log(law(i, c) / law(i, 0)))) for i in q]) for c, n in enumerate(names) if n != 'none'}
    return out


def table():
    S = [s for s in states() if s[3] == 0]; out = {}
    for a in (*ARMS, 'all'):
        cells = {f'{lo}-{hi}': [s for s in S if lo <= s[2] <= hi and a in (s[0], 'all')] for lo, hi in BINS}; out[a] = {n: ratio(c) for n, c in cells.items() if len({s[1] for s in c}) >= 20}
    out['fine'] = {}
    for a in (*ARMS, 'all'):
        cells = {f'{lo}-{hi}': [s for s in S if lo <= s[2] <= hi and a in (s[0], 'all')] for lo, hi in FINE}; out['fine'][a] = {n: ratio(c) for n, c in cells.items() if len({s[1] for s in c}) >= 20}
    out['placed'] = placed()
    out['far'] = {f'{lo}-{hi}': ratio([s for s in S if lo <= s[5] <= hi and s[2] >= 9]) for lo, hi in ((0, 0), (1, 8), (9, 24), (25, 40), (41, 63))}; return out


def night(path):
    from experiments.reach_dev.pool.lfcode.night_tables import lines
    R = [r for r in lines(path) if r['folder'].startswith('night_log')]; out = {}
    for model in ('llada', 'dream'):
        S = [(r['arm'][4:], r['id'], s[3], s[4], float(np.log(s[1] / r['first'][0][k][1]))) for r in R if r['model'] == model and r['arm'].startswith('log_') for step in r['first'] for k, s in enumerate(step) if s[0] and s[4] == 0]
        if S:
            out[model] = {'fine': {}, 'placed': {}, 'cells': sum(r['model'] == model for r in R), 'empty canvas': float(np.mean([r['first'][0][0][1] for r in R if r['model'] == model and r['arm'] == 'log_det']))}
            for a in ('det', 'lfstart2', 'all'):
                cells = {f'{lo}-{hi}': [s for s in S if lo <= s[2] <= hi and a in (s[0], 'all')] for lo, hi in FINE}; out[model]['fine'][a] = {n: ratio(c) for n, c in cells.items() if len({s[1] for s in c}) >= 20}
            for mode in ('unified_fewshot', 'chat_template'):
                H = [r for r in R if r['model'] == model and r['arm'] == 'hand' and r['prompt_mode'] == mode]; out[model]['placed'][mode] = {n: ratio([(None, r['id'], None, None, float(np.log(r['first'][n][0] / r['first']['none0'][0]))) for r in H]) for n in (H[0]['first'] if H else ()) if n != 'none0'}
    return out


if __name__ == '__main__':
    T = table()
    for a, d in [(a, d) for a, d in T.items() if a not in ('placed', 'fine', 'night')] + [(f'fine, {a}', d) for a, d in T['fine'].items()] + [(f'by hand, {m}', d) for m, d in T['placed'].items()]: print(f'{a:9s}', ' | '.join(f'{b}: {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}] ({v[3]})' for b, v in d.items()))
    if sys.argv[2:]:
        T['night'] = night(sys.argv[2])
        for m, d in T['night'].items():
            for a, v in [(f'{m} chat, decoding, {a}', v) for a, v in d['fine'].items()] + [(f'{m} {a}, by hand', v) for a, v in d['placed'].items()]: print(a, ' | '.join(f'{b}: {x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}] ({x[3]})' for b, x in v.items()))
    if sys.argv[1:]: json.dump(T, open(sys.argv[1], 'w'), indent=1)
