"""Development data only. Sweep of first-token laws w(v) = q_T(v)^a * yes(v)^b on supports of different width, replayed on the 115 new questions. First tokens that no stored draw ever used
are labelled by spelling: correct if a gold answer starts with them. usage: python -m experiments.reach_dev.pool.lfcode.sweep"""
import json
import numpy as np
from experiments.reach_dev.pool.lfcode import design as S, replay as R

TOK = {int(k): v for k, v in json.load(open(R.HERE / 'tokens.json')).items()}
GOLD = {r['id']: r['answers'] for r in map(json.loads, open(R.HERE.parent / 'newq/newq.jsonl'))}


def spelled(q, t):
    s = TOK.get(t, '').strip().lower()
    if len(s) < 2:
        return 0., -1
    for g, names in enumerate(GOLD[q]):
        if any(a.lower().startswith(s) or a.lower().removeprefix('the ').startswith(s) for a in names):
            return 1., g
    return 0., -1


agree, both = [], []
for (m, q), d in S.D.items():
    y, g = d['y'].copy(), d['g'].copy()
    for k, t in enumerate(d['i'].tolist()):
        a = spelled(q, t)
        if d['n'][k]:
            if S.nucleus(d['raw'])[k] > 0: agree.append((a[0] > .5) == (d['y'][k] > .5)); both.append((a[0], d['y'][k] > .5))
        else:
            y[k], g[k] = a
    d['yy'], d['gg'] = y, g


def law(d, T, a, b):
    s = S.nucleus(d['raw'], T)
    return np.where(s > 0, np.maximum(s, 1e-300) ** a, 0) * np.maximum(d['yes'], 1e-6) ** b


if __name__ == '__main__':
    both = np.array(both, float); print(f'spelling label agrees with stored draws on {np.mean(agree):.3f} of {len(agree)} tokens; says correct {both[:, 0].mean():.2f}, draws say {both[:, 1].mean():.2f}')
    rng, out = np.random.default_rng(5), []
    for T in (.6, .75, .9, 1.):
        for a in (0., .25, .5, .75, 1.):
            for b in (0., 1., 2., 3.):
                r = np.array([[R.play(S.norm(law(S.D[m, q], T, a, b)), S.D[m, q]['yy'], S.D[m, q]['gg'], 1, rng, R=100)[:2] for q in S.Q[m]] for m in S.Q]); out.append((T, a, b, *r.mean(1).ravel(), *r.mean((0, 1))))
    out = np.array(out); front = [r for r in out if not any((o[7] >= r[7]) and (o[8] >= r[8]) and tuple(o[7:]) != tuple(r[7:]) for o in out)]
    print('support T, power of q, power of yes | few-shot acc groups | chat acc groups | pooled acc groups      (laws no other law beats on both)')
    for r in sorted(front, key=lambda r: -r[7]):
        if r[7] > 84: print(f'  {r[0]:.2f} {r[1]:.2f} {r[2]:.0f} | {r[3]:.1f} {r[4]:.2f} | {r[5]:.1f} {r[6]:.2f} | {r[7]:.1f} {r[8]:.2f}')
    for w in ((.6, .5, 1), (.6, 1, 0), (.6, .5, 0), (1., 1, 1), (1., 1, 2)):
        r = out[(out[:, :3] == w).all(1)][0]; print('  ref', w, f'| {r[3]:.1f} {r[4]:.2f} | {r[5]:.1f} {r[6]:.2f} | {r[7]:.1f} {r[8]:.2f}')
