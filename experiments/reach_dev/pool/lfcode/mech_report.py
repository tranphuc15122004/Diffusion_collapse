"""First-token mechanism, checks M1-M4 of PREREG_FINAL.md, chat prompt, both models, CoverageQA test questions. They differ from the 50 on which the mechanism was found. Units are questions, intervals from 20,000 bootstrap samples.
    M1  Det writes the first token late: lower end of the mean step at least 28 of 32
    M2  by then the first token has lost options: options left (model's own law, content tokens, share of the empty canvas; drafts without any content token yet), upper end below .80
    M3  stop tokens alone do it: options left in real decoding over options left when the same stop tokens are placed by hand at the same distance, whole interval inside [.80, 1.25]
    M4  what is lost is mostly wrong: share of the right first tokens kept minus share of all options kept, same drafts, lower end above 0
step 1, where the raw cells are:  python stop_kind.py extract final_mech > rows.json
step 2:  python -m experiments.reach_dev.pool.lfcode.mech_report data cells.jsonl.gz rows.json [rows.json ...]"""
import collections, json, math, sys
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import interval, lines
from experiments.reach_dev.pool.lfcode.stop_kind import NAME

by = lambda pairs: (lambda q: ([q.setdefault(i, []).append(v) for i, v in pairs], q)[1])({})


def tests(model, W, S, R):
    """W: one row per draft (model, order, question, distance of the nearest stop, that token, content tokens so far, log share of options, step written); S: the same per state; R: canvases with stops placed by hand"""
    hand = {(dict(hand='eos', turn='eot')[r['arm']], r['id'], c): math.log(v[0] / r['first']['none0'][0]) for r in R if r['arm'] != 'gold' for c, v in r['first'].items() if c.startswith('all')}
    right = {(dict(gold='eos', turn='eot')[r['arm']], r['id'], c): v[dict(gold=1, turn=3)[r['arm']]] for r in R if r['arm'] != 'hand' for c, v in r['first'].items() if c != 'openings'}
    placed = sorted({int(c[3:]) for _, _, c in hand}); close = lambda d: min(placed, key=lambda x: abs(math.log(x / d))); mean = lambda q: np.array([np.mean(q[i]) for i in sorted(q)]); up = lambda x: tuple(math.exp(v) for v in x); out = {}
    out['M1'] = interval(mean(by((w[2], w[7]) for w in W))); bare = [w for w in W if w[5] == 0]
    out['M2'] = up(interval(mean(by((w[2], w[6]) for w in bare)))); q = collections.defaultdict(list)
    for s in S:
        k = NAME.get(s[4]), s[2], f'all{s[3]}'
        if k in hand: q[s[2]].append((s[5] - hand[k], s[6]))
    out['M3'] = up(interval([sum(a * n for a, n in q[i]) / sum(n for _, n in q[i]) for i in sorted(q)]))
    use = [(w, (NAME.get(w[4]), w[2], f'all{close(w[3])}')) for w in bare if 0 < w[3] < 64]; use = [(w, k) for w, k in use if k in right]; kept, left = by((w[2], right[k]) for w, k in use), by((w[2], w[6]) for w, _ in use)
    ids = sorted(kept); a, e, o = mean(kept), np.array([right['eos', i, 'none0'] for i in ids]), mean(left); I = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids)))
    f = lambda J: (a[J].mean(-1) / e[J].mean(-1), np.exp(o[J].mean(-1))); (r0, o0), (r, s) = f(np.arange(len(ids))), f(I); ci = lambda x, v: (float(v), *map(float, np.percentile(x, [2.5, 97.5])))
    out['right kept'], out['M4'] = ci(r, r0), ci(r - s, r0 - o0); empty = [v for (t, _, c), v in right.items() if t == 'eos' and c == 'none0']; n = [r['first']['openings'] for r in R if r['arm'] == 'gold']
    out['info'] = dict(questions=len({w[2] for w in W}), drafts=len(W), without_content=round(len(bare) / len(W), 3), questions_M3=len(q), questions_M4=len(ids), last_step=round(float(np.mean([w[7] == 32 for w in W])), 3), right_first_tokens=round(float(np.mean(n)), 2), expected_in_8_drafts=[round(x, 2) for x in interval(empty)])
    ok = dict(M1=out['M1'][1] >= 28, M2=out['M2'][2] < .8, M3=out['M3'][1] >= .8 and out['M3'][2] <= 1.25, M4=out['M4'][1] > 0); return out, ok


def main(data, cells, *rows):
    R = [r for r in lines(cells) if r['data'] == data and r['prompt_mode'] == 'chat_template' and r['arm'] in ('hand', 'turn', 'gold')]; D = [json.load(open(p)) for p in rows]; T = {}
    for model in ('llada', 'dream'):
        W, S = ([x for d in D for x in d[k] if x[0] == model and x[1] == 'det'] for k in ('written', 'states'))
        if not W: continue
        out, ok = tests(model, W, S, [r for r in R if (r.get('model') or 'llada') == model]); T[model] = dict(out, passed=ok); print(f'\n== {model}, {data}:', out['info'])
        for k, v in out.items():
            if k != 'info': print(f"{k:10s} {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]", '' if k not in ok else 'holds' if ok[k] else 'DOES NOT HOLD')
    return T


if __name__ == '__main__':
    main(*sys.argv[1:])
