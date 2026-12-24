"""When is the first token written, and how open is it at that moment? Development cells of headstrat/headlog (50 questions x 2 seeds x 5 orders, LLaDA, few-shot prompt), which stored the first position's law at every step.
usage: python -m experiments.reach_dev.pool.lfcode.first_token_log"""
import collections, glob, json
import numpy as np

STOPS = (126081, 126348)
R = np.random.default_rng(0)


def eff(p):
    p = np.asarray(p, float); p = p[p > 0]; p = p / p.sum() if p.sum() else p; return float(np.exp(-(p * np.log(p)).sum())) if len(p) else np.nan


def content(ids, p):
    return np.where(np.isin(ids, STOPS), 0, p).astype(float)


rows = collections.defaultdict(lambda: collections.defaultdict(list)); curve = collections.defaultdict(list)
for f in sorted(glob.glob('experiments/reach_dev/headstrat/headlog/*.npz')):
    z, r = np.load(f), json.load(open(f[:-3] + 'json')); m = z['masked']; ids, raw, law = z['ids'], z['raw'], z['sample']; out = collections.defaultdict(list); mix = collections.Counter()
    for k in range(8):
        w = int(np.where(m[:, k])[0].max())  # the last step at which the first position was still open: its token was drawn there
        a, b = content(ids[0, k], raw[0, k]), content(ids[w, k], raw[w, k]); out['step written (of 32)'].append(w + 1)
        out['options on the empty canvas, own law'].append(eff(a)); out['options when written, own law'].append(eff(b)); out['options on the empty canvas, sampler law'].append(eff(content(ids[0, k], law[0, k])))
        out['options when written, sampler law'].append(eff(content(ids[w, k], law[w, k]))); out['top chance on the empty canvas'].append(a.max() / a.sum()); out['top chance when written'].append(b.max() / b.sum() if b.sum() else np.nan)
        out['content already written before it (tokens)'].append(sum(1 for p, s in enumerate(r['order'][k]) if p and s < r['order'][k][0] and r['ids'][k][p] not in STOPS))
        out['stop tokens already written before it'].append(sum(1 for p, s in enumerate(r['order'][k]) if p and s < r['order'][k][0] and r['ids'][k][p] in STOPS))
        for s in (1, 8, 16, 24, 32):  # how open the position is while the canvas fills up, drafts that have not written it yet
            if m[s - 1, k]: curve[r['arm'], s].append((eff(content(ids[s - 1, k], raw[s - 1, k])), content(ids[s - 1, k], raw[s - 1, k]).max(), sum(1 for p, t in enumerate(r['order'][k]) if t < s and r['ids'][k][p] in STOPS)))
        q = content(ids[w, k], law[w, k]); q = q / q.sum() if q.sum() else q
        for t, x in zip(ids[w, k], q): mix[int(t)] += x / 8
    out['options over the eight drafts together'].append(eff(list(mix.values()))); out['different first tokens among 8'].append(len({x[0] for x in r['ids']})); g = [x for x in r['groups'] if x is not None]; out['different right answers among 8'].append(len(set(g))); out['accuracy'].append(12.5 * len(g))
    for n, v in out.items(): rows[r['arm'], n][r['id']].append(np.nanmean(v))
arms = ['det', 'egi', 'tlc10', 'lfstart2', 'prefix17']; names = list(dict.fromkeys(n for _, n in rows)); print(f"{'':46s}" + ''.join(f'{a:>10s}' for a in arms))
for n in names: print(f'{n:46s}' + ''.join(f'{np.nanmean([np.nanmean(v) for v in rows[a, n].values()]):10.2f}' for a in arms))
q = sorted(rows['det', names[0]]); per = lambda a, n: np.array([np.nanmean(rows[a, n][i]) for i in q])
v = np.log(per('det', 'options when written, own law')) - np.log(per('det', 'options on the empty canvas, own law')); I = R.integers(0, len(q), (20000, len(q))); print('Det, options when written / on the empty canvas:', round(float(np.exp(v.mean())), 3), np.round(np.exp(np.percentile(v[I].mean(1), [2.5, 97.5])), 3))
x = np.concatenate([per(a, 'different first tokens among 8') for a in arms]); y = np.concatenate([per(a, 'different right answers among 8') for a in arms]); print('questions x orders: correlation of different first tokens with different right answers', round(float(np.corrcoef(x, y)[0, 1]), 3))
for a in arms: print(a, 'before step: options left at the first position (stop tokens on the canvas, share of drafts still open there)', ' | '.join(f'{s}: {np.nanmean([x[0] for x in curve[a, s]]):.1f} ({np.mean([x[2] for x in curve[a, s]]):.0f}, {len(curve[a, s]) / 800:.2f})' for s in (1, 8, 16, 24, 32) if curve[a, s]))
