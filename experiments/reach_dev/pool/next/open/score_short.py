"""PREREG_LEAVES.md, short answers: exact expected accuracy and number of different right answers in eight independent drafts, from the stored leaves. The answers stay on the Mac. An open leaf counts with its filled text.
usage (project root): python -m experiments.reach_dev.pool.next.open.score_short"""
import json, math
import numpy as np
from experiments.reach_dev.pool.next import choose as C
from experiments.reach_dev.pool.next.backward.bundle import STORED
from experiments.reach_dev.pool.next.branch import CAP, key
from experiments.reach_dev.pool.next.orders import score as S
from experiments.reach_dev.pool.next.twoway.score import ci
OLD = S.rows('acl2027_paper/ket_qua_b200/trai_truoc_dung_lai.tar.gz')
O = 'experiments/reach_dev/pool/next/open/out/'


def laws(leaves):
    """{version: [(text, chance)]}"""
    clip = lambda v: max(-CAP, min(CAP, v)); ended = [l for l in leaves if l[3]]; mean = math.log(sum(math.exp(l[1] + clip(l[2])) for l in ended) / sum(math.exp(l[1]) for l in ended)) if ended else 0.
    how = dict(cu=(ended, lambda l: l[1] + clip(l[2])), la=(leaves, lambda l: l[1] + clip(l[2])), la_p=(leaves, lambda l: l[1]), la_tb=(leaves, lambda l: l[1] + (clip(l[2]) if l[3] else mean)), cu_p=(ended, lambda l: l[1]), san=(leaves, lambda l: l[1] + (clip(l[2]) if l[3] else -CAP))); out = {}
    for n, (L, f) in how.items():
        if L: w = np.array([f(l) for l in L]); q = np.exp(w - w.max()); out[n] = [(l[0].rstrip('.'), x) for l, x in zip(L, q / q.sum())]
    return out


def value(i, law):
    m = {}
    for t, x in law:
        g = int(C.right(i, t))
        if g >= 0: m[g] = m.get(g, 0.) + x
    m = np.minimum(np.array(list(m.values()) or [0.]), 1); return 100 * m.sum(), (1 - (1 - m) ** 8).sum()


def main():
    for m in C.MODELS:
        try: R = [json.loads(l) for l in open(f'{O}a1_{m}.jsonl')]
        except FileNotFoundError: continue
        V, base, locked, kinds = {}, {}, {}, {}
        for h in 'AB':
            C.open_half(h); d = C.Data(STORED[h], m, set(C.GOLD)); base.update(zip(d.ids, d.base)); kinds.update(zip(d.ids, d.kind))
            for r in OLD:
                if r['model'] == m and r['data'] == h: L = laws([[r['say'][j], x, r['marks'][j], 1] for j, x, *_ in r['trees']['left']]); locked[r['id']] = value(r['id'], L['cu']) if 'cu' in L else tuple(base[r['id']])
            for r in R:
                if r['id'] in C.GOLD:
                    L = laws(r['leaves']); V[r['id'], r['cells']] = {n: value(r['id'], L[n]) if n in L else tuple(base[r['id']]) for n in ('cu', 'cu_p', 'la', 'la_tb', 'la_p', 'san')}; V[r['id'], r['cells']]['hai'] = V[r['id'], r['cells']]['la' if kinds[r['id']] == 'open' else 'cu']  # no ended answer: SCOUT writes, the locked rule
        for c in (16, 64):
            ids = [i for i, k in V if k == c and i in locked]
            if not ids: continue
            B = np.array([base[i] for i in ids]); print(f'== {m}, {c} cells, {len(ids)} questions | Acc, different right answers; difference from the locked version\n  SCOUT  {B[:, 0].mean():.2f} {B[:, 1].mean():.3f}'); old = np.array([locked[i] for i in ids]); print(f'  locked, 16 cells  {old[:, 0].mean():.2f} {old[:, 1].mean():.3f} | requests that SCOUT calls open: {sum(kinds[i] == "open" for i in ids)}')
            ps = [(sum(math.exp(l[1]) for l in r['leaves'] if l[3]), sum(math.exp(l[1]) for l in r['leaves']), r['cost']['all'], r['seconds']) for r in R if r['cells'] == c]; print('  finished %.3f, kept %.3f of the probability; %.0f rows, %.1f s' % tuple(np.mean(ps, 0)))
            for n in ('san', 'cu', 'cu_p', 'la', 'la_tb', 'la_p'):
                x = np.array([V[i, c][n] for i in ids])
                if n == 'san': e, f = ci(x[:, 0] - B[:, 0]), ci(x[:, 1] - B[:, 1]); print(f'  san - SCOUT: Acc {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]  answers {f[0]:+.3f} [{f[1]:+.3f}, {f[2]:+.3f}]')
                a, b = ci(x[:, 0] - old[:, 0]), ci(x[:, 1] - old[:, 1]); print(f'  {n:6s} {x[:, 0].mean():.2f} {x[:, 1].mean():.3f}   {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]  {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]')


if __name__ == '__main__': main()
