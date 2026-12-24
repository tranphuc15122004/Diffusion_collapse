"""Different right answers against the number of independent drafts, CoverageQA test: the drafts of both seeds of a method are pooled (16 per question) and the count is averaged over every subset of K drafts, so no new run is needed. Descriptive, not in the locked criteria.
usage: python -m experiments.reach_dev.pool.lfcode.drafts_figure folder outdir [table.md]"""
import collections, sys
from math import comb
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import paper_tables as pt
from experiments.reach_dev.pool.lfcode.night_figures import INK, MUTED, clean, plt
from experiments.reach_dev.pool.lfcode.night_tables import interval
from experiments.reach_dev.pool.lfcode.paper_figures import TITLE, save

N, SEEDS = 16, (404, 505)
ARMS = {'openfirst': ('OpenFirst', '#257de0', 2.8), 'egi_paper': ('EGI', '#8a8f98', 1.8), 'lfstart2': ('LFstart', '#00a884', 2.2), 'm3': ('M3', '#8a8f98', 1.8), 'daedal': ('DAEDAL', '#8a8f98', 1.8), 'tlc_off32': ('TLC', '#8a8f98', 1.8), 'det_post': ('Det', '#8a8f98', 1.8)}
vn = lambda x, d=2, s='': f'{round(x, d) + 0.:{s}.{d}f}'.replace('.', ',').replace('-', '−')


def curve(cells):
    """questions x number of drafts: expected number of different right answers"""
    out = []
    for i in sorted(cells):
        g = [x for c in cells[i] if c['row']['seed'] in SEEDS for x in c['row']['groups']]; assert len(g) == N, (i, len(g)); n = collections.Counter(x for x in g if x is not None)
        out.append([sum(1 - comb(N - v, k) / comb(N, k) for v in n.values()) for k in range(1, N + 1)])
    return np.array(out)


def apart(y, gap):
    """label heights: as near to y as possible, at least gap apart"""
    at = sorted(range(len(y)), key=lambda i: y[i]); z = list(y)
    for _ in range(200):
        for a, b in zip(at, at[1:]):
            if z[b] - z[a] < gap: m = (z[a] + z[b]) / 2; z[a], z[b] = m - gap / 2, m + gap / 2
    return z


def main(folder, out, table=None):
    C = pt.load(folder)[1]; Path(out).mkdir(exist_ok=True); X = {m: {a: curve(C[m][a]) for a in ARMS if a in C[m] and len(C[m][a]) == 95 and all({c['row']['seed'] for c in v} >= set(SEEDS) for v in C[m][a].values())} for m, _ in pt.MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), sharey=True); K = np.arange(1, N + 1); top = max(v.mean(0)[-1] for m in X for v in X[m].values())
    for ax, (m, _) in zip(axes, pt.MODELS):
        arms = [a for a in X[m]]
        for a in reversed(arms): ax.plot(K, X[m][a].mean(0), color=ARMS[a][1], lw=ARMS[a][2], solid_capstyle='round', zorder=4 if a == 'openfirst' else 3)
        for a, z in zip(arms, apart([X[m][a].mean(0)[-1] for a in arms], .043 * top)): ax.annotate(ARMS[a][0], (N, X[m][a].mean(0)[-1]), (N + .5, z), textcoords='data', va='center', fontsize=10 if a == 'openfirst' else 9, color=INK if a == 'openfirst' else MUTED, fontweight='bold' if a == 'openfirst' else 'normal', annotation_clip=False)
        clean(ax); ax.set_xlim(.6, N + 3.2); ax.set_ylim(0, 1.08 * top); ax.set_xticks([1, 2, 4, 8, 12, 16]); ax.set_xlabel('Independent drafts'); ax.set_title(TITLE[m], loc='left', fontsize=11.5, color=INK, pad=10); ax.axvline(8, color='#c9cdd2', lw=1, ls=(0, (4, 3)), zorder=1)
    axes[0].set_ylabel('Different correct answers'); axes[1].tick_params(labelleft=True); fig.tight_layout(); save(fig, out, 'fig_drafts')
    show = (1, 2, 4, 8, 16); lines = ['| Phương pháp | ' + ' | '.join(f'{b}, {k} bản' for _, b in pt.MODELS for k in show) + ' |', '|' + '---|' * (1 + 2 * len(show))]
    for a in ARMS: lines.append(f'| {ARMS[a][0]} | ' + ' | '.join(vn(X[m][a].mean(0)[k - 1]) if a in X[m] else '–' for m, _ in pt.MODELS for k in show) + ' |')
    lines += ['', '| 8 bản OpenFirst trừ 16 bản của | LLaDA | Dream |', '|---|---|---|']
    for a in list(ARMS)[1:]:
        q = [interval(X[m]['openfirst'][:, 7] - X[m][a][:, 15]) if a in X[m] else None for m, _ in pt.MODELS]; lines.append(f'| {ARMS[a][0]} | ' + ' | '.join('–' if v is None else ('**' if v[1] > 0 or v[2] < 0 else '') + f"{vn(v[0], 2, '+')}" + ('**' if v[1] > 0 or v[2] < 0 else '') + f' [{vn(v[1])}; {vn(v[2])}]' for v in q) + ' |')
    text = '\n'.join(lines) + '\n'; print(text)
    if table: Path(table).write_text(text)


if __name__ == '__main__':
    main(*sys.argv[1:])
