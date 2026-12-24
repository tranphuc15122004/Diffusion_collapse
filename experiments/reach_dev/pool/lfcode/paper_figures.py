"""Figures for the paper, English labels, PNG and PDF, from the same cells as paper_tables.py. fig_plane: accuracy against Recall@8 on the CoverageQA test questions; fig_first: options left to the first token against the distance of the nearest stop token, real decoding and the same tokens placed by hand.
usage: python -m experiments.reach_dev.pool.lfcode.paper_figures folder outdir        folder: night/; the second figure needs final_cells.jsonl.gz and mech_rows*.json"""
import collections, json, math, sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import final_report as fr, paper_tables as pt
from experiments.reach_dev.pool.lfcode.night_figures import GRAY, INK, MUTED, clean, plt
from experiments.reach_dev.pool.lfcode.night_tables import lines, partner
from experiments.reach_dev.pool.lfcode.stop_kind import NAME

TITLE = {'llada': 'LLaDA-8B-Instruct', 'dream': 'Dream-v0-Instruct-7B'}
OURS = {pt.MAIN: ('#257de0', 'OpenFirst'), 'lfstart2': ('#00b894', 'LFstart')}
BASE = {'det_post': 'Det', 'tlc_off32': 'TLC', 'egi_paper': 'EGI', 'm3': 'M3', 'daedal': 'DAEDAL'}
TABLE = {'official_tlc': 'TLC', 'official_daedal': 'DAEDAL', 'official_eoser': 'EOSER', 'official_srd': 'SRD', 'official_taps': 'TAPS', 'official_tct': 'TCT'}


def spread(points, ax):
    """one label per point: the nearest free place around the mark, clear of every mark, of the other labels and of the frame; a thin line when it sits further away or another mark is about as near"""
    pt_ = lambda xy: ax.transData.transform(xy) * 72 / ax.figure.dpi; marks = [pt_(p[:2]) for p in points]; box0 = ax.get_window_extent(); x0, y0, x1, y1 = (v * 72 / ax.figure.dpi for v in (box0.x0, box0.y0, box0.x1, box0.y1)); done = []
    for i, (x, y, text, strong) in sorted(enumerate(points), key=lambda p: (-p[1][3], -p[1][1])):
        X, Y = marks[i]; w, h = (6.9 if strong else 5.5) * len(text), 11; best = None
        for r in (11, 17, 25, 33, 42, 52):
            for turn, a in enumerate((0, 25, -25, 180, 155, -155, 50, -50, 130, -130, 90, -90)):
                dx, dy = r * math.cos(math.radians(a)), r * math.sin(math.radians(a)); ha = 'center' if abs(a) == 90 else 'left' if abs(a) < 90 else 'right'; l = X + dx - dict(left=0, right=w, center=w / 2)[ha]; b = (l, Y + dy - h / 2, l + w, Y + dy + h / 2)
                hit = sum(min(b[2], d[2]) > max(b[0], d[0]) and min(b[3], d[3]) > max(b[1], d[1]) for d in done) + sum(b[0] - 6 < q[0] < b[2] + 6 and b[1] - 5 < q[1] < b[3] + 5 for j, q in enumerate(marks) if j != i or r < 11) + (b[0] < x0 + 2 or b[2] > x1 or b[1] < y0 + 2 or b[3] > y1)
                near = [math.hypot(max(b[0] - q[0], 0, q[0] - b[2]), max(b[1] - q[1], 0, q[1] - b[3])) for q in marks]; unclear = min(v for j, v in enumerate(near) if j != i) < near[i] + 5; cost = 1000 * hit + 14 * unclear + r + .4 * turn
                if best is None or cost < best[0]: best = cost, dx, dy, ha, b, unclear or r > 17
        _, dx, dy, ha, b, line = best; done.append(b)
        ax.annotate(text, (x, y), (dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=10 if strong else 9, color=INK if strong else MUTED, fontweight='bold' if strong else 'normal', zorder=5, arrowprops=dict(arrowstyle='-', color='#8a8a8a', lw=.8, shrinkA=0, shrinkB=5) if line else None)


def save(fig, out, name):
    for e in ('png', 'pdf'): fig.savefig(Path(out) / f'{name}.{e}', facecolor='white')
    plt.close(fig)


def plane(folder, out):
    C = pt.load(folder)[1]; fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2)); axes_labels = []
    for ax, (m, _) in zip(axes, pt.MODELS):
        at = lambda a: (fr.mean(C[m], a, 'acc'), fr.mean(C[m], a, 'recall')); labels, P = [], partner()[m]
        for a, n in TABLE.items():
            if a in P and not any(n == v and k in C[m] for k, v in BASE.items()): x = 100 * P[a]['cov_acc'], 100 * P[a]['cov_recall']; ax.plot(*x, 'o', ms=8, mfc='white', mec=GRAY, mew=1.6); labels.append((*x, n, 0))
        for names, kw in ((BASE, dict(marker='o', ms=9, color=GRAY)),):
            for a, n in names.items():
                if a in C[m]: ax.plot(*at(a), ls='', mec='white', mew=1.5, zorder=3, **kw); labels.append((*at(a), n, 0))
        for a, (c, n) in OURS.items():
            if a in C[m]: ax.plot(*at(a), 'o', ms=12, color=c, mec='white', mew=1.5, zorder=4); labels.append((*at(a), n, 1))
        X, Y = [p[0] for p in labels], [p[1] for p in labels]; px, py = .1 * (max(X) - min(X)), .12 * (max(Y) - min(Y)); ax.set_xlim(min(X) - px, max(X) + 2.4 * px); ax.set_ylim(min(Y) - py, max(Y) + py); clean(ax)
        ax.set_title(TITLE[m], loc='left', fontsize=11.5, color=INK, pad=10); ax.set_xlabel('Accuracy (%)'); ax.set_ylabel('Recall@8 (%)'); axes_labels.append((ax, labels))
    mark = lambda label, **k: plt.Line2D([], [], ls='', label=label, **dict(dict(marker='o', ms=9, mec='white'), **k))
    h = [mark('this paper', color=OURS[pt.MAIN][0]), mark('this paper, order only', color=OURS['lfstart2'][0]), mark('baseline, our runs', color=GRAY), mark('baseline, averages of the official code', ms=7, mfc='white', mec=GRAY, mew=1.6)]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=9, labelcolor=MUTED, handletextpad=.3, columnspacing=1.8); fig.tight_layout(rect=(0, .07, 1, 1)); fig.canvas.draw(); [spread(l, ax) for ax, l in axes_labels]; save(fig, out, 'fig_plane')


def near_stop(model, S, R):
    """per distance of the nearest stop token: options left in real decoding, by hand, and their ratio, each with a 95% interval over questions; same definitions as stop_kind.main, both kinds of stop token together"""
    hand = {(dict(hand='eos', turn='eot')[r['arm']], r['id'], c): math.log(v[0] / r['first']['none0'][0]) for r in R if r['arm'] != 'gold' for c, v in r['first'].items() if c.startswith('all')}; out = {}
    for d in sorted({int(c[3:]) for _, _, c in hand}):
        q = collections.defaultdict(list); [q[s[2]].append((s[5], s[6], hand[NAME.get(s[4]), s[2], f'all{d}'])) for s in S if s[3] == d and (NAME.get(s[4]), s[2], f'all{d}') in hand]
        if len(q) < 10: continue
        a, b = (np.array([sum(x[j] * x[1] for x in v) / sum(x[1] for x in v) for v in q.values()]) for j in (0, 2)); I = np.random.default_rng(0).integers(0, len(a), (20000, len(a))); f = lambda v: [float(np.exp(v.mean())), *map(float, np.exp(np.percentile(v[I].mean(1), [2.5, 97.5])))]
        out[d] = dict(questions=len(q), real=f(a), hand=f(b), ratio=f(a - b))
    return out


def tables(data, cells, *rows):
    R = [r for r in lines(cells) if r['data'] == data and r['prompt_mode'] == 'chat_template' and r['arm'] in ('hand', 'turn', 'gold')]; D = [json.load(open(p)) for p in rows]
    return {m: near_stop(m, [s for d in D for s in d['states'] if s[0] == m], [r for r in R if (r.get('model') or 'llada') == m]) for m, _ in pt.MODELS}  # all orders that were logged, as in stop_kind


def first(T, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), sharey=True)
    for ax, (m, _) in zip(axes, pt.MODELS):
        D = sorted(T[m]); real, hand = (100 * np.array([T[m][d][k] for d in D]) for k in ('real', 'hand')); ax.fill_between(D, real[:, 1], real[:, 2], color='#6a4ce2', alpha=.1, lw=0)
        ax.plot(D, real[:, 0], color='#6a4ce2', lw=2, solid_capstyle='round', label='real decoding (band: 95% interval)'); ax.plot(D, hand[:, 0], 'o', ms=8, mfc='white', mec=INK, mew=1.5, label='same stop tokens placed by hand, empty canvas', zorder=3); clean(ax)
        ax.set_xscale('log', base=2); ax.set_xlim(.9, 66); ax.set_xticks([1, 2, 4, 8, 16, 32], ['1', '2', '4', '8', '16', '32']); ax.minorticks_off(); ax.set_ylim(0, 125); ax.axhline(100, color=GRAY, lw=1); ax.set_xlabel('Distance from the first position to the nearest stop token'); ax.set_title(TITLE[m], loc='left', fontsize=11.5, color=INK, pad=10)
    axes[0].set_ylabel('Options left to the first token\n(% of the empty canvas)'); axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc='lower right'); fig.tight_layout(); save(fig, out, 'fig_first')


if __name__ == '__main__':
    N, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(exist_ok=True); plane(N, out); new = sorted(N.glob('mech_rows*.json'))
    if new: T = tables('covtest', N / 'final_cells.jsonl.gz', *new); first(T, out); (N / 'near_stop.json').write_text(json.dumps(T, indent=1))
    print('written:', sorted(p.name for p in out.glob('fig_*')))
