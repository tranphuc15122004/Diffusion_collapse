"""Figure of the mechanism, English labels, PNG and PDF: accuracy against the number of different right answers in eight drafts, one point per law of the first token. Hollow: what the opening table predicts before any draft is written. Filled: the real run, with 95% intervals over questions. The two arrows are the two moves of the method: flatten, then weight by the self-check.
usage: python -m experiments.reach_dev.pool.lfcode.predict_figure folder outdir"""
import sys
from pathlib import Path
import numpy as np
from experiments.reach_dev.pool.lfcode import paper_tables as pt
from experiments.reach_dev.pool.lfcode.night_figures import GRAY, INK, MUTED, clean, plt
from experiments.reach_dev.pool.lfcode.night_tables import interval
from experiments.reach_dev.pool.lfcode.paper_figures import TITLE, save
from experiments.reach_dev.pool.lfcode.predict_check import LAW, guesses

BLUE, DARK = '#257de0', '#4a4f57'
LABEL = {'openfirst': 'OpenFirst', 'beta0': 'flattened', 'nocheck': "model's law", 'lead': "model's law, T=0.6"}
SIDE = {'openfirst': (0, -20, 'center'), 'beta0': (0, 17, 'center'), 'nocheck': (0, -18, 'center'), 'lead': (0, -18, 'center')}


def main(folder, out):
    Path(out).mkdir(exist_ok=True); C, P = pt.load(folder)[1], guesses(folder); fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0), sharey=True)
    for ax, (m, _) in zip(axes, pt.MODELS):
        real = lambda a, k: interval(np.array([np.mean([x[k] for x in u]) for u in C[m][a].values()])); at = {a: np.mean([*P[m, a].values()], 0) for a in LAW}
        for a, b, word, up in (('nocheck', 'beta0', 'flatten', (-14, -11)), ('beta0', 'openfirst', 'self-check', (14, 10))):
            ax.annotate('', at[b], at[a], arrowprops=dict(arrowstyle='-|>', color='#9aa0a6', lw=1.4, shrinkA=9, shrinkB=9, mutation_scale=12), zorder=1); mid = (at[a] + at[b]) / 2; ax.annotate(word, mid, up, textcoords='offset points', ha='center', va='center', fontsize=9, color=MUTED, style='italic')
        for a in LAW:
            c = BLUE if a == 'openfirst' else DARK; ax.plot(*at[a], 'o', ms=13, mfc='none', mec=c, mew=1.6, zorder=3); dx, dy, ha = SIDE[a]
            ax.annotate(LABEL[a], at[a], (dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=10 if a == 'openfirst' else 9, color=INK if a == 'openfirst' else MUTED, fontweight='bold' if a == 'openfirst' else 'normal')
            if len(C[m].get(a) or {}) == 95: x, y = real(a, 'acc'), real(a, 'groups'); ax.plot(x[0], y[0], 'o', ms=6.5, color=c, zorder=4)
        for a, n in (('det_post', 'Det'), ('egi_paper', 'EGI')): x, y = real(a, 'acc')[0], real(a, 'groups')[0]; ax.plot(x, y, 's', ms=6.5, color=GRAY, zorder=2); ax.annotate(n, (x, y), (-9, 0), textcoords='offset points', ha='right', va='center', fontsize=9, color=MUTED)
        clean(ax); ax.margins(x=.16, y=.16); ax.xaxis.set_major_locator(plt.MaxNLocator(steps=[1, 2, 5, 10], integer=True, nbins=7)); ax.yaxis.set_major_locator(plt.MultipleLocator(.5)); ax.set_title(TITLE[m], loc='left', fontsize=11.5, color=INK, pad=10); ax.set_xlabel('Accuracy (%)')
    axes[0].set_ylabel('Different correct answers in eight drafts'); axes[1].tick_params(labelleft=True)
    mark = lambda label, **k: plt.Line2D([], [], ls='', label=label, **k)
    fig.legend(handles=[mark('predicted from the opening table, before any draft', marker='o', ms=11, mfc='none', mec=DARK, mew=1.6), mark('real run', marker='o', ms=6.5, color=DARK), mark('baseline', marker='s', ms=6.5, color=GRAY)], loc='lower center', ncol=3, frameon=False, fontsize=9, labelcolor=MUTED, handletextpad=.4, columnspacing=2)
    fig.tight_layout(rect=(0, .07, 1, 1)); save(fig, out, 'fig_laws'); print('written:', Path(out) / 'fig_laws.png', {m: [a for a in LAW if len(C[m].get(a) or {}) < 95] for m, _ in pt.MODELS})


if __name__ == '__main__':
    main(*sys.argv[1:])
