"""Figures for the summary. (1) accuracy against Recall@8 on the CoverageQA test questions, one panel per model; (2) first-token options against the nearest stop token: real decoding and stop tokens placed by hand, both models, from stop_kind.py; (3) the same for LLaDA with the few-shot prompt, from nearest_stop.py.
usage: python -m experiments.reach_dev.pool.lfcode.night_figures folder outdir       folder as for night_tables, plus nearest_stop.json and stop_kind.json"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import acc, lines, partner, rec, units

INK, MUTED, GRID, GRAY = '#191919', '#666666', '#e6e6e6', '#9c9c9c'
OURS = {'budget': ('#257de0', 'budget', 'budget (method chính)'), 'open': ('#f47230', 'open', 'open (bản mở đầu thứ nhất)'), 'lfstart2': ('#00b894', 'LFstart2', 'LFstart2')}
HERE = {'m3': 'M3', 'egi_paper': 'EGI', 'tlc_off32': 'TLC', 'det': 'Det'}
TABLE = {'b0_det': 'Det', 'egi_paper': 'EGI', 'official_tlc': 'TLC', 'official_daedal': 'DAEDAL', 'official_eoser': 'EOSER', 'official_srd': 'SRD', 'official_taps': 'TAPS', 'official_tct': 'TCT'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 1, 'figure.dpi': 160})


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False); ax.grid(True, color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0)


def spread(points, ax, gap=11):
    """label offsets in points: right of the mark, moved up or down until no two labels meet"""
    done = []
    for x, y, text, strong in sorted(points, key=lambda p: -p[3]):
        X, Y = ax.transData.transform((x, y)) * 72 / ax.figure.dpi; w = 6.2 * len(text) * (1.05 if strong else .95)
        for dx, dy, ha in [(8, d, 'left') for d in (0, 9, -9, 16, -16)] + [(-8, d, 'right') for d in (0, 9, -9, 16, -16)] + [(8, d, 'left') for d in (24, -24, 32, -32)]:
            box = (X + dx if ha == 'left' else X + dx - w, Y + dy - gap / 2, X + dx + w if ha == 'left' else X + dx, Y + dy + gap / 2)
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in done) and all(not (box[0] - 4 < q[0] < box[2] + 4 and box[1] - 4 < q[1] < box[3] + 4) for q in [ax.transData.transform((p[0], p[1])) * 72 / ax.figure.dpi for p in points if (p[0], p[1]) != (x, y)]): break
        done.append(box); ax.annotate(text, (x, y), (dx, dy), textcoords='offset points', ha=ha, va='center', fontsize=10 if strong else 9, color=INK if strong else MUTED, fontweight='bold' if strong else 'normal', arrowprops=dict(arrowstyle='-', color=GRID, lw=1, shrinkA=0, shrinkB=4) if abs(dy) > 12 else None)


def plane(folder, out):
    folder = Path(folder); new = list(lines(folder / 'night_cells.jsonl.gz')); base = [dict(r, model='llada', data='covtest') for r in lines(folder / 'test_base.jsonl.gz')]; fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2)); drawn = 0
    for ax, model, title in zip(axes, ('llada', 'dream'), ('LLaDA-8B-Instruct', 'Dream-v0-Instruct-7B')):
        D = units([r for r in new + base if r.get('model') == model and r['data'] == 'covtest'], lambda r: (acc(r), rec(r))); at = {a: np.mean([np.mean(u, 0) for u in d.values()], 0) for a, d in D.items() if len(d) == 95 and min(map(len, d.values())) >= 2}; at['det'] = at.pop('det_post', at.get('det')); labels = []  # Det as the partner's Phase C ran it, once that run is complete
        T = {TABLE[a]: (100 * p['cov_acc'], 100 * p['cov_recall']) for a, p in partner()[model].items()}
        for n, (x, y) in T.items():
            if n not in {HERE[a] for a in at if a in HERE}: ax.plot(x, y, 'o', ms=8, mfc='white', mec=GRAY, mew=1.6); labels.append((x, y, n, 0))
        for a, n in HERE.items():
            if a in at: ax.plot(*at[a], 'o', ms=9, color=GRAY, mec='white', mew=1.5); labels.append((*at[a], n, 0))
        for a, (c, n, _) in OURS.items():
            if a in at: ax.plot(*at[a], 'o', ms=12, color=c, mec='white', mew=1.5, zorder=3); labels.append((*at[a], n, 1)); drawn += 1
        X, Y = [p[0] for p in labels], [p[1] for p in labels]; px, py = .1 * (max(X) - min(X)), .12 * (max(Y) - min(Y)); ax.set_xlim(min(X) - px, max(X) + 3 * px); ax.set_ylim(min(Y) - py, max(Y) + py); clean(ax)
        ax.set_title(title, loc='left', fontsize=11.5, color=INK, pad=10); ax.set_xlabel('Độ chính xác (%)'); ax.set_ylabel('Recall@8 (%)'); fig.canvas.draw(); spread(labels, ax)
    h = [plt.Line2D([], [], marker='o', ls='', ms=9, color=OURS[a][0], mec='white', label=OURS[a][2]) for a in OURS] + [plt.Line2D([], [], marker='o', ls='', ms=8, color=GRAY, mec='white', label='baseline, tự chạy cùng câu'), plt.Line2D([], [], marker='o', ls='', ms=7, mfc='white', mec=GRAY, mew=1.6, label='baseline, bảng Phase C')]
    fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=9, labelcolor=MUTED, handletextpad=.3, columnspacing=1.6); fig.suptitle('CoverageQA test, 95 câu, prompt chat: càng lên cao và sang phải càng tốt', x=.045, ha='left', fontsize=12.5, color=INK); fig.tight_layout(rect=(0, .06, 1, .97)); fig.savefig(Path(out) / 'acc_recall_test.png', facecolor='white'); return drawn


def matched(folder, out):
    """real decoding against the same stop tokens placed by hand, same questions, one panel per model"""
    T = json.loads((Path(folder) / 'stop_kind.json').read_text()); fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True)
    for ax, model, title in zip(axes, ('llada', 'dream'), ('LLaDA-8B-Instruct', 'Dream-v0-Instruct-7B')):
        S = T[f'{model}|chat_template']['states']; D = sorted(int(k[3:]) for k in S if k.startswith('any')); real, hand = (np.array([S[f'any{d}'][k] for d in D]) * 100 for k in ('real', 'hand'))
        ax.fill_between(D, real[:, 1], real[:, 2], color='#6a4ce2', alpha=.1, lw=0); ax.plot(D, real[:, 0], color='#6a4ce2', lw=2, solid_capstyle='round', label='giải mã thật (dải mờ: khoảng 95%)'); ax.plot(D, hand[:, 0], 'o', ms=8, mfc='white', mec=INK, mew=1.5, label='đặt tay đúng dấu đó lên canvas trống', zorder=3); clean(ax)
        ax.set_xscale('log', base=2); ax.set_xlim(.9, 66); ax.set_xticks([1, 2, 4, 8, 16, 32], ['1', '2', '4', '8', '16', '32']); ax.minorticks_off(); ax.set_ylim(0, 160); ax.set_yticks(range(0, 151, 25)); ax.axhline(100, color=GRAY, lw=1); ax.set_xlabel('Dấu kết thúc gần nhất cách token đầu mấy ô'); ax.set_title(title, loc='left', fontsize=11.5, color=INK, pad=10)
    axes[0].set_ylabel('Lựa chọn còn lại của token đầu (% canvas trống)'); axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc='upper left')
    fig.suptitle('Chỉ riêng dấu kết thúc đã làm token đầu mất lựa chọn: đặt tay cho cùng mức mất như giải mã thật', x=.045, ha='left', fontsize=12.5, color=INK)
    fig.text(.045, .012, '50 câu dev, prompt chat. Chỉ các lúc chưa có token nội dung nào. Mỗi điểm so cùng loại dấu và cùng các câu hỏi, nên các điểm khác nhau có số câu khác nhau (18 đến 50).', fontsize=8, color=MUTED); fig.tight_layout(rect=(0, .035, 1, .97)); fig.savefig(Path(out) / 'first_token_real_vs_hand.png', facecolor='white'); plt.close(fig)


def nearest(folder, out):
    """LLaDA, few-shot prompt. Left: real decoding, one mark per writing order; right: the same pooled curve with <|endoftext|> placed by hand on an empty canvas, from position 2 on (at position 1 real decoding writes <|eot_id|>)"""
    T = json.loads((Path(folder) / 'nearest_stop.json').read_text()); P = {k: v for k, v in T['placed']['unified_fewshot'].items() if k not in ('wall1', 'one1')}; mid = lambda b: float(np.sqrt(np.prod([int(v) for v in b.split('-')])))
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True); A = T['fine']['all']; b = [k for k in A if k != '64-64']; x = [mid(k) for k in b]; m, lo, hi = (np.array([100 * A[k][i] for k in b]) for i in range(3))
    for ax, title in zip(axes, ('Lúc giải mã thật: ba thứ tự ghi', 'Đặt tay dấu kết thúc lên canvas trống')):
        ax.fill_between(x, lo, hi, color='#6a4ce2', alpha=.1, lw=0); ax.plot(x, m, color='#6a4ce2', lw=2, solid_capstyle='round', label='giải mã thật, gộp các thứ tự (dải mờ: khoảng 95%)'); clean(ax); ax.set_xscale('log', base=2); ax.set_xlim(.9, 66); ax.set_xticks([1, 2, 4, 8, 16, 32, 63], ['1', '2', '4', '8', '16', '32', '63']); ax.minorticks_off(); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25)); ax.set_xlabel('Dấu kết thúc gần nhất cách token đầu mấy ô'); ax.set_title(title, loc='left', fontsize=11.5, color=INK, pad=10)
    for a, k, n, c in (('det', 'o', 'Det', '#4a4a4a'), ('tlc10', 's', 'TLC', GRAY), ('lfstart2', '^', 'LFstart2', '#00b894')): F = T['fine'][a]; axes[0].plot([mid(v) for v in F if v != '64-64'], [100 * F[v][0] for v in F if v != '64-64'], k, ms=8, color=c, mec='white', mew=1.2, label=n, zorder=3)
    for kind, k, n in (('one', 'D', 'đặt một dấu ở ô d'), ('wall', 's', 'đặt dấu từ ô d đến hết')): d = sorted(int(v[len(kind):]) for v in P if v.startswith(kind)); axes[1].plot(d, [100 * P[f'{kind}{v}'][0] for v in d], k, ms=8, mfc='white' if kind == 'one' else INK, mec=INK if kind == 'one' else 'white', mew=1.4, label=n, zorder=3)
    axes[0].set_ylabel('Lựa chọn còn lại của token đầu (% canvas trống)'); [ax.legend(frameon=False, fontsize=9, labelcolor=MUTED, loc='lower right') for ax in axes]
    fig.suptitle('Dấu kết thúc càng sát đầu câu, token đầu càng ít lựa chọn (LLaDA, prompt few-shot)', x=.045, ha='left', fontsize=12.5, color=INK); fig.text(.045, .012, '50 câu dev, 2 seed, chỉ các lúc chưa có token nội dung nào. Số lựa chọn = exp(entropy) theo luật của chính mô hình, trên token nội dung. Đặt tay từ ô 2: ở ô 1, giải mã thật dùng loại dấu khác.', fontsize=8, color=MUTED); fig.tight_layout(rect=(0, .035, 1, .97)); fig.savefig(Path(out) / 'first_token_nearest_stop.png', facecolor='white'); plt.close(fig)


if __name__ == '__main__':
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True); nearest(sys.argv[1], sys.argv[2]); matched(sys.argv[1], sys.argv[2])
    if (Path(sys.argv[1]) / 'night_cells.jsonl.gz').exists(): print('own arms drawn', plane(sys.argv[1], sys.argv[2]))
