"""How many RIGHT openings does the first token keep when stop tokens stand on the canvas? Arm `gold` of run_night.py: 50 development questions of CoverageQA, both models, both prompts, stop tokens placed by hand, the sampler's own law
(temperature .6, top-p .95). Added after nearest_stop.py had failed to carry over to Dream, so this is description, not a test of a prediction.
usage: python -m experiments.reach_dev.pool.lfcode.right_openings night_cells.jsonl.gz [out.json]"""
import json, sys
import numpy as np
from experiments.reach_dev.pool.lfcode.night_tables import lines

B = 20000
SHOW = ('none0', *(f'{k}{d}' for k, D in (('one', (1, 2, 3, 4, 5, 6, 8, 16)), ('all', (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48)), ('newline', (2, 3, 6))) for d in D))


def share(x, y, I):
    """mean of x over mean of y (same questions) with its bootstrap interval"""
    r = x[I].mean(1) / y[I].mean(1); return [float(x.mean() / y.mean()), *map(float, np.percentile(r, [2.5, 97.5]))]


def main(path, out=None):
    R0 = list(lines(path)); R = [r for r in R0 if r['arm'] == 'gold']; T = {}
    for m in ('llada', 'dream'):
        for mode in ('chat_template', 'unified_fewshot'):
            X = [r['first'] for r in sorted((r for r in R if r['model'] == m and r['prompt_mode'] == mode), key=lambda r: r['id'])]
            if len(X) < 50: print(f'{m} {mode}: {len(X)} of 50 questions, not read'); continue
            I = np.random.default_rng(0).integers(0, len(X), (B, len(X))); at = lambda k, i: np.array([x[k][i] for x in X]); T[f'{m}|{mode}'] = {}
            print(f'\n== {m}, {mode}, {len(X)} questions; empty canvas: {100 * at("none0", 0).mean():.1f}% of the drafts open right, {at("none0", 1).mean():.2f} different right openings expected in 8 drafts\ncanvas | different right openings in 8 drafts, share of the empty canvas | drafts that open right (%) | stop token in first place (%)')
            for k in SHOW:
                s = share(at(k, 1), at('none0', 1), I); T[f'{m}|{mode}'][k] = dict(openings=float(at(k, 1).mean()), left=s, right=float(at(k, 0).mean()), stop=float(at(k, 2).mean())); print(f'{k:9s} {at(k, 1).mean():.2f} | {s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}] | {100 * at(k, 0).mean():.1f} | {100 * at(k, 2).mean():.1f}')
    for mode in ('chat_template', 'unified_fewshot'):  # LLaDA, stop written as real decoding writes it: <|eot_id|>, then <|endoftext|>
        X = [r['first'] for r in sorted((r for r in R0 if r['arm'] == 'turn' and r['prompt_mode'] == mode), key=lambda r: r['id'])]
        if len(X) < 50: continue
        I = np.random.default_rng(0).integers(0, 50, (B, 50)); at = lambda k, i: np.array([x[k][i] for x in X]); T[f'llada|{mode}|eot'] = {}
        print(f'\n== llada, {mode}, <|eot_id|> then <|endoftext|>, 50 questions\ncanvas | options left, share of the empty canvas | different right openings in 8 drafts, share of the empty canvas | drafts that open right (%) | stop token in first place (%)')
        for k in [k for k in SHOW if k in X[0]]:
            e = np.log(at(k, 0) / at('none0', 0)); e = [float(np.exp(e.mean())), *map(float, np.exp(np.percentile(e[I].mean(1), [2.5, 97.5])))]; s = share(at(k, 3), at('none0', 3), I)
            T[f'llada|{mode}|eot'][k] = dict(options=e, openings=float(at(k, 3).mean()), left=s, right=float(at(k, 2).mean()), stop=float(at(k, 4).mean())); print(f'{k:6s} {e[0]:.2f} [{e[1]:.2f}, {e[2]:.2f}] | {at(k, 3).mean():.2f} | {s[0]:.2f} [{s[1]:.2f}, {s[2]:.2f}] | {100 * at(k, 2).mean():.1f} | {100 * at(k, 4).mean():.1f}')
    if out: open(out, 'w').write(json.dumps(T, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:3])
