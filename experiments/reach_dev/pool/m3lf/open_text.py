"""PREREG.md, open-ended prompts: the partner's scores (SVP, distinct valid clusters, repetition), paired by prompt.
usage: python -m experiments.reach_dev.pool.m3lf.open_text embed cells.gz sims.json   (cosine similarities from the cloud job)
       python -m experiments.reach_dev.pool.m3lf.open_text score split cells.gz sims.json [cells.gz sims.json ...]"""
import gzip, json, sys
import numpy as np
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import classify_open_outcome_symmetric
from src.metrics.stats import paired_permutation_test

SUBJECTS = ('m3_lf', 'tlc_lf', 'lfstart2', 'm3')
rows = lambda f: [r for r in map(json.loads, filter(str.strip, gzip.open(f, 'rt'))) if r['data'] == 'infchat']
key = lambda r: f"{r['arm']}|{r['seed']}|{r['id']}"
clean = lambda t: (t or '').strip()


def score(texts, sim):
    rep = [per_sample_fourgram_repeat(clean(t)) for t in texts]
    v = [i for i, t in enumerate(texts) if classify_open_outcome_symmetric(clean(t)) == 'substantive' and rep[i] < .05]
    S = np.array(sim); far = [1 - S[i, j] for a, i in enumerate(v) for j in v[a + 1:]]; heads = []
    for i in v:  # greedy clusters: a text opens a new one if no earlier head is within .85
        if not any(S[i, h] >= .85 for h in heads):
            heads.append(i)
    return dict(svp=sum(far) / 28, distinct=len(heads), both_valid=len(far) / 28, distance=np.mean(far) if far else np.nan, rep4=np.mean(rep),
                words=np.mean([len(clean(t).split()) for t in texts]))


def main():
    if sys.argv[1] == 'embed':
        import modal
        out = modal.Function.from_name('m3lf', 'similar').remote({key(r): [clean(t) for t in r['texts']] for r in rows(sys.argv[2])})
        json.dump(out, open(sys.argv[3], 'w')); return print(len(out), 'groups embedded')
    split, files, D = sys.argv[2], sys.argv[3:], {}
    for f, s in zip(files[::2], files[1::2]):
        s = json.load(open(s))
        D.update({(r['arm'], r['seed'], r['id']): score(r['texts'], s[key(r)]) for r in rows(f) if split in ('all', r['split'])})
    ids, seeds, arms = (sorted({k[i] for k in D}) for i in (2, 1, 0))
    arms = [a for a in arms if all((a, s, q) in D for s in seeds for q in ids)]
    print(len(ids), 'prompts', split, 'seeds', seeds); names = ('svp', 'distinct', 'both_valid', 'distance', 'rep4', 'words')
    mean = {a: {n: np.nanmean([D[a, s, q][n] for s in seeds for q in ids]) for n in names} for a in arms}
    for a in sorted(arms, key=lambda a: -mean[a]['svp']):
        print(f'{a:16s}', '  '.join(f'{n} {mean[a][n]:.4f}' for n in names))
    I = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids)))
    for a in SUBJECTS:
        for b in arms:
            if a in arms and a != b:
                line = []
                for n in ('svp', 'distinct', 'distance'):
                    x, y = (np.array([np.nanmean([D[z, s, q][n] for s in seeds]) if not all(np.isnan(D[z, s, q][n]) for s in seeds) else np.nan for q in ids]) for z in (a, b))
                    d = x - y; lo, hi = np.nanpercentile(np.nanmean(d[I], 1), [2.5, 97.5]); line.append(f'{n} {np.nanmean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]')
                    if n == 'svp':
                        p = paired_permutation_test(list(x), list(y)); line[-1] += f" p {p['p_value'] if isinstance(p, dict) else p:.3f}"
                print(f'{a:8s} - {b:15s}', ' | '.join(line))


if __name__ == '__main__':
    main()
