"""What the floor changes on the canvas: when the first token and the first stop are written, and how close a stop already is when the first token is written.
usage: python -m experiments.reach_dev.pool.m3lf.mechanism cells.gz [more files]"""
import collections, gzip, json, sys
import numpy as np

T = collections.defaultdict(list)
for f in sys.argv[1:]:
    for r in map(json.loads, filter(str.strip, gzip.open(f, 'rt'))):
        name = r.get('data') or ('newq' if r['id'].startswith('new') else 'covqa')
        for o, s in zip(r['order'] or [], r['stop'] or []):
            o = np.array(o); s = np.array(s, int); b = s.min() if len(s) else len(o)
            before = s[o[s] < o[0]] if len(s) else s
            forced = np.mean([t > p for p, t, _ in r['floor']]) if r.get('floor') else np.nan
            T[name, r['prompt_mode'], r['arm']].append((o[0], o[s].min() if len(s) else np.nan, before.min() if len(before) else np.nan, bool(len(before)) and before.min() <= 2,
                                                        not len(before) or before.min() >= 8, b, np.mean(o[:b] < np.median(o)) if b else np.nan, forced))
print(f"{'data':8s}{'prompt':17s}{'arm':11s}{'draws':>6s}  first token at step | first stop at step | nearest stop then: within 2, none within 8 | answer length | floor active")
for k, v in sorted(T.items()):
    x = np.array(v, float); m = np.nanmean(x, 0)
    print(f'{k[0]:8s}{k[1]:17s}{k[2]:11s}{len(x):6d}  {m[0]:19.1f} | {m[1]:18.1f} | {m[3]:22.2f} {m[4]:18.2f}   | {m[5]:13.1f} | {m[7]:.2f}')
