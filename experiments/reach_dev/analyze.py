"""Report paired DEV effects and integrate out the K independent mixture coins."""
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from src.metrics.stats import exact_hypergeometric_expected_groups as richness


def paired(a, b, n):
    left = [x for x in a if x is not None]
    right = [x for x in b if x is not None]
    m = min(len(left), len(right))
    return np.array([(len(left)-len(right))/8, (len(set(left))-len(set(right)))/n,
                     richness(left, m)-richness(right, m), float(m >= 2)])


def effects(r):
    w = r['weight']
    ref, new, force = [r[key]['groups'] for key in ('risk', 'candidate', 'force_diagnostic')]
    if any(len(x) != 8 for x in (ref, new, force)):
        raise ValueError('Incomplete fork')
    integrated = np.zeros(4)
    for switch in itertools.product((0, 1), repeat=8):
        h = sum(switch)
        arm = [force[i] if s else ref[i] for i, s in enumerate(switch)]
        integrated += w**h * (1-w)**(8-h) * paired(arm, ref, r['gold_count'])
    return np.stack([paired(new, ref, r['gold_count']), integrated, paired(force, ref, r['gold_count'])])


def summarize(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if (len({r['id'] for r in rows}) != len(rows)
            or len({(r['arch'], r['mode'], r['seed'], r['revision']) for r in rows}) != 1):
        raise ValueError('Duplicate prompts or mixed runs')
    usable = [r for r in rows if 'weight' in r]
    report = dict(arch=rows[0]['arch'], mode=rows[0]['mode'], n_read=len(rows), n_eligible=len(usable),
                  mean_tv_including_skips=sum(r['trace'][-1]['tv'] for r in usable)/len(rows))
    if not usable:
        return report
    ds = np.stack([effects(r) for r in usable])
    rng = np.random.default_rng(42)
    boot = ds[rng.integers(len(ds),size=(5000,len(ds)))].mean(axis=1)
    for h, label in enumerate(['sampled','mixture_diagnostic','forced_diagnostic']):
        report[label] = {key: dict(mean_eligible=float(ds[:,h,k].mean()),
                                   mean_with_skips_zero=float(ds[:,h,k].sum()/len(rows)),
                                   ci95=np.quantile(boot[:,h,k],[.025,.975]).tolist())
                         for k,key in enumerate(['delta_accuracy','delta_recall8','delta_equal_hit','fraction_m_ge_2'])}
    return report


if __name__ == '__main__':
    for filename in sys.argv[1:]:
        print(json.dumps(summarize(filename), indent=2))
