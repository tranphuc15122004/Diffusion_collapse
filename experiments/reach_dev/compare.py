"""Paired prompt-level summaries for complete or explicitly partial CoverageQA runs."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
import numpy as np

from src.metrics.stats import exact_hypergeometric_expected_groups as rarefy


def hits(row):
    return [x for x in row['groups'] if x is not None]


def measures(row):
    h = hits(row)
    u = len(set(h))
    n = row['gold_count']
    return dict(accuracy=len(h)/8, recall8=u/n, normalized_recall=u/min(n,8),
                correct_groups=u, distinct_text=len(set(row['texts'])),
                zero_hit=float(not h), one_correct_group=float(u==1),
                duplicates=(len(h)-u)/8, active=len(row['events'])/8,
                tv=sum(x['tv_vs_p'] for x in row['events'])/8,
                kl=sum(x['kl_vs_p'] for x in row['events'])/8)


def contrast(a,b):
    x,y = measures(a),measures(b)
    out = {k:x[k]-y[k] for k in x}
    left,right = hits(a),hits(b)
    m = min(len(left),len(right))
    out['equal_hit'] = rarefy(left,m)-rarefy(right,m)
    out['informative'] = float(m>=2)
    for key in ('order','texts','groups'):
        out['changed_'+key] = sum(l!=r for l,r in zip(a[key],b[key]))/8
    return out


def summary(data):
    prompt = defaultdict(list)
    for (pid,seed),v in data.items():
        prompt[pid].append(list(v.values()))
    ids = sorted(prompt)
    vals = np.stack([np.mean(prompt[i],axis=0) for i in ids])
    indices = np.random.default_rng(42).integers(len(ids),size=(5000,len(ids)))
    boot = vals[indices].mean(1)
    keys = list(next(iter(data.values())))
    stats = {}
    for j,k in enumerate(keys):
        stats[k] = dict(mean=float(vals[:,j].mean()),
                        ci95=np.quantile(boot[:,j],[.025,.975]).tolist(),
                        positive=int((vals[:,j]>1e-10).sum()), negative=int((vals[:,j]<-1e-10).sum()))
    return dict(n_prompt=len(ids), n_cells=len(data), metrics=stats)


def report(path):
    by_arm = defaultdict(dict)
    signatures = set()
    for p in Path(path).glob('*.json'):
        row = json.loads(p.read_text())
        key = row['id'],row['seed']
        arm = row['arm']
        if key in by_arm[arm] or len(row['groups'])!=8 or row['nfe']!=32:
            raise ValueError(p)
        signatures.add((row['revision'],row.get('backend','colab')))
        by_arm[arm][key] = row
    if len(signatures)!=1 or 'pac' not in by_arm:
        raise ValueError('Missing PAC or mixed experiments')
    common = set.intersection(*(set(m) for m in by_arm.values()))
    if not common:
        raise ValueError('No matched prompts')
    result = dict(signature=signatures.pop(), seeds=sorted({s for _,s in common}),
                  counts={k:len(v) for k,v in by_arm.items()}, arms={}, pac_minus={})
    for name, rows in sorted(by_arm.items()):
        events = [e for k in common for e in rows[k]['events']]
        aggregate = summary({k:measures(rows[k]) for k in sorted(common)})
        aggregate['activation_step'] = dict(Counter(e['t'] for e in events))
        aggregate['max_violation'] = max((e['primal_viol'] for e in events), default=None)
        aggregate['screens'] = dict(sum((Counter(rows[k]['screens']) for k in common),Counter()))
        aggregate['mean_when_active'] = {k:float(np.mean([e[k] for e in events]))
            for k in ('tv_vs_p','kl_vs_p','delta_g','mu_c','q_c','mu_rexact','exp_rexact','mu_a','q_a')
            if events}
        result['arms'][name] = aggregate
        if name=='pac':
            continue
        paired = {}
        for k in sorted(common):
            a,b = by_arm['pac'][k],rows[k]
            if (a['gold_count'],a['item_seed'])!=(b['gold_count'],b['item_seed']):
                raise ValueError(k)
            paired[k] = contrast(a,b)
        effect = summary(paired)
        effect['by_seed'] = {s:summary({k:d for k,d in paired.items() if k[1]==s})['metrics']
                             for s in result['seeds']}
        effect['per_prompt_seed'] = [dict(id=i,seed=s,**d) for (i,s),d in paired.items()]
        result['pac_minus'][name] = effect
    return result

if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),indent=2,allow_nan=False))
