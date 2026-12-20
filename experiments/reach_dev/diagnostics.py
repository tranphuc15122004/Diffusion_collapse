"""Run on Colab. Compute paired statistics only for complete blocks of 10 arms."""
from pathlib import Path
from collections import defaultdict, Counter
import json
from statistics import mean
import numpy as np
from src.data_utils import load_frozen_dataset
from src.metrics.knowledge import match_coverageqa_group_strict_symbols
from .compare import hits, measures, contrast, summary

ARMS = ('pac','v2','risk','det','m3','rcd05','pl15','egi','tlc10','current')
def different(row):
    h = hits(row)
    return 1-sum(n*(n-1) for n in Counter(h).values())/(len(h)*(len(h)-1))

def boundary(ids):
    return next((j for j,t in enumerate(ids) if t in (126081,126348)),len(ids))

def test_signs(paired):
    values = defaultdict(list)
    for (pid,s),d in paired.items():
        values[pid].append([d[k] for k in ['accuracy','recall8','equal_hit']])
    x = np.stack([np.mean(v,axis=0) for v in values.values()])
    signs = np.random.default_rng(42).choice([-1,1], size=(10000,len(x)))
    p = (1+(np.abs(signs@x)>=np.abs(x.sum(0))-1e-10).sum(0))/10001
    return p.tolist()

def analyze():
    ids = set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    items = {i['id']:i for i in load_frozen_dataset('coverageqa',allowed_ids=ids)}
    dataset = defaultdict(dict)
    for path in sorted(Path('cells').glob('*.json')):
        row = json.loads(path.read_text())
        k = row['id'], row['seed']
        if row['arm'] in dataset[k] or k[0] not in items or row['nfe']!=32 or len(row['texts'])!=8:
            raise ValueError(path)
        dataset[k][row['arm']] = row
    cells = {k:v for k,v in dataset.items() if set(v)==set(ARMS)}
    if not cells:
        return {}
    if len({r['revision'] for v in cells.values() for r in v.values()}) != 1:
        raise ValueError('Model version mismatch')
    strict = {}
    for k,rows in cells.items():
        q=items[k[0]]
        strict[k]={a:dict(r,groups=[match_coverageqa_group_strict_symbols(t,q['answers'],q.get('category'))
                                     for t in r['texts']]) for a,r in rows.items()}
    res = dict(n_matched=len(cells), n_by_seed=dict(Counter(k[1] for k in cells)),arms={},vs={})
    for name in ARMS:
        rows = [rows[name] for rows in cells.values()]
        vec = {}
        for k,allrows in cells.items():
            r=allrows[name]
            m=measures(r)
            h=hits(r)
            z=measures(strict[k][name])
            m.update(multi_hit=float(len(h)>=2), multi_group=float(len(set(h))>=2),
                     repeat_only=float(len(h)>=2 and len(set(h))==1),
                     strict_recall8=z['recall8'],strict_acc=z['accuracy'],
                     first_stop=mean(boundary(y) for y in r['ids']),
                     empty=mean(not t.strip() for t in r['texts']))
            vec[k]=m
        detail=summary(vec)
        ev=[(r,e) for r in rows for e in r['events']]
        detail['events']=len(ev)
        detail['steps']=dict(Counter(e['t'] for _,e in ev))
        if ev:
            detail['event_means']={
              'lead0':mean(e['lead_slot']==0 for r,e in ev),
              'lead_visible':mean(e['lead_slot']<boundary(r['ids'][e['draw']]) for r,e in ev),
              'lead_stop':mean(r['ids'][e['draw']][e['lead_slot']] in (126081,126348) for r,e in ev),
              'delta_conf':mean(e['q_c']-e['mu_c'] for r,e in ev),
              'delta_lex':mean(e['q_a']-e['mu_a'] for r,e in ev),
              'delta_exposure':mean(e['exp_rexact']-e['mu_rexact'] for r,e in ev),
              'max_violation':max(e['primal_viol'] for r,e in ev),
              'max_kl':max(e['kl_vs_p'] for r,e in ev)}
        res['arms'][name]=detail
        if name=='pac':
            continue
        paired,common,counts={}, {},Counter()
        for k,batch in cells.items():
            a,b=batch['pac'],batch[name]
            d=contrast(a,b)
            if min(len(hits(a)),len(hits(b)))>=2:
                common[k]=dict(difference=different(a)-different(b),pac=different(a),other=different(b))
            for ga,gb in zip(a['groups'],b['groups']):
                if ga is None and gb is None: counts['both_wrong']+=1
                elif gb is None: counts['recovered']+=1
                elif ga is None: counts['lost']+=1
                elif ga==gb: counts['same_correct']+=1
                else: counts['changed_correct']+=1
            paired[k]=d
        keep=('accuracy','recall8','equal_hit','correct_groups','changed_order','changed_texts','changed_groups','informative')
        stats=summary(paired)
        stats['metrics']={m:v for m,v in stats['metrics'].items() if m in keep}
        stats['switches']=dict(counts)
        stats['distinct_pair_on_common']=summary(common) if common else {}
        stats['unadjusted_p_acc_recall_equalhit']=test_signs(paired)
        strata = {}
        for k in cells:
            n=cells[k]['pac']['gold_count']
            strata[k]='<=5' if n<=5 else '6-15' if n<=15 else '>15'
        stats['strata']={g:summary({k:d for k,d in paired.items() if strata[k]==g}) for g in sorted(set(strata.values()))}
        stats['by_seed']={s:summary({k:d for k,d in paired.items() if k[1]==s}) for s in set(k[1] for k in cells)}
        avg={}
        for pid in sorted(set(k[0] for k in cells)):
            avg[pid]={m:mean(d[m] for k,d in paired.items() if k[0]==pid) for m in keep[:4]}
        stats['questions']=[dict(id=p,question=items[p]['question'],**avg[p]) for p in sorted(avg,key=lambda x:avg[x]['equal_hit'])]
        res['vs'][name]=stats
    return res

if __name__=='__main__':
    r=analyze()
    print(r['n_by_seed'])
    for name,s in r['arms'].items():
        print(name, *[round(s['metrics'][k]['mean'],5) for k in
               ['accuracy','recall8','correct_groups','multi_group','active','tv','strict_recall8']],s['steps'])
    for name,s in r['vs'].items():
        print('vs',name,*[round(s['metrics'][k]['mean'],5) for k in
              ['accuracy','recall8','equal_hit','changed_order','changed_texts','changed_groups']])
    Path('diagnostics.json').write_text(json.dumps(r,allow_nan=False,indent=2))
