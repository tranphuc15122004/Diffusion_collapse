"""Paired analysis of the intersection of complete DEV prompt/seed blocks, on Colab."""
from pathlib import Path
from collections import Counter, defaultdict
import json, csv, itertools
from math import comb
from statistics import mean
import numpy as np

root=Path('/content/pac18')
sweep=root/'sweep18'
out=root/'audit18'
out.mkdir(exist_ok=True)
cfg=json.loads((sweep/'config.json').read_text())
arms=list(cfg['arms'])
refs=list(cfg['refs'])
all_names=arms+refs
raw=defaultdict(dict)
for d in [root/'cells',root/'timed18/cells',sweep/'cells']:
    for p in sorted(d.glob('*.json')):
        r=json.loads(p.read_text())
        if r['arm'] not in all_names: continue
        key=r['id'],r['seed']
        assert r['revision']==cfg['model'] and r['nfe']==32 and len(r['groups'])==8 and len(r['ids'])==8
        assert all(len(x)==64 and 126336 not in x for x in r['ids'])
        assert all(sorted(x)==[t for t in range(1,33) for _ in range(2)] for x in r['order'])
        if r['arm'] in arms:
            assert r['version']==cfg['version']
        assert r['arm'] not in raw[key]
        raw[key][r['arm']]=r
keys=sorted(k for k,v in raw.items() if set(v)==set(all_names))
assert keys
for k in keys:
    assert len({(r['gold_count'],r['item_seed']) for r in raw[k].values()})==1
questions={r['id']:r for r in map(json.loads,(root/'data/frozen/coverageqa.jsonl').read_text().splitlines())}
def H(r): return [g for g in r['groups'] if g is not None]
def W(h,m):
    return sum(1-comb(len(h)-v,m)/comb(len(h),m) for v in Counter(h).values()) if m else 0.
def measure(r):
    h=H(r); u=len(set(h))
    return np.array([len(h)/8,u/r['gold_count'],u,int(u>1),int(len(h)>1 and u==1),int(u==0)])
def delta(a,b):
    x=H(a);y=H(b);m=min(len(x),len(y))
    return np.array([*(measure(a)-measure(b))[:3],W(x,m)-W(y,m),int(m>=2)])
metrics=['acc','rec','groups','multi','single_repeat','zero']
pairs=['acc','rec','groups','eq','informative']
def summarise(mat,names):
    idx=boot if len(mat)==n else np.random.default_rng(42).integers(len(mat),size=(5000,len(mat)))
    meanv=mat.mean(0);interval=np.quantile(mat[idx].mean(1),[.025,.975],axis=0)
    return {name:dict(mean=meanv[j],ci=interval[:,j].tolist(),wins=int((mat[:,j]>1e-9).sum()),losses=int((mat[:,j]<-1e-9).sum())) for j,name in enumerate(names)}
def spread(h):
    # Two distinct, uniformly sampled correct draws, without replacement.
    return 1-sum(v*(v-1) for v in Counter(h).values())/(len(h)*(len(h)-1))
def matched_spread(a,b):
    shared={}
    for k in keys:
        x,y=H(raw[k][a]),H(raw[k][b])
        if min(len(x),len(y))<2:continue
        sx,sy=spread(x),spread(y)
        shared[k]=[sx,sy,sx-sy]
    ids=prompts(shared)
    return dict(n_prompt=len(ids),n_block=len(shared),**(summarise(grouped(shared,ids),['a','b','delta']) if ids else {}))
def fmt(z):return f"{z['mean']:+.4f} [{z['ci'][0]:+.4f},{z['ci'][1]:+.4f}]"
def prompts(kset):
    return sorted({i for i,s in kset})
def grouped(d,pids):
    return np.stack([np.mean([v for (i,s),v in d.items() if i==j],axis=0) for j in pids])
def first_stop(ids):
    return next((i for i,t in enumerate(ids) if t in (126081,126348)),len(ids))
def changed(a,b):
    c=Counter()
    for j in range(8):
        c['draws']+=1
        x,y=a['order'][j],b['order'][j]
        diff=[i for i in range(64) if x[i]!=y[i]]
        c['order']+=bool(diff)
        if diff:
            c['only_after']+=min(diff)>max(first_stop(a['ids'][j]),first_stop(b['ids'][j]))
        c['text']+=a['texts'][j]!=b['texts'][j]
        ga,gb=a['groups'][j],b['groups'][j]
        c['group']+=ga!=gb
        c['rescued']+=ga is not None and gb is None
        c['lost']+=ga is None and gb is not None
    return c

pids=prompts(keys)
n=len(pids)
boot=np.random.default_rng(42).integers(n,size=(5000,n))
signs=np.random.default_rng(42).choice([-1,1],size=(10000,n))
res={'matched':len(keys),'prompts':n,'seeds':dict(Counter(s for i,s in keys)),'arms':{},'pairs':{},'screen':{},'metadata':cfg}
for a in all_names:
    rows=[raw[k][a] for k in keys]
    stats=summarise(grouped({k:measure(raw[k][a]) for k in keys},pids),metrics)
    stats['by_seed']={}
    for seed in sorted({k[1] for k in keys}):
        subset=[raw[k] for k in keys if k[1]==seed]
        m=np.mean([measure(v[a]) for v in subset],0)
        stats['by_seed'][seed]=dict(zip(metrics,m))
        stats['by_seed'][seed].update(da=mean(delta(v[a],v['det'])[0] for v in subset),eq=mean(delta(v[a],v['risk'])[3] for v in subset))
    ev=[(r,e) for r in rows for e in r['events']]
    floor=[z for r in rows for z in r.get('floor_trace',[])]
    stats['steps']=dict(Counter(e['t'] for _,e in ev))
    stats['activation']=len(ev)/(8*len(rows))
    if floor:
        stats['binding_draw_steps']=sum(z['binding'] for z in floor)/(8*len(rows))
        stats['floor_max_violation']=max(z['floor_violation'] for z in floor)
        stats['sum_kl']=sum(z['kl'] for z in floor)/len(rows)
    elif ev:
        stats['sum_kl']=sum(e['kl_vs_p'] for _,e in ev)/(8*len(rows))
        stats['lead_visible']=mean(e['lead_slot'] < first_stop(r['ids'][e['draw']]) for r,e in ev)
        stats['max_violation']=max(e['primal_viol'] for _,e in ev)
    res['arms'][a]=stats
    res['pairs'][a]={}
    for b in ['det','risk','v2','pac','rcd05','first4','tlc10','floorDelay','first1','m3','pl15','egi','current','decline']:
        diff={k:delta(raw[k][a],raw[k][b]) for k in keys}
        mat=grouped(diff,pids)
        entry=summarise(mat,pairs)
        entry['spread']=matched_spread(a,b)
        # Exact accounting in units of Recall. Raw groups minus their expectation
        # at equal hits is the residual associated with unequal hit counts.
        contributions={k:[v[3]/raw[k][a]['gold_count'],v[1]-v[3]/raw[k][a]['gold_count']] for k,v in diff.items()}
        entry['rec_parts']=summarise(grouped(contributions,pids),['equal_hits','extra_hits'])
        pvals=(1+(np.abs(signs@mat)>=np.abs(mat.sum(0))-1e-10).sum(0))/10001
        entry['p_raw']=dict(zip(pairs,pvals))
        entry['changed']=dict(sum((changed(raw[k][a],raw[k][b]) for k in keys),Counter()))
        entry['per_prompt']={i:v.tolist() for i,v in zip(pids,mat)}
        entry['width']={}
        for label,lo,hi in [('small',0,5),('medium',6,15),('large',16,100000)]:
            idx=[j for j,i in enumerate(pids) if lo<=len(questions[i]['answers'])<=hi]
            if idx: entry['width'][label]=dict(n=len(idx),**dict(zip(pairs,mat[idx].mean(0))))
        if n>1:
            loo=(mat.sum(0)-mat)/(n-1)
            entry['loo']=dict(zip(pairs,np.stack((loo.min(0),loo.max(0)),axis=1).tolist()))
        res['pairs'][a][b]=entry
for b,metric in [('risk','eq'),('det','rec'),('rcd05','rec'),('first4','rec')]:
    ordered=sorted(arms,key=lambda a:res['pairs'][a][b]['p_raw'][metric])
    prev=0.
    for j,a in enumerate(ordered):
        entry=res['pairs'][a][b]
        prev=max(prev,min(1.,(len(arms)-j)*entry['p_raw'][metric]))
        entry['holm_'+metric]=prev
chosen=[a for a in arms if res['arms'][a]['by_seed'][101]['da']>=-.03 and res['arms'][a]['by_seed'][101]['eq']>0]
chosen.sort(key=lambda a:(-res['arms'][a]['by_seed'][101]['rec'],-res['arms'][a]['by_seed'][101]['acc'],a))
res['screen']=dict(selected=chosen[:3],preliminary=res['seeds'].get(101)!=30)
if (sweep/'selection.json').exists() and res['seeds'].get(101)==30:
    res['screen']['locked']=json.loads((sweep/'selection.json').read_text())['chosen']
print('Matched',len(keys),n,res['seeds'],res['screen'])
with (out/'table.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['arm','acc_pct','recall_pct','correct_groups','eq_risk','acc_det_pp','recall_rcd05_pp','activation_or_binding_steps','kl_sum','text_change_vs_first4','seed_101_recall_pct','seed_202_recall_pct'])
    for a,x in sorted(res['arms'].items(),key=lambda v:-v[1]['rec']['mean']):
        z=res['pairs'][a]
        def rnd(x):return round(x,4)
        vals=[a,rnd(x['acc']['mean']*100),rnd(x['rec']['mean']*100),rnd(x['groups']['mean']),rnd(z['risk']['eq']['mean']),rnd(z['det']['acc']['mean']*100),rnd(z['rcd05']['rec']['mean']*100),rnd(x.get('binding_draw_steps',x['activation'])),rnd(x.get('sum_kl',0)),z['first4']['changed'].get('text',0),*[rnd(100*x['by_seed'][s]['rec']) if s in x['by_seed'] else '' for s in (101,202)]]
        print(*vals[:6])
        if not x.get('activation') and 'binding_draw_steps' not in x:
            vals[7]=vals[8]=''
        w.writerow(vals)
(out/'audit.json').write_text(json.dumps(res,allow_nan=False))
