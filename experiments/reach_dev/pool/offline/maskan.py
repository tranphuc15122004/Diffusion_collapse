import json,collections,numpy as np
rng=np.random.default_rng(3); R=json.load(open('mask_probe.json')); V={(r['q'],r['h']):r for r in json.load(open('verify.json'))}
for r in R: r['base']=V[r['q'],r['h']]['base']; r['old']=V[r['q'],r['h']]['yesno_open']; r['full']=V[r['q'],r['h']]['yesno']
print('open vs earlier run: correlation %.3f'%np.corrcoef([r['open'] for r in R],[r['old'] for r in R])[0,1])
by=collections.defaultdict(list); [by[r['q']].append(r) for r in R]
for v in by.values():
    m=max(v,key=lambda r:r['base'])
    for r in v: r['mode']=r is m
def per(rows,s):
    b=collections.defaultdict(list); [b[r['q']].append(r) for r in rows]; o={}
    for q,v in b.items():
        p=[r[s] for r in v if r['y']]; n=[r[s] for r in v if not r['y']]
        if p and n: o[q]=np.mean([(a>c)+.5*(a==c) for a in p for c in n])
    return o
ci=lambda a:np.percentile(a[rng.integers(0,len(a),(8000,len(a)))].mean(1),[2.5,97.5])
for name,rows in (('all non-modal',[r for r in R if not r['mode']]),('answer longer than one token',[r for r in R if not r['mode'] and r['len']>1]),('one-token answers',[r for r in R if not r['mode'] and r['len']==1])):
    o=per(rows,'open'); q=sorted(o); print(f'\n{name}: {len(rows)} candidates, {len(q)} questions')
    for s in ('base','open','bare','starts','full'):
        a=np.array([per(rows,s)[k] for k in q]); d=a-np.array([o[k] for k in q]); print(f'  {s:7s} {a.mean():.3f} [{ci(a)[0]:.3f}, {ci(a)[1]:.3f}]  minus open {d.mean():+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}]')
