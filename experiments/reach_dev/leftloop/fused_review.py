"""Run on Colab CPU. Freeze a single DEV finalist and audit position sensitivity."""
import csv, hashlib, json, tarfile
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from .fused import bank_law, BITS, mask_for, unpack
from .fused_metrics import lower, metrics

torch.set_num_threads(1)
base=Path('/content/pac18')
root=base/'lf19'
src=root/'fusion404'
dst=root/'targets_fuse404'
out=dst/'analysis'
out.mkdir(exist_ok=True,parents=True)
(dst/'cells').mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
mod=Path(__file__).parent
rows=list(csv.DictReader((src/'screen.csv').open()))
eligible=[r for r in rows if r['robust']=='True']
# Exploratory tie-break, decided after the 404 screen. Freeze before new seeds.
r=max(eligible,key=lambda x:(round(float(x['rec']),10),round(float(x['dEH']),10),float(x['acc']),-int(x['k'])))
i=int(r['code'])
name='DeferredLeft'
arms=read(mod/'targets_fused3.json')['arms']
spec=arms[name]
assert i==mask_for(spec['fused']) and i==4155
plan=dict(phase=dst.name,arms=arms,seeds=[404],partners=['rcd05','v2'],also_compare=['RecT7W2K1','Early3P10L100','S24wait'])
ver=hashlib.sha256(b''.join((mod/f).read_bytes() for f in ['fused.py','fused_screen.py','fused_metrics.py','fused_review.py'])).hexdigest()
write(dst/'config.json',dict(ver=ver,plan=plan))
write(out/'promote.json',arms)
a=np.load(src/'diagnostic.npz')
v=a['values'][i];refs=a['refs'];times=a['times'][i];observed=a['groups'][i]
n=4096
rng=np.random.default_rng(42871)
draws=np.zeros((n,30,3))
bank=sorted((root/'bank404/records').glob('*.json'))
idx=sorted(range(30),key=lambda j:read(bank[j])['id'])
for jj,j in enumerate(idx):
    row=read(bank[j])
    fire,w=bank_law(row['stats'])
    assert np.array_equal(fire[i],times[jj])
    t=fire[i]
    prob=w[i]
    used=[prob[1:(tt+2 if tt>=0 else 9),b].sum() for b,tt in enumerate(t)]
    result={k:row[k] for k in ('id','seed','revision','item_seed','gold_count','nfe')}
    result.update(arm=name,ver=ver,spec=spec,replay=dict(times=t.tolist(),budget_used=used,solver_gap=.35/2**24))
    for key in ['ids','texts','groups','order']:
        result[key]=[row['branches'][str(tt)][key][b] for b,tt in enumerate(t)]
    def encode(x):return np.array([-1 if v is None else int(v) for v in x])
    assert np.array_equal(encode(result['groups']),observed[jj])
    write(dst/'cells'/f'404_{j:02}_{name}.json',result)
    y=np.stack([encode(row['branches'][str(tt)]['groups']) for tt in range(-1,8)])
    # Resample only time of the first change, under the one frozen rule.
    branch=(rng.random((n,1,8))>prob.cumsum(0)[None,:-1]).sum(1)
    ysim=y[branch,np.arange(8)]
    egi=encode(read(root/'baselines/cells'/f'404_{j:02}_egi.json')['groups'])
    draws[:,jj]=metrics(ysim,egi,y[0])[:,:3]
    draws[:,jj,1]*=100/row['gold_count']
assert np.allclose(draws.mean((0,1)),a['conditional'][i].mean(0),atol=.03)
lo=lower(draws[:,:,0]-refs[:,0],12.5/30)
rec=draws[:,:,1].mean(1)
eh=draws[:,:,2].mean(1)
a3=(lo>=-3)&(rec>refs[:,1].mean())
above=(rec>refs[:,2].mean()+1e-10)
beat=eh>1e-10
stats=dict(code=i,screen=r,by_size={str(k):[len(s),sum(x['gate']=='True' for x in s),sum(x['robust']=='True' for x in s)]
    for k in range(14) for s in [[x for x in rows if int(x['k'])==k]]},
   steps={str(k):int((times==k).sum()) for k in range(-1,8)},conditional_trials=n,
   counts=dict(a3=int(a3.sum()),eh=int(beat.sum()),rec=int(above.sum()),all=int((beat&above&a3).sum())),
   omit={m:rows[i-BITS[m]] for m in unpack(i)},all_robust_common=sorted(set.intersection(*(set(unpack(int(x['code']))) for x in eligible))))
write(out/'sensitivity.json',stats)
print(i,stats['steps'],stats['counts'],stats['all_robust_common'],flush=True)
with tarfile.open(base/'fuse404.tar.gz','w:gz') as tar:tar.add(dst,arcname='lf19/'+dst.name)
