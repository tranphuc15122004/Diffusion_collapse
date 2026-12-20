"""Colab only. Recompose matched cached interventions with one deadline or none."""
from pathlib import Path
import csv, json, hashlib, tarfile
import numpy as np
import torch
from .fused import optimum
from .fused_metrics import lower, exact, metrics, groups,hits
from .defer_majority import CODE

torch.set_num_threads(1)
root=Path('lf19')
mod=Path(__file__).parent
dst=root/'targets_majority404'
(dst/'cells').mkdir(exist_ok=True,parents=True)
out=root/'deadline_check'
out.mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_text())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False))
def write(p,rows):
    with (out/p).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
def enc(g):return np.array([-1 if z is None else int(z) for z in g])
name='DeferredLeft-M'
arms=read(mod/'targets_majority3.json')['arms']
ver=hashlib.sha256(b''.join((mod/f).read_bytes() for f in ['fused.py','defer_majority.py','confirm_deadline.py'])).hexdigest()
save(dst/'config.json',dict(ver=ver,plan=dict(phase=dst.name,arms=arms,seeds=[404],partners=['rcd05','v2'])))
settings=[(method,deadline) for method in ['DeferredLeft',name] for deadline in [-1,3,4,5,6,7]]
bank=sorted((root/'bank404/records').glob('*.json'))
assert len(bank)==30
data=sorted([(read(p)['id'],j,read(p)) for j,p in enumerate(bank)])
obs=np.zeros((len(settings),30,5));pred=np.zeros((len(settings),30,3));ctrl=np.zeros((30,2))
for j,(_,index,row) in enumerate(data):
    def ref(folder,a):
        val=read(folder/'cells'/f'404_{index:02}_{a}.json')
        assert all(val[k]==row[k] for k in ['id','item_seed','revision','gold_count'])
        return val
    egi=enc(ref(root/'baselines','egi')['groups'])
    tlc=enc(ref(root/'baselines','tlc10')['groups'])
    gold=row['gold_count']
    y=np.stack([enc(row['branches'][str(t)]['groups']) for t in range(-1,8)])
    ctrl[j]=hits(y[0]),100*groups(tlc)/gold
    assert np.array_equal(y[0],enc(ref(Path('round2'),'det')['groups']))
    x=np.array(row['stats'])
    u,valid,left,gap,dep,tv=x[:,:,:6].transpose(2,0,1)
    alt=x[:,:,42:]
    early=optimum(*[torch.from_numpy(k) for k in [alt,gap,dep,tv]],CODE).numpy()
    for i,(a,d) in enumerate(settings):
        spent=np.zeros(8);used=np.zeros(8);fire=np.full(8,-1);w=np.zeros((9,8))
        for t in [1,2]+([] if d<0 else [d]):
            if t<=2:q=early[t]*(.5 if a==name else 1.)
            else:
                m=alt[t].sum(1).clip(0,1)
                q=.9*(left[t]==0)*(np.where(m>=.5,1.,.5*m) if a==name else m)
            z=np.minimum(q*valid[t],((.9-spent)/(1-spent)).clip(0,1))
            w[t+1]=(1-spent)*z
            spent+=w[t+1]
            used[fire<0]=spent[fire<0]
            fire[(fire<0)&(u[t]<z)]=t
        w[0]=1-spent
        assert np.allclose(w.sum(0),1) and w.min()>=0
        g=y[fire+1,np.arange(8)]
        obs[i,j,:3]=metrics(g[None,:],egi,y[0])[0,:3]*[1,100/gold,1]
        obs[i,j,3:]=[(fire>=0).sum(),(fire==d).sum() if d>=0 else 0]
        pred[i,j]=exact(w[None,:],y,egi)[0]*[12.5,100/gold,1]
        if d!=7:continue
        if a=='DeferredLeft':
            assert np.array_equal(fire,ref(root/'targets_fuse404',a)['replay']['times'])
            continue
        r={k:row[k] for k in ['id','seed','revision','gold_count','nfe','item_seed']}
        r.update(arm=name,ver=ver,spec=arms[name],replay=dict(times=fire.tolist(),budget_used=used.tolist(),solver_gap=.35/2**24))
        for key in ['ids','order','texts','groups']:
            r[key]=[row['branches'][str(t)][key][b] for b,t in enumerate(fire)]
        save(dst/'cells'/f'404_{index:02}_{name}.json',r)
lo=lower(obs[:,:,0]-ctrl[:,0],12.5/30)
rows=[]
for i,(a,d) in enumerate(settings):
    m=obs[i].mean(0);p=pred[i].mean(0)
    rows.append(dict(arm=a,deadline=d,acc=m[0]*12.5,rec=m[1],dR=m[1]-ctrl[:,1].mean(),eh=m[2],lo=lo[i],changed=round(m[3]*30),late=round(m[4]*30),expAcc=p[0],expRec=p[1],expEH=p[2]))
assert np.allclose([rows[-1][k] for k in ['acc','rec','eh','expAcc','expRec','expEH']],[72.5,10.0798030936,.2117063492,70.58890252,8.667435036,.0989709388])
write('deadline404.csv',rows)
with tarfile.open('majority404.tgz','w:gz') as f:
    f.add(dst)
    f.add(out,arcname='analysis/deadline_check')
print('Validated frozen DEV results',len(data)*8,flush=True)
