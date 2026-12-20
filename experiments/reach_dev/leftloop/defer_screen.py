"""Only cached DEV404, run on a Colab CPU. Do not read the validation seeds."""
import json, csv, tarfile
from pathlib import Path
import numpy as np
from .defer_concentration import variants
from .defer_diagnostic import dataset, extract, law, first
from .fused_metrics import lower,metrics,exact,groups,hits

data=dataset()
u,raw,features=extract(data)
specs,q=zip(*variants(raw,np.stack([r[1] for r in data])))
w,z=law(np.stack(q))
fire=first(z,u)
assert np.array_equal(np.array([-1,1,2,7])[fire[0]],[r[5]['replay']['times'] for r in data])
n=len(specs)
obs=np.zeros((n,30,9))
pred=np.zeros((n,30,5))
refs=np.zeros((30,4))
dst=Path('concentration404')
dst.mkdir(exist_ok=True)
def save(name,rows):
    with (dst/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
for j,(qid,_,y,b,gold,lead) in enumerate(data):
    g=y[fire[:,j],np.arange(8)]
    obs[:,j,:4]=metrics(g,b['egi'],g[0])
    obs[:,j,1]*=100/gold
    obs[:,j,4:6]=metrics(g,b['rcd05'],b['v2'])[:,2:]
    refs[j]=[hits(y[0]),100*groups(y[0])/gold,100*groups(b['tlc10'])/gold,gold]
    obs[:,j,6]=(fire[:,j]>0).sum(1)
    obs[:,j,7]=((g>=0)&(y[0]<0)).sum(1)
    obs[:,j,8]=((g<0)&(y[0]>=0)).sum(1)
    pred[:,j,:3]=exact(w[:,j],y,b['egi'])
    pred[:,j,1]*=100/gold
    p=(w[:,j]*(y>=0)).sum(1)
    pred[:,j,3]=(p*(1-p)).sum(1)
    pred[:,j,4]=(w[:,j]*((y<0)&(y[0]>=0))).sum((1,2))
def loo(vals):return (vals.sum(1)-vals.max(1))/29
lo=lower(obs[:,:,0]-refs[:,0],12.5/30)
eh=loo(pred[:,:,2])
rlo=loo(pred[:,:,1]-refs[:,2])
def gate(m,lb):
    return bool(lb>=-3 and m[1]>max(refs[:,1].mean(),refs[:,2].mean())+1e-10 and m[2]>1e-10)
rows=[]
for i,(kind,r,e) in enumerate(specs):
    m=obs[i].mean(0);p=pred[i].mean(0)
    # Total variance for a bootstrap sample of 30 prompts with fresh position randomness.
    var=pred[i,:,3].mean()+(pred[i,:,0]-refs[:,0]).var()
    rows.append(dict(i=i,signal=kind,r=r,early=e,acc=12.5*m[0],rec=m[1],eh=m[2],lo=lo[i],gate=gate(m,lo[i]),vsDL=m[3],vs05=m[4],vsV2=m[5],
        changed=int(obs[i,:,6].sum()),rescued=int(obs[i,:,7].sum()),lost=int(obs[i,:,8].sum()),expAcc=p[0]*12.5,expRec=p[1],expEH=p[2],
        expR=p[1]-refs[:,2].mean(),expLost=pred[i,:,4].sum(),minExpEH=eh[i],minExpR=rlo[i],
        condSD=np.sqrt(pred[i,:,3].sum())*12.5/30,sdJoint=12.5*np.sqrt(var/30)))
assert np.allclose([rows[0][k] for k in ['expAcc','expRec','expEH']],[69.936356477,8.44404212,.0403671154])
save('grid.csv',rows)
np.savez_compressed(dst/'scores.npz',obs=obs,pred=pred,refs=refs,w=w,z=z)
def show(rows):
    for r in rows:
        print(r['i'],r['signal'],r['r'],r['early'],[round(float(r[k]),3) for k in ['acc','rec','eh','lo','expAcc','expRec','expEH','minExpEH','expLost','condSD']])
base=rows[0]
pool=[r for r in rows if r['gate'] and r['expEH']>0 and r['expR']>0]
better=[r for r in pool if all(r[k]>=base[k]-1e-10 for k in ['expAcc','expRec','expEH'])]
print('all/observed/expected+observed/improved',n,sum(r['gate'] for r in rows),len(pool),len(better))
show([base])
show(sorted(pool,key=lambda r:-r['expAcc'])[:6])
show(sorted(better,key=lambda r:-r['expEH'])[:5])
with tarfile.open('concentration404.tgz','w:gz') as f:
    f.add(dst)
    f.add('defer_diagnostic.json',arcname=dst.name+'/diagnostic.json')
