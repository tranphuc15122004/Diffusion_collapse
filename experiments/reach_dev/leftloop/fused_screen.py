"""Full factorial over compatible modules of a single online policy, DEV 404."""
from pathlib import Path
import numpy as np, torch, json, time, csv, hashlib, tarfile
from .fused import bank_law, MODULES,mask_for,unpack
from .fused_metrics import metrics, lower, exact, hits, groups, boot
from .position_expectation import score,checks
torch.set_num_threads(1)
base=Path('/content/pac18')
root=base/'lf19'
dest=root/'fusion404'
dest.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text())
def encode(g):return np.array([-1 if v is None else int(v) for v in g],dtype=np.int16)
def save(name,rows):
    with (dest/name).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
controls={
 'H90':('targets6',[]),'B90wait':('targets7',['wait']),'TimeEnd2':None,
 'Cost10':('targets8',['cheap']),'DriftFee25':('targets8',['drift']),
 'Gap80':('targets8',['gap']),'Alt1':('targets8',['dominant']),
 'RegP10L150':('targets10',['cheap','gap','regularize']),
 'Early3P10L100':('targets10',['cheap','early','gap']),
 'MassT3P10V50':('targets11',['cheap','early','gap','mass']),
 'BandT3P10V65':('targets11',['cheap','early','gap','band'])}
controls={k:v for k,v in controls.items() if v}
N=2**len(MODULES)
v=np.zeros((N,30,10))
avg=np.zeros((N,30,3))
pref=np.zeros((30,8))
acts=np.zeros((N,30,8),dtype=np.int8)
outcomes=np.zeros((N,30,8),dtype=np.int16)
bank=sorted((root/'bank404/records').glob('*.json'))
assert len(bank)==30 and hashlib.sha256(b''.join(p.read_bytes() for p in bank)).hexdigest()==read(root/'targets11/config.json')['evidence_hash']
assert checks()<1e-10
start=time.monotonic()
idx=sorted(range(30),key=lambda i:read(bank[i])['id'])
tested=0
for jj,j in enumerate(idx):
    row=read(bank[j])
    assert row['verified_against_direct']==128
    def get(d,a):
        r=read(d/'cells'/f'404_{j:02}_{a}.json')
        assert all(r[k]==row[k] for k in ['id','seed','item_seed','revision','gold_count','nfe'])
        return r
    fire,w=bank_law(row['stats'])
    acts[:,jj]=fire
    for a,(folder,mods) in controls.items():
        r=get(root/folder,a)
        times=r['replay']['times'] if 'replay' in r else [next((t for t,s in enumerate(r['action_trace']) if s[k][1]),-1) for k in range(8)]
        assert np.array_equal(fire[mask_for(mods)],times),(j,a)
        tested+=8
    # Outcomes are exposed only after the full family of actions is frozen.
    y=np.stack([encode(row['branches'][str(t)]['groups']) for t in range(-1,8)])
    z=y[fire+1,np.arange(8)]
    outcomes[:,jj]=z
    det=y[0];gold=row['gold_count']
    egi,tlc,rcd,v2=[encode(get(d,a)['groups']) for d,a in [(root/'baselines','egi'),(root/'baselines','tlc10'),(base/'round2','rcd05'),(base/'round2','v2')]]
    pref[jj]=[hits(det),100*groups(det)/gold,100*groups(tlc)/gold,hits(egi),hits(rcd),100*groups(rcd)/gold,hits(v2),100*groups(v2)/gold]
    uniq,rev=np.unique(z,axis=0,return_inverse=True);rev=rev.reshape(-1)
    met=metrics(uniq,egi,det)[rev]
    v[:,jj,:4]=met
    v[:,jj,1]*=100/gold
    v[:,jj,4:6]=metrics(uniq,rcd,v2)[rev,2:]
    v[:,jj,6]=(fire>=0).sum(1)
    v[:,jj,7]=gold
    v[:,jj,8]=((z>=0)&(det<0)).sum(1)
    v[:,jj,9]=((z<0)&(det>=0)).sum(1)
    laws,ii=np.unique(w.reshape(N,-1),axis=0,return_inverse=True)
    cond=exact(laws.reshape(-1,9,8),y,egi)
    for k in [0,len(laws)//2,len(laws)-1]:
        ref=score(laws[k].reshape(9,8),[[None if g<0 else int(g) for g in line] for line in y],list(egi[egi>=0]))
        assert np.allclose(cond[k]*[.125,1,1],ref,rtol=0,atol=1e-9)
    avg[:,jj]=cond[ii.reshape(-1)]
    avg[:,jj,1]*=100/gold
    if jj%5==4:print('SCORED',jj+1,'laws',len(laws),round(time.monotonic()-start,2),flush=True)
lo=lower(v[:,:,0]-pref[:,0],12.5/30)
obs=v.mean(1);pred=avg.mean(1);ref=pref.mean(0)
def loo(x):return (x.sum(1)-x.max(1))/29
minEH=loo(v[:,:,2]);minR=loo(v[:,:,1]-pref[:,2])
rows=[]
for i in range(N):
    a=obs[i];m=pred[i]
    ok=bool(lo[i]>=-3 and a[1]>ref[1] and a[1]>ref[2]+1e-10 and a[2]>1e-10)
    rows.append(dict(code=i,k=i.bit_count(),modules='+'.join(unpack(i)) or 'base',acc=a[0]*12.5,rec=a[1],lo=lo[i],dEH=a[2],dR=a[1]-ref[2],gate=ok,
       EHdet=a[3],EH05=a[4],EHv2=a[5],nchange=round(30*a[6]),rescued=round(30*a[8]),lost=round(30*a[9]),minEH=minEH[i],minR=minR[i],
       expAcc=m[0]*12.5,expRec=m[1],expEH=m[2],expR=m[1]-ref[2],exppos=bool(m[2]>1e-10 and m[1]>ref[2]+1e-10),
       robust=bool(ok and minEH[i]>1e-10 and minR[i]>1e-10 and m[2]>1e-10 and m[1]>ref[2]+1e-10),
       path=hashlib.sha256(acts[i].tobytes()).hexdigest()[:20],group=hashlib.sha256(outcomes[i].tobytes()).hexdigest()[:20]))
save('screen.csv',rows)
np.savez_compressed(dest/'diagnostic.npz',values=v,conditional=avg,refs=pref,times=acts,groups=outcomes)
result=dict(tested=tested,n=N,npath=len({r['path'] for r in rows}),ngroup=len({r['group'] for r in rows}),npass=sum(r['gate'] for r in rows),
            passed_unique=len({r['group'] for r in rows if r['gate']}),nrobust=sum(r['robust'] for r in rows),robust_unique=len({r['group'] for r in rows if r['robust']}),
            seconds=time.monotonic()-start)
print(result,flush=True)
(dest/'summary.json').write_text(json.dumps(result,indent=2))
for label in ['robust','gate','exppos']:
    unique=set()
    for r in sorted((r for r in rows if r[label]),key=lambda r:(-r['acc'],-r['dEH'],r['k'])):
        if r['group'] in unique:continue
        unique.add(r['group'])
        print(label,r['code'],r['modules'],[round(r[k],4) for k in ['acc','rec','lo','dEH','dR','expAcc','expRec','expEH']])
        if len(unique)>=3:break
with tarfile.open(base/'fusion404.tar.gz','w:gz') as f:f.add(dest,arcname=dest.name)
