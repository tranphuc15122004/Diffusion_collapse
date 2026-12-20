"""Colab CPU scoring on the active runtime. No access to seeds after 404."""
from pathlib import Path
import numpy as np
import csv,json,sys,hashlib,tarfile
from .adaptive import grid,simulate
from .fused_metrics import metrics,lower,exact,groups,hits
def read(p):return json.loads(p.read_text())
def enc(g):return np.array([-1 if v is None else int(v) for v in g])
root=Path('lf19')
def dataset():
    files=sorted((root/'bank404/records').glob('*.json'))
    assert len(files)==30
    assert hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()==read(root/'targets11/config.json')['evidence_hash']
    rows=[]
    for j,file in enumerate(files):
        row=read(file)
        assert row['verified_against_direct']==128 and row['seed']==404
        refs={}
        for a in ['det','egi','tlc10','rcd05','v2','DeferredLeft','DeferredLeft-M']:
            folder={'egi':'lf19/baselines','tlc10':'lf19/baselines','DeferredLeft':'lf19/targets_fuse404','DeferredLeft-M':'lf19/targets_majority404'}.get(a,'round2')
            r=read(Path(folder)/'cells'/f'404_{j:02}_{a}.json')
            assert all(r[k]==row[k] for k in ['id','item_seed','revision','nfe','gold_count'])
            refs[a]=enc(r['groups'])
        y=np.stack([enc(row['branches'][str(t)]['groups']) for t in range(-1,8)])
        assert np.array_equal(y[0],refs['det'])
        rows.append((j,row,y,refs))
    return sorted(rows,key=lambda v:v[1]['id'])
def save(p,items):
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
def archive(dst):
    with tarfile.open(dst.name+'.tgz','w:gz') as f:f.add(dst,arcname=dst.name)
def run(stage):
    dst=Path('adaptive'+str(stage));dst.mkdir(exist_ok=True)
    specs=list(grid(stage));n=len(specs)
    (dst/'specs.json').write_text(json.dumps(specs))
    obs=np.zeros((n,30,9));avg=np.zeros((n,30,4));ref=np.zeros((30,3))
    actions=np.zeros((n,30,8),dtype=np.int8);outcomes=np.zeros((n,30,8),dtype=np.int16)
    times=np.zeros((n,8));sigs=[hashlib.sha256() for _ in specs]
    for j,(_,row,y,b) in enumerate(dataset()):
        f,w,_=simulate(row['stats'],specs)
        for k,law in enumerate(w):sigs[k].update(law.tobytes())
        actions[:,j]=f;gold=row['gold_count']
        times+=w[:,1:].sum(2)
        g=y[f+1,np.arange(8)];outcomes[:,j]=g
        ref[j]=[hits(y[0]),100*groups(y[0])/gold,100*groups(b['tlc10'])/gold]
        unique,inv=np.unique(g,axis=0,return_inverse=True);inv=inv.reshape(-1)
        obs[:,j,:4]=metrics(unique,b['egi'],b['DeferredLeft'])[inv]
        obs[:,j,1]*=100/gold
        obs[:,j,4:6]=metrics(unique,b['rcd05'],b['v2'])[inv,2:]
        obs[:,j,6]=metrics(unique,b['DeferredLeft-M'],y[0])[inv,2]
        obs[:,j,7]=((g>=0)&(y[0]<0)).sum(1)
        obs[:,j,8]=((g<0)&(y[0]>=0)).sum(1)
        unique,inv=np.unique(w.reshape(n,-1),axis=0,return_inverse=True)
        avg[:,j,:3]=exact(unique.reshape(-1,9,8),y,b['egi'])[inv.reshape(-1)]
        avg[:,j,1]*=100/gold
        ph=(w*(y>=0)).sum(1)
        avg[:,j,3]=(ph*(1-ph)).sum(1)
    lo=lower(obs[:,:,0]-ref[:,0],12.5/30)
    def minimum(x):return (x.sum(1)-x.max(1))/29
    mr=minimum(avg[:,:,1]-ref[:,2]);me=minimum(avg[:,:,2])
    base=ref.mean(0)
    rows=[]
    for i,s in enumerate(specs):
        m=obs[i].mean(0);p=avg[i].mean(0)
        good=bool(lo[i]>=-3 and m[1]>max(base[1],base[2])+1e-10 and m[2]>1e-10)
        signal=bool(p[2]>1e-10 and p[1]>base[2]+1e-10)
        rows.append(dict(i=i,mode=s['mode'],acc=m[0]*12.5,rec=m[1],eh=m[2],dR=m[1]-base[2],lo=lo[i],gate=good,
            expAcc=p[0]*12.5,expRec=p[1],expEH=p[2],minExpR=mr[i],minExpEH=me[i],positive=signal,vsDL=m[3],vs05=m[4],
            vsv2=m[5],vsM=m[6],saved=round(m[7]*30),lost=round(m[8]*30),fired=int((actions[i]>=0).sum()),
            lastShare=times[i,7]/max(times[i].sum(),1e-10),nsteps=int((times[i]>.01).sum()),
            condSD=12.5*np.sqrt(p[3]/30),law=sigs[i].hexdigest()[:20],path=hashlib.sha256(actions[i].tobytes()).hexdigest()[:20],
            outcome=hashlib.sha256(outcomes[i].tobytes()).hexdigest()[:20],spec=json.dumps(s,sort_keys=True)))
    save(dst/'grid.csv',rows)
    np.savez_compressed(dst/'values.npz',obs=obs,avg=avg,ref=ref,times=times,actions=actions)
    summaries=[]
    for name in ['all']+sorted({r['mode'] for r in rows}):
        subset=[r for r in rows if r['mode']==name or name=='all']
        ok=[r for r in subset if r['gate']]
        stable=[r for r in ok if r['positive']]
        summary=dict(family=name,n=len(subset),laws=len(set(r['law'] for r in subset)),paths=len(set(r['path'] for r in subset)),
          outcomes=len(set(r['outcome'] for r in subset)),passed=len(ok),passed_unique=len(set(r['outcome'] for r in ok)),conditional=len(stable))
        print(summary,flush=True);summaries.append(summary)
        for a in [stable,ok,[r for r in subset if r['positive']],subset]:
            if a:
                r=max(a,key=lambda r:(r['lo'],r['expEH'],r['expRec']))
                print(r['i'],r['spec'],[round(float(r[k]),4) for k in ['acc','rec','eh','lo','expAcc','expRec','expEH','lastShare']]);break
    save(dst/'summary.csv',summaries)
    archive(dst)
if __name__=='__main__':run(int(sys.argv[1]))
