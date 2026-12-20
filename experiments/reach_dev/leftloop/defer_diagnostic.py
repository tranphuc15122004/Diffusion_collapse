"""Colab-only diagnostics on the stored DEV404 trajectories."""
import json, numpy as np, torch
from pathlib import Path
from .fused import optimum
from .fused_metrics import metrics, exact, lower
torch.set_num_threads(1)
def read(f):return json.loads(f.read_text())
def enc(g):return np.array([-1 if z is None else int(z) for z in g])
def dataset():
    root=Path('lf19')
    out=[]
    for i in range(30):
        r=read(root/'bank404/records'/f'{i:02}.json')
        assert r['verified_against_direct']==128
        def get(folder,n):
            v=read(Path(folder)/'cells'/f'404_{i:02}_{n}.json')
            assert all(v[k]==r[k] for k in ['id','item_seed','seed','revision','gold_count','nfe'])
            return v
        refs={a:enc(get('lf19/baselines' if a in ['egi','tlc10','m3','pl15'] else 'round2',a)['groups'])
              for a in ['egi','tlc10','det','rcd05','v2','m3','pl15','risk','leftFloor']}
        lead=get('lf19/targets_fuse404','DeferredLeft')
        y=np.stack([enc(r['branches'][str(t)]['groups']) for t in [-1,1,2,7]])
        assert np.array_equal(y[0],refs['det'])
        out.append((r['id'],np.array(r['stats'])[[1,2,7]],y,refs,r['gold_count'],lead))
    return sorted(out,key=lambda x:x[0])
def extract(data):
    a=np.stack([r[1] for r in data])
    u,valid,left,gap,dep,tv,peak,gini,anchor=a[:,:,:,:9].transpose(3,0,1,2)
    alt=a[:,:,:,42:]
    mass=alt.sum(3)
    dom=alt[:,:,:,0]
    raw=optimum(*[torch.from_numpy(k) for k in [alt,gap,dep,tv]],4155).numpy()
    raw[:,2]=.9*mass[:,2].clip(0,1)*(left[:,2]==0)
    raw*=valid
    f=dict(gap=gap,dep=dep,tv=tv,peak=peak,gini=gini,anchor=anchor,mass=mass,dom=dom,lex=a[:,:,:,9:41].sum(-1))
    return u,raw,f
def law(q):
    # q has shape [...,3,8]. Respect the 0.90 cap for the whole trajectory.
    c=np.zeros_like(q[...,0,:])
    flow=[];hazard=[]
    for p in np.moveaxis(q,-2,0):
        z=np.minimum(p,((.9-c)/(1-c)).clip(0,1))
        flow.append((1-c)*z)
        hazard.append(z)
        c=c+flow[-1]
    w=np.stack([1-c,*flow],axis=-2)
    assert w.min()>=0 and c.max()<=.90000000001 and np.allclose(w.sum(-2),1)
    return w,np.stack(hazard,axis=-2)
def first(z,u):
    fire=u<z
    return np.where(fire.any(axis=-2),fire.argmax(axis=-2)+1,0)
def diagnostic():
    data=dataset()
    u,raw,features=extract(data)
    w,z=law(raw)
    y=np.stack([r[2] for r in data])
    times=np.array([-1,1,2,7])[first(z,u)]
    assert np.array_equal(times,[r[5]['replay']['times'] for r in data])
    out={}
    for k,t in enumerate([1,2,7]):
        weights=w[:,k+1]
        harm=(y[:,k+1]<0)&(y[:,0]>=0)
        rescue=(y[:,k+1]>=0)&(y[:,0]<0)
        novel=(y[:,k+1]>=0)&(y[:,k+1]!=y[:,0])
        chosen=(times==t)
        x={'actual':[int((chosen*b).sum()) for b in [np.ones_like(harm),harm,rescue,novel]],
           'expected':[float((weights*b).sum()) for b in [np.ones_like(harm),harm,rescue,novel]]}
        x['features']={name:[float(np.average(arr[:,k],weights=weights*b)) if (weights*b).sum() else None
                       for b in [np.ones_like(harm),harm,rescue,novel]] for name,arr in features.items()}
        out[t]=x
        print(t,x['actual'],np.round(x['expected'],3))
        for key,v in x['features'].items():print(key,[round(j,3) if j is not None else '-' for j in v])
    Path('defer_diagnostic.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':diagnostic()
