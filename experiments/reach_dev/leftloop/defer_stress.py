"""Same position noise and prompt bootstrap for every comparison. No generation."""
from pathlib import Path
import csv,tarfile
import numpy as np
from .defer_diagnostic import dataset
from .fused_metrics import metrics,lower

def run():
    dst=Path('concentration404')
    rows=list(csv.DictReader((dst/'grid.csv').open()))
    data=dataset()
    scores=np.load(dst/'scores.npz')
    refs=scores['refs']
    w=scores['w']
    pool=[i for i,r in enumerate(rows) if r['gate']=='True' and min(float(r['expEH']),float(r['expR']))>1e-10]
    assert 0 in pool
    size=4096
    rng=np.random.default_rng(42871)
    uni=rng.random((30,size,1,8))
    stats=[]
    for i in pool:
        draws=np.zeros((size,30,3))
        for j,(_,_,y,b,gold,_) in enumerate(data):
            # Same interval order and same uniforms as the original 404 diagnostic.
            branch=(uni[j]>w[i,j].cumsum(0)[None,:-1]).sum(1)
            g=y[branch,np.arange(8)]
            draws[:,j]=metrics(g,b['egi'],y[0])[:,:3]
            draws[:,j,1]*=100/gold
        lo=lower(draws[:,:,0]-refs[:,0],12.5/30)
        means=draws.mean(1)
        a3=(lo>=-3)&(means[:,1]>refs[:,1].mean())
        rec=means[:,1]>refs[:,2].mean()+1e-10
        eh=means[:,2]>1e-10
        ok=a3&rec&eh
        if i==0:
            control=ok
            assert int(ok.sum())==626
        r=rows[i]
        assert np.allclose(means.mean(0)*[12.5,1,1],[float(r[k]) for k in ['expAcc','expRec','expEH']],atol=.09)
        stats.append(dict(**r,draws=size,A3=a3.sum(),R=rec.sum(),EH=eh.sum(),all=ok.sum(),
                          gained=(ok&~control).sum(),dropped=(control&~ok).sum()))
    stats.sort(key=lambda x:-x['all'])
    with (dst/'stress.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(stats[0]));writer.writeheader();writer.writerows(stats)
    print('stress',len(pool))
    for r in stats[:6]+[s for s in stats if int(s['i']) in [0,28,43,67]]:
        print(r['i'],r['signal'],r['r'],r['early'],[round(float(r[k]),3) for k in ['acc','rec','eh','lo','expAcc','expRec','expEH','A3','R','EH','all']])
    with tarfile.open('concentration404.tgz','w:gz') as f:f.add(dst)
if __name__=='__main__':run()
