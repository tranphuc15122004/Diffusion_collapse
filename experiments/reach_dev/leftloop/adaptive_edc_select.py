"""Compare recoverable 404 timing laws against nested controls before validation."""
import csv,json,numpy as np,sys
from pathlib import Path
from .adaptive_opt_screen import load,replay
from .adaptive_screen import save,archive
from .fused_metrics import exact
def run(ks):
    pool=[]
    for n in ks:
        for row in csv.DictReader(Path(f'clock{n}/stress.csv').open()):
            row['stage']=n
            pool.append(row)
    specs=[json.loads(r['spec']) for r in pool];N=len(specs)
    combined=specs+[dict(s,risk=0.) for s in specs]+[dict(s,eta=0.,risk=0.) for s in specs]+[dict(s,distinct=2) for s in specs]
    collected=[]
    for j,z in enumerate(load()):
        _,_,_,obs,y,b=z
        f,idx,w,_,_=replay(z,combined)
        values=exact(w,y,b['egi']);values[:,:2]*=[12.5,100/obs[9]['gold_count']]
        collected.append(values.reshape(4,N,3))
    arr=np.array(collected);mean=arr.mean(0)
    for i,r in enumerate(pool):
        assert np.allclose(mean[0,i],[float(r[k]) for k in ['expAcc','expRec','expEH']])
        for c,tag in enumerate(['noRisk','prior','pair'],1):
            for key,x in zip(['A','R','E'],mean[0,i]-mean[c,i]):r[tag+key]=x
    out=Path('edc_contrasts' if ks[0]==25 else f'edc_contrasts{ks[0]}');out.mkdir(exist_ok=True)
    save(out/'contrast.csv',pool);archive(out)
    for stage in ks:
        rows=[r for r in pool if r['stage']==stage]
        print(stage,len(rows),'improved on all three vs prior',sum(min(r['prior'+k] for k in 'ARE')>0 for r in rows))
if __name__=='__main__':run([int(x) for x in sys.argv[1:]])
