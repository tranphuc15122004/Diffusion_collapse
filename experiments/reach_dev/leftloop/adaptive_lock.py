"""Lock one-seed winners before opening any 505/606 adaptive outcomes."""
import json,hashlib,csv,tarfile
from pathlib import Path
import numpy as np
from .adaptive_screen import dataset
from .adaptive import simulate
from .fused_metrics import metrics,lower,hits,groups

def lock(phase,choices,ranking):
    mod=Path(__file__).parent
    dst=Path('lf19')/(phase+'_dev')
    (dst/'cells').mkdir(exist_ok=True,parents=True)
    ranked={(int(r['stage']),int(r['i'])):r for r in csv.DictReader((Path(ranking)/'stress.csv').open())}
    arms={}
    for name,key in choices.items():
        r=ranked[key]
        assert r['gate']=='True' and r['positive']=='True' and float(r['peak_share'])<=.80
        arms[name]=dict(adaptive=True,**json.loads(r['spec']))
    plan=dict(phase=phase,arms=arms,seeds=[505,606],partners=['rcd05','v2'],aggregate=dict(screen404=[404],new505=[505],new606=[606],three=[404,505,606]))
    sourcehash=hashlib.sha256(b''.join((mod/f).read_bytes() for f in ['adaptive.py','adaptive_screen.py','adaptive_lock.py'])).hexdigest()
    def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
    save(dst/'config.json',dict(plan=dict(phase=dst.name,arms=arms,seeds=[404],partners=['rcd05','v2']),ver=sourcehash))
    save(dst/'selection.json',{k:ranked[v] for k,v in choices.items()})
    save(Path(phase+'.json'),plan)
    collect=[]
    for index,row,y,b in dataset():
        f,w,used=simulate(row['stats'],list(arms.values()))
        g=y[f+1,np.arange(8)]
        obs=metrics(g,b['egi'],b['det'])
        obs[:,0]-=hits(y[0])
        obs[:,1]=(obs[:,1]-groups(b['tlc10']))*100/row['gold_count']
        collect.append(obs)
        for i,(name,s) in enumerate(arms.items()):
            record={k:row[k] for k in ['id','revision','seed','nfe','item_seed','gold_count']}
            record.update(arm=name,spec=s,ver=sourcehash,replay=dict(times=f[i].tolist(),budget_used=used[i].tolist(),solver_gap=0.))
            for k in ['ids','texts','order','groups']:
                record[k]=[row['branches'][str(t)][k][r] for r,t in enumerate(f[i])]
            save(dst/'cells'/f'404_{index:02}_{name}.json',record)
    x=np.stack(collect,axis=1)
    lo=lower(x[:,:,0],12.5/30)
    assert (lo>=-3).all() and (x[:,:,1:3].mean(1)>1e-10).all()
    print('LOCKED',list(arms),lo,x[:,:,1:3].mean(1))
    with tarfile.open(phase+'_lock.tgz','w:gz') as f:
        f.add(dst)
        f.add(phase+'.json',arcname='plans/'+phase+'.json')

if __name__=='__main__':
    lock('targets_adaptive1',{'ASMass':(1,1326),'ASOpportunity':(3,908),'ASDrift':(3,3668),'ASRamp':(4,1926)},'adaptive_rank1')
