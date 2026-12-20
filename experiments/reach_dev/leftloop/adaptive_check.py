"""Small numerical checks for the identities. Execute on the Colab CPU."""
from .adaptive import simulate,Evidence
from .adaptive_eos import amount,Crossing,grid
from .adaptive_screen import dataset
from pathlib import Path
import numpy as np,json
rng=np.random.default_rng(4879)
p,q,r=rng.dirichlet(np.ones(48),size=(3,2000))
sel=rng.random(p.shape)<.6
m=(np.minimum(p,q)*sel).sum(1)
d=np.maximum(q-r,0).sum(1)
slack=(np.minimum(np.minimum(p,q),r)*sel).sum(1)-np.maximum(m-d,0)
assert slack.min()>=-1e-12
specs=list(grid())
assert len(specs)==4080
mass=rng.uniform(size=8);tv=rng.uniform(size=8)
z=amount(specs,mass,tv)
worst=0.
for i,s in enumerate(specs):
    if s['gate']!='utility':continue
    a=np.clip(mass-s['price']*tv,0.,1.)
    def obj(q):return 1-(1-q*a)**s['k']-s['k']*q*s['cost']
    gaps=obj(np.linspace(0,s['budget'],2001)[:,None]).max(0)-obj(z[i])
    worst=max(worst,gaps.max())
assert worst<=1e-12
first=list(json.loads(Path('targets_adaptive1.json').read_text())['arms'].values())
max_error=0.
for j,row,y,b in dataset():
    x=np.array(row['stats'])
    f,w,used=simulate(x,first)
    state=Evidence(first)
    surv=np.ones_like(used)
    for t,frame in enumerate(x):
        u,v,l,_,_,tv,peak=frame[:,:7].T
        z,c=state.step(t,v,l,tv,frame[:,42:].sum(1),peak)
        max_error=max(max_error,np.abs(surv*z-w[:,t+1]).max())
        surv*=1-z
        assert np.allclose(surv,1-c)
    assert np.allclose(surv,w[:,0])
assert max_error<1e-12
print(json.dumps(dict(coupling_trials=len(slack),min_slack=float(slack.min()),utility_rules=sum(s['gate']=='utility' for s in specs),max_grid_advantage=float(worst),first_laws=30*8*len(first),max_hazard_error=float(max_error))))
