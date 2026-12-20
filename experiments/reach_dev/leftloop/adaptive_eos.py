"""First crossing of supported mass accumulated while only stop IDs are exposed.
An opportunity may be declined once. There is no step threshold or forced fallback.
"""
from itertools import product
import numpy as np

def clocks():
    for k,targets in [(1,[1,2,3,4,6,8]),(8,[4,8,12,16])]:
        for d in targets:
            yield dict(copies=k,dose=d,mode='eos',horizon=32)
def probes():
    return {f'probe{i}':dict(c,budget=1.,gate='force') for i,c in enumerate(clocks())}
def grid():
    for j,c in enumerate(clocks()):
        for b,price in product([.6,.75,.9],[0.,.5,1.,2.]):
            for cap in [.25,.4,.5,.6,.75,1.]:
                yield dict(c,probe=j,budget=b,gate='linear',price=price,cap=cap)
            for k,cost in product([2,4,8],[.002,.005,.01,.025,.05,.1,.15,.2]):
                yield dict(c,probe=j,budget=b,gate='utility',price=price,cost=cost,k=k)
            for k in [1,2,4,8]:
                yield dict(c,probe=j,budget=b,gate='chance',price=price,k=k)
def guard_grid():
    # Four promising or diagnostic clocks from the previous exploratory screen.
    for j in [3,5,7,8]:
        for risk,eps_range in [('drift',[.01,.02,.03,.04,.05,.075,.1,.15]),
                               ('nonmode',[.1,.2,.3,.4,.5,.6,.7,.8])]:
            for eps,b,price,cap,hard in product(eps_range,[.6,.75,.85,.9],[0.,1.,2.],
                                             [.1,.25,.4,.5,.65,1.],[False,True]):
                yield dict(list(clocks())[j],probe=j,budget=b,gate=risk,eps=eps,price=price,cap=cap,hard=hard)

def amount(specs,m,tv,peak=None):
    def col(k,default):
        return np.array([s.get(k,default) for s in specs])[:,None]
    z=np.maximum(m-col('price',0.)*tv,0.)
    k=col('k',2)
    b=col('budget',.9)
    kind=col('gate','force')
    q=np.where(kind=='linear',b*np.minimum(z/col('cap',1.),1.),b)
    q=np.where(kind=='chance',b*(1-(1-z)**k),q)
    safe=np.maximum(z,1e-14)
    optimum=(1-(col('cost',.1)/safe)**(1/(k-1).clip(min=1)))/safe
    q=np.where(kind=='utility',np.clip(optimum,0.,b),q)
    guard=(kind=='drift')|(kind=='nonmode')
    if guard.any():
        risk=np.where(kind=='drift',tv,1-peak)
        bound=col('eps',1.)/np.maximum(risk,1e-12)
        gain=b*np.minimum(1.,z/col('cap',1.))
        limited=np.where(col('hard',False),gain*(gain<=bound),np.minimum(gain,bound))
        assert np.all(limited*risk<=col('eps',1.)+1e-10)
        q=np.where(guard,limited,q)
    assert (q>=0.).all() and (q<=b+1e-12).all()
    return q
class Crossing:
    def __init__(self,spec):
        self.spec=spec
        self.area=np.zeros(8)
        self.cdf=np.zeros(8)
    def step(self,t,valid,left,tv,mass,peak):
        active=(t>0)&valid.astype(bool)&(left==0)
        m=np.clip(mass,0.,1.)
        inc=active*(1-(1-m)**self.spec['copies'])
        hit=(self.area<self.spec['dose'])&(self.area+inc>=self.spec['dose'])
        self.area+=inc
        q=hit*amount([self.spec],m,tv,peak)[0]
        self.cdf+=q
        return q[None,:],self.cdf[None,:]
