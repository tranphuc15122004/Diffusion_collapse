"""Second EOS experiment. Spend a cumulative budget at evidence crossings.
No absolute denoising times and no token choices from other trajectories.
"""
from itertools import product
import numpy as np
from .adaptive_eos import clocks,amount
def grid():
    for copies,doses in [(1,[1,2,4,8]),(8,[4,8,12,16])]:
        for d,p,b,price,gate in product(doses,[1,2,4],[.6,.75,.9],[0.,1.,2.],['linear','chance','utility']):
            base=dict(mode='eos',ladder=True,horizon=32,copies=copies,dose=d,power=p,
                      gate=gate,budget=b,price=price,probe=0 if copies==1 else 6)
            if gate=='linear':
                for c in [.4,.5,.65,1.]:yield dict(base,cap=c)
            elif gate=='chance':
                for k in [1,2,4,8]:yield dict(base,k=k)
            else:
                for cost in [.002,.01,.05,.1]:yield dict(base,k=8,cost=cost)

def advance(ss,cdf,level,valid,mass,tv):
    d=np.array([s['dose'] for s in ss])[:,None]
    p=np.array([s['power'] for s in ss])[:,None]
    desired=amount(ss,mass,tv)*np.minimum(level/d,1.)**p*valid
    now=np.maximum(desired,cdf)
    return (now-cdf)/(1-cdf),now

class Records:
    def __init__(self,spec):
        self.spec=spec
        self.area=np.zeros(8)
        self.cdf=np.zeros((1,8))
        self.levels=[s['dose'] for s in clocks() if s['copies']==spec['copies']]
    def step(self,t,valid,left,tv,mass,peak):
        m=np.clip(mass,0.,1.)
        inc=(t>0)*valid*(left==0)*(1-(1-m)**self.spec['copies'])
        nxt=self.area+inc
        z=np.zeros_like(self.cdf)
        for d in self.levels:
            hit=(self.area<d)&(nxt>=d)
            if hit.any():
                a,self.cdf=advance([self.spec],self.cdf,d,hit,m,tv)
                z+=a
        self.area=nxt
        return z,self.cdf

def replay(z,ss):
    j,x,steps,obs,y,b=z
    n=len(ss);shape=(n,8)
    idx=np.zeros(shape,dtype=int);f=np.full(shape,-1)
    w=np.zeros((n,len(y),8));cdf=np.zeros(shape);used=np.zeros(shape)
    copies=np.array([s['copies'] for s in ss])[:,None]
    for i,clock in enumerate(clocks()):
        t=steps[i]
        u,ok,d,m,peak=x[t.clip(min=0),np.arange(8)].T
        valid=(t>=0)&(copies==clock['copies'])
        hazard,nxt=advance(ss,cdf,clock['dose'],valid,m.clip(0.,1.),d)
        w[:,i+1]=nxt-cdf
        used=np.where(idx==0,nxt,used)
        accept=(idx==0)&(u<hazard)
        idx[accept]=i+1;f=np.where(accept,t,f)
        cdf=nxt
    w[:,0]=1-cdf
    assert (w>=0).all() and np.allclose(w.sum(1),1.) and (used<=.9+1e-10).all()
    return f,idx,w,used,f
