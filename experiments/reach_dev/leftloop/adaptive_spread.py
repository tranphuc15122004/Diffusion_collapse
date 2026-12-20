"""Randomized first crossing of one evidence clock. No policy labels at inference."""
from itertools import product
import numpy as np
from .adaptive_eos import clocks,amount

def grid():
    for k,starts in [(1,[1,2,3,4]),(8,[4,8,12])]:
        for lower,beta,b,cap,risk in product(starts,[-1.,-.5,0.,.5,1.],[.6,.75,.9,.98],[.1,.25,.5],
                [('linear',1.),('drift',.025),('drift',.04),('drift',.05),('drift',.075),('drift',.1),('nonmode',.4),('nonmode',.5),('nonmode',.6),('nonmode',.7)]):
            yield dict(mode='eos',horizon=32,spread=True,copies=k,dose=lower,beta=beta,budget=b,cap=cap,
                       price=0.,hard=True,gate=risk[0],eps=risk[1],probe=0 if k==1 else 6)
def weights(ss):
    z=np.array([[s['beta']*j if c['copies']==s['copies'] and c['dose']>=s['dose'] else -np.inf
        for j,c in enumerate(clocks())] for s in ss])
    w=np.exp(z-z.max(1,keepdims=True))
    return w/w.sum(1,keepdims=True)
class Spread:
    def __init__(self,s):
        self.spec=s;self.weights=weights([s])[0]
        self.area=np.zeros(8);self.cdf=np.zeros(8)
        self.levels=list(clocks())
    def step(self,t,valid,left,tv,mass,peak):
        m=mass.clip(0.,1.)
        end=self.area+(t>0)*valid*(left==0)*(1-(1-m)**self.spec['copies'])
        inc=np.zeros(8)
        for p,c in zip(self.weights,self.levels):
            if p==0:continue
            hit=(self.area<c['dose'])&(end>=c['dose'])
            if hit.any():inc+=p*hit*amount([self.spec],m,tv,peak)[0]
        z=inc/(1-self.cdf)
        self.cdf+=inc
        self.area=end
        return z[None,:],self.cdf[None,:]

def replay(z,ss):
    j,x,steps,obs,y,b=z
    n=len(ss);shape=(n,8)
    idx=np.zeros(shape,dtype=int);f=np.full(shape,-1)
    w=np.zeros((n,len(y),8));cdf=np.zeros(shape);used=np.zeros(shape)
    shares=weights(ss)
    for i,c in enumerate(clocks()):
        t=steps[i]
        u,ok,d,m,peak=x[t.clip(min=0),np.arange(8)].T
        increment=shares[:,i,None]*(t>=0)*amount(ss,m.clip(0,1),d,peak)
        w[:,i+1]=increment
        hazard=increment/(1-cdf)
        cdf+=increment
        used=np.where(idx==0,cdf,used)
        accept=(idx==0)&(u<hazard)
        idx[accept]=i+1;f=np.where(accept,t,f)
    w[:,0]=1-cdf
    assert (w>=0).all() and np.allclose(w.sum(1),1.) and (cdf<=np.array([s['budget'] for s in ss])[:,None]+1e-10).all()
    return f,idx,w,used,f
