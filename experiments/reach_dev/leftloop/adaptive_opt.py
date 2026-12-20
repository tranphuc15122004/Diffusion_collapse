"""Causal distribution of the first opening, driven by a lexical collision proxy.
Implementation shared by batched DEV replay and online A100 generation.
"""
import numpy as np
from itertools import product

def spec(levels,weights,B=.98,eps=.1,cap=.1,eta=0.,risk=0.,k=8,kind='mass',**kw):
    return dict(mode='eos',optimized=True,horizon=32,levels=list(levels),weights=list(map(float,weights)),
                budget=B,eps=eps,cap=cap,eta=eta,risk=risk,copies=k,kind=kind,**kw)

def grid(stage):
    if stage==11:
        # Positive integer compositions. Include the original distribution verbatim.
        yield spec([8,12,16],np.exp(-.5*np.arange(3)))
        for i in range(1,11):
            for j in range(1,12-i):
                for B,eps,cap in product([.75,.9,.98],[.04,.06,.08,.1,.15,1.],[.1,.4]):
                    yield spec([8,12,16],[i,j,12-i-j],B,eps,cap)
    elif stage==12:
        for levels in [[8,12,16],[6,10,14],[8,10,12,14,16],[4,8,12,16,20],[6,8,10,12,14,16,18],[4,6,8,10,12],[10,12,14,16],[8,12,16,20,24]]:
            for tilt,eps,eta,risk,B in product([-.5,0.,.5],[.05,.1,1.],[0.,1.,4.,16.,64.],[0.,1.,3.],[.85,.98]):
                if not eta and risk:continue
                yield spec(levels,np.exp(tilt*np.arange(len(levels))),B,eps,.1,eta,risk)
    elif stage==13:
        # Continuous evidence intervals rather than point masses.
        for start,width in [(2,8),(4,8),(6,8),(8,8),(8,12),(10,8),(4,16),(0,24),(6,16),(12,8)]:
            for slope,eps,eta,risk,B in product([-.75,0.,.75],[.04,.075,.1,1.],[0.,2.,8.,32.],[0.,1.,2.],[.8,.98]):
                if eta==0 and risk:continue
                yield spec([start,start+width],[1.,1.],B,eps,.1,eta,risk,kind='density',slope=slope)
    elif stage==14:
        # Concentrate at the interior evidence level. Vary its location and
        # spacing to check whether the observed optimum is tied to a single bin.
        for centre,gap,power,tilt,B,eps in product([8,10,11,12,13,14,16],[2,3,4,5],
                [1.,2.,3.],[-.5,0.,.5],[.85,.98],[.06,.1,1.]):
            w=np.array([np.exp(-tilt),2**power,np.exp(tilt)])
            yield spec([centre-gap,centre,centre+gap],w,B,eps)
    elif stage==15:
        for weights,eta,risk,B,eps,cap in product([[2,9,1],[3,8,1],[1,4,1],[1,2,1],[1,1,1]],
             [.5,1.,2.,4.,8.,16.],[0.,.25,.5,1.,2.,4.],[.9,.98],[.06,.1,1.],[.1,.4]):
            yield spec([8,12,16],weights,B,eps,cap,eta,risk)
    elif stage in (16,17):
        # One budget fixed at first crossing. A skipped future opportunity
        # leaves unused mass on the deterministic path.
        priors=[[3,8,1],[2,9,1],[5,6,1],[1,2,1],[1,1,1],[5,3,2]]
        if stage==16:
            for weights,eta,risk,B,cap in product(priors,[0.,1.,4.,8.,16.,32.],
                    [0.,.25,1.,2.],[.75,.85,.9,.95,.98],[.1,.4,.6]):
                if eta==0 and risk:continue
                yield spec([8,12,16],weights,B,1.,cap,eta,risk,kind='reserve')
        else:
            for weights,signal,invtemp,B,cap in product(priors,['tv','uncertainty','support','collision'],
                        [1.,2.,4.,8.,16.,32.],[.75,.85,.9,.95,.98],[.1,.4,.6]):
                yield spec([8,12,16],weights,B,1.,cap,kind='relative',signal=signal,invtemp=invtemp)
    elif stage==18:
        # Make the entropy tilt insensitive to the scale of the confidence curve.
        for weights,scale,invtemp,B,cap in product([[2,9,1],[3,8,1],[5,6,1],[1,2,1],[1,1,1]],
                ['std','range'],[.25,.5,1.,1.5,2.,3.,4.,6.],[.7,.8,.85,.9,.95,.98],[.1,.4,.6]):
            yield spec([8,12,16],weights,B,1.,cap,kind='relative',signal='uncertainty',
                       scale=scale,invtemp=invtemp)
    else:raise ValueError(stage)

def gram(lex):
    """Gram of top-32 lexical probabilities plus a single residual bucket."""
    x=np.asarray(lex);t,n=x.shape[:2]
    assert x.shape==(t,n,32,2)
    out=np.empty((n,t,t))
    for i in range(n):
        ids=x[:,i,:,0].astype(int);prob=x[:,i,:,1]
        labs,inv=np.unique(ids,return_inverse=True)
        a=np.zeros((t,len(labs)+1))
        a[np.arange(t)[:,None],inv.reshape(t,-1)]=prob
        a[:,-1]=(1-a.sum(1)).clip(min=0)
        a/=a.sum(1,keepdims=True)
        out[i]=a@a.T
    return out

class Policy:
    def __init__(self,specs):
        self.specs=specs
        def col(k,default=0.):return np.array([s.get(k,default) for s in specs])[:,None]
        self.k=col('copies');self.b=col('budget');self.cap=col('cap')
        self.eps=col('eps');self.eta=col('eta');self.lam=col('risk')
        self.slope=col('slope')
        self.density=col('kind')=='density'
        self.levels=sorted(set(v for s in specs for v in s['levels']))
        self.prior=np.zeros((len(specs),len(self.levels)))
        for i,s in enumerate(specs):
            w=np.array(s['weights']);assert w.min()>=0 and w.sum()>0
            self.prior[i,[self.levels.index(v) for v in s['levels']]]=w/w.sum()
        self.start=np.array([s['levels'][0] for s in specs])[:,None]
        self.width=np.maximum(1,np.array([s['levels'][-1] for s in specs])[:,None]-self.start)
        self.cdf=np.zeros((len(specs),8));self.area=np.zeros_like(self.cdf)
        self.flow=[];self.lex=[]
        self.reserve=np.isin(col('kind'),['reserve','relative'])
        self.kl=col('kind')=='relative'
        self.signal=col('signal','tv');self.invtemp=col('invtemp')
        self.limit=np.full_like(self.area,-1.)
        self.past=np.zeros_like(self.area);self.count=np.zeros(8)
        self.scale=col('scale','raw')
        self.sq=np.zeros_like(self.area)
        self.low=np.full_like(self.area,np.inf);self.high=-self.low
    def step(self,t,valid,left,tv,mass,peak,lex=None,kern=None):
        m=np.clip(mass,0.,1.)
        valid=(t>0)&valid.astype(bool)&(left==0)
        end=self.area+valid*(1-(1-m)**self.k)
        if kern is None:
            self.lex.append(lex)
            kern=gram(self.lex)
        base=np.zeros_like(self.cdf)
        if not self.density.all():
            for h,v in enumerate(self.levels):
                base+=self.prior[:,h,None]*((self.area<v)&(end>=v))
        if self.density.any():
            def F(a):
                v=((a-self.start)/self.width).clip(0,1)
                return v+self.slope*(v*v-v)
            base=np.where(self.density,F(end)-F(self.area),base)
        self.area=end
        q=self.b*np.minimum(m/self.cap,1.)
        prior=base*q*(q*tv<=self.eps)
        # M = P0 + sum_{u<t} x_u(Pu-P0). Minimize 0.5||M + x(Pt-P0)||^2
        # + risk*TV*x + (x-prior)^2 / (2*eta*prior) on the remaining budget.
        cross=kern[:,:,t]-kern[:,:,0]
        g=cross[:,0].copy()[None,:]
        for i,past in enumerate(self.flow):
            g=g+past*(cross[:,i]-cross[:,0])
        h=np.maximum(cross[:,t]-cross[:,0],0)
        step=self.eta*prior
        proposal=(prior-step*(g+self.lam*tv))/(1+step*h)
        if self.reserve.any():
            ready=(base>0)&self.reserve
            self.limit=np.where(ready&(self.limit<0),q,self.limit)
            remain=np.maximum(0,self.limit-self.cdf)
            future=np.zeros_like(self.cdf)
            for i,v in enumerate(self.levels):
                future+=self.prior[:,i,None]*(end<v)
            a=base/np.maximum(base+future,1e-14)
            centre=remain*a
            step=self.eta*centre*(1-a)
            move=(centre-step*(g+self.lam*tv))/(1+step*h)
            loss=np.where(self.signal=='uncertainty',1-peak,np.where(self.signal=='support',-m,
                    np.where(self.signal=='collision',kern[:,t,t],tv)))
            cost=loss-np.where(self.count>0,self.past/np.maximum(1,self.count),loss)
            divisor=np.maximum(1,self.count)
            sd=np.sqrt(np.maximum(self.sq/divisor-(self.past/divisor)**2,0.))
            scale=np.where(self.scale=='std',sd,np.where(self.scale=='range',self.high-self.low,1.))
            cost=np.where(scale>1e-7,cost/np.maximum(scale,1e-7),0.)
            e=np.exp(np.clip(-self.invtemp*cost,-40.,40.))
            move=np.where(self.kl,remain*(a*e)/(1-a+a*e),move)
            self.past+=loss*valid;self.count+=valid
            self.sq+=loss**2*valid
            self.low=np.where(valid,np.minimum(self.low,loss),self.low)
            self.high=np.where(valid,np.maximum(self.high,loss),self.high)
            proposal=np.where(self.reserve,np.where(ready,np.clip(move,0.,remain),0.),proposal)
        # Retain local bound on hazard times drift even after reallocation.
        upper=np.minimum(self.b-self.cdf,(1-self.cdf)*self.eps/np.maximum(tv,1e-15))
        flow=np.minimum(np.maximum(proposal,0.),np.maximum(upper,0.))
        z=flow/(1-self.cdf)
        assert (z>=-1e-12).all() and (z<=1+1e-12).all() and (z*tv<=self.eps+1e-10).all()
        self.flow.append(flow);self.cdf=self.cdf+flow
        return z,self.cdf

def replay(z,ss):
    j,features,steps,obs,y,b=z
    x,lex,kern=features
    state=Policy(ss)
    f=np.full((len(ss),8),-1,dtype=np.int16)
    cost=np.zeros(f.shape);survival=np.ones_like(cost)
    for t,frame in enumerate(x):
        u,v,d,m,p=frame.T
        hazard,cdf=state.step(t,v,np.zeros(8),d,m,p,kern=kern)
        cost=np.where(f<0,cdf,cost)
        f[(f<0)&(u<hazard)]=t
        survival*=1-hazard
    assert np.allclose(survival,1-state.cdf) and np.max(state.flow[31])==0
    w=np.stack([survival,*state.flow[:31]],axis=1)
    assert np.allclose(w.sum(1),1.) and w.min()>=-1e-12
    return f,f+1,w,cost,f
