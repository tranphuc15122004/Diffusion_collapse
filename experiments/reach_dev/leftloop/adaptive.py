"""Single-change stopping rule. The only state is per-trajectory evidence and CDF.
The simulator and online selector both call Evidence.step, using float64 inputs.
"""
import numpy as np
from itertools import product

def grid(stage):
    if stage==1:
        # Controls: hit a run of stable steps, or accumulate evidence across steps.
        for th,eps,pat,shape,b in product([.2,.3,.4,.5,.6],[.025,.05,.1,1.],[1,2,3,4,5,6],[0,2,4],[.6,.9]):
            yield dict(mode='run',threshold=th,eps=eps,dose=pat,power=shape,budget=b)
        for mode,price,dose,shape,b in product(['sum','square','relative'],[0.,1.,2.],[.5,1.,1.5,2.,2.5,3.,3.5,4.,4.5,5.],[0,1,2,4,8],[.6,.9]):
            yield dict(mode=mode,price=price,dose=dose,power=shape,budget=b)
    elif stage==2:
        # Distinguish new information from a repeated forecast. The initial
        # observation contributes once, then a saturating increment is charged.
        for mode,delta,dose,power,b in product(['refresh','driftclock','cert','relative_cert'],
                [.025,.05,.1,.2],[.375,.5,.625,.75,1.,1.5,2.,2.5,3.],[0,1,2,4,8],[.5,.6,.75,.9]):
            yield dict(mode=mode,delta=delta,dose=dose,power=power,budget=b)
    elif stage==3:
        # A unit is the probability of sampling at least one supported alternative
        # in k independent surrogate proposals. Limit CDF by current support.
        for mode,k,dose,power,cap,b in product(['opportunity','conservative'],[1,2,4,8],
                    [.5,1.,1.5,2.,3.,4.,5.,5.5,6.],[0,1,2,4],[.25,.4,.5,.625,.75],[.6,.75,.9]):
            yield dict(mode=mode,copies=k,dose=dose,power=power,cap=cap,budget=b)
    elif stage==4:
        # Uniform threshold on [dose-width,dose]. A positive width allows
        # genuinely different stopping times instead of a last-step trigger.
        for k,dose,width,cap,b,price in product([2,4,8],[4.,4.5,5.,5.5,6.,6.5],
                   [.5,1.,1.5,2.,3.,4.],[.4,.5,.6,.75],[.75,.9],[0.,.5,1.,2.]):
            yield dict(mode='ramp',copies=k,dose=dose,width=width,cap=cap,budget=b,price=price)
    elif stage==5:
        # Smooth CDF: a power law and a nonzero slope across the entire window.
        # Test a family with k tied to the number of samples and half that size.
        for k,dose,power,cap,b,price in product([4,8],[5.,5.5,6.,6.5,7.],
                 [3,5,7,10,14,20],[.35,.45,.5,.55,.65],[.7,.8,.9],[0.,.5,1.,1.5,2.]):
            yield dict(mode='smooth',copies=k,price=price,dose=dose,power=power,cap=cap,budget=b)
    elif stage==6:
        # CDF of the k-th supported opportunity in a Bernoulli surrogate.
        for copies,need,cap,b,price in product([1,2,3,4,6,8],range(1,7),
                                [.25,.4,.5,.6,.75],[.6,.75,.9],[0.,.5,1.,1.5,2.]):
            yield dict(mode='arrival',copies=copies,price=price,dose=need,power=1,cap=cap,budget=b)
    else:
        raise ValueError(stage)

class Evidence:
    def __init__(self,specs):
        self.specs=specs
        def column(key,default=0):
            return np.array([s.get(key,default) for s in specs])[:,None]
        self.b=column('budget')
        self.dose=column('dose')
        self.mode=column('mode')
        self.p=column('power')
        self.th=column('threshold')
        self.eps=column('eps',1.)
        self.price=column('price')
        self.delta=column('delta',1.)
        self.copies=column('copies',1)
        self.cap=column('cap',1.)
        self.width=column('width',1.)
        self.counts=None
        self.drift=0.
        self.area=self.cdf=0.
        assert (self.b>0).all() and (self.b<1).all() and (self.dose>0).all()

    def step(self,t,valid,left,tv,mass,peak):
        # Only observations available before the current action. At t=0 no
        # previous prediction exists. Once slot 0 is filled it cannot reappear.
        m=np.clip(mass,0,1)
        ok=(t>0)&(left==0)&valid.astype(bool)
        run=(self.mode=='run')
        stable=ok & (m>=self.th)&(tv<=self.eps)
        unit=np.maximum(m-self.price*tv,0)
        unit=np.where(self.mode=='square',unit**2,unit)
        unit=np.where(self.mode=='relative',unit/np.maximum(unit+peak,1e-12),unit)
        novelty=tv/(tv+self.delta)
        unit=np.where(self.mode=='refresh',m*(1 if t==1 else novelty),unit)
        unit=np.where(self.mode=='driftclock',m*novelty,unit)
        # A lower bound on common mass across the last three predictions.
        cert=np.maximum(m-self.drift,0)*(t>=2)
        unit=np.where(self.mode=='cert',cert*self.delta/(self.delta+tv),unit)
        unit=np.where(self.mode=='relative_cert',cert/np.maximum(cert+peak+self.delta,1e-12),unit)
        support=np.where(self.mode=='conservative',np.maximum(m-tv,0),m)
        ramp=self.mode=='ramp'
        smooth=self.mode=='smooth'
        arrival=self.mode=='arrival'
        support=np.where(ramp|smooth|arrival,np.maximum(m-self.price*tv,0),support)
        capped=(self.mode=='opportunity')|(self.mode=='conservative')|ramp|smooth|arrival
        unit=np.where(capped,1-(1-support)**self.copies,unit)
        self.drift=tv
        self.area=np.where(run,stable*(self.area+1),self.area+ok*unit)
        ratio=np.minimum(self.area/self.dose,1.)
        intensity=np.where(self.p==0,ratio>=1,ratio**self.p)
        intensity=np.where(ramp,np.clip(1+(self.area-self.dose)/self.width,0,1),intensity)
        if arrival.any():
            # Probability of reaching at least j successes, j from 0 to 7.
            if self.counts is None:
                self.counts=np.zeros((*unit.shape,8))
                self.counts[:,:,0]=1.
            self.counts[:,:,1:]+=np.diff(self.counts,axis=2)*(-unit*ok)[:,:,None]
            reached=np.take_along_axis(self.counts,self.dose.astype(int)[:,:,None],axis=2)[:,:,0]
            intensity=np.where(arrival,reached,intensity)
        limit=np.where(capped,np.minimum(1,support/self.cap),1)
        target=self.b*intensity*ok*limit
        nxt=np.maximum(self.cdf,target)
        z=(nxt-self.cdf)/(1-self.cdf)
        self.cdf=nxt
        return z,nxt

def simulate(row,specs):
    x=np.asarray(row,dtype=np.float64)
    assert x.shape==(8,8,73) and np.isfinite(x).all()
    state=Evidence(specs)
    w=np.zeros((len(specs),9,8));f=np.full((len(specs),8),-1,dtype=np.int8)
    cost=np.zeros_like(f,dtype=float)
    old=0.
    for t,stats in enumerate(x):
        u,v,l,_,_,tv,peak=stats[:,:7].T
        z,c=state.step(t,v,l,tv,stats[:,42:].sum(1),peak)
        assert z.min()>=0 and z.max()<1 and np.allclose(c,old+(1-old)*z)
        cost=np.where(f<0,c,cost)
        f[(f<0)&(u<z)]=t
        w[:,t+1]=c-old
        old=c
    w[:,0]=1-old
    assert w.min()>=0 and np.allclose(w.sum(1),1) and (cost<=state.b+1e-10).all()
    return f,w,cost

def generate(args,spec):
    import torch
    from unittest.mock import patch
    from . import fused
    from .paired_action import NoRCDTelemetry
    from .. import rollout as base
    state=Evidence([spec])
    def choose(code,t,valid,left,gap,tv,peak,lex,mass,raw,spent):
        fields=torch.stack([valid.double(),left.double(),tv,mass,peak]).detach().cpu().numpy()
        z,c=state.step(t,*fields)
        return tuple(torch.as_tensor(a[0],device=spent.device,dtype=spent.dtype) for a in (z,c))
    sel=fused.Selector([])
    with patch.object(fused,'transition',choose),patch.object(base.llada,'select_rcd_positions_batch',sel),patch.object(base.llada,'RCDTelemetryTracker',NoRCDTelemetry):
        r=base.rollout(*args)
    trace=torch.stack(sel.trace).cpu().numpy()
    assert trace.shape==(32,8,3) and (trace[:,:,1].sum(0)<=1).all() and trace[:,:,2].max()<=spec['budget']+1e-9
    f=np.where(trace[:,:,1].sum(0),trace[:,:,1].argmax(0),-1)
    r.update(fused_trace=trace.tolist(),replay=dict(times=f.tolist(),budget_used=trace[-1,:,2].tolist(),solver_gap=0.))
    return r
