"""Single-action expected distinct coverage (EDC). No labels, sampled tokens
or other draws are used by the online policy. The lexical alphabet includes
one common bucket for all unobserved mass, never one new type per step.
"""
import numpy as np
from itertools import product
from .adaptive_opt_ca import credit,ca_grid,conditional_update
from .adaptive_opt_risk import RiskBudget,risk_grid

def make(levels,weights,budget,m,eta,risk,feature='raw',anchor='first',reserve=False,eps=1.,solver='mm',**kw):
    return dict(mode='eos',optimized=True,edc=True,horizon=32,levels=list(levels),
        weights=list(weights),copies=8,cap=.10,budget=budget,eps=eps,eta=eta,risk=risk,
        kind='edc',distinct=m,feature=feature,anchor=anchor,reserve=reserve,solver=solver,**kw)

def grid(stage):
    schedules=[([8,12,16],[5,6,1]),([8,12,16],[3,8,1]),([6,12,20],[4,6,2]),
               ([8,12,16],[2,9,1]),([8,12,16],[1,.6065306597126334,.36787944117144233])]
    if stage in (22,23,24):
        feat=['raw','stable','lexical'][stage-22]
        for (l,w),B,m,eta,risk,anchor,res in product(schedules,[.75,.9,.98],[2,4,6,8],
                [1.,4.,16.,64.],[0.,.5,2.],['first','history'],[False,True]):
            yield make(l,w,B,m,eta,risk,feat,anchor,res)
    elif stage==25:
        # Exact penalized optimum for the most informative schedule and a control.
        for (l,w),B,m,eta,risk,feat,anchor in product([schedules[2],schedules[0]],[.75,.90,.98],
                [2,4,6,8],[16.,64.],[.5,1.,2.],['raw','stable'],['first','history']):
            yield make(l,w,B,m,eta,risk,feat,anchor,True,solver='exact')
    elif stage in (26,27):
        # Do not count an unrecognised token as a new group. The overlap of
        # consecutive forecasts is a lower envelope for any convex combination.
        for start,last,w,B,m,eta,risk,anchor in product([5,6,8],[16,18,20,22],
                [[4,6,2],[2,6,4],[1,1,1]],[.75,.90,.98],[2,4,6,8],[16.,64.],
                [0.,.5,1.,2.],['first','history']):
            yield make([start,12,last],w,B,m,eta,risk,'overlap' if stage==26 else 'stable',
                       anchor,True)
    elif stage in (28,29):
        # Marginalize a random number of retained draws rather than choosing m.
        # Anchor and timing geometry follow the 404 control comparisons.
        for start,last,w,B,rho,eta,risk,anchor in product([6,8],[16,18,20,22],
                [[4,6,2],[2,6,4],[1,1,1]],[.75,.90,.98],[.15,.3,.5,.75],[16.,64.],
                [0.,.5,1.],['first','history']):
            yield make([start,12,last],w,B,8,eta,risk,'overlap' if stage==28 else 'stable',
                       anchor,True,rho=rho)
    elif stage in (30,31):
        # Follow-up to Hist6 and Distinct90: shrink the history forecast
        # toward the initial prediction within one causal occupancy update.
        for w,B,omega,m,eta,risk in product([[4,6,2],[3,6,3],[2,6,4],[1,1,1],[5,6,1]],
                [.75,.8,.85,.9,.95],[.15,.35,.5,.65,.85],[4,6,8],[16.,32.,64.,128.],[.25,.5,.75,1.]):
            yield make([6,12,20],w,B,m,eta,risk,'raw' if stage==30 else 'overlap',
                       'shrink',True,omega=omega)
    elif stage>=42:
        yield from risk_grid(stage)
    elif stage>=32:
        yield from ca_grid(stage)
    else:raise ValueError(stage)

def utility(p,m):
    return (-np.expm1(m*np.log1p(-np.minimum(p,1-1e-16)))).sum(-1)/m[...,0]

def update(q,d,m,centre,alpha,upper,penalty,exact,rho=None):
    """q is the forecast at centre. Safe minorization or exact bisection."""
    if rho is None:rho=np.ones(len(q))
    miss=np.clip(1-rho[:,None]*q,0.,1.)
    g=np.sum(d*miss**(m-1),axis=1)-penalty
    L=rho*(m[:,0]-1)*np.sum(d*d,axis=1)
    x=np.clip(centre+alpha*g/(1+alpha*L),0,upper)
    if np.any(exact):
        k=np.flatnonzero(exact & (alpha>0))
        lo=np.zeros(len(k));hi=upper[k].copy()
        for _ in range(35):
            v=(lo+hi)/2
            y=miss[k]-(rho[k]*(v-centre[k]))[:,None]*d[k]
            f=alpha[k]*((d[k]*np.clip(y,0.,1.)**(m[k]-1)).sum(1)-penalty[k])-(v-centre[k])
            lo=np.where(f>0,v,lo);hi=np.where(f>0,hi,v)
        x[k]=(lo+hi)/2
    return x

def history(lex,feature):
    # Compress IDs separately for each draw and using only the current prefix.
    a=np.asarray(lex);ids=a[:,:,0].astype(int);v=a[:,:,1]
    unique,idx=np.unique(ids[v>0],return_inverse=True)
    p=np.zeros((len(a),len(unique)+1))
    p[np.nonzero(v>0)[0],idx.reshape(-1)]=v[v>0]
    if feature.startswith('ca:'):return credit(p,feature)
    if feature in ('stable','overlap'):
        p[1:]=np.minimum(p[1:],p[:-1])
    if feature=='overlap':
        # Remove the null event from the utility without redistributing it.
        return p/np.maximum(1,p.sum(1,keepdims=True))
    if feature not in ('raw','lexical','stable'):raise ValueError(feature)
    mass=p.sum(1)
    p[:,-1]=np.where(mass>1.e-12,0.,1.) if feature=='lexical' else np.maximum(0,1-mass)
    return p/p.sum(1,keepdims=True)

class Coverage:
    def __init__(self,ss):
        self.ss=ss;self.n=len(ss)
        self.loss=RiskBudget(ss)
        def col(name):return np.asarray([s[name] for s in ss])
        self.m=col('distinct')[:,None]
        self.price=np.array([s.get('price',0.) for s in ss])
        self.conditional=np.array([s.get('conditional',False) for s in ss])
        self.slack=np.array([s.get('slack',np.inf) for s in ss])
        self.rho=np.array([s.get('rho',1.) for s in ss])
        assert np.all((self.rho>0)&(self.rho<=1))
        self.eta=col('eta');self.lam=col('risk');self.B=col('budget');self.cap=col('cap')
        self.res=col('reserve');self.eps=col('eps');self.exact=col('solver')=='exact'
        self.avg=col('anchor')=='history';self.feature=col('feature')
        self.shrink=col('anchor')=='shrink'
        self.omega=np.array([s.get('omega',0.) for s in ss])
        assert np.all((self.omega>=0)&(self.omega<=1))
        assert np.all((self.B<1)&(self.B>0)) and np.all(self.m>=2)
        self.levels=sorted(set(x for s in ss for x in s['levels']))
        self.weights=np.zeros((len(ss),len(self.levels)))
        for i,s in enumerate(ss):
            a=np.array(s['weights'],float);assert min(a)>0 and s['copies']==8
            self.weights[i,[self.levels.index(v) for v in s['levels']]]=a/a.sum()
        self.area=np.zeros(8);self.cdf=np.zeros((self.n,8))
        self.limit=np.full_like(self.cdf,-1.);self.flow=[];self.lex=[]
    def step(self,t,valid,left,tv,mass,peak,lex=None,**kwargs):
        assert t==len(self.flow)
        self.lex.append(lex)
        ok=(t>0)&valid.astype(bool)&(left==0)
        m=np.clip(mass,0,1);end=self.area+ok*(1-(1-m)**8)
        x=np.zeros_like(self.cdf);levels=np.asarray(self.levels)
        for i in np.flatnonzero(ok):
            cross=(self.area[i]<levels)&(end[i]>=levels)
            if not cross.any():continue
            w=self.weights[:,cross].sum(1)
            future=self.weights[:,end[i]<levels].sum(1)
            if not np.any(w):continue
            if self.loss.active:
                plain=history([z[i] for z in self.lex],'ca:none:1')
                room,rate=self.loss.bound(plain,i,future)
            past=np.array([v[:,i] for v in self.flow]).T
            for feat in np.unique(self.feature[w>0]):
                k=np.flatnonzero((w>0)&(self.feature==feat))
                P=history([z[i] for z in self.lex],feat)
                A=np.where(self.avg[k,None],P[:-1].mean(0),P[0])
                if self.shrink[k].any():
                    A+=self.omega[k,None]*(P[:-1].mean(0)-P[0])
                delta=P[-1]-A
                c=self.cdf[k,i]
                b=self.B[k]*np.minimum(1,m[i]/self.cap[k])
                self.limit[k,i]=np.where(self.limit[k,i]<0,b,self.limit[k,i])
                rem=np.maximum(0,self.limit[k,i]-c)
                a=w[k]/(w[k]+future[k])
                raw=w[k]*b*(b*tv[i]<=self.eps[k])
                upper=np.minimum(np.where(self.res[k],rem,self.B[k]-c),
                                 (1-c)*self.eps[k]/max(tv[i],1.e-15)).clip(min=0)
                if self.loss.active:
                    self.loss.tight[k,i]+=(room[k]+1.e-10<upper)
                    upper=np.minimum(upper,room[k])
                centre=np.clip(np.where(self.res[k],rem*a,raw),0,upper)
                alpha=self.eta[k]*centre*np.where(self.res[k],1-a,1.)
                Q=past[k]@P[:-1]+(1-c[:,None])*A+centre[:,None]*delta
                gain=delta.sum(1)
                penalty=self.lam[k]*tv[i]-self.price[k]*gain
                for mask,solve,arg in [(self.conditional[k],conditional_update,self.slack),
                                       (~self.conditional[k],update,self.rho)]:
                    if not np.any(mask):continue
                    j=k[mask]
                    x[j,i]=solve(Q[mask],delta[mask],self.m[j],centre[mask],alpha[mask],
                                 upper[mask],penalty[mask],self.exact[j],arg[j])
                # Keep forecast hit mass within slack of the same-state prior.
                # Concavity permits projecting either scalar solution.
                diff=(x[k,i]-centre)*gain
                bad=diff < -self.slack[k]
                if bad.any():
                    x[k[bad],i]=centre[bad]-self.slack[k[bad]]/gain[bad]
                assert np.all((x[k,i]-centre)*gain>=-self.slack[k]-1.e-10)
            if self.loss.active:self.loss.debit(i,x[:,i],rate)
        z=x/(1-self.cdf);self.cdf+=x;self.area=end;self.flow.append(x)
        assert (z>=0).all() and (z<=1+1.e-10).all() and (self.cdf<=self.B[:,None]+1.e-10).all()
        assert (z*tv<=self.eps[:,None]+1.e-10).all()
        return z,self.cdf

def replay(z,ss):
    _,(x,lex,_),_,_,_,_=z
    state=Coverage(ss);f=np.full((len(ss),8),-1,dtype=np.int16)
    cost=np.zeros(f.shape);survival=np.ones(f.shape)
    for t,frame in enumerate(x):
        u,v,d,m,p=frame.T
        hazard,cdf=state.step(t,v,np.zeros(8),d,m,p,lex=lex[t])
        cost=np.where(f<0,cdf,cost)
        f[(f<0)&(u<hazard)]=t
        survival*=1-hazard
    assert np.allclose(survival,1-state.cdf) and np.max(state.flow[31])==0
    w=np.stack([survival,*state.flow[:31]],axis=1)
    assert np.allclose(w.sum(1),1.) and w.min()>=-1e-12
    return f,f+1,w,cost,f
