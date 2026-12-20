"""One constrained position decision per step. No policy choice between draws.
The same math is used in online decoding and the offline ablation screen.
"""
import torch
MODULES=('cheap','drift','regularize','dominant','early','wait','gap','mass','band','stable','rise','record','late')
BITS={name:1<<i for i,name in enumerate(MODULES)}
B=.90
def mask_for(names):
    assert len(set(names))==len(names)
    return sum(BITS[k] for k in names)
def unpack(code):
    return [name for name in MODULES if code & BITS[name]]

def optimum(alt,gap,dep,tv,code):
    # All 16 combinations of the four terms affecting the unconstrained root.
    # The box and budget are applied afterwards by the same projection.
    h=alt[...,:1] if code & BITS['dominant'] else alt
    c=(.1 if code & BITS['cheap'] else .25)*gap+dep
    if code & BITS['drift']: c=c+.25*tv
    lam=1.5 if code & BITS['regularize'] else 1.
    def d(z):
        return (h*(1.-z[...,None]*h).pow(7)).sum(-1)-c-lam*z
    lo=torch.zeros_like(gap)
    hi=torch.full_like(gap,.35)
    for _ in range(24):
        mid=(hi+lo)*.5
        inc=d(mid)>0
        lo,hi=torch.where(inc,mid,lo),torch.where(inc,hi,mid)
    return torch.where(d(torch.full_like(gap,.35))>=0,.35,lo)

def transition(code,t,valid,left,gap,tv,m,lex,mass,raw,spent):
    # Features are per trajectory. The code is constant throughout all 32 steps.
    def on(name):return (code & BITS[name])!=0
    ok=valid.bool()
    ok=ok & (~on('wait') | (t>=1)) & (~on('gap') | (gap<=.8))
    ok=ok & (~on('mass') | (mass>=.5)) & (~on('band') | (m<.65))
    ok=ok & (~on('stable') | (tv<=.25))
    allowed=~on('early') | (t<3)
    floor=on('rise')*lex*(.05 if t<4 else .085)
    score=torch.maximum(raw,floor)*allowed
    # Unlock a final opportunity at step seven for persistent alternatives.
    if t==7:
        score=torch.maximum(score,on('late')*(left==0)*mass.clamp(0,1)*B)
    q=score*ok
    remain=(1-spent).clamp_min(1-B-1e-12)
    cap=((B-spent)/remain).clamp_min(0)
    z=torch.where(on('record'),(q-spent).clamp_min(0)/remain,q)
    z=torch.minimum(z,cap)
    return z,spent+(1-spent)*z

def bank_law(stats):
    x=torch.tensor(stats,dtype=torch.float64)
    assert x.shape==(8,8,73)
    u,valid,left,gap,dep,tv,m=x[:,:,:7].unbind(2)
    alt=x[:,:,42:]
    mass=alt.sum(-1)
    lex=x[:,:,9:41].sum(-1)
    raw=torch.stack([optimum(alt,gap,dep,tv,c) for c in range(16)])
    codes=torch.arange(1<<len(MODULES))[:,None]
    spent=torch.zeros(len(codes),8,dtype=x.dtype)
    fire=torch.full_like(spent,-1,dtype=torch.long)
    flow=[]
    for t in range(8):
        z,nxt=transition(codes,t,valid[t],left[t],gap[t],tv[t],m[t],lex[t],mass[t],raw[codes[:,0]%16,t],spent)
        assert z.min()>=0 and z.max()<=1 and nxt.max()<=B+1e-9
        flow.append(nxt-spent)
        fire[(fire<0)&(u[t]<z)]=t
        spent=nxt
    prob=torch.stack([1-spent,*flow],axis=1)
    assert prob.min()>=0 and (prob.sum(1)-1).abs().max()<1e-9
    return fire.numpy(),prob.numpy()

class Selector:
    def __init__(self,names):
        self.code=mask_for(names)
        self.previous=None
        self.trace=[]
    def __call__(self,**kw):
        p=kw['sample_probs']
        mask=kw['gen_mask'].bool()
        m=kw['max_prob']
        n,width=m.shape
        assert width==64 and all(k==2 for k in kw['k_per_row'])
        dev=m.device
        t=len(self.trace)
        r=torch.arange(n,device=dev)
        if t==0:
            self.used=torch.zeros(n,device=dev,dtype=torch.bool)
            self.spent=torch.zeros(n,device=dev,dtype=torch.double)
        det=torch.stack([row.topk(2).indices for row in m.masked_fill(~mask,-torch.inf)])
        z=torch.zeros_like(self.spent)
        if t<8:
            role=kw['role_table'].to(dev)
            left=mask.long().argmax(1)
            blocked=(~mask)&torch.isin(kw['gen_tokens'],torch.as_tensor(list(role.stop_ids),device=dev,dtype=kw['gen_tokens'].dtype))
            before=torch.arange(width,device=dev)[None,:]<left[:,None]
            valid=~self.used & ~(blocked&before).any(1) & ~(det==left[:,None]).any(1)
            now=p[r,left].float()
            old=now if t==0 else self.previous[r,left].float()
            vals,ix=(now*role.lex_mask.float()).topk(32,dim=-1)
            alt=torch.minimum(vals,old.gather(1,ix))[:,1:].double()
            other=p[r,det[:,0]].float()
            gap=(m[r,det[:,1]]-m[r,left]).clamp_min(0).double()
            dep=torch.minimum(1-now.square().sum(1),1-other.square().sum(1)).clamp(0,1).double()
            tv=(.5*(now-old).abs().sum(1)).double()
            raw=optimum(alt,gap,dep,tv,self.code)
            z,self.spent=transition(torch.tensor(self.code,device=dev),t,valid,left,gap,tv,m[r,left].double(),
                vals.double().sum(1),alt.sum(1),raw,self.spent)
            self.previous=p.detach() if t<7 else None
        assert kw['generator'] is not None
        u=torch.rand(n,1,dtype=torch.double,device=dev,generator=kw['generator'])[:,0]
        fire=u<z
        assert not (self.used&fire).any()
        self.used|=fire
        if t<8:det[:,1]=torch.where(fire,left,det[:,1])
        sel=torch.zeros_like(mask).scatter_(1,det,True)
        assert sel.sum(1).eq(2).all() and not (sel&~mask).any()
        self.trace.append(torch.stack([z,fire.double(),self.spent],1))
        return dict(selected_mask=sel,selected_idx=list(det.unbind(0)))

def generate(args,spec):
    assert set(spec)=={'budget','fused'} and spec['budget']==B
    from unittest.mock import patch
    from .paired_action import NoRCDTelemetry
    from .. import rollout as base
    sel=Selector(spec['fused'])
    with patch.object(base.llada,'select_rcd_positions_batch',sel),patch.object(base.llada,'RCDTelemetryTracker',NoRCDTelemetry):
        row=base.rollout(*args)
    tr=torch.stack(sel.trace)
    assert tr.shape==(32,8,3) and tr[:,:,2].max()<=B+1e-9
    row['fused_trace']=tr.cpu().tolist()
    row['replay']=dict(times=[next((t for t,step in enumerate(row['fused_trace']) if step[j][1]),-1)
                              for j in range(8)],budget_used=tr[-1,:,2].cpu().tolist(),solver_gap=2.1e-8)
    return row
