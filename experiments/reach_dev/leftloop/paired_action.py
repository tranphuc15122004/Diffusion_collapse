"""Two-action position policy for k=2. No lookahead and no shared state across draws."""
import torch
from unittest.mock import patch
from .. import rollout as base

def choose_probability(h,c,cap,lam=1.,k=8):
    # Maximize expected distinct alternative marks / K - c z - lam z^2 / 2.
    assert lam>0 and k>=2
    def grad(z):
        return (h*(1.-z*h).pow(k-1)).sum(-1,keepdim=True)-c-lam*z
    low=torch.zeros_like(cap)
    high=cap
    for _ in range(24):
        mid=(low+high)*.5
        inc=grad(mid)>0
        low,high=torch.where(inc,mid,low),torch.where(inc,high,mid)
    z=torch.where(grad(cap)>=0,cap,torch.where(grad(low*0)<=0,0.,low))
    g=grad(z)
    error=torch.maximum(g*(cap-z),-g*z).clamp_min(0)
    return z,error

class Action:
    def __init__(self,spec):
        self.s=spec
        self.last=None
        self.steps=[]
        self.used=None
        self.survival=None
    def __call__(self, **kw):
        p=kw['sample_probs']
        m=kw['max_prob']
        mask=kw['gen_mask'].bool()
        dev=m.device
        n,width=m.shape
        assert width==64 and all(k==2 for k in kw['k_per_row'])
        t=len(self.steps)
        spec=self.s
        if self.used is None:
            self.used=torch.zeros(n,1,dtype=torch.bool,device=dev)
            self.survival=torch.ones(n,1,dtype=torch.double,device=dev)
        table=kw['role_table'].to(dev)
        ranked=m.masked_fill(~mask,-torch.inf)
        # Use the same per-row topk, including tie resolution, as Strict TPP.
        det=torch.stack([torch.topk(r,2).indices for r in ranked])
        anchor=det[:,0]
        left=mask.long().argmax(1)
        r=torch.arange(n,device=dev)
        now=p[r,left].float()
        other=p[r,anchor].float()
        visited=(~mask)&torch.isin(kw['gen_tokens'],torch.as_tensor(list(table.stop_ids),device=dev,dtype=kw['gen_tokens'].dtype))
        visible=~(visited & (torch.arange(width,device=dev)[None,:]<left[:,None])).any(1,keepdim=True)
        valid=visible & ~(det==left[:,None]).any(1,keepdim=True) & ~self.used
        if not spec.get('start',0)<=t<spec.get('end',8):valid=valid & False
        if spec.get('prefix',False):valid=valid & (left[:,None]==0)
        # Top 32 post-nucleus lexical tokens, excluding the highest lexical token.
        lex=now*table.lex_mask.float()
        vals,idx=lex.topk(32,dim=-1)
        if self.last is not None and spec.get('persistent',True):
            vals=torch.minimum(vals,self.last[r,left].gather(1,idx).float())
        h=vals[:,1:].double()
        self.last=p.detach()
        g_left=(1.-now.square().sum(1,keepdim=True)).double().clamp(0,1)
        g_anchor=(1.-other.square().sum(1,keepdim=True)).double().clamp(0,1)
        dep=torch.minimum(g_left,g_anchor)
        delta=(m[r,det[:,1]]-m[r,left]).clamp_min(0).double().unsqueeze(1)
        cost=spec.get('price',.25)*delta+spec.get('rho',1.)*dep
        B=spec['budget']
        assert 0<=B<1
        cap=(1.-(1.-B)/self.survival).clamp(min=0,max=spec.get('cap',.24))*valid
        if spec.get('flat',False):
            z=cap
            error=torch.zeros_like(z)
        else:
            z,error=choose_probability(h,cost,cap,spec.get('lam',1.),spec.get('marks',8))
        assert kw['generator'] is not None
        u=torch.rand(n,1,dtype=torch.float64,device=dev,generator=kw['generator'])
        fire=(u<z)
        self.survival=self.survival*(1.-z)
        self.used=self.used|fire
        chosen=torch.where(fire,torch.stack([anchor,left],dim=-1),det)
        selected=torch.zeros_like(mask).scatter_(1,chosen,True)
        assert selected.sum(1).eq(2).all() and not (selected&~mask).any()
        self.steps.append(torch.cat([z,fire.double(),h.sum(1,keepdim=True),delta,dep,
                                     1.-self.survival,error,valid.double()],dim=1))
        return dict(selected_mask=selected,selected_idx=list(chosen.unbind(0)))

class NoRCDTelemetry:
    """The RCD solver is bypassed. Save the two-action trace instead."""
    def __init__(self,*args,**kw):pass
    def record_batch(self,**kw):pass
    def summary(self):return {}

def generate(args,spec):
    act=Action(spec)
    with patch.object(base.llada,'select_rcd_positions_batch',act),patch.object(base.llada,'RCDTelemetryTracker',NoRCDTelemetry):
        out=base.rollout(*args)
    arr=torch.stack(act.steps)
    assert arr.shape==(32,8,8) and torch.isfinite(arr).all()
    assert arr[:,:,1].sum(0).max()<=1 and arr[:,:,5].max()<=spec['budget']+1e-9 and arr[:,:,6].max()<=1e-6
    out['action_trace']=arr.cpu().tolist()
    return out
