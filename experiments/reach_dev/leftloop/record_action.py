"""Streaming LLaDA implementation. Identical stochastic inputs to the paired branch bank."""
from unittest.mock import patch
import torch
from .. import rollout as base
from .paired_action import NoRCDTelemetry
from .record import Record

class RecordAction:
    def __init__(self,spec):
        self.policy=Record(spec)
        self.steps=[]
        self.previous=None
        self.used=None

    def __call__(self, **kw):
        p=kw['sample_probs']
        mask=kw['gen_mask'].bool()
        m=kw['max_prob']
        device=p.device
        n,width=m.shape
        assert width==64 and all(k==2 for k in kw['k_per_row'])
        if self.used is None:
            self.used=torch.zeros(n,dtype=torch.bool,device=device)
        rows=torch.arange(n,device=device)
        det=torch.stack([v.topk(2).indices for v in m.masked_fill(~mask,-torch.inf)])
        left=mask.long().argmax(1)
        # Slot 0 has no preceding stop, and is the only eligible anchor for lexical evidence.
        valid=(left==0)&~(det==0).any(1)&~self.used
        now=p[:,0].float()
        vals,idx=(now*kw['role_table'].to(device).lex_mask.float()).topk(32,dim=-1)
        old=now if self.previous is None else self.previous
        tv=(.5*(now-old).abs().sum(1)).double()
        current=vals[:,1:].double().sum(1)
        overlap=torch.minimum(vals,old.gather(1,idx))[:,1:].double().sum(1)
        self.previous=now.detach().clone()
        gap=(m[rows,det[:,1]]-m[:,0]).clamp_min(0).double()
        z=self.policy.step(valid,left,tv,overlap,current,m[:,0].double(),gap)
        assert kw['generator'] is not None
        fire=(torch.rand(n,1,device=device,generator=kw['generator'],dtype=torch.double)[:,0]<z)
        self.used |= fire
        chosen=det.clone()
        chosen[:,1]=torch.where(fire,left,det[:,1])
        selected=torch.zeros_like(mask).scatter_(1,chosen,True)
        assert selected.sum(1).eq(2).all() and not (selected&~mask).any()
        self.steps.append(torch.stack([z,fire.double(),overlap,gap,tv,self.policy.spent,
                                       torch.zeros_like(z),valid.double()],dim=1))
        return dict(selected_mask=selected,selected_idx=list(chosen.unbind(0)))

def generate(args,spec):
    act=RecordAction(spec)
    with patch.object(base.llada,'select_rcd_positions_batch',act),patch.object(base.llada,'RCDTelemetryTracker',NoRCDTelemetry):
        out=base.rollout(*args)
    arr=torch.stack(act.steps)
    assert arr.shape==(32,8,8) and torch.isfinite(arr).all()
    assert arr[:,:,1].sum(0).max()<=1 and arr[:,:,5].max()<=spec['budget']+1e-9
    out['action_trace']=arr.cpu().tolist()
    return out
