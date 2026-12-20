"""Alternative to the frozen rule, for evaluation after the original confirmation.
Position-only step function with the same signature as fused.transition.
"""
import torch
from .fused import B,mask_for
CODE=mask_for(['cheap','drift','dominant','early','wait','late'])

def majority_step(code,t,valid,left,gap,tv,m,lex,mass,raw,spent,*,residual=0.):
    if t in (1,2):
        q=raw*.5
    elif t==7:
        q=(left==0)*torch.where(mass>=.5,torch.ones_like(mass),residual*mass)*B
    else:
        q=torch.zeros_like(raw)
    remaining=1-spent
    z=torch.minimum(q*valid.bool(),((B-spent)/remaining).clamp_min(0))
    return z,spent+remaining*z

def generate(args):
    # Reuse the same decoding loop and base utility. Only change the hazard.
    from unittest.mock import patch
    from . import fused
    from functools import partial
    with patch.object(fused,'transition',partial(majority_step,residual=.5)):
        return fused.generate(args,dict(fused=fused.unpack(CODE),budget=B))
