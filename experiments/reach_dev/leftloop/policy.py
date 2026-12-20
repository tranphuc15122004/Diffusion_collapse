"""Pure position selection. No use of answers or other trajectories."""
from unittest.mock import patch
from contextlib import ExitStack
import torch
from src import rcd_sampler
from .. import rollout as base
from ..round2_policy import sample as old_sample

def policy(kw,t,h):
    a=kw['a_rows']
    pos=kw['mask_pos']
    m=kw['m_rows'].double().clamp(0,1)
    if t<h.get('start',4):return a,h.get('before',0.)
    if t>=h.get('end',32):return a,h.get('after',0.)
    eta=h.get('eta',.05)
    weights=torch.zeros_like(a)
    weights[:,0]=1.
    if a.shape[1]>1:
        weights[:,1]=h.get('second',0.)
        if h.get('adaptive_second'):
            weights[:,1]*=(1.-m[:,1])*(1.-kw['e_rows'][:,0].clamp(0,1))
    if h.get('decay') is not None:
        weights[:]=h['decay']**torch.arange(a.shape[1],device=a.device,dtype=a.dtype)
    gain=h.get('gain','flat')
    if gain=='uncertain':weights*=1.-.8*m[:,:1]
    elif gain=='confident':weights*=.2+.8*m[:,:1]
    elif gain=='peak':weights*=.15+3.4*m[:,:1]*(1.-m[:,:1])
    elif gain!='flat':raise ValueError(gain)
    if 'fade' in h:
        weights*=max(0.,1.-(t-h.get('start',4))/h['fade'])
    if 'second_stage' in h and t>=h['second_stage']:
        eta=h['tail']
    if h.get('abs0'):
        weights*=(pos[:,:1]==0)
    if h.get('fallback') is not None:
        weights=torch.where(m[:,:1]<h['fallback'],torch.ones_like(weights),weights)
    return a*weights,eta

def sample(model,tok,proto,table,item,seed,name,h):
    args=(model,tok,proto,table,item,seed,name)
    if h is None:return old_sample(*args)
    base.ARMS[name]=dict(base.ARMS['rcd05'])
    if h.get('majority'):
        from .defer_majority import generate, CODE
        from .fused import unpack
        assert h==dict(majority=True,budget=.9,fused=unpack(CODE),early=.5,residual=.5,threshold=.5,deadline=7)
        return generate(args)
    if 'fused' in h:
        from .fused import generate
        return generate(args,h)
    if h.get('record'):
        from .record_action import generate
        return generate(args,h)
    if h.get('pair'):
        from .paired_action import generate
        return generate(args,h)
    original=rcd_sampler._solve_uniform_k_batch
    trace=[]
    previous=current=None
    extra=[]
    original_signals=rcd_sampler.compute_rcd_role_signals
    def observe(sample_probs,role_table):
        nonlocal previous,current
        previous,current=current,sample_probs.detach()
        return original_signals(sample_probs,role_table)
    def solve(**kw):
        t=len(trace)
        a,eta=policy(kw,t,h)
        if 'tau' in h and t>=h.get('cool_from',0):
            kw['tau']=float(h['tau'])
            kw['u_rows']=kw['m_rows']/kw['tau']-kw['lam']*kw['r_rows']
        if t>=h.get('settle',32):
            idx=kw['m_rows'].topk(2,dim=-1).indices
            kw['u_rows']=kw['u_rows'].clone().scatter_add_(1,idx,torch.full_like(kw['m_rows'][:,:2],32.))
        elif 'anchor' in h:
            # An additive log-weight on subsets containing the most confident
            # masked position. The lexical floor is applied to this new prior.
            idx=kw['m_rows'].argmax(dim=-1,keepdim=True)
            kw['u_rows']=kw['u_rows'].clone().scatter_add_(1,idx,torch.full_like(kw['m_rows'][:,:1],h['anchor']))
        if t<h.get('lex_steps',0):
            kw['u_rows']=kw['u_rows']+h['lex_gain']*kw['a_rows']*(1.-kw['m_rows'])
        if 'protect' in h and h.get('guard_after',0)<=t<h.get('guard_until',32):
            # When the leftmost token is already concentrated, remove the floor
            # and strongly favor the confidence-ranked pair in that row.
            locked=kw['m_rows'][:,:1]>=h['protect']
            if h.get('guard_after_prefix'):
                locked=locked & (kw['mask_pos'][:,:1]>0)
            a=torch.where(locked,torch.zeros_like(a),a)
            top=kw['m_rows'].topk(2,dim=-1).indices
            u=kw['m_rows']/kw['tau']-kw['lam']*kw['r_rows']
            safe=u.scatter_add(1,top,torch.full_like(u[:,:2],32.))
            if not h.get('no_pair_lock'):
                kw['u_rows']=torch.where(locked,safe,kw['u_rows'])
        if h.get('tv'):
            # The canvas is monotone. L was also masked at the previous step.
            pos=kw['mask_pos'][:,0]
            b=torch.arange(len(pos),device=pos.device)
            now=current[b,pos].float()
            tv=(now-previous[b,pos].float()).abs().sum(-1,keepdim=True).double()/2 if t else torch.zeros_like(a[:,:1])
            assert torch.isfinite(tv).all() and tv.max()<1.001
            gate=torch.ones_like(tv)
            if t>=h.get('tv_from',1):
                stable=tv<=h.get('tolerance',.25)
                if h['tv']=='reverse':stable=~stable
                gate=(1.-tv).clamp(0.,1.).square() if h['tv']=='soft' else stable.double()
                gate*=kw['m_rows'][:,:1]<h.get('max_conf',1.01)
                if h['tv']=='lock':
                    u=kw['m_rows']/kw['tau']-kw['lam']*kw['r_rows']
                    safe=u.scatter_add(1,kw['m_rows'].topk(2,dim=-1).indices,torch.full_like(u[:,:2],32.))
                    kw['u_rows']=torch.where(gate.bool(),kw['u_rows'],safe)
                a=a*gate
            extra.append([float(tv.mean()),float(gate.mean()),float(kw['m_rows'][:,0].mean())])
        out=original(**dict(kw,a_rows=a,eta=eta,floor_mode='squared' if eta else 'none'))
        assert out['converged'].all() and out['floor_viol'].max()<=1e-6
        trace.append([int(out['binding'].sum()),float(out['kl_vs_plam'].mean()),
            float(out['tv_vs_plam'].mean()),float(out['exp_rbar'].mean()),
            float(out['floor_viol'].max()),float(out['pos0_prob'].mean())])
        return out
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(rcd_sampler,'_solve_uniform_k_batch',solve))
        if h.get('tv'):ctx.enter_context(patch.object(rcd_sampler,'compute_rcd_role_signals',observe))
        row=base.rollout(*args)
    assert len(trace)==32
    row['lf_trace']=trace
    if extra:row['stability_trace']=extra
    return row
