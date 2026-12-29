"""Fixed schedule counterfactuals. A donor and four replays form one atomic checkpoint."""
import torch
from src.data_utils import format_prompt, strip_generation_text
from src.llada_sampler import _top_p_logits
from src.metrics.knowledge import match_coverageqa_group
from experiments.reach_dev.pool.lfcode import opening
from .plan import hashkey,T_ARMS

def stats(p, valid, stops):
    entropy=-torch.special.xlogy(p,p).sum(-1)
    v=p[:,valid]
    mass=v.sum(-1)
    conditional=v/mass[:,None].clamp_min(1e-30)
    return torch.stack((entropy,entropy.exp(),p[:,stops].sum(-1),mass,
                        conditional.square().sum(-1),(mass>0).float()),dim=-1)

def draw(p,u):
    c=p.cumsum(-1,dtype=torch.float64)
    return torch.searchsorted(c,(u*c[...,-1]).unsqueeze(-1),right=True).squeeze(-1).clamp_max(p.shape[-1]-1)

@torch.inference_mode()
def grid(kit,item,seed):
    dev=kit.model.device
    prompt=kit.tok(format_prompt(item,kit.proto,mode=kit.mode,tokenizer=kit.tok),add_special_tokens=False)['input_ids']
    prefix=torch.tensor(prompt,device=dev)[None].expand(8,-1)
    mask=opening.MASK
    stops=list(opening.STOPS)
    valid=sorted({ids[0] for group in item['answers'] for name in group
                  if (ids:=kit.tok(name,add_special_tokens=False)['input_ids'])} - {mask,*stops})
    assert valid
    def rng(tag,shape):
        g=torch.Generator(device=dev).manual_seed(int(hashkey(f"{item['id']}|{seed}|{tag}")[:14],16))
        return torch.rand(shape,device=dev,generator=g,dtype=torch.float64)
    def blank(): return torch.full((8,64),mask,device=dev,dtype=torch.long)
    def logits(x):
        z=kit.model(torch.cat([prefix,x],dim=1)).logits
        z=(z[:,-65:-1] if kit.name=='dream' else z[:,-64:]).float()
        z[...,mask]=-torch.inf
        return z/.6
    def record(x):
        ids=x.tolist()
        texts=[strip_generation_text(kit.tok.decode(row[:next((i for i,t in enumerate(row) if t in stops),64)],skip_special_tokens=True),'coverageqa') for row in ids]
        return dict(ids=ids,texts=texts,groups=[match_coverageqa_group(t,item['answers'],item.get('category')) if t else None for t in texts])
    pick=rng('opening',(8,))
    u=rng('donor',(32,8,64))
    v=rng('replay',(32,8,64))
    sizes=([1]+[2]*30+[3] if kit.name=='dream' else [2]*32)
    sizes[-1]-=1
    x=blank()
    schedule=[]
    trajectory=[]
    for step,n in enumerate(sizes):
        z=logits(x)
        pre=z[:,0].softmax(-1)
        # Same rank law as Det after the top-p cut. Chunk the sort to limit VRAM.
        p=torch.cat([_top_p_logits(a,.95).softmax(-1) for a in z.split(1)])
        trajectory.append(torch.stack([stats(pre,valid,stops),stats(p[:,0],valid,stops)]))
        if step==0: early=draw(p[:,0],pick)
        if step==31: late=draw(p[:,0],pick)
        conf=p.amax(-1).masked_fill(x!=mask,-1)
        conf[:,0]=-1
        pos=conf.topk(n,dim=1).indices
        schedule.append(pos)
        idx=torch.arange(8,device=dev)[:,None]
        x.scatter_(1,pos,draw(p[idx,pos],u[step].gather(1,pos)))
        del p,z
    assert (x[:,0]==mask).all() and not (x[:,1:]==mask).any()
    x[:,0]=late
    conditions={'donor':record(x)}
    hidden=None
    for arm in T_ARMS:
        token=early if arm.startswith('early') else late
        show=arm.endswith('visible')
        x=blank()
        if show: x[:,0]=token
        for step,pos in enumerate(schedule):
            z=logits(x)[idx,pos]
            p=_top_p_logits(z,.95).softmax(-1)
            x.scatter_(1,pos,draw(p,v[step].gather(1,pos)))
        if not show:
            if hidden is not None: assert torch.equal(hidden,x[:,1:]), 'hidden replay RNG mismatch'
            hidden=x[:,1:].clone()
            x[:,0]=token
        assert not (x==mask).any()
        conditions[arm]=record(x)
    return dict(conditions=conditions,trajectory=torch.stack(trajectory).mean(2).cpu().tolist(),
                trace_fields=['H','expH','p_stop','valid_mass','valid_collision_zero_if_no_mass','has_mass'],
                schedule=[s.tolist() for s in schedule],valid_ids=valid)
