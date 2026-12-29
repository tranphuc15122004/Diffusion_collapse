"""Paired, independent calls on the same worker. No cross-arm reuse in timed calls."""
import time
import torch
from experiments.reach_dev.pool.next import method as M, write as W
from experiments.reach_dev.pool.qampari.plan import ASK
from . import search
from .plan import X16,arms,SEEDS,hashed

def tick(kit):
    if str(kit.model.device).startswith('cuda'): torch.cuda.synchronize()
    return time.perf_counter()

def generate(kit,level,r):
    data={'A':'dev50','Q':'dev50','open':'inftest'}.get(level,level)
    item=dict(id=r['id'],split='dev')
    if 'query' in r: item.update(dataset='infinity_chat',query=r['query'])
    else: item.update(dataset='coverageqa',question=r['question']+(' '+ASK if level in ('A','Q') else ''))
    seeds=SEEDS[level]
    results={}
    def scout(seed,used=0):
        return W.draft(kit,item,seed,data,None,used)['texts']
    # Avoid a systematic first-call advantage. Other seeds share only their own deterministic table.
    order=sorted(arms(level),key=lambda a:hashed(r['id']+'|'+a))
    for arm in order:
        cost=dict(calls=0,rows=0,tokens=0)
        def count(_,args,kw):
            x=args[0] if args else kw['input_ids']
            cost['calls']+=1
            cost['rows']+=len(x)
            cost['tokens']+=x.numel()
        hook=kit.model.register_forward_pre_hook(count,with_kwargs=True)
        try:
            start=tick(kit)
            t=None; used=0
            if arm=='scout':
                detail={'route':'scout'}
            elif arm in ('x16','light','fast'):
                t,used=M.table(kit,item,data,{'x16':X16,'light':M.LIGHT,'fast':M.FAST}[arm])
                if t is None: detail=dict(route='sparse' if used else 'open',extra=used)
                else: detail=dict(route='tree',pool=t.note['said'],kept=t.note['said'],q=t.note['q'],rows=t.rows)
            else:
                t,detail=search.make(kit,item,data,arm)
            def draw(seed):
                return W.straight(kit,item,seed,t)['texts'] if t is not None else scout(seed,used)
            first=draw(seeds[0])
            elapsed=tick(kit)-start
        finally:
            hook.remove()
        drafts={str(seeds[0]):first}
        if arm=='scout' or t is not None or used:
            for seed in seeds[1:]: drafts[str(seed)]=draw(seed)
        results[arm]=dict(detail,drafts=drafts,seconds=elapsed,cost=cost)
    for arm,res in results.items():
        # Only a deterministic fallback to exactly the same decoder can share later seeds.
        if len(res['drafts'])==len(seeds):continue
        base=results['scout']['drafts']
        same=res['drafts'][str(seeds[0])]==base[str(seeds[0])]
        res['shared_fallback']=same
        for s in seeds[1:]: res['drafts'][str(s)]=base[str(s)] if same else scout(s)
    return dict(results=results,execution=order,timing_seed=seeds[0])
