"""Compare local timing, before/after commitment and visibility on a shared RCD prior."""
from unittest.mock import patch
from src import rcd_sampler as rcd
from . import rollout as base
from . import sweep_policy as old
from . import timed

SCHEDULES = {
    'first3':'First targeting the leftmost available position at t=3.',
    'first5':'First targeting the leftmost available position at t=5.',
    'delay3':'Turn on the squared lexical floor at t=3.',
    'delay5':'Turn on the squared lexical floor at t=5.',
    'until0':'From t=4 apply the floor only while absolute position zero is masked.',
    'after0':'From t=4 apply the floor only after position zero is committed.',
    'leftFloor':'From t=4 constrain only the leftmost remaining position before STOP.',
    'visibleFloor':'From t=4 weight the floor by the estimated chance of no earlier STOP.',
}
for name,step in [('first3',3),('first5',5)]:
    old.FIXED[name]=step
    base.ARMS[name]=dict(base.ARMS['first7'])
for name in SCHEDULES:
    if name not in old.FIXED:
        base.ARMS[name]=dict(base.ARMS['rcd05'])

def sample(model,tok,proto,table,item,seed,name):
    args=(model,tok,proto,table,item,seed,name)
    if name in old.FIXED or name in old.ARMS:
        return old.generate(*args)
    if name in timed.ARMS:
        with patch.object(base,'Trace',timed.Timing):
            return base.rollout(*args)
    if name not in SCHEDULES:
        return base.rollout(*args)
    orig=rcd._solve_uniform_k_batch
    trace=[]
    def solve(**kw):
        t=len(trace)
        a=kw['a_rows']
        pos=kw['mask_pos']
        enabled=(t>=dict(delay3=3,delay5=5).get(name,4))
        if name=='until0':
            a=a*(pos[:,:1]==0)
        elif name=='after0':
            a=a*(pos[:,:1]!=0)
        elif name=='leftFloor':
            a=a*(pos==pos[:,:1])
        elif name=='visibleFloor':
            # Only masked predecessors can introduce a new STOP before an eligible lead.
            stay=(1-kw['e_rows'].double()).clamp(0,1)
            a=a.clone()
            a[:,1:]*=stay[:,:-1].cumprod(1)
        result=orig(**dict(kw,a_rows=a,eta=.05 if enabled else 0.,floor_mode='squared' if enabled else 'none'))
        if not result['converged'].all() or result['floor_viol'].max()>1e-6:
            raise ArithmeticError('Unmet floor')
        trace.append(dict(t=t,binding=result['binding'].sum().item(),kl=result['kl_vs_plam'].mean().item(),
            tv=result['tv_vs_plam'].mean().item(),floor_violation=result['floor_viol'].max().item(),
            slot0_masked=int((pos[:,0]==0).sum())))
        return result
    with patch.object(rcd,'_solve_uniform_k_batch',solve):
        row=base.rollout(*args)
    if len(trace)!=32:
        raise RuntimeError('Expected one grouped decision per step')
    row['floor_trace']=trace
    return row
