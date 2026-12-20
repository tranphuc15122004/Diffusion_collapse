"""Order-only policies. No answer labels or information from other draws."""
from unittest.mock import patch
from contextlib import nullcontext
import torch
from src import rcd_v2_sampler as v2
from . import rollout as base

# The integer is the zero-based denoising step, i.e. t=4 is the fifth forward.
FIXED={'first0':0,'first2':2,'first7':7,'first11':11}
FLOORS={
    'floorFront':lambda t:.05 if t<8 else 0.,
    'floorDelay':lambda t:.05 if t>=4 else 0.,
    'floorBand':lambda t:.05 if 3<=t<12 else 0.,
    'floorRamp':lambda t:.05*min(1.,t/5),
}
DESCRIPTIONS={
    'first7':'Vị trí đầu, t=7',
    'nearStop':'Vị trí đầu khi biên STOP đã cách không quá 6 vị trí',
    'survive4':'Cạnh tranh lexical nhân xác suất không có STOP trước đó, t=4',
    'floorDelay':'Bật sàn RCD-05 từ t=4',
    'stable':'Đầu phân phối lexical ổn định hai bước và còn nhiều lựa chọn',
    'first2':'Vị trí đầu, t=2',
    'burst':'Tín hiệu cạnh tranh tăng mạnh so với bước trước',
    'floorFront':'Sàn RCD-05 chỉ ở t=0…7',
    'first11':'Vị trí đầu, t=11',
    'closePeak':'Sau đỉnh cạnh tranh, có mốc dự phòng t=7',
    'soft4':'Chia xác suất cho nhiều vị trí có khả năng hiển thị, t=4',
    'floorBand':'Sàn RCD-05 chỉ ở t=3…11',
    'first0':'Vị trí đầu, t=0',
    'margin':'Chờ hai token lexical dẫn đầu cùng có xác suất đáng kể',
    'floorRamp':'Tăng dần sàn từ 0 đến RCD-05 trong 5 bước',
    'safe4':'Vị trí đầu t=4 với mức giảm confidence tối đa 0,05',
}
ARMS=tuple(DESCRIPTIONS)
for name in ARMS:
    base.ARMS[name]=(dict(rcd_enable=True,rcd_eta=.05,rcd_floor_mode='squared') if name in FLOORS
                     else dict(rcd_v2_enable=True,rcd_v2_config=v2.RCDv2Config(window_mode='all')))

def soft_solve(**kw):
    """Move along a ray towards a visibility-weighted distribution over leads."""
    active=kw['solve_mask']
    res=base.official_solver(**dict(kw,solve_mask=torch.zeros_like(active)))
    if not active.any() or not kw['g'].any(): return res
    pi,g,a,c,rb,re=[kw[k] for k in ('pi','g','a','c','rbar','rexact')]
    target=g.square()
    target=target/target.sum(1,keepdim=True).clamp_min(1e-30)
    target=torch.where(g.sum(1,keepdim=True)>0,target,pi)
    d=target-pi
    def dot(y,x): return (y*x).sum(-1,keepdim=True)
    def feasible(q):
        return ((dot(q,q.log()-kw['log_pi'])<=.75)&(dot(q,a)>=.95*dot(pi,a)-1e-12)&
            (dot(pi-q,c)<=.15)&(dot(q-pi,rb)<=.01)&(dot(q-pi,re)<=.01))
    lo=torch.zeros_like(pi[:,:1])
    hi=lo+.25
    for _ in range(32):
        mid=(lo+hi)/2
        ok=feasible(pi+mid*d)
        lo,hi=torch.where(ok,mid,lo),torch.where(ok,hi,mid)
    on=active & (dot(lo*d,g).flatten()>=.005)
    q=torch.where(on[:,None],pi+lo*d,pi)
    if not torch.isfinite(q).all() or not feasible(q).all() or (q.sum(-1)-1).abs().max()>1e-8:
        raise ArithmeticError('Infeasible soft lead')
    res.update(q=q,activated=on,kl_vs_p=dot(q,q.log()-kw['log_pi']).flatten())
    return res

def safe_solve(**kw):
    # Scaling c by 3 turns the absolute 0.15 bound in the projection into 0.05.
    res=base.pac_solve(**dict(kw,c=3*kw['c']))
    res['mu_c']=(kw['pi']*kw['c']).sum(-1)
    return res

class Policy(base.Trace):
    def select(self,**kw):
        t=kw['step_idx']
        mask=kw['gen_mask']
        left=mask.long().argmax(-1)
        batch=torch.arange(len(left),device=mask.device)
        p=kw['sample_probs']
        name=self.arm
        def scores(sig,before,score_mode):
            b=torch.zeros_like(sig['c2'])
            if t>=12: return b
            valid=mask & before
            ell=sig['ell'].double()
            d=(ell.square()-sig['c2']).clamp_min(0.)
            mass=ell[batch,left]
            now=d[batch,left]
            if name in ('survive4','soft4'):
                if t!=4: return b
                # A marginal proxy at the current canvas, never the final STOP.
                stay=torch.where(mask,1-sig['e'].double().clamp(0,1),1.)
                visibility=torch.cat((torch.ones_like(stay[:,:1]),stay[:,:-1].cumprod(1)),1)
                return d*visibility*valid
            ok=valid[batch,left]
            if name in FIXED or name=='safe4':
                fire=ok & (t==FIXED.get(name,4))
            elif name=='nearStop':
                distance=before.long().sum(-1)-left
                fire=ok & (distance<=6) & (distance>0) & (mass>=.65) & (t>=1)
            elif name in ('stable','margin'):
                values,idx=(p[batch,left]*kw['role_table'].lex_mask).topk(2,dim=1)
                if name=='stable':
                    fire=ok & False
                    if self.previous is not None:
                        prev,top=self.previous
                        fire=ok & (left==prev) & (idx[:,0]==top) & (now>=.15) & (mass>=.8) & (t>=3)
                    self.previous=(left,idx[:,0])
                else:
                    fire=ok & (values[:,1]>=.12) & (values[:,0]-values[:,1]<=.35) & (mass>=.7) & (t>=2)
            elif name in ('burst','closePeak'):
                fire=ok & False
                if self.previous is None:
                    peak=now
                else:
                    prev,old,peak=self.previous
                    peak=torch.where(left==prev,torch.maximum(peak,now),now)
                    if name=='burst':
                        fire=ok & (left==prev) & (now-old>=.08) & (mass>=.75) & (t>=2)
                    else:
                        fire=ok & (mass>=.65) & (now>=.05) & (((left==prev)&(now<=.85*peak)&(t>=3)) | (t==7))
                self.previous=(left,now,peak)
            else:
                raise ValueError(name)
            b[batch,left]=fire.double()
            return b
        solver={'soft4':soft_solve,'safe4':safe_solve}.get(name,base.pac_solve)
        with patch.object(v2,'compute_score_from_signals',scores),patch.object(v2,'solve_rcd_v2_dual_batch',solver):
            out=base.official_selector(**kw)
        m=out['metrics']
        for i in torch.where(m['activated'])[0].tolist():
            keys=('tv_vs_p','kl_vs_p','lead_slot','mu_c','q_c','mu_rexact','exp_rexact','mu_a','q_a','primal_viol')
            self.events.append(dict(t=t,draw=i,left=int(left[i]),**{k:m[k][i].item() for k in keys}))
        return out

def generate(model,tok,proto,table,item,seed,name):
    original=base.llada.select_rcd_positions_batch
    floor_trace=[]
    def schedule(**kw):
        t=len(floor_trace)
        eta=FLOORS[name](t)
        out=original(**dict(kw,eta=eta,floor_mode='squared' if eta>0 else 'none'))
        metrics=out['metrics']
        floor_trace.append(dict(t=t,eta=eta,binding=metrics['binding'].sum().item(),
                kl=metrics['kl_vs_plam'].mean().item(),tv=metrics['tv_vs_plam'].mean().item(),
                floor_violation=metrics['floor_viol'].max().item()))
        return out
    ctx=patch.object(base.llada,'select_rcd_positions_batch',schedule) if name in FLOORS else nullcontext()
    with patch.object(base,'Trace',Policy),ctx:
        row=base.rollout(model,tok,proto,table,item,seed,name)
    if name in FLOORS:
        if len(floor_trace)!=32: raise ValueError('Expected 32 floor decisions')
        row['floor_trace']=floor_trace
    return row
