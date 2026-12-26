"""With both additions off, the pair policy must equal M3; with them on, check hand-computed quantities."""
import torch, sys
sys.path.insert(0,'.')
from src import rac_sampler as rac
from experiments.reach_dev.pool.m3plus.policy import pair_policy
torch.manual_seed(0); S=[126081,126348]; worst=0
for n in range(200):
    L=64; mask=torch.rand(L)<torch.rand(1); 
    if mask.sum()<3: continue
    tok=torch.where(torch.rand(L)<.6,torch.tensor(126081),torch.tensor(7)); tok[mask]=126336
    e=torch.rand(L)**torch.rand(1).mul(3); c=1-e; w=c*torch.rand(L); mp=torch.rand(L)
    b=rac.compute_boundary_pos(tok,mask,S)
    ref=rac.evaluate_rac_subset_policy(mp,e,c,w,mask,b,2,alpha=3.,gamma=18.,gen_tokens_row=tok,stop_token_ids=S,risk_mode='all',generator=torch.Generator().manual_seed(n))
    idx,i,j,q=pair_policy(mp,e,c,w,mask,b,alpha=3.,gamma=18.,left=0.,floor=0.,gen_tokens_row=tok,stop_token_ids=S)
    k=rac._sample_from_probs(q,torch.Generator().manual_seed(n)); assert torch.equal(torch.stack((idx[i[k]],idx[j[k]])),ref['selected_idx']),n
    kl=(q*(q.log()-rac.compute_pl_pair_log_probs(rac._build_prior_log_weights(mp[idx].double(),'pl15'))[2])).sum().item(); worst=max(worst,abs(kl-ref['policy_kl_vs_q0']))
    # brute-force left risk for one random pair and the floor
    idx,i,j,ql=pair_policy(mp,e,c,w,mask,b,alpha=3.,gamma=18.,left=18.,floor=0.,gen_tokens_row=tok,stop_token_ids=S)
    d=float(rac.compute_committed_inclusive_risk_suffix(tok,mask,e,c,S,b)['d_tot']); I=idx.tolist(); 
    if d>1e-8:
        def lr(a,z):
            f=lambda s,skip:0 if s>=b else sum(float(c[h])*(1/(s-h)-1/(b-h)) for h in I if h<s and h!=skip)
            return (float(e[a])*f(a,None)+(1-float(e[a]))*float(e[z])*f(z,a))/(1e-6+d)
        ks=torch.randint(0,len(i),(4,)).tolist(); r=[float(ql[k].log()-q[k].log())+18*lr(I[i[k]],I[j[k]]) for k in ks]; assert max(r)-min(r)<1e-5,(n,r)
    idx,i,j,qf=pair_policy(mp,e,c,w,mask,b,alpha=3.,gamma=18.,left=0.,floor=.05,gen_tokens_row=tok,stop_token_ids=S)
    assert abs(qf.sum()-1)<1e-9
    if I[0]<b: assert qf[i==0].sum()>=.05*float(c[I[0]])-1e-9
print('parity ok, worst KL difference',worst)
