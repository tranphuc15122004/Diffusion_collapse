"""Synthetic probability experiment. No checkpoint, dataset or accuracy claims."""
import json
import torch
from src.rcd_v2_sampler import compute_rcd_v2_lead_dp, solve_rcd_v2_dual_batch
from .policy import project, remember, score


def study(n, k, arity, persistent):
    # Slot zero has equally likely lexical alternatives. All other slots stop.
    p = torch.zeros(1, n, 2*arity+1, dtype=torch.float64)
    p[:, 1:, -1] = 1
    p[:, 0, :arity] = 1/arity
    prev = p.clone()
    if not persistent:
        prev[:, 0] = p[:, 0].roll(arity, -1)
    lex = torch.arange(p.size(-1)) < 2*arity
    b = score(p, remember(prev, lex))
    a = p[..., :-1].sum(-1)
    g = a * (8*(arity-1)/arity**3)**0.5
    d = compute_rcd_v2_lead_dp(m_rows=p.amax(-1), r_rows=a*0, e_rows=1-a,
                              ell_rows=a, a_rows=a, score_rows=g, k_eff=k, tau=.15, lam=18)
    pi = d['pi']
    stats = {key: d[key+'_lead'] for key in ['a','c','rbar','rexact']}
    def v2(signal):
        out = solve_rcd_v2_dual_batch(log_pi=d['log_pi'], pi=pi, g=signal, **stats)
        if out['uncertified'].item():
            raise ArithmeticError('uncertified v2')
        return out['q'][0, 0].item(), out['V_free'].item()
    old, vf = v2(d['g_lead'])
    b = b[:, :pi.size(1)]
    new = project(pi, b, **stats)[0][0, 0].item()
    return dict(M=n, k=k, arity=arity, persistent=persistent, prior=pi[0, 0].item(),
                v2=old, V_free=vf, score_only=v2(b)[0],
                projection_only=project(pi, d['g_lead'], **stats)[0][0, 0].item(),
                proposed=new)


if __name__ == '__main__':
    torch.set_num_threads(1)
    grid = [study(n, k, arity, persistent) for n in (8, 32, 62, 126) for k in (1, 2)
            for arity in (2, 4, 8, 16, 64) for persistent in (True, False)]
    print(json.dumps(grid, indent=2, allow_nan=False))
