"""Run with the four-group tests as a CPU preflight on Modal."""
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src import pcd_completion as cc
from src.pcd_sampler import PCDConfig, PCDHistoryBuffer, PCDTelemetryTracker, select_pcd_positions_batch
from src.pcd_wait import left_first_score
from src.rcd_sampler import ROLE_STOP, ROLE_LEX, build_binary_role_table


def sparse(*values):
    p = np.asarray(values, dtype=np.float64)
    return np.flatnonzero(p), p[p > 0]


def test_token_collision_is_conditional_and_not_a_count_of_rows():
    roles = np.array([ROLE_STOP, ROLE_LEX, ROLE_LEX])
    v = sparse(.5, .25, .25)
    assert cc.novelty(v, roles, lexical=True) == pytest.approx(1 / 128)
    assert cc.novelty(v, roles, lexical=False, k=2) == pytest.approx(.5)
    assert cc.novelty(sparse(1, 0, 0), roles, lexical=True) == 0
    assert cc.novelty(sparse(0, 0, 1), roles, lexical=False) == 0


@pytest.mark.parametrize("masks", [4, 6, 8, 10])
def test_race_against_enumeration(masks):
    p, r0, r1 = .3, .2, .4
    # All paths to a successful L first at i and the next R at j.
    a, b, r = p * (1-r1), (1-p)*(1-r0), p*r1 + (1-p)*r0
    end = masks // 2 - 1
    paths = [(j, b**(i-1) * a * (1-r)**(j-i-1) * (r if j < end else 1.))
             for i in range(1, end) for j in range(i+1, end+1)]
    g, risk, h = cc.race_loss(p=p, rho0=r0, rho1=r1, masks=masks, open_r=.8,
                               drift_r=.08, open_tail=.25, drift_tail=.1)
    assert g == pytest.approx(sum(w for j,w in paths))
    assert g == pytest.approx(2 * left_first_score(p=p, rho0=r0, rho1=r1, masks=masks,
                                                    ell_l=1., e_r=0., non_stop=False))
    assert g*h == pytest.approx(sum(j*w for j,w in paths))
    assert g*risk == pytest.approx(sum(w*min(1, (.08*j + min(.25, .1*j))/.8) for j,w in paths))


def test_tail_loss_and_ablation_limits():
    roles = np.array([ROLE_STOP, ROLE_LEX, ROLE_LEX])
    a = SimpleNamespace(sparse_probs={1:sparse(0,1,0),2:sparse(0,0,1)})
    b = SimpleNamespace(sparse_probs={1:sparse(0,1,0),2:sparse(.25,0,.75)})
    kw = dict(p=.5, rho0=.25, rho1=0., masks=6)
    score, m = cc.completion_score("paired_safe", [a,b], 1, roles, .5, .25, **kw)
    assert m["drift_r"] == 0 and m["drift_tail"] == .25
    assert score == pytest.approx(.125)
    assert cc.completion_score("paired_safe", [b], 1, roles, .5, .25, **kw)[0] == .25
    for n, c, risk in product([0.,.25,.75,1.], repeat=3):
        f = {mode:cc.control(mode,n,c,risk)[0] for mode in cc.MODES}
        assert 0 <= f["paired_bound"] <= f["paired_joint"] <= min(f["paired_collision"], f["paired_safe"]) <= 1
    assert cc.adaptive_eta(0., 1.) == 0.
    assert cc.adaptive_eta(.05, .5) == pytest.approx(.05)


@pytest.mark.parametrize("mode", cc.MODES)
def test_sampler_trace_and_row_independence(mode):
    table = build_binary_role_table(10,stop_token_ids=[0,1],mask_token_id=2)
    def sample(change):
        cfg = PCDConfig(solver_mode=mode, signal_mode="const", const_signal_value=.2)
        gen = torch.Generator().manual_seed(181)
        probs = torch.zeros((2,8,10), dtype=torch.float64)
        probs[:,:,3] = 1.
        probs[:,0,3:8] = .2
        tokens = torch.full((2,8), 2)
        if change:
            tokens[0,0] = 0
        state = PCDHistoryBuffer(2)
        out = select_pcd_positions_batch(max_prob=probs.max(-1).values,sample_probs=probs,
            gen_tokens=tokens,gen_mask=tokens.eq(2),role_table=table,k_per_row=2,step_idx=2,
            total_steps=6,history_buffer=state,config=cfg,generator=gen)
        tracker = PCDTelemetryTracker(6,table,config=cfg)
        tracker.record_batch(step_idx=2,pcd_out=out,x0=probs.argmax(-1),
                             gen_tokens=tokens,gen_mask=tokens.eq(2))
        return out["selected_mask"],tracker.export_step_trace_npz_dict(),gen.get_state()
    s,t,g = sample(False)
    s2,t2,g2 = sample(True)
    assert torch.equal(s[1],s2[1]) and torch.equal(g,g2)
    assert s.sum(1).tolist() == [2,2]
    for key in cc.FIELDS:
        assert np.isfinite(t[key]).all() and t[key][1] == t2[key][1]
    assert t["novel_l"][1] == pytest.approx(.8**7)
    assert t["repeat_r"][1] == 1.
    assert t["matched_history"][1] == 1.
    assert t["w0"][1] > 0
    assert t["theta0"][1] == pytest.approx(4*t["gain0"][1]*t["w0"][1])
    assert np.allclose(t["d0"]+t["d1"],t["tv_delay"])
    assert np.all(t["exp_D_Q"]<=t["exp_D_P"]+1e-6)
