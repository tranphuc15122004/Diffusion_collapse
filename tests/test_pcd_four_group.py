"""Small exact oracles for the fixed-k four-group selector and LFstart2 replay."""
from itertools import combinations
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.replay_lfstart2_pcd import observed_group, step_records, summarize
from src.pcd_sampler import PCDConfig, PCDTelemetryTracker, _delay_branch, select_pcd_positions_batch
from src.rcd_sampler import build_binary_role_table


def select(n=6, *, score=True, mode="four_group", stop_at=None, beta=4.0, eta=0.05):
    cfg = PCDConfig(solver_mode=mode, signal_mode="const", const_signal_value=math.log(2)/4,
                    beta=beta, eta=eta)
    table = build_binary_role_table(8, stop_token_ids=[0, 1], mask_token_id=2)
    sp = torch.zeros((1, n, 8), dtype=torch.float64)
    sp[:, :, 3] = 1.0
    if stop_at is not None:
        sp[0, stop_at, :4] = torch.tensor([0.25, 0.0, 0.0, 0.75])
    rng = torch.Generator().manual_seed(100)
    before = rng.get_state()
    result = select_pcd_positions_batch(
        max_prob=sp.max(dim=-1).values, sample_probs=sp,
        gen_tokens=torch.full((1, n), 2), gen_mask=torch.ones((1, n), dtype=torch.bool),
        role_table=table, k_per_row=2, step_idx=4, total_steps=4+n//2, config=cfg,
        return_distributions=True, generator=rng, score_only=score)
    if score:
        assert torch.equal(before, rng.get_state())
        assert not result["selected_mask"].any()
    else:
        assert result["selected_mask"].sum().item() == 2
    return result, cfg, table, sp


def test_uniform_six_and_trace():
    out, cfg, table, _ = select(score=False)
    sol = out["row_details"][0]["sol"]
    assert sol["p"] == pytest.approx(1/3)
    assert sol["rho"] == pytest.approx(1/5)
    assert sol["rho0"] == pytest.approx(2/5)
    assert sol["z_star"] == pytest.approx(1/9)
    assert sol["z0"] == pytest.approx(1/4)
    assert sol["d0"] == pytest.approx(0.1)
    assert sol["d1"] == pytest.approx(4/135)
    assert sol["tv_delay"] == pytest.approx(0.1 + 4/135)
    tracker = PCDTelemetryTracker(7, table, config=cfg)
    tracker.record_batch(step_idx=4, pcd_out=out, x0=torch.full((1, 6), 3),
                         gen_tokens=torch.full((1, 6), 2), gen_mask=torch.ones((1, 6), dtype=torch.bool))
    trace = tracker.export_step_trace_npz_dict()
    assert trace["d0"][0] == pytest.approx(0.1)
    assert trace["d1"][0] == pytest.approx(trace["d"][0])
    assert not trace["stop_blocked0"][0]


@pytest.mark.parametrize("n", [4, 6, 8])
@pytest.mark.parametrize("stop_at", [None, 1, 2])
def test_four_groups_against_all_pairs(n, stop_at):
    out, cfg, _, sp = select(n, stop_at=stop_at, eta=0.8)
    sol = out["row_details"][0]["sol"]
    pairs = list(combinations(range(n), 2))
    score = sp.max(dim=-1).values[0].numpy()
    b, e = out["r"][0].numpy(), out["e"][0].numpy()
    a = np.array([0 in s for s in pairs])
    r = np.array([1 in s for s in pairs])
    risk = np.array([b[i] + (1-e[i])*b[j] for i, j in pairs])
    rbar = np.array([b[i] + b[j] for i, j in pairs])
    weights = np.exp(np.array([score[i]+score[j] for i, j in pairs])/cfg.tau - cfg.lam*rbar)
    base = weights / weights.sum()
    p = max(base[a].sum(), cfg.eta * out["ell"][0, 0].item())
    floor = np.where(a, p*base/base[a].sum(), (1-p)*base/base[~a].sum())
    q = floor.copy()
    for i in (0, 1):
        src, dst = (a == i) & r, (a == i) & ~r
        costs = [np.average(risk[g], weights=base[g]) for g in (src, dst)]
        if (i == 1 or n >= 6) and (max(costs) == 0 or costs[0]-costs[1] >= cfg.risk_sign_tol):
            q[src] *= 0.5
            q[a == i] *= floor[a == i].sum() / q[a == i].sum()
        assert sol[f"d{i}"] == pytest.approx(floor[src].sum() - q[src].sum())
    for key, group in zip(("prob_C", "prob_F", "prob_01", "prob_00"),
                          (a & r, a & ~r, ~a & r, ~a & ~r)):
        assert sol[key] == pytest.approx(q[group].sum())
    assert sol["exp_D_Q"] == pytest.approx(q @ risk)
    assert sol["exp_D_Q"] <= sol["exp_D_P"] + 1e-12
    assert sol["exp_rbar_Q"] == pytest.approx(q @ rbar)
    assert sol["tv_delay"] == pytest.approx(0.5*np.abs(q-floor).sum())
    assert sol["kl_vs_p0"] == pytest.approx(q @ np.log(q/base))


@pytest.mark.parametrize("n,beta", [(4, 4), (6, 0)])
def test_locked_zero_branch_reproduces_partner(n, beta):
    new = select(n, score=False, beta=beta)[0]
    old = select(n, score=False, mode="conditional_qz", beta=beta)[0]
    assert torch.equal(new["selected_mask"], old["selected_mask"])
    assert new["metrics"]["d0"].item() == 0
    for key in ("p", "d", "tv_delay", "exp_D_Q", "kl_vs_p0"):
        assert torch.equal(new["metrics"][key], old["metrics"][key])
    if n == 4:
        assert new["row_details"][0]["sol"]["reason0"] == "insufficient_slack"


def test_independent_guards_and_positive_ties():
    cfg = PCDConfig(solver_mode="four_group")
    def solve(src, dst):
        return _delay_branch(mass=0.5, log_src=0.0, log_dst=0.0, risk_src=src,
                             risk_dst=dst, theta=1.0, cfg=cfg)
    assert solve(0.2, 0.2)["reason"] == "risk_sign_ambiguous"
    assert solve(0.1, 0.3)["reason"] == "risk_guard_blocked"
    assert solve(0.0, 0.0)["d"] > 0
    assert solve(0.3, 0.1)["d"] > 0
    # L can STOP with probability one, so 11 and 10 have equal nonzero risk
    # while 01 has higher risk than 00. Exercise the two decisions separately.
    from src.pcd_sampler import _extend_four_group, solve_pcd_group_weights
    base = solve_pcd_group_weights(log_w_c=0, log_w_f=0, log_w_ac=math.log(2),
        d_c=0.2, d_f=0.2, d_ac=0.1, ell_l=0, eta_t=0, beta=4, w=0.2, cfg=cfg)
    dp = dict(logW=0.0, rbar_exp=0.0, s_exp=0.0)
    sol = _extend_four_group(base, dict(dp, d_exp=0.2), dict(dp, d_exp=0.0), slack=True, cfg=cfg)
    assert sol["ambiguous1"] and sol["d1"] == 0 and sol["d0"] > 0
    assert sol["delay_active"] and sol["delay_reason"] == "ok"


def test_replay_group_and_guard_denominator():
    order = [7, 5, 5, 6, 6, 7]
    assert observed_group(order, 0, 1, 4) == "01"
    assert observed_group(order, 0, -1, 4) is None
    out, cfg, _, _ = select()
    cell = dict(id="toy", seed=101, order=[order], groups=[0], ids=[[3]*6])
    row, = step_records(out, cell, 4, cfg)
    assert row["hit"] and row["switch_prob"] == pytest.approx(0.375)
    blocked = dict(row, stop_blocked0=True, d0=0.0)
    zero = dict(row, w=0.0, attempt0=False, proposed_d0=0.0, d0=0.0)
    summary = summarize([row, blocked, zero], 101, 0, "observed_sources")
    assert summary["n"] == 3 and summary["attempts"] == 2
    assert summary["stop_block_rate"] == pytest.approx(0.5)
    assert summarize([zero], 101, 0, "histories")["stop_block_rate"] is None


def test_forced_replay_sees_stop_only_after_commit(monkeypatch):
    from types import SimpleNamespace
    from scripts import replay_lfstart2_pcd as replay

    for key, value in dict(DRAWS=1, LENGTH=6, STEPS=3, MASK=2, STOPS={0, 1}).items():
        monkeypatch.setattr(replay, key, value)
    monkeypatch.setattr(replay, "format_prompt", lambda *args, **kwargs: "prompt")
    seen = []

    class Model:
        device = torch.device("cpu")
        config = SimpleNamespace(vocab_size=8)

        def __call__(self, x, **kwargs):
            seen.append(x[0, 1:].tolist())
            return SimpleNamespace(logits=torch.zeros((1, 7, 8)))

    def tokenize(prompts, **kwargs):
        return dict(input_ids=torch.tensor([[7]]), attention_mask=torch.tensor([[1]]))

    # R is STOP at t=0. L remains masked until the final step.
    cell = dict(seed=101, id="toy", groups=[None], order=[[3, 1, 2, 1, 3, 2]],
                ids=[[4, 0, 3, 5, 6, 7]], lf_trace=[[0]*6 for _ in range(3)])
    table = build_binary_role_table(8, stop_token_ids=[0, 1], mask_token_id=2)
    cfg = PCDConfig(solver_mode="four_group")
    rows, checks = replay.replay_cell(Model(), tokenize, {}, table, cfg, cell, {})
    assert seen == [[2]*6, [2, 0, 2, 5, 2, 2], [2, 0, 3, 5, 2, 7]]
    assert [x["B"] for x in rows] == [6, 1, 1]
    assert rows[0]["group"] == "01" and rows[0]["R_is_stop"]
    assert rows[1]["group"] is None
    assert len(checks) == 3


def test_wait_score_frozen_race():
    from src.pcd_wait import left_first_score
    kw = dict(p=.25, rho1=.2, rho0=.4, ell_l=.8, e_r=.75)
    # Two trials after 00, followed by a forced commitment.
    exact = .5 * .8 * .25 * .8 * (1 + .75*.6)
    assert left_first_score(**kw, masks=8, non_stop=False) == pytest.approx(exact)
    assert left_first_score(**kw, masks=8, non_stop=True) == pytest.approx(exact*.25)
    assert left_first_score(**kw, masks=4, non_stop=False) == 0
    assert left_first_score(**dict(kw,p=0,rho0=0),masks=8,non_stop=False)==0


def test_paired_reference_and_wait_projection():
    standard = select(mode="conditional_qz",score=False)[0]["row_details"][0]["sol"]
    ref = select(mode="paired_partner")[0]["row_details"][0]["sol"]
    for name in ("p","z_star","d","exp_D_Q","kl_vs_p0","tv_delay"):
        assert ref[name] == standard[name]
    assert ref["d0"] == 0
    wait = select(mode="paired_all")[0]
    assert wait["metrics"]["w0"].item() == pytest.approx(.5 * (1/3) * .8)
    assert wait["metrics"]["d0"].item() > 0
    assert wait["metrics"]["d1"].item() == pytest.approx(standard["d"])
    assert select(mode="paired_all",beta=0)[0]["metrics"]["tv_delay"].item() == 0


def test_paired_tape_independence_and_coupling():
    table=build_binary_role_table(8,stop_token_ids=[0,1],mask_token_id=2)
    def sample(mode, stop):
        batch=128
        sp=torch.zeros((batch,6,8))
        sp[:,:,3]=1.
        tokens=torch.full((batch,6),2)
        if stop:
            tokens[0,0]=0
        cfg=PCDConfig(solver_mode=mode,signal_mode="const",const_signal_value=.25)
        g=torch.Generator().manual_seed(301)
        result=select_pcd_positions_batch(max_prob=sp.max(-1).values,sample_probs=sp,
            gen_tokens=tokens,gen_mask=tokens.eq(2),role_table=table,k_per_row=2,step_idx=4,
            total_steps=7,config=cfg,generator=g)
        tracker=PCDTelemetryTracker(7,table,config=cfg)
        tracker.record_batch(step_idx=4,pcd_out=result,x0=sp.argmax(-1),gen_tokens=tokens,gen_mask=tokens.eq(2))
        trace=tracker.export_step_trace_npz_dict()
        assert trace["w0"].shape==(batch,) and trace["moved0"].dtype==np.bool_
        return result["selected_mask"], result["metrics"], g.get_state()
    ref,rm,rg=sample("paired_partner",False)
    new,m,g=sample("paired_all",False)
    other,_,og=sample("paired_all",True)
    assert torch.equal(g,rg) and torch.equal(g,og)
    assert torch.equal(other[1:],new[1:])
    assert torch.equal(m["moved1"],rm["moved1"])
    assert m["moved0"].any() and not rm["moved0"].any()
    assert torch.equal((ref!=new).any(1),m["moved0"])
    assert torch.equal(ref[:,0],new[:,0])
    assert not new[m["moved0"],:2].any()
    assert ref[m["moved0"],1].all()
