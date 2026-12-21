"""Unit and mathematical invariant tests for PCD v0.1 (src/pcd_sampler.py)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pcd_sampler import (
    PCDConfig,
    PCDHistoryBuffer,
    PCDTelemetryTracker,
    estimate_conditional_contrast,
    select_pcd_positions_batch,
    select_top2_lex_ids,
    solve_pcd_group_weights,
)
from src.rcd_sampler import build_binary_role_table


def test_pcd_config_validation_and_hash() -> None:
    c1 = PCDConfig()
    c2 = PCDConfig()
    assert c1.config_hash() == c2.config_hash()
    assert c1.effective_eta(0) == 0.0
    assert c1.effective_eta(1) == 0.0
    assert c1.effective_eta(2) == 0.05
    with pytest.raises(ValueError):
        PCDConfig(tau=0.0)
    with pytest.raises(ValueError):
        PCDConfig(eta=1.0)
    with pytest.raises(ValueError):
        PCDConfig(min_history=10, history_len=8)
    with pytest.raises(ValueError):
        PCDConfig(signal_mode="invalid")


def test_history_buffer_contiguous_block_and_isolation() -> None:
    buf = PCDHistoryBuffer(batch_size=2, max_len=8, dtype="float64")
    sp0 = torch.zeros((2, 4, 16), dtype=torch.float64)
    sp0[0, 0, 10] = 0.6
    sp0[0, 0, 11] = 0.4
    sp0[0, 1, 12] = 0.7
    sp0[0, 1, 13] = 0.3
    sp0[1, 0, 10] = 0.9
    sp0[1, 1, 12] = 0.8

    mask0 = torch.tensor([[True, True, True, True], [True, True, True, True]])
    for s in (0, 1, 2, 4):  # gap at step 3!
        buf.push_step(row_idx=0, step_idx=s, block_index=0, boundary_pos=4, mask_row=mask0[0], sample_probs_row=sp0[0])
        buf.push_step(row_idx=1, step_idx=s, block_index=0, boundary_pos=4, mask_row=mask0[1], sample_probs_row=sp0[1])

    win0 = buf.get_consecutive_window(row_idx=0, cur_step_idx=4, cur_block_index=0, left_pos=0, right_pos=1)
    assert [w.step_idx for w in win0] == [4]  # Stops at gap!

    # Block reset clears previous block history
    buf.push_step(row_idx=0, step_idx=5, block_index=1, boundary_pos=4, mask_row=mask0[0], sample_probs_row=sp0[0])
    win_blk = buf.get_consecutive_window(row_idx=0, cur_step_idx=5, cur_block_index=1, left_pos=0, right_pos=1)
    assert [w.step_idx for w in win_blk] == [5]
    assert buf.estimate_memory_bytes() > 0


def test_select_top2_lex_ids_tiebreak_and_role_filter() -> None:
    # 0,1 = STOP; 2 = MASK; 3.. = LEX
    tbl = build_binary_role_table(20, stop_token_ids=[0, 1], mask_token_id=2)
    role_np = tbl.role_ids.numpy()
    ids = np.array([0, 12, 8, 5], dtype=np.int32)
    probs = np.array([0.5, 0.25, 0.25, 0.0], dtype=np.float64)
    res = select_top2_lex_ids(ids, probs, role_np)
    assert res == (8, 12, 0.25, 0.25)  # ascending token ID tie-break, STOP/zero ignored
    assert select_top2_lex_ids(np.array([0, 12], dtype=np.int32), np.array([0.5, 0.5]), role_np) is None


def test_estimator_invariances_and_skip_reasons() -> None:
    cfg = PCDConfig(delta=0.02, history_len=12, min_history=5)
    pa = [0.6, 0.3, 0.6, 0.5, 0.5, 0.5]
    qa = np.array([0.9, 0.1], dtype=np.float64)
    qb = np.array([0.1, 0.9], dtype=np.float64)
    from src.pcd_sampler import HistoryStep
    win = [
        HistoryStep(
            step_idx=s, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
            sparse_probs={
                0: (np.array([10, 11], dtype=np.int32), np.array([p, 1.0 - p], dtype=np.float64)),
                1: (np.array([12, 13], dtype=np.int32), p * qa + (1.0 - p) * qb),
            },
        )
        for s, p in enumerate(pa)
    ]
    e1 = estimate_conditional_contrast(window=win, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.5, p_b=0.5, cfg=cfg)
    e2 = estimate_conditional_contrast(window=win, left_pos=0, right_pos=1, id_a=11, id_b=10, p_a=0.5, p_b=0.5, cfg=cfg)
    assert abs(e1["w"] - e2["w"]) < 1e-12  # label swap invariance

    # Duplicate rows with same time coords keep w invariant
    win_dup = [x for x in win for _ in range(2)]
    e_dup = estimate_conditional_contrast(window=win_dup, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.5, p_b=0.5, cfg=cfg)
    assert abs(e1["w"] - e_dup["w"]) < 1e-12

    # Linear trend -> gamma = 0 -> skipped
    win_lin = [
        HistoryStep(
            step_idx=s, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
            sparse_probs={
                0: (np.array([10, 11], dtype=np.int32), np.array([0.2 + 0.1 * s, 0.8 - 0.1 * s], dtype=np.float64)),
                1: (np.array([12, 13], dtype=np.int32), np.array([0.5, 0.5], dtype=np.float64)),
            },
        )
        for s in range(6)
    ]
    e_lin = estimate_conditional_contrast(window=win_lin, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.5, p_b=0.5, cfg=cfg)
    assert e_lin["w"] == 0.0 and e_lin["skip_reason"] == "gamma_too_small"


def test_edge_cases_and_risk_guards() -> None:
    tbl = build_binary_role_table(20, stop_token_ids=[0, 1], mask_token_id=2)
    gen_tokens = torch.full((2, 5), 2, dtype=torch.long)
    gen_mask = torch.ones((2, 5), dtype=torch.bool)
    max_prob = torch.full((2, 5), 0.5)
    sp = torch.zeros((2, 5, 20))
    sp[:, :, 10] = 0.6
    sp[:, :, 11] = 0.4

    # k=0
    out0 = select_pcd_positions_batch(
        max_prob=max_prob, sample_probs=sp, gen_tokens=gen_tokens, gen_mask=gen_mask,
        role_table=tbl, k_per_row=0, step_idx=2, total_steps=10,
    )
    assert all(len(x) == 0 for x in out0["selected_idx"])

    # k >= M
    out_all = select_pcd_positions_batch(
        max_prob=max_prob, sample_probs=sp, gen_tokens=gen_tokens, gen_mask=gen_mask,
        role_table=tbl, k_per_row=5, step_idx=2, total_steps=10,
    )
    assert all(len(x) == 5 for x in out_all["selected_idx"])

    # Zero-STOP case: d_F == d_C == 0 allows delay!
    sol_zero = solve_pcd_group_weights(
        log_w_c=math.log(0.2), log_w_f=math.log(0.3), log_w_ac=math.log(0.5),
        d_c=0.0, d_f=0.0, d_ac=0.0, ell_l=0.9, eta_t=0.05, beta=4.0, w=0.2, cfg=PCDConfig(),
    )
    assert sol_zero["delay_active"] is True

    # Positive ambiguous risk sign (d_F = d_C + 1e-15) keeps P
    sol_amb = solve_pcd_group_weights(
        log_w_c=math.log(0.2), log_w_f=math.log(0.3), log_w_ac=math.log(0.5),
        d_c=0.2, d_f=0.2 + 1e-15, d_ac=0.0, ell_l=0.9, eta_t=0.05, beta=4.0, w=0.2, cfg=PCDConfig(),
    )
    assert sol_amb["delay_active"] is False and sol_amb["d"] == 0.0


def test_telemetry_tracker_and_npz_roundtrip() -> None:
    tbl = build_binary_role_table(20, stop_token_ids=[0, 1], mask_token_id=2)
    tracker = PCDTelemetryTracker(total_steps=8, role_table=tbl)
    gen_tokens = torch.full((2, 6), 2, dtype=torch.long)
    gen_mask = torch.ones((2, 6), dtype=torch.bool)
    max_prob = torch.full((2, 6), 0.5)
    sp = torch.zeros((2, 6, 20))
    sp[:, :, 10] = 0.5
    sp[:, :, 11] = 0.5
    out = select_pcd_positions_batch(
        max_prob=max_prob, sample_probs=sp, gen_tokens=gen_tokens, gen_mask=gen_mask,
        role_table=tbl, k_per_row=2, step_idx=2, total_steps=8,
    )
    tracker.record_batch(step_idx=2, pcd_out=out, x0=torch.full((2, 6), 10), gen_tokens=gen_tokens, gen_mask=gen_mask)
    s = tracker.summary()
    assert s["telemetry_type"] == "pcd"
    assert "p_E_event_C_trajectory" in s
    assert sum(s["skip_reasons"].values()) == 2
    npz = tracker.export_step_trace_npz_dict()
    assert npz["step_idx"].shape == (2,)


def test_fp32_section71_source_precision_guard() -> None:
    """FP32 rounded history from §7.1 keeps rank_z == 2 and strictly respects Theorem 4 (w <= V_ab)."""
    cfg = PCDConfig(delta=0.02, history_len=8, min_history=5, history_dtype="float64")
    buf = PCDHistoryBuffer(batch_size=1, max_len=8, dtype="float64")
    pa_list = [0.6, 0.3, 0.6, 0.5, 0.5, 0.5]
    qa = np.array([0.9, 0.1], dtype=np.float32)
    qb = np.array([0.1, 0.9], dtype=np.float32)
    mask_row = torch.tensor([True, True])
    for s_idx, p_a in enumerate(pa_list):
        sp = torch.zeros((2, 16), dtype=torch.float32)
        sp[0, 10] = float(p_a)
        sp[0, 11] = float(1.0 - p_a)
        pr_r = torch.from_numpy(p_a * qa + (1.0 - p_a) * qb)
        sp[1, 12] = pr_r[0]
        sp[1, 13] = pr_r[1]
        buf.push_step(row_idx=0, step_idx=s_idx, block_index=0, boundary_pos=2, mask_row=mask_row, sample_probs_row=sp)

    win = buf.get_consecutive_window(row_idx=0, cur_step_idx=5, cur_block_index=0, left_pos=0, right_pos=1)
    est = estimate_conditional_contrast(window=win, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.5, p_b=0.5, cfg=cfg)
    assert est["rank_z"] == 2
    # Conservative R4 Theorem 4 guard bounds w <= min(w_trunc, w_full) <= V_ab = 0.32 whenever 1-ULP FP32 m_centered != 0
    assert 0.05 < est["w"] <= 0.32 + 1e-12
    assert est["w"] <= 0.25 * (math.sqrt(1.28) - 0.2) ** 2 + 1e-4

    # Exact-sum FP32 dyadic history recovers §7.1 (gamma=sqrt(0.06), w~0.21686) cleanly
    buf_ex = PCDHistoryBuffer(batch_size=1, max_len=8, dtype="float64")
    for s_idx, p_a in enumerate([0.625, 0.25, 0.625, 0.5, 0.5, 0.5]):
        sp = torch.zeros((2, 16), dtype=torch.float32)
        sp[0, 10] = float(p_a)
        sp[0, 11] = float(1.0 - p_a)
        sp[1, 12] = float(0.5 + 0.8 * (p_a - 0.5))
        sp[1, 13] = float(0.5 - 0.8 * (p_a - 0.5))
        buf_ex.push_step(row_idx=0, step_idx=s_idx, block_index=0, boundary_pos=2, mask_row=mask_row, sample_probs_row=sp)
    win_ex = buf_ex.get_consecutive_window(row_idx=0, cur_step_idx=5, cur_block_index=0, left_pos=0, right_pos=1)
    est_ex = estimate_conditional_contrast(window=win_ex, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.5, p_b=0.5, cfg=cfg)
    assert est_ex["rank_z"] == 2
    assert est_ex["w"] > 0.2 and est_ex["skip_reason"] == "ok"


def test_1000_random_states_against_bruteforce_oracle() -> None:
    """1,000-state random oracle verification of DP expectations, group solver, and exact KL(Q || C_0)."""
    from itertools import combinations
    from random import Random
    from src.pcd_sampler import _dp_group_table_and_risk, _exact_kl_vs_cp

    rng = Random(202604)
    cfg = PCDConfig(eta=0.05, beta=4.0)
    for _ in range(1000):
        n_m = rng.randint(4, 6)
        k_eff = rng.randint(2, n_m - 1)
        m_arr = np.array([rng.uniform(0.2, 0.95) for _ in range(n_m)], dtype=np.float64)
        e_arr = np.array([rng.uniform(0.0, 0.3) for _ in range(n_m)], dtype=np.float64)
        b_arr = np.array([rng.uniform(0.0, 0.2) for _ in range(n_m)], dtype=np.float64)
        c_arr = 1.0 - e_arr
        tau = rng.choice([0.15, 0.25])
        tau_ref = 0.15
        lam = rng.choice([18.0, 10.0])
        log_om = m_arr / tau - lam * b_arr
        dp_c = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, forced_on=(0, 1), m_vec=m_arr)
        dp_f = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, forced_on=(0,), forced_off=(1,), m_vec=m_arr)
        dp_ac = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, forced_off=(0,), m_vec=m_arr)
        dp_c0 = _dp_group_table_and_risk(log_omega=m_arr / tau_ref, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff)

        sol = solve_pcd_group_weights(
            log_w_c=dp_c["logW"], log_w_f=dp_f["logW"], log_w_ac=dp_ac["logW"],
            d_c=dp_c["d_exp"], d_f=dp_f["d_exp"], d_ac=dp_ac["d_exp"],
            rbar_c=dp_c["rbar_exp"], rbar_f=dp_f["rbar_exp"], rbar_ac=dp_ac["rbar_exp"],
            s_c=dp_c["s_exp"], s_f=dp_f["s_exp"], s_ac=dp_ac["s_exp"],
            ell_l=0.75, eta_t=0.05, beta=4.0, w=rng.uniform(0.0, 0.3), cfg=cfg,
        )

        subs = list(combinations(range(n_m), k_eff))
        lws_p0 = np.array([sum(log_om[i] for i in s) for s in subs], dtype=np.float64)
        lws_c0 = np.array([sum(m_arr[i] / tau_ref for i in s) for s in subs], dtype=np.float64)
        p0_sub = np.exp(lws_p0 - lws_p0.max()); p0_sub /= p0_sub.sum()
        c0_sub = np.exp(lws_c0 - lws_c0.max()); c0_sub /= c0_sub.sum()
        rbar_sub = np.array([sum(b_arr[i] for i in s) for s in subs], dtype=np.float64)
        d_sub = []
        grps = []
        for s in subs:
            sv = 1.0
            dv = 0.0
            for i in s:
                dv += b_arr[i] * sv
                sv *= c_arr[i]
            d_sub.append(dv)
            grps.append("C" if (0 in s and 1 in s) else ("F" if 0 in s else "Ac"))
        d_sub_arr = np.array(d_sub, dtype=np.float64)
        p0_g = {g: float(sum(p0_sub[k] for k, gr in enumerate(grps) if gr == g)) for g in ("C", "F", "Ac")}
        q_sub = np.array([
            (sol[f"prob_{gr}"] * (p0_sub[k] / p0_g[gr])) if p0_g[gr] > 0 else 0.0
            for k, gr in enumerate(grps)
        ], dtype=np.float64)
        bf_exp_d = float(np.sum(q_sub * d_sub_arr))
        bf_exp_rbar = float(np.sum(q_sub * rbar_sub))
        bf_kl_cp = float(np.sum(np.where(q_sub > 0, q_sub * np.log(q_sub / c0_sub), 0.0)))
        dp_kl_cp = _exact_kl_vs_cp(
            kl_vs_p0=sol["kl_vs_p0"], exp_rbar_q=sol["exp_rbar_Q"], exp_s_q=sol["exp_s_Q"],
            log_z_p0=sol["logW_tot"], log_z_cp=dp_c0["logW"], tau=tau, tau_ref=tau_ref, lam=lam,
        )
        assert abs(sol["exp_D_Q"] - bf_exp_d) < 1e-11
        assert abs(sol["exp_rbar_Q"] - bf_exp_rbar) < 1e-11
        assert abs(dp_kl_cp - bf_kl_cp) < 1e-10


def test_wide_simplex_df_gt_dc_and_row_details_modes() -> None:
    """wide_simplex runs even when d_F > d_C, and return_distributions covers 1group/2group/3group."""
    vocab = 16
    tbl = build_binary_role_table(vocab, stop_token_ids=[0, 1], mask_token_id=2)
    sp = torch.zeros((1, 4, vocab), dtype=torch.float64)
    sp[0, 0, 3] = 1.0
    sp[0, 1, 3] = 1.0
    sp[0, 2, 0] = 0.2
    sp[0, 2, 3] = 0.8
    sp[0, 3, 3] = 1.0
    mp = sp.max(dim=-1).values
    cfg_ws = PCDConfig(eta=0.0, beta=4.0, signal_mode="const", const_signal_value=0.25, solver_mode="wide_simplex")
    cfg_nr = PCDConfig(eta=0.0, beta=4.0, signal_mode="const", const_signal_value=0.25, solver_mode="conditional_qz")
    out_nr = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp, gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool), role_table=tbl,
        k_per_row=2, step_idx=3, total_steps=6, config=cfg_nr, return_distributions=True,
    )
    out_ws = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp, gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool), role_table=tbl,
        k_per_row=2, step_idx=3, total_steps=6, config=cfg_ws, return_distributions=True,
    )
    assert out_ws["row_details"][0]["mode"] == "wide_simplex"
    assert out_ws["row_details"][0]["sol"]["delay_active"] is True
    assert out_ws["row_details"][0]["sol"]["prob_C"] < out_nr["row_details"][0]["sol"]["prob_C"] - 0.05
    assert abs(out_ws["row_details"][0]["sol"]["exp_D_Q"] - out_nr["row_details"][0]["sol"]["exp_D_P"]) < 1e-9

    # 2group (R already unmasked, k=1) returns valid row_details
    gen_2g = torch.tensor([[2, 3, 2, 2]], dtype=torch.long)
    mask_2g = torch.tensor([[True, False, True, True]], dtype=torch.bool)
    out_2g = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp, gen_tokens=gen_2g, gen_mask=mask_2g,
        role_table=tbl, k_per_row=1, step_idx=2, total_steps=6, config=PCDConfig(eta=0.05, beta=4.0),
        return_distributions=True,
    )
    assert out_2g["row_details"][0] is not None and out_2g["row_details"][0]["mode"] == "2group"

    # 1group (k == M) returns valid row_details
    out_1g = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp, gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool), role_table=tbl,
        k_per_row=4, step_idx=2, total_steps=6, config=PCDConfig(), return_distributions=True,
    )
    assert out_1g["row_details"][0] is not None and out_1g["row_details"][0]["mode"] == "1group"


def test_p101_p102_p107_counterexamples_and_nan_guards() -> None:
    """Guard against P1-01 false w>0 from rank truncation, P1-02 double subtraction, and P1-07 NaNs."""
    from src.pcd_sampler import HistoryStep

    cfg = PCDConfig(delta=0.02, history_len=8, min_history=5)
    for scale_x, x in (
        (2.0 ** -14, np.array([1.0 / 8.0, -0.25, 1.0 / 8.0, 0.0, 0.0, 0.0], dtype=np.float64)),
        (2.0 ** -20, np.array([1.0 / 16.0, -0.125, 1.0 / 16.0, 0.0, 0.0, 0.0], dtype=np.float64)),
    ):
        v = np.array([0.0, 0.0, 0.0, 1.0 / 32.0, -1.0 / 16.0, 1.0 / 32.0], dtype=np.float64)
        m_ce = 0.75 + scale_x * x
        u_ce = x + v
        for dt_np, eps_val in ((np.float64, float(np.finfo(np.float64).eps)), (np.float32, float(np.finfo(np.float32).eps))):
            win = [
                HistoryStep(
                    step_idx=s, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
                    sparse_probs={
                        0: (np.array([10, 11], dtype=np.int32), np.array([m_ce[s] / 2.0 + u_ce[s], m_ce[s] / 2.0 - u_ce[s]], dtype=dt_np)),
                        1: (np.array([12, 13], dtype=np.int32), np.array([0.5 + 3.0 * x[s] / 8.0, 0.5 - 3.0 * x[s] / 8.0], dtype=dt_np)),
                    },
                    source_eps=eps_val,
                )
                for s in range(6)
            ]
            est = estimate_conditional_contrast(window=win, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.375, p_b=0.375, cfg=cfg)
            assert est["w"] == 0.0
            if dt_np is np.float64:
                assert est["rank_z"] == 3

    # R4 P1-01 counterexample with V_ab > 0: w must stay <= V_ab in both FP32 and FP64
    x_r4 = np.array([1.0 / 8.0, -0.25, 1.0 / 8.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v_r4 = np.array([0.0, 0.0, 0.0, 1.0 / 16.0, -0.125, 1.0 / 16.0], dtype=np.float64)
    m_r4 = 0.75 + (2.0 ** -20) * x_r4
    u_r4 = x_r4 + v_r4
    pa_r4, pb_r4 = 0.375 + 1.0 / 16.0, 0.375 - 1.0 / 16.0
    v_ab_r4 = ((pa_r4 * pb_r4) / (pa_r4 + pb_r4)) * (0.25 ** 2 + 0.25 ** 2)
    for dt_np, eps_val in ((np.float64, float(np.finfo(np.float64).eps)), (np.float32, float(np.finfo(np.float32).eps))):
        win_r4 = [
            HistoryStep(
                step_idx=s, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
                sparse_probs={
                    0: (np.array([10, 11], dtype=np.int32), np.array([m_r4[s] / 2.0 + u_r4[s], m_r4[s] / 2.0 - u_r4[s]], dtype=dt_np)),
                    1: (np.array([12, 13], dtype=np.int32), np.array([0.5 + x_r4[s] / 2.0 + v_r4[s] / 4.0, 0.5 - x_r4[s] / 2.0 - v_r4[s] / 4.0], dtype=dt_np)),
                },
                source_eps=eps_val,
            )
            for s in range(6)
        ]
        est_r4 = estimate_conditional_contrast(window=win_r4, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=pa_r4, p_b=pb_r4, cfg=cfg)
        assert est_r4["w"] <= v_ab_r4 + 1e-12, f"R4 P1-01 violation ({dt_np.__name__}): w={est_r4['w']} > V_ab={v_ab_r4}"
        assert est_r4["rank_initial"] == (3 if dt_np is np.float64 else 2)
        assert est_r4["rank_effective"] == 3
        if dt_np is np.float32:
            assert est_r4["used_full_projection"] is True

    # R5 P1-01 near-collinearity counterexample (sigma_min=5.43e-11 < tol_full, V_ab=0): must return w == 0.0
    b_r5, eps_r5 = 2.0 ** -11, 2.0 ** -34
    v_r5 = np.array([0.0, 0.0, 1.0 / 64.0, -1.0 / 32.0, 1.0 / 64.0, 0.0], dtype=np.float64)
    for dt_np, eps_val in ((np.float64, float(np.finfo(np.float64).eps)), (np.float32, float(np.finfo(np.float32).eps))):
        win_r5 = []
        for j in range(6):
            i_j = 1.0 if j == 0 else 0.0
            mj = 0.25 + j / 8.0 + b_r5 + eps_r5 * i_j
            pbj = (b_r5 + eps_r5) if j == 0 else (b_r5 + 0.125 + v_r5[j])
            win_r5.append(
                HistoryStep(
                    step_idx=j, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
                    sparse_probs={
                        0: (np.array([10, 11], dtype=np.int32), np.array([mj - pbj, pbj], dtype=dt_np)),
                        1: (np.array([12, 13], dtype=np.int32), np.array([0.5 + (15.0 / 128.0) * i_j, 0.5 - (15.0 / 128.0) * i_j], dtype=dt_np)),
                    },
                    source_eps=eps_val,
                )
            )
        est_r5 = estimate_conditional_contrast(window=win_r5, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.35, p_b=0.125, cfg=cfg)
        assert est_r5["w"] == 0.0 and est_r5["skip_reason"] == "numerically_ambiguous_rank"

    # Exact collinear m = alpha * xi + FP32 noise must also stay w == 0.0
    xi_lin = np.arange(6, dtype=np.float64) - 2.5
    win_col = [
        HistoryStep(
            step_idx=s, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
            sparse_probs={
                0: (np.array([10, 11], dtype=np.int32), np.array([0.25 + 0.02 * xi_lin[s], 0.25 + 0.02 * xi_lin[s]], dtype=np.float32)),
                1: (np.array([12, 13], dtype=np.int32), np.array([0.5 + 0.1 * xi_lin[s], 0.5 - 0.1 * xi_lin[s]], dtype=np.float32)),
            },
            source_eps=float(np.finfo(np.float32).eps),
        )
        for s in range(6)
    ]
    est_col = estimate_conditional_contrast(window=win_col, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.3, p_b=0.3, cfg=cfg)
    assert est_col["w"] == 0.0

    # P1-02: 4-tie wide_simplex must not double-subtract prob_C negative
    tbl = build_binary_role_table(16, stop_token_ids=[0, 1], mask_token_id=2)
    sp4 = torch.zeros((1, 4, 16), dtype=torch.float64)
    sp4[0, :, 3] = 0.5
    sp4[0, :, 4] = 0.5
    mp4 = sp4.max(dim=-1).values
    out4 = select_pcd_positions_batch(
        max_prob=mp4, sample_probs=sp4, gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool), role_table=tbl, k_per_row=2,
        step_idx=2, total_steps=6,
        config=PCDConfig(eta=0.0, beta=4.0, signal_mode="const", const_signal_value=0.25, solver_mode="wide_simplex"),
        return_distributions=True,
    )
    s4 = out4["row_details"][0]["sol"]
    assert s4["prob_C"] >= 0.0 and s4["prob_F"] >= 0.0 and s4["z_star"] >= 0.0
    assert abs(s4["prob_C"] - out4["row_details"][0]["wide_simplex"]["prob_C_U"]) < 1e-12

    # P1-07: NaN confidence and NaN sample_probs must trigger nonfinite_flag=True
    mp_nan = mp4.clone()
    mp_nan[0, 0] = float("nan")
    out_nan1 = select_pcd_positions_batch(
        max_prob=mp_nan, sample_probs=sp4, gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool), role_table=tbl, k_per_row=2, step_idx=2, total_steps=6,
    )
    assert out_nan1["metrics"]["nonfinite_flag"][0].item() is True and out_nan1["skip_reasons"][0] == "nonfinite"

    sp_nan = sp4.clone()
    sp_nan[0, 1, 3] = float("nan")
    out_nan2 = select_pcd_positions_batch(
        max_prob=mp4, sample_probs=sp_nan, gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool), role_table=tbl, k_per_row=2, step_idx=2, total_steps=6,
    )
    assert out_nan2["metrics"]["nonfinite_flag"][0].item() is True and out_nan2["skip_reasons"][0] == "nonfinite"
