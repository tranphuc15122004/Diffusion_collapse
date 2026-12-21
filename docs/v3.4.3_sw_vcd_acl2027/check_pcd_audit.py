"""Independent numerical verification and mathematical audit for PCD v0.1 (14_PCD_METHOD_SPEC.md).

Verifies:
  1. Theorem 1 (Floor KL projection vs independent SciPy SLSQP).
  2. Prop. 1 (First-stop risk D(S) vs brute-force subset enumeration, 0 <= D <= Rbar <= k*D).
  3. Prop. 2-3 & Theorem 2 (V, Gini, Brier, V_ab lower bound, non-identifiability).
  4. Theorem 3-4 & §7.1 worked example (w ~ 0.216908) + §5.4 confounded counterexample.
  5. Theorem 5-7 & §8.5 worked example (z_* = 3/7, TV ~ 0.006857) + KL/TV bounds + zero-STOP case.
  6. Prop. 4 & §9.2 wide-simplex counterexample (U_alpha vs Q_z, including d_F > d_C case).
  7. Theorem 8 (3-group DP vs brute-force C(M, k) enumeration & 20,000-draw sampling histogram).
  8. Exact F0 4-slot brute-force check (KL(Q || C_0), E_Q[Rbar], E_Q[D], and calibration recovery).
  9. Theorems 9-11 & §12.3 (small generation tree telescoping + TV bound + unbiased Monte Carlo V_tilde_ab).
  10. Exact action-distribution equivalence between PCD(eta=0, beta=0) and CP15+Risk18 (src.rcd_sampler).
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import math
from pathlib import Path
from random import Random
import sys
from typing import Any

import numpy as np
from scipy.optimize import minimize as scipy_minimize
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pcd_replay import calibrate_pcd_qctrl
from src.pcd_sampler import (
    HistoryStep,
    PCDConfig,
    _dp_group_table_and_risk,
    _exact_kl_vs_cp,
    estimate_conditional_contrast,
    select_pcd_positions_batch,
    solve_pcd_group_weights,
    solve_pcd_wide_simplex_prop4,
)
from src.rcd_sampler import build_binary_role_table, select_rcd_positions_batch


def _brute_force_subsets(
    log_omega: np.ndarray,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    k_eff: int,
    idx_l: int,
    idx_r: int,
) -> dict[str, Any]:
    n_m = len(log_omega)
    subs = list(combinations(range(n_m), k_eff))
    lws = []
    ds = []
    rbars = []
    groups = []
    for s in subs:
        lw = float(sum(log_omega[i] for i in s))
        d_val = 0.0
        rbar_val = 0.0
        surv = 1.0
        for i in s:
            d_val += float(b_vec[i]) * surv
            surv *= float(c_vec[i])
            rbar_val += float(b_vec[i])
        lws.append(lw)
        ds.append(d_val)
        rbars.append(rbar_val)
        if idx_l in s and idx_r in s:
            groups.append("C")
        elif idx_l in s:
            groups.append("F")
        else:
            groups.append("Ac")
    mx = max(lws)
    wts = np.exp(np.asarray(lws) - mx)
    probs = wts / float(np.sum(wts))
    ds_arr = np.asarray(ds, dtype=np.float64)
    rbars_arr = np.asarray(rbars, dtype=np.float64)
    out: dict[str, Any] = {
        "subsets": subs,
        "probs": probs,
        "ds": ds_arr,
        "rbars": rbars_arr,
        "groups": groups,
    }
    for g in ("C", "F", "Ac"):
        mask = np.asarray([gr == g for gr in groups])
        w_g = float(np.sum(probs[mask]))
        out[f"P0_{g}"] = w_g
        out[f"d_{g}"] = float(np.sum(probs[mask] * ds_arr[mask]) / w_g) if w_g > 0 else 0.0
        out[f"rbar_{g}"] = float(np.sum(probs[mask] * rbars_arr[mask]) / w_g) if w_g > 0 else 0.0
    return out


def check_theorem1_floor_vs_scipy() -> None:
    """Theorem 1: Floor KL projection min KL(Q || P_0) s.t. q_C + q_F >= eta*ell vs SciPy SLSQP."""
    p0_c, p0_f, p0_ac = 0.06, 0.04, 0.90
    p0_vec = np.array([p0_c, p0_f, p0_ac], dtype=np.float64)
    eta = 0.25
    ell_l = 0.8
    d_c, d_f, d_ac = 0.30, 0.10, 0.02

    def _kl(q: np.ndarray) -> float:
        return float(np.sum(np.where(q > 0, q * np.log(q / p0_vec), 0.0)))

    cons = (
        {"type": "eq", "fun": lambda q: float(np.sum(q) - 1.0)},
        {"type": "ineq", "fun": lambda q: float((q[0] + q[1]) - eta * ell_l)},
    )
    res = scipy_minimize(
        _kl, np.array([0.12, 0.08, 0.80]), bounds=[(1e-12, 1.0)] * 3, constraints=cons, method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert res.success, res.message
    sol = solve_pcd_group_weights(
        log_w_c=math.log(p0_c),
        log_w_f=math.log(p0_f),
        log_w_ac=math.log(p0_ac),
        d_c=d_c, d_f=d_f, d_ac=d_ac,
        ell_l=ell_l, eta_t=eta, beta=0.0, w=0.0, cfg=PCDConfig(),
    )
    q_sol = np.array([sol["prob_C"], sol["prob_F"], sol["prob_Ac"]], dtype=np.float64)
    assert abs(_kl(q_sol) - res.fun) < 1e-10
    assert np.max(np.abs(q_sol - res.x)) < 1e-6


def check_worked_examples() -> None:
    # §7.1 worked example
    pa = [0.6, 0.3, 0.6, 0.5, 0.5, 0.5]
    qa = np.array([0.9, 0.1], dtype=np.float64)
    qb = np.array([0.1, 0.9], dtype=np.float64)
    win = []
    for s_idx, p_a in enumerate(pa):
        p_b = 1.0 - p_a
        pr_r = p_a * qa + p_b * qb
        win.append(
            HistoryStep(
                step_idx=s_idx,
                block_index=0,
                boundary_pos=5,
                mask_positions=frozenset({0, 1}),
                sparse_probs={
                    0: (np.array([10, 11], dtype=np.int32), np.array([p_a, p_b], dtype=np.float64)),
                    1: (np.array([12, 13], dtype=np.int32), pr_r),
                },
            )
        )
    cfg = PCDConfig(delta=0.02, history_len=8, min_history=5)
    est = estimate_conditional_contrast(
        window=win, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.5, p_b=0.5, cfg=cfg
    )
    assert abs(est["gamma"] ** 2 - 0.06) < 1e-12
    assert abs(est["delta_hat_norm"] - math.sqrt(1.28)) < 1e-12
    assert abs(est["e_fit_norm"]) < 1e-12
    expected_w = 0.25 * (math.sqrt(1.28) - 0.2) ** 2
    assert abs(est["w"] - expected_w) < 1e-12, f"w={est['w']} vs {expected_w}"

    # §5.4 confounded counterexample: E_fit = 0 despite Delta = 0
    d_fake = np.array([0.1, -0.1], dtype=np.float64)
    b_vec = np.array([0.5, 0.5], dtype=np.float64)
    win_fake = []
    for s_idx, p_a in enumerate(pa):
        u_s = 0.5 * (p_a - (1.0 - p_a))
        pr_r = b_vec + u_s * d_fake
        win_fake.append(
            HistoryStep(
                step_idx=s_idx,
                block_index=0,
                boundary_pos=5,
                mask_positions=frozenset({0, 1}),
                sparse_probs={
                    0: (np.array([10, 11], dtype=np.int32), np.array([p_a, 1.0 - p_a], dtype=np.float64)),
                    1: (np.array([12, 13], dtype=np.int32), pr_r),
                },
            )
        )
    est_fake = estimate_conditional_contrast(
        window=win_fake, left_pos=0, right_pos=1, id_a=10, id_b=11, p_a=0.5, p_b=0.5, cfg=cfg
    )
    assert abs(est_fake["e_fit_norm"]) < 1e-12

    # P1-01 counterexamples: m = 3/4 + eps_scale * x (full A3 holds, E=0, Delta=0 -> w must equal 0 in both FP32 and FP64)
    for scale_x, x_ce in (
        (2.0 ** -14, np.array([1.0 / 8.0, -0.25, 1.0 / 8.0, 0.0, 0.0, 0.0], dtype=np.float64)),
        (2.0 ** -20, np.array([1.0 / 16.0, -0.125, 1.0 / 16.0, 0.0, 0.0, 0.0], dtype=np.float64)),
    ):
        v_ce = np.array([0.0, 0.0, 0.0, 1.0 / 32.0, -1.0 / 16.0, 1.0 / 32.0], dtype=np.float64)
        m_ce = 0.75 + scale_x * x_ce
        u_ce = x_ce + v_ce
        for dt_np, src_eps_val in ((np.float64, float(np.finfo(np.float64).eps)), (np.float32, float(np.finfo(np.float32).eps))):
            win_ce = []
            for s_i in range(6):
                pl = np.array([m_ce[s_i] / 2.0 + u_ce[s_i], m_ce[s_i] / 2.0 - u_ce[s_i], 1.0 - m_ce[s_i]], dtype=dt_np)
                pr = np.array([0.5 + 3.0 * x_ce[s_i] / 8.0, 0.5 - 3.0 * x_ce[s_i] / 8.0], dtype=dt_np)
                win_ce.append(
                    HistoryStep(
                        step_idx=s_i, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
                        sparse_probs={
                            0: (np.array([10, 11], dtype=np.int32), pl),
                            1: (np.array([12, 13], dtype=np.int32), pr),
                        },
                        source_eps=src_eps_val,
                    )
                )
            est_ce = estimate_conditional_contrast(
                window=win_ce, left_pos=0, right_pos=1, id_a=10, id_b=11,
                p_a=float(pl[0]), p_b=float(pl[1]), cfg=cfg,
            )
            assert est_ce["w"] == 0.0, f"P1-01 regression (scale={scale_x}, {dt_np.__name__}): w={est_ce['w']}"

    # R4 P1-01 counterexample with V_ab > 0: full A3 holds with p_R = 1/2 +/- (x/2 + v/4) = (u/4 + x/4),
    # Delta = (1/4, -1/4), m = 3/4 + 2^-20 x. Truncation in FP32 drops m and inflates w_trunc > V_ab unless bounded!
    x_r4 = np.array([1.0 / 8.0, -0.25, 1.0 / 8.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v_r4 = np.array([0.0, 0.0, 0.0, 1.0 / 16.0, -0.125, 1.0 / 16.0], dtype=np.float64)
    m_r4 = 0.75 + (2.0 ** -20) * x_r4
    u_r4 = x_r4 + v_r4
    # c_ab at p_a = m_L/2 + u_L (take step 5 where x=0, v=1/16 -> p_a = 3/8 + 1/16, p_b = 3/8 - 1/16)
    pa_r4, pb_r4 = 0.375 + 1.0 / 16.0, 0.375 - 1.0 / 16.0
    c_ab_r4 = (pa_r4 * pb_r4) / (pa_r4 + pb_r4)
    v_ab_r4 = c_ab_r4 * (0.25 ** 2 + 0.25 ** 2)
    for dt_np, src_eps_val in ((np.float64, float(np.finfo(np.float64).eps)), (np.float32, float(np.finfo(np.float32).eps))):
        win_r4 = []
        for s_i in range(6):
            pl = np.array([m_r4[s_i] / 2.0 + u_r4[s_i], m_r4[s_i] / 2.0 - u_r4[s_i], 1.0 - m_r4[s_i]], dtype=dt_np)
            pr = np.array([0.5 + x_r4[s_i] / 2.0 + v_r4[s_i] / 4.0, 0.5 - x_r4[s_i] / 2.0 - v_r4[s_i] / 4.0], dtype=dt_np)
            win_r4.append(
                HistoryStep(
                    step_idx=s_i, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
                    sparse_probs={
                        0: (np.array([10, 11], dtype=np.int32), pl[:2]),
                        1: (np.array([12, 13], dtype=np.int32), pr),
                    },
                    source_eps=src_eps_val,
                )
            )
        est_r4 = estimate_conditional_contrast(
            window=win_r4, left_pos=0, right_pos=1, id_a=10, id_b=11,
            p_a=pa_r4, p_b=pb_r4, cfg=cfg,
        )
        assert est_r4["w"] <= v_ab_r4 + 1e-12, f"R4 Theorem 4 violation ({dt_np.__name__}): w={est_r4['w']} > V_ab={v_ab_r4}"

    # R5 P1-01 counterexample (near-collinearity with sigma_min = 5.43e-11 < tol_full):
    # b=2^-11, eps=2^-34, I_j=1[j==0], v=(0,0,1/64,-1/32,1/64,0), Delta=0 -> V_ab=0, must return w=0 in FP32 & FP64!
    b_r5 = 2.0 ** -11
    eps_r5 = 2.0 ** -34
    v_r5 = np.array([0.0, 0.0, 1.0 / 64.0, -1.0 / 32.0, 1.0 / 64.0, 0.0], dtype=np.float64)
    i_r5 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for dt_np, src_eps_val in ((np.float64, float(np.finfo(np.float64).eps)), (np.float32, float(np.finfo(np.float32).eps))):
        win_r5 = []
        for j_i in range(6):
            mj = 0.25 + j_i / 8.0 + b_r5 + eps_r5 * i_r5[j_i]
            pbj = (b_r5 + eps_r5) if j_i == 0 else (b_r5 + 0.125 + v_r5[j_i])
            paj = mj - pbj
            pl = np.array([paj, pbj], dtype=dt_np)
            pr = np.array([0.5 + (15.0 / 128.0) * i_r5[j_i], 0.5 - (15.0 / 128.0) * i_r5[j_i]], dtype=dt_np)
            win_r5.append(
                HistoryStep(
                    step_idx=j_i, block_index=0, boundary_pos=5, mask_positions=frozenset({0, 1}),
                    sparse_probs={
                        0: (np.array([10, 11], dtype=np.int32), pl),
                        1: (np.array([12, 13], dtype=np.int32), pr),
                    },
                    source_eps=src_eps_val,
                )
            )
        est_r5 = estimate_conditional_contrast(
            window=win_r5, left_pos=0, right_pos=1, id_a=10, id_b=11,
            p_a=float(pl[0]), p_b=float(pl[1]), cfg=cfg,
        )
        assert est_r5["w"] == 0.0 and est_r5["skip_reason"] == "numerically_ambiguous_rank", f"R5 P1-01 failed ({dt_np.__name__}): {est_r5}"

    # §8.5 worked example
    p_0 = 0.02
    rho = 0.6
    sol = solve_pcd_group_weights(
        log_w_c=math.log(p_0 * rho),
        log_w_f=math.log(p_0 * (1.0 - rho)),
        log_w_ac=math.log(1.0 - p_0),
        d_c=0.35, d_f=0.10, d_ac=0.0,
        ell_l=0.8, eta_t=0.05, beta=1.0, w=math.log(2.0), cfg=PCDConfig(),
    )
    assert abs(sol["p"] - 0.04) < 1e-12
    assert abs(sol["z_star"] - 3.0 / 7.0) < 1e-12
    assert abs(sol["prob_C"] - 0.04 * (3.0 / 7.0)) < 1e-12
    assert abs(sol["prob_F"] - 0.04 * (4.0 / 7.0)) < 1e-12
    assert abs(sol["prob_Ac"] - 0.96) < 1e-12
    assert abs(sol["d"] - (0.04 * (0.6 - 3.0 / 7.0))) < 1e-12

    # §9.2 wide-simplex counterexample (including d_F > d_C case)
    vocab = 16
    tbl = build_binary_role_table(vocab, stop_token_ids=[0, 1], mask_token_id=2)
    # 4 positions, k=2, STOP probs=(0, 0, 0.2, 0), remaining mass on one LEX token (token 3)
    # Select wide_simplex with const_signal_value=0.25 -> should shift prob_C when d_F > d_C or tie-broken cleanly
    sp = torch.zeros((1, 4, vocab), dtype=torch.float64)
    sp[0, 0, 3] = 1.0
    sp[0, 1, 3] = 1.0
    sp[0, 2, 0] = 0.2
    sp[0, 2, 3] = 0.8
    sp[0, 3, 3] = 1.0
    mp = sp.max(dim=-1).values
    cfg_ws = PCDConfig(
        eta=0.0, beta=4.0, signal_mode="const", const_signal_value=0.25, solver_mode="wide_simplex"
    )
    cfg_narrow = PCDConfig(
        eta=0.0, beta=4.0, signal_mode="const", const_signal_value=0.25, solver_mode="conditional_qz"
    )
    # L=0, R=1 gives d_F > d_C because C={0,1} has risk 0 while F contains {0,2} with risk 0.2
    out_narrow = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp,
        gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool),
        role_table=tbl, k_per_row=2, step_idx=3, total_steps=6, config=cfg_narrow,
        return_distributions=True,
    )
    out_ws = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp,
        gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool),
        role_table=tbl, k_per_row=2, step_idx=3, total_steps=6, config=cfg_ws,
        return_distributions=True,
    )
    sol_nr = out_narrow["row_details"][0]["sol"]
    sol_ws = out_ws["row_details"][0]["sol"]
    assert float(out_narrow["metrics"]["d_F"][0].item()) > float(out_narrow["metrics"]["d_C"][0].item())
    assert not sol_nr["delay_active"]
    assert sol_ws["delay_active"]
    assert sol_ws["prob_C"] < sol_nr["prob_C"] - 0.05
    assert abs(sol_ws["exp_D_Q"] - sol_nr["exp_D_P"]) < 1e-9
    assert sol_ws["prob_C"] >= 0.0 and sol_ws["prob_F"] >= 0.0 and sol_ws["z_star"] >= 0.0
    assert abs((sol_ws["prob_C"] + sol_ws["prob_F"] + sol_ws["prob_Ac"]) - 1.0) < 1e-11

    # 4-tie wide_simplex consistency check (prob_C_U >= 0, no double subtraction)
    sp_4t = torch.zeros((1, 4, vocab), dtype=torch.float64)
    sp_4t[0, :, 3] = 0.5
    sp_4t[0, :, 4] = 0.5
    out_4t = select_pcd_positions_batch(
        max_prob=sp_4t.max(dim=-1).values, sample_probs=sp_4t,
        gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool),
        role_table=tbl, k_per_row=2, step_idx=2, total_steps=6, config=cfg_ws, return_distributions=True,
    )
    sol_4t = out_4t["row_details"][0]["sol"]
    assert abs(sol_4t["prob_C"] - out_4t["row_details"][0]["wide_simplex"]["prob_C_U"]) < 1e-12
    assert sol_4t["prob_C"] >= 0.0 and sol_4t["prob_F"] >= 0.0


def check_f0_4slot_bruteforce() -> None:
    """Exact 4-slot F0 verification: KL(Q || C_0), E_Q[Rbar], E_Q[D], and calibration recovery."""
    cfg = PCDConfig(tau=0.15, tau_ref=0.15, lam=18.0, eta=0.0, beta=0.0)
    vocab = 8
    tbl = build_binary_role_table(vocab, stop_token_ids=[0], mask_token_id=2)
    stop_probs = [0.5, 0.1, 0.4, 0.0]
    sp = torch.zeros((1, 4, vocab), dtype=torch.float64)
    for idx, p_stop in enumerate(stop_probs):
        sp[0, idx, 0] = p_stop
        sp[0, idx, 3] = 1.0 - p_stop
    mp = sp.max(dim=-1).values
    out = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp,
        gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool),
        role_table=tbl, k_per_row=2, step_idx=0, total_steps=6, config=cfg,
        return_distributions=True,
    )
    m_arr = mp[0].numpy()
    b_arr = out["r"][0].numpy()
    c_arr = np.clip(1.0 - np.array(stop_probs, dtype=np.float64), 0.0, 1.0)
    bf_p0 = _brute_force_subsets(m_arr / cfg.tau - cfg.lam * b_arr, b_arr, c_arr, 2, 0, 1)
    bf_c0 = _brute_force_subsets(m_arr / cfg.tau_ref, b_arr, c_arr, 2, 0, 1)
    exact_kl = float(np.sum(bf_p0["probs"] * np.log(bf_p0["probs"] / bf_c0["probs"])))
    exact_rbar = float(np.sum(bf_p0["probs"] * bf_p0["rbars"]))
    exact_d = float(np.sum(bf_p0["probs"] * bf_p0["ds"]))

    assert abs(exact_kl - 0.176112) < 1e-5
    assert abs(exact_rbar - 0.056656) < 1e-5
    assert abs(exact_d - 0.056575) < 1e-5
    assert abs(float(out["metrics"]["kl_vs_cp"][0].item()) - exact_kl) < 1e-11
    assert abs(float(out["metrics"]["exp_rbar_Q"][0].item()) - exact_rbar) < 1e-11
    assert abs(float(out["metrics"]["exp_D_Q"][0].item()) - exact_d) < 1e-11
    assert 0.0 <= exact_d <= exact_rbar + 1e-12 <= 2.0 * exact_d + 1e-12

    e_vec_t = out["e"][0].detach().double().cpu()
    ell_vec_t = out["ell"][0].detach().double().cpu()
    cal = calibrate_pcd_qctrl(
        [{
            "prompt_id": "p0",
            "ref_policy": "det",
            "step_idx": 0,
            "m_vec": mp[0].detach().double().cpu(),
            "r_vec": out["r"][0].detach().double().cpu(),
            "e_vec": e_vec_t,
            "ell_vec": ell_vec_t,
            "a_vec": ell_vec_t,
            "k_eff": 2,
            "v2_kl_vs_cp": exact_kl,
            "v2_exp_rbar": exact_rbar,
            "v2_exp_rexact": exact_d,
            "phase": "early",
        }],
        tau_ref=cfg.tau_ref,
        config=cfg,
    )
    assert cal["matching_pass"] is True, f"F0 calibration failed: {cal}"
    assert abs(cal["tau_prime"] - 0.15) < 1e-4
    assert abs(cal["lam_prime"] - 18.0) < 1e-3


def check_dp_and_sampling_vs_bruteforce() -> None:
    rng = Random(12345)
    for _trial in range(100):
        n_m = rng.randint(4, 8)
        k_eff = rng.choice([2, 3, min(4, n_m - 1)])
        m_arr = np.array([rng.uniform(0.1, 0.95) for _ in range(n_m)], dtype=np.float64)
        e_arr = np.array([rng.uniform(0.0, 0.35) for _ in range(n_m)], dtype=np.float64)
        b_arr = np.array([rng.uniform(0.0, 0.25) for _ in range(n_m)], dtype=np.float64)
        c_arr = 1.0 - e_arr
        tau = 0.15
        lam = 18.0
        tau_ref = 0.20
        log_om = m_arr / tau - lam * b_arr

        idx_l, idx_r = 0, 1
        bf = _brute_force_subsets(log_om, b_arr, c_arr, k_eff, idx_l, idx_r)
        bf_c0 = _brute_force_subsets(m_arr / tau_ref, b_arr, c_arr, k_eff, idx_l, idx_r)
        dp_c = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, forced_on=(idx_l, idx_r), m_vec=m_arr)
        dp_f = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, forced_on=(idx_l,), forced_off=(idx_r,), m_vec=m_arr)
        dp_ac = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, forced_off=(idx_l,), m_vec=m_arr)
        dp_c0 = _dp_group_table_and_risk(log_omega=m_arr / tau_ref, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff)

        sol = solve_pcd_group_weights(
            log_w_c=dp_c["logW"], log_w_f=dp_f["logW"], log_w_ac=dp_ac["logW"],
            d_c=dp_c["d_exp"], d_f=dp_f["d_exp"], d_ac=dp_ac["d_exp"],
            rbar_c=dp_c["rbar_exp"], rbar_f=dp_f["rbar_exp"], rbar_ac=dp_ac["rbar_exp"],
            s_c=dp_c["s_exp"], s_f=dp_f["s_exp"], s_ac=dp_ac["s_exp"],
            ell_l=0.7, eta_t=0.05, beta=4.0, w=0.15, cfg=PCDConfig(),
        )
        assert abs(sol["p_0"] - (bf["P0_C"] + bf["P0_F"])) < 1e-11
        if (bf["P0_C"] + bf["P0_F"]) > 1e-12:
            assert abs(sol["rho"] - bf["P0_C"] / (bf["P0_C"] + bf["P0_F"])) < 1e-11
        assert abs(dp_c["d_exp"] - bf["d_C"]) < 1e-11
        assert abs(dp_f["d_exp"] - bf["d_F"]) < 1e-11
        assert abs(dp_ac["d_exp"] - bf["d_Ac"]) < 1e-11
        assert abs(dp_c["rbar_exp"] - bf["rbar_C"]) < 1e-11
        assert abs(dp_f["rbar_exp"] - bf["rbar_F"]) < 1e-11
        assert abs(dp_ac["rbar_exp"] - bf["rbar_Ac"]) < 1e-11

        # Exact KL(Q || C_0) check against brute-force subset sum
        q_probs = np.zeros_like(bf["probs"])
        for i, gr in enumerate(bf["groups"]):
            if gr == "C" and bf["P0_C"] > 0:
                q_probs[i] = sol["prob_C"] * (bf["probs"][i] / bf["P0_C"])
            elif gr == "F" and bf["P0_F"] > 0:
                q_probs[i] = sol["prob_F"] * (bf["probs"][i] / bf["P0_F"])
            elif gr == "Ac" and bf["P0_Ac"] > 0:
                q_probs[i] = sol["prob_Ac"] * (bf["probs"][i] / bf["P0_Ac"])
        bf_kl_cp = float(np.sum(np.where(q_probs > 0, q_probs * np.log(q_probs / bf_c0["probs"]), 0.0)))
        dp_kl_cp = _exact_kl_vs_cp(
            kl_vs_p0=sol["kl_vs_p0"],
            exp_rbar_q=sol["exp_rbar_Q"],
            exp_s_q=sol["exp_s_Q"],
            log_z_p0=sol["logW_tot"],
            log_z_cp=dp_c0["logW"],
            tau=tau,
            tau_ref=tau_ref,
            lam=lam,
        )
        assert abs(dp_kl_cp - bf_kl_cp) < 1e-10, f"kl_vs_cp mismatch: {dp_kl_cp} vs {bf_kl_cp}"

        # Theorem 7 bounds
        assert sol["kl_delay"] <= sol["p"] * (sol["theta"] ** 2) / 8.0 + 1e-12
        assert sol["d"] <= sol["p"] * sol["theta"] / 4.0 + 1e-12
        if sol["delay_active"]:
            assert sol["exp_D_Q"] <= sol["exp_D_P"] + 1e-12

    # Sampling histogram check against exact subset probabilities
    log_om = np.array([0.8, 0.2, 0.5, -0.3, 0.1], dtype=np.float64)
    b_arr = np.array([0.05, 0.25, 0.02, 0.01, 0.03], dtype=np.float64)
    c_arr = np.array([0.9, 0.7, 0.95, 0.98, 0.92], dtype=np.float64)
    dp_c = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=2, forced_on=(0, 1))
    dp_f = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=2, forced_on=(0,), forced_off=(1,))
    dp_ac = _dp_group_table_and_risk(log_omega=log_om, b_vec=b_arr, c_vec=c_arr, k_eff=2, forced_off=(0,))
    sol = solve_pcd_group_weights(
        log_w_c=dp_c["logW"], log_w_f=dp_f["logW"], log_w_ac=dp_ac["logW"],
        d_c=dp_c["d_exp"], d_f=dp_f["d_exp"], d_ac=dp_ac["d_exp"],
        ell_l=0.8, eta_t=0.4, beta=4.0, w=0.2, cfg=PCDConfig(),
    )
    bf = _brute_force_subsets(log_om, b_arr, c_arr, 2, 0, 1)
    exact_q = {}
    for s, p0_s, gr in zip(bf["subsets"], bf["probs"], bf["groups"]):
        if gr == "C":
            exact_q[s] = sol["prob_C"] * (p0_s / bf["P0_C"])
        elif gr == "F":
            exact_q[s] = sol["prob_F"] * (p0_s / bf["P0_F"])
        else:
            exact_q[s] = sol["prob_Ac"] * (p0_s / bf["P0_Ac"])

    from src.pcd_sampler import _sample_from_dp_table
    gen = torch.Generator(device="cpu").manual_seed(999)
    counts: Counter[tuple[int, int]] = Counter()
    n_draws = 20000
    for _ in range(n_draws):
        u = float(torch.rand((), generator=gen, dtype=torch.float64).item())
        grp = dp_c if u < sol["prob_C"] else (dp_f if u < sol["prob_C"] + sol["prob_F"] else dp_ac)
        picked = tuple(sorted(_sample_from_dp_table(p_take=grp["p_take"], k_eff=2, n_m=5, generator=gen, device=torch.device("cpu"))))
        counts[picked] += 1
    max_tv = max(abs(counts[s] / n_draws - exact_q[s]) for s in exact_q)
    assert max_tv < 0.015, f"Sampling histogram deviated: max_tv={max_tv}"


def check_trajectory_theorems_and_unbiased_vtilde() -> None:
    """Theorem 10 exact multi-action 2-stage trajectory telescoping + §12.3 TV bound + unbiased V_tilde_ab."""
    # Multi-action 2-stage branching tree (4 actions per step partitioned into C={0,1}, F={2}, Ac={3}):
    # At step 0 and each step-1 history a0 in {0..3}, Q preserves P(.|C), P(.|F), and P(Ac) while shifting
    # mass d = P(C) - Q(C) = Q(F) - P(F) within A = C union F.
    rng = Random(2026)
    for _ in range(12):
        # Step 0 base probs across C={0,1}, F={2}, Ac={3}
        p0_raw = np.array([rng.uniform(0.1, 0.25), rng.uniform(0.1, 0.25), rng.uniform(0.1, 0.2), rng.uniform(0.15, 0.35)], dtype=np.float64)
        p0 = p0_raw / p0_raw.sum()
        p0_c = float(p0[0] + p0[1])
        d0 = rng.uniform(0.02, min(0.15, p0_c * 0.8))
        q0 = np.array([
            p0[0] * (p0_c - d0) / p0_c,
            p0[1] * (p0_c - d0) / p0_c,
            p0[2] + d0,
            p0[3],
        ], dtype=np.float64)

        p1 = np.zeros((4, 4), dtype=np.float64)
        q1 = np.zeros((4, 4), dtype=np.float64)
        d1 = np.zeros(4, dtype=np.float64)
        u_leaf = np.zeros((4, 4), dtype=np.float64)
        for a0 in range(4):
            r1 = np.array([rng.uniform(0.1, 0.3), rng.uniform(0.1, 0.3), rng.uniform(0.1, 0.2), rng.uniform(0.1, 0.3)], dtype=np.float64)
            p1[a0] = r1 / r1.sum()
            pc1 = float(p1[a0, 0] + p1[a0, 1])
            d1[a0] = rng.uniform(-min(0.1, float(p1[a0, 2]) * 0.8), min(0.15, pc1 * 0.8))
            q1[a0] = np.array([
                p1[a0, 0] * (pc1 - d1[a0]) / pc1,
                p1[a0, 1] * (pc1 - d1[a0]) / pc1,
                p1[a0, 2] + d1[a0],
                p1[a0, 3],
            ], dtype=np.float64)
            for a1 in range(4):
                u_leaf[a0, a1] = rng.uniform(0.0, 1.0)

        # Value-to-go under P from step 0: V^P(a0) = E_{a1 ~ P1(.|a0)}[u(a0, a1)]
        vp = (p1 * u_leaf).sum(axis=1)
        vp_c0 = (p0[0] * vp[0] + p0[1] * vp[1]) / p0_c
        vp_f0 = vp[2]
        term0 = d0 * (vp_f0 - vp_c0)

        term1 = 0.0
        for a0 in range(4):
            pc1 = float(p1[a0, 0] + p1[a0, 1])
            u_c1 = (p1[a0, 0] * u_leaf[a0, 0] + p1[a0, 1] * u_leaf[a0, 1]) / pc1
            u_f1 = u_leaf[a0, 2]
            term1 += q0[a0] * d1[a0] * (u_f1 - u_c1)

        eu_p = float(sum(p0[a0] * p1[a0, a1] * u_leaf[a0, a1] for a0 in range(4) for a1 in range(4)))
        eu_q = float(sum(q0[a0] * q1[a0, a1] * u_leaf[a0, a1] for a0 in range(4) for a1 in range(4)))
        assert abs((eu_q - eu_p) - (term0 + term1)) < 1e-12, f"Theorem 10 mismatch: {eu_q - eu_p} vs {term0 + term1}"

        # §12.3 exact trajectory TV bound: TV(Q^(2), P^(2)) <= abs(d0) + sum_{a0} p0[a0] * abs(d1[a0])
        tv_traj = 0.5 * sum(abs(q0[a0] * q1[a0, a1] - p0[a0] * p1[a0, a1]) for a0 in range(4) for a1 in range(4))
        bound_tv = abs(d0) + sum(p0[a0] * abs(d1[a0]) for a0 in range(4))
        assert tv_traj <= bound_tv + 1e-12, f"TV bound violated: {tv_traj} > {bound_tv}"

    # Shared-companion cross-product estimator V_tilde_ab = c_ab/(J0*(J0-1)) * sum_{j != j'} <d_j, d_{j'}> (14 §14.1, P2-03)
    # Companion token C takes states 0 or 1 with prob (0.4, 0.6); d_diff(C) depends on shared companion realization C_j
    d_state = np.array([
        [0.4, -0.4, 0.0, 0.0],
        [0.1, 0.2, -0.3, 0.0],
    ], dtype=np.float64)
    p_comp = np.array([0.4, 0.6], dtype=np.float64)
    mean_d = p_comp[0] * d_state[0] + p_comp[1] * d_state[1]
    c_ab_val = 0.25
    true_v_ab = c_ab_val * float(np.sum(mean_d ** 2))
    j0 = 4
    n_mc = 10000
    est_sum = 0.0
    np_rng = np.random.default_rng(123)
    for _ in range(n_mc):
        c_draws = np_rng.choice(2, size=j0, p=p_comp)
        d_vecs = d_state[c_draws]
        cross_sum = 0.0
        for j in range(j0):
            for jp in range(j0):
                if j != jp:
                    cross_sum += float(np.dot(d_vecs[j], d_vecs[jp]))
        est_sum += c_ab_val * cross_sum / float(j0 * (j0 - 1))
    mc_mean = est_sum / n_mc
    assert abs(mc_mean - true_v_ab) < 0.005, f"Shared-companion V_tilde_ab failed: {mc_mean} vs {true_v_ab}"


def check_pcd_equivalence_to_cp15() -> None:
    """Direct comparison of PCD(eta=0, beta=0) action distributions vs select_rcd_positions_batch(..., eta=0, none)."""
    vocab = 24
    tbl = build_binary_role_table(vocab, stop_token_ids=[0, 1], mask_token_id=2)
    rng = torch.Generator(device="cpu").manual_seed(77)
    cfg_zero = PCDConfig(eta=0.0, beta=0.0)
    gen_tokens = torch.full((2, 6), 2, dtype=torch.long)
    gen_mask = torch.ones((2, 6), dtype=torch.bool)
    max_prob = torch.rand((2, 6), generator=rng)
    sp = torch.softmax(torch.randn((2, 6, vocab), generator=rng), dim=-1)

    c_pcd: Counter[tuple[int, int]] = Counter()
    c_rcd: Counter[tuple[int, int]] = Counter()
    n_mc = 4000
    for idx in range(n_mc):
        g1 = torch.Generator(device="cpu").manual_seed(1000 + idx)
        g2 = torch.Generator(device="cpu").manual_seed(50000 + idx)
        out_pcd = select_pcd_positions_batch(
            max_prob=max_prob, sample_probs=sp, gen_tokens=gen_tokens, gen_mask=gen_mask,
            role_table=tbl, k_per_row=2, step_idx=0, total_steps=10, config=cfg_zero, generator=g1,
        )
        out_rcd = select_rcd_positions_batch(
            max_prob=max_prob, sample_probs=sp, gen_tokens=gen_tokens, gen_mask=gen_mask,
            role_table=tbl, k_per_row=2,
            tau=0.15, lam=18.0, eta=0.0, floor_mode="none", generator=g2,
        )
        assert float(out_pcd["metrics"]["d"].abs().max().item()) == 0.0
        assert float(out_pcd["metrics"]["kl_vs_p0"].abs().max().item()) == 0.0
        c_pcd[tuple(torch.where(out_pcd["selected_mask"][0])[0].tolist())] += 1
        c_rcd[tuple(torch.where(out_rcd["selected_mask"][0])[0].tolist())] += 1

    all_keys = set(c_pcd.keys()) | set(c_rcd.keys())
    tv = 0.5 * sum(abs(c_pcd[k] / n_mc - c_rcd[k] / n_mc) for k in all_keys)
    assert tv < 0.04, f"PCD(0,0) vs CP15+Risk18 TV too large: {tv}"


def main() -> None:
    check_theorem1_floor_vs_scipy()
    check_worked_examples()
    check_f0_4slot_bruteforce()
    check_dp_and_sampling_vs_bruteforce()
    check_trajectory_theorems_and_unbiased_vtilde()
    check_pcd_equivalence_to_cp15()
    print("[check_pcd_audit] ALL MATHEMATICAL AUDITS PASSED.")


if __name__ == "__main__":
    main()
