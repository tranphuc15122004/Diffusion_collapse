"""Independent numerical verification and mathematical audit for RCD v2 (05_RCD_V2_METHOD_SPEC.md).

Checks every item required by 05 §8.1 and 06 §2.1:
  1. LEX moments, competition score g / g2 / three_draw / a, §3.1 table, Prop. 3, and noise corollary.
  2. Brute-force subset enumeration (M <= 8, k in {0,1,2,4,M}) for DP, Prop. 2, KL/TV, and sampling histograms.
  3. Worked example ("The" and 4 cities, 05 §5) and Theorem 2 TV bounds.
  4. Independent SciPy SLSQP direct primal simplex solver vs §6.2 reference PGD vs Batched Newton (+ CUDA parity).
  5. Edge cases and fail-closed uncertified threshold-straddling detection.
  6. Exact small generation tree verification of Theorem 4 (05 §7.1) and Proposition 5 (05 §7.2).
"""

from __future__ import annotations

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

from src.rcd_sampler import build_binary_role_table, compute_rcd_exposure  # noqa: E402
from src.rcd_v2_sampler import (  # noqa: E402
    RCDv2Config,
    compute_rcd_v2_lead_dp,
    compute_rcd_v2_signals,
    compute_score_from_signals,
    select_rcd_v2_positions_batch,
    solve_rcd_v2_dual_batch,
    solve_rcd_v2_dual_pgd_reference,
)


def _exact_subset_r_add_and_exact(
    subset: tuple[int, ...],
    r_vec: list[float],
    e_vec: list[float],
) -> tuple[float, float]:
    r_add = sum(r_vec[idx] for idx in subset)
    r_ex = 0.0
    surv = 1.0
    for idx in subset:
        r_ex += r_vec[idx] * surv
        surv *= (1.0 - e_vec[idx])
    return r_add, r_ex


def _exact_subset_a_and_afull(
    subset: tuple[int, ...],
    a_vec: list[float],
    f_vec: list[float],
) -> tuple[float, float]:
    if not subset:
        return 0.0, 0.0
    a_val = a_vec[subset[0]]
    a_full = 0.0
    surv = 1.0
    for idx in subset:
        a_full += a_vec[idx] * surv
        surv *= f_vec[idx]
    return a_val, a_full


def _solve_primal_simplex_slsqp(
    *,
    pi_np: np.ndarray,
    g_np: np.ndarray,
    h_np: np.ndarray,
    beta: float,
    kappa: float,
) -> dict[str, Any]:
    """Independent direct primal solver on probability simplex Delta^n using SciPy SLSQP."""
    n = len(pi_np)
    alpha = 1.0 / float(beta)
    pi_safe = np.maximum(pi_np, 1e-300)

    def neg_obj(q: np.ndarray) -> float:
        q_pos = np.maximum(q, 1e-300)
        kl = float(np.sum(q_pos * np.log(q_pos / pi_safe)))
        return -(float(np.dot(q, g_np)) - alpha * kl)

    def neg_obj_jac(q: np.ndarray) -> np.ndarray:
        q_pos = np.maximum(q, 1e-300)
        return -(g_np - alpha * (np.log(q_pos / pi_safe) + 1.0))

    cons: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda q: float(np.sum(q) - 1.0), "jac": lambda q: np.ones(n)},
        {
            "type": "ineq",
            "fun": lambda q: float(kappa - np.sum(np.maximum(q, 1e-300) * np.log(np.maximum(q, 1e-300) / pi_safe))),
            "jac": lambda q: -(np.log(np.maximum(q, 1e-300) / pi_safe) + 1.0),
        },
    ]
    for m_idx in range(h_np.shape[1]):
        hm = h_np[:, m_idx]
        cons.append(
            {
                "type": "ineq",
                "fun": (lambda q, v=hm: float(-np.dot(q, v))),
                "jac": (lambda q, v=hm: -v),
            }
        )

    bounds = [(1e-15, 1.0) for _ in range(n)]
    res = scipy_minimize(
        neg_obj,
        pi_np.copy(),
        method="SLSQP",
        jac=neg_obj_jac,
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-13, "maxiter": 600},
    )
    q_opt = np.maximum(res.x, 0.0)
    q_opt = q_opt / np.sum(q_opt)
    return {
        "q": q_opt,
        "F": -float(neg_obj(q_opt)),
        "success": bool(res.success),
    }


def verify_scores_and_moments() -> dict[str, Any]:
    """Verify g, g2, three_draw, a, §3.1 table, Prop. 3, noise bound, and cancellation stability."""
    # Role layout: vocab=110 -> 0..104 LEX, 105..107 FMT, 108 MASK, 109 STOP
    rt = build_binary_role_table(
        vocab_size=110,
        stop_token_ids=(109,),
        mask_token_id=108,
        fmt_token_ids=(105, 106, 107),
        device="cpu",
    )
    table_cases = [
        ("only_the", {0: 1.0}, 1.0, 0.0),
        ("two_balanced", {0: 0.5, 1: 0.5}, 1.0, 1.0),
        ("four_cities", {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}, 1.0, math.sqrt(3.0 / 8.0)),
        ("hundred_uniform", {i: 0.01 for i in range(100)}, 1.0, math.sqrt(8.0 * 99.0 / (100.0 ** 3))),
        ("one_0.7_thirty_0.01", {0: 0.7, **{i: 0.01 for i in range(1, 31)}}, 1.0, math.sqrt(8.0 * ((0.7 ** 2 + 30.0 * (0.01 ** 2)) ** 2 - (0.7 ** 4 + 30.0 * (0.01 ** 4))))),
        ("two_0.1_stop_0.8", {0: 0.1, 1: 0.1, 109: 0.8}, 0.2, 0.04),
        ("two_aliases_0.5", {10: 0.5, 11: 0.5}, 1.0, 1.0),
    ]
    probs = torch.zeros((1, len(table_cases) + 2, 110), dtype=torch.float64)
    for idx, (_, dist, _, _) in enumerate(table_cases):
        for tid, val in dist.items():
            probs[0, idx, tid] = val
    # Extra rows: cancellation stress test & behind-boundary test
    probs[0, len(table_cases), 0] = 1.0 - 1e-8
    probs[0, len(table_cases), 1] = 1e-8
    probs[0, len(table_cases) + 1, 0:2] = 0.5

    sig = compute_rcd_v2_signals(probs, rt, chunk_size=3)
    before_b = torch.ones((1, len(table_cases) + 2), dtype=torch.bool)
    before_b[0, len(table_cases) + 1] = False

    g_vals = compute_score_from_signals(sig, before_b, "g")[0]
    g2_vals = compute_score_from_signals(sig, before_b, "g2")[0]
    td_vals = compute_score_from_signals(sig, before_b, "three_draw")[0]
    a_vals = compute_score_from_signals(sig, before_b, "a")[0]

    max_table_err = 0.0
    max_prop3_viol = 0.0
    max_noise_bound_viol = 0.0
    for idx, (name, dist, exp_a, exp_g) in enumerate(table_cases):
        got_a = float(a_vals[idx].item())
        got_g = float(g_vals[idx].item())
        got_g2 = float(g2_vals[idx].item())
        max_table_err = max(max_table_err, abs(got_a - exp_a), abs(got_g - exp_g), abs(got_g2 - got_g ** 2))
        assert abs(got_a - exp_a) < 1e-12, (name, got_a, exp_a)
        assert abs(got_g - exp_g) < 1e-12, (name, got_g, exp_g)
        assert 0.0 <= got_g <= got_a ** 2 + 1e-14
        assert got_a ** 2 <= got_a + 1e-14
        assert got_a <= 1.0 + 1e-14

        lex_ps = sorted((v for k, v in dist.items() if k < 105), reverse=True)
        pair_brute = sum((lex_ps[u] ** 2) * (lex_ps[v] ** 2) for u in range(len(lex_ps)) for v in range(u + 1, len(lex_ps)))
        g_brute = 4.0 * math.sqrt(pair_brute)
        assert abs(got_g - g_brute) < 1e-13
        if len(lex_ps) >= 2:
            x1, x2 = lex_ps[0], lex_ps[1]
            u_tail = sum(p ** 2 for p in lex_ps[1:])
            b1 = 16.0 * (x1 ** 2 * u_tail + 0.5 * u_tail ** 2)
            b2 = 16.0 * (exp_a ** 2) * u_tail
            b3 = 16.0 * (exp_a ** 2) * (exp_a - x1) * x2
            max_noise_bound_viol = max(
                max_noise_bound_viol,
                got_g2 - b1,
                b1 - b2,
                b2 - b3,
            )
            assert got_g2 <= b1 + 1e-14
            assert b1 <= b2 + 1e-14
            assert b2 <= b3 + 1e-14
        max_prop3_viol = max(max_prop3_viol, got_g - got_a ** 2)

    # Check 05 §3.1 three-draw exact value on noisy tail row (idx=4): 0.59988
    assert abs(float(td_vals[4].item()) - 0.59988) < 1e-12

    # Check behind boundary is strictly 0
    assert float(g_vals[len(table_cases) + 1].item()) == 0.0
    assert float(td_vals[len(table_cases) + 1].item()) == 0.0
    assert float(a_vals[len(table_cases) + 1].item()) == 0.0

    # Extreme dominance cancellation check: p=[1 - 1e-8, 1e-8]
    p0, p1 = 1.0 - 1e-8, 1e-8
    exact_g_cancel = 4.0 * p0 * p1
    got_g_cancel = float(g_vals[len(table_cases)].item())
    rel_cancel_err = abs(got_g_cancel - exact_g_cancel) / exact_g_cancel
    assert rel_cancel_err < 1e-12, (got_g_cancel, exact_g_cancel, rel_cancel_err)

    return {
        "max_table_err": max_table_err,
        "max_prop3_viol": max(0.0, max_prop3_viol),
        "max_noise_bound_viol": max(0.0, max_noise_bound_viol),
        "rel_cancel_err": rel_cancel_err,
        "three_draw_tail": float(td_vals[4].item()),
    }


def verify_dp_and_sampling_enumeration() -> dict[str, Any]:
    """Exhaustively enumerate subsets on M <= 8 canvases and check DP, Prop. 2, and sampling."""
    rng = Random(20261217)
    rt = build_binary_role_table(vocab_size=12, stop_token_ids=(11,), mask_token_id=10, fmt_token_ids=(9,), device="cpu")
    cfg = RCDv2Config()

    configs_checked = 0
    subsets_checked = 0
    max_dp_err = 0.0
    max_prop2_viol = 0.0
    max_afull_gap_viol = 0.0
    max_kl_id_err = 0.0
    max_tv_id_err = 0.0

    test_shapes = [
        (4, 0), (4, 1), (4, 2), (4, 4),
        (5, 2), (6, 1), (6, 3),
        (8, 1), (8, 2), (8, 4), (8, 8),
    ]
    for n_m, k_eff in test_shapes:
        for trial in range(3):
            seq_len = n_m + 3
            # Mix committed LEX/FMT/STOP and MASK positions
            mask_positions = sorted(rng.sample(range(seq_len), n_m))
            gen_tokens = torch.full((1, seq_len), 0, dtype=torch.long)  # LEX=0
            gen_mask = torch.zeros((1, seq_len), dtype=torch.bool)
            for p in range(seq_len):
                if p in mask_positions:
                    gen_tokens[0, p] = 10
                    gen_mask[0, p] = True
                else:
                    gen_tokens[0, p] = rng.choice([0, 9, 11]) if trial == 1 else rng.choice([0, 9])

            probs = torch.zeros((1, seq_len, 12), dtype=torch.float64)
            m_full = torch.zeros((1, seq_len), dtype=torch.float64)
            for p in mask_positions:
                raw = torch.tensor([rng.random() for _ in range(10)] + [0.0, rng.random()], dtype=torch.float64)
                raw = raw / raw.sum()
                probs[0, p] = raw
                m_full[0, p] = max(float(raw.max().item()), rng.uniform(0.15, 0.99))

            sig = compute_rcd_v2_signals(probs, rt, gen_mask=gen_mask)
            exp = compute_rcd_exposure(gen_tokens, gen_mask, sig["e"], sig["ell"], rt)
            b_pos = int(exp["boundary_pos"][0].item())

            pos_grid = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
            before_b = pos_grid < b_pos
            score_full = compute_score_from_signals(sig, before_b, "g")

            r_vec = [float(exp["r"][0, p].item()) for p in mask_positions]
            e_vec = [float(sig["e"][0, p].item()) for p in mask_positions]
            ell_vec = [float(sig["ell"][0, p].item()) for p in mask_positions]
            f_vec = [max(0.0, 1.0 - e_vec[j] - ell_vec[j]) for j in range(n_m)]
            a_vec = [ell_vec[j] if mask_positions[j] < b_pos else 0.0 for j in range(n_m)]
            m_vec = [float(m_full[0, p].item()) for p in mask_positions]
            g_vec = [float(score_full[0, p].item()) for p in mask_positions]

            out = select_rcd_v2_positions_batch(
                max_prob=m_full,
                sample_probs=probs,
                gen_tokens=gen_tokens,
                gen_mask=gen_mask,
                role_table=rt,
                k_per_row=k_eff,
                step_idx=0,
                total_steps=32,
                config=cfg,
                return_distributions=True,
            )
            configs_checked += 1

            if k_eff == 0:
                assert len(out["selected_idx"][0]) == 0
                continue
            if k_eff == n_m:
                assert out["selected_idx"][0].tolist() == mask_positions
                r_add, r_ex = _exact_subset_r_add_and_exact(tuple(range(n_m)), r_vec, e_vec)
                _, a_full = _exact_subset_a_and_afull(tuple(range(n_m)), a_vec, f_vec)
                max_dp_err = max(
                    max_dp_err,
                    abs(float(out["metrics"]["exp_rbar"][0].item()) - r_add),
                    abs(float(out["metrics"]["exp_rexact"][0].item()) - r_ex),
                    abs(float(out["metrics"]["q_a_full"][0].item()) - a_full),
                )
                continue

            # 1 <= k_eff < n_m brute-force enumeration
            dp = compute_rcd_v2_lead_dp(
                m_rows=torch.tensor([m_vec], dtype=torch.float64),
                r_rows=torch.tensor([r_vec], dtype=torch.float64),
                e_rows=torch.tensor([e_vec], dtype=torch.float64),
                ell_rows=torch.tensor([ell_vec], dtype=torch.float64),
                a_rows=torch.tensor([a_vec], dtype=torch.float64),
                score_rows=torch.tensor([g_vec], dtype=torch.float64),
                k_eff=k_eff,
                tau=cfg.tau,
                lam=cfg.lam,
                tau_ref=cfg.tau_ref,
            )

            all_subs = list(combinations(range(n_m), k_eff))
            subsets_checked += len(all_subs)
            w_p = []
            w_cp = []
            sub_stats = []
            for sub in all_subs:
                u_sum = sum(m_vec[idx] / cfg.tau - cfg.lam * r_vec[idx] for idx in sub)
                u_cp_sum = sum(m_vec[idx] / cfg.tau_ref for idx in sub)
                r_add, r_ex = _exact_subset_r_add_and_exact(sub, r_vec, e_vec)
                a_val, a_full = _exact_subset_a_and_afull(sub, a_vec, f_vec)
                c_val = sum(m_vec[idx] for idx in sub)
                # Proposition 2 & A_full bound
                max_prop2_viol = max(max_prop2_viol, -r_ex, r_ex - 1.0, r_ex - r_add, r_add - k_eff * r_ex)
                max_afull_gap_viol = max(max_afull_gap_viol, a_val - a_full, (a_full - a_val) - f_vec[sub[0]])
                w_p.append(u_sum)
                w_cp.append(u_cp_sum)
                sub_stats.append((sub[0], r_add, r_ex, a_val, a_full, c_val))

            mx_p = max(w_p)
            logz_p_exact = mx_p + math.log(sum(math.exp(x - mx_p) for x in w_p))
            mx_cp = max(w_cp)
            logz_cp_exact = mx_cp + math.log(sum(math.exp(x - mx_cp) for x in w_cp))
            p_sub = [math.exp(x - logz_p_exact) for x in w_p]
            p0_sub = [math.exp(x - logz_cp_exact) for x in w_cp]

            n_lead = n_m - k_eff + 1
            pi_exact = [0.0] * n_lead
            c_exact = [0.0] * n_lead
            rbar_exact = [0.0] * n_lead
            rex_exact = [0.0] * n_lead
            afull_exact = [0.0] * n_lead
            for p_s, (lead_j, r_add, r_ex, _, a_full, c_val) in zip(p_sub, sub_stats):
                pi_exact[lead_j] += p_s
                c_exact[lead_j] += p_s * c_val
                rbar_exact[lead_j] += p_s * r_add
                rex_exact[lead_j] += p_s * r_ex
                afull_exact[lead_j] += p_s * a_full
            for j in range(n_lead):
                c_exact[j] /= pi_exact[j]
                rbar_exact[j] /= pi_exact[j]
                rex_exact[j] /= pi_exact[j]
                afull_exact[j] /= pi_exact[j]

            max_dp_err = max(
                max_dp_err,
                abs(float(dp["logZ_p"][0].item()) - logz_p_exact),
                abs(float(dp["logZ_cp"][0].item()) - logz_cp_exact),
                max(abs(float(dp["pi"][0, j].item()) - pi_exact[j]) for j in range(n_lead)),
                max(abs(float(dp["c_lead"][0, j].item()) - c_exact[j]) for j in range(n_lead)),
                max(abs(float(dp["rbar_lead"][0, j].item()) - rbar_exact[j]) for j in range(n_lead)),
                max(abs(float(dp["rexact_lead"][0, j].item()) - rex_exact[j]) for j in range(n_lead)),
                max(abs(float(dp["a_full_lead"][0, j].item()) - afull_exact[j]) for j in range(n_lead)),
            )

            # Check Theorem 1 KL/TV subset identity on Q_q(S)
            rd = out["row_details"][0]
            q_vec = rd["q"].tolist()
            q_sub = [p_s * (q_vec[st[0]] / pi_exact[st[0]]) for p_s, st in zip(p_sub, sub_stats)]
            assert abs(sum(q_sub) - 1.0) < 1e-12
            kl_sub_p = sum(qs * math.log(qs / ps) for qs, ps in zip(q_sub, p_sub) if qs > 0)
            kl_sub_cp = sum(qs * math.log(qs / p0s) for qs, p0s in zip(q_sub, p0_sub) if qs > 0)
            tv_sub_p = 0.5 * sum(abs(qs - ps) for qs, ps in zip(q_sub, p_sub))
            max_kl_id_err = max(
                max_kl_id_err,
                abs(kl_sub_p - rd["kl_vs_p"]),
                abs(kl_sub_cp - float(out["metrics"]["kl_vs_cp"][0].item())),
            )
            max_tv_id_err = max(max_tv_id_err, abs(tv_sub_p - rd["tv_vs_p"]))

    # Empirical sampling histogram check on an active instance (M=5, k=2)
    gen_tokens = torch.tensor([[10, 10, 10, 10, 10]], dtype=torch.long)
    gen_mask = torch.ones((1, 5), dtype=torch.bool)
    probs = torch.zeros((1, 5, 12), dtype=torch.float64)
    probs[0, 0, 0] = 1.0
    probs[0, 1, 0:4] = 0.25
    probs[0, 2, 0] = 1.0
    probs[0, 3, 0:2] = 0.5
    probs[0, 4, 0] = 1.0
    m_full = torch.tensor([[0.95, 0.25, 0.90, 0.50, 0.85]], dtype=torch.float64)

    n_draws = 20000
    batch_res = select_rcd_v2_positions_batch(
        max_prob=m_full.expand(n_draws, 5),
        sample_probs=probs.expand(n_draws, 5, 12),
        gen_tokens=gen_tokens.expand(n_draws, 5),
        gen_mask=gen_mask.expand(n_draws, 5),
        role_table=rt,
        k_per_row=2,
        step_idx=0,
        total_steps=32,
        config=cfg,
        generator=torch.Generator().manual_seed(12345),
        return_distributions=True,
    )
    rd = batch_res["row_details"][0]
    assert rd["activated"] is True
    q_lead = rd["q"].tolist()
    sig = compute_rcd_v2_signals(probs, rt, gen_mask=gen_mask)
    exp = compute_rcd_exposure(gen_tokens, gen_mask, sig["e"], sig["ell"], rt)
    r_v = exp["r"][0].tolist()
    m_v = m_full[0].tolist()
    exact_q_sub: dict[tuple[int, int], float] = {}
    lead_w: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    raw_sub = {}
    for sub in combinations(range(5), 2):
        w = math.exp((m_v[sub[0]] + m_v[sub[1]]) / cfg.tau - cfg.lam * (r_v[sub[0]] + r_v[sub[1]]))
        raw_sub[sub] = w
        lead_w[sub[0]] += w
    for sub, w in raw_sub.items():
        exact_q_sub[sub] = (w / lead_w[sub[0]]) * q_lead[sub[0]]

    counts: dict[tuple[int, int], int] = {sub: 0 for sub in exact_q_sub}
    for idx_t in batch_res["selected_idx"]:
        counts[tuple(int(x) for x in idx_t.tolist())] += 1
    max_hist_err = max(abs(counts[s] / n_draws - exact_q_sub[s]) for s in exact_q_sub)
    assert max_hist_err < 0.012, max_hist_err

    assert max_dp_err < 1e-11, max_dp_err
    assert max_prop2_viol <= 1e-14, max_prop2_viol
    assert max_afull_gap_viol <= 1e-14, max_afull_gap_viol
    assert max_kl_id_err < 1e-11, max_kl_id_err
    assert max_tv_id_err < 1e-11, max_tv_id_err

    return {
        "configs_checked": configs_checked,
        "subsets_checked": subsets_checked,
        "max_dp_err": max_dp_err,
        "max_prop2_viol": max(0.0, max_prop2_viol),
        "max_afull_gap_viol": max(0.0, max_afull_gap_viol),
        "max_kl_id_err": max_kl_id_err,
        "max_tv_id_err": max_tv_id_err,
        "max_hist_err_20k": max_hist_err,
    }


def verify_the_and_four_cities() -> dict[str, Any]:
    """Verify the exact 05 §5 'The' and 4-cities worked example and Theorem 2 bounds."""
    rt = build_binary_role_table(vocab_size=6, stop_token_ids=(5,), mask_token_id=4, device="cpu")
    probs = torch.zeros((1, 2, 6), dtype=torch.float64)
    probs[0, 0, 0] = 1.0
    probs[0, 1, 0:4] = 0.25
    max_prob = torch.tensor([[1.0, 0.25]], dtype=torch.float64)
    gen_tokens = torch.tensor([[4, 4]], dtype=torch.long)
    gen_mask = torch.ones((1, 2), dtype=torch.bool)
    cfg = RCDv2Config()

    out = select_rcd_v2_positions_batch(
        max_prob=max_prob,
        sample_probs=probs,
        gen_tokens=gen_tokens,
        gen_mask=gen_mask,
        role_table=rt,
        k_per_row=1,
        step_idx=0,
        total_steps=32,
        config=cfg,
        return_distributions=True,
    )
    rd = out["row_details"][0]
    pi1 = float(rd["pi"][1].item())
    q1 = float(rd["q"][1].item())
    exp_pi1 = 1.0 / (1.0 + math.exp(5.0))
    exp_q1 = exp_pi1 + 0.20
    exp_kl = exp_q1 * math.log(exp_q1 / exp_pi1) + (1.0 - exp_q1) * math.log((1.0 - exp_q1) / (1.0 - exp_pi1))
    exp_dg = 0.20 * math.sqrt(3.0 / 8.0)
    exp_v = exp_dg - exp_kl / 8.0

    assert abs(pi1 - exp_pi1) < 1e-12
    assert abs(q1 - exp_q1) < 1e-7
    assert abs(rd["kl_vs_p"] - exp_kl) < 1e-6
    assert abs(rd["delta_g"] - exp_dg) < 1e-6
    assert abs(rd["V_lower"] - exp_v) < 1e-6
    assert rd["activated"] is True and rd["certified"] is True and rd["dual_gap"] <= 1e-8

    # Theorem 2 TV bounds
    wg = float((rd["g"].max() - rd["g"].min()).item())
    d_tv = rd["tv_vs_p"]
    assert cfg.gamma / wg - 1e-12 <= d_tv <= min(1.0, math.sqrt(cfg.kappa / 2.0), cfg.beta * wg / 4.0) + 1e-12

    return {"pi1": pi1, "q1": q1, "kl": rd["kl_vs_p"], "V": rd["V_lower"], "dual_gap": rd["dual_gap"]}


def _build_ref_h_np(
    pi_np: np.ndarray,
    a_np: np.ndarray,
    c_np: np.ndarray,
    rbar_np: np.ndarray,
    rexact_np: np.ndarray,
    cfg: RCDv2Config,
) -> np.ndarray:
    """Build constraint matrix h(l) <= 0 independently from 05 §6.2 in NumPy float64."""
    mu_a = float(np.dot(pi_np, a_np))
    mu_c = float(np.dot(pi_np, c_np))
    mu_rb = float(np.dot(pi_np, rbar_np))
    mu_re = float(np.dot(pi_np, rexact_np))
    cols = [
        (1.0 - float(cfg.eps_a)) * mu_a - a_np,
        (mu_c - float(cfg.eps_c)) - c_np,
    ]
    if cfg.enforce_exposure_constraints:
        cols.extend([
            rbar_np - (mu_rb + float(cfg.eps_r)),
            rexact_np - (mu_re + float(cfg.eps_r)),
        ])
    return np.stack(cols, axis=-1)


def verify_solvers_vs_primal() -> dict[str, Any]:
    """Compare Batched Newton vs §6.2 Reference PGD vs direct SciPy SLSQP primal solver (+ CUDA parity)."""
    rng = Random(9911)
    max_obj_diff = 0.0
    max_q_l1_diff = 0.0
    max_gap_act = 0.0
    max_primal_viol = 0.0
    max_h_diff = 0.0
    n_cases = 0
    slsqp_converged = 0
    pgd_certified_count = 0
    pgd_bracket_checked = 0

    def run_case(
        log_pi: torch.Tensor,
        g: torch.Tensor,
        a: torch.Tensor,
        c: torch.Tensor,
        rbar: torch.Tensor,
        rexact: torch.Tensor,
        cfg: RCDv2Config,
        *,
        check_pgd: bool = True,
    ) -> dict[str, Any]:
        nonlocal max_obj_diff, max_q_l1_diff, max_gap_act, max_primal_viol, max_h_diff, n_cases, slsqp_converged, pgd_certified_count, pgd_bracket_checked
        n_cases += 1
        pi = torch.exp(log_pi)
        pi = pi / pi.sum()
        log_pi_n = torch.log(pi.clamp_min(1e-323))
        bat = solve_rcd_v2_dual_batch(
            log_pi=log_pi_n.unsqueeze(0),
            pi=pi.unsqueeze(0),
            g=g.unsqueeze(0),
            a=a.unsqueeze(0),
            c=c.unsqueeze(0),
            rbar=rbar.unsqueeze(0),
            rexact=rexact.unsqueeze(0),
            config=cfg,
        )
        assert bool(bat["certified"][0].item()), f"Expected certified, got {bat['skip_reasons'][0]}"
        q_bat = bat["q"][0].numpy()
        h_ref_np = _build_ref_h_np(
            pi.numpy(), a.numpy(), c.numpy(), rbar.numpy(), rexact.numpy(), cfg
        )
        max_h_diff = max(max_h_diff, float(np.abs(h_ref_np - bat["h"][0].numpy()).max()))
        assert max_h_diff < 1e-13, max_h_diff
        slp = _solve_primal_simplex_slsqp(
            pi_np=pi.numpy(),
            g_np=g.numpy(),
            h_np=h_ref_np,
            beta=cfg.beta,
            kappa=cfg.kappa,
        )
        mu_g = float((pi * g).sum().item())
        f_bat = mu_g + float(bat["V_lower"][0].item()) if bool(bat["activated"][0].item()) else mu_g
        if slp["success"]:
            slsqp_converged += 1
            v_slp = slp["F"] - mu_g
            if v_slp >= cfg.gamma + 1e-4:
                assert bool(bat["activated"][0].item())
                max_obj_diff = max(max_obj_diff, abs(f_bat - slp["F"]))
                max_q_l1_diff = max(max_q_l1_diff, float(np.abs(q_bat - slp["q"]).sum()))
            elif v_slp <= cfg.gamma - 1e-4:
                assert not bool(bat["activated"][0].item())

        if bool(bat["activated"][0].item()):
            max_gap_act = max(max_gap_act, float(bat["dual_gap"][0].item()))
            max_primal_viol = max(max_primal_viol, float(bat["primal_viol"][0].item()))
            assert float(bat["dual_gap"][0].item()) <= cfg.dual_gap_tol
            assert float(bat["primal_viol"][0].item()) <= 1e-12

        if check_pgd:
            pgd = solve_rcd_v2_dual_pgd_reference(
                log_pi=log_pi_n, g=g, a=a, c=c, rbar=rbar, rexact=rexact, config=cfg, max_iters=1500
            )
            if pgd["certified"]:
                pgd_certified_count += 1
                assert pgd["activated"] == bool(bat["activated"][0].item())
                if pgd["activated"]:
                    max_q_l1_diff = max(max_q_l1_diff, float((pgd["q"] - bat["q"][0]).abs().sum().item()))
            else:
                pgd_bracket_checked += 1
                bat_vl = float(bat["V_lower"][0].item()) if bool(bat["activated"][0].item()) else 0.0
                bat_vu = float(bat["V_upper"][0].item())
                assert pgd["V_lower"] - 1e-12 <= bat_vl
                assert bat_vu <= pgd["V_upper"] + 1e-12
                pgd_warm = solve_rcd_v2_dual_pgd_reference(
                    log_pi=log_pi_n,
                    g=g,
                    a=a,
                    c=c,
                    rbar=rbar,
                    rexact=rexact,
                    config=cfg,
                    x_init=bat["duals"][0],
                    max_iters=5,
                )
                assert pgd_warm["certified"] and pgd_warm["iters"] <= 2
                assert pgd_warm["activated"] == bool(bat["activated"][0].item())
                if pgd_warm["activated"]:
                    max_q_l1_diff = max(max_q_l1_diff, float((pgd_warm["q"] - bat["q"][0]).abs().sum().item()))
        return bat

    cfg_std = RCDv2Config()
    # 1. Randomized realistic problems (including no-exposure 2x2 mode)
    for idx in range(36):
        n = rng.choice([3, 6, 12, 20])
        logits = torch.tensor([rng.uniform(-4.0, 2.0) for _ in range(n)], dtype=torch.float64)
        log_pi = torch.log_softmax(logits, dim=-1)
        a = torch.tensor([rng.uniform(0.05, 1.0) for _ in range(n)], dtype=torch.float64)
        g = torch.tensor([rng.uniform(0.0, float(a[j].item()) ** 2) for j in range(n)], dtype=torch.float64)
        c = torch.tensor([rng.uniform(0.2, 4.0) for _ in range(n)], dtype=torch.float64)
        rbar = torch.tensor([rng.uniform(0.0, 0.35) for _ in range(n)], dtype=torch.float64)
        rexact = torch.tensor([rng.uniform(0.0, float(rbar[j].item())) for j in range(n)], dtype=torch.float64)
        cfg = RCDv2Config(enforce_exposure_constraints=(idx % 4 != 0))
        run_case(log_pi, g, a, c, rbar, rexact, cfg, check_pgd=(idx < 10))

    # 2. Targeted individual-constraint-binding tests (A, C, R+, R0, kappa)
    base_lp = torch.log_softmax(torch.tensor([2.0, 0.0, -1.5], dtype=torch.float64), dim=-1)
    # Binding A: high-g lead has low a
    run_case(base_lp, torch.tensor([0.0, 0.9, 0.1], dtype=torch.float64),
             torch.tensor([0.95, 0.05, 0.95], dtype=torch.float64),
             torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64),
             torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), cfg_std)
    # Binding C: high-g lead has low c
    run_case(base_lp, torch.tensor([0.0, 0.9, 0.2], dtype=torch.float64),
             torch.ones(3, dtype=torch.float64),
             torch.tensor([2.0, 0.2, 1.8], dtype=torch.float64),
             torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), cfg_std)
    # Binding R+: high-g lead has high rbar while rexact stays flat
    run_case(base_lp, torch.tensor([0.0, 0.9, 0.2], dtype=torch.float64),
             torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64),
             torch.tensor([0.0, 0.25, 0.01], dtype=torch.float64),
             torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64), cfg_std)
    # Binding R0: high-g lead has high rexact
    run_case(base_lp, torch.tensor([0.0, 0.9, 0.2], dtype=torch.float64),
             torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64),
             torch.tensor([0.0, 0.005, 0.0], dtype=torch.float64),
             torch.tensor([0.0, 0.25, 0.0], dtype=torch.float64), cfg_std)

    # 3. Underflowing pi_j (< 1e-350, log_pi = -900)
    lp_under = torch.log_softmax(torch.tensor([0.0, -900.0, -10.0], dtype=torch.float64), dim=-1)
    bat_under = solve_rcd_v2_dual_batch(
        log_pi=lp_under.unsqueeze(0),
        pi=torch.exp(lp_under).unsqueeze(0),
        g=torch.tensor([[0.0, 1.0, 0.8]], dtype=torch.float64),
        a=torch.ones((1, 3), dtype=torch.float64),
        c=torch.ones((1, 3), dtype=torch.float64),
        rbar=torch.zeros((1, 3), dtype=torch.float64),
        rexact=torch.zeros((1, 3), dtype=torch.float64),
        config=cfg_std,
    )
    assert bool(bat_under["certified"][0].item())
    assert torch.isfinite(bat_under["q"]).all()

    # 4. CPU vs CUDA parity if available
    cuda_checked = bool(torch.cuda.is_available())
    cuda_diff: float | None = None
    if cuda_checked:
        logits_b = torch.randn((8, 12), dtype=torch.float64, generator=torch.Generator().manual_seed(7))
        lp_b = torch.log_softmax(logits_b, dim=-1)
        pi_b = torch.exp(lp_b)
        a_b = torch.rand((8, 12), dtype=torch.float64, generator=torch.Generator().manual_seed(8))
        g_b = (a_b ** 2) * torch.rand((8, 12), dtype=torch.float64, generator=torch.Generator().manual_seed(9))
        c_b = 0.5 + torch.rand((8, 12), dtype=torch.float64, generator=torch.Generator().manual_seed(10))
        rb_b = 0.2 * torch.rand((8, 12), dtype=torch.float64, generator=torch.Generator().manual_seed(11))
        re_b = rb_b * torch.rand((8, 12), dtype=torch.float64, generator=torch.Generator().manual_seed(12))
        res_cpu = solve_rcd_v2_dual_batch(log_pi=lp_b, pi=pi_b, g=g_b, a=a_b, c=c_b, rbar=rb_b, rexact=re_b, config=cfg_std)
        res_gpu = solve_rcd_v2_dual_batch(
            log_pi=lp_b.cuda(), pi=pi_b.cuda(), g=g_b.cuda(), a=a_b.cuda(),
            c=c_b.cuda(), rbar=rb_b.cuda(), rexact=re_b.cuda(), config=cfg_std,
        )
        cuda_diff = float((res_cpu["q"] - res_gpu["q"].cpu()).abs().max().item())
        assert cuda_diff < 1e-10, cuda_diff

    assert slsqp_converged == n_cases, f"Only {slsqp_converged}/{n_cases} SLSQP cases converged"
    assert pgd_certified_count >= 5, pgd_certified_count
    assert max_obj_diff < 1e-6, max_obj_diff
    assert max_q_l1_diff < 5e-4, max_q_l1_diff
    assert max_gap_act <= cfg_std.dual_gap_tol, max_gap_act
    assert max_primal_viol <= 1e-12, max_primal_viol

    return {
        "n_cases": n_cases,
        "slsqp_converged": slsqp_converged,
        "pgd_certified": pgd_certified_count,
        "pgd_warm_checked": pgd_bracket_checked,
        "max_obj_diff": max_obj_diff,
        "max_q_l1_diff": max_q_l1_diff,
        "max_gap_act": max_gap_act,
        "max_primal_viol": max_primal_viol,
        "max_h_diff": max_h_diff,
        "cuda_checked": cuda_checked,
        "cuda_q_max_diff": cuda_diff,
    }


def verify_edge_cases_and_certification() -> dict[str, Any]:
    """Verify edge cases and fail-closed uncertified behavior at exact threshold V == gamma."""
    rt = build_binary_role_table(vocab_size=10, stop_token_ids=(9,), mask_token_id=8, fmt_token_ids=(7,), device="cpu")
    cfg = RCDv2Config()

    def make_probs(rows: list[dict[int, float]]) -> torch.Tensor:
        t = torch.zeros((1, len(rows), 10), dtype=torch.float64)
        for j, d in enumerate(rows):
            for k, v in d.items():
                t[0, j, k] = v
        return t

    # Edge cases that must safely fall back to P (not activated, certified=True)
    edge_configs = [
        ("all_stop", make_probs([{9: 1.0}] * 4), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
        ("all_fmt", make_probs([{7: 1.0}] * 4), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
        ("no_lex", make_probs([{7: 0.5, 9: 0.5}] * 4), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
        ("b_zero_committed_stop", make_probs([{0: 0.5, 1: 0.5}] * 4), torch.tensor([[9, 8, 8, 8]]), torch.tensor([[False, True, True, True]])),
        ("all_leads_behind_b1", make_probs([{0: 1.0}, {9: 1.0}, {0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}]), torch.tensor([[0, 9, 8, 8, 8]]), torch.tensor([[False, False, True, True, True]])),
        ("masked_lex_behind_b_ignored", make_probs([{0: 1.0}, {9: 1.0}, {0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}]), torch.tensor([[8, 9, 8, 8]]), torch.tensor([[True, False, True, True]])),
        ("multi_stop_before_comm_lex", make_probs([{9: 0.9, 0: 0.1}, {9: 0.9, 0: 0.1}, {0: 1.0}, {9: 0.9, 0: 0.1}]), torch.tensor([[8, 8, 0, 8]]), torch.tensor([[True, True, False, True]])),
        ("equal_conf", make_probs([{0: 1.0}, {1: 1.0}, {2: 1.0}, {3: 1.0}]), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
    ]
    for name, pr, tok, msk in edge_configs:
        mp = pr.max(dim=-1).values
        res = select_rcd_v2_positions_batch(
            max_prob=mp, sample_probs=pr, gen_tokens=tok, gen_mask=msk,
            role_table=rt, k_per_row=2, step_idx=0, total_steps=32, config=cfg,
        )
        assert not bool(res["metrics"]["activated"][0].item()), name
        assert bool(res["metrics"]["certified"][0].item()), name
        assert not bool(res["metrics"]["uncertified"][0].item()), name

    # Crafted fail-closed uncertified test (free solution violates kappa so dual solver runs,
    # and tiny gap tolerance / limited budget leaves dual_gap > tol -> must fail closed as uncertified)
    pi_pair = torch.tensor([0.9, 0.1], dtype=torch.float64)
    lp_pair = torch.log(pi_pair)
    g_pair = torch.tensor([0.0, 1.0], dtype=torch.float64)
    cfg_unc = RCDv2Config(beta=8.0, kappa=0.75, gamma=0.005, dual_gap_tol=1e-20, max_dual_iters=1, pgd_fallback_iters=0)
    res_unc = solve_rcd_v2_dual_batch(
        log_pi=lp_pair.unsqueeze(0),
        pi=pi_pair.unsqueeze(0),
        g=g_pair.unsqueeze(0),
        a=torch.ones((1, 2), dtype=torch.float64),
        c=torch.ones((1, 2), dtype=torch.float64),
        rbar=torch.zeros((1, 2), dtype=torch.float64),
        rexact=torch.zeros((1, 2), dtype=torch.float64),
        config=cfg_unc,
        use_scipy_fallback=False,
    )
    assert not bool(res_unc["activated"][0].item())
    assert not bool(res_unc["certified"][0].item())
    assert bool(res_unc["uncertified"][0].item())
    assert torch.allclose(res_unc["q"][0], pi_pair, atol=1e-14)

    # T4: Sub-ULP near-gamma counterexamples from Astra P0.5 (80-digit Decimal resolution)
    pi_sym = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    lp_sym = torch.log(pi_sym)
    for x_val, exp_act, exp_reason in (
        (0.07118301194944712, False, "v_free_below_gamma"),
        (0.07118301194944718, True, "activated_free"),
    ):
        res_dec = solve_rcd_v2_dual_batch(
            log_pi=lp_sym,
            pi=pi_sym,
            g=torch.tensor([[0.0, x_val]], dtype=torch.float64),
            a=torch.tensor([[0.4, 0.4]], dtype=torch.float64),
            c=torch.tensor([[0.6, 0.6]], dtype=torch.float64),
            rbar=torch.zeros((1, 2), dtype=torch.float64),
            rexact=torch.zeros((1, 2), dtype=torch.float64),
            config=cfg,
        )
        assert bool(res_dec["certified"][0].item()), (x_val, res_dec["skip_reasons"][0])
        assert bool(res_dec["activated"][0].item()) is exp_act, (x_val, res_dec["activated"][0].item())
        assert res_dec["skip_reasons"][0] == exp_reason, res_dec["skip_reasons"][0]

    return {"edge_cases": len(edge_configs), "straddle_reason": res_unc["skip_reasons"][0]}


def verify_theorem4_small_tree() -> dict[str, Any]:
    """Exact trajectory tree enumeration verifying Theorem 4 (05 §7.1) and Proposition 5 (05 §7.2)."""
    # 2 positions, 2 steps (k=1 each step), vocab={0:LEX_A, 1:LEX_B, 2:FMT, 3:STOP, 4:MASK}
    rt = build_binary_role_table(vocab_size=5, stop_token_ids=(3,), mask_token_id=4, fmt_token_ids=(2,), device="cpu")
    cfg = RCDv2Config(window_mode="early_quarter")  # T=2 -> ceil(2/4)=1 -> step 0 is in window

    # State-dependent deterministic logits/probs given current canvas (t0, t1)
    def step_probs_and_m(canvas: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.zeros((1, 2, 5), dtype=torch.float64)
        m = torch.zeros((1, 2), dtype=torch.float64)
        if canvas == (4, 4):
            # Step 0: pos 0 = "The" (LEX_A=1.0), pos 1 = balanced LEX_A/LEX_B (0.5, 0.5)
            p[0, 0, 0] = 1.0
            p[0, 1, 0] = 0.5
            p[0, 1, 1] = 0.5
            m[0, 0] = 0.90
            m[0, 1] = 0.25
        else:
            # Step 1: remaining masked position gets LEX_A (0.65) or LEX_B (0.25) or STOP (0.10)
            for pos in range(2):
                if canvas[pos] == 4:
                    p[0, pos, 0] = 0.65
                    p[0, pos, 1] = 0.25
                    p[0, pos, 3] = 0.10
                    m[0, pos] = 0.65
                else:
                    p[0, pos, canvas[pos]] = 1.0
                    m[0, pos] = 1.0
        return p, m

    def enumerate_trajectories(intervention_enable: bool) -> dict[tuple[int, int, int, int], float]:
        cfg_run = RCDv2Config(window_mode="early_quarter", intervention_enable=intervention_enable)
        # Key: (pos0, tok0, pos1, tok1) -> probability
        traj_probs: dict[tuple[int, int, int, int], float] = {}
        c0 = (4, 4)
        p0, m0 = step_probs_and_m(c0)
        res0 = select_rcd_v2_positions_batch(
            max_prob=m0,
            sample_probs=p0,
            gen_tokens=torch.tensor([list(c0)], dtype=torch.long),
            gen_mask=torch.tensor([[True, True]], dtype=torch.bool),
            role_table=rt,
            k_per_row=1,
            step_idx=0,
            total_steps=2,
            used_intervention=[False],
            config=cfg_run,
            return_distributions=True,
        )
        rd0 = res0["row_details"][0]
        q0 = rd0["q"].tolist()
        used1 = bool(res0["used_intervention_next"][0].item())
        for pos0 in range(2):
            if q0[pos0] == 0.0:
                continue
            for tok0 in range(4):
                pt0 = float(p0[0, pos0, tok0].item())
                if pt0 == 0.0:
                    continue
                c1_list = list(c0)
                c1_list[pos0] = tok0
                c1 = (c1_list[0], c1_list[1])
                pos1 = 1 - pos0
                p1, m1 = step_probs_and_m(c1)
                # Step 1 has k=1, M=1 -> only one choice pos1
                res1 = select_rcd_v2_positions_batch(
                    max_prob=m1,
                    sample_probs=p1,
                    gen_tokens=torch.tensor([list(c1)], dtype=torch.long),
                    gen_mask=torch.tensor([[c1[0] == 4, c1[1] == 4]], dtype=torch.bool),
                    role_table=rt,
                    k_per_row=1,
                    step_idx=1,
                    total_steps=2,
                    used_intervention=[used1],
                    config=cfg_run,
                    return_distributions=True,
                )
                assert not res1["row_details"][0]["activated"]  # max-once & outside window
                for tok1 in range(4):
                    pt1 = float(p1[0, pos1, tok1].item())
                    if pt1 == 0.0:
                        continue
                    traj_probs[(pos0, tok0, pos1, tok1)] = q0[pos0] * pt0 * pt1
        return traj_probs, rd0

    traj_p, rd_p = enumerate_trajectories(False)
    traj_q, rd_q = enumerate_trajectories(True)
    assert abs(sum(traj_p.values()) - 1.0) < 1e-12
    assert abs(sum(traj_q.values()) - 1.0) < 1e-12
    assert rd_q["activated"] is True

    # Outcome map y(traj): "group_A" if token 0 == 0 and token 1 == 0, "group_B" if token 1 == 1, else "other"
    def outcome(t: tuple[int, int, int, int]) -> str:
        pos0, tok0, pos1, tok1 = t
        final = [0, 0]
        final[pos0] = tok0
        final[pos1] = tok1
        if final[0] == 3 or final[1] == 3:
            return "stopped"
        if final[1] == 1:
            return "group_B"
        return "group_A"

    all_trajs = set(traj_p) | set(traj_q)
    kl_traj = sum(traj_q[t] * math.log(traj_q[t] / traj_p[t]) for t in all_trajs if traj_q.get(t, 0.0) > 0.0)
    tv_traj = 0.5 * sum(abs(traj_q.get(t, 0.0) - traj_p.get(t, 0.0)) for t in all_trajs)

    # Exact RHS of Theorem 4 at H_0 (always activates at step 0 here, sigma=0)
    assert abs(kl_traj - rd_q["kl_vs_p"]) < 1e-12
    assert abs(tv_traj - rd_q["tv_vs_p"]) < 1e-12

    pi0 = rd_q["pi"].tolist()
    q0 = rd_q["q"].tolist()
    d0 = rd_q["tv_vs_p"]
    max_thm4_outcome_err = 0.0
    for y_name in ("group_A", "group_B", "stopped"):
        p_y = sum(prob for t, prob in traj_p.items() if outcome(t) == y_name)
        q_y = sum(prob for t, prob in traj_q.items() if outcome(t) == y_name)
        # Conditional K_y(j, H_0) under P
        ky_j = [0.0, 0.0]
        for j in range(2):
            ky_j[j] = sum(prob for t, prob in traj_p.items() if t[0] == j and outcome(t) == y_name) / pi0[j]
        ky_plus = sum(max(0.0, q0[j] - pi0[j]) / d0 * ky_j[j] for j in range(2))
        ky_minus = sum(max(0.0, pi0[j] - q0[j]) / d0 * ky_j[j] for j in range(2))
        rhs = d0 * (ky_plus - ky_minus)
        max_thm4_outcome_err = max(max_thm4_outcome_err, abs((q_y - p_y) - rhs))
        assert abs(q_y - p_y) <= tv_traj + 1e-12

    # Random stopping-time tree (sigma in {1, inf}): 3 positions, total_steps=8 (window_end=2)
    def rand_sigma_probs_and_m(canvas: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.zeros((1, 3, 5), dtype=torch.float64)
        m = torch.zeros((1, 3), dtype=torch.float64)
        n_masked = sum(1 for v in canvas if v == 4)
        if n_masked == 3:
            # Step 0: g = 0 everywhere -> no activation at step 0
            p[0, 0, 0], p[0, 0, 2], m[0, 0] = 0.90, 0.10, 0.90
            p[0, 1, 0], p[0, 1, 2], m[0, 1] = 0.10, 0.90, 0.10
            p[0, 2, 0], p[0, 2, 2], m[0, 2] = 0.10, 0.90, 0.10
        elif n_masked == 2:
            # Step 1: activate (sigma=1) iff step 0 wrote LEX_A (tok 0); skip (sigma=inf) if FMT (tok 2)
            has_lex0 = any(v == 0 for v in canvas)
            masked_pos = [j for j, v in enumerate(canvas) if v == 4]
            for idx_pos, pos in enumerate(masked_pos):
                if has_lex0 and idx_pos == 1:
                    p[0, pos, 0], p[0, pos, 1], m[0, pos] = 0.50, 0.50, 0.25
                else:
                    p[0, pos, 0], p[0, pos, 2], m[0, pos] = 0.95, 0.05, 0.95
            for pos in range(3):
                if canvas[pos] != 4:
                    p[0, pos, canvas[pos]] = 1.0
                    m[0, pos] = 1.0
        else:
            for pos in range(3):
                if canvas[pos] == 4:
                    p[0, pos, 0], p[0, pos, 1], p[0, pos, 3], m[0, pos] = 0.55, 0.35, 0.10, 0.55
                else:
                    p[0, pos, canvas[pos]] = 1.0
                    m[0, pos] = 1.0
        return p, m

    def enum_rand_sigma_tree(intervention_enable: bool) -> tuple[dict[tuple[int, int, int], float], dict[tuple[int, int, int], dict[str, Any]]]:
        cfg_r = RCDv2Config(window_mode="early_quarter", intervention_enable=intervention_enable)
        traj: dict[tuple[int, int, int], float] = {}
        h1_records: dict[tuple[int, int, int], dict[str, Any]] = {}
        c0 = (4, 4, 4)
        p0, m0 = rand_sigma_probs_and_m(c0)
        res0 = select_rcd_v2_positions_batch(
            max_prob=m0, sample_probs=p0,
            gen_tokens=torch.tensor([list(c0)], dtype=torch.long),
            gen_mask=torch.tensor([[True, True, True]], dtype=torch.bool),
            role_table=rt, k_per_row=1, step_idx=0, total_steps=8,
            used_intervention=[False], config=cfg_r, return_distributions=True,
        )
        rd0 = res0["row_details"][0]
        assert not rd0["activated"]
        q0_vec = rd0["q"].tolist()
        for pos0 in range(3):
            for tok0 in (0, 2):
                pt0 = float(p0[0, pos0, tok0].item())
                if pt0 == 0.0:
                    continue
                c1_l = list(c0)
                c1_l[pos0] = tok0
                c1 = (c1_l[0], c1_l[1], c1_l[2])
                p1, m1 = rand_sigma_probs_and_m(c1)
                res1 = select_rcd_v2_positions_batch(
                    max_prob=m1, sample_probs=p1,
                    gen_tokens=torch.tensor([list(c1)], dtype=torch.long),
                    gen_mask=torch.tensor([[v == 4 for v in c1]], dtype=torch.bool),
                    role_table=rt, k_per_row=1, step_idx=1, total_steps=8,
                    used_intervention=[False], config=cfg_r, return_distributions=True,
                )
                rd1 = res1["row_details"][0]
                h1_records[c1] = {"prob_p": q0_vec[pos0] * pt0, "rd": rd1, "pos0": pos0, "tok0": tok0}
                masked1 = rd1["lead_mask_pos"].tolist()
                q1_vec = rd1["q"].tolist()
                for local_j, pos1 in enumerate(masked1):
                    for tok1 in (0, 1, 2):
                        pt1 = float(p1[0, pos1, tok1].item())
                        if pt1 == 0.0:
                            continue
                        c2_l = list(c1)
                        c2_l[pos1] = tok1
                        c2 = (c2_l[0], c2_l[1], c2_l[2])
                        pos2 = [j for j in range(3) if c2[j] == 4][0]
                        p2, _ = rand_sigma_probs_and_m(c2)
                        for tok2 in (0, 1, 3):
                            pt2 = float(p2[0, pos2, tok2].item())
                            if pt2 == 0.0:
                                continue
                            final = list(c2)
                            final[pos2] = tok2
                            key_t = (pos0 * 100 + tok0, pos1 * 100 + tok1, pos2 * 100 + tok2)
                            # Encode final canvas + step trace uniquely using final tokens & step order
                            traj[tuple(final) + (pos0, pos1)] = q0_vec[pos0] * pt0 * q1_vec[local_j] * pt1 * pt2
        return traj, h1_records

    r_traj_p, h1_p = enum_rand_sigma_tree(False)
    r_traj_q, h1_q = enum_rand_sigma_tree(True)
    assert abs(sum(r_traj_p.values()) - 1.0) < 1e-12
    assert abs(sum(r_traj_q.values()) - 1.0) < 1e-12

    all_r = set(r_traj_p) | set(r_traj_q)
    kl_rand = sum(r_traj_q[t] * math.log(r_traj_q[t] / r_traj_p[t]) for t in all_r if r_traj_q.get(t, 0.0) > 0.0)
    tv_rand = 0.5 * sum(abs(r_traj_q.get(t, 0.0) - r_traj_p.get(t, 0.0)) for t in all_r)

    rhs_kl_rand = sum(h1_p[c1]["prob_p"] * h1_q[c1]["rd"]["kl_vs_p"] for c1 in h1_q if h1_q[c1]["rd"]["activated"])
    rhs_tv_rand = sum(h1_p[c1]["prob_p"] * h1_q[c1]["rd"]["tv_vs_p"] for c1 in h1_q if h1_q[c1]["rd"]["activated"])
    assert any(h1_q[c1]["rd"]["activated"] for c1 in h1_q) and any(not h1_q[c1]["rd"]["activated"] for c1 in h1_q)
    assert abs(kl_rand - rhs_kl_rand) < 1e-12
    assert abs(tv_rand - rhs_tv_rand) < 1e-12

    def rand_outcome(t: tuple[int, int, int, int, int]) -> str:
        t0, t1, t2, _, _ = t
        for tok in (t0, t1, t2):
            if tok == 3:
                return "stopped"
            if tok == 1:
                return "group_B"
        return "group_A"

    for y_name in ("group_A", "group_B", "stopped"):
        py = sum(pr for tr, pr in r_traj_p.items() if rand_outcome(tr) == y_name)
        qy = sum(pr for tr, pr in r_traj_q.items() if rand_outcome(tr) == y_name)
        rhs_y = 0.0
        for c1, info_q in h1_q.items():
            rd1 = info_q["rd"]
            if not rd1["activated"]:
                continue
            d_h = rd1["tv_vs_p"]
            pi_h = rd1["pi"].tolist()
            q_h = rd1["q"].tolist()
            masked1 = rd1["lead_mask_pos"].tolist()
            pos0 = info_q["pos0"]
            p_h = h1_p[c1]["prob_p"]
            ky_plus = 0.0
            ky_minus = 0.0
            for lj, pos1 in enumerate(masked1):
                cond_prob = sum(
                    pr for tr, pr in r_traj_p.items()
                    if tr[3] == pos0 and tr[4] == pos1 and tr[pos0] == info_q["tok0"] and rand_outcome(tr) == y_name
                ) / (p_h * pi_h[lj])
                ky_plus += max(0.0, q_h[lj] - pi_h[lj]) / d_h * cond_prob
                ky_minus += max(0.0, pi_h[lj] - q_h[lj]) / d_h * cond_prob
            rhs_y += p_h * d_h * (ky_plus - ky_minus)
        max_thm4_outcome_err = max(max_thm4_outcome_err, abs((qy - py) - rhs_y))
        assert abs(qy - py) <= tv_rand + 1e-12

    # Proposition 5 check across random (p, q) and K
    rng = Random(55)
    max_prop5_viol = 0.0
    for _ in range(50):
        k_draws = rng.choice([2, 4, 8])
        p_g = [rng.uniform(0.02, 0.25) for _ in range(4)]
        q_g = [max(0.0, min(1.0, pg + rng.uniform(-0.02, 0.04))) for pg in p_g]
        fk_p = sum(1.0 - (1.0 - pg) ** k_draws for pg in p_g)
        fk_q = sum(1.0 - (1.0 - qg) ** k_draws for qg in q_g)
        lb = k_draws * sum((qg - pg) * ((1.0 - qg) ** (k_draws - 1)) for pg, qg in zip(p_g, q_g))
        ub = k_draws * sum((qg - pg) * ((1.0 - pg) ** (k_draws - 1)) for pg, qg in zip(p_g, q_g))
        max_prop5_viol = max(max_prop5_viol, lb - (fk_q - fk_p), (fk_q - fk_p) - ub)
        assert lb - 1e-12 <= (fk_q - fk_p) <= ub + 1e-12

    return {
        "kl_traj_err": max(abs(kl_traj - rd_q["kl_vs_p"]), abs(kl_rand - rhs_kl_rand)),
        "tv_traj_err": max(abs(tv_traj - rd_q["tv_vs_p"]), abs(tv_rand - rhs_tv_rand)),
        "max_thm4_outcome_err": max_thm4_outcome_err,
        "max_prop5_viol": max(0.0, max_prop5_viol),
    }


if __name__ == "__main__":
    s_res = verify_scores_and_moments()
    print(f"Signals & Table (§3.1): table_err={s_res['max_table_err']:.3e}, "
          f"prop3_viol={s_res['max_prop3_viol']:.3e}, noise_viol={s_res['max_noise_bound_viol']:.3e}, "
          f"cancel_rel_err={s_res['rel_cancel_err']:.3e}, three_draw_tail={s_res['three_draw_tail']:.5f}")

    dp_res = verify_dp_and_sampling_enumeration()
    print(f"DP & Enumeration: {dp_res['configs_checked']} configs, {dp_res['subsets_checked']} subsets, "
          f"dp_err={dp_res['max_dp_err']:.3e}, prop2_viol={dp_res['max_prop2_viol']:.3e}, "
          f"afull_viol={dp_res['max_afull_gap_viol']:.3e}, kl_err={dp_res['max_kl_id_err']:.3e}, "
          f"tv_err={dp_res['max_tv_id_err']:.3e}, hist_20k_err={dp_res['max_hist_err_20k']:.4f}")

    ex_res = verify_the_and_four_cities()
    print(f"Worked Example ('The' + 4 cities): pi1={ex_res['pi1']:.6f}, q1={ex_res['q1']:.6f}, "
          f"KL={ex_res['kl']:.6f}, V={ex_res['V']:.6f}, gap={ex_res['dual_gap']:.3e}")

    sol_res = verify_solvers_vs_primal()
    cuda_str = f"{sol_res['cuda_q_max_diff']:.3e}" if sol_res["cuda_checked"] else "N/A(no_cuda)"
    print(f"Solvers vs SLSQP Primal ({sol_res['slsqp_converged']}/{sol_res['n_cases']} converged, pgd_cert={sol_res['pgd_certified']}, pgd_warm={sol_res['pgd_warm_checked']}): obj_diff={sol_res['max_obj_diff']:.3e}, "
          f"q_l1_diff={sol_res['max_q_l1_diff']:.3e}, max_gap={sol_res['max_gap_act']:.3e}, "
          f"primal_viol={sol_res['max_primal_viol']:.3e}, h_diff={sol_res['max_h_diff']:.3e}, cuda_diff={cuda_str}")

    edge_res = verify_edge_cases_and_certification()
    print(f"Edge Cases & Fail-Closed: {edge_res['edge_cases']} edge configs ok, straddle={edge_res['straddle_reason']}")

    t4_res = verify_theorem4_small_tree()
    print(f"Theorem 4 & Prop. 5 Tree: kl_err={t4_res['kl_traj_err']:.3e}, tv_err={t4_res['tv_traj_err']:.3e}, "
          f"outcome_err={t4_res['max_thm4_outcome_err']:.3e}, prop5_viol={t4_res['max_prop5_viol']:.3e}")
