"""Comprehensive unit, mathematical audit, invariance, and integration tests for RCD v2."""

from __future__ import annotations

from itertools import combinations
import json
import math
from pathlib import Path
from random import Random
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.optimize import minimize as scipy_minimize
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import (  # noqa: E402
    _merge_stage2_telemetry,
    build_parser,
    compute_run_config_hash,
)
from src.block_order_sampler import generate_block_order_batch  # noqa: E402
from src.llada_sampler import generate_llada_batch, sample_candidates_and_rank_stats  # noqa: E402
from src.model_loader import generate_dream_batch  # noqa: E402
from src.rcd_sampler import (  # noqa: E402
    build_binary_role_table,
    compute_rcd_exposure,
    select_rcd_positions_batch,
)
from src.rcd_v2_sampler import (  # noqa: E402
    RCD_V2_VERSION,
    RCDv2Config,
    RCDv2TelemetryTracker,
    compute_rcd_v2_lead_dp,
    compute_rcd_v2_signals,
    compute_score_from_signals,
    select_rcd_v2_positions_batch,
    solve_rcd_v2_dual_batch,
    solve_rcd_v2_dual_pgd_reference,
)


def _solve_primal_slsqp(
    *,
    pi_np: np.ndarray,
    g_np: np.ndarray,
    h_np: np.ndarray,
    beta: float,
    kappa: float,
) -> tuple[np.ndarray, float, bool]:
    n = len(pi_np)
    alpha = 1.0 / float(beta)
    pi_s = np.maximum(pi_np, 1e-300)

    def neg_obj(q: np.ndarray) -> float:
        qp = np.maximum(q, 1e-300)
        return -(float(np.dot(q, g_np)) - alpha * float(np.sum(qp * np.log(qp / pi_s))))

    def neg_jac(q: np.ndarray) -> np.ndarray:
        qp = np.maximum(q, 1e-300)
        return -(g_np - alpha * (np.log(qp / pi_s) + 1.0))

    cons: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda q: float(np.sum(q) - 1.0), "jac": lambda q: np.ones(n)},
        {
            "type": "ineq",
            "fun": lambda q: float(kappa - np.sum(np.maximum(q, 1e-300) * np.log(np.maximum(q, 1e-300) / pi_s))),
            "jac": lambda q: -(np.log(np.maximum(q, 1e-300) / pi_s) + 1.0),
        },
    ]
    for m_idx in range(h_np.shape[1]):
        hm = h_np[:, m_idx]
        cons.append({"type": "ineq", "fun": (lambda q, v=hm: float(-np.dot(q, v))), "jac": (lambda q, v=hm: -v)})

    res = scipy_minimize(
        neg_obj,
        pi_np.copy(),
        method="SLSQP",
        jac=neg_jac,
        bounds=[(1e-15, 1.0)] * n,
        constraints=cons,
        options={"ftol": 1e-13, "maxiter": 600},
    )
    q_opt = np.maximum(res.x, 0.0)
    q_opt = q_opt / np.sum(q_opt)
    return q_opt, -float(neg_obj(q_opt)), bool(res.success)


def test_rcd_v2_signals_table_and_cancellation_stability() -> None:
    rt = build_binary_role_table(
        vocab_size=110, stop_token_ids=(109,), mask_token_id=108, fmt_token_ids=(105, 106, 107), device="cpu"
    )
    rows = [
        ({0: 1.0}, 1.0, 0.0),
        ({0: 0.5, 1: 0.5}, 1.0, 1.0),
        ({0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}, 1.0, math.sqrt(3.0 / 8.0)),
        ({i: 0.01 for i in range(100)}, 1.0, math.sqrt(8.0 * 99.0 / (100.0 ** 3))),
        ({0: 0.7, **{i: 0.01 for i in range(1, 31)}}, 1.0, math.sqrt(8.0 * ((0.7 ** 2 + 30 * 0.01 ** 2) ** 2 - (0.7 ** 4 + 30 * 0.01 ** 4)))),
        ({0: 0.1, 1: 0.1, 109: 0.8}, 0.2, 0.04),
        ({10: 0.5, 11: 0.5}, 1.0, 1.0),
    ]
    probs = torch.zeros((1, len(rows) + 2, 110), dtype=torch.float64)
    for idx, (dist, _, _) in enumerate(rows):
        for tid, val in dist.items():
            probs[0, idx, tid] = val
    # Dominance cancellation stress case and behind-boundary case
    probs[0, len(rows), 0] = 1.0 - 1e-8
    probs[0, len(rows), 1] = 1e-8
    probs[0, len(rows) + 1, 0:2] = 0.5

    sig_chunked = compute_rcd_v2_signals(probs, rt, chunk_size=2)
    sig_full = compute_rcd_v2_signals(probs, rt, chunk_size=1024)
    for key in ("e", "ell", "c2", "c3", "c4", "pair_sum", "three_draw_sum"):
        assert torch.allclose(sig_chunked[key], sig_full[key], atol=1e-15, rtol=1e-15)

    before_b = torch.ones((1, len(rows) + 2), dtype=torch.bool)
    before_b[0, len(rows) + 1] = False

    g = compute_score_from_signals(sig_chunked, before_b, "g")[0]
    g2 = compute_score_from_signals(sig_chunked, before_b, "g2")[0]
    td = compute_score_from_signals(sig_chunked, before_b, "three_draw")[0]
    a = compute_score_from_signals(sig_chunked, before_b, "a")[0]

    for idx, (dist, exp_a, exp_g) in enumerate(rows):
        ga, gg, gg2 = float(a[idx].item()), float(g[idx].item()), float(g2[idx].item())
        assert abs(ga - exp_a) < 1e-12
        assert abs(gg - exp_g) < 1e-12
        assert abs(gg2 - gg ** 2) < 1e-12
        assert 0.0 <= gg
        assert gg <= ga ** 2 + 1e-14
        assert ga <= 1.0 + 1e-14
        lex_ps = sorted((v for k, v in dist.items() if k < 105), reverse=True)
        if len(lex_ps) >= 2:
            x1, x2 = lex_ps[0], lex_ps[1]
            u_tail = sum(p ** 2 for p in lex_ps[1:])
            b1 = 16.0 * (x1 ** 2 * u_tail + 0.5 * u_tail ** 2)
            b2 = 16.0 * (exp_a ** 2) * u_tail
            b3 = 16.0 * (exp_a ** 2) * (exp_a - x1) * x2
            assert gg2 <= b1 + 1e-14
            assert b1 <= b2 + 1e-14
            assert b2 <= b3 + 1e-14

    assert abs(float(td[4].item()) - 0.59988) < 1e-12
    assert float(g[len(rows) + 1].item()) == 0.0
    assert float(a[len(rows) + 1].item()) == 0.0

    exact_cancel = 4.0 * (1.0 - 1e-8) * 1e-8
    assert abs(float(g[len(rows)].item()) - exact_cancel) / exact_cancel < 1e-12


def test_rcd_v2_dp_exact_enumeration() -> None:
    rng = Random(4242)
    rt = build_binary_role_table(vocab_size=12, stop_token_ids=(11,), mask_token_id=10, fmt_token_ids=(9,), device="cpu")
    cfg = RCDv2Config()

    for n_m, k_eff in [(4, 0), (4, 1), (4, 2), (4, 4), (6, 1), (6, 3), (8, 1), (8, 4), (8, 8)]:
        seq_len = n_m + 2
        mask_pos = sorted(rng.sample(range(seq_len), n_m))
        gen_tokens = torch.zeros((1, seq_len), dtype=torch.long)
        gen_mask = torch.zeros((1, seq_len), dtype=torch.bool)
        for p in range(seq_len):
            if p in mask_pos:
                gen_tokens[0, p] = 10
                gen_mask[0, p] = True
            else:
                gen_tokens[0, p] = rng.choice([0, 9, 11])

        probs = torch.zeros((1, seq_len, 12), dtype=torch.float64)
        m_full = torch.zeros((1, seq_len), dtype=torch.float64)
        for p in mask_pos:
            raw = torch.tensor([rng.random() for _ in range(10)] + [0.0, rng.random()], dtype=torch.float64)
            raw = raw / raw.sum()
            probs[0, p] = raw
            m_full[0, p] = max(float(raw.max().item()), rng.uniform(0.2, 0.95))

        out = select_rcd_v2_positions_batch(
            max_prob=m_full, sample_probs=probs, gen_tokens=gen_tokens, gen_mask=gen_mask,
            role_table=rt, k_per_row=k_eff, step_idx=0, total_steps=32, config=cfg, return_distributions=True,
        )
        if k_eff == 0:
            assert len(out["selected_idx"][0]) == 0
            continue
        if k_eff == n_m:
            assert out["selected_idx"][0].tolist() == mask_pos
            continue

        sig = compute_rcd_v2_signals(probs, rt, gen_mask=gen_mask)
        exp = compute_rcd_exposure(gen_tokens, gen_mask, sig["e"], sig["ell"], rt)
        b_pos = int(exp["boundary_pos"][0].item())
        r_v = [float(exp["r"][0, p].item()) for p in mask_pos]
        e_v = [float(sig["e"][0, p].item()) for p in mask_pos]
        ell_v = [float(sig["ell"][0, p].item()) for p in mask_pos]
        f_v = [max(0.0, 1.0 - e_v[j] - ell_v[j]) for j in range(n_m)]
        a_v = [ell_v[j] if mask_pos[j] < b_pos else 0.0 for j in range(n_m)]
        m_v = [float(m_full[0, p].item()) for p in mask_pos]

        rd = out["row_details"][0]
        all_subs = list(combinations(range(n_m), k_eff))
        w_p = [sum(m_v[i] / cfg.tau - cfg.lam * r_v[i] for i in s) for s in all_subs]
        w_cp = [sum(m_v[i] / cfg.tau_ref for i in s) for s in all_subs]
        mx_p, mx_cp = max(w_p), max(w_cp)
        lz_p = mx_p + math.log(sum(math.exp(x - mx_p) for x in w_p))
        lz_cp = mx_cp + math.log(sum(math.exp(x - mx_cp) for x in w_cp))
        p_sub = [math.exp(x - lz_p) for x in w_p]
        p0_sub = [math.exp(x - lz_cp) for x in w_cp]

        n_lead = n_m - k_eff + 1
        pi_ex = [0.0] * n_lead
        c_ex = [0.0] * n_lead
        rb_ex = [0.0] * n_lead
        re_ex = [0.0] * n_lead
        af_ex = [0.0] * n_lead
        for ps, sub in zip(p_sub, all_subs):
            j0 = sub[0]
            pi_ex[j0] += ps
            c_ex[j0] += ps * sum(m_v[i] for i in sub)
            rb_ex[j0] += ps * sum(r_v[i] for i in sub)
            surv_e, r_ex_s = 1.0, 0.0
            surv_f, af_s = 1.0, 0.0
            for idx_s in sub:
                r_ex_s += r_v[idx_s] * surv_e
                surv_e *= (1.0 - e_v[idx_s])
                af_s += a_v[idx_s] * surv_f
                surv_f *= f_v[idx_s]
            re_ex[j0] += ps * r_ex_s
            af_ex[j0] += ps * af_s
        for j in range(n_lead):
            c_ex[j] /= pi_ex[j]
            rb_ex[j] /= pi_ex[j]
            re_ex[j] /= pi_ex[j]
            af_ex[j] /= pi_ex[j]

        assert abs(rd["logZ_p"] - lz_p) < 1e-11
        assert abs(rd["logZ_cp"] - lz_cp) < 1e-11
        assert torch.allclose(rd["pi"], torch.tensor(pi_ex, dtype=torch.float64), atol=1e-11)
        assert torch.allclose(rd["c"], torch.tensor(c_ex, dtype=torch.float64), atol=1e-11)
        assert torch.allclose(rd["rbar"], torch.tensor(rb_ex, dtype=torch.float64), atol=1e-11)
        assert torch.allclose(rd["rexact"], torch.tensor(re_ex, dtype=torch.float64), atol=1e-11)
        assert torch.allclose(rd["a_full"], torch.tensor(af_ex, dtype=torch.float64), atol=1e-11)

        q_vec = rd["q"].tolist()
        q_sub = [ps * (q_vec[sub[0]] / pi_ex[sub[0]]) for ps, sub in zip(p_sub, all_subs)]
        kl_sub_p = sum(qs * math.log(qs / ps) for qs, ps in zip(q_sub, p_sub) if qs > 0)
        kl_sub_cp = sum(qs * math.log(qs / p0s) for qs, p0s in zip(q_sub, p0_sub) if qs > 0)
        tv_sub_p = 0.5 * sum(abs(qs - ps) for qs, ps in zip(q_sub, p_sub))
        assert abs(kl_sub_p - rd["kl_vs_p"]) < 1e-11
        assert abs(kl_sub_cp - float(out["metrics"]["kl_vs_cp"][0].item())) < 1e-11
        assert abs(tv_sub_p - rd["tv_vs_p"]) < 1e-11


def test_rcd_v2_the_and_four_cities_worked_example() -> None:
    rt = build_binary_role_table(vocab_size=6, stop_token_ids=(5,), mask_token_id=4, device="cpu")
    probs = torch.zeros((1, 2, 6), dtype=torch.float64)
    probs[0, 0, 0] = 1.0
    probs[0, 1, 0:4] = 0.25
    max_prob = torch.tensor([[1.0, 0.25]], dtype=torch.float64)
    gen_tokens = torch.tensor([[4, 4]], dtype=torch.long)
    gen_mask = torch.ones((1, 2), dtype=torch.bool)
    cfg = RCDv2Config()

    out = select_rcd_v2_positions_batch(
        max_prob=max_prob, sample_probs=probs, gen_tokens=gen_tokens, gen_mask=gen_mask,
        role_table=rt, k_per_row=1, step_idx=0, total_steps=32, config=cfg, return_distributions=True,
    )
    rd = out["row_details"][0]
    exp_pi1 = 1.0 / (1.0 + math.exp(5.0))
    exp_q1 = exp_pi1 + 0.20
    exp_kl = exp_q1 * math.log(exp_q1 / exp_pi1) + (1.0 - exp_q1) * math.log((1.0 - exp_q1) / (1.0 - exp_pi1))
    exp_dg = 0.20 * math.sqrt(3.0 / 8.0)
    exp_v = exp_dg - exp_kl / 8.0

    assert abs(float(rd["pi"][1].item()) - exp_pi1) < 1e-12
    assert abs(float(rd["q"][1].item()) - exp_q1) < 1e-7
    assert abs(float(rd["kl_vs_p"]) - exp_kl) < 1e-6
    assert abs(rd["delta_g"] - exp_dg) < 1e-6
    assert abs(rd["V_lower"] - exp_v) < 1e-6
    assert rd["activated"] and rd["certified"] and rd["dual_gap"] <= 1e-8

    # T2: Conditioned on city slot selection, committed canvas tokens at pos 1 stay uniform 0.25 each
    n_city_draws = 4000
    probs_c = probs.expand(n_city_draws, 2, 6).contiguous()
    mp_c = max_prob.expand(n_city_draws, 2)
    gt_c = torch.full((n_city_draws, 2), 4, dtype=torch.long)
    gm_c = torch.ones((n_city_draws, 2), dtype=torch.bool)
    x0_city = torch.multinomial(
        probs_c.view(-1, 6), num_samples=1, generator=torch.Generator().manual_seed(9)
    ).view(n_city_draws, 2)
    sel_city = select_rcd_v2_positions_batch(
        max_prob=mp_c, sample_probs=probs_c, gen_tokens=gt_c, gen_mask=gm_c,
        role_table=rt, k_per_row=1, step_idx=0, total_steps=32, config=cfg,
        generator=torch.Generator().manual_seed(17),
    )
    canvas = torch.where(sel_city["selected_mask"], x0_city, gt_c)
    picked_pos1 = sel_city["selected_mask"][:, 1]
    assert int(picked_pos1.sum().item()) > 500
    freqs = torch.bincount(canvas[picked_pos1, 1], minlength=4)[:4].double() / float(picked_pos1.sum().item())
    assert torch.all((freqs - 0.25).abs() < 0.04)


def test_rcd_v2_dual_solvers_vs_primal_simplex_and_edge_cases() -> None:
    cfg = RCDv2Config()
    base_lp = torch.log_softmax(torch.tensor([2.0, 0.0, -1.5], dtype=torch.float64), dim=-1)
    cases = [
        # Binding A
        (base_lp, torch.tensor([0.0, 0.9, 0.1]), torch.tensor([0.95, 0.05, 0.95]), torch.ones(3), torch.zeros(3), torch.zeros(3), cfg),
        # Binding C
        (base_lp, torch.tensor([0.0, 0.9, 0.2]), torch.ones(3), torch.tensor([2.0, 0.2, 1.8]), torch.zeros(3), torch.zeros(3), cfg),
        # Binding R+
        (base_lp, torch.tensor([0.0, 0.9, 0.2]), torch.ones(3), torch.ones(3), torch.tensor([0.0, 0.25, 0.01]), torch.zeros(3), cfg),
        # Binding R0
        (base_lp, torch.tensor([0.0, 0.9, 0.2]), torch.ones(3), torch.ones(3), torch.tensor([0.0, 0.005, 0.0]), torch.tensor([0.0, 0.25, 0.0]), cfg),
        # Binding kappa (tighter cap)
        (base_lp, torch.tensor([0.0, 1.0, 0.5]), torch.ones(3), torch.ones(3), torch.zeros(3), torch.zeros(3), RCDv2Config(kappa=0.15)),
        # 2x2 no-exposure mode
        (base_lp, torch.tensor([0.0, 0.9, 0.2]), torch.ones(3), torch.tensor([1.0, 0.85, 1.0]), torch.tensor([0.0, 0.5, 0.0]), torch.tensor([0.0, 0.5, 0.0]), RCDv2Config(enforce_exposure_constraints=False)),
        # Near-gamma just below and just above
        (torch.log_softmax(torch.tensor([1.6, 0.0], dtype=torch.float64), dim=-1), torch.tensor([0.0, 0.06]), torch.ones(2), torch.ones(2), torch.zeros(2), torch.zeros(2), RCDv2Config(beta=8.0, gamma=0.005)),
        (torch.log_softmax(torch.tensor([1.2, 0.0], dtype=torch.float64), dim=-1), torch.tensor([0.0, 0.09]), torch.ones(2), torch.ones(2), torch.zeros(2), torch.zeros(2), RCDv2Config(beta=8.0, gamma=0.005)),
    ]

    for lp, g, a, c, rb, re, c_cfg in cases:
        g64, a64, c64 = g.double(), a.double(), c.double()
        rb64, re64 = rb.double(), re.double()
        pi = torch.exp(lp)
        bat = solve_rcd_v2_dual_batch(
            log_pi=lp.unsqueeze(0), pi=pi.unsqueeze(0), g=g64.unsqueeze(0), a=a64.unsqueeze(0),
            c=c64.unsqueeze(0), rbar=rb64.unsqueeze(0), rexact=re64.unsqueeze(0), config=c_cfg,
        )
        assert bool(bat["certified"][0].item())
        q_slp, f_slp, ok_slp = _solve_primal_slsqp(
            pi_np=pi.numpy(), g_np=g64.numpy(), h_np=bat["h"][0].numpy(), beta=c_cfg.beta, kappa=c_cfg.kappa
        )
        assert ok_slp
        mu_g = float((pi * g64).sum().item())
        if f_slp - mu_g >= c_cfg.gamma + 1e-4:
            assert bool(bat["activated"][0].item())
            assert abs((mu_g + float(bat["V_lower"][0].item())) - f_slp) < 1e-6
            assert float(np.abs(bat["q"][0].numpy() - q_slp).sum()) < 5e-4
            assert float(bat["dual_gap"][0].item()) <= c_cfg.dual_gap_tol
            assert float(bat["primal_viol"][0].item()) <= 1e-12
        elif f_slp - mu_g <= c_cfg.gamma - 1e-4:
            assert not bool(bat["activated"][0].item())

        pgd = solve_rcd_v2_dual_pgd_reference(
            log_pi=lp, g=g64, a=a64, c=c64, rbar=rb64, rexact=re64, config=c_cfg, max_iters=1500
        )
        if pgd["certified"]:
            assert pgd["activated"] == bool(bat["activated"][0].item())
            if pgd["activated"]:
                assert float((pgd["q"] - bat["q"][0]).abs().sum().item()) < 5e-4

    # Underflowing pi_j (< 1e-350)
    lp_u = torch.log_softmax(torch.tensor([0.0, -900.0, -8.0], dtype=torch.float64), dim=-1)
    bat_u = solve_rcd_v2_dual_batch(
        log_pi=lp_u.unsqueeze(0), pi=torch.exp(lp_u).unsqueeze(0),
        g=torch.tensor([[0.0, 1.0, 0.8]], dtype=torch.float64),
        a=torch.ones((1, 3), dtype=torch.float64), c=torch.ones((1, 3), dtype=torch.float64),
        rbar=torch.zeros((1, 3), dtype=torch.float64), rexact=torch.zeros((1, 3), dtype=torch.float64), config=cfg,
    )
    assert bool(bat_u["certified"][0].item()) and torch.isfinite(bat_u["q"]).all()

    # Uncertified fail-closed behavior (exact threshold / tiny budget)
    lp_s = torch.log(torch.tensor([0.9, 0.1], dtype=torch.float64))
    bat_unc = solve_rcd_v2_dual_batch(
        log_pi=lp_s.unsqueeze(0), pi=torch.exp(lp_s).unsqueeze(0),
        g=torch.tensor([[0.0, 1.0]], dtype=torch.float64),
        a=torch.ones((1, 2), dtype=torch.float64), c=torch.ones((1, 2), dtype=torch.float64),
        rbar=torch.zeros((1, 2), dtype=torch.float64), rexact=torch.zeros((1, 2), dtype=torch.float64),
        config=RCDv2Config(dual_gap_tol=1e-20, max_dual_iters=1, pgd_fallback_iters=0),
        use_scipy_fallback=False,
    )
    assert not bool(bat_unc["activated"][0].item())
    assert not bool(bat_unc["certified"][0].item())
    assert bool(bat_unc["uncertified"][0].item())
    assert torch.allclose(bat_unc["q"][0], torch.exp(lp_s), atol=1e-14)

    # Edge cases on canvas
    rt = build_binary_role_table(vocab_size=10, stop_token_ids=(9,), mask_token_id=8, fmt_token_ids=(7,), device="cpu")
    def mp(rows: list[dict[int, float]]) -> torch.Tensor:
        t = torch.zeros((1, len(rows), 10), dtype=torch.float64)
        for j, d in enumerate(rows):
            for k, v in d.items():
                t[0, j, k] = v
        return t

    for pr, tok, msk in [
        (mp([{9: 1.0}] * 4), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
        (mp([{7: 1.0}] * 4), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
        (mp([{7: 0.5, 9: 0.5}] * 4), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
        (mp([{0: 0.5, 1: 0.5}] * 4), torch.tensor([[9, 8, 8, 8]]), torch.tensor([[False, True, True, True]])),
        (mp([{0: 1.0}, {9: 1.0}, {0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}]), torch.tensor([[8, 9, 8, 8]]), torch.tensor([[True, False, True, True]])),
        (mp([{9: 0.9, 0: 0.1}, {9: 0.9, 0: 0.1}, {0: 1.0}, {9: 0.9, 0: 0.1}]), torch.tensor([[8, 8, 0, 8]]), torch.tensor([[True, True, False, True]])),
        (mp([{0: 1.0}, {1: 1.0}, {2: 1.0}, {3: 1.0}]), torch.tensor([[8, 8, 8, 8]]), torch.ones((1, 4), dtype=torch.bool)),
    ]:
        res = select_rcd_v2_positions_batch(
            max_prob=pr.max(dim=-1).values, sample_probs=pr, gen_tokens=tok, gen_mask=msk,
            role_table=rt, k_per_row=2, step_idx=0, total_steps=32, config=cfg,
        )
        assert not bool(res["metrics"]["activated"][0].item()) and bool(res["metrics"]["certified"][0].item())

    if torch.cuda.is_available():
        logits_b = torch.randn((4, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(17))
        lp_b = torch.log_softmax(logits_b, dim=-1)
        pi_b = torch.exp(lp_b)
        a_b = torch.rand((4, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(18))
        g_b = (a_b ** 2) * torch.rand((4, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(19))
        c_b = 0.5 + torch.rand((4, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(20))
        rb_b = 0.2 * torch.rand((4, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(21))
        re_b = rb_b * torch.rand((4, 8), dtype=torch.float64, generator=torch.Generator().manual_seed(22))
        rc = solve_rcd_v2_dual_batch(log_pi=lp_b, pi=pi_b, g=g_b, a=a_b, c=c_b, rbar=rb_b, rexact=re_b, config=cfg)
        rg = solve_rcd_v2_dual_batch(
            log_pi=lp_b.cuda(), pi=pi_b.cuda(), g=g_b.cuda(), a=a_b.cuda(),
            c=c_b.cuda(), rbar=rb_b.cuda(), rexact=re_b.cuda(), config=cfg,
        )
        assert float((rc["q"] - rg["q"].cpu()).abs().max().item()) < 1e-10


def test_rcd_v2_theorem4_small_tree_exact_identity() -> None:
    rt = build_binary_role_table(vocab_size=5, stop_token_ids=(3,), mask_token_id=4, fmt_token_ids=(2,), device="cpu")

    def probs_m(canvas: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        p = torch.zeros((1, 3, 5), dtype=torch.float64)
        m = torch.zeros((1, 3), dtype=torch.float64)
        n_masked = sum(1 for v in canvas if v == 4)
        if n_masked == 3:
            p[0, 0, 0], p[0, 0, 2], m[0, 0] = 0.90, 0.10, 0.90
            p[0, 1, 0], p[0, 1, 2], m[0, 1] = 0.10, 0.90, 0.10
            p[0, 2, 0], p[0, 2, 2], m[0, 2] = 0.10, 0.90, 0.10
        elif n_masked == 2:
            has_lex0 = any(v == 0 for v in canvas)
            masked_pos = [j for j, v in enumerate(canvas) if v == 4]
            for ip, pos in enumerate(masked_pos):
                if has_lex0 and ip == 1:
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

    def enum_tree(intervene: bool) -> tuple[dict[tuple[int, ...], float], dict[tuple[int, int, int], dict[str, Any]]]:
        cfg_r = RCDv2Config(window_mode="early_quarter", intervention_enable=intervene)
        traj: dict[tuple[int, ...], float] = {}
        h1_map: dict[tuple[int, int, int], dict[str, Any]] = {}
        c0 = (4, 4, 4)
        p0, m0 = probs_m(c0)
        r0 = select_rcd_v2_positions_batch(
            max_prob=m0, sample_probs=p0, gen_tokens=torch.tensor([list(c0)]),
            gen_mask=torch.tensor([[True, True, True]]), role_table=rt, k_per_row=1,
            step_idx=0, total_steps=8, used_intervention=[False], config=cfg_r, return_distributions=True,
        )
        q0 = r0["row_details"][0]["q"].tolist()
        for pos0 in range(3):
            for tok0 in (0, 2):
                pt0 = float(p0[0, pos0, tok0].item())
                c1_l = list(c0)
                c1_l[pos0] = tok0
                c1 = (c1_l[0], c1_l[1], c1_l[2])
                p1, m1 = probs_m(c1)
                r1 = select_rcd_v2_positions_batch(
                    max_prob=m1, sample_probs=p1, gen_tokens=torch.tensor([list(c1)]),
                    gen_mask=torch.tensor([[v == 4 for v in c1]]), role_table=rt, k_per_row=1,
                    step_idx=1, total_steps=8, used_intervention=[False], config=cfg_r, return_distributions=True,
                )
                rd1 = r1["row_details"][0]
                h1_map[c1] = {"prob_p": q0[pos0] * pt0, "rd": rd1, "pos0": pos0, "tok0": tok0}
                q1 = rd1["q"].tolist()
                masked1 = rd1["lead_mask_pos"].tolist()
                for lj, pos1 in enumerate(masked1):
                    for tok1 in (0, 1, 2):
                        pt1 = float(p1[0, pos1, tok1].item())
                        if pt1 == 0.0:
                            continue
                        c2_l = list(c1)
                        c2_l[pos1] = tok1
                        c2 = (c2_l[0], c2_l[1], c2_l[2])
                        pos2 = [j for j in range(3) if c2[j] == 4][0]
                        p2, _ = probs_m(c2)
                        for tok2 in (0, 1, 3):
                            pt2 = float(p2[0, pos2, tok2].item())
                            final = list(c2)
                            final[pos2] = tok2
                            traj[tuple(final) + (pos0, pos1)] = q0[pos0] * pt0 * q1[lj] * pt1 * pt2
        return traj, h1_map

    tp, hp = enum_tree(False)
    tq, hq = enum_tree(True)
    all_t = set(tp) | set(tq)
    kl_t = sum(tq[t] * math.log(tq[t] / tp[t]) for t in all_t if tq.get(t, 0.0) > 0.0)
    tv_t = 0.5 * sum(abs(tq.get(t, 0.0) - tp.get(t, 0.0)) for t in all_t)
    rhs_kl = sum(hp[c1]["prob_p"] * hq[c1]["rd"]["kl_vs_p"] for c1 in hq if hq[c1]["rd"]["activated"])
    rhs_tv = sum(hp[c1]["prob_p"] * hq[c1]["rd"]["tv_vs_p"] for c1 in hq if hq[c1]["rd"]["activated"])
    assert abs(kl_t - rhs_kl) < 1e-12
    assert abs(tv_t - rhs_tv) < 1e-12

    def outcome(t: tuple[int, ...]) -> str:
        for tok in t[:3]:
            if tok == 3:
                return "stopped"
            if tok == 1:
                return "group_B"
        return "group_A"

    for yn in ("group_A", "group_B", "stopped"):
        py = sum(pr for tr, pr in tp.items() if outcome(tr) == yn)
        qy = sum(pr for tr, pr in tq.items() if outcome(tr) == yn)
        rhs_y = 0.0
        for c1, info_q in hq.items():
            rd1 = info_q["rd"]
            if not rd1["activated"]:
                continue
            d_h, pi_h, q_h, m1 = rd1["tv_vs_p"], rd1["pi"].tolist(), rd1["q"].tolist(), rd1["lead_mask_pos"].tolist()
            pos0, p_h = info_q["pos0"], hp[c1]["prob_p"]
            kplus, kminus = 0.0, 0.0
            for lj, pos1 in enumerate(m1):
                cprob = sum(
                    pr for tr, pr in tp.items()
                    if tr[3] == pos0 and tr[4] == pos1 and tr[pos0] == info_q["tok0"] and outcome(tr) == yn
                ) / (p_h * pi_h[lj])
                kplus += max(0.0, q_h[lj] - pi_h[lj]) / d_h * cprob
                kminus += max(0.0, pi_h[lj] - q_h[lj]) / d_h * cprob
            rhs_y += p_h * d_h * (kplus - kminus)
        assert abs((qy - py) - rhs_y) < 1e-12
        assert abs(qy - py) <= tv_t + 1e-12


def test_rcd_v2_token_law_invariance_and_rng_coupling() -> None:
    rt = build_binary_role_table(vocab_size=8, stop_token_ids=(7,), mask_token_id=6, fmt_token_ids=(5,), device="cpu")
    cfg = RCDv2Config()

    # 1. Proposition 1: token distribution conditioned on selection preserves p_i(v) (common + rare)
    logits = torch.zeros((1, 2, 8), dtype=torch.float32)
    logits[0, 0, 0] = 10.0  # single LEX
    # Pos 1: common=0.88, mid=0.10, rare=0.02 via exact log probs
    p_pos1 = torch.tensor([0.88, 0.10, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    logits[0, 1] = torch.log(p_pos1.clamp_min(1e-30)) * 0.6

    n_draws = 8000
    torch.manual_seed(123)
    st = sample_candidates_and_rank_stats(
        logits.expand(n_draws, 2, 8), temperature=0.6, top_p=0.999999, rank_temperature=0.6, rank_apply_top_p=False
    )
    gt = torch.full((n_draws, 2), 6, dtype=torch.long)
    gm = torch.ones((n_draws, 2), dtype=torch.bool)

    pos_rng1 = torch.Generator().manual_seed(777)
    sel1 = select_rcd_v2_positions_batch(
        max_prob=st["max_prob"], sample_probs=st["sample_probs"], gen_tokens=gt, gen_mask=gm,
        role_table=rt, k_per_row=1, step_idx=0, total_steps=32, config=cfg, generator=pos_rng1,
    )
    picked_pos1 = sel1["selected_mask"][:, 1]
    assert int(picked_pos1.sum().item()) > 200
    toks_at_1 = st["x0"][picked_pos1, 1]
    emp_counts = torch.bincount(toks_at_1, minlength=3).double() / float(picked_pos1.sum().item())
    exp_p = st["sample_probs"][0, 1, :3].double()
    assert abs(float(emp_counts[0].item() - exp_p[0].item())) < 0.03
    assert abs(float(emp_counts[2].item() - exp_p[2].item())) < 0.015

    # T1: Truly mutating sampled candidate tokens x0 does not change position law or step-0 subset selection
    torch.manual_seed(999)
    st_alt = sample_candidates_and_rank_stats(
        logits.expand(n_draws, 2, 8), temperature=0.6, top_p=0.999999, rank_temperature=0.6, rank_apply_top_p=False
    )
    assert not torch.equal(st["x0"], st_alt["x0"])
    pos_rng2 = torch.Generator().manual_seed(777)
    sel2 = select_rcd_v2_positions_batch(
        max_prob=st_alt["max_prob"], sample_probs=st_alt["sample_probs"], gen_tokens=gt, gen_mask=gm,
        role_table=rt, k_per_row=1, step_idx=0, total_steps=32, config=cfg, generator=pos_rng2,
    )
    assert torch.equal(sel1["selected_mask"], sel2["selected_mask"])

    # Integration-level x0 mutation invariance in generate_llada_batch with fixed position RNG
    class _SingleStepMockModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._p = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(vocab_size=8, mask_token_id=6)
        @property
        def device(self):
            return self._p.device
        def forward(self, input_ids, attention_mask=None, use_cache=False):
            bsz, slen = input_ids.shape
            lg = torch.full((bsz, slen, 8), -20.0)
            lg[:, 2:, :] = -20.0
            lg[:, 2, 0] = 8.0
            lg[:, 3, 0:4] = 2.0
            lg[:, 4, 7] = 8.0
            return SimpleNamespace(logits=lg)

    class _MinTok:
        pad_token_id = 0
        eos_token_id = 7
        def __call__(self, texts, return_tensors="pt", padding=True):
            ids = torch.tensor([[1, 2] for _ in texts], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        def decode(self, ids, skip_special_tokens=True):
            return " ".join(str(x) for x in ids)

    m_x0 = _SingleStepMockModel()
    t_x0 = _MinTok()
    out_orig = generate_llada_batch(
        m_x0, t_x0, ["p"] * 6, max_new_tokens=3, steps=3, alg="strict_tpp",
        temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False,
        seed=515, mask_token_id=6, stop_token_ids=(7,),
        rcd_v2_enable=True, rcd_v2_config=cfg, rcd_role_table=rt,
    )
    orig_multinomial = torch.multinomial
    def _rotated_tok_multinomial(inp, num_samples=1, replacement=False, *, generator=None, out=None):
        res = orig_multinomial(inp, num_samples=num_samples, replacement=replacement, generator=generator, out=out)
        if inp.ndim == 2 and inp.shape[-1] == 8:
            return (res + 1) % 4
        return res
    import src.llada_sampler as _ls_mod
    old_m = _ls_mod.torch.multinomial
    _ls_mod.torch.multinomial = _rotated_tok_multinomial
    try:
        out_mut = generate_llada_batch(
            m_x0, t_x0, ["p"] * 6, max_new_tokens=3, steps=3, alg="strict_tpp",
            temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False,
            seed=515, mask_token_id=6, stop_token_ids=(7,),
            rcd_v2_enable=True, rcd_v2_config=cfg, rcd_role_table=rt,
        )
    finally:
        _ls_mod.torch.multinomial = old_m
    assert torch.equal(out_orig["unmask_steps"] == 1, out_mut["unmask_steps"] == 1)

    # 2. Coupled intervention_enable=False matches v1 CP15+Risk18 bit-for-bit across k=1,2,4
    cfg_off = RCDv2Config(intervention_enable=False)
    for k_val in (1, 2, 4):
        sp = torch.softmax(torch.randn((4, 6, 8), generator=torch.Generator().manual_seed(50 + k_val)), dim=-1)
        sp[..., 6] = 0.0
        sp = sp / sp.sum(dim=-1, keepdim=True)
        mp = sp.max(dim=-1).values
        gt_b = torch.full((4, 6), 6, dtype=torch.long)
        gm_b = torch.ones((4, 6), dtype=torch.bool)

        r_v1 = select_rcd_positions_batch(
            max_prob=mp, sample_probs=sp, gen_tokens=gt_b, gen_mask=gm_b,
            role_table=rt, k_per_row=k_val, tau=0.15, lam=18.0, eta=0.0, floor_mode="none",
            generator=torch.Generator().manual_seed(800 + k_val),
        )
        r_v2 = select_rcd_v2_positions_batch(
            max_prob=mp, sample_probs=sp, gen_tokens=gt_b, gen_mask=gm_b,
            role_table=rt, k_per_row=k_val, step_idx=0, total_steps=32, config=cfg_off,
            generator=torch.Generator().manual_seed(800 + k_val),
        )
        assert torch.equal(r_v1["selected_mask"], r_v2["selected_mask"])
        for i_r in range(4):
            assert torch.equal(r_v1["selected_idx"][i_r], r_v2["selected_idx"][i_r])


def test_rcd_v2_mixed_batch_window_and_max_once_flag() -> None:
    rt = build_binary_role_table(vocab_size=8, stop_token_ids=(7,), mask_token_id=6, fmt_token_ids=(5,), device="cpu")
    cfg_q = RCDv2Config(window_mode="early_quarter")  # T=8 -> window_end=2 (steps 0, 1)
    cfg_s0 = RCDv2Config(window_mode="step0")         # window_end=1 (step 0 only)
    assert cfg_q.window_end(8) == 2 and cfg_q.is_in_window(1, 8) and not cfg_q.is_in_window(2, 8)
    assert cfg_s0.window_end(8) == 1 and cfg_s0.is_in_window(0, 8) and not cfg_s0.is_in_window(1, 8)

    # Mixed 3-row batch: row 0 activates at step 0, row 1 inactive at step 0 & active at step 1, row 2 never active
    probs = torch.zeros((3, 3, 8), dtype=torch.float64)
    # Row 0: active at step 0
    probs[0, 0, 0] = 1.0
    probs[0, 1, 0:4] = 0.25
    probs[0, 2, 0] = 1.0
    # Row 1: g=0 at step 0
    probs[1, :, 0] = 1.0
    # Row 2: g=0 always
    probs[2, :, 0] = 1.0
    mp = probs.max(dim=-1).values
    gt = torch.full((3, 3), 6, dtype=torch.long)
    gm = torch.ones((3, 3), dtype=torch.bool)

    tracker = RCDv2TelemetryTracker(total_steps=8, role_table=rt, config=cfg_q)
    used = torch.zeros((3,), dtype=torch.bool)

    # Step 0
    out0 = select_rcd_v2_positions_batch(
        max_prob=mp, sample_probs=probs, gen_tokens=gt, gen_mask=gm, role_table=rt,
        k_per_row=1, step_idx=0, total_steps=8, used_intervention=used, config=cfg_q,
    )
    assert out0["metrics"]["activated"].tolist() == [True, False, False]
    assert out0["used_intervention_next"].tolist() == [True, False, False]
    # Simulate non-LEX (FMT) sampled token at step 0 for row 0: flag STILL remains True!
    x0_fake = torch.full((3, 3), 5, dtype=torch.long)
    tracker.record_batch(step_idx=0, rcd_v2_out=out0, x0=x0_fake, gen_tokens=gt, gen_mask=gm)
    used = out0["used_intervention_next"]

    # Step 1: now row 0 and row 1 both have high-g candidates, only row 1 should activate!
    probs1 = probs.clone()
    probs1[1, 1, 0:4] = 0.25
    mp1 = probs1.max(dim=-1).values
    out1 = select_rcd_v2_positions_batch(
        max_prob=mp1, sample_probs=probs1, gen_tokens=gt, gen_mask=gm, role_table=rt,
        k_per_row=1, step_idx=1, total_steps=8, used_intervention=used, config=cfg_q,
    )
    assert out1["metrics"]["activated"].tolist() == [False, True, False]
    assert out1["metrics"]["skip_reasons"][0] == "already_intervened"
    assert out1["used_intervention_next"].tolist() == [True, True, False]
    tracker.record_batch(step_idx=1, rcd_v2_out=out1, x0=x0_fake, gen_tokens=gt, gen_mask=gm)
    used = out1["used_intervention_next"]

    # Step 2: outside window (ceil(8/4) == 2), row 2 gets competitive candidate but cannot activate
    probs2 = probs1.clone()
    probs2[2, 1, 0:4] = 0.25
    mp2 = probs2.max(dim=-1).values
    out2 = select_rcd_v2_positions_batch(
        max_prob=mp2, sample_probs=probs2, gen_tokens=gt, gen_mask=gm, role_table=rt,
        k_per_row=1, step_idx=2, total_steps=8, used_intervention=used, config=cfg_q,
    )
    assert out2["metrics"]["activated"].tolist() == [False, False, False]
    assert out2["metrics"]["skip_reasons"][2] == "outside_window"
    tracker.record_batch(step_idx=2, rcd_v2_out=out2, x0=x0_fake, gen_tokens=gt, gen_mask=gm)

    summ = tracker.summary()
    assert summ["telemetry_type"] == "rcd_v2"
    assert summ["rcd_v2_n_trajectories"] == 3
    assert summ["rcd_v2_n_traj_activated"] == 2
    assert summ["rcd_v2_n_active_steps"] == 2
    assert abs(summ["rcd_v2_mean_first_act_step"] - 0.5) < 1e-6


def test_rcd_v2_dream_llada_block_integration_and_benchmark_cli() -> None:
    class _MockTok:
        pad_token_id = 0
        all_special_ids = [10, 11]

        def __len__(self) -> int:
            return 12

        def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
            b = len(prompts)
            return {"input_ids": torch.ones((b, 4), dtype=torch.long), "attention_mask": torch.ones((b, 4), dtype=torch.long)}

        def decode(self, ids: list[int], skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False) -> str:
            return " ".join(f"w{i}" for i in ids if (not skip_special_tokens or i not in (10, 11)))

        def convert_ids_to_tokens(self, tid: int) -> str:
            if tid == 9:
                return "\n"
            return f"tok{tid}"

    # 1. Dream logit-shift preservation + MASK=-inf exclusion
    class _MockDreamShift:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=10, vocab_size=12)

        def __call__(self, x: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            b, l = x.shape
            lg = torch.full((b, l, 12), -20.0, dtype=torch.float32)
            lg[:, :, 10] = 100.0  # Adversarial MASK logit must be masked out
            # Put 4-cities balanced LEX at raw index prompt_len - 1 (=3) -> shifts to gen pos 0!
            lg[:, 3, 2:6] = 4.0
            # Put single LEX at raw indices >= 4 -> gen pos 1..3 have g = 0
            lg[:, 4:, 2] = 10.0
            return SimpleNamespace(logits=lg)

    tok = _MockTok()
    dream_mod = _MockDreamShift()
    out_d = generate_dream_batch(
        dream_mod, tok, ["p1", "p2"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_v2_enable=True, rcd_v2_config=RCDv2Config(),
    )
    assert out_d["gen_ids"].shape == (2, 8)
    assert not bool((out_d["gen_ids"] == 10).any().item())
    assert out_d["nfe"] == 4
    tel_d = out_d["stage2_telemetry"]
    assert tel_d["telemetry_type"] == "rcd_v2"
    assert tel_d["rcd_v2_n_active_steps"] == 2
    assert tel_d["rcd_v2_uncertified_steps"] == 0

    # Coupled disabled v2 matches v1 CP15+Risk18 bit-for-bit on Dream
    out_d_v1 = generate_dream_batch(
        dream_mod, tok, ["p1", "p2"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, seed=101, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_enable=True, rcd_eta=0.0, rcd_floor_mode="none",
    )
    out_d_v2off = generate_dream_batch(
        dream_mod, tok, ["p1", "p2"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, seed=101, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_v2_enable=True, rcd_v2_config=RCDv2Config(intervention_enable=False),
    )
    assert torch.equal(out_d_v1["gen_ids"], out_d_v2off["gen_ids"])
    assert out_d_v1["texts"] == out_d_v2off["texts"]

    # 2. LLaDA multi-block persistence: flag MUST NOT reset at block boundary
    class _MockLLaDAMultiBlock:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=10, vocab_size=12)

        def __call__(self, x: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            b, l = x.shape
            lg = torch.full((b, l, 12), -20.0, dtype=torch.float32)
            lg[:, :, 10] = 100.0
            # Block 0 (gen 0..3 -> seq 4..7): gen 0 single LEX, gen 1 balanced 4-cities
            # Block 1 (gen 4..7 -> seq 8..11): gen 4 single LEX, gen 5 balanced 4-cities
            lg[:, 4, 2] = 10.0
            lg[:, 5, 2:6] = 4.0
            lg[:, 6:8, 2] = 10.0
            if l > 8:
                lg[:, 8, 2] = 10.0
                lg[:, 9, 2:6] = 4.0
                lg[:, 10:12, 2] = 10.0
            return SimpleNamespace(logits=lg)

    llada_mod = _MockLLaDAMultiBlock()
    out_l_blk = generate_llada_batch(
        llada_mod, tok, ["p1", "p2"], max_new_tokens=8, steps=8, block_length=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, seed=202, mask_token_id=10, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_v2_enable=True, rcd_v2_config=RCDv2Config(window_mode="all"),
    )
    assert out_l_blk["nfe"] == 8 and not bool((out_l_blk["gen_ids"] == 10).any().item())
    tel_lb = out_l_blk["stage2_telemetry"]
    assert tel_lb["rcd_v2_n_active_steps"] == 2  # Once per trajectory across both blocks
    assert tel_lb["by_block"]["0"]["n_active"] == 2
    assert tel_lb["by_block"]["1"]["n_active"] == 0
    assert tel_lb["rcd_v2_skip_reasons"].get("already_intervened", 0) > 0

    # Coupled disabled v2 matches v1 CP15+Risk18 bit-for-bit on LLaDA
    out_l_v1 = generate_llada_batch(
        llada_mod, tok, ["p1"], max_new_tokens=8, steps=8, alg="strict_tpp",
        temperature=0.6, top_p=0.95, seed=101, mask_token_id=10, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_enable=True, rcd_eta=0.0, rcd_floor_mode="none",
    )
    out_l_v2off = generate_llada_batch(
        llada_mod, tok, ["p1"], max_new_tokens=8, steps=8, alg="strict_tpp",
        temperature=0.6, top_p=0.95, seed=101, mask_token_id=10, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_v2_enable=True, rcd_v2_config=RCDv2Config(intervention_enable=False),
    )
    assert torch.equal(out_l_v1["gen_ids"], out_l_v2off["gen_ids"])
    assert out_l_v1["texts"] == out_l_v2off["texts"]

    # 3. Block-order (SDAR) persistent flag & by_block telemetry
    out_sdar = generate_block_order_batch(
        llada_mod, tok, ["p1"], arch="sdar", max_new_tokens=8, steps=4, block_length=4,
        temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42, mask_token_id=10, stop_token_ids=(11,),
        alg="strict_tpp", rank_temperature=0.6, rank_apply_top_p=False,
        rcd_v2_enable=True, rcd_v2_config=RCDv2Config(window_mode="all"),
    )
    assert out_sdar["nfe"] == 4
    assert out_sdar["stage2_telemetry"]["rcd_v2_n_active_steps"] == 1
    assert out_sdar["stage2_telemetry"]["by_block"]["0"]["n_active"] == 1
    assert out_sdar["stage2_telemetry"]["by_block"]["1"]["n_active"] == 0

    # 4. Mutual exclusion checks
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_dream_batch(
            dream_mod, tok, ["p1"], max_new_tokens=4, steps=4, alg="strict_tpp",
            temperature=0.6, top_p=0.95, rcd_enable=True, rcd_v2_enable=True,
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_llada_batch(llada_mod, tok, ["p1"], max_new_tokens=4, steps=4, alg="strict_tpp", rcd_v2_enable=True, rac_enable=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_block_order_batch(
            llada_mod, tok, ["p1"], arch="sdar", max_new_tokens=8, steps=4, block_length=4,
            temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42, mask_token_id=10, stop_token_ids=(11,),
            alg="strict_tpp", rcd_enable=True, rcd_v2_enable=True,
        )

    # 5. run_benchmark CLI, config_hash stability, and _merge_stage2_telemetry
    parser = build_parser()
    args = parser.parse_args([
        "--model", "Dream-org/Dream-v0-Instruct-7B", "--arch", "dream", "--alg", "strict_tpp",
        "--rcd-v2-enable", "--rcd-v2-score-mode", "g2", "--rcd-v2-window-mode", "step0",
        "--rcd-v2-no-exposure-constraints", "--out-dir", "/tmp/unused",
    ])
    assert args.rcd_v2_enable and args.rcd_v2_score_mode == "g2"
    assert args.rcd_v2_window_mode == "step0" and args.rcd_v2_no_exposure_constraints

    c_def = RCDv2Config().config_hash()
    c_g2 = RCDv2Config(score_mode="g2").config_hash()
    c_noexp = RCDv2Config(enforce_exposure_constraints=False).config_hash()
    c_off = RCDv2Config(intervention_enable=False).config_hash()
    assert len({c_def, c_g2, c_noexp, c_off}) == 4

    # Frozen v1 payload hash compatibility
    s1_payload = {"model": "GSAI-ML/LLaDA-8B-Instruct", "alg": "strict_tpp", "seed": 42}
    assert compute_run_config_hash(s1_payload) == compute_run_config_hash(dict(s1_payload))

    s1 = dict(tel_d)
    s2 = dict(tel_d)
    s2["rcd_v2_uncertified_steps"] = 1
    s2["rcd_v2_uncertified_records"] = [{"step": 0, "row": 0, "reason": "uncertified_gap"}]
    s2["rcd_v2_max_dual_gap_active"] = 5e-9
    merged = _merge_stage2_telemetry([s1, s2])
    assert merged["telemetry_type"] == "rcd_v2"
    assert merged["rcd_v2_n_trajectories"] == 4
    assert merged["rcd_v2_n_active_steps"] == 4
    assert merged["rcd_v2_uncertified_steps"] == 1
    assert merged["rcd_v2_max_dual_gap_active"] == 5e-9


def test_rcd_v2_audit_solver_precision_screen_pgd_pos1_and_trace() -> None:
    from src.rcd_v2_sampler import _eval_free_v_decimal

    cfg = RCDv2Config()
    # 1. P0.5: Astra sub-ULP counterexamples & exact tie fail-closed behavior
    pi_sym = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    lp_sym = torch.log(pi_sym)
    r_lo = solve_rcd_v2_dual_batch(
        log_pi=lp_sym, pi=pi_sym, g=torch.tensor([[0.0, 0.07118301194944712]], dtype=torch.float64),
        a=torch.tensor([[0.4, 0.4]], dtype=torch.float64), c=torch.tensor([[0.6, 0.6]], dtype=torch.float64),
        rbar=torch.zeros((1, 2), dtype=torch.float64), rexact=torch.zeros((1, 2), dtype=torch.float64), config=cfg,
    )
    r_hi = solve_rcd_v2_dual_batch(
        log_pi=lp_sym, pi=pi_sym, g=torch.tensor([[0.0, 0.07118301194944718]], dtype=torch.float64),
        a=torch.tensor([[0.4, 0.4]], dtype=torch.float64), c=torch.tensor([[0.6, 0.6]], dtype=torch.float64),
        rbar=torch.zeros((1, 2), dtype=torch.float64), rexact=torch.zeros((1, 2), dtype=torch.float64), config=cfg,
    )
    assert bool(r_lo["certified"][0].item()) and (not bool(r_lo["activated"][0].item())) and r_lo["skip_reasons"][0] == "v_free_below_gamma"
    assert bool(r_hi["certified"][0].item()) and bool(r_hi["activated"][0].item()) and r_hi["skip_reasons"][0] == "activated_free"

    # Exact tie in Decimal returns side == 0
    val_d, _, side_eq = _eval_free_v_decimal(
        torch.log(torch.tensor([0.5, 0.5], dtype=torch.float64)),
        torch.tensor([0.0, 1.0], dtype=torch.float64),
        8.0,
        0.005,
    )
    assert side_eq != 0
    # Verify threshold equality guard directly when V_free equals gamma in Decimal
    val_tie, _, side_tie = _eval_free_v_decimal(
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        8.0,
        0.0,
    )
    assert val_tie == 0 and side_tie == 0

    # 2. P1.1: wg_screen rows must still report true V_free and V_upper (> 0), not 0.0
    g_scr = torch.tensor([[0.0, 0.04]], dtype=torch.float64)
    r_scr = solve_rcd_v2_dual_batch(
        log_pi=lp_sym, pi=pi_sym, g=g_scr,
        a=torch.ones((1, 2), dtype=torch.float64), c=torch.ones((1, 2), dtype=torch.float64),
        rbar=torch.zeros((1, 2), dtype=torch.float64), rexact=torch.zeros((1, 2), dtype=torch.float64), config=cfg,
    )
    exp_vf = math.log(math.cosh(0.16)) / 8.0
    assert r_scr["skip_reasons"][0] == "wg_bound_below_gamma"
    assert not bool(r_scr["activated"][0].item())
    assert abs(float(r_scr["V_free"][0].item()) - exp_vf) < 1e-12
    assert float(r_scr["V_upper"][0].item()) >= float(r_scr["V_free"][0].item()) - 1e-12

    # 3. P1.10: Reference PGD returns separate best_feasible_q even when uncertified (where output q == pi)
    lp_u = torch.log(torch.tensor([0.9, 0.1], dtype=torch.float64))
    pgd_u = solve_rcd_v2_dual_pgd_reference(
        log_pi=lp_u, g=torch.tensor([0.0, 1.0], dtype=torch.float64),
        a=torch.ones(2, dtype=torch.float64), c=torch.ones(2, dtype=torch.float64),
        rbar=torch.zeros(2, dtype=torch.float64), rexact=torch.zeros(2, dtype=torch.float64),
        config=RCDv2Config(dual_gap_tol=1e-20, max_dual_iters=1, pgd_fallback_iters=1),
        max_iters=2,
    )
    assert pgd_u["uncertified"] is True
    assert torch.allclose(pgd_u["q"], torch.exp(lp_u), atol=1e-14)
    assert not torch.allclose(pgd_u["best_feasible_q"], torch.exp(lp_u), atol=1e-3)

    # 4. P2.1: k_eff >= n_m has pos1_prob == 0.0 when mask_pos[:, 0] == 0
    rt = build_binary_role_table(vocab_size=8, stop_token_ids=(7,), mask_token_id=6, device="cpu")
    pr_triv = torch.zeros((1, 2, 8), dtype=torch.float64)
    pr_triv[0, 0, 0] = 1.0
    pr_triv[0, 1, 0:4] = 0.25
    res_triv = select_rcd_v2_positions_batch(
        max_prob=pr_triv.max(dim=-1).values, sample_probs=pr_triv,
        gen_tokens=torch.full((1, 2), 6, dtype=torch.long), gen_mask=torch.ones((1, 2), dtype=torch.bool),
        role_table=rt, k_per_row=2, step_idx=0, total_steps=32, config=cfg,
    )
    assert float(res_triv["metrics"]["pos0_prob"][0].item()) == 1.0
    assert float(res_triv["metrics"]["pos1_prob"][0].item()) == 0.0

    # 5. P1.11 + P2.8: Vectorized k_eff=3 suffix sampling + compact step trace export
    pr_k3 = torch.zeros((2, 5, 8), dtype=torch.float64)
    pr_k3[:, 0, 0] = 1.0
    pr_k3[:, 1, 0:4] = 0.25
    pr_k3[:, 2, 0:2] = 0.5
    pr_k3[:, 3, 0] = 1.0
    pr_k3[:, 4, 7] = 1.0
    sel_k3 = select_rcd_v2_positions_batch(
        max_prob=pr_k3.max(dim=-1).values, sample_probs=pr_k3,
        gen_tokens=torch.full((2, 5), 6, dtype=torch.long), gen_mask=torch.ones((2, 5), dtype=torch.bool),
        role_table=rt, k_per_row=3, step_idx=0, total_steps=32, config=cfg,
        generator=torch.Generator().manual_seed(11),
    )
    assert all(len(ix) == 3 for ix in sel_k3["selected_idx"])
    tr = RCDv2TelemetryTracker(total_steps=32, role_table=rt, config=cfg)
    tr.set_context(prompt_id="test_p", seed=101, draw_offset=0)
    tr.record_batch(
        step_idx=0,
        rcd_v2_out=sel_k3,
        x0=torch.zeros((2, 5), dtype=torch.long),
        gen_tokens=torch.full((2, 5), 6, dtype=torch.long),
        gen_mask=torch.ones((2, 5), dtype=torch.bool),
    )
    tr_npz = tr.export_step_trace_npz_dict()
    assert tr_npz["duals"].shape == (2, 5)
    assert tr_npz["slacks"].shape == (2, 5)
    assert tr_npz["activated"].tolist() == [True, True]
