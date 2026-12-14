"""Gate 0 unit tests for Stage II RAC (R_all, Prop 1-3, Trust Region, Early-Window, Block Diffusion, Direction 3 Hazard)."""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import compute_run_config_hash
from src.block_order_sampler import generate_block_order_batch
from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.rac_sampler import (
    DEFAULT_PRIOR_MODE,
    apply_factorized_stop_hazard,
    compute_boundary_pos,
    compute_committed_inclusive_risk_suffix,
    compute_pl_pair_log_probs,
    compute_stop_content_signals,
    evaluate_rac_subset_policy,
    match_kl_multiplier,
    select_stage2_positions,
)


def test_default_prior_is_pl15_and_r_all_matches_bruteforce() -> None:
    assert DEFAULT_PRIOR_MODE == "pl15"

    # Canvas L=8: pos 0,2 committed content (tok 3); pos 1,3,4,5,7 masked; pos 6 committed stop (tok 9) -> B_t=6
    gen_tokens = torch.tensor([3, 0, 3, 0, 0, 0, 9, 0], dtype=torch.long)
    mask = torch.tensor([False, True, False, True, True, True, False, True], dtype=torch.bool)
    b_pos = compute_boundary_pos(gen_tokens, mask, stop_token_ids=(9,))
    assert b_pos == 6

    max_prob = torch.tensor([0.9, 0.45, 0.9, 0.60, 0.50, 0.85, 0.99, 0.95], dtype=torch.float64)
    e = torch.tensor([0.0, 0.70, 0.0, 0.20, 0.30, 0.80, 1.0, 0.90], dtype=torch.float64)
    c = 1.0 - e
    w = c * torch.tensor([0.0, 0.60, 0.0, 0.50, 0.80, 0.20, 0.0, 0.10], dtype=torch.float64)

    for risk_mode in ("all", "mask"):
        res = evaluate_rac_subset_policy(
            max_prob, e, c, w, mask, b_pos, k_tok=2,
            prior_mode="pl10", alpha=3.0, gamma=6.0,
            gen_tokens_row=gen_tokens, stop_token_ids=(9,), risk_mode=risk_mode,
        )
        assert res["is_exact"] is True

        # Brute-force canvas expectation
        m_idx = [1, 3, 4, 5, 7]
        c_vis = []
        for j in range(b_pos):
            if mask[j]:
                c_vis.append(float(c[j].item()))
            elif risk_mode == "all" and int(gen_tokens[j].item()) != 9:
                c_vis.append(1.0)
            else:
                c_vis.append(0.0)
        d_tot = 1e-6 + sum(c_vis)

        lw = max_prob[m_idx] / 0.10
        weights = torch.exp(lw - lw.max()).tolist()
        A = sum(weights)
        pairs = list(itertools.combinations(range(len(m_idx)), 2))
        q0_list, u_list, r_list = [], [], []
        for p_loc, q_loc in pairs:
            p_g, q_g = m_idx[p_loc], m_idx[q_loc]
            q0_pq = (weights[p_loc] / A) * (weights[q_loc] / (A - weights[p_loc])) + (weights[q_loc] / A) * (weights[p_loc] / (A - weights[q_loc]))
            q0_list.append(q0_pq)
            vp = 1.0
            vq = 1.0 - float(e[p_g].item())
            u_pq = 0.5 * ((float(w[p_g].item()) if p_g < b_pos else 0.0) * vp + (float(w[q_g].item()) if q_g < b_pos else 0.0) * vq)
            u_list.append(u_pq)
            num_r = 0.0
            for j in range(b_pos):
                vj = 1.0
                if p_g < j:
                    vj *= 1.0 - float(e[p_g].item())
                if q_g < j:
                    vj *= 1.0 - float(e[q_g].item())
                num_r += c_vis[j] * (1.0 - vj)
            r_list.append(num_r / d_tot)

        q0_arr = np.asarray(q0_list)
        q0_arr /= q0_arr.sum()
        f_arr = 3.0 * np.asarray(u_list) - 6.0 * np.asarray(r_list)
        lq = np.log(q0_arr) + f_arr
        lq -= lq.max()
        q_arr = np.exp(lq)
        q_arr /= q_arr.sum()

        # Check Prop 2 Jeffreys divergence identity simultaneously:
        # E_{Q*}[F] - E_{Q0}[F] == KL(Q* || Q0) + KL(Q0 || Q*)
        kl_f = float(np.sum(np.where(q_arr > 0, q_arr * np.log(q_arr / q0_arr), 0.0)))
        kl_rev = float(np.sum(np.where(q0_arr > 0, q0_arr * np.log(q0_arr / q_arr), 0.0)))
        lhs = float(np.sum(q_arr * f_arr) - np.sum(q0_arr * f_arr))
        assert np.isclose(lhs, kl_f + kl_rev, atol=1e-7)

        assert np.isclose(res["expected_u"], float(np.sum(q_arr * np.asarray(u_list))), atol=1e-6)
        assert np.isclose(res["expected_r"], float(np.sum(q_arr * np.asarray(r_list))), atol=1e-6)
        assert np.isclose(res["policy_kl_vs_q0"], kl_f, atol=1e-6)


def test_prop3_kl_matched_additive_dominance_and_trust_region() -> None:
    gen_tokens = torch.tensor([3, 0, 0, 0, 0, 0], dtype=torch.long)
    mask = torch.tensor([False, True, True, True, True, True], dtype=torch.bool)
    max_prob = torch.tensor([0.9, 0.55, 0.50, 0.45, 0.65, 0.80], dtype=torch.float64)
    e = torch.tensor([0.0, 0.4, 0.2, 0.1, 0.5, 0.85], dtype=torch.float64)
    c = 1.0 - e
    w = c * 0.6

    res_j = evaluate_rac_subset_policy(
        max_prob, e, c, w, mask, 6, k_tok=2, prior_mode="pl15", alpha=3.0, gamma=6.0,
        gen_tokens_row=gen_tokens, stop_token_ids=(9,), interaction_mode="joint",
    )
    res_cap = evaluate_rac_subset_policy(
        max_prob, e, c, w, mask, 6, k_tok=2, prior_mode="pl15", alpha=12.0, gamma=24.0,
        gen_tokens_row=gen_tokens, stop_token_ids=(9,), kl_cap=0.10,
    )
    assert res_cap["policy_kl_vs_q0"] <= 0.10 + 1e-6
    assert res_cap["kl_scale_applied"] < 1.0

    # Check exact Prop 3: match_kl_multiplier reproduces target_kl and E_{QJ}[FJ] - E_{QA}[FJ] == KL(QA || QJ)
    m_idx = torch.where(mask)[0]
    idx_p, idx_q, log_q0 = compute_pl_pair_log_probs(max_prob[m_idx] / 0.15)
    ep, eq = e[m_idx][idx_p], e[m_idx][idx_q]
    suf = compute_committed_inclusive_risk_suffix(gen_tokens, mask, e, c, (9,), 6, risk_mode="all")
    s_right, d_tot = suf["s_right"], suf["d_tot"]
    fj = 3.0 * 0.5 * (w[m_idx][idx_p] + (1.0 - ep) * w[m_idx][idx_q]) - 6.0 * (ep * s_right[idx_p] + (1.0 - ep) * eq * s_right[idx_q]) / (1e-6 + d_tot)
    fa = 3.0 * 0.5 * (w[m_idx][idx_p] + w[m_idx][idx_q]) - 6.0 * (ep * s_right[idx_p] + eq * s_right[idx_q]) / (1e-6 + d_tot)

    log_qj = torch.log_softmax(log_q0 + fj, dim=0)
    qj = torch.exp(log_qj)
    kl_j = float((qj * (log_qj - log_q0)).sum().item())
    matched = match_kl_multiplier(log_q0, fa, kl_j)
    if matched["feasible"]:
        assert np.isclose(matched["kl"], kl_j, atol=1e-5)
        qa = matched["q"]
        kl_aj = float(torch.where(qa > 1e-15, qa * (matched["log_q"] - log_qj), torch.zeros_like(qa)).sum().item())
        diff_fj = float(((qj - qa) * fj).sum().item())
        assert np.isclose(diff_fj, kl_aj, atol=1e-5)


def test_direction3_factorized_hazard_preserves_conditionals_and_kl_identity() -> None:
    # Two stop tokens: ID 0 and ID 7; content tokens 1..6; vocab = 8
    probs = torch.tensor(
        [
            [0.30, 0.15, 0.10, 0.05, 0.05, 0.05, 0.10, 0.20],  # e = 0.50, stop ratio 3:2
            [0.00, 0.40, 0.30, 0.20, 0.10, 0.00, 0.00, 0.00],  # e = 0.00 (untouched)
            [0.60, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.40],  # e = 1.00 (saturated -> untouched)
            [0.10, 0.25, 0.25, 0.20, 0.10, 0.05, 0.05, 0.00],  # downstream content
        ],
        dtype=torch.float32,
    )
    mask = torch.ones((4,), dtype=torch.bool)
    gen_tokens = torch.zeros((4,), dtype=torch.long)
    sel_idx = torch.tensor([0, 1, 2], dtype=torch.long)

    out = apply_factorized_stop_hazard(
        probs[sel_idx], mask, sel_idx, gen_tokens, stop_token_ids=(0, 7), boundary_pos=4,
        eta_max=2.0, kl_budget=0.02,
    )
    assert out["kl_total"] <= 0.02 + 1e-7
    assert out["n_saturated_stop"] == 1
    assert out["n_adjusted"] == 1  # only slot 0 has 0<e<1 and d_i>0

    p0_old = probs[0].double()
    p0_new = out["probs"][0].double()
    # Exact full-distribution KL == Bernoulli KL on stop vs content
    full_kl = float(torch.where(p0_new > 1e-12, p0_new * torch.log(p0_new / p0_old.clamp_min(1e-12)), torch.zeros_like(p0_new)).sum().item())
    e_old = float((p0_old[0] + p0_old[7]).item())
    e_new = float((p0_new[0] + p0_new[7]).item())
    bern_kl = e_new * math.log(e_new / e_old) + (1.0 - e_new) * math.log((1.0 - e_new) / (1.0 - e_old))
    assert np.isclose(full_kl, bern_kl, atol=1e-6)
    # Exact conditional stop distribution s_i(v) and content distribution r_i(v) preserved
    assert torch.allclose(p0_new[[0, 7]] / e_new, p0_old[[0, 7]] / e_old, atol=1e-6)
    assert torch.allclose(p0_new[1:7] / (1.0 - e_new), p0_old[1:7] / (1.0 - e_old), atol=1e-6)
    # Slots 1 (e=0) and 2 (e=1) unchanged
    assert torch.allclose(out["probs"][1], probs[1], atol=1e-6)
    assert torch.allclose(out["probs"][2], probs[2], atol=1e-6)


def test_early_window_and_block_boundary_zero_clipping() -> None:
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn((8, 6)), dim=-1)
    max_p = probs.max(dim=-1).values
    mask = torch.ones((8,), dtype=torch.bool)
    gen_tokens = torch.zeros((8,), dtype=torch.long)

    # Late step >= 0.5*T must match Strict Det deterministically
    res_late = select_stage2_positions(
        max_prob_row=max_p, sample_probs_row=probs, gen_tokens_row=gen_tokens, gen_mask_row=mask,
        stop_token_ids=(5,), k_tok=2, step_idx=4, total_steps=8, alg="strict_tpp",
        rac_enable=True, rac_early_window_frac=0.5, generator=torch.Generator().manual_seed(99),
    )
    det_idx = torch.topk(max_p, k=2).indices
    assert torch.equal(torch.sort(res_late["selected_idx"]).values, torch.sort(det_idx).values)
    assert res_late["rac_res"] is None

    # Block clipping B_local = 0 collapses RAC to exact Q0 (U=0, R=0, KL=0)
    res_b0 = evaluate_rac_subset_policy(
        max_p, compute_stop_content_signals(probs, (5,))["e"], compute_stop_content_signals(probs, (5,))["c"],
        compute_stop_content_signals(probs, (5,))["w"], mask, boundary_pos=0, k_tok=2,
        gen_tokens_row=gen_tokens, stop_token_ids=(5,),
    )
    assert res_b0["expected_u"] == 0.0
    assert res_b0["expected_r"] == 0.0
    assert np.isclose(res_b0["policy_kl_vs_q0"], 0.0, atol=1e-8)


def test_dream_llada_block_integration_and_stage1_hash_compat() -> None:
    # 1. Verify Stage I config_hash for s1_llada_stpp_tr06_ts06_at00_k8 stays identical!
    s1_meta = json.loads((ROOT / "results/stage1_premethod/clean_temp_factorial/s1_llada_stpp_tr06_ts06_at00_k8/run_meta.json").read_text())
    s1_payload = {
        "model": s1_meta["model"], "revision": s1_meta["revision"], "arch": s1_meta["arch"],
        "precision": s1_meta["precision"], "datasets": s1_meta["datasets"], "split": s1_meta["split"],
        "k": s1_meta["k"], "alg": s1_meta["alg"], "steps": s1_meta["steps"], "steps_ratio": s1_meta["steps_ratio"],
        "max_new_tokens": s1_meta["max_new_tokens"], "temperature": s1_meta["temperature"],
        "rank_temperature": s1_meta["rank_temperature"], "rank_apply_top_p": s1_meta["rank_apply_top_p"],
        "top_p": s1_meta["top_p"], "alg_temp": s1_meta["alg_temp"], "alg_temp_schedule": s1_meta["alg_temp_schedule"],
        "preserve_stop_commitments": s1_meta["preserve_stop_commitments"],
        "sas_commit": s1_meta["sas_commit"], "sas_early_frac": None, "sas_min_content": None,
        "sn_coe_mode": s1_meta["sn_coe_mode"], "sn_coe_target_disp": None, "sn_coe_z_temp": None,
        "eos_suppress_frac": s1_meta["eos_suppress_frac"], "eoser_min_gamma": s1_meta["eoser_min_gamma"],
        "eoser_mode": s1_meta["eoser_mode"], "taps_sigma": s1_meta["taps_sigma"],
        "use_ass_schedule": s1_meta["use_ass_schedule"], "forbid_stop_at_pos0": s1_meta["forbid_stop_at_pos0"],
        "block_length": s1_meta["block_length"], "prompt_mode": s1_meta["prompt_mode"],
        "open_prompt_mode": s1_meta["open_prompt_mode"], "seed": s1_meta["seed"],
    }
    assert compute_run_config_hash(s1_payload) == s1_meta["config_hash"]

    # 2. End-to-end CPU integration on Dream, LLaDA, Block Diffusion (with RAC + H1)
    class _Tok:
        pad_token_id = 0
        def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
            b = len(prompts)
            return {"input_ids": torch.ones((b, 4), dtype=torch.long), "attention_mask": torch.ones((b, 4), dtype=torch.long)}
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in ids)
        def convert_ids_to_tokens(self, tid: int) -> str:
            return f"w{tid}"

    class _Mod:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=10)
        def __call__(self, x: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            b, l = x.shape
            logits = torch.zeros((b, l, 12), dtype=torch.float32)
            logits[:, :, 2:6] = 1.0
            logits[:, :, 11] = 0.5
            return SimpleNamespace(logits=logits)

    tok, mod = _Tok(), _Mod()
    out_d = generate_dream_batch(
        mod, tok, ["p1"], max_new_tokens=8, steps=4, alg="strict_tpp", temperature=0.6, top_p=0.95,
        stop_token_ids=(11,), rank_temperature=0.6, rank_apply_top_p=False,
        rac_enable=True, rac_prior="pl15", rac_alpha=3.0, rac_gamma=6.0, hazard_eta_max=2.0,
    )
    assert out_d["gen_ids"].shape == (1, 8) and "stage2_telemetry" in out_d

    out_l = generate_llada_batch(
        mod, tok, ["p1"], max_new_tokens=8, steps=4, alg="strict_tpp", temperature=0.6, top_p=0.95,
        mask_token_id=10, stop_token_ids=(11,), rank_temperature=0.6, rank_apply_top_p=False,
        rac_enable=True, rac_prior="pl15", rac_alpha=3.0, rac_gamma=6.0,
    )
    assert out_l["gen_ids"].shape == (1, 8) and "stage2_telemetry" in out_l

    out_b = generate_block_order_batch(
        mod, tok, ["p1"], arch="sdar", max_new_tokens=8, steps=4, block_length=4,
        temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42, mask_token_id=10, stop_token_ids=(11,),
        alg="strict_tpp", rank_temperature=0.6, rank_apply_top_p=False,
        rac_enable=True, rac_prior="pl15", rac_alpha=3.0, rac_gamma=6.0,
    )
    assert out_b["gen_ids"].shape == (1, 8) and "stage2_telemetry" in out_b and out_b["nfe"] == 4
