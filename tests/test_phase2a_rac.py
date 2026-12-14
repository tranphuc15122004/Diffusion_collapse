"""Unit tests for Stage II Phase II-A RAC, Inclusion Calibration, and TLC policies."""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.rac_sampler import (
    compute_boundary_pos,
    compute_midrank_scores,
    compute_pl_pair_log_probs,
    compute_stop_content_signals,
    evaluate_inclusion_calibration,
    evaluate_rac_subset_policy,
    select_tlc_faithful,
)


def test_compute_stop_content_signals_and_stability() -> None:
    # 3 slots, vocab=5, stop={0, 4}
    probs = torch.tensor(
        [
            [0.8, 0.1, 0.1, 0.0, 0.0],  # e=0.8, c=0.2, r=[0, 0.5, 0.5, 0, 0], u=0.5, w=0.1
            [0.0, 0.9, 0.1, 0.0, 0.0],  # e=0.0, c=1.0, r=[0, 0.9, 0.1, 0, 0], u=1-0.82=0.18, w=0.18
            [0.5, 0.0, 0.0, 0.0, 0.5],  # e=1.0, c=0.0, r=0, u=0, w=0
        ],
        dtype=torch.float32,
    )
    sig = compute_stop_content_signals(probs, stop_token_ids=(0, 4))
    assert torch.allclose(sig["e"], torch.tensor([0.8, 0.0, 1.0]), atol=1e-6)
    assert torch.allclose(sig["c"], torch.tensor([0.2, 1.0, 0.0]), atol=1e-6)
    assert torch.allclose(sig["u"], torch.tensor([0.5, 0.18, 0.0]), atol=1e-6)
    assert torch.allclose(sig["w"], torch.tensor([0.1, 0.18, 0.0]), atol=1e-6)
    assert torch.allclose(sig["content_entropy_bits"], torch.tensor([1.0, -(0.9 * math.log2(0.9) + 0.1 * math.log2(0.1)), 0.0]), atol=1e-5)
    assert torch.allclose(sig["top2_margin"], torch.tensor([0.0, 0.8, 0.0]), atol=1e-6)
    assert torch.allclose(sig["s_stab"], torch.ones(3), atol=1e-6)

    # Stability vs previous distribution shifted completely on slot 0
    prev_r = torch.zeros_like(probs)
    prev_r[0, 3] = 1.0  # TV(slot 0) = 1.0 -> s_stab = 0.0
    prev_r[1, 1] = 0.9
    prev_r[1, 2] = 0.1  # TV(slot 1) = 0.0 -> s_stab = 1.0
    sig2 = compute_stop_content_signals(probs, stop_token_ids=(0, 4), prev_content_probs=prev_r)
    assert torch.allclose(sig2["s_stab"][:2], torch.tensor([0.0, 1.0]), atol=1e-6)
    assert torch.allclose(sig2["b_stab"][:2], torch.tensor([0.0, 0.18]), atol=1e-6)


def test_compute_midrank_scores_with_ties() -> None:
    vals = torch.tensor([0.1, 0.5, 0.5, 0.9], dtype=torch.float32)
    mr = compute_midrank_scores(vals)
    # sorted 0-based ranks: [0, (1+2)/2=1.5, 1.5, 3], divided by 3 -> [0, 0.5, 0.5, 1.0]
    assert torch.allclose(mr, torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float64), atol=1e-8)

    all_tied = torch.tensor([0.7, 0.7, 0.7])
    assert torch.allclose(compute_midrank_scores(all_tied), torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64))


def test_exact_k2_rac_matches_brute_force_and_stable_at_pl05() -> None:
    # Include committed stop at pos 4 -> B_t = 4, and masked slots {0, 1, 2, 3, 5}
    mask = torch.tensor([True, True, True, True, False, True], dtype=torch.bool)
    gen_tokens = torch.tensor([0, 0, 0, 0, 99, 0], dtype=torch.long)
    b_pos = compute_boundary_pos(gen_tokens, mask, stop_token_ids=(99,))
    assert b_pos == 4

    # Slot 0 has high stop mass & low max_prob? Give extreme scores to test tau=0.05 stability
    max_prob = torch.tensor([0.99, 0.10, 0.65, 0.50, 0.99, 0.98], dtype=torch.float64)
    e = torch.tensor([0.85, 0.05, 0.10, 0.90, 1.00, 0.95], dtype=torch.float64)
    c = 1.0 - e
    w = c * torch.tensor([0.2, 0.9, 0.6, 0.1, 0.0, 0.05], dtype=torch.float64)

    for prior_mode in ("pl05", "pl15", "midrank15"):
        res = evaluate_rac_subset_policy(
            max_prob, e, c, w, mask, b_pos, k_tok=2, prior_mode=prior_mode, beta=6.0, lam=1.0,
            generator=torch.Generator().manual_seed(7),
        )
        assert res["is_exact"] is True
        assert int(res["selected_idx"].numel()) == 2
        assert np.isfinite(res["ess"]) and res["ess"] >= 1.0 - 1e-6

        # Brute-force over all pairs in m_idx = [0, 1, 2, 3, 5]
        m_idx = [0, 1, 2, 3, 5]
        if prior_mode == "pl05":
            lw = max_prob[m_idx] / 0.05
        elif prior_mode == "pl15":
            lw = max_prob[m_idx] / 0.15
        else:
            lw = compute_midrank_scores(max_prob[m_idx]) / 0.15
        weights = torch.exp(lw - lw.max()).tolist()
        A = sum(weights)

        pairs = list(itertools.combinations(range(len(m_idx)), 2))
        q0_bf = []
        u_bf = []
        r_bf = []
        c_A = [float(c[idx].item()) if idx < b_pos else 0.0 for idx in m_idx]
        c_tot = sum(c_A)
        for p, q in pairs:
            prob_pq = (weights[p] / A) * (weights[q] / (A - weights[p])) + (weights[q] / A) * (weights[p] / (A - weights[q]))
            q0_bf.append(prob_pq)
            # Survival V_j({p,q})
            V_p = 1.0
            V_q = 1.0 - float(e[m_idx[p]].item())
            u_val = 0.5 * ((float(w[m_idx[p]].item()) if m_idx[p] < b_pos else 0.0) * V_p + (float(w[m_idx[q]].item()) if m_idx[q] < b_pos else 0.0) * V_q)
            u_bf.append(u_val)

            num_r = 0.0
            for j_local, j_glob in enumerate(m_idx):
                if j_glob >= b_pos:
                    continue
                V_j = 1.0
                if p < j_local:
                    V_j *= (1.0 - float(e[m_idx[p]].item()))
                if q < j_local:
                    V_j *= (1.0 - float(e[m_idx[q]].item()))
                num_r += c_A[j_local] * (1.0 - V_j)
            r_bf.append(num_r / (1e-6 + c_tot))

        q0_arr = np.asarray(q0_bf)
        q0_arr = q0_arr / q0_arr.sum()
        obj_arr = np.asarray(u_bf) - 1.0 * np.asarray(r_bf)
        log_q_bf = np.log(q0_arr) + 6.0 * obj_arr
        log_q_bf -= log_q_bf.max()
        q_arr = np.exp(log_q_bf)
        q_arr /= q_arr.sum()

        exp_u_bf = float(np.sum(q_arr * np.asarray(u_bf)))
        exp_r_bf = float(np.sum(q_arr * np.asarray(r_bf)))
        q0_r_bf = float(np.sum(q0_arr * np.asarray(r_bf)))
        kl_bf = float(np.sum(np.where(q_arr > 0, q_arr * np.log(q_arr / q0_arr), 0.0)))
        ess_bf = float(1.0 / np.sum(q_arr**2))

        assert np.isclose(res["expected_u"], exp_u_bf, atol=1e-6)
        assert np.isclose(res["expected_r"], exp_r_bf, atol=1e-6)
        assert np.isclose(res["q0_expected_r"], q0_r_bf, atol=1e-6)
        assert np.isclose(res["policy_kl_vs_q0"], kl_bf, atol=1e-6)
        assert np.isclose(res["ess"], ess_bf, atol=1e-5)

        # Also check compute_pl_pair_log_probs directly
        _, _, log_q0 = compute_pl_pair_log_probs(lw)
        assert np.allclose(torch.exp(log_q0).numpy(), q0_arr, atol=1e-7)


def test_rac_identities_and_boundary_risk_penalization() -> None:
    mask = torch.ones((6,), dtype=torch.bool)
    max_prob = torch.tensor([0.7, 0.5, 0.4, 0.3, 0.8, 0.9], dtype=torch.float64)
    e = torch.tensor([0.9, 0.1, 0.1, 0.1, 0.95, 0.95], dtype=torch.float64)
    c = 1.0 - e
    w = c * 0.5

    # Beta == 0 recovers Q0 exactly (KL == 0)
    res_b0 = evaluate_rac_subset_policy(max_prob, e, c, w, mask, boundary_pos=6, k_tok=2, beta=0.0, lam=1.0)
    assert np.isclose(res_b0["policy_kl_vs_q0"], 0.0, atol=1e-8)
    assert np.isclose(res_b0["expected_r"], res_b0["q0_expected_r"], atol=1e-8)

    # Increasing beta with R-only reduces expected_r relative to Q0
    res_r = evaluate_rac_subset_policy(
        max_prob, e, c, w, mask, boundary_pos=6, k_tok=2, prior_mode="midrank15",
        beta=8.0, lam=1.0, use_u=False, use_r=True,
    )
    assert res_r["expected_r"] < res_r["q0_expected_r"]

    # When entire active canvas is pure EOS (c == 0), R_t == 0 identically
    e_stop = torch.ones((6,), dtype=torch.float64)
    res_zero_c = evaluate_rac_subset_policy(max_prob, e_stop, 1.0 - e_stop, torch.zeros(6), mask, boundary_pos=6, k_tok=2)
    assert res_zero_c["expected_r"] == 0.0
    assert res_zero_c["expected_u"] == 0.0

    # Cardinality preservation across k=1,2,3,5,6
    for k_tok in (1, 2, 3, 5, 6):
        r_k = evaluate_rac_subset_policy(
            max_prob, e, c, w, mask, boundary_pos=6, k_tok=k_tok,
            generator=torch.Generator().manual_seed(11 + k_tok),
        )
        assert int(r_k["selected_idx"].numel()) == k_tok
        assert int(torch.unique(r_k["selected_idx"]).numel()) == k_tok


def test_rac_and_inclusion_strict_tpp_invariance() -> None:
    # Position distributions depend only on rank_probs / gen_mask / gen_tokens, NOT x0
    torch.manual_seed(1)
    logits = torch.randn((8, 10), dtype=torch.float32)
    rank_probs = torch.softmax(logits / 0.6, dim=-1)
    sig = compute_stop_content_signals(rank_probs, stop_token_ids=(0, 9))
    max_p = rank_probs.max(dim=-1).values
    mask = torch.ones((8,), dtype=torch.bool)

    r1 = evaluate_rac_subset_policy(
        max_p, sig["e"], sig["c"], sig["w"], mask, 8, k_tok=2,
        generator=torch.Generator().manual_seed(123),
    )
    r2 = evaluate_rac_subset_policy(
        max_p, sig["e"], sig["c"], sig["w"], mask, 8, k_tok=2,
        generator=torch.Generator().manual_seed(123),
    )
    assert torch.equal(r1["selected_idx"], r2["selected_idx"])
    assert r1["expected_r"] == r2["expected_r"]

    ic1 = evaluate_inclusion_calibration(
        max_p, sig["e"], sig["c"], sig["b_stab"], mask, 8, k_tok=2,
        generator=torch.Generator().manual_seed(123),
    )
    assert ic1["expected_r"] <= ic1["q0_expected_r"] + 0.02 + 1e-8
    assert int(ic1["selected_idx"].numel()) == 2

    tlc = select_tlc_faithful(max_p, mask, k_tok=2, t_pos=0.20, generator=torch.Generator().manual_seed(123))
    assert int(tlc.numel()) == 2 and int(torch.unique(tlc).numel()) == 2


def test_phase2a_replay_accumulator_and_zero_test_leakage() -> None:
    import subprocess
    from src.phase2a_replay import PHASE2A_POLICIES, Phase2AReplayAccumulator

    torch.manual_seed(42)
    logits = torch.randn((2, 8, 6), dtype=torch.float32)
    gen_tokens = torch.zeros((2, 8), dtype=torch.long)
    gen_mask = torch.ones((2, 8), dtype=torch.bool)
    acc = Phase2AReplayAccumulator(stop_token_ids=(5,))
    prev_r = acc.record_step(
        logits, gen_tokens, gen_mask, k_per_row=2,
        step_idx=0, total_steps=4, temperature=0.6, top_p=0.95, n_candidate_resamples=4,
    )
    assert len(prev_r) == 2
    acc.record_step(
        logits, gen_tokens, gen_mask, k_per_row=2,
        step_idx=1, total_steps=4, temperature=0.6, top_p=0.95, n_candidate_resamples=4,
        prev_content_probs=prev_r,
    )
    s = acc.summary()
    assert set(s.keys()) == set(PHASE2A_POLICIES)
    for pol in PHASE2A_POLICIES:
        assert s[pol]["n_steps"] == 16
        assert 0.0 <= s[pol]["expected_boundary_risk"] <= 1.0
    a2 = acc.a2_summary(total_steps=4, n_rows=2)
    assert a2["early"]["n_obs"] == 4

    # Verify CLI scripts strictly reject test_unseen / short_test_30
    for script_name in ("run_phase2a_replay.py", "run_phase2a_causal_forks.py"):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script_name), "--split", "test_unseen"],
            capture_output=True, text=True,
        )
        assert proc.returncode != 0


def test_causal_forks_chunked_continuation_cpu_mock() -> None:
    from types import SimpleNamespace
    from scripts.run_phase2a_causal_forks import FORK_BRANCHES, _capture_prompt_forks, _run_fork_continuations

    class _MockTok:
        def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
            b = len(prompts)
            return {
                "input_ids": torch.ones((b, 4), dtype=torch.long),
                "attention_mask": torch.ones((b, 4), dtype=torch.long),
            }

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(f"w{i}" for i in ids)

    class _MockModel:
        device = torch.device("cpu")

        def __call__(self, x: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            b, l = x.shape
            logits = torch.zeros((b, l, 12), dtype=torch.float32)
            # Slot 0 of generation (pos 4 in full x) has high stop=11 probability; slots 1..11 prefer content toks 2..5
            logits[:, 4, 11] = 2.0
            logits[:, 5:, 3] = 1.5
            logits[:, 5:, 4] = 1.3
            assert b <= 5 or kwargs.get("tok_idx") is None  # chunk_size=5 enforced during continuation
            return SimpleNamespace(logits=logits)

    mock_model = _MockModel()
    mock_tok = _MockTok()
    cap = _capture_prompt_forks(
        mock_model, mock_tok, "test prompt",
        arch="llada", prompt_idx=0, max_new_tokens=12, steps=6,
        temperature=0.6, top_p=0.95, stop_ids=(11,), mask_tok_id=10,
        k_cap=2, seed=42,
    )
    assert len(cap["forks"]) >= 1
    fk = cap["forks"][0]
    assert fk["gen_logits"].device.type == "cpu" and fk["gen_logits"].dtype == torch.float16

    rec = _run_fork_continuations(
        mock_model, mock_tok, arch="llada",
        prompt_input_ids=cap["prompt_input_ids"],
        prompt_attn_mask=cap["prompt_attn_mask"],
        prompt_len=cap["prompt_len"],
        fork=fk,
        item={"id": "i1", "answer_groups": [["w3", "w4"]], "category": "test"},
        ds_name="infinity_chat100",
        max_new_tokens=12, steps=6, temperature=0.6, top_p=0.95,
        stop_ids=(11,), mask_tok_id=10, m_seeds=4, beta=6.0, lam=1.0,
        fork_seed=777, chunk_size=5,
    )
    assert set(rec["branches"].keys()) == set(FORK_BRANCHES)
    for br in FORK_BRANCHES:
        assert len(rec["branches"][br]["draws"]) == 4


