"""Comprehensive CPU unit tests for Stage II-F Role-Constrained Decoding (RCD)."""

from __future__ import annotations

from collections import Counter
import itertools
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_matched_temp_control import score_short_run
from scripts.analyze_stage2f import (
    _audit_stage2f_zero_leakage,
    _compute_block_stop_length_stats,
    _compute_covqa_pair_safe,
    _evaluate_f3_amendment_guardrails,
)
from scripts.run_benchmark import compute_run_config_hash, select_items
from scripts.run_stage2f_b200 import (
    FORBIDDEN_SPLITS,
    _run_f0_replay,
    _run_f2_forks,
    build_stage2f_tasks,
    is_task_complete,
    run_preflight,
    validate_stage2f_split,
)
from src.block_order_sampler import generate_block_order_batch
from src.data_utils import decode_ids_clipped_at_stop
from src.llada_sampler import generate_llada_batch
import src.model_loader as model_loader_mod
from src.model_loader import generate_dream_batch
from src.phase2f_replay import Phase2FReplayAccumulator, run_stage2f_forks
from src.rcd_sampler import (
    ROLE_FMT,
    ROLE_LEX,
    ROLE_MASK,
    ROLE_STOP,
    _eval_unconstrained_cp_stats,
    build_binary_role_table,
    build_role_lookup_table,
    calibrate_unconstrained_control,
    select_rcd_positions_batch,
)


def _brute_force_rcd(
    m_vals: list[float],
    e_vals: list[float],
    ell_vals: list[float],
    mask_pos: list[int],
    b_pos: int,
    k: int,
    tau: float,
    lam: float,
    eta: float,
    floor_mode: str,
    neighbor_bit: bool,
    gen_tokens_row: list[int],
    gen_mask_row: list[bool],
    stop_id: int = 1,
    lex_id: int = 3,
) -> dict[str, Any]:
    """Independent exact enumeration of subsets S subseteq M with |S|=k."""
    seq_len = len(gen_tokens_row)
    # Visible lexical denominator before b_pos
    d_l = 0.0
    r_vals = [0.0] * seq_len
    for j in range(b_pos):
        if gen_mask_row[j]:
            d_l += ell_vals[j]
        elif gen_tokens_row[j] == lex_id:
            d_l += 1.0
    denom = max(1.0, d_l)
    for i in mask_pos:
        if i < b_pos:
            # suffix visible lexical mass strictly to the right of i and < b_pos
            sfx = 0.0
            for j in range(i + 1, b_pos):
                if gen_mask_row[j]:
                    sfx += ell_vals[j]
                elif gen_tokens_row[j] == lex_id:
                    sfx += 1.0
            r_vals[i] = e_vals[i] * (sfx / denom)
        else:
            r_vals[i] = 0.0

    # Local masked vector
    n_m = len(mask_pos)
    a_loc = [ell_vals[mask_pos[idx]] if mask_pos[idx] < b_pos else 0.0 for idx in range(n_m)]
    n_lead = max(0, n_m - k + 1)
    a_star = max(a_loc[:n_lead]) if (n_m > 0 and k > 0 and n_lead > 0) else 0.0

    subsets = list(itertools.combinations(range(n_m), k))
    cp_logits: list[float] = []
    plam_logits: list[float] = []
    a1_list: list[float] = []
    rbar_list: list[float] = []

    for sub in subsets:
        abs_sub = [mask_pos[idx] for idx in sub]
        m_sum = sum(m_vals[p] for p in abs_sub)
        r_sum = sum(r_vals[p] for p in abs_sub)
        if neighbor_bit:
            sub_set = set(sub)
            for pos_idx in sub:
                if pos_idx > 0 and (pos_idx - 1) not in sub_set:
                    abs_j = mask_pos[pos_idx]
                    abs_prev = mask_pos[pos_idx - 1]
                    if abs_j < b_pos and abs_prev == abs_j - 1:
                        r_sum += e_vals[abs_j] * (ell_vals[abs_prev] / denom)

        cp_logits.append(m_sum / tau)
        plam_logits.append(m_sum / tau - lam * r_sum)
        a1_list.append(a_loc[sub[0]] if k > 0 else 0.0)
        rbar_list.append(r_sum)

    def _softmax(xs: list[float]) -> list[float]:
        mx = max(xs)
        ex = [math.exp(x - mx) for x in xs]
        s = sum(ex)
        return [v / s for v in ex]

    p_cp = _softmax(cp_logits)
    p_lam = _softmax(plam_logits)
    base_opp = sum(p * a for p, a in zip(p_lam, a1_list))

    if floor_mode == "squared":
        target = eta * (a_star ** 2)
    elif floor_mode == "proportional":
        target = eta * a_star
    elif floor_mode == "none":
        target = 0.0
    else:
        raise ValueError(floor_mode)

    binding = (k > 0) and (a_star > 0.0) and (eta > 0.0) and (floor_mode != "none") and (base_opp < target - 1e-12)
    nu = 0.0
    if binding:
        # 1D safeguarded bisection on strictly increasing E_nu[A1]
        lo, hi = 0.0, 1.0
        for _ in range(80):
            q_hi = _softmax([u + hi * a for u, a in zip(plam_logits, a1_list)])
            if sum(q * a for q, a in zip(q_hi, a1_list)) >= target:
                break
            hi *= 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            q_mid = _softmax([u + mid * a for u, a in zip(plam_logits, a1_list)])
            if sum(q * a for q, a in zip(q_mid, a1_list)) >= target:
                hi = mid
            else:
                lo = mid
        nu = 0.5 * (lo + hi)

    q_star = _softmax([u + nu * a for u, a in zip(plam_logits, a1_list)])
    achieved_opp = sum(q * a for q, a in zip(q_star, a1_list))
    kl_cp = sum(q * math.log(max(q, 1e-300) / max(p, 1e-300)) for q, p in zip(q_star, p_cp) if q > 1e-15)
    kl_plam = sum(q * math.log(max(q, 1e-300) / max(p, 1e-300)) for q, p in zip(q_star, p_lam) if q > 1e-15)
    tv_plam = 0.5 * sum(abs(q - p) for q, p in zip(q_star, p_lam))
    exp_rbar = sum(q * r for q, r in zip(q_star, rbar_list))
    return {
        "subsets": subsets,
        "q_star": q_star,
        "A_star": a_star,
        "base_opp": base_opp,
        "achieved_opp": achieved_opp,
        "opp_deficit": max(0.0, a_star - base_opp),
        "binding": binding,
        "nu": nu,
        "kl_vs_cp": kl_cp,
        "kl_vs_plam": kl_plam,
        "tv_vs_plam": tv_plam,
        "exp_rbar": exp_rbar,
    }


def _make_sample_probs_from_roles(
    e_vals: list[float],
    ell_vals: list[float],
    vocab_size: int = 6,
    stop_id: int = 1,
    lex_id: int = 3,
    fmt_id: int = 2,
) -> torch.Tensor:
    seq_len = len(e_vals)
    probs = torch.zeros((1, seq_len, vocab_size), dtype=torch.float64)
    for j in range(seq_len):
        ej = float(e_vals[j])
        lj = float(ell_vals[j])
        fj = max(0.0, 1.0 - ej - lj)
        probs[0, j, stop_id] = ej
        probs[0, j, lex_id] = lj
        probs[0, j, fmt_id] = fj
    return probs


def test_batched_dp_exactness_vs_bruteforce_all_variants() -> None:
    rng = np.random.default_rng(20261215)
    rt = build_binary_role_table(vocab_size=6, stop_token_ids=(1,), mask_token_id=0, fmt_token_ids=(2,), device="cpu")

    # Exhaustive sweep M=1..7, k=1..M across floor modes and neighbor_bit
    checked = 0
    for m_len in range(1, 8):
        for k in range(1, m_len + 1):
            for floor_mode in ("squared", "proportional", "none"):
                for neighbor_bit in (False, True):
                    # Construct canvas with committed content + mask + late stop
                    canvas = [3] + [0] * m_len + [1, 3]
                    gen_mask = [False] + [True] * m_len + [False, False]
                    seq_len = len(canvas)
                    e_vals = [0.0] * seq_len
                    ell_vals = [0.0] * seq_len
                    m_vals = [0.99] * seq_len
                    for pos in range(1, m_len + 1):
                        # Bias first masked slot toward higher stop probability to trigger floor binding frequently
                        e_v = float(rng.uniform(0.65, 0.96)) if pos == 1 else float(rng.uniform(0.05, 0.85))
                        f_v = float(rng.uniform(0.0, max(0.0, 0.9 - e_v)))
                        l_v = max(0.0, 1.0 - e_v - f_v)
                        e_vals[pos] = e_v
                        ell_vals[pos] = l_v
                        m_vals[pos] = float(rng.uniform(0.35, 0.97))

                    sp = _make_sample_probs_from_roles(e_vals, ell_vals)
                    mp = torch.tensor([m_vals], dtype=torch.float64)
                    gt = torch.tensor([canvas], dtype=torch.long)
                    gm = torch.tensor([gen_mask], dtype=torch.bool)
                    m_pos = [j for j, flag in enumerate(gen_mask) if flag]
                    b_pos = 1 + m_len

                    bf = _brute_force_rcd(
                        m_vals, e_vals, ell_vals, m_pos, b_pos, k=k,
                        tau=0.15, lam=18.0, eta=0.05, floor_mode=floor_mode,
                        neighbor_bit=neighbor_bit, gen_tokens_row=canvas, gen_mask_row=gen_mask,
                    )
                    out = select_rcd_positions_batch(
                        max_prob=mp, sample_probs=sp, gen_tokens=gt, gen_mask=gm,
                        role_table=rt, k_per_row=k, tau=0.15, lam=18.0, eta=0.05,
                        floor_mode=floor_mode, neighbor_bit=neighbor_bit,
                        generator=torch.Generator().manual_seed(7),
                    )
                    met = out["metrics"]
                    assert abs(float(met["A_star"][0].item()) - bf["A_star"]) < 1e-12
                    assert abs(float(met["base_opp"][0].item()) - bf["base_opp"]) < 1e-12
                    assert abs(float(met["achieved_opp"][0].item()) - bf["achieved_opp"]) < 1e-12
                    assert abs(float(met["opp_deficit"][0].item()) - bf["opp_deficit"]) < 1e-12
                    assert bool(met["binding"][0].item()) == bf["binding"]
                    if bf["binding"]:
                        assert abs(float(met["nu"][0].item()) - bf["nu"]) < 1e-10
                    assert abs(float(met["kl_vs_cp"][0].item()) - bf["kl_vs_cp"]) < 1e-12
                    assert abs(float(met["kl_vs_plam"][0].item()) - bf["kl_vs_plam"]) < 1e-12
                    assert abs(float(met["tv_vs_plam"][0].item()) - bf["tv_vs_plam"]) < 1e-12
                    assert abs(float(met["exp_rbar"][0].item()) - bf["exp_rbar"]) < 1e-12

                    # Verify float32 input parity cleanly within < 1e-5
                    if m_len == 5 and k == 2:
                        out32 = select_rcd_positions_batch(
                            max_prob=mp.float(), sample_probs=sp.float(), gen_tokens=gt, gen_mask=gm,
                            role_table=rt, k_per_row=k, tau=0.15, lam=18.0, eta=0.05,
                            floor_mode=floor_mode, neighbor_bit=neighbor_bit,
                        )
                        assert abs(float(out32["metrics"]["achieved_opp"][0].item()) - bf["achieved_opp"]) < 1e-5
                        assert abs(float(out32["metrics"]["exp_rbar"][0].item()) - bf["exp_rbar"]) < 1e-5
                        assert abs(float(out32["metrics"]["kl_vs_plam"][0].item()) - bf["kl_vs_plam"]) < 1e-5
                    checked += 1

    assert checked == sum(m for m in range(1, 8)) * 6


def test_dp_edge_cases_heterogeneous_batch_and_sampling_distribution() -> None:
    rt = build_binary_role_table(vocab_size=6, stop_token_ids=(1,), mask_token_id=0, fmt_token_ids=(2,), device="cpu")

    # 1. Edge cases: k=0, k=M, A_*=0 (all stop/fmt), B=0 (stop at pos 0), eta=0
    sp = _make_sample_probs_from_roles([0.9, 0.2, 0.8], [0.0, 0.0, 0.0])  # zero lex everywhere -> A_*=0
    mp = torch.tensor([[0.9, 0.7, 0.8]], dtype=torch.float64)
    gt = torch.zeros((1, 3), dtype=torch.long)
    gm = torch.ones((1, 3), dtype=torch.bool)

    out_k0 = select_rcd_positions_batch(max_prob=mp, sample_probs=sp, gen_tokens=gt, gen_mask=gm, role_table=rt, k_per_row=0, eta=0.05)
    assert out_k0["selected_idx"][0].numel() == 0
    assert float(out_k0["metrics"]["kl_vs_cp"][0].item()) == 0.0

    out_a0 = select_rcd_positions_batch(max_prob=mp, sample_probs=sp, gen_tokens=gt, gen_mask=gm, role_table=rt, k_per_row=2, eta=0.05)
    assert bool(out_a0["metrics"]["binding"][0].item()) is False
    assert float(out_a0["metrics"]["A_star"][0].item()) == 0.0
    assert float(out_a0["metrics"]["nu"][0].item()) == 0.0

    # B=0 (stop already committed at pos 0)
    sp_b0 = _make_sample_probs_from_roles([1.0, 0.1, 0.1, 0.1], [0.0, 0.8, 0.7, 0.6])
    gt_b0 = torch.tensor([[1, 0, 0, 0]], dtype=torch.long)
    gm_b0 = torch.tensor([[False, True, True, True]], dtype=torch.bool)
    out_b0 = select_rcd_positions_batch(max_prob=torch.tensor([[0.99, 0.5, 0.6, 0.7]]), sample_probs=sp_b0, gen_tokens=gt_b0, gen_mask=gm_b0, role_table=rt, k_per_row=2, eta=0.05)
    assert float(out_b0["metrics"]["A_star"][0].item()) == 0.0
    assert float(out_b0["metrics"]["exp_rbar"][0].item()) == 0.0
    assert float(out_b0["metrics"]["kl_vs_cp"][0].item()) == 0.0

    # eta=0 -> non-binding
    gt_full = torch.zeros((1, 4), dtype=torch.long)
    gm_full = torch.ones((1, 4), dtype=torch.bool)
    out_eta0 = select_rcd_positions_batch(max_prob=torch.tensor([[0.8, 0.5, 0.6, 0.7]]), sample_probs=sp_b0, gen_tokens=gt_full, gen_mask=gm_full, role_table=rt, k_per_row=2, eta=0.0)
    assert bool(out_eta0["metrics"]["binding"][0].item()) is False
    assert float(out_eta0["metrics"]["kl_vs_plam"][0].item()) == 0.0

    # 2. Heterogeneous batch: mixed (n_m, k) and boundaries vs single-row solves
    mp_het = torch.tensor([
        [0.9, 0.7, 0.5, 0.8, 0.4, 0.3],
        [0.95, 0.85, 0.4, 0.6, 0.7, 0.55],
    ], dtype=torch.float64)
    sp_het = torch.cat([
        _make_sample_probs_from_roles([0.85, 0.2, 0.3, 0.1, 0.7, 0.2], [0.1, 0.7, 0.6, 0.8, 0.2, 0.7]),
        _make_sample_probs_from_roles([0.9, 0.1, 0.5, 0.4, 0.2, 0.6], [0.05, 0.8, 0.4, 0.5, 0.7, 0.3]),
    ], dim=0)
    gt_het = torch.tensor([
        [0, 3, 0, 0, 1, 0],   # n_m=4, B=4
        [0, 0, 0, 0, 0, 0],   # n_m=6, B=6
    ], dtype=torch.long)
    gm_het = torch.tensor([
        [True, False, True, True, False, True],
        [True, True, True, True, True, True],
    ], dtype=torch.bool)
    out_het = select_rcd_positions_batch(
        max_prob=mp_het, sample_probs=sp_het, gen_tokens=gt_het, gen_mask=gm_het,
        role_table=rt, k_per_row=[2, 3], tau=0.15, lam=18.0, eta=0.05,
    )
    assert out_het["metrics"]["n_groups"] == 2
    for row_i, k_r in enumerate((2, 3)):
        single = select_rcd_positions_batch(
            max_prob=mp_het[row_i:row_i + 1], sample_probs=sp_het[row_i:row_i + 1],
            gen_tokens=gt_het[row_i:row_i + 1], gen_mask=gm_het[row_i:row_i + 1],
            role_table=rt, k_per_row=k_r, tau=0.15, lam=18.0, eta=0.05,
        )
        assert abs(float(out_het["metrics"]["achieved_opp"][row_i].item()) - float(single["metrics"]["achieved_opp"][0].item())) < 1e-12
        assert abs(float(out_het["metrics"]["exp_rbar"][row_i].item()) - float(single["metrics"]["exp_rbar"][0].item())) < 1e-12
        assert abs(float(out_het["metrics"]["kl_vs_cp"][row_i].item()) - float(single["metrics"]["kl_vs_cp"][0].item())) < 1e-12

    # 3. Monte Carlo sampling verification against exact brute-force Q*(S) (M=5, k=2, neighbor_bit=True, 4000 draws)
    e_mc = [0.88, 0.25, 0.70, 0.15, 0.60]
    ell_mc = [0.08, 0.65, 0.20, 0.75, 0.30]
    m_mc = [0.92, 0.45, 0.80, 0.55, 0.72]
    bf_mc = _brute_force_rcd(
        m_mc, e_mc, ell_mc, [0, 1, 2, 3, 4], 5, k=2,
        tau=0.15, lam=18.0, eta=0.05, floor_mode="squared", neighbor_bit=True,
        gen_tokens_row=[0] * 5, gen_mask_row=[True] * 5,
    )
    n_draws = 4000
    sp_mc = _make_sample_probs_from_roles(e_mc, ell_mc).expand(n_draws, -1, -1).contiguous()
    mp_mc = torch.tensor([m_mc], dtype=torch.float64).expand(n_draws, -1).contiguous()
    gt_mc = torch.zeros((n_draws, 5), dtype=torch.long)
    gm_mc = torch.ones((n_draws, 5), dtype=torch.bool)
    out_mc = select_rcd_positions_batch(
        max_prob=mp_mc, sample_probs=sp_mc, gen_tokens=gt_mc, gen_mask=gm_mc,
        role_table=rt, k_per_row=2, tau=0.15, lam=18.0, eta=0.05,
        floor_mode="squared", neighbor_bit=True, generator=torch.Generator().manual_seed(1234),
    )
    cnt = Counter(tuple(sorted(row.tolist())) for row in out_mc["selected_idx"])
    max_prob_diff = 0.0
    for sub, p_exact in zip(bf_mc["subsets"], bf_mc["q_star"]):
        p_emp = cnt[tuple(sorted(sub))] / float(n_draws)
        max_prob_diff = max(max_prob_diff, abs(p_emp - p_exact))
    assert max_prob_diff < 0.025


def test_four_tier_tokenizer_role_partition_and_unmapped_audit() -> None:
    class _MockTok:
        # 12 mapped tokens (vocab_size will be 15 so 12,13,14 are unmapped)
        all_special_ids = [0, 1, 5]

        def __len__(self) -> int:
            return 12

        def decode(self, ids: list[int], skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False) -> str:
            tid = int(ids[0])
            mapping = {
                0: "<mask>",
                1: "<eos>",
                2: "\n",
                3: " ",
                4: "\u200b",     # Cf -> FMT
                5: "<|role_end|>",  # suppressed special -> FMT
                6: "\x07",       # Cc -> FMT
                7: "hello",      # LEX
                8: "\ue000",     # PUA Co -> LEX
                9: "e\u0301",    # Mn combining -> LEX
                10: "\ufffd",    # decode error / partial UTF-8 fallback -> LEX
                11: "!",         # punctuation -> LEX
            }
            if tid >= 12:
                raise KeyError(tid)
            return mapping[tid]

        def convert_ids_to_tokens(self, tid: int) -> str:
            if tid == 10:
                return "bad_byte_token"  # does not look like literal ufffd -> counted as decode_error -> LEX
            return f"tok_{tid}"

    tok = _MockTok()
    rt = build_role_lookup_table(tok, vocab_size=15, stop_token_ids=(1,), mask_token_id=0, device="cpu")
    rids = rt.role_ids.tolist()
    assert rids[0] == ROLE_MASK
    assert rids[1] == ROLE_STOP
    for fmt_id in (2, 3, 4, 5, 6, 12, 13, 14):
        assert rids[fmt_id] == ROLE_FMT, f"expected FMT for id {fmt_id}"
    for lex_id in (7, 8, 9, 10, 11):
        assert rids[lex_id] == ROLE_LEX, f"expected LEX for id {lex_id}"

    assert rt.audit_meta["n_fmt_unmapped"] == 3
    assert rt.audit_meta["n_lex_unmapped"] == 0
    assert rt.audit_meta["n_incomplete_utf8"] >= 1
    assert rt.audit_meta["n_mask"] == 1
    assert rt.audit_meta["n_stop"] == 1
    assert rt.audit_meta["n_fmt_special"] + rt.audit_meta["n_fmt_unicode"] + rt.audit_meta["n_fmt_unmapped"] == 8
    assert rt.audit_meta["n_lex"] == 5
    assert len(str(rt.audit_meta["role_table_hash"])) == 16

    with pytest.raises(ValueError):
        build_role_lookup_table(tok, vocab_size=15, stop_token_ids=(0, 1), mask_token_id=0, device="cpu")

    probs = torch.softmax(torch.randn((2, 4, 15), dtype=torch.float32), dim=-1)
    # Zero mask prob
    probs[:, :, 0] = 0.0
    probs = probs / probs.sum(dim=-1, keepdim=True)
    e = (probs * rt.stop_mask).sum(dim=-1)
    fmt = (probs * rt.fmt_mask).sum(dim=-1)
    ell = (probs * rt.lex_mask).sum(dim=-1)
    assert torch.allclose(e + fmt + ell, torch.ones_like(e), atol=1e-6)


def test_cpu_end_to_end_samplers_mask_exclusion_and_block_transfer() -> None:
    class _MockTok:
        pad_token_id = 0
        all_special_ids = [10, 11]

        def __len__(self) -> int:
            return 12

        def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
            b = len(prompts)
            return {"input_ids": torch.ones((b, 4), dtype=torch.long), "attention_mask": torch.ones((b, 4), dtype=torch.long)}

        def decode(self, ids: list[int], skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False) -> str:
            if len(ids) == 1:
                if ids[0] == 9:
                    return "\n"
                if ids[0] == 10:
                    return "<mask>"
                if ids[0] == 11:
                    return "<eos>"
            return " ".join(f"w{i}" for i in ids)

        def convert_ids_to_tokens(self, tid: int) -> str:
            return f"tok{tid}"

    class _MockModel:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=10, vocab_size=12)

        def __call__(self, x: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            b, l = x.shape
            logits = torch.zeros((b, l, 12), dtype=torch.float32)
            # Adversarial high logit on MASK id=10! Must be masked out to -inf when rcd_enable or exclude_mask_logit
            logits[:, :, 10] = 100.0
            logits[:, :, 2:6] = 2.0
            logits[:, :, 9] = 1.0
            logits[:, :, 11] = 1.8
            return SimpleNamespace(logits=logits)

    tok, mod = _MockTok(), _MockModel()

    # 1. LLaDA RCD + MASK=-inf exclusion
    out_l = generate_llada_batch(
        mod, tok, ["p1", "p2"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, mask_token_id=10, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_enable=True, rcd_tau=0.15, rcd_lam=18.0, rcd_eta=0.05, rcd_floor_mode="squared",
    )
    assert out_l["gen_ids"].shape == (2, 8)
    assert not bool((out_l["gen_ids"] == 10).any().item())
    assert out_l["stage2_telemetry"]["telemetry_type"] == "rcd"
    for k in ("rcd_binding_rate", "rcd_mean_r_change", "rcd_mean_wall_ms"):
        assert k in out_l["stage2_telemetry"]

    # 2. Dream RCD + exclude_mask_logit
    out_d = generate_dream_batch(
        mod, tok, ["p1"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, stop_token_ids=(11,),
        rank_temperature=0.6, rank_apply_top_p=False,
        rcd_enable=True, rcd_tau=0.15, rcd_lam=18.0, rcd_eta=0.02, rcd_floor_mode="squared",
        exclude_mask_logit=True,
    )
    assert out_d["gen_ids"].shape == (1, 8)
    assert not bool((out_d["gen_ids"] == 10).any().item())
    assert out_d["stage2_telemetry"]["telemetry_type"] == "rcd"

    # 3. Block diffusion (SDAR b=4, L=8, T=4 -> 2 blocks) + by_block telemetry
    out_b = generate_block_order_batch(
        mod, tok, ["p1"], arch="sdar", max_new_tokens=8, steps=4, block_length=4,
        temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42, mask_token_id=10, stop_token_ids=(11,),
        alg="strict_tpp", rank_temperature=0.6, rank_apply_top_p=False,
        rcd_enable=True, rcd_tau=0.15, rcd_lam=18.0, rcd_eta=0.05, rcd_floor_mode="squared",
    )
    assert out_b["gen_ids"].shape == (1, 8)
    assert not bool((out_b["gen_ids"] == 10).any().item())
    tel_b = out_b["stage2_telemetry"]
    assert tel_b["telemetry_type"] == "rcd"
    assert "0" in tel_b["by_block"] and "1" in tel_b["by_block"]
    assert math.isfinite(float(tel_b["rcd_mean_r_change"]))


def test_phase2f_replay_qctrl_and_deterministic_forks() -> None:
    rt = build_binary_role_table(vocab_size=12, stop_token_ids=(11,), mask_token_id=10, fmt_token_ids=(9,), device="cpu")
    acc = Phase2FReplayAccumulator(rt, max_calib_states=200)
    torch.manual_seed(99)
    for _ in range(10):
        lg = torch.randn((3, 8, 12), dtype=torch.float32) * 1.5
        lg[:, 0, 11] += 2.0  # early stop candidate
        lg[:, :, 2:7] += 0.8
        gt = torch.full((3, 8), 10, dtype=torch.long)
        gm = torch.ones((3, 8), dtype=torch.bool)
        acc.record_step(
            logits_gen=lg, gen_tokens=gt, gen_mask=gm, k_per_row=2,
            temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False,
            generator=torch.Generator().manual_seed(42),
        )
    summ = acc.summary()
    assert summ["n_row_steps"] == 30
    assert set(("cp15", "cp15_add_r18", "rcd_sq_02", "rcd_sq_05", "rcd_prop_02")).issubset(summ["policies"].keys())
    assert "rcd_sq_02_nbr" not in summ["policies"]
    assert summ["k2_pair_diagnostics"]["n_k2_states"] == 30
    assert "afull_minus_a1_rcd05" in summ["k2_pair_diagnostics"]
    assert "rcd_sq_02" in summ["q_ctrl_calibration"]
    qc = summ["q_ctrl_calibration"]["rcd_sq_02"]
    assert abs(float(qc["achieved_kl"]) - float(qc["target_kl"])) < 0.05
    assert abs(float(qc["achieved_rbar"]) - float(qc["target_rbar"])) < 0.05

    # Verify vectorized Q_ctrl evaluator matches scalar math and common CP15 KL reference holds for tau != 0.15
    states = [(torch.rand((6,), dtype=torch.float64) * 0.6 + 0.3, torch.rand((6,), dtype=torch.float64) * 0.3, 2) for _ in range(25)]
    cal = calibrate_unconstrained_control(states, target_kl=0.25, target_rbar=0.05, tau_ref=0.15)
    assert 0.03 <= cal["tau_prime"] <= 1.2 and cal["lam_prime"] >= 0.0
    kl_eval, r_eval = _eval_unconstrained_cp_stats(states, tau_prime=cal["tau_prime"], lam_prime=cal["lam_prime"], tau_ref=0.15)
    assert abs(kl_eval - cal["achieved_kl"]) < 1e-6 and abs(r_eval - cal["achieved_rbar"]) < 1e-6

    out_cp20 = select_rcd_positions_batch(
        max_prob=torch.tensor([[0.9, 0.4, 0.6, 0.3]], dtype=torch.float64),
        sample_probs=_make_sample_probs_from_roles(
            [0.8, 0.2, 0.3, 0.1], [0.1, 0.7, 0.6, 0.8],
            vocab_size=12, stop_id=11, lex_id=3, fmt_id=9,
        ),
        gen_tokens=torch.zeros((1, 4), dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool),
        role_table=rt,
        k_per_row=2,
        tau=0.20,
        lam=0.0,
        eta=0.0,
        floor_mode="none",
    )
    assert float(out_cp20["metrics"]["kl_vs_cp"][0].item()) > 1e-3

    # Stage II-F2 deterministic forks reproducibility
    class _ForkTok:
        pad_token_id = 0
        def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.ones((len(prompts), 4), dtype=torch.long), "attention_mask": torch.ones((len(prompts), 4), dtype=torch.long)}
        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return " ".join(f"w{i}" for i in ids)

    class _ForkMod:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=10, vocab_size=12)
        def __call__(self, x: torch.Tensor, **kwargs: object) -> SimpleNamespace:
            b, l = x.shape
            lg = torch.zeros((b, l, 12), dtype=torch.float32)
            # Trigger all 3 fork types: pos 0 high lex, pos 1..3 high stop, pos 11 high stop
            if l >= 16:
                lg[:, 4, 3] = 3.0       # slot 0 lex > 0.25
                lg[:, 5:15, 11] = 2.6   # stop > 0.50
                lg[:, 15, 11] = 3.2     # far stop > 0.50
            lg[:, :, 2:5] += 1.0
            return SimpleNamespace(logits=lg)

    ftok, fmod = _ForkTok(), _ForkMod()
    r1 = run_stage2f_forks(model=fmod, tokenizer=ftok, prompts=["p1"], prompt_ids=["id_1"], arch="llada", role_table=rt, max_new_tokens=12, steps=6, seed=303, k_draws=2)
    r2 = run_stage2f_forks(model=fmod, tokenizer=ftok, prompts=["p1"], prompt_ids=["id_1"], arch="llada", role_table=rt, max_new_tokens=12, steps=6, seed=303, k_draws=2)
    assert r1["n_forks"] >= 2
    assert r1 == r2
    ftypes = {fk["fork_type"] for fk in r1["forks"]}
    assert "opportunity_timing" in ftypes or "terminal_conditioning" in ftypes
    assert all(fk["arm_a"]["k0_used"] == 2 and fk["arm_b"]["k0_used"] == 2 for fk in r1["forks"])


def test_neighbor_bit_counterexample_and_km_vanish() -> None:
    # Astra P0-03 counterexample: M=2, k=1, eta=0, lam=18; slot 0 lex=1, slot 1 e=1
    rt = build_binary_role_table(vocab_size=6, stop_token_ids=(1,), mask_token_id=0, fmt_token_ids=(2,), device="cpu")
    sp = _make_sample_probs_from_roles([0.0, 1.0], [1.0, 0.0]).expand(4000, -1, -1).contiguous()
    mp = torch.full((4000, 2), 0.80, dtype=torch.float64)
    gt = torch.zeros((4000, 2), dtype=torch.long)
    gm = torch.ones((4000, 2), dtype=torch.bool)
    out = select_rcd_positions_batch(
        max_prob=mp, sample_probs=sp, gen_tokens=gt, gen_mask=gm,
        role_table=rt, k_per_row=1, tau=0.15, lam=18.0, eta=0.0,
        floor_mode="none", neighbor_bit=True, generator=torch.Generator().manual_seed(77),
    )
    picks = [int(x.item()) for x in out["selected_idx"]]
    frac0 = sum(1 for p in picks if p == 0) / float(len(picks))
    assert frac0 > 0.995
    assert abs(float(out["metrics"]["exp_rbar"][0].item()) - 0.0) < 1e-5

    # k == M: unresolved neighbor penalty must vanish cleanly
    out_km = select_rcd_positions_batch(
        max_prob=mp[:1], sample_probs=sp[:1], gen_tokens=gt[:1], gen_mask=gm[:1],
        role_table=rt, k_per_row=2, tau=0.15, lam=18.0, eta=0.0,
        floor_mode="none", neighbor_bit=True,
    )
    assert abs(float(out_km["metrics"]["exp_rbar"][0].item())) < 1e-12


def test_backward_compatibility_and_stage2f_split_guard(tmp_path: Path) -> None:
    # Self-contained frozen Stage I config_hash regression fixture
    s1_payload = {
        "model": "GSAI-ML/LLaDA-8B-Instruct",
        "revision": "08b83a6feb34df1a6011b80c3c00c7563e963b07",
        "arch": "llada",
        "precision": "nf4",
        "datasets": ["coverageqa"],
        "split": "pilot",
        "k": 8,
        "alg": "strict_tpp",
        "steps": 32,
        "steps_ratio": None,
        "max_new_tokens": 64,
        "temperature": 0.6,
        "rank_temperature": 0.6,
        "rank_apply_top_p": False,
        "top_p": 0.95,
        "alg_temp": 0.0,
        "alg_temp_schedule": "constant",
        "preserve_stop_commitments": False,
        "sas_commit": False,
        "sas_early_frac": None,
        "sas_min_content": None,
        "sn_coe_mode": "none",
        "sn_coe_target_disp": None,
        "sn_coe_z_temp": None,
        "eos_suppress_frac": 0.0,
        "eoser_min_gamma": 1.0,
        "eoser_mode": "linear",
        "taps_sigma": 0.0,
        "use_ass_schedule": False,
        "forbid_stop_at_pos0": False,
        "block_length": None,
        "prompt_mode": "unified_fewshot",
        "open_prompt_mode": "chat_template",
        "seed": 42,
    }
    assert compute_run_config_hash(s1_payload) == compute_run_config_hash(dict(s1_payload))

    for forbidden in FORBIDDEN_SPLITS:
        with pytest.raises(PermissionError):
            validate_stage2f_split(forbidden)

    # Verify staged F1 waves and F3 defaults
    expected_counts = {"f1a": 20, "f1b": 12, "f1c": 8, "f1d": 6}
    for st_name, exp_n in expected_counts.items():
        tasks = build_stage2f_tasks(root=ROOT, out_root=tmp_path, stage=st_name, require_qctrl_calib=False)
        assert len(tasks) == exp_n
        assert all(t["out_sub_stage"] == "f1" for t in tasks)
        assert all(t["split"] not in FORBIDDEN_SPLITS for t in tasks)

    f3_tasks = build_stage2f_tasks(root=ROOT, out_root=tmp_path, stage="f3_primary", require_qctrl_calib=False)
    assert len(f3_tasks) == 72
    assert sorted({t["seed"] for t in f3_tasks}) == [404, 505]
    for st_name in ("f3_low_nfe", "f3_block"):
        tasks = build_stage2f_tasks(root=ROOT, out_root=tmp_path, stage=st_name, require_qctrl_calib=False)
        assert len(tasks) > 0
        assert all(t["seed"] == 404 for t in tasks)
        assert all(t["split"] not in FORBIDDEN_SPLITS for t in tasks)

    # P0-10 safe resume check: changing rcd_eta invalidates cached completion
    t_rcd = build_stage2f_tasks(root=ROOT, out_root=tmp_path, stage="f1a", models=("dream",), datasets=("coverageqa",), arms=("rcd02",))[0]
    od = Path(t_rcd["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    (od / "predictions.jsonl").write_text("".join(json.dumps({"id": f"covqa_{i:03d}"}) + "\n" for i in range(30)), encoding="utf-8")
    (od / "acceptance_summary.json").write_text("{}", encoding="utf-8")
    (od / "stage2_telemetry.json").write_text("{}", encoding="utf-8")
    (od / "run_meta.json").write_text(json.dumps({
        "seed": 101, "steps": 32, "rcd_enable": True, "rac_enable": False,
        "rcd_config": {"tau": 0.15, "lam": 18.0, "eta": 0.05, "floor_mode": "squared", "neighbor_bit": False, "exclude_mask_logit": True},
    }), encoding="utf-8")
    assert is_task_complete(od, 30, expected_cfg=t_rcd["expected_cfg"]) is False
    (od / "run_meta.json").write_text(json.dumps({
        "seed": 101, "steps": 32, "rcd_enable": True, "rac_enable": False,
        "rcd_config": {"tau": 0.15, "lam": 18.0, "eta": 0.02, "floor_mode": "squared", "neighbor_bit": False, "exclude_mask_logit": True},
    }), encoding="utf-8")
    assert is_task_complete(od, 30, expected_cfg=t_rcd["expected_cfg"]) is True


def test_p0_regressions_preflight_f0_f2_sdar_and_analyzer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Preflight succeeds without KeyError (P0-01) and pilot allowlist works cleanly (P0-08)
    run_preflight(ROOT, None, tmp_path / "no_models")
    captured = capsys.readouterr().out
    assert "split_manifest covqa dev_touched=30 val_unseen=20" in captured
    pilot_items = select_items(["coverageqa", "infinity_chat100"], "pilot")
    assert len(pilot_items) == 60

    # 2. SDAR FlashAttention fallback does NOT trigger UnboundLocalError (P0-09)
    seen_kwargs: dict[str, Any] = {}
    monkeypatch.setattr(model_loader_mod, "ensure_sdar_flash_attn_fallback", lambda: True)
    monkeypatch.setattr(
        model_loader_mod, "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(padding_side="right", pad_token_id=0, eos_token_id=1)),
    )
    def _fake_causal_load(mid: str, **kw: Any) -> SimpleNamespace:
        seen_kwargs.update(kw)
        return SimpleNamespace(eval=lambda: None)
    monkeypatch.setattr(model_loader_mod, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=_fake_causal_load))
    model_loader_mod.load_model_and_tokenizer(
        "JetLM/SDAR-8B-Chat-b32",
        {"hardware": {"torch_dtype": "float32", "attn_implementation": "flash_attention_2", "quantization": {"load_in_4bit": False}}},
        is_diffusion=True,
        block_diffusion=True,
    )
    assert seen_kwargs["attn_implementation"] == "sdpa"

    # 3. Real _run_f0_replay and _run_f2_forks on mocked Dream + LLaDA (P0-01, P0-04, P0-05)
    class _E2ETok:
        pad_token_id = 0
        chat_template = "mock"
        all_special_ids = [10, 11]
        def __len__(self) -> int:
            return 12
        def apply_chat_template(self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            return f"<user>{msgs[0]['content']}<assistant>"
        def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.ones((len(prompts), 4), dtype=torch.long), "attention_mask": torch.ones((len(prompts), 4), dtype=torch.long)}
        def decode(self, ids: list[int], skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False) -> str:
            return " ".join(f"w{i}" for i in ids if (not skip_special_tokens or i not in (10, 11)))
        def convert_ids_to_tokens(self, tid: int) -> str:
            return f"t{tid}"

    class _E2EModel:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=10, vocab_size=12)
        def to(self, *a: Any, **k: Any) -> "_E2EModel":
            return self
        def eval(self) -> "_E2EModel":
            return self
        def __call__(self, x: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
            b, l = x.shape
            lg = torch.zeros((b, l, 12), dtype=torch.float32)
            lg[:, :, 2:6] = 2.0
            if l > 6:
                lg[:, 5, 11] = 2.5
                lg[:, -1, 11] = 2.8
            return SimpleNamespace(logits=lg)

    monkeypatch.setattr(model_loader_mod, "load_model_and_tokenizer", lambda *a, **k: (_E2EModel(), _E2ETok()))
    s2f_root = tmp_path / "s2f_e2e"
    _run_f0_replay(
        root=ROOT, out_root=s2f_root, models=("dream", "llada"), datasets=("coverageqa",),
        split_name="pilot", seed=101, k_draws=1, max_items=1, protocol_path=None, models_dir=tmp_path / "m",
        run_benchmark_microbench=False,
    )
    calib = json.loads((s2f_root / "f0_replay" / "q_ctrl_calibration.json").read_text(encoding="utf-8"))
    assert calib["is_smoke"] is True
    assert "dream" in calib["by_family"] and "rcd_sq_02" in calib["by_family"]["dream"]
    assert calib["by_family"]["dream"]["rcd_sq_02"]["ref_policy_counts"]["strict_det"] > 0
    assert calib["by_family"]["dream"]["rcd_sq_02"]["ref_policy_counts"]["strict_pl15"] > 0
    # Refuses loading smoke calibration in production mode
    with pytest.raises(ValueError):
        build_stage2f_tasks(root=ROOT, out_root=s2f_root, stage="f1d", require_qctrl_calib=True)

    _run_f2_forks(
        root=ROOT, out_root=s2f_root, models=("dream",), datasets=("coverageqa", "infinity_chat100"),
        split_name="pilot", seed=303, k_draws=1, max_items=1, protocol_path=None, models_dir=tmp_path / "m",
    )
    assert (s2f_root / "f2_forks" / "dream_covqa_s303_forks.json").exists()
    assert (s2f_root / "f2_forks" / "dream_infchat_s303_forks.json").exists()

    _run_f2_forks(
        root=ROOT, out_root=s2f_root, models=("dream",), datasets=("coverageqa",),
        split_name="pilot", seed=303, k_draws=2, max_items=1, protocol_path=None,
        models_dir=tmp_path / "m", policy_eta=0.02,
    )
    policy = json.loads((s2f_root / "f2_forks" / "dream_covqa_policy02_s303_forks.json").read_text())
    assert policy["protocol"] == "policy_v2"
    assert policy["group_outcomes"]["first_nonbinding"]["metrics"]["valid"]["delta_a_minus_b"] == 0

    # 4. P0-06 + P0-07 + P0-08 Analyzer safety checks
    leak = _audit_stage2f_zero_leakage(ROOT, s2f_root)
    assert leak["sealed_short_file_opened"] is False
    assert leak["clean_zero_leakage"] is True

    # score_short_run accepts dict keyed by qid
    short_rows = [json.loads(l) for l in (ROOT / "data" / "short_answer_suite.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    short_dict = {str(r["id"]): r for r in short_rows[:2]}
    spred = tmp_path / "short_preds.jsonl"
    spred.write_text(json.dumps({"id": short_rows[0]["id"], "dataset": "coverageqa", "predictions": ["Paris"] * 8}) + "\n" +
                     json.dumps({"id": short_rows[1]["id"], "dataset": "coverageqa", "predictions": ["Tokyo"] * 8}) + "\n", encoding="utf-8")
    sh_sc = score_short_run(spred, short_dict)
    assert "compliance" in sh_sc

    # _compute_covqa_pair_safe handles pilot (no covqa_112) and preserves ref-first Narrow/Mid/Wide sign
    cov_qids = ["c1", "c2", "c3"]
    base_qd = {
        "c1": {"n_groups_gt": 3, "valid_hits": [], "n_draws": 8},
        "c2": {"n_groups_gt": 10, "valid_hits": [0], "n_draws": 8},
        "c3": {"n_groups_gt": 20, "valid_hits": [0], "n_draws": 8},
    }
    cand_qd = {
        "c1": {"n_groups_gt": 3, "valid_hits": [0, 1], "n_draws": 8},
        "c2": {"n_groups_gt": 10, "valid_hits": [0, 1], "n_draws": 8},
        "c3": {"n_groups_gt": 20, "valid_hits": [0, 1], "n_draws": 8},
    }
    ref_sc = {"valid_hits": 2, "distinct_groups": 2, "per_prompt_recall": [0.0, 0.1, 0.05], "per_prompt_acc": [0.0, 0.125, 0.125], "q_data": base_qd}
    cnd_sc = {"valid_hits": 6, "distinct_groups": 6, "per_prompt_recall": [2 / 3, 0.2, 0.1], "per_prompt_acc": [0.25, 0.25, 0.25], "q_data": cand_qd}
    pair_safe = _compute_covqa_pair_safe(cnd_sc, ref_sc, cov_qids)
    assert pair_safe["narrow_le5_delta_recall"] > 0.0
    assert pair_safe["medium_6_15_delta_recall"] > 0.0
    assert pair_safe["wide_gt15_delta_recall"] > 0.0

    # Fail-closed F3 guardrail checks (INCOMPLETE on missing, KEEP_M3_LOCKED on p_holm >= 0.05)
    gate_inc = _evaluate_f3_amendment_guardrails(
        models=("dream",), f3_seeds=(404, 505), cand="rcd_win",
        cov_raw={}, inf_raw={}, dist_raw={}, short_raw={}, cov_qids=["c1"], inf_qids=["i1"],
    )
    assert gate_inc["status"] == "INCOMPLETE" and gate_inc["all_guardrails_pass"] is False

    # Construct complete 2-model x 2-seed fixture where candidate beats Det cleanly, beats M3 in mean SVP (>0), yet p_holm >= 0.05 -> KEEP_M3_LOCKED
    inf_q = [f"i{i}" for i in range(6)]
    cov_q = [f"c{i}" for i in range(6)]
    inf_fix, cov_fix, dist_fix, sh_fix = {}, {}, {}, {}
    for fam in ("dream", "llada"):
        for sd in (404, 505):
            for arm, svp_v, dv_v, rec_v in (
                ("b0_det", 0.20, 2.0, 0.20),
                ("b2_m3_rac318", 0.30, 3.0, 0.25),
                ("rcd_win", 0.30, 3.5, 0.30),
            ):
                if arm == "rcd_win":
                    pp = {q: {"sym_valid_pair": svp_v + (0.02 if q == "i0" else -0.001)} for q in inf_q}
                else:
                    pp = {q: {"sym_valid_pair": svp_v} for q in inf_q}
                inf_fix[(fam, sd, "std", arm)] = {"run_meta": {"k": 8}, "per_prompt": pp, "mean_rep4": {"mean": 0.005}}
                dist_fix[(fam, sd, "std", arm)] = {"per_prompt": [dv_v] * len(inf_q)}
                qd = {q: {"n_groups_gt": (4 if idx < 2 else (10 if idx < 4 else 20))} for idx, q in enumerate(cov_q)}
                cov_fix[(fam, sd, "std", arm)] = {"run_meta": {"k": 8}, "per_prompt_recall": [rec_v] * len(cov_q), "per_prompt_acc": [0.5] * len(cov_q), "q_data": qd}
                sh_fix[(fam, sd, "std", arm)] = {"compliance": 0.92, "rep4": 0.005}
    gate_lock = _evaluate_f3_amendment_guardrails(
        models=("dream", "llada"), f3_seeds=(404, 505), cand="rcd_win",
        cov_raw=cov_fix, inf_raw=inf_fix, dist_raw=dist_fix, short_raw=sh_fix, cov_qids=cov_q, inf_qids=inf_q,
    )
    assert gate_lock["status"] == "KEEP_M3_LOCKED"
    assert gate_lock["all_guardrails_pass"] is False

    # Block stop length mult-32 extraction test
    bdir = tmp_path / "blk_traj"
    (bdir / "trajectories").mkdir(parents=True)
    arr = np.full((2, 64), 3, dtype=np.int32)
    arr[0, 32] = 151645  # exact multiple of 32
    arr[1, 31] = 151645  # near multiple of 32 (-1)
    np.savez(bdir / "trajectories" / "inf_0.npz", gen_ids=arr)
    bst = _compute_block_stop_length_stats(bdir, ["inf_0"], (151645,))
    assert bst["present"] is True and bst["exact_mult32_rate"] == 0.5 and bst["near_mult32_pm1_rate"] == 1.0


def test_fork_group_scoring_common_support_and_reference():
    from scripts.run_stage2f_b200 import score_fork_groups

    def draw(pid, a, b):
        return dict(prompt_id=pid, fork_type="first_binding", arm_a={"text": a},
                    arm_b={"text": b}, reference={"text": "Oxygen"})

    items = {pid: {"answers": [["Oxygen"], ["Carbon"]]} for pid in ["one", "two"]}
    rows = [draw("one", "Oxygen", "Oxygen"), draw("one", "Carbon", "Oxygen"),
            draw("two", "Carbon", "unknown"), draw("two", "unknown", "unknown")]
    ft = score_fork_groups(rows, items)["first_binding"]
    assert rows[0]["arm_a"]["matched_group"] == 0
    assert not rows[-1]["arm_b"]["valid_outcome"]
    assert ft["n_informative"] == 1
    assert ft["metrics"]["different_given_valid"] == {"n_paired": 1, "delta_a_minus_b": 1.0}
    assert ft["metrics"]["novel_valid"]["delta_a_minus_b"] == 0.5
    assert ft["metrics"]["novel_given_valid"]["n_paired"] == 1
    assert ft["metrics"]["novel_valid"]["prompt_ci95"] == [0.5, 0.5]
    with pytest.raises(ValueError, match="Missing CoverageQA"):
        score_fork_groups(rows, {"one": {"answer_groups": [["Oxygen"]]}})


def test_symbol_sensitivity_preserves_main_matcher_and_indices():
    from scripts.run_stage2f_b200 import score_fork_groups

    items = {"chem": {"answers": [["O", "oxygen"], ["I", "iodine"]], "category": "chemical"}}
    row = dict(prompt_id="chem", fork_type="pair", arm_a={"text": "I have no idea."},
               arm_b={"text": "I"}, reference={"text": "Oxygen"})
    result = score_fork_groups([row], items)["pair"]
    assert result["symbol_disagreements"] == 1
    assert row["arm_a"]["matched_group"] == 1 and row["arm_a"]["strict_symbol_group"] is None
    assert row["arm_b"]["strict_symbol_group"] == 1
    assert row["reference"]["strict_symbol_group"] == 0


def test_policy_forks_identical_negative_control_and_active_floor():
    rt = build_binary_role_table(vocab_size=12, stop_token_ids=(11,), mask_token_id=10, device="cpu")

    class Tokenizer:
        def __call__(self, prompts, **kwargs):
            return {"input_ids": torch.ones((1, 2), dtype=torch.long)}

        def decode(self, ids, **kwargs):
            return str(ids)

    class Model:
        device = torch.device("cpu")

        def __call__(self, x, **kwargs):
            logits = torch.zeros((*x.shape, 12))
            if (x[:, 2:] == 10).all():
                logits[:, 3:, 11] = 20
            else:
                logits[:, :, 2] = 20
            return SimpleNamespace(logits=logits)

    params = dict(model=Model(), tokenizer=Tokenizer(), prompts=["p"], prompt_ids=["id"],
                  arch="llada", role_table=rt, max_new_tokens=10, steps=5, seed=303, k_draws=3)
    fixed = run_stage2f_forks(**params)
    pairs = [f for f in fixed["forks"] if f["fork_type"] == "opportunity_timing"]
    assert len(pairs) == 3 and all(f["delta_a1"] > 0 for f in pairs)
    for arm in ("arm_a", "arm_b"):
        assert all(f[arm]["slots"] == pairs[0][arm]["slots"] for f in pairs)
    policy = run_stage2f_forks(**params, policy_eta=0.05)
    assert policy == run_stage2f_forks(**params, policy_eta=0.05)
    assert policy["eligibility_counts"] == {"first_binding": 1, "first_nonbinding": 1}
    for f in policy["forks"]:
        assert "reference" in f
        if f["fork_type"] == "first_nonbinding":
            assert f["arm_a"] == f["arm_b"]
        else:
            assert f["achieved_opp"] > f["base_opp"] and f["step"] == 0
