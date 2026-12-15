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

from scripts.run_benchmark import compute_run_config_hash
from scripts.run_stage2f_b200 import FORBIDDEN_SPLITS, build_stage2f_tasks, validate_stage2f_split
from src.block_order_sampler import generate_block_order_batch
from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.phase2f_replay import Phase2FReplayAccumulator, run_stage2f_forks
from src.rcd_sampler import (
    ROLE_FMT,
    ROLE_LEX,
    ROLE_MASK,
    ROLE_STOP,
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
            nbr = 0.0
            for pos_in_s in range(len(sub) - 1):
                if abs_sub[pos_in_s + 1] == abs_sub[pos_in_s] + 1 and abs_sub[pos_in_s + 1] < b_pos:
                    left_p = abs_sub[pos_in_s]
                    right_p = abs_sub[pos_in_s + 1]
                    nbr += e_vals[left_p] * (ell_vals[right_p] / denom)
            r_sum -= nbr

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
    for fmt_id in (2, 3, 4, 5, 6):
        assert rids[fmt_id] == ROLE_FMT, f"expected FMT for id {fmt_id}"
    for lex_id in (7, 8, 9, 10, 11, 12, 13, 14):
        assert rids[lex_id] == ROLE_LEX, f"expected LEX for id {lex_id}"

    assert rt.audit_meta["n_lex_unmapped"] == 3
    assert rt.audit_meta["n_incomplete_utf8"] >= 1
    assert rt.audit_meta["n_mask"] == 1
    assert rt.audit_meta["n_stop"] == 1
    assert rt.audit_meta["n_fmt_special"] + rt.audit_meta["n_fmt_unicode"] == 5
    assert rt.audit_meta["n_lex"] == 8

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
    assert summ["k2_pair_diagnostics"]["n_k2_states"] == 30
    assert "rcd_sq_02" in summ["q_ctrl_calibration"]
    qc = summ["q_ctrl_calibration"]["rcd_sq_02"]
    assert abs(float(qc["achieved_kl"]) - float(qc["target_kl"])) < 0.05
    assert abs(float(qc["achieved_rbar"]) - float(qc["target_rbar"])) < 0.05

    # Explicit standalone calibrate_unconstrained_control sanity
    states = [(torch.rand((6,), dtype=torch.float64) * 0.6 + 0.3, torch.rand((6,), dtype=torch.float64) * 0.3, 2) for _ in range(25)]
    cal = calibrate_unconstrained_control(states, target_kl=0.25, target_rbar=0.05, tau_ref=0.15)
    assert 0.03 <= cal["tau_prime"] <= 1.2 and cal["lam_prime"] >= 0.0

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


def test_backward_compatibility_and_stage2f_split_guard() -> None:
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

    for forbidden in FORBIDDEN_SPLITS:
        with pytest.raises(PermissionError):
            validate_stage2f_split(forbidden)

    for st_name in ("f1", "f3_primary", "f3_low_nfe", "f3_block"):
        tasks = build_stage2f_tasks(root=ROOT, out_root=Path("/tmp/test_s2f"), stage=st_name, require_qctrl_calib=False)
        assert len(tasks) > 0
        assert all(t["split"] not in FORBIDDEN_SPLITS for t in tasks)
