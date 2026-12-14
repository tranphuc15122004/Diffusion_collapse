"""Unit tests for Phase B2 Decoupled Commitment (SAS-Commit, SN-COE, invariants & CLI guards)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.block_order_sampler import generate_block_order_batch
from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.ws5_samplers import (
    calibrate_sn_coe_probs,
    compute_sas_commit_eligibility,
    select_decoupled_positions,
)
from tests.test_gate_b1_semantics import _DummyDiffModel, _DummyTok


@pytest.fixture(autouse=True)
def _preserve_global_torch_rng():
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def test_sas_commit_contiguous_prefix_and_short_boundary() -> None:
    mask = torch.tensor([True, True, True, True], dtype=torch.bool)
    x0 = torch.tensor([13, 13, 4, 13], dtype=torch.long)  # stop_id=13
    nonstop = torch.tensor([False, False, False, False], dtype=torch.bool)

    elig, prem = compute_sas_commit_eligibility(
        mask, x0, nonstop, (13,), step_idx=0, total_steps=10, sas_early_frac=0.85, sas_min_content_tokens=1
    )
    # pos 0 has 0 content left -> gated; pos 1 has masked left -> gated; pos 2 is content -> eligible; pos 3 -> gated
    assert prem.tolist() == [True, True, False, True]
    assert elig.tolist() == [False, False, True, False]

    # Once pos 0 commits content ("4"), pos 1 becomes valid boundary stop even at early step!
    mask2 = torch.tensor([False, True, True, True], dtype=torch.bool)
    x0_2 = torch.tensor([4, 13, 4, 13], dtype=torch.long)
    nonstop2 = torch.tensor([True, False, False, False], dtype=torch.bool)
    elig2, prem2 = compute_sas_commit_eligibility(
        mask2, x0_2, nonstop2, (13,), step_idx=1, total_steps=10, sas_early_frac=0.85, sas_min_content_tokens=1
    )
    assert prem2.tolist() == [False, False, False, True]
    assert elig2.tolist() == [False, True, True, False]

    # Cleanup phase (step_frac >= sas_early_frac) unlocks all masked stops
    elig3, prem3 = compute_sas_commit_eligibility(
        mask, x0, nonstop, (13,), step_idx=9, total_steps=10, sas_early_frac=0.85, sas_min_content_tokens=1
    )
    assert not bool(torch.any(prem3))
    assert elig3.tolist() == mask.tolist()


def test_sas_commit_block_diffusion_prior_content() -> None:
    # Block 1 has prior_nonstop_count=2; pos 0 inside block 1 has NO masked left inside block 1
    mask = torch.tensor([True, True, True], dtype=torch.bool)
    x0 = torch.tensor([13, 13, 4], dtype=torch.long)
    nonstop = torch.tensor([False, False, False], dtype=torch.bool)
    elig, prem = compute_sas_commit_eligibility(
        mask, x0, nonstop, (13,), step_idx=0, total_steps=8, prior_nonstop_count=2
    )
    assert prem.tolist() == [False, True, False]
    assert elig.tolist() == [True, False, True]


def test_select_decoupled_positions_budget_and_rightmost_fallback() -> None:
    mask = torch.tensor([True, True, True, True, True], dtype=torch.bool)
    elig = torch.tensor([False, False, True, False, False], dtype=torch.bool)  # only 1 eligible slot (idx 2)
    scores = torch.tensor([0.99, 0.95, 0.40, 0.30, 0.10], dtype=torch.float32)

    sel, _, fb_slots = select_decoupled_positions(
        scores, mask, k_tok=3, eligible_row=elig, sn_coe_mode="none"
    )
    assert sel.numel() == 3
    assert fb_slots == 2
    # Must take eligible slot 2 plus rightmost gated slots 3 and 4 (not sealing pos 0/1)
    assert set(sel.tolist()) == {2, 3, 4}


def test_sn_coe_affine_scale_invariance_and_target_displacement() -> None:
    scores = torch.tensor([0.92, 0.88, 0.40, 0.35, 0.20, 0.15, 0.10, 0.08], dtype=torch.float32)
    rescaled = 17.5 * scores - 4.2

    p1, h1 = calibrate_sn_coe_probs(scores, k_select=2, sn_coe_mode="target_disp", sn_coe_target_disp=0.35)
    p2, h2 = calibrate_sn_coe_probs(rescaled, k_select=2, sn_coe_mode="target_disp", sn_coe_target_disp=0.35)
    assert torch.allclose(p1, p2, atol=1e-5)
    assert abs(h1 - h2) < 1e-5

    # Flat tie edge case should not NaN
    tied = torch.ones(6, dtype=torch.float32) * 0.5
    p_tied, h_tied = calibrate_sn_coe_probs(tied, k_select=2, sn_coe_mode="target_disp", sn_coe_target_disp=0.35)
    assert torch.allclose(p_tied, torch.full((6,), 1.0 / 6.0), atol=1e-5)
    assert abs(h_tied - 1.0) < 1e-5

    # Check realized expected displacement sits close to target 0.35 on peaked scores
    det_set = set(scores.topk(2).indices.tolist())
    gen = torch.Generator().manual_seed(42)
    dts = []
    for _ in range(300):
        sel, _, _ = select_decoupled_positions(
            scores, torch.ones_like(scores, dtype=torch.bool), k_tok=2,
            sn_coe_mode="target_disp", sn_coe_target_disp=0.35, generator=gen,
        )
        dts.append(1.0 - len(set(sel.tolist()) & det_set) / 2.0)
    mean_dt = sum(dts) / len(dts)
    assert 0.25 <= mean_dt <= 0.50


def test_end_to_end_decoupled_commitment_samplers_invariants() -> None:
    tok = _DummyTok()
    for kind in ("llada", "dream", "block"):
        mdl = _DummyDiffModel(is_dream=(kind == "dream"))
        if kind == "llada":
            out = generate_llada_batch(
                mdl, tok, ["p"], max_new_tokens=8, steps=4, alg="strict_tpp",
                temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42,
                stop_token_ids=(13,), log_candidate_acceptance=True,
                sas_commit=True, sn_coe_mode="target_disp", sn_coe_target_disp=0.35,
            )
        elif kind == "dream":
            out = generate_dream_batch(
                mdl, tok, ["p"], max_new_tokens=8, steps=4, alg="strict_tpp",
                temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42,
                stop_token_ids=(13,), log_candidate_acceptance=True,
                sas_commit=True, sn_coe_mode="target_disp", sn_coe_target_disp=0.35,
            )
        else:
            out = generate_block_order_batch(
                mdl, tok, ["p"], arch="sdar", max_new_tokens=8, steps=4, block_length=4,
                temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42,
                mask_token_id=15, stop_token_ids=(13,), alg="strict_tpp",
                preserve_stop_commitments=False, log_candidate_acceptance=True,
                sas_commit=True, sn_coe_mode="target_disp", sn_coe_target_disp=0.35,
            )
        assert out["nfe"] == 4
        assert not bool(torch.any(out["gen_ids"] == 15))
        assert "sas_stats" in out
        assert out["sas_stats"]["sas_total_slots"] == 8
        assert "candidate_acceptance_summary" in out


def test_strict_tpp_plus_sn_coe_remains_token_independent(monkeypatch) -> None:
    tok = _DummyTok()
    mdl = _DummyDiffModel(is_dream=False)
    out_a = generate_llada_batch(
        mdl, tok, ["p"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=1.0, top_p=0.95, alg_temp=0.0, seed=42, stop_token_ids=(13,),
        sn_coe_mode="target_disp", sn_coe_target_disp=0.35,
    )
    orig_sample = torch.distributions.Categorical.sample

    def _shifted_sample(self, sample_shape=torch.Size()):
        t = orig_sample(self, sample_shape)
        return torch.where(t == 4, torch.full_like(t, 5), torch.full_like(t, 4))

    monkeypatch.setattr(torch.distributions.Categorical, "sample", _shifted_sample)
    out_b = generate_llada_batch(
        mdl, tok, ["p"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=1.0, top_p=0.95, alg_temp=0.0, seed=42, stop_token_ids=(13,),
        sn_coe_mode="target_disp", sn_coe_target_disp=0.35,
    )
    assert torch.equal(out_a["unmask_steps"], out_b["unmask_steps"])


def test_cli_guards_decoupled_commitment(tmp_path: Path) -> None:
    # Cannot combine --sn-coe-mode with non-zero --alg-temp
    p1 = subprocess.run(
        [
            sys.executable, "scripts/run_benchmark.py",
            "--model", "GSAI-ML/LLaDA-8B-Instruct", "--arch", "llada",
            "--alg", "strict_tpp", "--sn-coe-mode", "target_disp", "--alg-temp", "0.2",
            "--out-dir", str(tmp_path / "u1"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode != 0
    assert "sn-coe-mode" in p1.stderr

    # Cannot combine --sas-commit with --preserve-stop-commitments
    p2 = subprocess.run(
        [
            sys.executable, "scripts/run_benchmark.py",
            "--model", "GSAI-ML/LLaDA-8B-Instruct", "--arch", "llada",
            "--alg", "maskgit_plus", "--sas-commit", "--preserve-stop-commitments",
            "--out-dir", str(tmp_path / "u2"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode != 0
    assert "sas-commit" in p2.stderr

    # Block arch accepts strict_tpp + sas-commit + sn-coe-mode
    p3 = subprocess.run(
        [
            sys.executable, "scripts/run_benchmark.py",
            "--model", "JetLM/SDAR-8B-Chat-b32", "--arch", "sdar", "--block-length", "32",
            "--alg", "strict_tpp", "--sas-commit", "--sn-coe-mode", "target_disp",
            "--max-items", "0", "--out-dir", str(tmp_path / "u3"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert p3.returncode == 0
