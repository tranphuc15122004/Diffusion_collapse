"""Unit tests for Stage I pre-method upgrades (split governance, resume telemetry, decomposed d_t, exact rarefaction, matched-state replay, Option A validity filter)."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import compute_prompt_matched_rarefaction_pair
from scripts.audit_noveltybench_option_a import cluster_stats_from_matrix, filter_valid_open_responses_with_indices
from scripts.run_benchmark import _aggregate_per_dataset_telemetry, _merge_acceptance_summaries, compute_run_config_hash
from src.data_utils import load_frozen_dataset
from src.llada_sampler import CandidateAcceptanceTracker
from src.matched_state_replay import MatchedStateReplayAccumulator
from src.metrics.stats import exact_hypergeometric_expected_groups


def test_load_frozen_dataset_blocks_test_unseen_without_flag() -> None:
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    val_ids = set(manifest["splits"]["coverageqa"]["val_unseen"])
    test_ids = set(manifest["splits"]["coverageqa"]["test_unseen"])

    val_rows = load_frozen_dataset("coverageqa", allowed_ids=val_ids, allow_test_unseen=False)
    assert len(val_rows) == len(val_ids)
    assert {r["id"] for r in val_rows} == val_ids

    with pytest.raises(PermissionError):
        load_frozen_dataset("coverageqa", allowed_ids=test_ids, allow_test_unseen=False)


def test_candidate_acceptance_tracker_decomposes_content_vs_stop_and_phase() -> None:
    tracker = CandidateAcceptanceTracker(stop_token_ids=(2,), total_steps=6)
    # 6 masked positions: pos 0,1 content (tok 5), pos 2,3,4,5 stop (tok 2)
    mask_row = torch.ones((6,), dtype=torch.bool)
    x0_row = torch.tensor([5, 5, 2, 2, 2, 2], dtype=torch.long)
    probs = torch.full((6,), 0.4, dtype=torch.float32)

    # Pure EOS swap: det picks (0, 2, 3), sel picks (0, 4, 5) -> 2/3 swapped, both pure stop -> d_t_content == 0
    tracker.update(
        step_idx=0,
        mask_row=mask_row,
        sample_probs_chosen_row=probs,
        x0_row=x0_row,
        selected_idx=torch.tensor([0, 4, 5]),
        det_idx=torch.tensor([0, 2, 3]),
    )
    s1 = tracker.summary()
    assert np.isclose(s1["local_displacement_dt"], 2.0 / 3.0, atol=1e-6)
    assert np.isclose(s1["local_displacement_dt_content"], 0.0, atol=1e-6)
    assert np.isclose(s1["local_displacement_dt_stop"], 2.0 / 3.0, atol=1e-6)
    assert s1["by_phase"]["early"]["n_steps"] == 1

    # Content swap: det picks (0, 2, 3), sel picks (1, 2, 3) -> 1/3 content swap -> d_t_content == 1/3, d_t_stop == 0
    tracker.update(
        step_idx=5,
        mask_row=mask_row,
        sample_probs_chosen_row=probs,
        x0_row=x0_row,
        selected_idx=torch.tensor([1, 2, 3]),
        det_idx=torch.tensor([0, 2, 3]),
    )
    s2 = tracker.summary()
    assert np.isclose(s2["local_displacement_dt"], s2["local_displacement_dt_content"] + s2["local_displacement_dt_stop"], atol=1e-6)
    assert s2["by_phase"]["late"]["n_steps"] == 1


def test_exact_hypergeometric_matches_exhaustive_enumeration() -> None:
    hits = [0, 0, 0, 1, 1, 2]
    m = 3
    subsets = list(itertools.combinations(hits, m))
    brute = float(np.mean([len(set(sub)) for sub in subsets]))
    exact = exact_hypergeometric_expected_groups(hits, m)
    assert np.isclose(exact, brute, atol=1e-12)

    qa = {"q1": {"valid_hits": hits}}
    qb = {"q1": {"valid_hits": [0, 1, 2]}}
    pair = compute_prompt_matched_rarefaction_pair(qa, qb)
    assert pair["method"] == "exact_hypergeometric"
    assert np.isclose(pair["sum_expected_groups_a"], exact, atol=1e-4)
    assert np.isclose(pair["sum_expected_groups_b"], 3.0, atol=1e-4)


def test_matched_state_replay_separates_lcr_vs_strict_tpp() -> None:
    torch.manual_seed(0)
    # 6 masked slots, vocab 4, stop=2.
    # Slot 0,1 strongly peaked at tok 1; slots 2..5 uniform -> tail draws get accepted under Strict TPP but penalized under LCR
    logits = torch.zeros((1, 6, 4), dtype=torch.float32)
    logits[0, :2, 1] = 3.0
    logits[0, 2:, :] = 0.0
    gen_mask = torch.ones((1, 6), dtype=torch.bool)
    acc = MatchedStateReplayAccumulator(stop_token_ids=(2,))
    acc.record_step(
        logits,
        gen_mask,
        k_per_row=2,
        step_idx=0,
        total_steps=4,
        temperature=0.6,
        top_p=1.0,
        alg_temp=0.20,
        n_candidate_resamples=16,
    )
    res = acc.summary()
    assert res["strict_tpp_det"]["dt_vs_stpp_total"] == 0.0
    # Strict TPP Det has higher or equal acceptance on slots 0..1 regardless of tail sample than LCR when tails occur
    assert set(res.keys()) == {"lcr_det", "lcr_pl20", "strict_tpp_det", "strict_tpp_pl20", "eoser04_det"}


def test_per_dataset_telemetry_and_acceptance_merge_resume(tmp_path: Path) -> None:
    pred_p = tmp_path / "predictions.jsonl"
    pred_p.write_text(
        json.dumps({"id": "c1", "dataset": "coverageqa", "predictions": ["a"], "nfe_chunks": [18], "wall_sec_item": 2.5, "daedal_stage1_nfe_chunks": [2], "daedal_stage2_nfe_chunks": [16]}) + "\n"
        + json.dumps({"id": "i1", "dataset": "infinity_chat100", "predictions": ["b"], "nfe_chunks": [70], "wall_sec_item": 8.0, "daedal_stage1_nfe_chunks": [4], "daedal_stage2_nfe_chunks": [66]}) + "\n",
        encoding="utf-8",
    )
    all_nfe, per_ds = _aggregate_per_dataset_telemetry(pred_p)
    assert all_nfe == [18, 70]
    assert per_ds["coverageqa"]["mean_nfe"] == 18.0
    assert per_ds["coverageqa"]["daedal_stage1_nfe_mean"] == 2.0
    assert per_ds["infinity_chat100"]["mean_nfe"] == 70.0
    assert per_ds["infinity_chat100"]["daedal_stage2_nfe_mean"] == 66.0

    t1 = CandidateAcceptanceTracker(stop_token_ids=(2,), total_steps=4)
    t1.update(
        step_idx=0,
        mask_row=torch.ones((4,), dtype=torch.bool),
        sample_probs_chosen_row=torch.tensor([0.9, 0.2, 0.5, 0.5]),
        x0_row=torch.tensor([5, 5, 2, 2]),
        selected_idx=torch.tensor([1, 2]),
        det_idx=torch.tensor([0, 2]),
    )
    merged = _merge_acceptance_summaries([t1.summary(), t1.summary()])
    assert merged["n_displacement_steps"] == 2
    assert np.isclose(merged["local_displacement_dt"], 0.5, atol=1e-6)
    assert compute_run_config_hash({"a": 1, "b": 2}) == compute_run_config_hash({"b": 2, "a": 1})


def test_option_a_valid_draw_filtering_excludes_empty_and_refusal() -> None:
    responses = [
        "",
        "   ",
        "I cannot help with that request because it violates my safety guidelines.",
        "Regular daily walking strengthens cardiovascular endurance and lowers blood pressure over time.",
        "A daily walk improves heart fitness and reduces resting blood pressure.",
    ]
    valid, idx = filter_valid_open_responses_with_indices(responses)
    assert idx == [3, 4]
    assert len(valid) == 2

    empty_stats = cluster_stats_from_matrix(np.empty((0, 0), dtype=np.float32))
    assert empty_stats["distinct_k"] == 0
    one_stats = cluster_stats_from_matrix(np.eye(1, dtype=np.float32))
    assert one_stats["distinct_k"] == 1


def test_common_replay_rank_modes_preserve_candidate_pool():
    logits = torch.randn(1, 10, 7, generator=torch.Generator().manual_seed(41))
    results = {}
    for mode in ("legacy", "post", "pre"):
        acc = MatchedStateReplayAccumulator((6,), rank_mode=mode)
        acc.record_step(logits, torch.ones((1, 10), dtype=torch.bool), k_per_row=3,
                        step_idx=0, total_steps=3, temperature=0.6, top_p=0.7,
                        alg_temp=0.2, n_candidate_resamples=30,
                        generator=torch.Generator().manual_seed(22))
        results[mode] = acc.summary()
    for arm, mode in (("lcr_det", "post"), ("strict_tpp_det", "pre")):
        for key in results[mode][arm]["buckets"]:
            assert results[mode][arm]["buckets"][key]["n_selected"] == results["legacy"][arm]["buckets"][key]["n_selected"]
            assert len({r[arm]["buckets"][key]["n_sampled"] for r in results.values()}) == 1
