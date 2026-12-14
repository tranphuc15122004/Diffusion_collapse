"""Unit tests for 0-CU Stage 1 mechanistic trajectory diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.analyze_stage1_trajectories import (
    compute_branching_step_metrics,
    compute_eos_timing_metrics,
    compute_first_eos_metrics,
    compute_length_stratified_order_metrics,
    compute_order_lockin_jaccard,
    compute_pos0_commit_step,
    stratify_order_control_by_eos_shift,
)


def test_order_lockin_jaccard_rigid_vs_varied() -> None:
    stop_ids = (99,)
    gen_ids = np.array([
        [10, 11, 12, 13, 14, 15, 99, 99],
        [20, 21, 22, 23, 24, 25, 99, 99],
    ])
    # Identical unmask order across both draws -> Jaccard = 1.0
    rigid = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8],
    ])
    assert compute_order_lockin_jaccard(rigid, gen_ids, stop_ids, top_m=4, active_only=True) == pytest.approx(1.0)

    # Disjoint earliest-2 active positions -> Jaccard = 0.0
    disjoint = np.array([
        [1, 2, 5, 6, 3, 4, 7, 8],
        [5, 6, 1, 2, 3, 4, 7, 8],
    ])
    assert compute_order_lockin_jaccard(disjoint, gen_ids, stop_ids, top_m=2, active_only=True) == pytest.approx(0.0)


def test_first_eos_and_branching_step_metrics() -> None:
    stop_ids = (99,)
    # 3 draws: draw 0 & 1 hit group 0 (identical until step 4), draw 2 hits group 1 (diverges at step 1)
    unmask = np.array([
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 6],
    ])
    gen_ids = np.array([
        [10, 11, 12, 13, 99, 99],
        [10, 11, 12, 14, 99, 99],
        [20, 11, 12, 13, 99, 99],
    ])
    em = compute_first_eos_metrics(unmask, gen_ids, stop_ids)
    assert em["first_eos_step"] == pytest.approx(5.0)
    assert em["active_len_tokens"] == pytest.approx(4.0)
    assert em["pos0_eos_rate"] == pytest.approx(0.0)

    bm = compute_branching_step_metrics(unmask, gen_ids, [0, 0, 1], stop_ids)
    assert bm["n_same_group_pairs"] == 1
    assert bm["n_diff_group_pairs"] == 2
    assert bm["branch_step_same_group"] == pytest.approx(4.0)
    assert bm["branch_step_diff_group"] == pytest.approx(1.0)


def test_pos0_commit_step_and_eos_shift_stratification(tmp_path) -> None:
    import json

    unmask = np.array([[2, 4, 6, 8], [4, 1, 2, 3]])
    assert compute_pos0_commit_step(unmask) == pytest.approx(3.0)

    # Build synthetic control vs candidate runs with 2 prompts:
    # q1: EOS shift = 1.0 (<= 2.0), gains 1 group; q2: EOS shift = 5.0 (> 2.0), loses accuracy
    ctrl_dir = tmp_path / "ctrl"
    cand_dir = tmp_path / "cand"
    for d in (ctrl_dir / "trajectories", cand_dir / "trajectories"):
        d.mkdir(parents=True)

    covqa_meta = {
        "q1": {"id": "q1", "answers": [["alpha"], ["beta"]], "category": "entity"},
        "q2": {"id": "q2", "answers": [["gamma"], ["delta"]], "category": "entity"},
    }
    ctrl_preds = [
        {"id": "q1", "dataset": "coverageqa", "predictions": ["alpha", "alpha"]},
        {"id": "q2", "dataset": "coverageqa", "predictions": ["gamma", "gamma"]},
    ]
    cand_preds = [
        {"id": "q1", "dataset": "coverageqa", "predictions": ["alpha", "beta"]},
        {"id": "q2", "dataset": "coverageqa", "predictions": ["wrong", "wrong"]},
    ]
    (ctrl_dir / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in ctrl_preds), encoding="utf-8")
    (cand_dir / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in cand_preds), encoding="utf-8")

    np.savez(ctrl_dir / "trajectories" / "q1.npz", unmask_steps=np.array([[1, 3, 4], [1, 3, 4]]), gen_ids=np.array([[10, 99, 99], [10, 99, 99]]))
    np.savez(cand_dir / "trajectories" / "q1.npz", unmask_steps=np.array([[1, 4, 5], [1, 4, 5]]), gen_ids=np.array([[10, 99, 99], [20, 99, 99]]))
    np.savez(ctrl_dir / "trajectories" / "q2.npz", unmask_steps=np.array([[1, 2, 3], [1, 2, 3]]), gen_ids=np.array([[10, 99, 99], [10, 99, 99]]))
    np.savez(cand_dir / "trajectories" / "q2.npz", unmask_steps=np.array([[1, 7, 8], [1, 7, 8]]), gen_ids=np.array([[10, 99, 99], [10, 99, 99]]))

    strat = stratify_order_control_by_eos_shift(
        ctrl_dir,
        cand_dir,
        ["q1", "q2"],
        covqa_meta,
        stop_token_ids=(99,),
        eos_shift_threshold=2.0,
        k_limit=2,
    )
    assert strat["low_shift"]["n_prompts"] == 1
    assert strat["high_shift"]["n_prompts"] == 1
    assert strat["low_shift"]["delta_groups_sum"] == pytest.approx(1.0)
    assert strat["high_shift"]["delta_acc"] == pytest.approx(-1.0)


def test_earliest_vs_boundary_eos_and_length_stratified_metrics() -> None:
    stop_ids = (99,)
    # Draw 0: pos 0 committed at step 12, pos 2 (boundary EOS) at step 15, pos 3 (earliest EOS) at step 2
    # Draw 1: pos 0 committed at step 8, pos 2 (boundary EOS) at step 10, pos 3 (earliest EOS) at step 4
    unmask = np.array([
        [12, 8, 15, 2, 5],
        [8, 6, 10, 4, 7],
    ])
    gen_ids = np.array([
        [10, 11, 99, 99, 99],
        [20, 11, 99, 99, 99],
    ])
    et = compute_eos_timing_metrics(unmask, gen_ids, stop_ids)
    assert et["earliest_eos_commit_step"] == pytest.approx(3.0)
    assert et["boundary_eos_commit_step"] == pytest.approx(12.5)
    assert et["eos_before_pos0_rate"] == pytest.approx(1.0)
    assert et["boundary_eos_before_pos0_rate"] == pytest.approx(0.0)
    assert et["eos_before_content_rate"] == pytest.approx(1.0)

    ls = compute_length_stratified_order_metrics(unmask, gen_ids, stop_ids, early_step_k=8)
    assert ls["n_common_positions"] == 2
    assert ls["n_contributing_pairs"] == 1
    assert ls["lockin_act4_length_confounded"] is True
    assert ls["h_order_stratified"]["short_2_7"]["n_draws"] == 2
    # Draw 0 & 1 share (pos 1, tok 11) in <=8 steps, differ at pos 0 (step 12 vs step 8)
    assert ls["early_window_content_diversity"] == pytest.approx(0.5)
