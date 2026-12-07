"""Unit tests for 0-CU Stage 1 mechanistic trajectory diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.analyze_stage1_trajectories import (
    compute_branching_step_metrics,
    compute_first_eos_metrics,
    compute_order_lockin_jaccard,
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
