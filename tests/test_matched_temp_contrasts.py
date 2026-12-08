"""Unit tests for Card 1 paired contrast specifications and permutation floor."""

from __future__ import annotations

import numpy as np

from scripts.analyze_matched_temp_control import (
    build_contrast_specs,
    exact_mc_paired_perm_p,
)


def test_contrast_specs_separate_primary_and_eoser_families() -> None:
    primary, diag = build_contrast_specs()
    primary_names = {c[0] for c in primary}
    diag_names = {c[0] for c in diag}

    assert len(primary_names) == 14
    assert diag_names == {
        "eoser_cost_dream_t06",
        "eoser_cost_dream_t10",
        "eoser_cost_llada_t06",
        "eoser_cost_llada_t10",
    }
    assert primary_names.isdisjoint(diag_names)


def test_exact_mc_paired_perm_p_has_positive_floor() -> None:
    a = np.zeros(20, dtype=np.float64)
    b = np.ones(20, dtype=np.float64)
    p = exact_mc_paired_perm_p(a, b, n_perm=10000, seed=42)
    assert p >= 1.0 / 10001.0
    assert p == 1.0 / 10001.0
