"""Unit tests for H1 vs H2 controlled diversity and 2x2 factorial interaction metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics.diversity import vendi_score
from src.metrics.h1_h2 import (
    classify_sample_validity,
    classify_sample_validity_symmetric,
    compute_2x2_interaction,
    compute_coverageqa_valid_metrics,
    compute_valid_pair_diversity,
    paired_common_support_contrast,
    per_sample_fourgram_repeat,
    size_matched_vendi_score,
    truncate_to_words,
)
from src.metrics.knowledge import (
    classify_open_outcome,
    classify_open_outcome_symmetric,
    is_short_output,
    punctuation_cutoff_flag,
)


def _embeddings_with_constant_cos(n: int, cos_val: float, dim: int = 16) -> np.ndarray:
    """Construct n unit vectors whose pairwise cosine similarity equals `cos_val`."""
    emb = np.zeros((n, dim), dtype=np.float64)
    common_coef = float(np.sqrt(cos_val))
    unique_coef = float(np.sqrt(1.0 - cos_val))
    emb[:, 0] = common_coef
    for i in range(n):
        emb[i, i + 1] = unique_coef
    return emb


def test_valid_pair_diversity_matches_exact_formula() -> None:
    # 4/8 valid responses with pairwise dissimilarity d_ij = 0.80 (cos = 0.20)
    emb = _embeddings_with_constant_cos(n=8, cos_val=0.20, dim=16)
    valid_mask = [True, False, True, False, True, False, True, False]
    res = compute_valid_pair_diversity(emb, valid_mask)
    expected_valid_pair = (6.0 / 28.0) * 0.80  # C(4,2)/C(8,2) * 0.80 = 0.1714285714...
    assert res["n_valid"] == 4.0
    assert res["validity_rate"] == pytest.approx(0.50, abs=1e-9)
    assert res["conditional_dissimilarity"] == pytest.approx(0.80, abs=1e-9)
    assert res["valid_pair_diversity"] == pytest.approx(expected_valid_pair, abs=1e-9)


def test_valid_pair_diversity_fewer_than_two_valid() -> None:
    emb = _embeddings_with_constant_cos(n=4, cos_val=0.25, dim=8)
    res = compute_valid_pair_diversity(emb, [True, False, False, False])
    assert res["valid_pair_diversity"] == 0.0
    assert np.isnan(res["conditional_dissimilarity"])
    assert res["validity_rate"] == pytest.approx(0.25)


def test_size_matched_vendi_score_exact_and_deterministic() -> None:
    emb = _embeddings_with_constant_cos(n=6, cos_val=0.25, dim=12)
    mask_two = [True, True, False, False, False, False]
    assert np.isnan(size_matched_vendi_score(emb, mask_two, m=4, q=0.5))

    mask_four = [True, False, True, True, False, True]
    exact_four = vendi_score(emb[[0, 2, 3, 5]], q=0.5)
    assert size_matched_vendi_score(emb, mask_four, m=4, q=0.5) == pytest.approx(exact_four, abs=1e-9)

    # All 6 symmetric embeddings -> every 4-subset has identical VS_0.5
    mask_all = [True] * 6
    s1 = size_matched_vendi_score(emb, mask_all, m=4, q=0.5, n_draws=200, seed=42)
    s2 = size_matched_vendi_score(emb, mask_all, m=4, q=0.5, n_draws=200, seed=42)
    assert s1 == pytest.approx(exact_four, abs=1e-9)
    assert s1 == s2


def test_paired_common_support_contrast_drops_nan_prompts() -> None:
    run_a = {"q1": 1.0, "q2": float("nan"), "q3": 2.0, "q4": 3.0}
    run_b = {"q1": 2.0, "q2": 4.0, "q3": float("nan"), "q4": 5.0, "q5": 6.0}
    c = paired_common_support_contrast(run_a, run_b, n_perm=500, seed=42)
    assert c["n_shared"] == 4
    assert c["n_common"] == 2
    assert c["mean_a"] == pytest.approx(2.0)
    assert c["mean_b"] == pytest.approx(3.5)
    assert c["diff_mean"] == pytest.approx(1.5)


def test_compute_2x2_interaction_exact_and_holm() -> None:
    qids = [f"q{i}" for i in range(6)]
    y00 = {q: 2.0 for q in qids}
    y10 = {q: 3.5 for q in qids}
    y01 = {q: 3.8 for q in qids}
    y11 = {q: 4.3 for q in qids}  # I_AB = 4.3 - 3.5 - 3.8 + 2.0 = -1.0
    out = compute_2x2_interaction(y00, y10, y01, y11, n_perm=1000, seed=42)
    assert out["interaction"]["n_common"] == 6
    assert out["interaction"]["interaction_mean"] == pytest.approx(-1.0, abs=1e-9)
    assert len(out["contrasts"]) == 6
    for c in out["contrasts"].values():
        assert "p_holm" in c
        assert c["p_holm"] >= c["p_value"] - 1e-12


def test_truncate_to_words_and_sample_validity_filters() -> None:
    assert truncate_to_words("  one   two three   four five ", 3) == "one two three"
    assert truncate_to_words("one two", 0) == ""

    rep_phrase = "the best solution is " * 10
    preds = [
        "ok",  # tiny_junk
        "I am sorry, I cannot help with that request today.",  # spurious_refusal
        "This looks truncated early despite words.",  # truncated_stub (act_len=10 < 16)
        rep_phrase.strip(),  # substantive but high 4-gram repeat
        "A completely clean substantive response explaining multiple distinct options carefully and clearly.",
    ]
    act_lens = [2, 12, 10, 40, 20]
    res = classify_sample_validity(preds, act_lens=act_lens, trunc_thresh=16, max_rep4=0.05)
    assert res["outcomes"] == [
        "tiny_junk",
        "spurious_refusal",
        "truncated_stub",
        "substantive",
        "substantive",
    ]
    assert res["substantive_mask"] == [False, False, False, True, True]
    assert res["clean_valid_mask"] == [False, False, False, False, True]
    assert res["rep4_per_sample"][3] > 0.50
    assert per_sample_fourgram_repeat(preds[4]) == pytest.approx(0.0)


def test_coverageqa_valid_metrics() -> None:
    preds = ["Brazil", "I cannot answer that.", "Argentina", "Atlantis"]
    groups = [["Brazil", "Brasil"], ["Argentina"], ["Chile"]]
    m = compute_coverageqa_valid_metrics(preds, groups)
    assert m["non_refusal_rate"] == pytest.approx(0.75)
    assert m["n_non_refusal"] == 3.0
    assert m["unique_valid"] == 2.0
    assert m["unique_valid_per_non_refusal"] == pytest.approx(2.0 / 3.0)
    assert m["unique_valid_per_sample"] == pytest.approx(0.50)


def test_symmetric_ar_dllm_validity_and_decomposition() -> None:
    title = "Best Health Tips for Busy People"
    # Legacy classifier was asymmetric when act_len=15 vs act_len=None
    assert classify_open_outcome(title, act_len=15) == "truncated_stub"
    assert classify_open_outcome(title, act_len=None) == "substantive"
    # Symmetric classifier treats identical text identically
    assert classify_open_outcome_symmetric(title) == "substantive"
    assert is_short_output(title, min_words=12) is True

    # Punctuation cutoff distinguishes truncated prose from complete titles/lists
    assert punctuation_cutoff_flag(title)["format"] == "list_or_title"
    assert punctuation_cutoff_flag(title)["flagged"] is False
    assert punctuation_cutoff_flag("In the bustling city of New York, a group of")["flagged"] is True
    assert punctuation_cutoff_flag("Bukhara is a city in Uzbekistan.")["flagged"] is False

    # Decomposition identity: valid_pair_diversity == valid_pair_frac * conditional_dissimilarity
    emb = _embeddings_with_constant_cos(n=8, cos_val=0.20, dim=16)
    res = compute_valid_pair_diversity(emb, [True, False, True, False, True, False, True, False])
    assert res["valid_pair_frac"] == pytest.approx(6.0 / 28.0, abs=1e-9)
    assert res["valid_pair_diversity"] == pytest.approx(
        res["valid_pair_frac"] * res["conditional_dissimilarity"], abs=1e-9
    )

    sym = classify_sample_validity_symmetric(
        [
            "ok",
            "I am sorry, I cannot help with that request.",
            title,
            "In the bustling city of New York, a group of",
            "This complete response provides several distinct ideas clearly.",
        ]
    )
    assert sym["outcomes"] == ["tiny_junk", "spurious_refusal", "substantive", "substantive", "substantive"]
    assert sym["sym_clean_mask"] == [False, False, True, True, True]
    assert sym["punct_cutoff_prose_mask"] == [False, False, False, True, False]
    assert sym["short_output_mask"] == [True, True, True, True, True]
