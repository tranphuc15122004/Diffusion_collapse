"""H1 vs H2 controlled diversity, common-support contrast, and 2x2 factorial interaction metrics."""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from src.metrics.diversity import _l2_normalize, vendi_score
from src.metrics.knowledge import (
    clean_qa_prediction,
    classify_open_outcome,
    classify_open_outcome_symmetric,
    compute_coverageqa_metrics,
    is_refusal,
    is_short_output,
    punctuation_cutoff_flag,
)
from src.metrics.stats import holm_bonferroni, paired_permutation_test

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def per_sample_fourgram_repeat(text: str, n: int = 4) -> float:
    """Fraction of repeated n-grams (1 - unique/total) within a single response."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    toks = _WORD_RE.findall((text or "").lower())
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return float(1.0 - (len(set(grams)) / len(grams)))


def truncate_to_words(text: str, max_words: int) -> str:
    """Truncate text to at most `max_words` whitespace-delimited words."""
    if max_words < 0:
        raise ValueError(f"max_words must be >= 0, got {max_words}")
    if max_words == 0:
        return ""
    words = (text or "").strip().split()
    return " ".join(words[:max_words])


def classify_sample_validity(
    preds: Sequence[str],
    act_lens: Sequence[int | None] | None = None,
    trunc_thresh: int = 16,
    max_rep4: float = 0.05,
) -> dict[str, Any]:
    """Classify per-response validity under both substantive and clean-valid (low-repetition) rules."""
    if act_lens is None:
        act_seq: list[int | None] = [None] * len(preds)
    else:
        if len(act_lens) != len(preds):
            raise ValueError(f"Length mismatch: preds={len(preds)} vs act_lens={len(act_lens)}")
        act_seq = list(act_lens)

    outcomes: list[str] = []
    rep4_per_sample: list[float] = []
    word_lens: list[int] = []
    substantive_mask: list[bool] = []
    clean_valid_mask: list[bool] = []

    for pred, alen in zip(preds, act_seq):
        outcome = classify_open_outcome(pred, alen, trunc_thresh=trunc_thresh)
        rep4 = per_sample_fourgram_repeat(pred, n=4)
        wlen = len((pred or "").replace("\u200b", "").strip().split())
        is_sub = outcome == "substantive"
        is_clean = is_sub and (rep4 < max_rep4)

        outcomes.append(outcome)
        rep4_per_sample.append(rep4)
        word_lens.append(wlen)
        substantive_mask.append(is_sub)
        clean_valid_mask.append(is_clean)

    return {
        "outcomes": outcomes,
        "substantive_mask": substantive_mask,
        "clean_valid_mask": clean_valid_mask,
        "rep4_per_sample": rep4_per_sample,
        "word_lens": word_lens,
    }


def classify_sample_validity_symmetric(
    preds: Sequence[str],
    max_rep4: float = 0.05,
    short_word_thresh: int = 12,
) -> dict[str, Any]:
    """Classify per-response validity symmetrically across AR and dLLM outputs."""
    outcomes: list[str] = []
    sym_valid_mask: list[bool] = []
    sym_clean_mask: list[bool] = []
    short_output_mask: list[bool] = []
    punct_cutoff_mask: list[bool] = []
    punct_cutoff_prose_mask: list[bool] = []
    rep4_per_sample: list[float] = []
    word_lens: list[int] = []

    for pred in preds:
        outcome = classify_open_outcome_symmetric(pred)
        rep4 = per_sample_fourgram_repeat(pred, n=4)
        wlen = len((pred or "").replace("\u200b", "").strip().split())
        is_sub = outcome == "substantive"
        pflag = punctuation_cutoff_flag(pred)
        flagged = bool(pflag["flagged"])
        prose_flagged = flagged and (pflag["format"] == "prose")
        is_short = is_short_output(pred, min_words=short_word_thresh)

        outcomes.append(outcome)
        sym_valid_mask.append(is_sub)
        sym_clean_mask.append(is_sub and (rep4 < max_rep4))
        short_output_mask.append(is_short)
        punct_cutoff_mask.append(flagged)
        punct_cutoff_prose_mask.append(prose_flagged)
        rep4_per_sample.append(rep4)
        word_lens.append(wlen)

    return {
        "outcomes": outcomes,
        "sym_valid_mask": sym_valid_mask,
        "sym_clean_mask": sym_clean_mask,
        "short_output_mask": short_output_mask,
        "punct_cutoff_mask": punct_cutoff_mask,
        "punct_cutoff_prose_mask": punct_cutoff_prose_mask,
        "rep4_per_sample": rep4_per_sample,
        "word_lens": word_lens,
    }


def compute_valid_pair_diversity(
    embeddings: np.ndarray,
    valid_mask: Sequence[bool],
) -> dict[str, float]:
    """Compute joint valid-pair diversity D_valid-pair(q) = 2/(K(K-1)) * sum_{i<j} v_i v_j d(y_i, y_j)."""
    emb = _l2_normalize(embeddings)
    k = emb.shape[0]
    if len(valid_mask) != k:
        raise ValueError(f"Length mismatch: embeddings={k} vs valid_mask={len(valid_mask)}")
    mask = np.asarray([bool(v) for v in valid_mask], dtype=bool)
    n_valid = int(mask.sum())
    validity_rate = float(n_valid / k) if k > 0 else 0.0

    if k < 2:
        return {
            "valid_pair_diversity": 0.0,
            "valid_pair_frac": 0.0,
            "conditional_dissimilarity": float("nan"),
            "validity_rate": validity_rate,
            "n_valid": float(n_valid),
        }

    cos_mat = emb @ emb.T
    dissim = np.clip(1.0 - cos_mat, 0.0, 1.0)
    iu = np.triu_indices(k, k=1)
    pair_valid = mask[iu[0]] & mask[iu[1]]
    pair_dissim = dissim[iu]

    total_pairs = k * (k - 1) / 2.0
    valid_pair_frac = float(np.sum(pair_valid) / total_pairs) if total_pairs > 0 else 0.0
    valid_pair_div = float(np.sum(pair_dissim[pair_valid]) / total_pairs) if np.any(pair_valid) else 0.0
    cond_dissim = float(np.mean(pair_dissim[pair_valid])) if np.any(pair_valid) else float("nan")
    return {
        "valid_pair_diversity": valid_pair_div,
        "valid_pair_frac": valid_pair_frac,
        "conditional_dissimilarity": cond_dissim,
        "validity_rate": validity_rate,
        "n_valid": float(n_valid),
    }


def size_matched_vendi_score(
    embeddings: np.ndarray,
    valid_mask: Sequence[bool],
    m: int,
    q: float = 0.5,
    n_draws: int = 200,
    seed: int = 42,
) -> float:
    """Compute size-matched Vendi Score over subsets of exact size `m` among valid responses."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    emb = _l2_normalize(embeddings)
    if len(valid_mask) != emb.shape[0]:
        raise ValueError(f"Length mismatch: embeddings={emb.shape[0]} vs valid_mask={len(valid_mask)}")
    valid_idx = [i for i, v in enumerate(valid_mask) if bool(v)]
    n_valid = len(valid_idx)
    if n_valid < m:
        return float("nan")

    valid_emb = emb[valid_idx]
    if n_valid == m:
        return vendi_score(valid_emb, q=q)

    n_comb = math.comb(n_valid, m)
    if n_comb <= n_draws:
        scores = [vendi_score(valid_emb[list(comb)], q=q) for comb in itertools.combinations(range(n_valid), m)]
        return float(np.mean(scores))

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_draws):
        chosen = rng.choice(n_valid, size=m, replace=False)
        scores.append(vendi_score(valid_emb[chosen], q=q))
    return float(np.mean(scores))


def paired_common_support_contrast(
    run_a_by_qid: Mapping[str, float],
    run_b_by_qid: Mapping[str, float],
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired permutation contrast on B - A restricted to finite common-support prompts."""
    shared_qids = sorted(set(run_a_by_qid.keys()) & set(run_b_by_qid.keys()))
    common_qids = [
        qid
        for qid in shared_qids
        if np.isfinite(float(run_a_by_qid[qid])) and np.isfinite(float(run_b_by_qid[qid]))
    ]
    if not common_qids:
        return {
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "diff_mean": float("nan"),
            "diff_ci_low": float("nan"),
            "diff_ci_high": float("nan"),
            "p_value": float("nan"),
            "n_common": 0,
            "n_shared": len(shared_qids),
        }

    vals_a = [float(run_a_by_qid[q]) for q in common_qids]
    vals_b = [float(run_b_by_qid[q]) for q in common_qids]
    res = paired_permutation_test(vals_a, vals_b, n_perm=n_perm, seed=seed)
    return {
        "mean_a": float(np.mean(vals_a)),
        "mean_b": float(np.mean(vals_b)),
        "diff_mean": float(res["diff_mean"]),
        "diff_ci_low": float(res["diff_ci_low"]),
        "diff_ci_high": float(res["diff_ci_high"]),
        "p_value": float(res["p_value"]),
        "n_common": len(common_qids),
        "n_shared": len(shared_qids),
    }


def compute_2x2_interaction(
    y00_map: Mapping[str, float],
    y10_map: Mapping[str, float],
    y01_map: Mapping[str, float],
    y11_map: Mapping[str, float],
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute additive 2x2 factorial interaction I_AB = Y11 - Y10 - Y01 + Y00 and all 6 contrasts."""
    all_maps = (y00_map, y10_map, y01_map, y11_map)
    shared = sorted(set(y00_map) & set(y10_map) & set(y01_map) & set(y11_map))
    common_qids = [
        qid for qid in shared if all(np.isfinite(float(m[qid])) for m in all_maps)
    ]

    if not common_qids:
        interaction = {
            "interaction_mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "n_common": 0,
        }
    else:
        i_vals = np.asarray(
            [
                float(y11_map[q]) - float(y10_map[q]) - float(y01_map[q]) + float(y00_map[q])
                for q in common_qids
            ],
            dtype=np.float64,
        )
        res = paired_permutation_test(np.zeros_like(i_vals), i_vals, n_perm=n_perm, seed=seed)
        interaction = {
            "interaction_mean": float(res["diff_mean"]),
            "ci_low": float(res["diff_ci_low"]),
            "ci_high": float(res["diff_ci_high"]),
            "p_value": float(res["p_value"]),
            "n_common": len(common_qids),
        }

    pairs = [
        ("00_vs_10", y00_map, y10_map),
        ("00_vs_01", y00_map, y01_map),
        ("00_vs_11", y00_map, y11_map),
        ("10_vs_11", y10_map, y11_map),
        ("01_vs_11", y01_map, y11_map),
        ("10_vs_01", y10_map, y01_map),
    ]
    contrasts: dict[str, dict[str, Any]] = {}
    p_vals: list[float] = []
    pair_names: list[str] = []
    for name, map_a, map_b in pairs:
        c = paired_common_support_contrast(map_a, map_b, n_perm=n_perm, seed=seed)
        contrasts[name] = c
        pair_names.append(name)
        p_vals.append(float(c["p_value"]))

    adj = holm_bonferroni(p_vals)
    for name, p_h in zip(pair_names, adj):
        contrasts[name]["p_holm"] = float(p_h)

    return {
        "interaction": interaction,
        "contrasts": contrasts,
    }


def compute_coverageqa_valid_metrics(
    preds: Sequence[str],
    answer_groups: Sequence[Sequence[str]],
    category: str | None = None,
) -> dict[str, float]:
    """Augment CoverageQA metrics with non-refusal rate and valid-answer yield per response."""
    base = compute_coverageqa_metrics(preds, answer_groups, category=category)
    n_non_refusal = sum(1 for p in preds if not is_refusal(clean_qa_prediction(p)))
    n_total = len(preds)
    out = dict(base)
    out["non_refusal_rate"] = float(1.0 - base["refusal_rate"])
    out["n_non_refusal"] = float(n_non_refusal)
    out["unique_valid_per_non_refusal"] = (
        float(base["unique_valid"] / n_non_refusal) if n_non_refusal > 0 else float("nan")
    )
    out["unique_valid_per_sample"] = (
        float(base["unique_valid"] / n_total) if n_total > 0 else 0.0
    )
    return out
