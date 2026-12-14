"""Bootstrap confidence intervals and paired non-parametric hypothesis tests."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Hashable, Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    if arr.size == 1:
        val = float(arr[0])
        return {"mean": val, "ci_low": val, "ci_high": val, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    low = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "mean": float(arr.mean()),
        "ci_low": low,
        "ci_high": high,
        "n": int(arr.size),
    }


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    n_perm: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired sign-flip permutation test on mean(b - a)."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    valid = np.isfinite(arr_a) & np.isfinite(arr_b)
    diff = arr_b[valid] - arr_a[valid]
    if diff.size == 0:
        return {"diff_mean": float("nan"), "p_value": float("nan"), "n": 0}

    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diff.size))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) + 1) / (n_perm + 1))
    ci = bootstrap_ci(diff, n_boot=1000, seed=seed)
    return {
        "diff_mean": obs,
        "diff_ci_low": ci["ci_low"],
        "diff_ci_high": ci["ci_high"],
        "p_value": p_val,
        "n": int(diff.size),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Adjust p-values for multiple comparisons using step-down Holm-Bonferroni."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        if not np.isfinite(p):
            adjusted[orig_idx] = float("nan")
            continue
        cand = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def bootstrap_ratio_ci(
    tail_inst: Sequence[float],
    tail_base: Sequence[float],
    head_inst: Sequence[float],
    head_base: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Bootstrap CI for Relative Tail-to-Head Retention Ratio (R-THR)."""
    ti = np.asarray(tail_inst, dtype=np.float64)
    tb = np.asarray(tail_base, dtype=np.float64)
    hi = np.asarray(head_inst, dtype=np.float64)
    hb = np.asarray(head_base, dtype=np.float64)
    n_t = min(ti.size, tb.size)
    n_h = min(hi.size, hb.size)
    if n_t == 0 or n_h == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_tail": n_t, "n_head": n_h}

    def _rthr(ti_m: float, tb_m: float, hi_m: float, hb_m: float) -> float:
        return (ti_m / max(tb_m, eps)) / max(hi_m / max(hb_m, eps), eps)

    point = _rthr(float(ti[:n_t].mean()), float(tb[:n_t].mean()), float(hi[:n_h].mean()), float(hb[:n_h].mean()))
    rng = np.random.default_rng(seed)
    idx_t = rng.integers(0, n_t, size=(n_boot, n_t))
    idx_h = rng.integers(0, n_h, size=(n_boot, n_h))
    ti_b = ti[:n_t][idx_t].mean(axis=1)
    tb_b = tb[:n_t][idx_t].mean(axis=1)
    hi_b = hi[:n_h][idx_h].mean(axis=1)
    hb_b = hb[:n_h][idx_h].mean(axis=1)
    ratios = (ti_b / np.maximum(tb_b, eps)) / np.maximum(hi_b / np.maximum(hb_b, eps), eps)
    return {
        "mean": float(point),
        "ci_low": float(np.percentile(ratios, 100.0 * (alpha / 2.0))),
        "ci_high": float(np.percentile(ratios, 100.0 * (1.0 - alpha / 2.0))),
        "n_tail": int(n_t),
        "n_head": int(n_h),
    }


def paired_did_permutation_test(
    base_a: Sequence[float],
    var_a: Sequence[float],
    base_b: Sequence[float],
    var_b: Sequence[float],
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided paired Difference-in-Differences test on (var_b - base_b) - (var_a - base_a)."""
    ba = np.asarray(base_a, dtype=np.float64)
    va = np.asarray(var_a, dtype=np.float64)
    bb = np.asarray(base_b, dtype=np.float64)
    vb = np.asarray(var_b, dtype=np.float64)
    valid = np.isfinite(ba) & np.isfinite(va) & np.isfinite(bb) & np.isfinite(vb)
    da = va[valid] - ba[valid]
    db = vb[valid] - bb[valid]
    if da.size == 0:
        return {
            "did_mean": float("nan"),
            "did_ci_low": float("nan"),
            "did_ci_high": float("nan"),
            "delta_a_mean": float("nan"),
            "delta_b_mean": float("nan"),
            "p_value": float("nan"),
            "n": 0,
        }
    did = db - da
    obs = float(did.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, did.size))
    perm_means = (signs * did[None, :]).mean(axis=1)
    p_val = float((int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) + 1) / (n_perm + 1))
    ci = bootstrap_ci(did, n_boot=1000, seed=seed)
    return {
        "did_mean": obs,
        "did_ci_low": ci["ci_low"],
        "did_ci_high": ci["ci_high"],
        "delta_a_mean": float(da.mean()),
        "delta_b_mean": float(db.mean()),
        "p_value": p_val,
        "n": int(did.size),
    }


def unpaired_diff_permutation_test(
    group_a: Sequence[float],
    group_b: Sequence[float],
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Two-sided label-shuffle permutation test on mean(group_b) - mean(group_a)."""
    a = np.asarray([float(v) for v in group_a if np.isfinite(v)], dtype=np.float64)
    b = np.asarray([float(v) for v in group_b if np.isfinite(v)], dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return {
            "diff_mean": float("nan"),
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "p_value": float("nan"),
            "n_a": int(a.size),
            "n_b": int(b.size),
        }
    obs = float(b.mean() - a.mean())
    pooled = np.concatenate([a, b])
    na = a.size
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        perm = rng.permutation(pooled)
        diffs[i] = perm[na:].mean() - perm[:na].mean()
    p_val = float((int(np.sum(np.abs(diffs) >= abs(obs) - 1e-12)) + 1) / (n_perm + 1))
    return {
        "diff_mean": obs,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "p_value": p_val,
        "n_a": int(a.size),
        "n_b": int(b.size),
    }


def paired_non_inferiority_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    margin: float = -0.03,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap non-inferiority assessment on mean(candidate - baseline) >= margin."""
    arr_a = np.asarray(baseline, dtype=np.float64)
    arr_b = np.asarray(candidate, dtype=np.float64)
    valid = np.isfinite(arr_a) & np.isfinite(arr_b)
    diff = arr_b[valid] - arr_a[valid]
    if diff.size == 0:
        return {
            "diff_mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "paired_sd": float("nan"),
            "margin": float(margin),
            "non_inferior_ci": False,
            "non_inferior_point": False,
            "n": 0,
        }
    ci = bootstrap_ci(diff, n_boot=n_boot, alpha=alpha, seed=seed)
    paired_sd = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    return {
        "diff_mean": float(ci["mean"]),
        "ci_low": float(ci["ci_low"]),
        "ci_high": float(ci["ci_high"]),
        "paired_sd": paired_sd,
        "margin": float(margin),
        "non_inferior_ci": bool(ci["ci_low"] >= float(margin)),
        "non_inferior_point": bool(ci["mean"] >= float(margin)),
        "n": int(diff.size),
    }


def paired_interaction_contrast(
    r00: Sequence[float],
    r01: Sequence[float],
    r10: Sequence[float],
    r11: Sequence[float],
    *,
    n_boot: int = 5000,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Prompt-level 2x2 factorial interaction I(q) = [r11(q) - r10(q)] - [r01(q) - r00(q)]."""
    a00 = np.asarray(r00, dtype=np.float64)
    a01 = np.asarray(r01, dtype=np.float64)
    a10 = np.asarray(r10, dtype=np.float64)
    a11 = np.asarray(r11, dtype=np.float64)
    valid = np.isfinite(a00) & np.isfinite(a01) & np.isfinite(a10) & np.isfinite(a11)
    if not np.any(valid):
        return {
            "interaction_mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "n": 0,
        }
    i_vals = (a11[valid] - a10[valid]) - (a01[valid] - a00[valid])
    obs = float(i_vals.mean())
    ci = bootstrap_ci(i_vals, n_boot=n_boot, seed=seed)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, i_vals.size))
    perm_means = (signs * i_vals[None, :]).mean(axis=1)
    p_val = float((int(np.sum(np.abs(perm_means) >= abs(obs) - 1e-12)) + 1) / (n_perm + 1))
    return {
        "interaction_mean": obs,
        "ci_low": float(ci["ci_low"]),
        "ci_high": float(ci["ci_high"]),
        "delta_high_mean": float((a11[valid] - a10[valid]).mean()),
        "delta_low_mean": float((a01[valid] - a00[valid]).mean()),
        "p_value": p_val,
        "n": int(i_vals.size),
    }


def exact_hypergeometric_expected_groups(hits: Sequence[Hashable], m: int) -> float:
    """Exact expected number of distinct groups when sampling `m` hits without replacement.

    Computes E[U(m)] = sum_g (1 - C(H - h_g, m) / C(H, m)) analytically using integer math.comb.
    """
    n_total = len(hits)
    if n_total == 0 or m <= 0:
        return 0.0
    counts = Counter(hits)
    if m >= n_total:
        return float(len(counts))
    denom = math.comb(n_total, m)
    expected = 0.0
    for c_g in counts.values():
        rem = n_total - c_g
        prob_absent = (math.comb(rem, m) / denom) if rem >= m else 0.0
        expected += 1.0 - prob_absent
    return float(expected)
