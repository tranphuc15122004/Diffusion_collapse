"""Bootstrap confidence intervals and paired non-parametric hypothesis tests."""

from __future__ import annotations

from typing import Sequence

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
    p_val = float((np.abs(perm_means) >= abs(obs) - 1e-12).mean())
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
