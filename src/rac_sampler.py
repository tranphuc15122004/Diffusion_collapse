"""Stage II Reachability-Aware Commitment (RAC), Content-Conditioned Inclusion Calibration,
faithful Two-Temperature (TLC), and Factorized Stop-Content Hazard policies.

All order-only selection distributions depend strictly on pre-sample logits/probs `(z_t)` and
never inspect sampled tokens `x0`, preserving Strict Token-Distribution Preservation (TPP)
with zero extra model forward passes.
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F


def _solver_phase(step_idx: int, total_steps: int) -> str:
    frac = float(step_idx) / float(max(1, int(total_steps)))
    if frac < (1.0 / 3.0):
        return "early"
    if frac < (2.0 / 3.0):
        return "mid"
    return "late"


DEFAULT_PRIOR_MODE = "pl15"
DEFAULT_BETA = 6.0
DEFAULT_LAMBDA = 1.0
DEFAULT_INCLUSION_TAU_GRID = (0.0, 0.05, 0.10, 0.15, 0.25, 0.40)


def compute_stop_content_signals(
    probs: torch.Tensor,
    stop_token_ids: Sequence[int],
    prev_content_probs: torch.Tensor | None = None,
    *,
    return_content_probs: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute stop mass, conditional content diversity, entropy, margin, and optional stability.

    Args:
        probs: `[L, V]` float probability distribution (typically `sample_probs` post-top-p for
            exact Prop. 1 conditional probabilities, or `rank_probs_pre` for A2 bridges).
        stop_token_ids: Vocabulary IDs considered stop/EOS tokens.
        prev_content_probs: Optional `[L, V]` conditional content distribution from previous step.
        return_content_probs: Whether to return the `[L, V]` tensor `r`. Keeping False when
            `prev_content_probs` is unused avoids allocating `[L, V]` clones during rollouts.
    """
    if probs.ndim != 2:
        raise ValueError(f"Expected 2D probs [L, V], got shape {tuple(probs.shape)}")
    seq_len, vocab_n = probs.shape
    probs_f = probs.float().clamp_min(0.0)
    row_sum = probs_f.sum(dim=-1, keepdim=True)
    probs_f = torch.where(row_sum > 0.0, probs_f / row_sum.clamp_min(1e-12), probs_f)

    valid_stops = sorted({int(s) for s in stop_token_ids if 0 <= int(s) < vocab_n})
    if valid_stops:
        stop_idx = torch.tensor(valid_stops, dtype=torch.long, device=probs_f.device)
        e = probs_f.index_select(-1, stop_idx).sum(dim=-1).clamp(0.0, 1.0)
    else:
        stop_idx = None
        e = torch.zeros((seq_len,), dtype=torch.float32, device=probs_f.device)

    c = (1.0 - e).clamp(0.0, 1.0)
    nonzero_c = c > 1e-8

    r = probs_f.clone()
    if stop_idx is not None:
        r[:, stop_idx] = 0.0
    r = torch.where(
        nonzero_c.unsqueeze(-1),
        r / c.unsqueeze(-1).clamp_min(1e-8),
        torch.zeros_like(r),
    )

    u = (1.0 - (r * r).sum(dim=-1)).clamp(0.0, 1.0)
    u = torch.where(nonzero_c, u, torch.zeros_like(u))
    w = (c * u).clamp(0.0, 1.0)

    log2_inv = 1.0 / math.log(2.0)
    h_c = (-torch.special.xlogy(r, r).sum(dim=-1) * log2_inv).clamp_min(0.0)
    h_c = torch.where(nonzero_c, h_c, torch.zeros_like(h_c))

    if vocab_n >= 2:
        top2 = torch.topk(r, k=2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)
    else:
        margin = r[:, 0].clamp(0.0, 1.0) if vocab_n == 1 else torch.zeros_like(c)
    margin = torch.where(nonzero_c, margin, torch.zeros_like(margin))

    if prev_content_probs is not None:
        prev_f = prev_content_probs.float().to(device=r.device)
        tv = 0.5 * (r - prev_f).abs().sum(dim=-1)
        s_stab = torch.where(nonzero_c, (1.0 - tv).clamp(0.0, 1.0), torch.ones_like(c))
    else:
        s_stab = torch.ones_like(c)

    b_stab = (w * s_stab).clamp(0.0, 1.0)
    out: dict[str, torch.Tensor] = {
        "e": e,
        "c": c,
        "u": u,
        "w": w,
        "b_stab": b_stab,
        "s_stab": s_stab,
        "content_entropy_bits": h_c,
        "top2_margin": margin,
    }
    if return_content_probs:
        out["content_probs"] = r
    return out


def compute_boundary_pos(
    gen_tokens_row: torch.Tensor,
    gen_mask_row: torch.Tensor,
    stop_token_ids: Sequence[int],
) -> int:
    """Return smallest committed canvas index containing a stop token, or `L` if unstopped."""
    seq_len = int(gen_mask_row.numel())
    if not stop_token_ids or seq_len == 0:
        return seq_len
    committed_mask = ~gen_mask_row.bool()
    if not bool(torch.any(committed_mask)):
        return seq_len
    stop_t = gen_tokens_row.new_tensor(sorted({int(s) for s in stop_token_ids}))
    is_stop = committed_mask & torch.isin(gen_tokens_row, stop_t)
    if not bool(torch.any(is_stop)):
        return seq_len
    return int(torch.nonzero(is_stop, as_tuple=False)[0].item())


def compute_committed_inclusive_risk_suffix(
    gen_tokens_row: torch.Tensor | None,
    mask_row: torch.Tensor,
    e_row: torch.Tensor,
    c_row: torch.Tensor,
    stop_token_ids: Sequence[int] | None,
    boundary_pos: int,
    *,
    risk_mode: str = "all",
) -> dict[str, torch.Tensor]:
    """Compute O(L) / O(M) visible content mass and strictly-right suffix sums before `boundary_pos`.

    Under `risk_mode='all'`, committed non-stop tokens strictly before `boundary_pos` receive
    content weight `1.0`, while masked slots receive `c_j = 1 - e_j`. Under `risk_mode='mask'`,
    only masked slots contribute (Stage II-A ablation baseline).
    """
    mask_b = mask_row.bool()
    seq_len = int(mask_b.numel())
    m_idx = torch.where(mask_b)[0]
    b_pos = max(0, min(int(boundary_pos), seq_len))

    in_vis_canvas = torch.zeros((seq_len,), dtype=torch.bool, device=mask_b.device)
    in_vis_canvas[:b_pos] = True

    c_masked_canvas = torch.where(mask_b & in_vis_canvas, c_row.double().clamp(0.0, 1.0), torch.zeros((seq_len,), dtype=torch.float64, device=mask_b.device))
    if risk_mode == "all" and gen_tokens_row is not None:
        if stop_token_ids:
            stop_t = gen_tokens_row.new_tensor(sorted({int(s) for s in stop_token_ids}))
            is_stop_tok = torch.isin(gen_tokens_row, stop_t)
        else:
            is_stop_tok = torch.zeros((seq_len,), dtype=torch.bool, device=mask_b.device)
        committed_content_canvas = ((~mask_b) & (~is_stop_tok) & in_vis_canvas).double()
    elif risk_mode == "mask" or (risk_mode == "all" and gen_tokens_row is None):
        committed_content_canvas = torch.zeros((seq_len,), dtype=torch.float64, device=mask_b.device)
    else:
        raise ValueError(f"Unknown risk_mode='{risk_mode}'. Expected 'all' or 'mask'.")

    c_vis_canvas = c_masked_canvas + committed_content_canvas
    d_tot = c_vis_canvas.sum()
    c_tot_mask = c_masked_canvas.sum()

    def _strict_right_suffix(vec: torch.Tensor) -> torch.Tensor:
        if seq_len == 0:
            return vec
        rev = torch.flip(vec, dims=[0])
        return (torch.flip(torch.cumsum(rev, dim=0), dims=[0]) - vec)[m_idx]

    return {
        "m_idx": m_idx,
        "s_right": _strict_right_suffix(c_vis_canvas),
        "s_right_mask": _strict_right_suffix(c_masked_canvas),
        "s_right_committed": _strict_right_suffix(committed_content_canvas),
        "d_tot": d_tot,
        "c_tot_mask": c_tot_mask,
        "n_committed_vis": committed_content_canvas.sum(),
    }


def compute_midrank_scores(values: torch.Tensor, tie_tol: float = 1e-12) -> torch.Tensor:
    """Compute tie-averaged percentile midranks in `[0, 1]` over a 1D active score vector."""
    n = int(values.numel())
    if n == 0:
        return torch.empty((0,), dtype=torch.float64, device=values.device)
    if n == 1:
        return torch.tensor([0.5], dtype=torch.float64, device=values.device)

    vals = values.double()
    sorted_vals, order = torch.sort(vals, descending=False, stable=True)
    is_new = torch.ones((n,), dtype=torch.bool, device=vals.device)
    is_new[1:] = (sorted_vals[1:] - sorted_vals[:-1]) > tie_tol
    group_ids = torch.cumsum(is_new, dim=0) - 1
    n_groups = int(group_ids[-1].item()) + 1

    ranks = torch.arange(n, dtype=torch.float64, device=vals.device)
    group_sums = torch.zeros((n_groups,), dtype=torch.float64, device=vals.device)
    group_counts = torch.zeros((n_groups,), dtype=torch.float64, device=vals.device)
    group_sums.scatter_add_(0, group_ids, ranks)
    group_counts.scatter_add_(0, group_ids, torch.ones_like(ranks))
    avg_sorted = (group_sums / group_counts)[group_ids] / float(n - 1)

    out = torch.empty_like(avg_sorted)
    out.scatter_(0, order, avg_sorted)
    return out


def compute_pl_pair_log_probs(
    log_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Plackett-Luce subset log-probabilities over all pairs `p < q` in `float64`."""
    m = int(log_weights.numel())
    if m < 2:
        raise ValueError(f"Need M >= 2 for pair enumeration, got {m}")
    lw = log_weights.double()
    lw = lw - lw.max()
    log_A = torch.logsumexp(lw, dim=0)

    mat = lw.unsqueeze(0).expand(m, m).clone()
    mat.fill_diagonal_(float("-inf"))
    log_A_minus = torch.logsumexp(mat, dim=1)

    idx_p, idx_q = torch.triu_indices(m, m, offset=1, device=lw.device)
    raw_log_q = (
        lw[idx_p]
        + lw[idx_q]
        - log_A
        + torch.logaddexp(-log_A_minus[idx_p], -log_A_minus[idx_q])
    )
    log_q0 = torch.log_softmax(raw_log_q, dim=0)
    return idx_p, idx_q, log_q0


def _build_prior_log_weights(
    max_prob_m: torch.Tensor,
    prior_mode: str,
) -> torch.Tensor:
    if prior_mode == "pl05":
        return max_prob_m.double() / 0.05
    if prior_mode == "pl10":
        return max_prob_m.double() / 0.10
    if prior_mode == "pl15":
        return max_prob_m.double() / 0.15
    if prior_mode == "pl20":
        return max_prob_m.double() / 0.20
    if prior_mode == "midrank15":
        return compute_midrank_scores(max_prob_m) / 0.15
    if prior_mode == "midrank05":
        return compute_midrank_scores(max_prob_m) / 0.05
    raise ValueError(f"Unknown prior_mode='{prior_mode}'")


def _subset_metrics_batch(
    subsets: torch.Tensor,
    e_m: torch.Tensor,
    c_A: torch.Tensor,
    w_vis: torch.Tensor,
    in_A: torch.Tensor,
    s_right: torch.Tensor,
    s_right_mask: torch.Tensor,
    s_right_committed: torch.Tensor,
    d_tot: torch.Tensor,
    *,
    interaction_mode: str = "joint",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(U_t, R_t, H_t, vis_content, occluded_mask_mass, occluded_committed_cnt)` for `[P, k]`."""
    p_cnt, k_tok = subsets.shape
    e_sub = e_m[subsets]
    in_a_sub = in_A[subsets]
    surv = torch.ones((p_cnt, k_tok), dtype=torch.float64, device=subsets.device)
    if k_tok > 1:
        surv[:, 1:] = torch.cumprod((1.0 - e_sub[:, :-1]).clamp_min(0.0), dim=1)

    u_surv = torch.ones_like(surv) if interaction_mode in ("u_additive", "full_additive") else surv
    r_surv = torch.ones_like(surv) if interaction_mode == "full_additive" else surv

    u_vals = (w_vis[subsets] * u_surv).mean(dim=1)
    h_vals = 1.0 - torch.prod((1.0 - e_sub * in_a_sub).clamp_min(0.0), dim=1)
    vis_c_vals = (c_A[subsets] * surv).sum(dim=1)
    occ_mask = (surv * e_sub * s_right_mask[subsets]).sum(dim=1)
    occ_comm = (surv * e_sub * s_right_committed[subsets]).sum(dim=1)

    if float(d_tot.item()) > 1e-8:
        risk_num = (r_surv * e_sub * s_right[subsets]).sum(dim=1)
        r_vals = risk_num / (1e-6 + d_tot)
    else:
        r_vals = torch.zeros_like(u_vals)
    return u_vals, r_vals, h_vals, vis_c_vals, occ_mask, occ_comm


def _gumbel_topk_subsets(
    log_weights: torch.Tensor,
    k_tok: int,
    n_draws: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample `n_draws` subsets of size `k_tok` from PL(`exp(log_weights)`), sorted ascending `[n_draws, k]`."""
    m = int(log_weights.numel())
    u = torch.empty((n_draws, m), dtype=torch.float64, device=log_weights.device).uniform_(
        1e-12, 1.0 - 1e-12, generator=generator
    )
    gumbels = -torch.log(-torch.log(u))
    keys = log_weights.double().unsqueeze(0) + gumbels
    idx = torch.topk(keys, k=k_tok, dim=1).indices
    return torch.sort(idx, dim=1).values


def _sample_from_probs(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    probs_c = probs.double().clamp_min(0.0)
    probs_c = probs_c / probs_c.sum().clamp_min(1e-15)
    if generator is not None:
        return int(torch.multinomial(probs_c, num_samples=1, generator=generator).item())
    return int(torch.multinomial(probs_c, num_samples=1).item())


def _kl_capped_multiplier(
    log_q0: torch.Tensor,
    obj: torch.Tensor,
    kl_cap: float,
    *,
    s_max: float = 1.0,
    n_iters: int = 24,
) -> tuple[float, torch.Tensor, torch.Tensor, float]:
    """Find largest `s in [0, s_max]` so `KL(Q(s) || Q0) <= kl_cap` via monotonic bisection."""
    log_q_full = torch.log_softmax(log_q0 + float(s_max) * obj, dim=0)
    q_full = torch.exp(log_q_full)
    kl_full = float((q_full * (log_q_full - log_q0)).sum().clamp_min(0.0).item())
    if kl_cap <= 0.0 or kl_full <= kl_cap + 1e-12:
        return float(s_max), log_q_full, q_full, kl_full

    lo, hi = 0.0, float(s_max)
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        lq = torch.log_softmax(log_q0 + mid * obj, dim=0)
        q = torch.exp(lq)
        kl_val = float((q * (lq - log_q0)).sum().clamp_min(0.0).item())
        if kl_val <= kl_cap:
            lo = mid
        else:
            hi = mid
    lq_res = torch.log_softmax(log_q0 + lo * obj, dim=0)
    q_res = torch.exp(lq_res)
    kl_res = float((q_res * (lq_res - log_q0)).sum().clamp_min(0.0).item())
    return float(lo), lq_res, q_res, kl_res


def match_kl_multiplier(
    log_q0: torch.Tensor,
    obj: torch.Tensor,
    target_kl: float,
    *,
    max_scale: float = 128.0,
    n_iters: int = 32,
) -> dict[str, Any]:
    """Find `eta >= 0` such that `KL(Q_0 exp(eta * obj) / Z || Q_0) == target_kl` (for additive KL-matched ablation)."""
    if target_kl <= 1e-12 or float((obj.max() - obj.min()).item()) <= 1e-12:
        q0 = torch.exp(log_q0)
        return {"eta": 0.0, "log_q": log_q0, "q": q0, "kl": 0.0, "feasible": target_kl <= 1e-12}

    lo, hi = 0.0, 1.0
    for _ in range(16):
        lq = torch.log_softmax(log_q0 + hi * obj, dim=0)
        q = torch.exp(lq)
        kl = float((q * (lq - log_q0)).sum().clamp_min(0.0).item())
        if kl >= target_kl or hi >= max_scale:
            break
        hi *= 2.0

    lq_hi = torch.log_softmax(log_q0 + hi * obj, dim=0)
    q_hi = torch.exp(lq_hi)
    kl_hi = float((q_hi * (lq_hi - log_q0)).sum().clamp_min(0.0).item())
    if kl_hi < target_kl - 1e-7:
        return {"eta": float(hi), "log_q": lq_hi, "q": q_hi, "kl": kl_hi, "feasible": False}

    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        lq = torch.log_softmax(log_q0 + mid * obj, dim=0)
        q = torch.exp(lq)
        kl = float((q * (lq - log_q0)).sum().clamp_min(0.0).item())
        if kl <= target_kl:
            lo = mid
        else:
            hi = mid
    lq_f = torch.log_softmax(log_q0 + lo * obj, dim=0)
    q_f = torch.exp(lq_f)
    kl_f = float((q_f * (lq_f - log_q0)).sum().clamp_min(0.0).item())
    return {"eta": float(lo), "log_q": lq_f, "q": q_f, "kl": kl_f, "feasible": True}


def evaluate_rac_subset_policy(
    max_prob_row: torch.Tensor,
    e_row: torch.Tensor,
    c_row: torch.Tensor,
    w_row: torch.Tensor,
    mask_row: torch.Tensor,
    boundary_pos: int,
    k_tok: int,
    *,
    prior_mode: str = DEFAULT_PRIOR_MODE,
    beta: float = DEFAULT_BETA,
    lam: float = DEFAULT_LAMBDA,
    alpha: float | None = None,
    gamma: float | None = None,
    eta_h: float = 0.0,
    use_u: bool = True,
    use_r: bool = True,
    gen_tokens_row: torch.Tensor | None = None,
    stop_token_ids: Sequence[int] | None = None,
    risk_mode: str | None = None,
    u_mode: str = "visible",
    interaction_mode: str | None = None,
    kl_cap: float = 0.0,
    generator: torch.Generator | None = None,
    n_proposals: int = 256,
    prepare_only: bool = False,
) -> dict[str, Any]:
    """Evaluate exact (k<=2) or proposal-resampled (k>2) RAC subset policy.

    Supports both legacy `(beta, lam)` and decoupled `(alpha, gamma, eta_h)` parameterizations,
    `risk_mode in ('all', 'mask')`, `interaction_mode in ('joint', 'u_additive', 'full_additive')`,
    and optional `kl_cap` trust region (`D_KL(Q || Q_0) <= kl_cap`).
    """
    eff_alpha = float(alpha) if alpha is not None else (float(beta) if use_u else 0.0)
    eff_gamma = float(gamma) if gamma is not None else (float(beta) * float(lam) if use_r else 0.0)
    eff_eta_h = float(eta_h)
    eff_risk_mode = risk_mode if risk_mode is not None else ("all" if gen_tokens_row is not None else "mask")
    eff_inter = interaction_mode if interaction_mode is not None else ("u_additive" if u_mode == "additive" else "joint")

    mask_b = mask_row.bool()
    seq_len = int(mask_b.numel())
    b_pos = max(0, min(int(boundary_pos), seq_len))
    suf = compute_committed_inclusive_risk_suffix(
        gen_tokens_row,
        mask_b,
        e_row,
        c_row,
        stop_token_ids,
        b_pos,
        risk_mode=eff_risk_mode,
    )
    m_idx = suf["m_idx"]
    m_cnt = int(m_idx.numel())
    k_eff = min(int(k_tok), m_cnt)

    def _empty_ret() -> dict[str, Any]:
        return {
            "selected_idx": torch.empty((0,), dtype=torch.long, device=mask_row.device),
            "ess": 1.0,
            "policy_kl_vs_q0": 0.0,
            "expected_u": 0.0,
            "expected_r": 0.0,
            "expected_h": 0.0,
            "q0_expected_u": 0.0,
            "q0_expected_r": 0.0,
            "std_q0_u": 0.0,
            "std_q0_r": 0.0,
            "cov_q0_ur": 0.0,
            "expected_content_commits": 0.0,
            "expected_visible_content_commits": 0.0,
            "expected_occluded_mask_mass": 0.0,
            "expected_occluded_committed_cnt": 0.0,
            "kl_scale_applied": 1.0,
            "is_exact": True,
            "draw_sample": lambda gen=None: torch.empty((0,), dtype=torch.long, device=mask_row.device),
        }

    if k_eff <= 0:
        return _empty_ret()

    e_m = e_row[m_idx].double().clamp(0.0, 1.0)
    c_m = c_row[m_idx].double().clamp(0.0, 1.0)
    w_m = w_row[m_idx].double().clamp(0.0, 1.0)
    max_prob_m = max_prob_row[m_idx].double()

    in_A = (m_idx < b_pos).double()
    c_A = c_m * in_A
    w_vis = w_m * in_A
    s_right = suf["s_right"]
    s_right_mask = suf["s_right_mask"]
    s_right_comm = suf["s_right_committed"]
    d_tot = suf["d_tot"]

    if k_eff >= m_cnt:
        all_sorted = torch.arange(m_cnt, dtype=torch.long, device=m_idx.device).unsqueeze(0)
        u_v, r_v, h_v, vis_c_v, occ_m_v, occ_c_v = _subset_metrics_batch(
            all_sorted, e_m, c_A, w_vis, in_A, s_right, s_right_mask, s_right_comm, d_tot,
            interaction_mode=eff_inter,
        )
        return {
            "selected_idx": m_idx,
            "ess": 1.0,
            "policy_kl_vs_q0": 0.0,
            "expected_u": float(u_v[0].item()),
            "expected_r": float(r_v[0].item()),
            "expected_h": float(h_v[0].item()),
            "q0_expected_u": float(u_v[0].item()),
            "q0_expected_r": float(r_v[0].item()),
            "std_q0_u": 0.0,
            "std_q0_r": 0.0,
            "cov_q0_ur": 0.0,
            "expected_content_commits": float(c_m.sum().item()),
            "expected_visible_content_commits": float(vis_c_v[0].item()),
            "expected_occluded_mask_mass": float(occ_m_v[0].item()),
            "expected_occluded_committed_cnt": float(occ_c_v[0].item()),
            "kl_scale_applied": 1.0,
            "is_exact": True,
            "draw_sample": lambda gen=None: m_idx,
        }

    lw = _build_prior_log_weights(max_prob_m, prior_mode=prior_mode)

    def _summarize_q(
        log_q0: torch.Tensor,
        u_vals: torch.Tensor,
        r_vals: torch.Tensor,
        h_vals: torch.Tensor,
        vis_c_vals: torch.Tensor | None = None,
        occ_m_vals: torch.Tensor | None = None,
        occ_c_vals: torch.Tensor | None = None,
        c_vals: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        obj = eff_alpha * u_vals - eff_gamma * r_vals - eff_eta_h * h_vals
        q0 = torch.exp(log_q0)
        q0_u = (q0 * u_vals).sum()
        q0_r = (q0 * r_vals).sum()
        du = u_vals - q0_u
        dr = r_vals - q0_r
        var_u = (q0 * du * du).sum().clamp_min(0.0)
        var_r = (q0 * dr * dr).sum().clamp_min(0.0)
        cov_ur = (q0 * du * dr).sum()

        kl_scale, log_q, q, kl = _kl_capped_multiplier(log_q0, obj, kl_cap, s_max=1.0)
        ess = float((1.0 / (q * q).sum().clamp_min(1e-15)).item())
        metrics = {
            "ess": ess,
            "policy_kl_vs_q0": kl,
            "expected_u": float((q * u_vals).sum().item()),
            "expected_r": float((q * r_vals).sum().item()),
            "expected_h": float((q * h_vals).sum().item()),
            "q0_expected_u": float(q0_u.item()),
            "q0_expected_r": float(q0_r.item()),
            "std_q0_u": float(torch.sqrt(var_u).item()),
            "std_q0_r": float(torch.sqrt(var_r).item()),
            "cov_q0_ur": float(cov_ur.item()),
            "kl_scale_applied": float(kl_scale),
        }
        if c_vals is not None:
            metrics["expected_content_commits"] = float((q * c_vals).sum().item())
        if vis_c_vals is not None:
            metrics["expected_visible_content_commits"] = float((q * vis_c_vals).sum().item())
        if occ_m_vals is not None:
            metrics["expected_occluded_mask_mass"] = float((q * occ_m_vals).sum().item())
        if occ_c_vals is not None:
            metrics["expected_occluded_committed_cnt"] = float((q * occ_c_vals).sum().item())
        return q, metrics

    if k_eff == 1:
        log_q0 = torch.log_softmax(lw - lw.max(), dim=0)
        u_vals = w_vis
        h_vals = e_m * in_A
        if float(d_tot.item()) > 1e-8:
            r_vals = (e_m * s_right) / (1e-6 + d_tot)
        else:
            r_vals = torch.zeros_like(u_vals)
        occ_m_vals = e_m * s_right_mask
        occ_c_vals = e_m * s_right_comm
        q, metrics = _summarize_q(log_q0, u_vals, r_vals, h_vals, c_A, occ_m_vals, occ_c_vals, c_m)

        def _draw_k1(gen: torch.Generator | None = None) -> torch.Tensor:
            pick = _sample_from_probs(q, gen)
            return m_idx[pick : pick + 1]

        sel = torch.empty((0,), dtype=torch.long, device=m_idx.device) if prepare_only else _draw_k1(generator)
        return {"selected_idx": sel, **metrics, "is_exact": True, "draw_sample": _draw_k1}

    if k_eff == 2:
        idx_p, idx_q, log_q0 = compute_pl_pair_log_probs(lw)
        ep = e_m[idx_p]
        eq = e_m[idx_q]
        u_surv_q = torch.ones_like(ep) if eff_inter in ("u_additive", "full_additive") else (1.0 - ep)
        r_surv_q = torch.ones_like(ep) if eff_inter == "full_additive" else (1.0 - ep)

        u_vals = 0.5 * (w_vis[idx_p] + u_surv_q * w_vis[idx_q])
        h_vals = 1.0 - (1.0 - ep * in_A[idx_p]) * (1.0 - eq * in_A[idx_q])
        if float(d_tot.item()) > 1e-8:
            r_vals = (ep * s_right[idx_p] + r_surv_q * eq * s_right[idx_q]) / (1e-6 + d_tot)
        else:
            r_vals = torch.zeros_like(u_vals)
        occ_m_vals = ep * s_right_mask[idx_p] + (1.0 - ep) * eq * s_right_mask[idx_q]
        occ_c_vals = ep * s_right_comm[idx_p] + (1.0 - ep) * eq * s_right_comm[idx_q]

        q, metrics = _summarize_q(log_q0, u_vals, r_vals, h_vals, None, occ_m_vals, occ_c_vals, None)

        pi_m = torch.zeros((m_cnt,), dtype=torch.float64, device=m_idx.device)
        pi_m.index_add_(0, idx_p, q)
        pi_m.index_add_(0, idx_q, q)
        vis_pi_m = torch.zeros((m_cnt,), dtype=torch.float64, device=m_idx.device)
        vis_pi_m.index_add_(0, idx_p, q * in_A[idx_p])
        vis_pi_m.index_add_(0, idx_q, q * (1.0 - ep) * in_A[idx_q])
        metrics["expected_content_commits"] = float((pi_m * c_m).sum().item())
        metrics["expected_visible_content_commits"] = float((vis_pi_m * c_m).sum().item())

        def _draw_k2(gen: torch.Generator | None = None) -> torch.Tensor:
            pick = _sample_from_probs(q, gen)
            return torch.stack((m_idx[idx_p[pick]], m_idx[idx_q[pick]]))

        sel = torch.empty((0,), dtype=torch.long, device=m_idx.device) if prepare_only else _draw_k2(generator)
        return {"selected_idx": sel, **metrics, "is_exact": True, "draw_sample": _draw_k2}

    # k_eff > 2: vectorized Gumbel-Top-k importance resampling
    proposals = _gumbel_topk_subsets(lw, k_eff, n_proposals, generator=generator)
    u_vals, r_vals, h_vals, vis_c_vals, occ_m_vals, occ_c_vals = _subset_metrics_batch(
        proposals, e_m, c_A, w_vis, in_A, s_right, s_right_mask, s_right_comm, d_tot,
        interaction_mode=eff_inter,
    )
    c_vals = c_m[proposals].sum(dim=1)
    log_unif = torch.full((proposals.shape[0],), -math.log(float(proposals.shape[0])), dtype=torch.float64, device=m_idx.device)
    iw, metrics = _summarize_q(log_unif, u_vals, r_vals, h_vals, vis_c_vals, occ_m_vals, occ_c_vals, c_vals)

    def _draw_prop(gen: torch.Generator | None = None) -> torch.Tensor:
        pick = _sample_from_probs(iw, gen)
        return m_idx[proposals[pick]]

    sel = torch.empty((0,), dtype=torch.long, device=m_idx.device) if prepare_only else _draw_prop(generator)
    return {"selected_idx": sel, **metrics, "is_exact": False, "draw_sample": _draw_prop}


def apply_factorized_stop_hazard(
    sample_probs_sel: torch.Tensor,
    mask_row: torch.Tensor,
    sel_idx: torch.Tensor,
    gen_tokens_row: torch.Tensor | None,
    stop_token_ids: Sequence[int],
    boundary_pos: int,
    *,
    eta_max: float = 2.0,
    kl_budget: float = 0.02,
    n_iters: int = 24,
) -> dict[str, Any]:
    """Direction 3: Factorized Stop-Content Hazard Control preserving exact conditional `(s_i, r_i)`.

    Adjusts only stop probability `e_tilde = sigmoid(logit(e_i) - eta_t * d_i)` at selected slots
    strictly before `boundary_pos` under per-step total Bernoulli KL budget `<= kl_budget`.
    Never modifies slots where top-p saturated `e_i == 0` or `e_i == 1`.
    """
    k_sel, vocab_n = sample_probs_sel.shape
    if k_sel == 0 or not stop_token_ids or eta_max <= 0.0 or kl_budget <= 0.0:
        return {
            "probs": sample_probs_sel,
            "eta_applied": 0.0,
            "kl_total": 0.0,
            "n_saturated_stop": 0,
            "n_adjusted": 0,
        }

    probs_f = sample_probs_sel.float().clamp_min(0.0)
    probs_f = probs_f / probs_f.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    valid_stops = sorted({int(s) for s in stop_token_ids if 0 <= int(s) < vocab_n})
    if not valid_stops:
        return {"probs": probs_f, "eta_applied": 0.0, "kl_total": 0.0, "n_saturated_stop": 0, "n_adjusted": 0}

    stop_t = torch.tensor(valid_stops, dtype=torch.long, device=probs_f.device)
    e_sel = probs_f.index_select(-1, stop_t).sum(dim=-1).double().clamp(0.0, 1.0)

    # Compute d_i = C_{>p} / (eps + D_t) for all masked slots; extract for sel_idx
    full_e = torch.zeros((mask_row.numel(),), dtype=torch.float64, device=mask_row.device)
    full_e[sel_idx] = e_sel
    suf = compute_committed_inclusive_risk_suffix(
        gen_tokens_row,
        mask_row.bool(),
        full_e,
        (1.0 - full_e),
        stop_token_ids,
        boundary_pos,
        risk_mode="all",
    )
    m_idx = suf["m_idx"]
    d_canvas = torch.zeros((mask_row.numel(),), dtype=torch.float64, device=mask_row.device)
    if float(suf["d_tot"].item()) > 1e-8:
        d_canvas[m_idx] = suf["s_right"] / (1e-6 + suf["d_tot"])
    d_sel = d_canvas[sel_idx] * (sel_idx < int(boundary_pos)).double()

    saturated = e_sel >= 1.0 - 1e-7
    active = (e_sel > 1e-7) & (e_sel < 1.0 - 1e-7) & (d_sel > 1e-9)
    if not bool(torch.any(active)):
        return {
            "probs": probs_f,
            "eta_applied": 0.0,
            "kl_total": 0.0,
            "n_saturated_stop": int(saturated.sum().item()),
            "n_adjusted": 0,
        }

    e_act = e_sel[active]
    d_act = d_sel[active]
    logits_act = torch.log(e_act) - torch.log1p(-e_act)

    def _kl_sum(eta_val: float) -> tuple[float, torch.Tensor]:
        e_new = torch.sigmoid(logits_act - float(eta_val) * d_act).clamp(1e-9, 1.0 - 1e-9)
        kl_vec = e_new * torch.log(e_new / e_act) + (1.0 - e_new) * torch.log((1.0 - e_new) / (1.0 - e_act))
        return float(kl_vec.sum().clamp_min(0.0).item()), e_new

    kl_hi, e_hi = _kl_sum(eta_max)
    if kl_hi <= kl_budget + 1e-12:
        eta_star, e_star, kl_star = float(eta_max), e_hi, kl_hi
    else:
        lo, hi = 0.0, float(eta_max)
        for _ in range(n_iters):
            mid = 0.5 * (lo + hi)
            km, _ = _kl_sum(mid)
            if km <= kl_budget:
                lo = mid
            else:
                hi = mid
        eta_star = float(lo)
        kl_star, e_star = _kl_sum(eta_star)

    out_probs = probs_f.clone()
    stop_mask_v = torch.zeros((vocab_n,), dtype=torch.bool, device=probs_f.device)
    stop_mask_v[stop_t] = True

    e_new_all = e_sel.clone()
    e_new_all[active] = e_star
    scale_stop = torch.where(active, (e_new_all / e_sel.clamp_min(1e-9)).float(), torch.ones_like(e_sel, dtype=torch.float32))
    scale_cont = torch.where(active, ((1.0 - e_new_all) / (1.0 - e_sel).clamp_min(1e-9)).float(), torch.ones_like(e_sel, dtype=torch.float32))

    out_probs[:, stop_mask_v] *= scale_stop.unsqueeze(-1)
    out_probs[:, ~stop_mask_v] *= scale_cont.unsqueeze(-1)
    out_probs = out_probs / out_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    return {
        "probs": out_probs,
        "eta_applied": eta_star,
        "kl_total": kl_star,
        "n_saturated_stop": int(saturated.sum().item()),
        "n_adjusted": int(active.sum().item()),
    }


def evaluate_inclusion_calibration(
    max_prob_row: torch.Tensor,
    e_row: torch.Tensor,
    c_row: torch.Tensor,
    b_row: torch.Tensor,
    mask_row: torch.Tensor,
    boundary_pos: int,
    k_tok: int,
    *,
    tau_grid: Sequence[float] = DEFAULT_INCLUSION_TAU_GRID,
    tau_ref: float = 0.05,
    risk_delta: float = 0.02,
    min_gain: float = 1e-4,
    gen_tokens_row: torch.Tensor | None = None,
    stop_token_ids: Sequence[int] | None = None,
    risk_mode: str | None = None,
    generator: torch.Generator | None = None,
    n_proposals: int = 128,
    prepare_only: bool = False,
) -> dict[str, Any]:
    """Direction 2: Content-Conditioned Inclusion Calibration over midrank PL temperatures."""
    eff_risk_mode = risk_mode if risk_mode is not None else ("all" if gen_tokens_row is not None else "mask")
    mask_b = mask_row.bool()
    seq_len = int(mask_b.numel())
    b_pos = max(0, min(int(boundary_pos), seq_len))
    suf = compute_committed_inclusive_risk_suffix(
        gen_tokens_row, mask_b, e_row, c_row, stop_token_ids, b_pos, risk_mode=eff_risk_mode,
    )
    m_idx = suf["m_idx"]
    m_cnt = int(m_idx.numel())
    k_eff = min(int(k_tok), m_cnt)

    if k_eff <= 0:
        return {
            "selected_idx": torch.empty((0,), dtype=torch.long, device=mask_row.device),
            "chosen_tau": float(tau_ref),
            "ess": 1.0,
            "policy_kl_vs_q0": 0.0,
            "expected_u": 0.0,
            "expected_r": 0.0,
            "q0_expected_r": 0.0,
            "expected_content_commits": 0.0,
            "expected_visible_content_commits": 0.0,
            "is_exact": True,
            "draw_sample": lambda gen=None: torch.empty((0,), dtype=torch.long, device=mask_row.device),
        }

    e_m = e_row[m_idx].double().clamp(0.0, 1.0)
    c_m = c_row[m_idx].double().clamp(0.0, 1.0)
    b_m = b_row[m_idx].double().clamp(0.0, 1.0)
    max_prob_m = max_prob_row[m_idx].double()

    in_A = (m_idx < b_pos).double()
    c_A = c_m * in_A
    b_vis = b_m * in_A
    d_tot = suf["d_tot"]
    s_right = suf["s_right"]
    s_right_mask = suf["s_right_mask"]
    s_right_comm = suf["s_right_committed"]

    if k_eff >= m_cnt:
        all_sorted = torch.arange(m_cnt, dtype=torch.long, device=m_idx.device).unsqueeze(0)
        u_v, r_v, _, vis_c_v, _, _ = _subset_metrics_batch(
            all_sorted, e_m, c_A, b_vis, in_A, s_right, s_right_mask, s_right_comm, d_tot,
        )
        return {
            "selected_idx": m_idx,
            "chosen_tau": float(tau_ref),
            "ess": 1.0,
            "policy_kl_vs_q0": 0.0,
            "expected_u": float(u_v[0].item()),
            "expected_r": float(r_v[0].item()),
            "q0_expected_r": float(r_v[0].item()),
            "expected_content_commits": float(c_m.sum().item()),
            "expected_visible_content_commits": float(vis_c_v[0].item()),
            "is_exact": True,
            "draw_sample": lambda gen=None: m_idx,
        }

    s_m = compute_midrank_scores(max_prob_m)
    det_local = torch.sort(torch.topk(max_prob_m, k=k_eff).indices).values

    grid = sorted({float(t) for t in tau_grid} | {float(tau_ref)})
    eval_by_tau: dict[float, dict[str, Any]] = {}

    if k_eff == 1:
        r_vals = ((e_m * s_right) / (1e-6 + d_tot)) if float(d_tot.item()) > 1e-8 else torch.zeros_like(e_m)
        det_idx = int(det_local[0].item())
        for tau in grid:
            if tau <= 0.0:
                q = torch.zeros((m_cnt,), dtype=torch.float64, device=m_idx.device)
                q[det_idx] = 1.0
            else:
                lw = s_m / tau
                q = torch.softmax(lw - lw.max(), dim=0)
            obj_val = float((q * b_vis).sum().item())
            exp_r = float((q * r_vals).sum().item())
            eval_by_tau[tau] = {
                "tau": tau,
                "q": q,
                "obj": obj_val,
                "exp_r": exp_r,
                "exp_u": obj_val,
                "exp_c": float((q * c_m).sum().item()),
                "exp_vis_c": float((q * c_A).sum().item()),
                "ess": float((1.0 / (q * q).sum().clamp_min(1e-15)).item()),
                "is_exact": True,
            }
    elif k_eff == 2:
        idx_p, idx_q, _ = compute_pl_pair_log_probs(s_m / max(1e-3, float(tau_ref)))
        ep = e_m[idx_p]
        r_vals = (
            (ep * s_right[idx_p] + (1.0 - ep) * e_m[idx_q] * s_right[idx_q]) / (1e-6 + d_tot)
            if float(d_tot.item()) > 1e-8
            else torch.zeros_like(ep)
        )
        u_vals = 0.5 * (b_vis[idx_p] + (1.0 - ep) * b_vis[idx_q])
        det_p, det_q = int(det_local[0].item()), int(det_local[1].item())
        det_pair_mask = (idx_p == det_p) & (idx_q == det_q)
        for tau in grid:
            if tau <= 0.0:
                q = det_pair_mask.double()
                q = q / q.sum().clamp_min(1.0)
                log_q = torch.where(q > 0, torch.zeros_like(q), torch.full_like(q, float("-inf")))
            else:
                _, _, log_q = compute_pl_pair_log_probs(s_m / tau)
                q = torch.exp(log_q)
            pi_m = torch.zeros((m_cnt,), dtype=torch.float64, device=m_idx.device)
            pi_m.index_add_(0, idx_p, q)
            pi_m.index_add_(0, idx_q, q)
            vis_pi_m = torch.zeros((m_cnt,), dtype=torch.float64, device=m_idx.device)
            vis_pi_m.index_add_(0, idx_p, q * in_A[idx_p])
            vis_pi_m.index_add_(0, idx_q, q * (1.0 - ep) * in_A[idx_q])
            obj_val = float((pi_m * b_vis).sum().item())
            eval_by_tau[tau] = {
                "tau": tau,
                "q": q,
                "log_q": log_q,
                "obj": obj_val,
                "exp_r": float((q * r_vals).sum().item()),
                "exp_u": float((q * u_vals).sum().item()),
                "exp_c": float((pi_m * c_m).sum().item()),
                "exp_vis_c": float((vis_pi_m * c_m).sum().item()),
                "ess": float((1.0 / (q * q).sum().clamp_min(1e-15)).item()),
                "is_exact": True,
            }
    else:
        for tau in grid:
            subs = det_local.unsqueeze(0) if tau <= 0.0 else _gumbel_topk_subsets(s_m / tau, k_eff, n_proposals, generator=generator)
            u_v, r_v, _, vis_c_v, _, _ = _subset_metrics_batch(
                subs, e_m, c_A, b_vis, in_A, s_right, s_right_mask, s_right_comm, d_tot,
            )
            pi_m = torch.zeros((m_cnt,), dtype=torch.float64, device=m_idx.device)
            ones = torch.full_like(subs, 1.0 / float(subs.shape[0]), dtype=torch.float64)
            pi_m.scatter_add_(0, subs.reshape(-1), ones.reshape(-1))
            obj_val = float((pi_m * b_vis).sum().item())
            eval_by_tau[tau] = {
                "tau": tau,
                "subs": subs,
                "obj": obj_val,
                "exp_r": float(r_v.mean().item()),
                "exp_u": float(u_v.mean().item()),
                "exp_c": float(c_m[subs].sum(dim=1).mean().item()),
                "exp_vis_c": float(vis_c_v.mean().item()),
                "ess": float(subs.shape[0]),
                "is_exact": False,
            }

    ref_rec = eval_by_tau[float(tau_ref)]
    risk_cap = float(ref_rec["exp_r"]) + float(risk_delta)
    feasible = [rec for rec in eval_by_tau.values() if rec["exp_r"] <= risk_cap + 1e-12]
    best = max(feasible, key=lambda r: (r["obj"], -r["exp_r"])) if feasible else ref_rec
    if best["obj"] - ref_rec["obj"] <= float(min_gain):
        best = ref_rec

    chosen_tau = float(best["tau"])
    if k_eff == 1:
        kl = float(
            torch.where(
                best["q"] > 1e-15,
                best["q"] * (torch.log(best["q"].clamp_min(1e-15)) - torch.log(ref_rec["q"].clamp_min(1e-15))),
                torch.zeros_like(best["q"]),
            )
            .sum()
            .clamp_min(0.0)
            .item()
        )

        def _draw_inc_k1(gen: torch.Generator | None = None) -> torch.Tensor:
            if chosen_tau <= 0.0:
                return m_idx[det_local]
            pick = _sample_from_probs(best["q"], gen)
            return m_idx[pick : pick + 1]

        draw_fn = _draw_inc_k1
    elif k_eff == 2:
        kl = float(
            torch.where(
                best["q"] > 1e-15,
                best["q"] * (best["log_q"] - ref_rec["log_q"]),
                torch.zeros_like(best["q"]),
            )
            .sum()
            .clamp_min(0.0)
            .item()
        )

        def _draw_inc_k2(gen: torch.Generator | None = None) -> torch.Tensor:
            if chosen_tau <= 0.0:
                return m_idx[det_local]
            pick = _sample_from_probs(best["q"], gen)
            return torch.stack((m_idx[idx_p[pick]], m_idx[idx_q[pick]]))

        draw_fn = _draw_inc_k2
    else:
        kl = 0.0

        def _draw_inc_prop(gen: torch.Generator | None = None) -> torch.Tensor:
            if chosen_tau <= 0.0:
                return m_idx[det_local]
            subs = best["subs"]
            pick = int(torch.randint(0, subs.shape[0], (1,), generator=gen, device=subs.device).item()) if gen is not None else int(torch.randint(0, subs.shape[0], (1,), device=subs.device).item())
            return m_idx[subs[pick]]

        draw_fn = _draw_inc_prop

    sel = torch.empty((0,), dtype=torch.long, device=m_idx.device) if prepare_only else draw_fn(generator)
    return {
        "selected_idx": sel,
        "chosen_tau": chosen_tau,
        "ess": float(best["ess"]),
        "policy_kl_vs_q0": kl,
        "expected_u": float(best["exp_u"]),
        "expected_r": float(best["exp_r"]),
        "q0_expected_r": float(ref_rec["exp_r"]),
        "expected_content_commits": float(best["exp_c"]),
        "expected_visible_content_commits": float(best["exp_vis_c"]),
        "is_exact": bool(best["is_exact"]),
        "draw_sample": draw_fn,
    }


def select_tlc_faithful(
    max_prob_row: torch.Tensor,
    mask_row: torch.Tensor,
    k_tok: int,
    *,
    t_pos: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Faithful Two-Temperature (TLC, arXiv:2604.09921) Plackett-Luce power-law selector: w_i = c_i^(1/T_pos)."""
    m_idx = torch.where(mask_row.bool())[0]
    m_cnt = int(m_idx.numel())
    k_eff = min(int(k_tok), m_cnt)
    if k_eff <= 0:
        return torch.empty((0,), dtype=torch.long, device=m_idx.device)
    if k_eff >= m_cnt:
        return m_idx
    if t_pos <= 0.0:
        top_local = torch.topk(max_prob_row[m_idx].float(), k=k_eff).indices
        return m_idx[top_local]

    lw = torch.log(max_prob_row[m_idx].double().clamp_min(1e-12)) / float(t_pos)
    probs = torch.softmax(lw - lw.max(), dim=0).clamp_min(1e-15)
    probs = probs / probs.sum()
    if generator is not None:
        picked = torch.multinomial(probs, num_samples=k_eff, replacement=False, generator=generator)
    else:
        picked = torch.multinomial(probs, num_samples=k_eff, replacement=False)
    return m_idx[picked]


class Stage2StepTelemetryAccumulator:
    """Lightweight per-phase Stage II diagnostics logged along actual rollouts (0 extra NFE)."""

    def __init__(self, total_steps: int) -> None:
        self.total_steps = max(1, int(total_steps))
        self.phases: dict[str, dict[str, float]] = {
            ph: {
                "n_steps": 0.0,
                "expected_u_sum": 0.0,
                "expected_r_sum": 0.0,
                "expected_h_sum": 0.0,
                "std_q0_u_sum": 0.0,
                "std_q0_r_sum": 0.0,
                "cov_q0_ur_sum": 0.0,
                "policy_kl_vs_q0_sum": 0.0,
                "ess_sum": 0.0,
                "exact_steps": 0.0,
                "boundary_eos_events": 0.0,
                "eos_before_boundary": 0.0,
                "eos_behind_boundary": 0.0,
                "committed_content_occluded_tokens": 0.0,
                "masked_content_occluded_mass": 0.0,
                "hazard_kl_sum": 0.0,
                "hazard_saturated_slots": 0.0,
                "hazard_total_slots": 0.0,
                "wall_ms_sum": 0.0,
            }
            for ph in ("early", "mid", "late")
        }

    def record(
        self,
        *,
        step_idx: int,
        rac_res: dict[str, Any] | None,
        selected_idx: torch.Tensor,
        x0_row: torch.Tensor,
        gen_tokens_row: torch.Tensor,
        gen_mask_row: torch.Tensor,
        stop_token_ids: Sequence[int],
        boundary_pos: int,
        sample_c_row: torch.Tensor,
        hazard_info: dict[str, Any] | None = None,
        wall_ms: float = 0.0,
    ) -> None:
        ph = _solver_phase(int(step_idx), self.total_steps)
        ps = self.phases[ph]
        ps["n_steps"] += 1.0
        ps["wall_ms_sum"] += float(wall_ms)

        if rac_res is not None:
            ps["expected_u_sum"] += float(rac_res.get("expected_u", 0.0))
            ps["expected_r_sum"] += float(rac_res.get("expected_r", 0.0))
            ps["expected_h_sum"] += float(rac_res.get("expected_h", 0.0))
            ps["std_q0_u_sum"] += float(rac_res.get("std_q0_u", 0.0))
            ps["std_q0_r_sum"] += float(rac_res.get("std_q0_r", 0.0))
            ps["cov_q0_ur_sum"] += float(rac_res.get("cov_q0_ur", 0.0))
            ps["policy_kl_vs_q0_sum"] += float(rac_res.get("policy_kl_vs_q0", 0.0))
            ps["ess_sum"] += float(rac_res.get("ess", 1.0))
            if rac_res.get("is_exact", False):
                ps["exact_steps"] += 1.0

        stop_set = {int(s) for s in stop_token_ids}
        sel_list = [int(p) for p in selected_idx.detach().cpu().tolist()]
        new_stops_before: list[int] = []
        n_behind = 0
        for p in sel_list:
            tok_id = int(x0_row[p].item())
            if tok_id in stop_set:
                if p < int(boundary_pos):
                    new_stops_before.append(p)
                else:
                    n_behind += 1
        ps["eos_before_boundary"] += float(len(new_stops_before))
        ps["eos_behind_boundary"] += float(n_behind)

        if new_stops_before:
            new_b = min(new_stops_before)
            ps["boundary_eos_events"] += 1.0
            sel_set = set(sel_list)
            # Count visible committed content and masked content between [new_b+1 .. boundary_pos-1]
            # Wait: check newly committed slots in sel_set too? Wait: newly committed content in (new_b, boundary_pos)
            # OR already-committed content in (new_b, boundary_pos): count already-committed strictly before this step
            occ_comm = 0
            occ_mask = 0.0
            gen_tok_cpu = gen_tokens_row.detach().cpu().tolist()
            gen_m_cpu = gen_mask_row.detach().cpu().tolist()
            c_cpu = sample_c_row.detach().float().cpu().tolist()
            for j in range(new_b + 1, min(int(boundary_pos), len(gen_tok_cpu))):
                if not gen_m_cpu[j]:
                    if int(gen_tok_cpu[j]) not in stop_set:
                        occ_comm += 1
                elif j not in sel_set:
                    occ_mask += float(c_cpu[j])
            ps["committed_content_occluded_tokens"] += float(occ_comm)
            ps["masked_content_occluded_mass"] += float(occ_mask)

        if hazard_info is not None:
            ps["hazard_kl_sum"] += float(hazard_info.get("kl_total", 0.0))
            ps["hazard_saturated_slots"] += float(hazard_info.get("n_saturated_stop", 0))
            ps["hazard_total_slots"] += float(len(sel_list))

    def summary(self) -> dict[str, Any]:
        tot_steps = sum(ps["n_steps"] for ps in self.phases.values())
        agg: dict[str, Any] = {
            "n_steps": int(tot_steps),
            "by_phase": {},
        }
        d_tot = max(1.0, tot_steps)
        for k in (
            "expected_u", "expected_r", "expected_h", "std_q0_u", "std_q0_r", "cov_q0_ur",
            "policy_kl_vs_q0", "ess", "wall_ms", "hazard_kl",
        ):
            src_k = "ess_sum" if k == "ess" else f"{k}_sum"
            agg[k] = round(sum(ps[src_k] for ps in self.phases.values()) / d_tot, 5)
        agg["exact_step_frac"] = round(sum(ps["exact_steps"] for ps in self.phases.values()) / d_tot, 4)
        agg["boundary_eos_event_rate"] = round(sum(ps["boundary_eos_events"] for ps in self.phases.values()) / d_tot, 4)
        agg["eos_committed_before_boundary"] = int(sum(ps["eos_before_boundary"] for ps in self.phases.values()))
        agg["eos_committed_behind_boundary"] = int(sum(ps["eos_behind_boundary"] for ps in self.phases.values()))
        agg["committed_content_occluded_tokens"] = int(sum(ps["committed_content_occluded_tokens"] for ps in self.phases.values()))
        agg["masked_content_occluded_mass"] = round(float(sum(ps["masked_content_occluded_mass"] for ps in self.phases.values())), 3)
        haz_tot = sum(ps["hazard_total_slots"] for ps in self.phases.values())
        agg["hazard_saturated_eos_frac"] = (
            round(float(sum(ps["hazard_saturated_slots"] for ps in self.phases.values()) / haz_tot), 4)
            if haz_tot > 0 else 0.0
        )

        for ph, ps in self.phases.items():
            pn = ps["n_steps"]
            dpn = max(1.0, pn)
            agg["by_phase"][ph] = {
                "n_steps": int(pn),
                "expected_u": round(ps["expected_u_sum"] / dpn, 5) if pn else 0.0,
                "expected_r": round(ps["expected_r_sum"] / dpn, 5) if pn else 0.0,
                "expected_h": round(ps["expected_h_sum"] / dpn, 5) if pn else 0.0,
                "std_q0_u": round(ps["std_q0_u_sum"] / dpn, 5) if pn else 0.0,
                "std_q0_r": round(ps["std_q0_r_sum"] / dpn, 5) if pn else 0.0,
                "policy_kl_vs_q0": round(ps["policy_kl_vs_q0_sum"] / dpn, 5) if pn else 0.0,
                "ess": round(ps["ess_sum"] / dpn, 2) if pn else 1.0,
                "boundary_eos_event_rate": round(ps["boundary_eos_events"] / dpn, 4) if pn else 0.0,
                "eos_before_boundary": int(ps["eos_before_boundary"]),
                "eos_behind_boundary": int(ps["eos_behind_boundary"]),
                "committed_content_occluded_tokens": int(ps["committed_content_occluded_tokens"]),
            }
        return agg


def select_stage2_positions(
    *,
    max_prob_row: torch.Tensor,
    sample_probs_row: torch.Tensor,
    gen_tokens_row: torch.Tensor,
    gen_mask_row: torch.Tensor,
    stop_token_ids: Sequence[int],
    k_tok: int,
    step_idx: int,
    total_steps: int,
    alg: str,
    tlc_tpos: float = 1.0,
    rac_enable: bool = False,
    rac_prior: str = DEFAULT_PRIOR_MODE,
    rac_alpha: float = 3.0,
    rac_gamma: float = 6.0,
    rac_eta_h: float = 0.0,
    rac_risk_mode: str = "all",
    rac_u_mode: str = "visible",
    rac_interaction_mode: str | None = None,
    rac_kl_cap: float = 0.0,
    rac_early_window_frac: float | None = None,
    boundary_pos_override: int | None = None,
    hazard_eta_max: float = 0.0,
    hazard_kl_budget: float = 0.02,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Unified Stage II position + optional stop-hazard selector for Dream, LLaDA, and Block Diffusion."""
    mask_b = gen_mask_row.bool()
    n_m = int(mask_b.sum().item())
    k_eff = min(int(k_tok), n_m)
    if k_eff <= 0:
        return {
            "selected_idx": torch.empty((0,), dtype=torch.long, device=mask_b.device),
            "rac_res": None,
            "hazard_res": None,
            "tilde_probs_sel": None,
            "boundary_pos": 0,
            "sample_c": torch.zeros_like(max_prob_row),
            "wall_ms": 0.0,
        }

    t0 = time.perf_counter()
    b_pos = (
        int(boundary_pos_override)
        if boundary_pos_override is not None
        else compute_boundary_pos(gen_tokens_row, mask_b, stop_token_ids)
    )
    sig = compute_stop_content_signals(sample_probs_row, stop_token_ids, return_content_probs=False)

    rac_res: dict[str, Any] | None = None
    step_frac = float(step_idx) / float(max(1, int(total_steps)))
    in_early_window = (rac_early_window_frac is None) or (step_frac < float(rac_early_window_frac))

    if rac_enable:
        if k_eff >= n_m:
            selected_idx = torch.where(mask_b)[0]
        elif not in_early_window:
            # Pivot #2 Early-Window RAC: hard switch to deterministic Strict TPP after cutoff
            scores = max_prob_row.float().masked_fill(~mask_b, float("-inf"))
            selected_idx = torch.topk(scores, k=k_eff).indices
        else:
            rac_res = evaluate_rac_subset_policy(
                max_prob_row,
                sig["e"],
                sig["c"],
                sig["w"],
                mask_b,
                b_pos,
                k_eff,
                prior_mode=rac_prior,
                alpha=rac_alpha,
                gamma=rac_gamma,
                eta_h=rac_eta_h,
                gen_tokens_row=gen_tokens_row,
                stop_token_ids=stop_token_ids,
                risk_mode=rac_risk_mode,
                u_mode=rac_u_mode,
                interaction_mode=rac_interaction_mode,
                kl_cap=rac_kl_cap,
                generator=generator,
            )
            selected_idx = rac_res["selected_idx"]
    elif alg == "tlc":
        selected_idx = select_tlc_faithful(
            max_prob_row, mask_b, k_eff, t_pos=float(tlc_tpos), generator=generator,
        )
    else:
        raise ValueError(f"select_stage2_positions called without rac_enable=True or alg='tlc' (alg={alg})")

    hazard_res: dict[str, Any] | None = None
    tilde_probs_sel: torch.Tensor | None = None
    if float(hazard_eta_max) > 0.0 and k_eff > 0:
        hazard_res = apply_factorized_stop_hazard(
            sample_probs_row[selected_idx],
            mask_b,
            selected_idx,
            gen_tokens_row,
            stop_token_ids,
            b_pos,
            eta_max=float(hazard_eta_max),
            kl_budget=float(hazard_kl_budget),
        )
        tilde_probs_sel = hazard_res["probs"]

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "selected_idx": selected_idx,
        "rac_res": rac_res,
        "hazard_res": hazard_res,
        "tilde_probs_sel": tilde_probs_sel,
        "boundary_pos": b_pos,
        "sample_c": sig["c"],
        "wall_ms": wall_ms,
    }
