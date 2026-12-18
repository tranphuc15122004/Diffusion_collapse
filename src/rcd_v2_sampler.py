"""RCD v2 (DEV 0.1): Single-step certified lexical-competition lead-position intervention.

Implements docs/v3.4.3_sw_vcd_acl2027/05_RCD_V2_METHOD_SPEC.md cleanly separated from
RCD v1 (src/rcd_sampler.py). Reuses frozen 4-tier role lookup, boundary, and additive
exposure primitives without modifying RCD v1 behavior.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
import hashlib
import json
import math
import time
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize as scipy_minimize
import torch
import torch.nn.functional as F

from src.rcd_sampler import (
    ROLE_FMT,
    ROLE_LEX,
    ROLE_MASK,
    ROLE_STOP,
    RoleLookupTable,
    _phase_name,
    build_binary_role_table,
    build_role_lookup_table,
    compute_rcd_exposure,
    compute_rcd_role_signals,
)

RCD_V2_VERSION: str = "0.1"
VALID_SCORE_MODES: tuple[str, ...] = ("g", "g2", "three_draw", "a")
VALID_WINDOW_MODES: tuple[str, ...] = ("early_quarter", "step0", "all")

_NEG_INF: float = -1e300
GAMMA_ROUND_GUARD: float = 1e-13


@dataclass(frozen=True)
class RCDv2Config:
    """Configuration for RCD v2 (DEV 0.1 defaults from 05_RCD_V2_METHOD_SPEC.md §4.2)."""

    tau: float = 0.15
    lam: float = 18.0
    beta: float = 8.0
    kappa: float = 0.75
    eps_a: float = 0.05
    eps_c: float = 0.15
    eps_r: float = 0.01
    gamma: float = 0.005
    score_mode: str = "g"
    window_mode: str = "early_quarter"
    enforce_exposure_constraints: bool = True
    intervention_enable: bool = True
    dual_gap_tol: float = 1e-8
    max_dual_iters: int = 80
    pgd_fallback_iters: int = 500
    tau_ref: float = 0.15

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tau) and self.tau > 0.0):
            raise ValueError(f"tau must be finite > 0, got {self.tau}")
        if not (math.isfinite(self.lam) and self.lam >= 0.0):
            raise ValueError(f"lam must be finite >= 0, got {self.lam}")
        if not (math.isfinite(self.beta) and self.beta > 0.0):
            raise ValueError(f"beta must be finite > 0, got {self.beta}")
        if not (math.isfinite(self.kappa) and self.kappa > 0.0):
            raise ValueError(f"kappa must be finite > 0, got {self.kappa}")
        if not (math.isfinite(self.eps_a) and 0.0 < self.eps_a < 1.0):
            raise ValueError(f"eps_a must be in (0, 1), got {self.eps_a}")
        if not (math.isfinite(self.eps_c) and self.eps_c > 0.0):
            raise ValueError(f"eps_c must be finite > 0, got {self.eps_c}")
        if not (math.isfinite(self.eps_r) and self.eps_r > 0.0):
            raise ValueError(f"eps_r must be finite > 0, got {self.eps_r}")
        if not (math.isfinite(self.gamma) and self.gamma > 0.0):
            raise ValueError(f"gamma must be finite > 0, got {self.gamma}")
        if self.score_mode not in VALID_SCORE_MODES:
            raise ValueError(f"score_mode must be one of {VALID_SCORE_MODES}, got {self.score_mode!r}")
        if self.window_mode not in VALID_WINDOW_MODES:
            raise ValueError(f"window_mode must be one of {VALID_WINDOW_MODES}, got {self.window_mode!r}")
        if not (math.isfinite(self.dual_gap_tol) and self.dual_gap_tol > 0.0):
            raise ValueError(f"dual_gap_tol must be finite > 0, got {self.dual_gap_tol}")
        if int(self.max_dual_iters) < 1:
            raise ValueError(f"max_dual_iters must be >= 1, got {self.max_dual_iters}")
        if int(self.pgd_fallback_iters) < 0:
            raise ValueError(f"pgd_fallback_iters must be >= 0, got {self.pgd_fallback_iters}")
        if not (math.isfinite(self.tau_ref) and self.tau_ref > 0.0):
            raise ValueError(f"tau_ref must be finite > 0, got {self.tau_ref}")

    def window_end(self, total_steps: int) -> int:
        t_tot = max(1, int(total_steps))
        if self.window_mode == "early_quarter":
            return int(math.ceil(t_tot / 4.0))
        if self.window_mode == "step0":
            return 1
        return t_tot

    def is_in_window(self, step_idx: int, total_steps: int) -> bool:
        s = int(step_idx)
        return 0 <= s < self.window_end(total_steps)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["version"] = RCD_V2_VERSION
        return payload

    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@torch.no_grad()
def compute_rcd_v2_signals(
    sample_probs: torch.Tensor,
    role_table: RoleLookupTable,
    *,
    gen_mask: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Compute role masses and subtraction-free float64 LEX moments/competition sums."""
    tbl = role_table.to(sample_probs.device)
    base_sig = compute_rcd_role_signals(sample_probs, tbl)

    lead_shape = sample_probs.shape[:-1]
    vocab = sample_probs.shape[-1]
    dev = sample_probs.device
    n_total = int(math.prod(lead_shape)) if lead_shape else 1

    p_flat = sample_probs.reshape(n_total, vocab)
    if gen_mask is not None:
        mask_flat = gen_mask.bool().reshape(n_total)
        active_idx = torch.where(mask_flat)[0]
    else:
        active_idx = torch.arange(n_total, dtype=torch.long, device=dev)

    c2 = torch.zeros((n_total,), dtype=torch.float64, device=dev)
    c3 = torch.zeros((n_total,), dtype=torch.float64, device=dev)
    c4 = torch.zeros((n_total,), dtype=torch.float64, device=dev)
    pair_sum = torch.zeros((n_total,), dtype=torch.float64, device=dev)
    three_draw_sum = torch.zeros((n_total,), dtype=torch.float64, device=dev)

    if active_idx.numel() > 0:
        lex_mask_f64 = tbl.lex_mask.to(device=dev, dtype=torch.float64)
        step = max(1, int(chunk_size))
        for start in range(0, int(active_idx.numel()), step):
            c_idx = active_idx[start : start + step]
            p_lex = p_flat.index_select(0, c_idx).to(dtype=torch.float64) * lex_mask_f64
            p2 = p_lex * p_lex
            c2_c = p2.sum(dim=-1)
            c3_c = (p2 * p_lex).sum(dim=-1)
            c4_c = (p2 * p2).sum(dim=-1)

            # Exclusive prefix/suffix sums avoid C2^2 - C4 catastrophic cancellation.
            if vocab > 1:
                pref_p2 = torch.zeros_like(p2)
                pref_p2[:, 1:] = torch.cumsum(p2[:, :-1], dim=-1)
                pair_c = (p2 * pref_p2).sum(dim=-1)

                pref_p1 = torch.zeros_like(p_lex)
                pref_p1[:, 1:] = torch.cumsum(p_lex[:, :-1], dim=-1)
                suff_p1 = torch.zeros_like(p_lex)
                suff_p1[:, :-1] = torch.flip(
                    torch.cumsum(torch.flip(p_lex[:, 1:], dims=[-1]), dim=-1),
                    dims=[-1],
                )
                three_c = (p2 * (pref_p1 + suff_p1)).sum(dim=-1)
            else:
                pair_c = torch.zeros((c_idx.numel(),), dtype=torch.float64, device=dev)
                three_c = torch.zeros((c_idx.numel(),), dtype=torch.float64, device=dev)

            c2[c_idx] = c2_c
            c3[c_idx] = c3_c
            c4[c_idx] = c4_c
            pair_sum[c_idx] = pair_c
            three_draw_sum[c_idx] = three_c

    return {
        "e": base_sig["e"],
        "ell": base_sig["ell"],
        "fmt": base_sig["fmt"],
        "unmapped_mass": base_sig["unmapped_mass"],
        "c2": c2.reshape(lead_shape),
        "c3": c3.reshape(lead_shape),
        "c4": c4.reshape(lead_shape),
        "pair_sum": pair_sum.reshape(lead_shape),
        "three_draw_sum": three_draw_sum.reshape(lead_shape),
    }


@torch.no_grad()
def compute_score_from_signals(
    sig: dict[str, torch.Tensor],
    before_boundary: torch.Tensor,
    score_mode: str = "g",
) -> torch.Tensor:
    """Compute pre-boundary lexical competition score per position in float64."""
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(f"Unknown score_mode={score_mode!r}, expected one of {VALID_SCORE_MODES}")
    bb = before_boundary.to(dtype=torch.float64)
    if score_mode == "g":
        raw = 4.0 * torch.sqrt(sig["pair_sum"].to(dtype=torch.float64).clamp_min(0.0))
    elif score_mode == "g2":
        raw = 16.0 * sig["pair_sum"].to(dtype=torch.float64).clamp_min(0.0)
    elif score_mode == "three_draw":
        raw = 4.0 * sig["three_draw_sum"].to(dtype=torch.float64).clamp_min(0.0)
    else:
        raw = sig["ell"].to(dtype=torch.float64)
    return raw * bb


@torch.no_grad()
def compute_rcd_v2_lead_dp(
    *,
    m_rows: torch.Tensor,      # float64 [G, M]
    r_rows: torch.Tensor,      # float64 [G, M]
    e_rows: torch.Tensor,      # float64 [G, M]
    ell_rows: torch.Tensor,    # float64 [G, M]
    a_rows: torch.Tensor,      # float64 [G, M]
    score_rows: torch.Tensor,  # float64 [G, M]
    k_eff: int,
    tau: float,
    lam: float,
    tau_ref: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Exact O(kM) backward DP for lead distribution pi and conditional full-subset expectations."""
    bsz, n_m = m_rows.shape
    if not (1 <= k_eff < n_m):
        raise ValueError(f"compute_rcd_v2_lead_dp requires 1 <= k_eff < M, got k_eff={k_eff}, M={n_m}")
    dev = m_rows.device

    u_rows = m_rows / float(tau) - float(lam) * r_rows
    u_cp = m_rows / float(tau_ref)
    f_rows = (1.0 - e_rows - ell_rows).clamp(0.0, 1.0)
    one_minus_e = (1.0 - e_rows).clamp(0.0, 1.0)

    # Reference CP(tau_ref) log-partition E_cp[:, 0, k_eff]
    E_cp = torch.full((bsz, n_m + 1, k_eff + 1), _NEG_INF, dtype=torch.float64, device=dev)
    E_cp[:, :, 0] = 0.0
    for j in range(n_m - 1, -1, -1):
        rem_after = n_m - (j + 1)
        max_b = min(k_eff, n_m - j)
        max_both = min(k_eff, rem_after)
        if max_both >= 1:
            E_cp[:, j, 1 : max_both + 1] = torch.logaddexp(
                E_cp[:, j + 1, 1 : max_both + 1],
                u_cp[:, j : j + 1] + E_cp[:, j + 1, 0:max_both],
            )
        if max_b > max_both:
            E_cp[:, j, max_b] = u_cp[:, j] + E_cp[:, j + 1, max_b - 1]
    logZ_cp = E_cp[:, 0, k_eff]

    # Exact suffix DP for P(S) and conditional expectations (c, rbar, rexact, a_full)
    E = torch.full((bsz, n_m + 1, k_eff + 1), _NEG_INF, dtype=torch.float64, device=dev)
    E[:, :, 0] = 0.0
    Fc = torch.zeros((bsz, n_m + 1, k_eff + 1), dtype=torch.float64, device=dev)
    Fr_add = torch.zeros((bsz, n_m + 1, k_eff + 1), dtype=torch.float64, device=dev)
    Fr_exact = torch.zeros((bsz, n_m + 1, k_eff + 1), dtype=torch.float64, device=dev)
    Fa_full = torch.zeros((bsz, n_m + 1, k_eff + 1), dtype=torch.float64, device=dev)

    for j in range(n_m - 1, -1, -1):
        rem_after = n_m - (j + 1)
        max_b = min(k_eff, n_m - j)
        max_both = min(k_eff, rem_after)
        if max_both >= 1:
            log_skip = E[:, j + 1, 1 : max_both + 1]
            log_take = u_rows[:, j : j + 1] + E[:, j + 1, 0:max_both]
            E[:, j, 1 : max_both + 1] = torch.logaddexp(log_skip, log_take)
            delta = log_take - log_skip
            s = torch.sigmoid(delta)
            one_minus_s = torch.sigmoid(-delta)

            Fc[:, j, 1 : max_both + 1] = (
                one_minus_s * Fc[:, j + 1, 1 : max_both + 1]
                + s * (m_rows[:, j : j + 1] + Fc[:, j + 1, 0:max_both])
            )
            Fr_add[:, j, 1 : max_both + 1] = (
                one_minus_s * Fr_add[:, j + 1, 1 : max_both + 1]
                + s * (r_rows[:, j : j + 1] + Fr_add[:, j + 1, 0:max_both])
            )
            Fr_exact[:, j, 1 : max_both + 1] = (
                one_minus_s * Fr_exact[:, j + 1, 1 : max_both + 1]
                + s * (r_rows[:, j : j + 1] + one_minus_e[:, j : j + 1] * Fr_exact[:, j + 1, 0:max_both])
            )
            Fa_full[:, j, 1 : max_both + 1] = (
                one_minus_s * Fa_full[:, j + 1, 1 : max_both + 1]
                + s * (a_rows[:, j : j + 1] + f_rows[:, j : j + 1] * Fa_full[:, j + 1, 0:max_both])
            )
        if max_b > max_both:
            # Forced take (h == M - j): never read infeasible skip cell E[:, j+1, max_b]
            E[:, j, max_b] = u_rows[:, j] + E[:, j + 1, max_b - 1]
            Fc[:, j, max_b] = m_rows[:, j] + Fc[:, j + 1, max_b - 1]
            Fr_add[:, j, max_b] = r_rows[:, j] + Fr_add[:, j + 1, max_b - 1]
            Fr_exact[:, j, max_b] = r_rows[:, j] + one_minus_e[:, j] * Fr_exact[:, j + 1, max_b - 1]
            Fa_full[:, j, max_b] = a_rows[:, j] + f_rows[:, j] * Fa_full[:, j + 1, max_b - 1]

    n_lead = n_m - k_eff + 1
    d_lead = u_rows[:, :n_lead] + E[:, 1 : n_lead + 1, k_eff - 1]
    logZ_p = torch.logsumexp(d_lead, dim=-1)
    log_pi = d_lead - logZ_p.unsqueeze(-1)
    pi = F.softmax(d_lead, dim=-1)

    c_lead = m_rows[:, :n_lead] + Fc[:, 1 : n_lead + 1, k_eff - 1]
    rbar_lead = r_rows[:, :n_lead] + Fr_add[:, 1 : n_lead + 1, k_eff - 1]
    rexact_lead = r_rows[:, :n_lead] + one_minus_e[:, :n_lead] * Fr_exact[:, 1 : n_lead + 1, k_eff - 1]
    a_full_lead = a_rows[:, :n_lead] + f_rows[:, :n_lead] * Fa_full[:, 1 : n_lead + 1, k_eff - 1]

    return {
        "u_rows": u_rows,
        "E": E,
        "d_lead": d_lead,
        "logZ_p": logZ_p,
        "logZ_cp": logZ_cp,
        "log_pi": log_pi,
        "pi": pi,
        "g_lead": score_rows[:, :n_lead],
        "a_lead": a_rows[:, :n_lead],
        "a_full_lead": a_full_lead,
        "c_lead": c_lead,
        "rbar_lead": rbar_lead,
        "rexact_lead": rexact_lead,
    }


def _kl_mix_logspace(
    log_pi: torch.Tensor,   # [..., n]
    log_z: torch.Tensor,    # [..., n]
    omega: torch.Tensor,    # [...]
    pi: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute q_hat = (1 - omega) * pi + omega * z and KL(q_hat || pi) safely under pi underflow."""
    pi_t = torch.exp(log_pi) if pi is None else pi
    z_t = torch.exp(log_z) if z is None else z
    om = omega.clamp(0.0, 1.0)
    om_exp = om.unsqueeze(-1)
    one_minus = (1.0 - om).unsqueeze(-1)

    q_hat = one_minus * pi_t + om_exp * z_t
    delta = log_z - log_pi

    log_om = torch.where(om_exp > 0.0, torch.log(om_exp.clamp_min(1e-300)), torch.full_like(om_exp, _NEG_INF))
    log_1m = torch.where(one_minus > 0.0, torch.log(one_minus.clamp_min(1e-300)), torch.full_like(one_minus, _NEG_INF))

    log_ratio_mix = torch.logaddexp(log_1m, log_om + delta)
    log_ratio = torch.where(
        om_exp <= 0.0,
        torch.zeros_like(delta),
        torch.where(om_exp >= 1.0, delta, log_ratio_mix),
    )
    terms = torch.where(q_hat > 0.0, q_hat * log_ratio, torch.zeros_like(q_hat))
    kl = terms.sum(dim=-1).clamp_min(0.0)
    return q_hat, kl


def _build_constraints_and_slacks(
    *,
    pi: torch.Tensor,          # [..., n]
    a: torch.Tensor,           # [..., n]
    c: torch.Tensor,           # [..., n]
    rbar: torch.Tensor,        # [..., n]
    rexact: torch.Tensor,      # [..., n]
    eps_a: float,
    eps_c: float,
    eps_r: float,
    enforce_exposure_constraints: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Construct h_j violation matrix and positive slacks s = -E_pi[h] per 05 §6.2."""
    mu_a = (pi * a).sum(dim=-1)
    mu_c = (pi * c).sum(dim=-1)
    mu_rbar = (pi * rbar).sum(dim=-1)
    mu_rexact = (pi * rexact).sum(dim=-1)
    l_a = (1.0 - float(eps_a)) * mu_a

    h0 = l_a.unsqueeze(-1) - a
    h1 = (mu_c - float(eps_c)).unsqueeze(-1) - c
    if enforce_exposure_constraints:
        h2 = rbar - (mu_rbar + float(eps_r)).unsqueeze(-1)
        h3 = rexact - (mu_rexact + float(eps_r)).unsqueeze(-1)
        h = torch.stack([h0, h1, h2, h3], dim=-1)
        slacks = torch.stack(
            [
                float(eps_a) * mu_a,
                torch.full_like(mu_a, float(eps_c)),
                torch.full_like(mu_a, float(eps_r)),
                torch.full_like(mu_a, float(eps_r)),
            ],
            dim=-1,
        )
    else:
        h = torch.stack([h0, h1], dim=-1)
        slacks = torch.stack(
            [
                float(eps_a) * mu_a,
                torch.full_like(mu_a, float(eps_c)),
            ],
            dim=-1,
        )
    ref_means = {
        "mu_a": mu_a,
        "mu_c": mu_c,
        "mu_rbar": mu_rbar,
        "mu_rexact": mu_rexact,
    }
    return h, slacks, ref_means


def _eval_dual_tensors(
    *,
    x_dual: torch.Tensor,    # [..., d]
    log_pi: torch.Tensor,    # [..., n]
    g: torch.Tensor,         # [..., n]
    h: torch.Tensor,         # [..., n, m]
    alpha: float,
    kappa: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate Psi(u, v), grad, Hessian, log_z, z, and D(z) in log-space."""
    m_con = h.shape[-1]
    u = x_dual[..., :m_con]
    v = x_dual[..., m_con]
    w = float(alpha) + v

    uh = torch.einsum("...nm,...m->...n", h, u)
    phi = (g - uh) / w.unsqueeze(-1)
    log_unnorm = log_pi + phi
    logZ = torch.logsumexp(log_unnorm, dim=-1)
    log_z = log_unnorm - logZ.unsqueeze(-1)
    z = torch.exp(log_z)

    # D(z || pi) = sum_j z_j (phi_j - logZ) handles underflowing pi_j exactly.
    delta = phi - logZ.unsqueeze(-1)
    kl_z = torch.where(z > 0.0, z * delta, torch.zeros_like(z)).sum(dim=-1).clamp_min(0.0)
    Psi = v * float(kappa) + w * logZ

    eh = torch.einsum("...n,...nm->...m", z, h)
    grad_v = float(kappa) - kl_z
    grad = torch.cat([-eh, grad_v.unsqueeze(-1)], dim=-1)

    y = torch.cat([h, phi.unsqueeze(-1)], dim=-1)
    y_bar = (z.unsqueeze(-1) * y).sum(dim=-2, keepdim=True)
    dy = y - y_bar
    H = torch.einsum("...n,...ni,...nj->...ij", z, dy, dy) / w.unsqueeze(-1).unsqueeze(-1)
    return Psi, grad, H, log_z, z, kl_z


def _eval_free_v_decimal(
    log_pi_row: torch.Tensor,
    g_row: torch.Tensor,
    beta: float,
    gamma: float,
    *,
    q_row: torch.Tensor | None = None,
) -> tuple[Decimal, Decimal, int]:
    """Resolve unconstrained V_free (or primal F(q)-mu_g) vs gamma in 80-digit Decimal."""
    lp_vals = log_pi_row.detach().cpu().tolist()
    g_vals = g_row.detach().cpu().tolist()
    q_vals = q_row.detach().cpu().tolist() if q_row is not None else None
    tie_eps = Decimal("1e-50")
    with localcontext() as ctx:
        ctx.prec = 80
        lp_d = [Decimal(float(x)) for x in lp_vals]
        mx_lp = max(lp_d)
        w_pi = [(x - mx_lp).exp() for x in lp_d]
        z_pi = sum(w_pi)
        log_z_pi = mx_lp + z_pi.ln()
        log_pi_norm = [x - log_z_pi for x in lp_d]
        pi_d = [w / z_pi for w in w_pi]

        g_d = [Decimal(float(x)) for x in g_vals]
        mu_g_d = sum(p * gv for p, gv in zip(pi_d, g_d))
        beta_d = Decimal(str(float(beta)))
        gamma_d = Decimal(str(float(gamma)))

        if q_vals is None:
            shifts = [beta_d * (gv - mu_g_d) for gv in g_d]
            mx_s = max(shifts)
            w_z = [p * (s - mx_s).exp() for p, s in zip(pi_d, shifts)]
            val_d = (mx_s + sum(w_z).ln()) / beta_d
        else:
            q_raw = [max(Decimal(0), Decimal(float(x))) for x in q_vals]
            q_sum = sum(q_raw)
            if q_sum <= Decimal(0):
                val_d = Decimal(0)
            else:
                q_d = [qv / q_sum for qv in q_raw]
                kl_d = Decimal(0)
                for qv, lpv in zip(q_d, log_pi_norm):
                    if qv > Decimal(0):
                        kl_d += qv * (qv.ln() - lpv)
                val_d = sum(qv * (gv - mu_g_d) for qv, gv in zip(q_d, g_d)) - (kl_d / beta_d)

        diff = val_d - gamma_d
        if abs(diff) <= tie_eps:
            side = 0
        elif diff < Decimal(0):
            side = -1
        else:
            side = 1
        return val_d, gamma_d, side


def _verify_primal_candidate(
    *,
    q_cand: torch.Tensor,  # [..., n]
    log_pi: torch.Tensor,  # [..., n]
    g: torch.Tensor,       # [..., n]
    h: torch.Tensor,       # [..., n, m]
    alpha: float,
    kappa: float,
) -> dict[str, torch.Tensor]:
    """Recompute F(q), KL(q||pi), and full primal constraint violation directly from q_cand."""
    q_c = q_cand.to(dtype=torch.float64).clamp_min(0.0)
    q_sum = q_c.sum(dim=-1)
    q_norm = q_c / q_sum.unsqueeze(-1).clamp_min(1e-300)
    log_q = torch.where(q_norm > 0.0, torch.log(q_norm.clamp_min(1e-323)), torch.zeros_like(q_norm))
    kl_q = torch.where(q_norm > 0.0, q_norm * (log_q - log_pi), torch.zeros_like(q_norm)).sum(dim=-1).clamp_min(0.0)
    eh_q = torch.einsum("...n,...nm->...m", q_norm, h)
    lin_viol = eh_q.max(dim=-1).values.clamp_min(0.0)
    kl_viol = (kl_q - float(kappa)).clamp_min(0.0)
    sum_viol = (q_sum - 1.0).abs()
    primal_viol = torch.maximum(torch.maximum(lin_viol, kl_viol), sum_viol)
    f_q = (q_norm * g).sum(dim=-1) - float(alpha) * kl_q
    return {
        "q_norm": q_norm,
        "kl": kl_q,
        "F": f_q,
        "primal_viol": primal_viol,
    }


def _recover_feasible_primal(
    *,
    log_pi: torch.Tensor,   # [..., n]
    pi: torch.Tensor,       # [..., n]
    log_z: torch.Tensor,    # [..., n]
    z: torch.Tensor,        # [..., n]
    kl_z: torch.Tensor,     # [...]
    g: torch.Tensor,        # [..., n]
    h: torch.Tensor,        # [..., n, m]
    slacks_pi: torch.Tensor,  # [..., m] strictly positive numerical slack at pi
    alpha: float,
    kappa: float,
    tol: float = 1e-12,
) -> dict[str, torch.Tensor]:
    """Mix z with pi along (1-omega)*pi + omega*z and verify strict primal feasibility."""
    eh_z = torch.einsum("...n,...nm->...m", z, h)
    omega = torch.ones_like(kl_z)

    need_kl = kl_z > float(kappa)
    kl_ratio = torch.where(need_kl, float(kappa) / kl_z.clamp_min(1e-300), omega)
    omega = torch.minimum(omega, kl_ratio)

    need_lin = eh_z > 0.0
    lin_ratio = torch.where(
        need_lin,
        slacks_pi / (slacks_pi + eh_z).clamp_min(1e-300),
        torch.ones_like(eh_z),
    )
    omega = torch.minimum(omega, lin_ratio.min(dim=-1).values).clamp(0.0, 1.0)

    q_hat, kl_hat = _kl_mix_logspace(log_pi, log_z, omega, pi=pi, z=z)
    eh_hat = torch.einsum("...n,...nm->...m", q_hat, h)
    max_lin_viol = eh_hat.max(dim=-1).values.clamp_min(0.0)
    kl_viol = (kl_hat - float(kappa)).clamp_min(0.0)

    # Guard floating-point ULP boundary overshoot when mixing omega < 1.
    for shrink in (1.0 - 1e-12, 1.0 - 1e-10, 1.0 - 1e-8):
        bad = (omega < 1.0) & ((max_lin_viol > tol) | (kl_viol > tol))
        if not bool(torch.any(bad)):
            break
        omega = torch.where(bad, (omega * shrink).clamp_min(0.0), omega)
        q_hat, kl_hat = _kl_mix_logspace(log_pi, log_z, omega, pi=pi, z=z)
        eh_hat = torch.einsum("...n,...nm->...m", q_hat, h)
        max_lin_viol = eh_hat.max(dim=-1).values.clamp_min(0.0)
        kl_viol = (kl_hat - float(kappa)).clamp_min(0.0)

    primal_viol = torch.maximum(max_lin_viol, kl_viol)
    is_feas = primal_viol <= tol

    # Fall back strictly to pi if rounding leaves any violation above tol.
    mu_g = (pi * g).sum(dim=-1)
    f_hat = (q_hat * g).sum(dim=-1) - float(alpha) * kl_hat
    q_out = torch.where(is_feas.unsqueeze(-1), q_hat, pi)
    kl_out = torch.where(is_feas, kl_hat, torch.zeros_like(kl_hat))
    f_out = torch.where(is_feas, f_hat, mu_g)
    omega_out = torch.where(is_feas, omega, torch.zeros_like(omega))
    viol_out = torch.where(is_feas, primal_viol, torch.zeros_like(primal_viol))

    return {
        "q_hat": q_out,
        "kl_hat": kl_out,
        "L_F": f_out,
        "omega": omega_out,
        "primal_viol": viol_out,
        "z_lin_viol": eh_z.max(dim=-1).values.clamp_min(0.0),
        "z_kl_viol": (kl_z - float(kappa)).clamp_min(0.0),
    }


@torch.no_grad()
def solve_rcd_v2_dual_pgd_reference(
    *,
    log_pi: torch.Tensor,   # float64 [n]
    g: torch.Tensor,        # float64 [n]
    a: torch.Tensor,        # float64 [n]
    c: torch.Tensor,        # float64 [n]
    rbar: torch.Tensor,     # float64 [n]
    rexact: torch.Tensor,   # float64 [n]
    config: RCDv2Config,
    x_init: torch.Tensor | None = None,
    max_iters: int | None = None,
) -> dict[str, Any]:
    """Single-row reference projected gradient solver implementing 05 §6.2 verbatim."""
    if log_pi.ndim != 1:
        raise ValueError(f"Expected 1D log_pi, got shape {tuple(log_pi.shape)}")
    lp = log_pi.to(dtype=torch.float64)
    g64 = g.to(dtype=torch.float64)
    a64 = a.to(dtype=torch.float64)
    c64 = c.to(dtype=torch.float64)
    rb64 = rbar.to(dtype=torch.float64)
    re64 = rexact.to(dtype=torch.float64)

    pi = torch.exp(lp)
    mu_g = (pi * g64).sum()
    alpha = 1.0 / float(config.beta)
    h, slacks, ref_means = _build_constraints_and_slacks(
        pi=pi,
        a=a64,
        c=c64,
        rbar=rb64,
        rexact=re64,
        eps_a=config.eps_a,
        eps_c=config.eps_c,
        eps_r=config.eps_r,
        enforce_exposure_constraints=config.enforce_exposure_constraints,
    )
    mu_a = ref_means["mu_a"]
    w_g = g64.max() - g64.min()
    if float(w_g.item()) <= 0.0 or float(mu_a.item()) <= 0.0:
        return {
            "q": pi,
            "activated": False,
            "certified": True,
            "uncertified": False,
            "skip_reason": "zero_or_const_g",
            "V_free": 0.0,
            "V_lower": 0.0,
            "V_upper": 0.0,
            "dual_gap": 0.0,
            "delta_g": 0.0,
            "kl_vs_p": 0.0,
            "tv_vs_p": 0.0,
            "omega": 1.0,
            "primal_viol": 0.0,
            "iters": 0,
            "duals": torch.zeros((h.shape[-1] + 1,), dtype=torch.float64, device=lp.device),
        }

    slacks_pi = (-torch.einsum("n,nm->m", pi, h)).clamp_min(0.0)
    d_dim = h.shape[-1] + 1
    x0 = torch.zeros((d_dim,), dtype=torch.float64, device=lp.device)
    psi0, _, _, _, _, _ = _eval_dual_tensors(x_dual=x0, log_pi=lp, g=g64, h=h, alpha=alpha, kappa=config.kappa)
    b = (psi0 - mu_g).clamp_min(0.0)
    v_free = float(b.item())
    if v_free <= config.gamma + GAMMA_ROUND_GUARD:
        _, _, side = _eval_free_v_decimal(lp, g64, config.beta, config.gamma)
        if side < 0:
            return {
                "q": pi,
                "best_feasible_q": pi,
                "best_feasible_kl": 0.0,
                "best_feasible_omega": 1.0,
                "best_feasible_viol": 0.0,
                "best_L": float(mu_g.item()),
                "activated": False,
                "certified": True,
                "uncertified": False,
                "skip_reason": "v_free_below_gamma",
                "V_free": v_free,
                "V_lower": 0.0,
                "V_upper": v_free,
                "dual_gap": 0.0,
                "delta_g": 0.0,
                "kl_vs_p": 0.0,
                "tv_vs_p": 0.0,
                "omega": 1.0,
                "primal_viol": 0.0,
                "iters": 0,
                "duals": x0,
            }
        if side == 0:
            return {
                "q": pi,
                "best_feasible_q": pi,
                "best_feasible_kl": 0.0,
                "best_feasible_omega": 1.0,
                "best_feasible_viol": 0.0,
                "best_L": float(mu_g.item()),
                "activated": False,
                "certified": False,
                "uncertified": True,
                "skip_reason": "uncertified_threshold",
                "V_free": v_free,
                "V_lower": 0.0,
                "V_upper": v_free,
                "dual_gap": 0.0,
                "delta_g": 0.0,
                "kl_vs_p": 0.0,
                "tv_vs_p": 0.0,
                "omega": 1.0,
                "primal_viol": 0.0,
                "iters": 0,
                "duals": x0,
            }

    bounds_den = torch.cat([slacks, torch.tensor([config.kappa], dtype=torch.float64, device=lp.device)])
    ub = b / bounds_den.clamp_min(1e-30)

    x = x0.clone() if x_init is None else x_init.to(dtype=torch.float64, device=lp.device).clamp_min(0.0).minimum(ub)
    best_U = float("inf")
    best_L = float(mu_g.item())
    best_q = pi
    best_kl = 0.0
    best_omega = 1.0
    best_viol = 0.0
    best_dual = x.clone()

    n_iters = int(config.pgd_fallback_iters if max_iters is None else max_iters)
    mu_g_val = float(mu_g.item())
    iters_used = 0
    certified = False
    activated = False
    skip_reason = "uncertified_gap"

    for it in range(max(1, n_iters)):
        iters_used = it + 1
        psi, grad, _, log_z, z, kl_z = _eval_dual_tensors(
            x_dual=x, log_pi=lp, g=g64, h=h, alpha=alpha, kappa=config.kappa
        )
        psi_val = float(psi.item())
        if psi_val < best_U:
            best_U = psi_val
            best_dual = x.clone()

        rec = _recover_feasible_primal(
            log_pi=lp,
            pi=pi,
            log_z=log_z,
            z=z,
            kl_z=kl_z,
            g=g64,
            h=h,
            slacks_pi=slacks_pi,
            alpha=alpha,
            kappa=config.kappa,
        )
        lf_val = float(rec["L_F"].item())
        if lf_val > best_L:
            best_L = lf_val
            best_q = rec["q_hat"]
            best_kl = float(rec["kl_hat"].item())
            best_omega = float(rec["omega"].item())
            best_viol = float(rec["primal_viol"].item())

        v_upper = best_U - mu_g_val
        v_lower = best_L - mu_g_val
        gap = max(0.0, best_U - best_L)

        if v_upper < config.gamma - GAMMA_ROUND_GUARD:
            certified = True
            activated = False
            skip_reason = "v_upper_below_gamma"
            break
        if v_lower >= config.gamma + GAMMA_ROUND_GUARD and gap <= config.dual_gap_tol:
            chk = _verify_primal_candidate(q_cand=best_q, log_pi=lp, g=g64, h=h, alpha=alpha, kappa=config.kappa)
            v_chk = float(chk["F"].item()) - mu_g_val
            gap_chk = max(0.0, best_U - float(chk["F"].item()))
            if float(chk["primal_viol"].item()) <= 1e-11 and v_chk >= config.gamma + GAMMA_ROUND_GUARD and gap_chk <= config.dual_gap_tol:
                certified = True
                activated = True
                skip_reason = "activated"
                best_q = chk["q_norm"]
                best_kl = float(chk["kl"].item())
                best_viol = float(chk["primal_viol"].item())
                best_L = float(chk["F"].item())
                break

        # Exact 05 §6.2 projected gradient backtracking: t = 1, 1/2, 1/4, ...
        t = 1.0
        accepted = False
        step_diff = 0.0
        for _ in range(60):
            x_new = (x - t * grad).clamp_min(0.0).minimum(ub)
            dx = x_new - x
            dx_sq = float((dx * dx).sum().item())
            if dx_sq == 0.0:
                accepted = True
                step_diff = 0.0
                break
            psi_new, _, _, _, _, _ = _eval_dual_tensors(
                x_dual=x_new, log_pi=lp, g=g64, h=h, alpha=alpha, kappa=config.kappa
            )
            rhs = psi_val + float((grad * dx).sum().item()) + 0.5 * dx_sq / t
            if float(psi_new.item()) <= rhs + 1e-14 * max(1.0, abs(psi_val)):
                step_diff = float(dx.abs().max().item())
                x = x_new
                accepted = True
                break
            t *= 0.5
        if (not accepted) or (step_diff == 0.0):
            break

    if not certified:
        psi, _, _, log_z, z, kl_z = _eval_dual_tensors(
            x_dual=x, log_pi=lp, g=g64, h=h, alpha=alpha, kappa=config.kappa
        )
        psi_val = float(psi.item())
        if psi_val < best_U:
            best_U = psi_val
            best_dual = x.clone()
        rec = _recover_feasible_primal(
            log_pi=lp,
            pi=pi,
            log_z=log_z,
            z=z,
            kl_z=kl_z,
            g=g64,
            h=h,
            slacks_pi=slacks_pi,
            alpha=alpha,
            kappa=config.kappa,
        )
        lf_val = float(rec["L_F"].item())
        if lf_val > best_L:
            best_L = lf_val
            best_q = rec["q_hat"]
            best_kl = float(rec["kl_hat"].item())
            best_omega = float(rec["omega"].item())
            best_viol = float(rec["primal_viol"].item())
        v_upper = best_U - mu_g_val
        v_lower = best_L - mu_g_val
        gap = max(0.0, best_U - best_L)
        if v_upper < config.gamma - GAMMA_ROUND_GUARD:
            certified = True
            activated = False
            skip_reason = "v_upper_below_gamma"
        elif v_lower >= config.gamma + GAMMA_ROUND_GUARD and gap <= config.dual_gap_tol:
            chk = _verify_primal_candidate(q_cand=best_q, log_pi=lp, g=g64, h=h, alpha=alpha, kappa=config.kappa)
            v_chk = float(chk["F"].item()) - mu_g_val
            gap_chk = max(0.0, best_U - float(chk["F"].item()))
            if float(chk["primal_viol"].item()) <= 1e-11 and v_chk >= config.gamma + GAMMA_ROUND_GUARD and gap_chk <= config.dual_gap_tol:
                certified = True
                activated = True
                skip_reason = "activated"
                best_q = chk["q_norm"]
                best_kl = float(chk["kl"].item())
                best_viol = float(chk["primal_viol"].item())
                best_L = float(chk["F"].item())
            else:
                certified = False
                activated = False
                skip_reason = "uncertified_primal_mismatch"
        elif abs(v_upper - config.gamma) <= GAMMA_ROUND_GUARD and (best_dual.abs().max().item() <= 1e-15):
            _, _, side = _eval_free_v_decimal(lp, g64, config.beta, config.gamma)
            if side < 0:
                certified = True
                activated = False
                skip_reason = "v_free_below_gamma"
            elif side > 0 and best_viol <= 1e-11 and gap <= config.dual_gap_tol:
                _, _, q_side = _eval_free_v_decimal(lp, g64, config.beta, config.gamma, q_row=best_q)
                if q_side > 0:
                    certified = True
                    activated = True
                    skip_reason = "activated"
                else:
                    skip_reason = "uncertified_threshold"
            else:
                skip_reason = "uncertified_threshold"
        elif v_lower < config.gamma + GAMMA_ROUND_GUARD and v_upper >= config.gamma - GAMMA_ROUND_GUARD:
            skip_reason = "uncertified_threshold"
        else:
            skip_reason = "uncertified_gap"

    q_final = best_q if activated else pi
    kl_final = best_kl if activated else 0.0
    delta_g = float(((q_final - pi) * g64).sum().item())
    tv_final = float(0.5 * (q_final - pi).abs().sum().item())
    return {
        "q": q_final,
        "best_feasible_q": best_q,
        "best_feasible_kl": best_kl,
        "best_feasible_omega": best_omega,
        "best_feasible_viol": best_viol,
        "best_L": best_L,
        "activated": activated,
        "certified": certified,
        "uncertified": not certified,
        "skip_reason": skip_reason,
        "V_free": v_free,
        "V_lower": best_L - mu_g_val,
        "V_upper": best_U - mu_g_val,
        "dual_gap": max(0.0, best_U - best_L),
        "delta_g": delta_g,
        "kl_vs_p": kl_final,
        "tv_vs_p": tv_final,
        "omega": best_omega if activated else 1.0,
        "primal_viol": best_viol if activated else 0.0,
        "iters": iters_used,
        "duals": best_dual,
    }


def _solve_row_lbfgsb_fallback(
    *,
    lp: torch.Tensor,
    pi: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    slacks_pi: torch.Tensor,
    ub: torch.Tensor,
    x_init: torch.Tensor,
    mu_g_val: float,
    alpha: float,
    config: RCDv2Config,
) -> dict[str, Any]:
    """Per-row L-BFGS-B + exact §6.2 PGD fallback when batched Newton leaves a row uncertified."""
    lp_cpu = lp.detach().cpu()
    g_cpu = g.detach().cpu()
    h_cpu = h.detach().cpu()
    ub_np = ub.detach().cpu().numpy()
    bounds = [(0.0, float(u_i)) for u_i in ub_np]
    x0_np = np.clip(x_init.detach().cpu().numpy(), 0.0, ub_np)

    def obj_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        xt = torch.from_numpy(x_np.astype(np.float64, copy=False))
        psi, grad, _, _, _, _ = _eval_dual_tensors(
            x_dual=xt, log_pi=lp_cpu, g=g_cpu, h=h_cpu, alpha=alpha, kappa=config.kappa
        )
        return float(psi.item()), grad.numpy().astype(np.float64, copy=False)

    res = scipy_minimize(
        obj_and_grad,
        x0_np,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-15, "gtol": 1e-13, "maxiter": 400},
    )
    x_sol = torch.from_numpy(np.asarray(res.x, dtype=np.float64)).to(device=lp.device).clamp_min(0.0).minimum(ub)
    psi, _, _, log_z, z, kl_z = _eval_dual_tensors(
        x_dual=x_sol, log_pi=lp, g=g, h=h, alpha=alpha, kappa=config.kappa
    )
    rec = _recover_feasible_primal(
        log_pi=lp,
        pi=pi,
        log_z=log_z,
        z=z,
        kl_z=kl_z,
        g=g,
        h=h,
        slacks_pi=slacks_pi,
        alpha=alpha,
        kappa=config.kappa,
    )
    return {
        "dual": x_sol,
        "U": float(psi.item()),
        "L": float(rec["L_F"].item()),
        "q_hat": rec["q_hat"],
        "kl_hat": float(rec["kl_hat"].item()),
        "omega": float(rec["omega"].item()),
        "primal_viol": float(rec["primal_viol"].item()),
        "iters": int(getattr(res, "nit", 0)),
    }


@torch.no_grad()
def solve_rcd_v2_dual_batch(
    *,
    log_pi: torch.Tensor,    # float64 [B, n_lead]
    pi: torch.Tensor,        # float64 [B, n_lead]
    g: torch.Tensor,         # float64 [B, n_lead]
    a: torch.Tensor,         # float64 [B, n_lead]
    c: torch.Tensor,         # float64 [B, n_lead]
    rbar: torch.Tensor,      # float64 [B, n_lead]
    rexact: torch.Tensor,    # float64 [B, n_lead]
    solve_mask: torch.Tensor | None = None,  # bool [B]
    config: RCDv2Config | None = None,
    use_scipy_fallback: bool = True,
) -> dict[str, Any]:
    """Batched certified dual solver (fast screens -> Projected Damped Newton -> L-BFGS-B/PGD fallback)."""
    cfg = config if config is not None else RCDv2Config()
    bsz, n_lead = log_pi.shape
    dev = log_pi.device
    alpha = 1.0 / float(cfg.beta)

    active_req = (
        torch.ones((bsz,), dtype=torch.bool, device=dev)
        if solve_mask is None
        else solve_mask.to(device=dev, dtype=torch.bool)
    )
    h, slacks, ref_means = _build_constraints_and_slacks(
        pi=pi,
        a=a,
        c=c,
        rbar=rbar,
        rexact=rexact,
        eps_a=cfg.eps_a,
        eps_c=cfg.eps_c,
        eps_r=cfg.eps_r,
        enforce_exposure_constraints=cfg.enforce_exposure_constraints,
    )
    m_con = h.shape[-1]
    d_dim = m_con + 1

    mu_a = ref_means["mu_a"]
    mu_g = (pi * g).sum(dim=-1)
    w_g = g.max(dim=-1).values - g.min(dim=-1).values

    q_out = pi.clone()
    activated = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    certified = torch.ones((bsz,), dtype=torch.bool, device=dev)
    uncertified = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    skip_reasons: list[str] = ["skipped" for _ in range(bsz)]
    v_free_out = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    v_lower_out = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    v_upper_out = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    dual_gap_out = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    kl_out = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    omega_out = torch.ones((bsz,), dtype=torch.float64, device=dev)
    primal_viol_out = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    dual_iters_out = torch.zeros((bsz,), dtype=torch.long, device=dev)
    duals_out = torch.zeros((bsz, d_dim), dtype=torch.float64, device=dev)

    # Fast exact screens (05 §5 & 06 §2.3)
    const_or_zero = active_req & ((w_g <= 0.0) | (mu_a <= 0.0))
    wg_screen = active_req & (~const_or_zero) & (0.25 * float(cfg.beta) * (w_g * w_g) < float(cfg.gamma) - max(1e-12, GAMMA_ROUND_GUARD))
    eval_vfree = active_req & (~const_or_zero)
    need_eval0 = active_req & (~const_or_zero) & (~wg_screen)

    for r in torch.where(const_or_zero)[0].tolist():
        skip_reasons[r] = "zero_or_const_g"
    for r in torch.where(wg_screen)[0].tolist():
        skip_reasons[r] = "wg_bound_below_gamma"

    # P1.1: Compute vectorized V_free (and valid V_upper = V_free) for ALL non-constant active rows including wg_screen.
    if bool(torch.any(eval_vfree)):
        idx_vf = torch.where(eval_vfree)[0]
        lp_vf = log_pi.index_select(0, idx_vf)
        g_vf = g.index_select(0, idx_vf)
        mu_g_vf = mu_g.index_select(0, idx_vf)
        vf_raw = (
            torch.logsumexp(lp_vf + float(cfg.beta) * (g_vf - mu_g_vf.unsqueeze(-1)), dim=-1) / float(cfg.beta)
        ).clamp_min(0.0)
        v_free_out[idx_vf] = vf_raw
        v_upper_out[idx_vf] = vf_raw

    if bool(torch.any(need_eval0)):
        idx0 = torch.where(need_eval0)[0]
        lp0 = log_pi.index_select(0, idx0)
        pi0 = pi.index_select(0, idx0)
        g0 = g.index_select(0, idx0)
        h0 = h.index_select(0, idx0)
        slacks0 = slacks.index_select(0, idx0)
        slacks_pi0 = (-torch.einsum("gn,gnm->gm", pi0, h0)).clamp_min(0.0)
        mu_g0 = mu_g.index_select(0, idx0)

        x0 = torch.zeros((idx0.numel(), d_dim), dtype=torch.float64, device=dev)
        psi0, _, _, log_z0, z0, kl_z0 = _eval_dual_tensors(
            x_dual=x0, log_pi=lp0, g=g0, h=h0, alpha=alpha, kappa=cfg.kappa
        )
        b0 = (psi0 - mu_g0).clamp_min(0.0)
        v_free_out[idx0] = b0
        v_upper_out[idx0] = b0

        rec0 = _recover_feasible_primal(
            log_pi=lp0,
            pi=pi0,
            log_z=log_z0,
            z=z0,
            kl_z=kl_z0,
            g=g0,
            h=h0,
            slacks_pi=slacks_pi0,
            alpha=alpha,
            kappa=cfg.kappa,
        )

        # P0.5: Exact Decimal resolution whenever b0 or free-primal gap sits within GAMMA_ROUND_GUARD of gamma.
        free_skip = b0 < float(cfg.gamma) - GAMMA_ROUND_GUARD
        free_uncert_thresh = torch.zeros_like(free_skip)
        v_free_strict_gt_gamma = b0 > float(cfg.gamma) + GAMMA_ROUND_GUARD
        near_free = (~free_skip) & (b0 <= float(cfg.gamma) + GAMMA_ROUND_GUARD)
        if bool(torch.any(near_free)):
            for loc_i in torch.where(near_free)[0].tolist():
                _, _, side = _eval_free_v_decimal(lp0[loc_i], g0[loc_i], cfg.beta, cfg.gamma)
                if side < 0:
                    free_skip[loc_i] = True
                elif side == 0:
                    free_uncert_thresh[loc_i] = True
                else:
                    v_free_strict_gt_gamma[loc_i] = True

        z0_feasible = (rec0["z_lin_viol"] <= 1e-12) & (rec0["z_kl_viol"] <= 1e-12)
        lf_free_v = rec0["L_F"] - mu_g0
        free_act_clear = v_free_strict_gt_gamma & (~free_uncert_thresh) & z0_feasible & (lf_free_v >= float(cfg.gamma) + GAMMA_ROUND_GUARD)
        free_act = free_act_clear.clone()
        near_free_act = v_free_strict_gt_gamma & (~free_uncert_thresh) & z0_feasible & (~free_act_clear) & (lf_free_v >= float(cfg.gamma) - GAMMA_ROUND_GUARD)
        if bool(torch.any(near_free_act)):
            for loc_i in torch.where(near_free_act)[0].tolist():
                _, _, q_side = _eval_free_v_decimal(lp0[loc_i], g0[loc_i], cfg.beta, cfg.gamma, q_row=rec0["q_hat"][loc_i])
                if q_side > 0:
                    free_act[loc_i] = True

        for loc_i, orig_r in enumerate(idx0.tolist()):
            if bool(free_skip[loc_i].item()):
                skip_reasons[orig_r] = "v_free_below_gamma"
            elif bool(free_uncert_thresh[loc_i].item()):
                skip_reasons[orig_r] = "uncertified_threshold"
                activated[orig_r] = False
                certified[orig_r] = False
                uncertified[orig_r] = True
                v_lower_out[orig_r] = 0.0
                v_upper_out[orig_r] = b0[loc_i]
                dual_gap_out[orig_r] = (psi0[loc_i] - rec0["L_F"][loc_i]).clamp_min(0.0)
            elif bool(free_act[loc_i].item()):
                chk0 = _verify_primal_candidate(
                    q_cand=rec0["q_hat"][loc_i], log_pi=lp0[loc_i], g=g0[loc_i], h=h0[loc_i], alpha=alpha, kappa=cfg.kappa
                )
                real_gap = (psi0[loc_i] - chk0["F"]).clamp_min(0.0)
                if float(chk0["primal_viol"].item()) <= 1e-11 and float(real_gap.item()) <= float(cfg.dual_gap_tol):
                    skip_reasons[orig_r] = "activated_free"
                    activated[orig_r] = True
                    q_out[orig_r] = chk0["q_norm"]
                    kl_out[orig_r] = chk0["kl"]
                    v_lower_out[orig_r] = (chk0["F"] - mu_g0[loc_i]).clamp_min(0.0)
                    v_upper_out[orig_r] = b0[loc_i]
                    dual_gap_out[orig_r] = real_gap
                    omega_out[orig_r] = rec0["omega"][loc_i]
                    primal_viol_out[orig_r] = chk0["primal_viol"]
                else:
                    # Fall through to constrained optimization if free primal verification flagged a discrepancy
                    free_act[loc_i] = False

        rem_local = torch.where((~free_skip) & (~free_uncert_thresh) & (~free_act))[0]
        if rem_local.numel() > 0:
            rem_idx = idx0.index_select(0, rem_local)
            g_cnt = int(rem_idx.numel())
            lp_r = lp0.index_select(0, rem_local)
            pi_r = pi0.index_select(0, rem_local)
            g_r = g0.index_select(0, rem_local)
            h_r = h0.index_select(0, rem_local)
            a_r = a.index_select(0, rem_idx)
            c_r = c.index_select(0, rem_idx)
            rbar_r = rbar.index_select(0, rem_idx)
            rexact_r = rexact.index_select(0, rem_idx)
            slacks_r = slacks0.index_select(0, rem_local)
            slacks_pi_r = slacks_pi0.index_select(0, rem_local)
            mu_g_r = mu_g0.index_select(0, rem_local)
            b_r = b0.index_select(0, rem_local)

            bounds_den = torch.cat(
                [slacks_r, torch.full((g_cnt, 1), float(cfg.kappa), dtype=torch.float64, device=dev)],
                dim=-1,
            )
            ub_r = b_r.unsqueeze(-1) / bounds_den.clamp_min(1e-30)

            x_r = torch.zeros((g_cnt, d_dim), dtype=torch.float64, device=dev)
            best_U = psi0.index_select(0, rem_local).clone()
            best_L = rec0["L_F"].index_select(0, rem_local).clone()
            best_q = rec0["q_hat"].index_select(0, rem_local).clone()
            best_kl = rec0["kl_hat"].index_select(0, rem_local).clone()
            best_om = rec0["omega"].index_select(0, rem_local).clone()
            best_viol = rec0["primal_viol"].index_select(0, rem_local).clone()
            best_dual = x_r.clone()
            damp = torch.full((g_cnt,), 1e-8, dtype=torch.float64, device=dev)
            done = torch.zeros((g_cnt,), dtype=torch.bool, device=dev)
            act_r = torch.zeros((g_cnt,), dtype=torch.bool, device=dev)
            iters_r = torch.zeros((g_cnt,), dtype=torch.long, device=dev)
            reasons_r = ["uncertified_gap" for _ in range(g_cnt)]
            eye_d = torch.eye(d_dim, dtype=torch.float64, device=dev).unsqueeze(0)

            for it in range(int(cfg.max_dual_iters)):
                alive_mask = ~done
                if not bool(torch.any(alive_mask)):
                    break
                a_idx = torch.where(alive_mask)[0]
                x_a = x_r.index_select(0, a_idx)
                lp_a = lp_r.index_select(0, a_idx)
                pi_a = pi_r.index_select(0, a_idx)
                g_a = g_r.index_select(0, a_idx)
                h_a = h_r.index_select(0, a_idx)
                slacks_pi_a = slacks_pi_r.index_select(0, a_idx)
                ub_a = ub_r.index_select(0, a_idx)
                mu_g_a = mu_g_r.index_select(0, a_idx)
                damp_a = damp.index_select(0, a_idx)

                psi_a, grad_a, H_a, log_z_a, z_a, kl_z_a = _eval_dual_tensors(
                    x_dual=x_a, log_pi=lp_a, g=g_a, h=h_a, alpha=alpha, kappa=cfg.kappa
                )
                rec_a = _recover_feasible_primal(
                    log_pi=lp_a,
                    pi=pi_a,
                    log_z=log_z_a,
                    z=z_a,
                    kl_z=kl_z_a,
                    g=g_a,
                    h=h_a,
                    slacks_pi=slacks_pi_a,
                    alpha=alpha,
                    kappa=cfg.kappa,
                )

                improved_U = psi_a < best_U[a_idx]
                if bool(torch.any(improved_U)):
                    ui = a_idx[improved_U]
                    best_U[ui] = psi_a[improved_U]
                    best_dual[ui] = x_a[improved_U]
                improved_L = rec_a["L_F"] > best_L[a_idx]
                if bool(torch.any(improved_L)):
                    li = a_idx[improved_L]
                    best_L[li] = rec_a["L_F"][improved_L]
                    best_q[li] = rec_a["q_hat"][improved_L]
                    best_kl[li] = rec_a["kl_hat"][improved_L]
                    best_om[li] = rec_a["omega"][improved_L]
                    best_viol[li] = rec_a["primal_viol"][improved_L]

                iters_r[a_idx] = it + 1
                v_up_a = best_U[a_idx] - mu_g_a
                v_lo_a = best_L[a_idx] - mu_g_a
                gap_a = (best_U[a_idx] - best_L[a_idx]).clamp_min(0.0)

                cert_skip_a = v_up_a < float(cfg.gamma) - GAMMA_ROUND_GUARD
                cert_act_a = (~cert_skip_a) & (v_lo_a >= float(cfg.gamma) + GAMMA_ROUND_GUARD) & (gap_a <= float(cfg.dual_gap_tol))
                newly_done = cert_skip_a | cert_act_a
                if bool(torch.any(newly_done)):
                    for loc_j in torch.where(newly_done)[0].tolist():
                        rj = int(a_idx[loc_j].item())
                        done[rj] = True
                        if bool(cert_skip_a[loc_j].item()):
                            act_r[rj] = False
                            reasons_r[rj] = "v_upper_below_gamma"
                        else:
                            act_r[rj] = True
                            reasons_r[rj] = "activated"

                step_sub = torch.where(~newly_done)[0]
                if step_sub.numel() == 0:
                    break

                s_idx = a_idx[step_sub]
                x_s = x_a[step_sub]
                grad_s = grad_a[step_sub]
                H_s = H_a[step_sub]
                psi_s = psi_a[step_sub]
                ub_s = ub_a[step_sub]
                lp_s = lp_a[step_sub]
                g_s = g_a[step_sub]
                h_s = h_a[step_sub]
                damp_s = damp_a[step_sub]

                # Active-set projected damped Newton step on [0, ub]
                at_lo = (x_s <= 1e-13) & (grad_s > 0.0)
                at_hi = (x_s >= ub_s - 1e-13) & (grad_s < 0.0)
                free_m = ~(at_lo | at_hi)
                mat_mask = free_m.unsqueeze(-1) & free_m.unsqueeze(-2)
                diag_vals = torch.where(free_m, damp_s.unsqueeze(-1), torch.ones_like(x_s))
                H_eff = torch.where(mat_mask, H_s, torch.zeros_like(H_s)) + eye_d * diag_vals.unsqueeze(-1)
                rhs = torch.where(free_m, -grad_s, torch.zeros_like(grad_s))

                try:
                    delta_s = torch.linalg.solve(H_eff, rhs.unsqueeze(-1)).squeeze(-1)
                except RuntimeError:
                    H_eff = H_eff + eye_d * 1e-3
                    delta_s = torch.linalg.solve(H_eff, rhs.unsqueeze(-1)).squeeze(-1)

                # Projected Armijo backtracking; non-decreasing rows get a §6.2 PGD step.
                row_accepted = torch.zeros((s_idx.numel(),), dtype=torch.bool, device=dev)
                x_next = x_s.clone()
                for ls_alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                    rem_ls = ~row_accepted
                    if not bool(torch.any(rem_ls)):
                        break
                    x_try = (x_s[rem_ls] + ls_alpha * delta_s[rem_ls]).clamp_min(0.0).minimum(ub_s[rem_ls])
                    dx = x_try - x_s[rem_ls]
                    psi_try, _, _, _, _, _ = _eval_dual_tensors(
                        x_dual=x_try,
                        log_pi=lp_s[rem_ls],
                        g=g_s[rem_ls],
                        h=h_s[rem_ls],
                        alpha=alpha,
                        kappa=cfg.kappa,
                    )
                    slope = (grad_s[rem_ls] * dx).sum(dim=-1)
                    ok = (slope < 0.0) & (psi_try <= psi_s[rem_ls] + 1e-4 * slope + 1e-14 * psi_s[rem_ls].abs().clamp_min(1.0))
                    if bool(torch.any(ok)):
                        rem_pos = torch.where(rem_ls)[0][ok]
                        x_next[rem_pos] = x_try[ok]
                        row_accepted[rem_pos] = True

                # PGD fallback step for any row whose Newton step was rejected
                pgd_sub = torch.where(~row_accepted)[0]
                if pgd_sub.numel() > 0:
                    damp[s_idx[pgd_sub]] = (damp_s[pgd_sub] * 10.0).clamp(max=1e4)
                    t_pgd = 1.0
                    pgd_done = torch.zeros((pgd_sub.numel(),), dtype=torch.bool, device=dev)
                    for _ in range(30):
                        rem_p = ~pgd_done
                        if not bool(torch.any(rem_p)):
                            break
                        psub = pgd_sub[rem_p]
                        x_try = (x_s[psub] - t_pgd * grad_s[psub]).clamp_min(0.0).minimum(ub_s[psub])
                        dx = x_try - x_s[psub]
                        dx_sq = (dx * dx).sum(dim=-1)
                        psi_try, _, _, _, _, _ = _eval_dual_tensors(
                            x_dual=x_try,
                            log_pi=lp_s[psub],
                            g=g_s[psub],
                            h=h_s[psub],
                            alpha=alpha,
                            kappa=cfg.kappa,
                        )
                        rhs_p = psi_s[psub] + (grad_s[psub] * dx).sum(dim=-1) + 0.5 * dx_sq / t_pgd
                        ok_p = psi_try <= rhs_p + 1e-14 * psi_s[psub].abs().clamp_min(1.0)
                        if bool(torch.any(ok_p)):
                            hit_pos = psub[ok_p]
                            x_next[hit_pos] = x_try[ok_p]
                            pgd_done[torch.where(rem_p)[0][ok_p]] = True
                        t_pgd *= 0.5
                damp[s_idx[row_accepted]] = (damp_s[row_accepted] * 0.5).clamp(min=1e-12)
                x_r[s_idx] = x_next

            # Final evaluation at end of Newton loop for remaining rows
            still_mask = ~done
            if bool(torch.any(still_mask)):
                st_idx = torch.where(still_mask)[0]
                psi_f, _, _, log_z_f, z_f, kl_z_f = _eval_dual_tensors(
                    x_dual=x_r[st_idx],
                    log_pi=lp_r[st_idx],
                    g=g_r[st_idx],
                    h=h_r[st_idx],
                    alpha=alpha,
                    kappa=cfg.kappa,
                )
                rec_f = _recover_feasible_primal(
                    log_pi=lp_r[st_idx],
                    pi=pi_r[st_idx],
                    log_z=log_z_f,
                    z=z_f,
                    kl_z=kl_z_f,
                    g=g_r[st_idx],
                    h=h_r[st_idx],
                    slacks_pi=slacks_pi_r[st_idx],
                    alpha=alpha,
                    kappa=cfg.kappa,
                )
                imp_u = psi_f < best_U[st_idx]
                if bool(torch.any(imp_u)):
                    ui = st_idx[imp_u]
                    best_U[ui] = psi_f[imp_u]
                    best_dual[ui] = x_r[st_idx][imp_u]
                imp_l = rec_f["L_F"] > best_L[st_idx]
                if bool(torch.any(imp_l)):
                    li = st_idx[imp_l]
                    best_L[li] = rec_f["L_F"][imp_l]
                    best_q[li] = rec_f["q_hat"][imp_l]
                    best_kl[li] = rec_f["kl_hat"][imp_l]
                    best_om[li] = rec_f["omega"][imp_l]
                    best_viol[li] = rec_f["primal_viol"][imp_l]

                for loc_j, rj in enumerate(st_idx.tolist()):
                    mu_gv = float(mu_g_r[rj].item())
                    v_up = float(best_U[rj].item()) - mu_gv
                    v_lo = float(best_L[rj].item()) - mu_gv
                    gap_v = max(0.0, float(best_U[rj].item() - best_L[rj].item()))
                    if v_up < cfg.gamma - GAMMA_ROUND_GUARD:
                        done[rj] = True
                        act_r[rj] = False
                        reasons_r[rj] = "v_upper_below_gamma"
                    elif v_lo >= cfg.gamma + GAMMA_ROUND_GUARD and gap_v <= cfg.dual_gap_tol:
                        done[rj] = True
                        act_r[rj] = True
                        reasons_r[rj] = "activated"

            # Per-row L-BFGS-B + §6.2 PGD fallback for any remaining uncertified rows
            uncert_locs = torch.where(~done)[0].tolist()
            for rj in uncert_locs:
                mu_gv = float(mu_g_r[rj].item())
                if use_scipy_fallback:
                    fb = _solve_row_lbfgsb_fallback(
                        lp=lp_r[rj],
                        pi=pi_r[rj],
                        g=g_r[rj],
                        h=h_r[rj],
                        slacks_pi=slacks_pi_r[rj],
                        ub=ub_r[rj],
                        x_init=best_dual[rj],
                        mu_g_val=mu_gv,
                        alpha=alpha,
                        config=cfg,
                    )
                    iters_r[rj] += int(fb["iters"])
                    if fb["U"] < float(best_U[rj].item()):
                        best_U[rj] = fb["U"]
                        best_dual[rj] = fb["dual"]
                    if fb["L"] > float(best_L[rj].item()):
                        best_L[rj] = fb["L"]
                        best_q[rj] = fb["q_hat"]
                        best_kl[rj] = fb["kl_hat"]
                        best_om[rj] = fb["omega"]
                        best_viol[rj] = fb["primal_viol"]

                v_up = float(best_U[rj].item()) - mu_gv
                v_lo = float(best_L[rj].item()) - mu_gv
                gap_v = max(0.0, float(best_U[rj].item() - best_L[rj].item()))
                if v_up < cfg.gamma - GAMMA_ROUND_GUARD:
                    done[rj] = True
                    act_r[rj] = False
                    reasons_r[rj] = "v_upper_below_gamma"
                    continue
                if v_lo >= cfg.gamma + GAMMA_ROUND_GUARD and gap_v <= cfg.dual_gap_tol:
                    done[rj] = True
                    act_r[rj] = True
                    reasons_r[rj] = "activated"
                    continue

                if int(cfg.pgd_fallback_iters) > 0:
                    pgd_res = solve_rcd_v2_dual_pgd_reference(
                        log_pi=lp_r[rj],
                        g=g_r[rj],
                        a=a_r[rj],
                        c=c_r[rj],
                        rbar=rbar_r[rj],
                        rexact=rexact_r[rj],
                        config=cfg,
                        x_init=best_dual[rj],
                        max_iters=int(cfg.pgd_fallback_iters),
                    )
                    iters_r[rj] += int(pgd_res["iters"])
                    u_pgd = pgd_res["V_upper"] + mu_gv
                    l_pgd = float(pgd_res.get("best_L", pgd_res["V_lower"] + mu_gv))
                    if u_pgd < float(best_U[rj].item()):
                        best_U[rj] = u_pgd
                        best_dual[rj] = pgd_res["duals"]
                    if l_pgd > float(best_L[rj].item()):
                        best_L[rj] = l_pgd
                        best_q[rj] = pgd_res["best_feasible_q"]
                        best_kl[rj] = float(pgd_res["best_feasible_kl"])
                        best_om[rj] = float(pgd_res["best_feasible_omega"])
                        best_viol[rj] = float(pgd_res["best_feasible_viol"])

                v_up = float(best_U[rj].item()) - mu_gv
                v_lo = float(best_L[rj].item()) - mu_gv
                gap_v = max(0.0, float(best_U[rj].item() - best_L[rj].item()))
                if v_up < cfg.gamma - GAMMA_ROUND_GUARD:
                    done[rj] = True
                    act_r[rj] = False
                    reasons_r[rj] = "v_upper_below_gamma"
                elif v_lo >= cfg.gamma + GAMMA_ROUND_GUARD and gap_v <= cfg.dual_gap_tol:
                    done[rj] = True
                    act_r[rj] = True
                    reasons_r[rj] = "activated"
                elif abs(v_up - cfg.gamma) <= GAMMA_ROUND_GUARD and (best_dual[rj].abs().max().item() <= 1e-15):
                    _, _, side_u = _eval_free_v_decimal(lp_r[rj], g_r[rj], cfg.beta, cfg.gamma)
                    if side_u < 0:
                        done[rj] = True
                        act_r[rj] = False
                        reasons_r[rj] = "v_free_below_gamma"
                    else:
                        reasons_r[rj] = "uncertified_threshold"
                elif v_lo < cfg.gamma + GAMMA_ROUND_GUARD and v_up >= cfg.gamma - GAMMA_ROUND_GUARD:
                    reasons_r[rj] = "uncertified_threshold"
                else:
                    reasons_r[rj] = "uncertified_gap"

            # Write back results (fail closed on uncertified rows AND verify primal consistency on activation)
            for loc_j, orig_r in enumerate(rem_idx.tolist()):
                v_lower_out[orig_r] = best_L[loc_j] - mu_g_r[loc_j]
                v_upper_out[orig_r] = best_U[loc_j] - mu_g_r[loc_j]
                dual_gap_out[orig_r] = (best_U[loc_j] - best_L[loc_j]).clamp_min(0.0)
                dual_iters_out[orig_r] = iters_r[loc_j]
                duals_out[orig_r] = best_dual[loc_j]
                skip_reasons[orig_r] = reasons_r[loc_j]
                if bool(done[loc_j].item()) and bool(act_r[loc_j].item()):
                    chk = _verify_primal_candidate(
                        q_cand=best_q[loc_j],
                        log_pi=lp_r[loc_j],
                        g=g_r[loc_j],
                        h=h_r[loc_j],
                        alpha=alpha,
                        kappa=cfg.kappa,
                    )
                    v_chk = float(chk["F"].item()) - float(mu_g_r[loc_j].item())
                    gap_chk = max(0.0, float(best_U[loc_j].item() - float(chk["F"].item())))
                    viol_chk = float(chk["primal_viol"].item())
                    if viol_chk <= 1e-11 and gap_chk <= float(cfg.dual_gap_tol):
                        v_ok = v_chk >= cfg.gamma + GAMMA_ROUND_GUARD
                        if (not v_ok) and v_chk >= cfg.gamma - GAMMA_ROUND_GUARD:
                            _, _, q_side = _eval_free_v_decimal(
                                lp_r[loc_j], g_r[loc_j], cfg.beta, cfg.gamma, q_row=chk["q_norm"]
                            )
                            v_ok = q_side > 0
                        if v_ok:
                            activated[orig_r] = True
                            certified[orig_r] = True
                            uncertified[orig_r] = False
                            q_out[orig_r] = chk["q_norm"]
                            kl_out[orig_r] = chk["kl"]
                            v_lower_out[orig_r] = chk["F"] - mu_g_r[loc_j]
                            dual_gap_out[orig_r] = torch.tensor(gap_chk, dtype=torch.float64, device=dev)
                            omega_out[orig_r] = best_om[loc_j]
                            primal_viol_out[orig_r] = chk["primal_viol"]
                        else:
                            activated[orig_r] = False
                            certified[orig_r] = False
                            uncertified[orig_r] = True
                            skip_reasons[orig_r] = "uncertified_threshold"
                    else:
                        activated[orig_r] = False
                        certified[orig_r] = False
                        uncertified[orig_r] = True
                        primal_viol_out[orig_r] = torch.tensor(viol_chk, dtype=torch.float64, device=dev)
                        dual_gap_out[orig_r] = torch.tensor(gap_chk, dtype=torch.float64, device=dev)
                        skip_reasons[orig_r] = "uncertified_primal_mismatch"
                elif bool(done[loc_j].item()):
                    activated[orig_r] = False
                    certified[orig_r] = True
                    uncertified[orig_r] = False
                else:
                    activated[orig_r] = False
                    certified[orig_r] = False
                    uncertified[orig_r] = True

    sl_a_q = (q_out * a).sum(dim=-1) - (1.0 - float(cfg.eps_a)) * mu_a
    sl_c_q = (q_out * c).sum(dim=-1) - (ref_means["mu_c"] - float(cfg.eps_c))
    sl_rb_q = (ref_means["mu_rbar"] + float(cfg.eps_r)) - (q_out * rbar).sum(dim=-1)
    sl_re_q = (ref_means["mu_rexact"] + float(cfg.eps_r)) - (q_out * rexact).sum(dim=-1)
    sl_kl_q = float(cfg.kappa) - kl_out
    slacks_q_5 = torch.stack([sl_a_q, sl_c_q, sl_rb_q, sl_re_q, sl_kl_q], dim=-1)
    if cfg.enforce_exposure_constraints and d_dim >= 5:
        duals_5 = duals_out[:, :5]
    else:
        z_col = torch.zeros((bsz,), dtype=torch.float64, device=dev)
        duals_5 = torch.stack([duals_out[:, 0], duals_out[:, 1], z_col, z_col, duals_out[:, -1]], dim=-1)

    return {
        "q": q_out,
        "h": h,
        "slacks": slacks,
        "slacks_q_5": slacks_q_5,
        "w_g": w_g,
        "activated": activated,
        "certified": certified,
        "uncertified": uncertified,
        "skip_reasons": skip_reasons,
        "V_free": v_free_out,
        "V_lower": v_lower_out,
        "V_upper": v_upper_out,
        "dual_gap": dual_gap_out,
        "kl_vs_p": kl_out,
        "omega": omega_out,
        "primal_viol": primal_viol_out,
        "dual_iters": dual_iters_out,
        "duals": duals_out,
        "duals_5": duals_5,
        "mu_a": mu_a,
        "mu_g": mu_g,
        "mu_c": ref_means["mu_c"],
        "mu_rbar": ref_means["mu_rbar"],
        "mu_rexact": ref_means["mu_rexact"],
    }


def _batch_full_subset_rexact_afull(
    r_rows: torch.Tensor,    # [G, M]
    e_rows: torch.Tensor,    # [G, M]
    a_rows: torch.Tensor,    # [G, M]
    ell_rows: torch.Tensor,  # [G, M]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact R(S) and A_full(S) when all M masked positions are picked."""
    bsz, n_m = r_rows.shape
    dev = r_rows.device
    f_rows = (1.0 - e_rows - ell_rows).clamp(0.0, 1.0)
    surv_e = torch.ones((bsz,), dtype=torch.float64, device=dev)
    surv_f = torch.ones((bsz,), dtype=torch.float64, device=dev)
    rexact = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    afull = torch.zeros((bsz,), dtype=torch.float64, device=dev)
    for j in range(n_m):
        rexact = rexact + r_rows[:, j] * surv_e
        afull = afull + a_rows[:, j] * surv_f
        surv_e = surv_e * (1.0 - e_rows[:, j]).clamp(0.0, 1.0)
        surv_f = surv_f * f_rows[:, j]
    return rexact, afull


@torch.no_grad()
def select_rcd_v2_positions_batch(
    *,
    max_prob: torch.Tensor,
    sample_probs: torch.Tensor,
    gen_tokens: torch.Tensor,
    gen_mask: torch.Tensor,
    role_table: RoleLookupTable,
    k_per_row: int | Sequence[int] | torch.Tensor,
    step_idx: int,
    total_steps: int,
    used_intervention: torch.Tensor | Sequence[bool] | None = None,
    config: RCDv2Config | None = None,
    boundary_pos_override: torch.Tensor | Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    return_distributions: bool = False,
) -> dict[str, Any]:
    """Unified batched RCD v2 selector sharing the exact decision rule across replay, fork, and rollout."""
    t0 = time.perf_counter()
    cfg = config if config is not None else RCDv2Config()
    dev = gen_tokens.device
    bsz, _ = gen_tokens.shape
    mask_b = gen_mask.bool()

    if isinstance(k_per_row, int):
        k_vec = torch.full((bsz,), int(k_per_row), dtype=torch.long, device=dev)
    elif isinstance(k_per_row, torch.Tensor):
        k_vec = k_per_row.to(device=dev, dtype=torch.long)
    else:
        k_vec = torch.tensor([int(v) for v in k_per_row], dtype=torch.long, device=dev)

    if used_intervention is None:
        used_prev = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    elif isinstance(used_intervention, torch.Tensor):
        used_prev = used_intervention.to(device=dev, dtype=torch.bool)
    else:
        used_prev = torch.tensor([bool(v) for v in used_intervention], dtype=torch.bool, device=dev)

    sig = compute_rcd_v2_signals(sample_probs, role_table, gen_mask=mask_b)
    exp = compute_rcd_exposure(
        gen_tokens,
        mask_b,
        sig["e"],
        sig["ell"],
        role_table,
        boundary_pos_override=boundary_pos_override,
    )

    n_m_vec = mask_b.sum(dim=1)
    k_eff_vec = torch.minimum(k_vec.clamp_min(0), n_m_vec)
    b_pos = exp["boundary_pos"]
    seq_len = gen_tokens.shape[1]
    pos_grid = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)
    before_b_full = pos_grid < b_pos.unsqueeze(1)

    score_full = compute_score_from_signals(sig, before_b_full, score_mode=cfg.score_mode)
    e_full = sig["e"].double()
    ell_full = sig["ell"].double()
    m_full = max_prob.double()
    r_full = exp["r"].double()

    in_window = cfg.is_in_window(step_idx, total_steps)
    can_intervene_all = (~used_prev) if (in_window and bool(cfg.intervention_enable)) else torch.zeros_like(used_prev)

    selected_mask = torch.zeros_like(mask_b, dtype=torch.bool)
    selected_idx_list: list[torch.Tensor] = [torch.empty((0,), dtype=torch.long, device=dev) for _ in range(bsz)]

    float_keys = (
        "mu_a", "q_a", "mu_a_full", "q_a_full", "mu_g", "q_g", "delta_g", "mu_c", "q_c",
        "mu_rbar", "exp_rbar", "mu_rexact", "exp_rexact",
        "V_free", "V_lower", "V_upper", "dual_gap",
        "kl_vs_p", "tv_vs_p", "kl_vs_cp", "tv_cert_bound",
        "omega", "primal_viol", "pos0_prob", "pos1_prob", "w_g",
    )
    stat_tensors: dict[str, torch.Tensor] = {k: torch.zeros((bsz,), dtype=torch.float64, device=dev) for k in float_keys}
    stat_tensors["omega"].fill_(1.0)
    stat_tensors["activated"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["eligible"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["certified"] = torch.ones((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["uncertified"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["used_mixing"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["dual_iters"] = torch.zeros((bsz,), dtype=torch.long, device=dev)
    stat_tensors["lead_slot"] = torch.full((bsz,), -1, dtype=torch.long, device=dev)
    stat_tensors["used_prev"] = used_prev.clone()
    duals_5_all = torch.zeros((bsz, 5), dtype=torch.float64, device=dev)
    slacks_q_5_all = torch.zeros((bsz, 5), dtype=torch.float64, device=dev)

    skip_reasons: list[str] = ["trivial_k" for _ in range(bsz)]
    row_details: list[dict[str, Any] | None] | None = ([None for _ in range(bsz)] if return_distributions else None)

    groups: dict[tuple[int, int], list[int]] = {}
    for r in range(bsz):
        groups.setdefault((int(n_m_vec[r].item()), int(k_eff_vec[r].item())), []).append(r)

    for (n_m, k_eff), rows in groups.items():
        r_idx = torch.tensor(rows, dtype=torch.long, device=dev)
        g_bsz = len(rows)

        if k_eff <= 0 or n_m <= 0:
            for orig_r in rows:
                if not cfg.intervention_enable:
                    skip_reasons[orig_r] = "intervention_disabled"
                elif bool(used_prev[orig_r].item()):
                    skip_reasons[orig_r] = "already_intervened"
                elif not in_window:
                    skip_reasons[orig_r] = "outside_window"
                else:
                    skip_reasons[orig_r] = "trivial_k"
            continue

        sub_mask = mask_b.index_select(0, r_idx)
        mask_pos = torch.where(sub_mask)[1].view(g_bsz, n_m)
        m_g = m_full.index_select(0, r_idx).gather(1, mask_pos)
        r_g = r_full.index_select(0, r_idx).gather(1, mask_pos)
        e_g = e_full.index_select(0, r_idx).gather(1, mask_pos)
        ell_g = ell_full.index_select(0, r_idx).gather(1, mask_pos)
        s_g = score_full.index_select(0, r_idx).gather(1, mask_pos)
        b_g = b_pos.index_select(0, r_idx)
        a_g = torch.where(mask_pos < b_g.unsqueeze(1), ell_g, torch.zeros_like(ell_g))

        if k_eff >= n_m:
            picked = torch.arange(n_m, dtype=torch.long, device=dev).unsqueeze(0).expand(g_bsz, n_m)
            abs_sel = mask_pos.gather(1, picked)
            selected_mask[r_idx.unsqueeze(1), abs_sel] = True
            for local_i, orig_r in enumerate(rows):
                selected_idx_list[orig_r] = abs_sel[local_i]
                if not cfg.intervention_enable:
                    skip_reasons[orig_r] = "intervention_disabled"
                elif bool(used_prev[orig_r].item()):
                    skip_reasons[orig_r] = "already_intervened"
                elif not in_window:
                    skip_reasons[orig_r] = "outside_window"
                else:
                    skip_reasons[orig_r] = "trivial_k"

            a_val = a_g[:, 0]
            g_val = s_g[:, 0]
            c_val = m_g.sum(dim=1)
            rbar_val = r_g.sum(dim=1)
            rexact_val, afull_val = _batch_full_subset_rexact_afull(r_g, e_g, a_g, ell_g)
            p0 = (mask_pos[:, 0] == 0).double()
            p1 = (mask_pos[:, 0] == 1).double()

            stat_tensors["lead_slot"][r_idx] = abs_sel[:, 0]
            stat_tensors["mu_a"][r_idx] = a_val
            stat_tensors["q_a"][r_idx] = a_val
            stat_tensors["mu_a_full"][r_idx] = afull_val
            stat_tensors["q_a_full"][r_idx] = afull_val
            stat_tensors["mu_g"][r_idx] = g_val
            stat_tensors["q_g"][r_idx] = g_val
            stat_tensors["mu_c"][r_idx] = c_val
            stat_tensors["q_c"][r_idx] = c_val
            stat_tensors["mu_rbar"][r_idx] = rbar_val
            stat_tensors["exp_rbar"][r_idx] = rbar_val
            stat_tensors["mu_rexact"][r_idx] = rexact_val
            stat_tensors["exp_rexact"][r_idx] = rexact_val
            stat_tensors["pos0_prob"][r_idx] = p0
            stat_tensors["pos1_prob"][r_idx] = p1
            if row_details is not None:
                for local_i, orig_r in enumerate(rows):
                    row_details[orig_r] = {
                        "n_m": n_m,
                        "k_eff": k_eff,
                        "lead_mask_pos": mask_pos[local_i, :1].detach().clone(),
                        "pi": torch.ones((1,), dtype=torch.float64, device=dev),
                        "q": torch.ones((1,), dtype=torch.float64, device=dev),
                        "activated": False,
                        "certified": True,
                        "uncertified": False,
                        "skip_reason": skip_reasons[orig_r],
                    }
            continue

        # 1 <= k_eff < n_m: Exact DP + conditional lead optimization
        dp = compute_rcd_v2_lead_dp(
            m_rows=m_g,
            r_rows=r_g,
            e_rows=e_g,
            ell_rows=ell_g,
            a_rows=a_g,
            score_rows=s_g,
            k_eff=k_eff,
            tau=float(cfg.tau),
            lam=float(cfg.lam),
            tau_ref=float(cfg.tau_ref),
        )
        can_g = can_intervene_all.index_select(0, r_idx)
        stat_tensors["eligible"][r_idx] = can_g

        dual_res = solve_rcd_v2_dual_batch(
            log_pi=dp["log_pi"],
            pi=dp["pi"],
            g=dp["g_lead"],
            a=dp["a_lead"],
            c=dp["c_lead"],
            rbar=dp["rbar_lead"],
            rexact=dp["rexact_lead"],
            solve_mask=can_g,
            config=cfg,
        )
        q_lead = dual_res["q"]
        pi_lead = dp["pi"]
        n_lead = pi_lead.shape[1]

        for local_i, orig_r in enumerate(rows):
            if bool(can_g[local_i].item()):
                skip_reasons[orig_r] = dual_res["skip_reasons"][local_i]
            elif not cfg.intervention_enable:
                skip_reasons[orig_r] = "intervention_disabled"
            elif bool(used_prev[orig_r].item()):
                skip_reasons[orig_r] = "already_intervened"
            else:
                skip_reasons[orig_r] = "outside_window"

        # Coupled lead + exact conditional suffix sampling (matches v1 RNG layout when inactive)
        u_lead = torch.rand((g_bsz,), device=dev, dtype=torch.float64, generator=generator)
        cdf_lead = q_lead.cumsum(dim=-1)
        lead_idx = (cdf_lead <= u_lead.unsqueeze(-1)).sum(dim=-1).clamp(0, n_lead - 1)

        if k_eff > 1:
            u_seq = torch.rand((g_bsz, n_m), device=dev, dtype=torch.float64, generator=generator)
            b_rem = torch.full((g_bsz,), k_eff - 1, dtype=torch.long, device=dev)
            slot_cursor = torch.ones((g_bsz,), dtype=torch.long, device=dev)
            picked_buf = torch.empty((g_bsz, k_eff + 1), dtype=torch.long, device=dev)
            picked_buf[:, 0] = lead_idx
            batch_arange = torch.arange(g_bsz, device=dev, dtype=torch.long)
            E = dp["E"]
            u_g = dp["u_rows"]

            for j in range(1, n_m):
                active_j = (j > lead_idx) & (b_rem > 0)
                b_safe = b_rem.clamp(1, k_eff)
                e_take = E[batch_arange, j + 1, b_safe - 1]
                e_cur = E[batch_arange, j, b_safe]
                p_take = torch.exp((u_g[:, j] + e_take - e_cur).clamp(max=0.0))
                force_take = b_rem >= (n_m - j)
                take = active_j & ((u_seq[:, j] < p_take) | force_take)

                write_col = torch.where(take, slot_cursor.clamp(0, k_eff - 1), k_eff)
                picked_buf[batch_arange, write_col] = j
                take_i = take.long()
                slot_cursor = slot_cursor + take_i
                b_rem = b_rem - take_i
            picked = picked_buf[:, :k_eff]
        else:
            picked = lead_idx.unsqueeze(1)

        abs_sel = mask_pos.gather(1, picked)
        selected_mask[r_idx.unsqueeze(1), abs_sel] = True
        for local_i, orig_r in enumerate(rows):
            selected_idx_list[orig_r] = abs_sel[local_i]

        q_a = (q_lead * dp["a_lead"]).sum(dim=-1)
        q_a_full = (q_lead * dp["a_full_lead"]).sum(dim=-1)
        q_g = (q_lead * dp["g_lead"]).sum(dim=-1)
        q_c = (q_lead * dp["c_lead"]).sum(dim=-1)
        exp_rbar = (q_lead * dp["rbar_lead"]).sum(dim=-1)
        exp_rexact = (q_lead * dp["rexact_lead"]).sum(dim=-1)
        delta_g = ((q_lead - pi_lead) * dp["g_lead"]).sum(dim=-1)
        tv_vs_p = 0.5 * (q_lead - pi_lead).abs().sum(dim=-1)

        inv_tau_diff = 1.0 / float(cfg.tau) - 1.0 / float(cfg.tau_ref)
        kl_vs_cp = (
            dual_res["kl_vs_p"]
            + inv_tau_diff * q_c
            - float(cfg.lam) * exp_rbar
            - (dp["logZ_p"] - dp["logZ_cp"])
        ).clamp_min(0.0)
        tv_cert_bound = torch.sqrt((0.5 * float(cfg.beta) * dual_res["dual_gap"]).clamp_min(0.0))

        pos0_prob = torch.where(mask_pos[:, 0] == 0, q_lead[:, 0], torch.zeros_like(q_a))
        if n_lead >= 2:
            pos1_prob = torch.where(
                mask_pos[:, 0] == 1,
                q_lead[:, 0],
                torch.where(mask_pos[:, 1] == 1, q_lead[:, 1], torch.zeros_like(q_a)),
            )
        else:
            pos1_prob = torch.where(mask_pos[:, 0] == 1, q_lead[:, 0], torch.zeros_like(q_a))

        stat_tensors["mu_a"][r_idx] = dual_res["mu_a"]
        stat_tensors["q_a"][r_idx] = q_a
        stat_tensors["mu_a_full"][r_idx] = (pi_lead * dp["a_full_lead"]).sum(dim=-1)
        stat_tensors["q_a_full"][r_idx] = q_a_full
        stat_tensors["mu_g"][r_idx] = dual_res["mu_g"]
        stat_tensors["q_g"][r_idx] = q_g
        stat_tensors["delta_g"][r_idx] = delta_g
        stat_tensors["mu_c"][r_idx] = dual_res["mu_c"]
        stat_tensors["q_c"][r_idx] = q_c
        stat_tensors["mu_rbar"][r_idx] = dual_res["mu_rbar"]
        stat_tensors["exp_rbar"][r_idx] = exp_rbar
        stat_tensors["mu_rexact"][r_idx] = dual_res["mu_rexact"]
        stat_tensors["exp_rexact"][r_idx] = exp_rexact
        stat_tensors["V_free"][r_idx] = dual_res["V_free"]
        stat_tensors["V_lower"][r_idx] = dual_res["V_lower"]
        stat_tensors["V_upper"][r_idx] = dual_res["V_upper"]
        stat_tensors["dual_gap"][r_idx] = dual_res["dual_gap"]
        stat_tensors["kl_vs_p"][r_idx] = dual_res["kl_vs_p"]
        stat_tensors["tv_vs_p"][r_idx] = tv_vs_p
        stat_tensors["kl_vs_cp"][r_idx] = kl_vs_cp
        stat_tensors["tv_cert_bound"][r_idx] = tv_cert_bound
        stat_tensors["omega"][r_idx] = dual_res["omega"]
        stat_tensors["primal_viol"][r_idx] = dual_res["primal_viol"]
        stat_tensors["pos0_prob"][r_idx] = pos0_prob
        stat_tensors["pos1_prob"][r_idx] = pos1_prob
        stat_tensors["activated"][r_idx] = dual_res["activated"]
        stat_tensors["certified"][r_idx] = dual_res["certified"]
        stat_tensors["uncertified"][r_idx] = dual_res["uncertified"]
        stat_tensors["lead_slot"][r_idx] = abs_sel[:, 0]
        stat_tensors["w_g"][r_idx] = dual_res["w_g"]
        duals_5_all[r_idx] = dual_res["duals_5"]
        slacks_q_5_all[r_idx] = dual_res["slacks_q_5"]
        stat_tensors["used_mixing"][r_idx] = dual_res["activated"] & (dual_res["omega"] < 1.0 - 1e-12)
        stat_tensors["dual_iters"][r_idx] = dual_res["dual_iters"]

        if row_details is not None:
            for local_i, orig_r in enumerate(rows):
                row_details[orig_r] = {
                    "n_m": n_m,
                    "k_eff": k_eff,
                    "lead_mask_pos": mask_pos[local_i, :n_lead].detach().clone(),
                    "mask_pos": mask_pos[local_i].detach().clone(),
                    "pi": pi_lead[local_i].detach().clone(),
                    "log_pi": dp["log_pi"][local_i].detach().clone(),
                    "q": q_lead[local_i].detach().clone(),
                    "g": dp["g_lead"][local_i].detach().clone(),
                    "a": dp["a_lead"][local_i].detach().clone(),
                    "a_full": dp["a_full_lead"][local_i].detach().clone(),
                    "c": dp["c_lead"][local_i].detach().clone(),
                    "rbar": dp["rbar_lead"][local_i].detach().clone(),
                    "rexact": dp["rexact_lead"][local_i].detach().clone(),
                    "logZ_p": float(dp["logZ_p"][local_i].item()),
                    "logZ_cp": float(dp["logZ_cp"][local_i].item()),
                    "E": dp["E"][local_i].detach().clone(),
                    "u_rows": dp["u_rows"][local_i].detach().clone(),
                    "activated": bool(dual_res["activated"][local_i].item()),
                    "certified": bool(dual_res["certified"][local_i].item()),
                    "uncertified": bool(dual_res["uncertified"][local_i].item()),
                    "skip_reason": skip_reasons[orig_r],
                    "V_free": float(dual_res["V_free"][local_i].item()),
                    "V_lower": float(dual_res["V_lower"][local_i].item()),
                    "V_upper": float(dual_res["V_upper"][local_i].item()),
                    "dual_gap": float(dual_res["dual_gap"][local_i].item()),
                    "delta_g": float(delta_g[local_i].item()),
                    "kl_vs_p": float(dual_res["kl_vs_p"][local_i].item()),
                    "tv_vs_p": float(tv_vs_p[local_i].item()),
                    "omega": float(dual_res["omega"][local_i].item()),
                    "duals": dual_res["duals"][local_i].detach().clone(),
                }

    used_next = used_prev | stat_tensors["activated"]
    wall_ms = (time.perf_counter() - t0) * 1000.0
    unmapped_masked = float(
        ((sig["unmapped_mass"] * mask_b.float()).sum() / mask_b.float().sum().clamp_min(1.0)).item()
    )

    metrics: dict[str, Any] = {
        "n_groups": len(groups),
        "in_window": bool(in_window),
        "skip_reasons": skip_reasons,
        "unmapped_mass_mean": unmapped_masked,
        "wall_ms": wall_ms,
        "duals_5": duals_5_all,
        "slacks_q_5": slacks_q_5_all,
    }
    for k, v in stat_tensors.items():
        metrics[k] = v

    out: dict[str, Any] = {
        "selected_idx": selected_idx_list,
        "selected_mask": selected_mask,
        "used_intervention_next": used_next,
        "boundary_pos": b_pos,
        "e": sig["e"],
        "ell": sig["ell"],
        "fmt": sig["fmt"],
        "unmapped_mass": sig["unmapped_mass"],
        "c2": sig["c2"],
        "c3": sig["c3"],
        "c4": sig["c4"],
        "pair_sum": sig["pair_sum"],
        "three_draw_sum": sig["three_draw_sum"],
        "score": score_full,
        "r": exp["r"],
        "D_l": exp["D_l"],
        "D_l_raw": exp["D_l_raw"],
        "metrics": metrics,
    }
    if row_details is not None:
        out["row_details"] = row_details
    return out


class RCDv2TelemetryTracker:
    """Online batch telemetry + max-once trajectory tracker + R_t^change for RCD v2 (0 extra NFE)."""

    def __init__(self, total_steps: int, role_table: RoleLookupTable, config: RCDv2Config | None = None) -> None:
        self.total_steps = max(1, int(total_steps))
        self.role_table = role_table
        self.config = config if config is not None else RCDv2Config()
        self._prev_state: dict[str, Any] | None = None
        self._ctx_prompt_id: str = ""
        self._ctx_seed: int = -1
        self._ctx_draw_offset: int = 0
        self._trace_rows: list[dict[str, Any]] = []
        self.n_row_steps: int = 0
        self.n_trajectories: int = 0
        self.ever_activated: list[bool] = []
        self.first_act_step: list[int | None] = []
        self.first_act_tv: list[float] = []
        self.n_active_steps: int = 0
        self.n_eligible_steps: int = 0
        self.uncertified_steps: int = 0
        self.uncertified_records: list[dict[str, Any]] = []
        self.skip_reasons: dict[str, int] = {}
        self.max_dual_gap_active: float = 0.0
        self.max_primal_viol: float = 0.0
        self.zero_dl_raw_steps: int = 0

        self.active_sums: dict[str, float] = {
            "delta_g": 0.0,
            "V_lower": 0.0,
            "V_free": 0.0,
            "tv_vs_p": 0.0,
            "kl_vs_p": 0.0,
            "dual_gap": 0.0,
            "dual_iters": 0.0,
            "used_mixing": 0.0,
        }
        self.sums: dict[str, float] = {
            "kl_vs_cp": 0.0,
            "kl_vs_p": 0.0,
            "tv_vs_p": 0.0,
            "exp_rbar": 0.0,
            "exp_rexact": 0.0,
            "mu_a": 0.0,
            "q_a": 0.0,
            "q_a_full": 0.0,
            "mu_g": 0.0,
            "q_g": 0.0,
            "mu_c": 0.0,
            "q_c": 0.0,
            "pos0_prob": 0.0,
            "pos1_prob": 0.0,
            "unmapped_mass": 0.0,
            "wall_ms": 0.0,
            "boundary_eos_events": 0.0,
            "eos_before_boundary": 0.0,
            "eos_behind_boundary": 0.0,
            "occluded_lex_tokens": 0.0,
            "occluded_fmt_tokens": 0.0,
            "masked_lex_occluded_mass": 0.0,
            "r_change_sum": 0.0,
            "r_change_count": 0.0,
        }
        self.phases: dict[str, dict[str, float]] = {
            ph: {
                "n_steps": 0.0,
                "n_active": 0.0,
                "q_a": 0.0,
                "q_g": 0.0,
                "delta_g": 0.0,
                "kl_vs_cp": 0.0,
                "kl_vs_p": 0.0,
                "exp_rbar": 0.0,
                "boundary_eos_events": 0.0,
                "eos_before_boundary": 0.0,
                "eos_behind_boundary": 0.0,
                "occluded_lex_tokens": 0.0,
            }
            for ph in ("early", "mid", "late")
        }
        self.by_block: dict[int, dict[str, float]] = {}

    @torch.no_grad()
    def observe_post_forward_r_change(
        self,
        *,
        ell_cur: torch.Tensor,
        boundary_cur: torch.Tensor,
        block_index: int | None = None,
    ) -> None:
        """Compute R_t^change on identical non-selected domain before boundary updates."""
        if self._prev_state is None:
            return
        prev = self._prev_state
        if prev["block_index"] != block_index:
            return
        surv_mask = prev["gen_mask"] & (~prev["selected_mask"])
        seq_len = ell_cur.shape[1]
        pos_grid = torch.arange(seq_len, device=ell_cur.device, dtype=torch.long).unsqueeze(0)
        valid_surv = surv_mask & (pos_grid < boundary_cur.unsqueeze(1))
        delta = (ell_cur.float() - prev["ell"].float()) * valid_surv.float()
        self.sums["r_change_sum"] += float(delta.sum(dim=1).sum().item())
        self.sums["r_change_count"] += float(ell_cur.shape[0])

    @torch.no_grad()
    def record_batch(
        self,
        *,
        step_idx: int,
        rcd_v2_out: dict[str, Any],
        x0: torch.Tensor,
        gen_tokens: torch.Tensor,
        gen_mask: torch.Tensor,
        block_index: int | None = None,
    ) -> None:
        bsz = int(gen_tokens.shape[0])
        if self.n_trajectories == 0:
            self.n_trajectories = bsz
            self.ever_activated = [False] * bsz
            self.first_act_step = [None] * bsz
            self.first_act_tv = [0.0] * bsz

        m = rcd_v2_out["metrics"]
        b_pos = rcd_v2_out["boundary_pos"]
        sel_mask = rcd_v2_out["selected_mask"]
        ell = rcd_v2_out["ell"]

        self.observe_post_forward_r_change(ell_cur=ell, boundary_cur=b_pos, block_index=block_index)

        tbl = self.role_table.to(gen_tokens.device)
        safe_x0 = x0.clamp(0, tbl.role_ids.shape[0] - 1)
        safe_gen = gen_tokens.clamp(0, tbl.role_ids.shape[0] - 1)
        is_x0_stop = tbl.role_ids[safe_x0] == ROLE_STOP
        seq_len = gen_tokens.shape[1]
        pos_grid = torch.arange(seq_len, device=gen_tokens.device, dtype=torch.long).unsqueeze(0)
        before_b = pos_grid < b_pos.unsqueeze(1)

        sel_stop_before = sel_mask & is_x0_stop & before_b
        sel_stop_behind = sel_mask & is_x0_stop & (~before_b)
        has_new_b = sel_stop_before.any(dim=1)
        new_b = torch.where(sel_stop_before, pos_grid, torch.full_like(pos_grid, seq_len)).min(dim=1).values
        between = has_new_b.unsqueeze(1) & (pos_grid > new_b.unsqueeze(1)) & before_b
        comm_between = between & (~gen_mask.bool())
        comm_lex_occ = (comm_between & (tbl.role_ids[safe_gen] == ROLE_LEX)).sum(dim=1)
        comm_fmt_occ = (comm_between & (tbl.role_ids[safe_gen] == ROLE_FMT)).sum(dim=1)
        mask_lex_occ = torch.where(between & gen_mask.bool() & (~sel_mask), ell.float(), torch.zeros_like(ell)).sum(dim=1)

        self.n_row_steps += bsz
        act_b = m["activated"].bool()
        elig_b = m["eligible"].bool()
        unc_b = m["uncertified"].bool()

        n_act = int(act_b.sum().item())
        self.n_active_steps += n_act
        self.n_eligible_steps += int(elig_b.sum().item())
        n_unc = int(unc_b.sum().item())
        self.uncertified_steps += n_unc

        for reason in m["skip_reasons"]:
            self.skip_reasons[reason] = int(self.skip_reasons.get(reason, 0)) + 1

        if n_unc > 0 and len(self.uncertified_records) < 10000:
            for r in torch.where(unc_b)[0].tolist():
                if len(self.uncertified_records) >= 10000:
                    break
                self.uncertified_records.append(
                    {
                        "prompt_id": self._ctx_prompt_id,
                        "seed": int(self._ctx_seed),
                        "draw_idx": int(self._ctx_draw_offset + r),
                        "step": int(step_idx),
                        "row": int(r),
                        "reason": str(m["skip_reasons"][r]),
                        "V_lower": float(m["V_lower"][r].item()),
                        "V_upper": float(m["V_upper"][r].item()),
                        "dual_gap": float(m["dual_gap"][r].item()),
                    }
                )

        if "duals_5" in m and "slacks_q_5" in m:
            d5_cpu = m["duals_5"].detach().cpu().tolist()
            s5_cpu = m["slacks_q_5"].detach().cpu().tolist()
            for r in range(bsz):
                self._trace_rows.append(
                    {
                        "draw_idx": int(self._ctx_draw_offset + r),
                        "step_idx": int(step_idx),
                        "used_prev": bool(m["used_prev"][r].item()) if "used_prev" in m else False,
                        "eligible": bool(elig_b[r].item()),
                        "activated": bool(act_b[r].item()),
                        "certified": bool(m["certified"][r].item()),
                        "skip_reason": str(m["skip_reasons"][r]),
                        "v_free": float(m["V_free"][r].item()),
                        "v_lower": float(m["V_lower"][r].item()),
                        "v_upper": float(m["V_upper"][r].item()),
                        "dual_gap": float(m["dual_gap"][r].item()),
                        "w_g": float(m["w_g"][r].item()) if "w_g" in m else 0.0,
                        "kl_vs_p": float(m["kl_vs_p"][r].item()),
                        "tv_vs_p": float(m["tv_vs_p"][r].item()),
                        "kl_vs_cp": float(m["kl_vs_cp"][r].item()),
                        "lead_slot": int(m["lead_slot"][r].item()) if "lead_slot" in m else -1,
                        "omega": float(m["omega"][r].item()),
                        "duals": [float(x) for x in d5_cpu[r]],
                        "slacks": [float(x) for x in s5_cpu[r]],
                    }
                )

        for r in range(min(bsz, self.n_trajectories)):
            if bool(act_b[r].item()) and not self.ever_activated[r]:
                self.ever_activated[r] = True
                self.first_act_step[r] = int(step_idx)
                self.first_act_tv[r] = float(m["tv_vs_p"][r].item())

        if n_act > 0:
            for key in ("delta_g", "V_lower", "V_free", "tv_vs_p", "kl_vs_p", "dual_gap"):
                self.active_sums[key] += float(m[key][act_b].sum().item())
            self.active_sums["dual_iters"] += float(m["dual_iters"][act_b].float().sum().item())
            self.active_sums["used_mixing"] += float(m["used_mixing"][act_b].float().sum().item())
            self.max_dual_gap_active = max(self.max_dual_gap_active, float(m["dual_gap"][act_b].max().item()))
            self.max_primal_viol = max(self.max_primal_viol, float(m["primal_viol"][act_b].max().item()))

        for key in (
            "kl_vs_cp", "kl_vs_p", "tv_vs_p", "exp_rbar", "exp_rexact",
            "mu_a", "q_a", "q_a_full", "mu_g", "q_g", "mu_c", "q_c",
            "pos0_prob", "pos1_prob",
        ):
            self.sums[key] += float(m[key].sum().item())
        self.sums["unmapped_mass"] += float(m["unmapped_mass_mean"]) * float(bsz)
        self.sums["wall_ms"] += float(m["wall_ms"]) * float(bsz)
        if "D_l_raw" in rcd_v2_out:
            self.zero_dl_raw_steps += int((rcd_v2_out["D_l_raw"] <= 0.0).sum().item())

        n_b_events = float(has_new_b.sum().item())
        n_before = float(sel_stop_before.sum().item())
        n_behind = float(sel_stop_behind.sum().item())
        n_lex_occ = float(comm_lex_occ.sum().item())
        n_fmt_occ = float(comm_fmt_occ.sum().item())

        self.sums["boundary_eos_events"] += n_b_events
        self.sums["eos_before_boundary"] += n_before
        self.sums["eos_behind_boundary"] += n_behind
        self.sums["occluded_lex_tokens"] += n_lex_occ
        self.sums["occluded_fmt_tokens"] += n_fmt_occ
        self.sums["masked_lex_occluded_mass"] += float(mask_lex_occ.sum().item())

        ph = _phase_name(step_idx, self.total_steps)
        ps = self.phases[ph]
        ps["n_steps"] += float(bsz)
        ps["n_active"] += float(n_act)
        for key in ("q_a", "q_g", "delta_g", "kl_vs_cp", "kl_vs_p", "exp_rbar"):
            ps[key] += float(m[key].sum().item())
        ps["boundary_eos_events"] += n_b_events
        ps["eos_before_boundary"] += n_before
        ps["eos_behind_boundary"] += n_behind
        ps["occluded_lex_tokens"] += n_lex_occ

        if block_index is not None:
            bk = self.by_block.setdefault(
                int(block_index),
                {
                    "n_steps": 0.0,
                    "n_steps_visible": 0.0,
                    "n_active": 0.0,
                    "boundary_eos_events": 0.0,
                },
            )
            bk["n_steps"] += float(bsz)
            bk["n_steps_visible"] += float((b_pos > 0).float().sum().item())
            bk["n_active"] += float(n_act)
            bk["boundary_eos_events"] += n_b_events

        b_next = torch.where(has_new_b, new_b, b_pos)
        self._prev_state = {
            "gen_mask": gen_mask.bool().clone(),
            "selected_mask": sel_mask.bool().clone(),
            "ell": ell.detach().clone(),
            "boundary_after": b_next,
            "block_index": block_index,
        }

    def set_context(self, *, prompt_id: str | None = None, seed: int | None = None, draw_offset: int = 0) -> None:
        """Bind prompt/seed/draw chunk context for per-draw-step traces and uncertified records."""
        if prompt_id is not None:
            self._ctx_prompt_id = str(prompt_id)
        if seed is not None:
            self._ctx_seed = int(seed)
        self._ctx_draw_offset = int(draw_offset)

    def export_step_trace_npz_dict(self) -> dict[str, np.ndarray]:
        """Return compact per-(draw, step) diagnostic trace arrays for sidecar NPZ storage."""
        if not self._trace_rows:
            return {"draw_idx": np.zeros((0,), dtype=np.int16)}
        reasons = sorted({r["skip_reason"] for r in self._trace_rows})
        rmap = {name: i for i, name in enumerate(reasons)}
        return {
            "draw_idx": np.asarray([r["draw_idx"] for r in self._trace_rows], dtype=np.int16),
            "step_idx": np.asarray([r["step_idx"] for r in self._trace_rows], dtype=np.int16),
            "used_prev": np.asarray([r["used_prev"] for r in self._trace_rows], dtype=np.bool_),
            "eligible": np.asarray([r["eligible"] for r in self._trace_rows], dtype=np.bool_),
            "activated": np.asarray([r["activated"] for r in self._trace_rows], dtype=np.bool_),
            "certified": np.asarray([r["certified"] for r in self._trace_rows], dtype=np.bool_),
            "skip_reason_id": np.asarray([rmap[r["skip_reason"]] for r in self._trace_rows], dtype=np.int16),
            "skip_reason_vocab": np.asarray(reasons),
            "v_free": np.asarray([r["v_free"] for r in self._trace_rows], dtype=np.float32),
            "v_lower": np.asarray([r["v_lower"] for r in self._trace_rows], dtype=np.float32),
            "v_upper": np.asarray([r["v_upper"] for r in self._trace_rows], dtype=np.float32),
            "dual_gap": np.asarray([r["dual_gap"] for r in self._trace_rows], dtype=np.float64),
            "w_g": np.asarray([r["w_g"] for r in self._trace_rows], dtype=np.float32),
            "kl_vs_p": np.asarray([r["kl_vs_p"] for r in self._trace_rows], dtype=np.float32),
            "tv_vs_p": np.asarray([r["tv_vs_p"] for r in self._trace_rows], dtype=np.float32),
            "kl_vs_cp": np.asarray([r["kl_vs_cp"] for r in self._trace_rows], dtype=np.float32),
            "lead_slot": np.asarray([r["lead_slot"] for r in self._trace_rows], dtype=np.int16),
            "omega": np.asarray([r["omega"] for r in self._trace_rows], dtype=np.float32),
            "duals": np.asarray([r["duals"] for r in self._trace_rows], dtype=np.float32),
            "slacks": np.asarray([r["slacks"] for r in self._trace_rows], dtype=np.float32),
        }

    def summary(self) -> dict[str, Any]:
        tot = max(1.0, float(self.n_row_steps))
        act_tot = max(1.0, float(self.n_active_steps))
        n_traj = max(1, int(self.n_trajectories))
        act_steps_list = [s for s in self.first_act_step if s is not None]
        n_traj_act = len(act_steps_list)
        rc_cnt = self.sums["r_change_count"]

        out: dict[str, Any] = {
            "telemetry_type": "rcd_v2",
            "rcd_v2_version": RCD_V2_VERSION,
            "rcd_v2_config_hash": self.config.config_hash(),
            "n_steps": int(self.n_row_steps),
            # Compatibility aliases with Stage2StepTelemetryAccumulator
            "expected_u": round(self.sums["q_a"] / tot, 6),
            "expected_r": round(self.sums["exp_rbar"] / tot, 6),
            "expected_h": round(self.sums["q_g"] / tot, 6),
            "std_q0_u": 0.0,
            "std_q0_r": 0.0,
            "cov_q0_ur": 0.0,
            "policy_kl_vs_q0": round(self.sums["kl_vs_p"] / tot, 6),
            "ess": 1.0,
            "exact_step_frac": 1.0,
            "wall_ms": round(self.sums["wall_ms"] / tot, 4),
            "hazard_kl": 0.0,
            "hazard_saturated_eos_frac": 0.0,
            "boundary_eos_event_rate": round(self.sums["boundary_eos_events"] / tot, 4),
            "eos_committed_before_boundary": int(self.sums["eos_before_boundary"]),
            "eos_committed_behind_boundary": int(self.sums["eos_behind_boundary"]),
            "committed_content_occluded_tokens": int(self.sums["occluded_lex_tokens"]),
            "masked_content_occluded_mass": round(self.sums["masked_lex_occluded_mass"], 3),
            "occluded_lex_tokens_total": int(self.sums["occluded_lex_tokens"]),
            "occluded_fmt_tokens_total": int(self.sums["occluded_fmt_tokens"]),
            # RCD v2 trajectory & certification diagnostics
            "rcd_v2_n_trajectories": int(self.n_trajectories),
            "rcd_v2_n_traj_activated": int(n_traj_act),
            "rcd_v2_traj_activation_rate": round(float(n_traj_act) / float(n_traj), 6) if self.n_trajectories > 0 else 0.0,
            "rcd_v2_mean_first_act_step": round(float(sum(act_steps_list)) / float(n_traj_act), 4) if n_traj_act > 0 else 0.0,
            "rcd_v2_mean_first_act_tv": round(float(sum(self.first_act_tv)) / float(n_traj), 6) if self.n_trajectories > 0 else 0.0,
            "rcd_v2_n_active_steps": int(self.n_active_steps),
            "rcd_v2_step_activation_rate": round(float(self.n_active_steps) / tot, 6),
            "rcd_v2_n_eligible_steps": int(self.n_eligible_steps),
            "rcd_v2_eligible_activation_rate": round(float(self.n_active_steps) / float(max(1, self.n_eligible_steps)), 6) if self.n_eligible_steps > 0 else 0.0,
            "rcd_v2_uncertified_steps": int(self.uncertified_steps),
            "rcd_v2_uncertified_records": list(self.uncertified_records),
            "rcd_v2_skip_reasons": dict(sorted(self.skip_reasons.items())),
            # Active-step means
            "rcd_v2_active_mean_delta_g": round(self.active_sums["delta_g"] / act_tot, 6) if self.n_active_steps > 0 else 0.0,
            "rcd_v2_active_mean_V_lower": round(self.active_sums["V_lower"] / act_tot, 6) if self.n_active_steps > 0 else 0.0,
            "rcd_v2_active_mean_V_free": round(self.active_sums["V_free"] / act_tot, 6) if self.n_active_steps > 0 else 0.0,
            "rcd_v2_active_mean_tv_vs_p": round(self.active_sums["tv_vs_p"] / act_tot, 6) if self.n_active_steps > 0 else 0.0,
            "rcd_v2_active_mean_kl_vs_p": round(self.active_sums["kl_vs_p"] / act_tot, 6) if self.n_active_steps > 0 else 0.0,
            "rcd_v2_active_mean_dual_gap": self.active_sums["dual_gap"] / act_tot if self.n_active_steps > 0 else 0.0,
            "rcd_v2_active_mean_dual_iters": round(self.active_sums["dual_iters"] / act_tot, 3) if self.n_active_steps > 0 else 0.0,
            "rcd_v2_active_mixing_rate": round(self.active_sums["used_mixing"] / act_tot, 6) if self.n_active_steps > 0 else 0.0,
            "rcd_v2_max_dual_gap_active": float(self.max_dual_gap_active),
            "rcd_v2_max_primal_viol": float(self.max_primal_viol),
            # Overall step means
            "rcd_v2_mean_kl_vs_cp": round(self.sums["kl_vs_cp"] / tot, 6),
            "rcd_v2_mean_kl_vs_p": round(self.sums["kl_vs_p"] / tot, 6),
            "rcd_v2_mean_tv_vs_p": round(self.sums["tv_vs_p"] / tot, 6),
            "rcd_v2_mean_exp_rbar": round(self.sums["exp_rbar"] / tot, 6),
            "rcd_v2_mean_exp_rexact": round(self.sums["exp_rexact"] / tot, 6),
            "rcd_v2_mean_mu_a": round(self.sums["mu_a"] / tot, 6),
            "rcd_v2_mean_q_a": round(self.sums["q_a"] / tot, 6),
            "rcd_v2_mean_q_a_full": round(self.sums["q_a_full"] / tot, 6),
            "rcd_v2_mean_mu_g": round(self.sums["mu_g"] / tot, 6),
            "rcd_v2_mean_q_g": round(self.sums["q_g"] / tot, 6),
            "rcd_v2_mean_mu_c": round(self.sums["mu_c"] / tot, 6),
            "rcd_v2_mean_q_c": round(self.sums["q_c"] / tot, 6),
            "rcd_v2_mean_pos0_prob": round(self.sums["pos0_prob"] / tot, 6),
            "rcd_v2_mean_pos1_prob": round(self.sums["pos1_prob"] / tot, 6),
            "rcd_v2_mean_unmapped_mass": round(self.sums["unmapped_mass"] / tot, 6),
            "rcd_v2_mean_wall_ms": round(self.sums["wall_ms"] / tot, 4),
            "rcd_v2_mean_r_change": round(self.sums["r_change_sum"] / max(1.0, rc_cnt), 6) if rc_cnt > 0 else 0.0,
            "rcd_v2_r_change_count": int(rc_cnt),
            "rcd_v2_zero_dl_raw_steps": int(self.zero_dl_raw_steps),
            "by_phase": {},
            "by_block": {},
        }
        for ph, ps in self.phases.items():
            pn = ps["n_steps"]
            dpn = max(1.0, pn)
            out["by_phase"][ph] = {
                "n_steps": int(pn),
                "n_active": int(ps["n_active"]),
                "expected_u": round(ps["q_a"] / dpn, 6) if pn else 0.0,
                "expected_r": round(ps["exp_rbar"] / dpn, 6) if pn else 0.0,
                "expected_h": round(ps["q_g"] / dpn, 6) if pn else 0.0,
                "std_q0_u": 0.0,
                "std_q0_r": 0.0,
                "policy_kl_vs_q0": round(ps["kl_vs_p"] / dpn, 6) if pn else 0.0,
                "ess": 1.0,
                "boundary_eos_event_rate": round(ps["boundary_eos_events"] / dpn, 4) if pn else 0.0,
                "eos_before_boundary": int(ps["eos_before_boundary"]),
                "eos_behind_boundary": int(ps["eos_behind_boundary"]),
                "committed_content_occluded_tokens": int(ps["occluded_lex_tokens"]),
                "rcd_v2_mean_delta_g": round(ps["delta_g"] / dpn, 6) if pn else 0.0,
                "rcd_v2_mean_kl_vs_cp": round(ps["kl_vs_cp"] / dpn, 6) if pn else 0.0,
            }
        for b_idx, bk in sorted(self.by_block.items()):
            bn = max(1.0, bk["n_steps"])
            bvis = bk.get("n_steps_visible", 0.0)
            out["by_block"][str(b_idx)] = {
                "n_steps": int(bk["n_steps"]),
                "n_steps_visible": int(bvis),
                "n_active": int(bk["n_active"]),
                "activation_rate": round(bk["n_active"] / bn, 6),
                "boundary_eos_event_rate": round(bk["boundary_eos_events"] / bn, 4),
                "boundary_eos_event_rate_visible": round(bk["boundary_eos_events"] / bvis, 4) if bvis > 0 else 0.0,
            }
        return out
