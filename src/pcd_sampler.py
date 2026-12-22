"""Precedence-Constrained Decoding (PCD v0.3):
Sparse exact denoising-history conditional sensitivity estimator, 3/4-group log-space DP,
KL-optimal exploration floor and precedence delay control, and trajectory telemetry.

Implements docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md cleanly separated from
RCD v1 (src/rcd_sampler.py) and RCD v2 (src/rcd_v2_sampler.py). Reuses frozen 4-tier
role lookup and first-stop exposure primitives without modifying prior samplers.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import time
from typing import Any, Sequence

import numpy as np
import torch

from src.pcd_wait import left_first_score
from src import pcd_completion as completion
from src.rcd_sampler import (
    ROLE_LEX,
    RoleLookupTable,
    _phase_name,
    compute_rcd_exposure,
    compute_rcd_role_signals,
)

PCD_VERSION: str = "0.3"
VALID_SIGNAL_MODES: tuple[str, ...] = (
    "history_contrast",
    "history_shuffled",
    "ler",
    "cab",
    "const",
    "zero",
)
PAIRED_MODES = ("paired_partner", "paired_nonstop", "paired_all", *completion.MODES)
FOUR_MODES = ("four_group", *PAIRED_MODES)
VALID_SOLVER_MODES: tuple[str, ...] = ("conditional_qz", "wide_simplex", *FOUR_MODES)
_PAIRED_FLAGS = ("source01", "source11", "moved0", "moved1")
_PAIRED_FLOATS = ("w0", "theta0", "e_R", "ell_L")
_FOUR_FLOATS = ("rho0", "z0", "d0", "d1", "proposed_d0", "proposed_d1", "D01", "D00")
_FOUR_FLAGS = tuple(f"{name}{i}" for i in (0, 1) for name in
                    ("eligible", "attempt", "stop_blocked", "ambiguous"))
VALID_HISTORY_DTYPES: tuple[str, ...] = ("float32", "float64")

_NEG_INF: float = -1e300


def _logaddexp(a: float, b: float) -> float:
    if a <= -1e290 and b <= -1e290:
        return _NEG_INF
    if a <= -1e290:
        return b
    if b <= -1e290:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _bernoulli_kl(p: float, q: float) -> float:
    """Natural-log Bernoulli KL kl(p || q) with exact boundary handling."""
    if p <= 0.0:
        return 0.0 if q <= 0.0 else (-math.log1p(-q) if q < 1.0 else float("inf"))
    if p >= 1.0:
        return 0.0 if q >= 1.0 else (-math.log(q) if q > 0.0 else float("inf"))
    if q <= 0.0 or q >= 1.0:
        return float("inf")
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def _torch_dtype_eps(dtype: torch.dtype) -> float:
    if dtype == torch.float64:
        return float(np.finfo(np.float64).eps)
    if dtype == torch.float32:
        return float(np.finfo(np.float32).eps)
    if dtype == torch.float16:
        return float(np.finfo(np.float16).eps)
    return 7.8125e-3  # bfloat16 machine epsilon (2^-7)


@dataclass(frozen=True)
class PCDConfig:
    """Configuration for PCD v0.3 (DEV defaults from 14_PCD_METHOD_SPEC.md §10.1)."""

    tau: float = 0.15
    lam: float = 18.0
    eta: float = 0.05
    floor_start_step: int = 2
    beta: float = 4.0
    delta: float = 0.02
    history_len: int = 8
    min_history: int = 5
    min_dof: int = 2
    min_gamma_per_sqrt_n: float = 0.01
    risk_sign_tol: float = 1e-12
    enforce_risk_constraint: bool = True
    check_residual_compat: bool = True
    signal_mode: str = "history_contrast"
    solver_mode: str = "conditional_qz"
    tau_ref: float = 0.15
    const_signal_value: float = 0.25
    intervention_enable: bool = True
    history_dtype: str = "float64"

    def __post_init__(self) -> None:
        if not (math.isfinite(self.tau) and self.tau > 0.0):
            raise ValueError(f"tau must be finite > 0, got {self.tau}")
        if not (math.isfinite(self.lam) and self.lam >= 0.0):
            raise ValueError(f"lam must be finite >= 0, got {self.lam}")
        if not (math.isfinite(self.eta) and 0.0 <= self.eta < 1.0):
            raise ValueError(f"eta must be in [0, 1), got {self.eta}")
        if int(self.floor_start_step) < 0:
            raise ValueError(f"floor_start_step must be >= 0, got {self.floor_start_step}")
        if not (math.isfinite(self.beta) and self.beta >= 0.0):
            raise ValueError(f"beta must be finite >= 0, got {self.beta}")
        if not (math.isfinite(self.delta) and self.delta >= 0.0):
            raise ValueError(f"delta must be finite >= 0, got {self.delta}")
        if int(self.history_len) < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}")
        if not (1 <= int(self.min_history) <= int(self.history_len)):
            raise ValueError(
                f"min_history must be in [1, history_len={self.history_len}], got {self.min_history}"
            )
        if int(self.min_dof) < 1:
            raise ValueError(f"min_dof must be >= 1, got {self.min_dof}")
        if not (math.isfinite(self.min_gamma_per_sqrt_n) and self.min_gamma_per_sqrt_n >= 0.0):
            raise ValueError(
                f"min_gamma_per_sqrt_n must be finite >= 0, got {self.min_gamma_per_sqrt_n}"
            )
        if not (math.isfinite(self.risk_sign_tol) and self.risk_sign_tol >= 0.0):
            raise ValueError(f"risk_sign_tol must be finite >= 0, got {self.risk_sign_tol}")
        if self.signal_mode not in VALID_SIGNAL_MODES:
            raise ValueError(
                f"signal_mode must be one of {VALID_SIGNAL_MODES}, got {self.signal_mode!r}"
            )
        if self.solver_mode not in VALID_SOLVER_MODES:
            raise ValueError(
                f"solver_mode must be one of {VALID_SOLVER_MODES}, got {self.solver_mode!r}"
            )
        if not (math.isfinite(self.tau_ref) and self.tau_ref > 0.0):
            raise ValueError(f"tau_ref must be finite > 0, got {self.tau_ref}")
        if not (math.isfinite(self.const_signal_value) and 0.0 <= self.const_signal_value <= 0.5):
            raise ValueError(
                f"const_signal_value must be in [0, 0.5], got {self.const_signal_value}"
            )
        if self.history_dtype not in VALID_HISTORY_DTYPES:
            raise ValueError(
                f"history_dtype must be one of {VALID_HISTORY_DTYPES}, got {self.history_dtype!r}"
            )

    def effective_eta(self, step_idx: int) -> float:
        if not self.intervention_enable:
            return 0.0
        return float(self.eta) if int(step_idx) >= int(self.floor_start_step) else 0.0

    def effective_beta(self) -> float:
        return float(self.beta) if self.intervention_enable else 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["version"] = PCD_VERSION
        return payload

    def config_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class HistoryStep:
    """Single-step sparse exact post-nucleus probability snapshot for one draw."""

    step_idx: int
    block_index: int
    boundary_pos: int
    mask_positions: frozenset[int]
    sparse_probs: dict[int, tuple[np.ndarray, np.ndarray]]
    source_eps: float = float(np.finfo(np.float64).eps)

    def memory_bytes(self) -> int:
        total = 64
        for ids_arr, probs_arr in self.sparse_probs.values():
            total += int(ids_arr.nbytes) + int(probs_arr.nbytes) + 64
        return total


class PCDHistoryBuffer:
    """Per-draw, per-block sparse exact sliding-window buffer (no cross-draw or cross-block sharing)."""

    def __init__(self, batch_size: int, max_len: int = 8, dtype: str = "float64") -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}")
        if dtype not in VALID_HISTORY_DTYPES:
            raise ValueError(f"dtype must be one of {VALID_HISTORY_DTYPES}, got {dtype!r}")
        self.batch_size = int(batch_size)
        self.max_len = int(max_len)
        self.dtype = dtype
        self._np_dtype = np.float64 if dtype == "float64" else np.float32
        self._rows: list[deque[HistoryStep]] = [deque(maxlen=self.max_len) for _ in range(self.batch_size)]

    def reset_row(self, row_idx: int) -> None:
        self._rows[int(row_idx)].clear()

    def reset_all(self) -> None:
        for dq in self._rows:
            dq.clear()

    def clone_row(self, row_idx: int) -> deque[HistoryStep]:
        return deque(self._rows[int(row_idx)], maxlen=self.max_len)

    def set_row(self, row_idx: int, entries: Sequence[HistoryStep]) -> None:
        self._rows[int(row_idx)] = deque(entries, maxlen=self.max_len)

    def push_step(
        self,
        *,
        row_idx: int,
        step_idx: int,
        block_index: int,
        boundary_pos: int,
        mask_row: torch.Tensor,
        sample_probs_row: torch.Tensor,
    ) -> None:
        dq = self._rows[int(row_idx)]
        if dq and dq[-1].block_index != int(block_index):
            dq.clear()

        b_pos = int(boundary_pos)
        eligible_pos = torch.where(mask_row.bool())[0]
        eligible_before_b = [int(p.item()) for p in eligible_pos if int(p.item()) < b_pos]

        src_eps = max(_torch_dtype_eps(sample_probs_row.dtype), float(np.finfo(self._np_dtype).eps))
        sparse_probs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if eligible_before_b:
            pos_t = torch.tensor(eligible_before_b, dtype=torch.long, device=sample_probs_row.device)
            sub_p = sample_probs_row.index_select(0, pos_t)
            nz = torch.nonzero(sub_p > 0.0, as_tuple=False)
            nz_cpu = nz.cpu().numpy()
            if nz_cpu.shape[0] > 0:
                vals_cpu = sub_p[nz[:, 0], nz[:, 1]].detach().cpu().numpy().astype(self._np_dtype, copy=False)
                order = np.argsort(nz_cpu[:, 0], kind="stable")
                nz_sorted = nz_cpu[order]
                vals_sorted = vals_cpu[order]
                loc_indices = nz_sorted[:, 0]
                tok_ids = nz_sorted[:, 1].astype(np.int32, copy=False)
                splits = np.flatnonzero(np.diff(loc_indices)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [len(loc_indices)]))
                for s_i, e_i in zip(starts, ends):
                    pos_abs = eligible_before_b[int(loc_indices[s_i])]
                    ids_p = tok_ids[s_i:e_i]
                    probs_p = vals_sorted[s_i:e_i]
                    if ids_p.size > 1 and not np.all(ids_p[:-1] < ids_p[1:]):
                        id_ord = np.argsort(ids_p, kind="mergesort")
                        ids_p = ids_p[id_ord]
                        probs_p = probs_p[id_ord]
                    sparse_probs[pos_abs] = (ids_p, probs_p)

        dq.append(
            HistoryStep(
                step_idx=int(step_idx),
                block_index=int(block_index),
                boundary_pos=b_pos,
                mask_positions=frozenset(eligible_before_b),
                sparse_probs=sparse_probs,
                source_eps=src_eps,
            )
        )

    def get_consecutive_window(
        self,
        *,
        row_idx: int,
        cur_step_idx: int,
        cur_block_index: int,
        left_pos: int,
        right_pos: int,
        max_len: int | None = None,
    ) -> list[HistoryStep]:
        """Return contiguous chronological steps ending at cur_step_idx where L, R were MASK < B."""
        dq = self._rows[int(row_idx)]
        limit = self.max_len if max_len is None else min(self.max_len, int(max_len))
        out: list[HistoryStep] = []
        expected_step = int(cur_step_idx)
        for entry in reversed(dq):
            if len(out) >= limit:
                break
            if entry.block_index != int(cur_block_index):
                break
            if entry.step_idx != expected_step:
                break
            if int(left_pos) not in entry.mask_positions or int(right_pos) not in entry.mask_positions:
                break
            out.append(entry)
            expected_step -= 1
        out.reverse()
        return out

    def estimate_memory_bytes(self) -> int:
        return sum(entry.memory_bytes() for dq in self._rows for entry in dq)


def select_top2_lex_ids(
    ids_arr: np.ndarray,
    probs_arr: np.ndarray,
    role_ids_np: np.ndarray,
) -> tuple[int, int, float, float] | None:
    """Select two distinct positive-probability LEX token IDs at L (tie-break by ascending ID)."""
    if ids_arr.size < 2:
        return None
    lex_mask = (role_ids_np[ids_arr] == ROLE_LEX) & (probs_arr > 0.0) & np.isfinite(probs_arr)
    if int(lex_mask.sum()) < 2:
        return None
    lex_ids = ids_arr[lex_mask]
    lex_probs = probs_arr[lex_mask].astype(np.float64, copy=False)
    order = np.lexsort((lex_ids, -lex_probs))
    id_a = int(lex_ids[order[0]])
    id_b = int(lex_ids[order[1]])
    p_a = float(lex_probs[order[0]])
    p_b = float(lex_probs[order[1]])
    if id_a == id_b or p_a <= 0.0 or p_b <= 0.0:
        return None
    return id_a, id_b, p_a, p_b


def _lookup_sparse_prob(ids_arr: np.ndarray, probs_arr: np.ndarray, target_id: int) -> float:
    if ids_arr.size == 0:
        return 0.0
    idx = int(np.searchsorted(ids_arr, target_id))
    if idx < ids_arr.size and int(ids_arr[idx]) == int(target_id):
        return float(probs_arr[idx])
    return 0.0


def estimate_conditional_contrast(
    *,
    window: Sequence[HistoryStep],
    left_pos: int,
    right_pos: int,
    id_a: int,
    id_b: int,
    p_a: float,
    p_b: float,
    cfg: PCDConfig,
    shuffle_seed: int | None = None,
    return_vector: bool = False,
) -> dict[str, Any]:
    """Estimate conservative lower bound w on V_ab from a contiguous denoising history window."""
    n = len(window)
    c_ab = (p_a * p_b) / (p_a + p_b) if (p_a + p_b) > 0.0 else 0.0
    base_res: dict[str, Any] = {
        "w": 0.0,
        "c_ab": float(c_ab),
        "delta_hat_norm": 0.0,
        "e_fit_norm": 0.0,
        "eps_n": float(cfg.delta) * math.sqrt(max(1, n)),
        "gamma": 0.0,
        "gamma_per_sqrt_n": 0.0,
        "radius": float("inf"),
        "n_hist": int(n),
        "rank_z": 0,
        "rank_initial": 0,
        "rank_effective": 0,
        "used_full_projection": False,
        "near_rank_threshold": False,
        "id_a": int(id_a),
        "id_b": int(id_b),
        "p_a": float(p_a),
        "p_b": float(p_b),
        "m_cur": float(p_a + p_b),
        "u_cur": float(0.5 * (p_a - p_b)),
        "has_delta_hat": False,
        "skip_reason": "unknown",
    }

    if n < int(cfg.min_history):
        base_res["skip_reason"] = "history_too_short"
        return base_res

    m_vec = np.empty((n,), dtype=np.float64)
    u_vec = np.empty((n,), dtype=np.float64)
    s_vec = np.empty((n,), dtype=np.float64)
    r_entries: list[tuple[np.ndarray, np.ndarray]] = []
    union_parts: list[np.ndarray] = []

    src_eps = float(np.finfo(np.float64).eps)
    for row_i, hstep in enumerate(window):
        src_eps = max(src_eps, float(getattr(hstep, "source_eps", src_eps)))
        l_ids, l_probs = hstep.sparse_probs.get(
            int(left_pos), (np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64))
        )
        r_ids, r_probs = hstep.sparse_probs.get(
            int(right_pos), (np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64))
        )
        pa_s = _lookup_sparse_prob(l_ids, l_probs, id_a)
        pb_s = _lookup_sparse_prob(l_ids, l_probs, id_b)
        m_vec[row_i] = pa_s + pb_s
        u_vec[row_i] = 0.5 * (pa_s - pb_s)
        s_vec[row_i] = float(hstep.step_idx)
        r_entries.append((r_ids, r_probs))
        if r_ids.size > 0:
            union_parts.append(r_ids)

    if cfg.history_dtype == "float32":
        src_eps = max(src_eps, float(np.finfo(np.float32).eps))

    if not union_parts:
        base_res["skip_reason"] = "empty_right_support"
        return base_res

    union_ids = np.unique(np.concatenate(union_parts))
    y_mat = np.zeros((n, union_ids.size), dtype=np.float64)
    for row_i, (r_ids, r_probs) in enumerate(r_entries):
        if r_ids.size > 0:
            col_idx = np.searchsorted(union_ids, r_ids)
            y_mat[row_i, col_idx] = r_probs.astype(np.float64, copy=False)

    m_centered = m_vec - float(np.mean(m_vec))
    xi_vec = s_vec - float(np.mean(s_vec))

    if not (np.all(np.isfinite(m_vec)) and np.all(np.isfinite(xi_vec)) and np.all(np.isfinite(u_vec)) and np.all(np.isfinite(y_mat))):
        base_res["skip_reason"] = "nonfinite"
        return base_res

    # Source-precision guard + scale-invariant SVD on normalized columns
    m_noise_floor = 4.0 * src_eps * math.sqrt(n)
    m_norm = float(np.linalg.norm(m_centered))
    xi_norm = float(np.linalg.norm(xi_vec))
    cols: list[np.ndarray] = [np.ones((n,), dtype=np.float64) / math.sqrt(float(n))]
    near_m_floor = (0.25 * m_noise_floor < m_norm <= 4.0 * m_noise_floor) if m_noise_floor > 0.0 else False
    if m_norm > m_noise_floor:
        cols.append(m_centered / m_norm)
    if xi_norm > 0.0:
        cols.append(xi_vec / xi_norm)
    z_mat = np.column_stack(cols)

    try:
        u_svd, svals, _ = np.linalg.svd(z_mat, full_matrices=False)
    except np.linalg.LinAlgError:
        base_res["skip_reason"] = "svd_failed"
        return base_res

    s_max = float(svals[0]) if svals.size > 0 else 0.0
    rel_col_noise = (4.0 * src_eps * math.sqrt(n) / m_norm) if (m_norm > m_noise_floor and src_eps > 1e-12) else 0.0
    tol = max(max(n, z_mat.shape[1]) * 1e-11, rel_col_noise) * s_max
    accepted = svals > tol
    rank_z = int(np.sum(accepted))
    near_thresh = bool(near_m_floor or (np.any((svals > 0.1 * tol) & (svals <= 10.0 * tol)) if tol > 0.0 else False))
    base_res["rank_z"] = rank_z
    base_res["rank_initial"] = rank_z
    base_res["rank_effective"] = rank_z
    base_res["near_rank_threshold"] = near_thresh

    if n - rank_z < int(cfg.min_dof):
        base_res["skip_reason"] = "insufficient_dof"
        return base_res

    # Theorem A3 / Theorem 4 safety: whenever a non-zero m_centered was dropped or any SVD direction
    # was truncated (or near threshold), check [1, xi] orthogonal residual of m and full FP64 projection
    # so rank truncation NEVER inflates w above V_ab (R4 P1-01) and near-collinear ambiguous rank
    # (R5 P1-01, e.g. sigma_min < tol_full while ||m_perp|| > FP64 rounding noise) safely returns w = 0.
    need_full_check = bool((m_norm > 0.0 and m_norm <= m_noise_floor) or (not bool(accepted.all())) or near_thresh)
    qb_full: np.ndarray | None = None
    rank_full_used = rank_z
    if need_full_check:
        base_orth_cols = [np.ones((n,), dtype=np.float64) / math.sqrt(float(n))]
        if xi_norm > 0.0:
            base_orth_cols.append(xi_vec / xi_norm)
        u_borth, sv_borth, _ = np.linalg.svd(np.column_stack(base_orth_cols), full_matrices=False)
        qb_orth = u_borth[:, sv_borth > max(n, len(base_orth_cols)) * 1e-11 * float(sv_borth[0])]
        m_perp = m_centered - qb_orth @ (qb_orth.T @ m_centered)
        m_perp = m_perp - qb_orth @ (qb_orth.T @ m_perp)
        m_perp_norm = float(np.linalg.norm(m_perp))
        eps64 = float(np.finfo(np.float64).eps)
        orth_noise_tol = 8.0 * eps64 * math.sqrt(float(n)) * max(1.0, m_norm)

        full_cols = [np.ones((n,), dtype=np.float64) / math.sqrt(float(n))]
        if m_norm > 0.0:
            full_cols.append(m_centered / m_norm)
        if xi_norm > 0.0:
            full_cols.append(xi_vec / xi_norm)
        u_full, sv_full, _ = np.linalg.svd(np.column_stack(full_cols), full_matrices=False)
        acc_full = sv_full > max(n, len(full_cols)) * 1e-11 * float(sv_full[0])
        if (not bool(acc_full.all())) and m_perp_norm > orth_noise_tol:
            base_res["near_rank_threshold"] = True
            base_res["used_full_projection"] = True
            base_res["w"] = 0.0
            base_res["skip_reason"] = "numerically_ambiguous_rank"
            return base_res
        rank_full_used = int(np.sum(acc_full))
        if n - rank_full_used < int(cfg.min_dof):
            base_res["rank_effective"] = rank_full_used
            base_res["used_full_projection"] = True
            base_res["w"] = 0.0
            base_res["skip_reason"] = "insufficient_dof"
            return base_res
        qb_full = u_full[:, acc_full]

    q_basis = u_svd[:, accepted]
    r_vec = u_vec - q_basis @ (q_basis.T @ u_vec)
    r_vec = r_vec - q_basis @ (q_basis.T @ r_vec)
    gamma = float(np.linalg.norm(r_vec))
    gamma_per_sqrt_n = gamma / math.sqrt(n)
    base_res["gamma"] = gamma
    base_res["gamma_per_sqrt_n"] = gamma_per_sqrt_n

    if not math.isfinite(gamma) or gamma <= 0.0 or gamma_per_sqrt_n < float(cfg.min_gamma_per_sqrt_n):
        base_res["skip_reason"] = "gamma_too_small"
        return base_res

    pi_y = y_mat - q_basis @ (q_basis.T @ y_mat)
    perm_shuf = (
        np.random.default_rng(0 if shuffle_seed is None else int(shuffle_seed)).permutation(n)
        if cfg.signal_mode == "history_shuffled"
        else None
    )
    if perm_shuf is not None:
        pi_y = pi_y[perm_shuf]

    num = pi_y.T @ r_vec
    eps_n = float(cfg.delta) * math.sqrt(n)
    radius = eps_n / gamma
    delta_hat = num / (gamma * gamma)
    delta_hat_norm = float(np.linalg.norm(delta_hat))
    e_fit = pi_y - np.outer(r_vec, delta_hat)
    e_fit_norm = float(np.linalg.norm(e_fit, ord="fro"))

    base_res["eps_n"] = eps_n
    base_res["radius"] = radius
    base_res["delta_hat_norm"] = delta_hat_norm
    base_res["e_fit_norm"] = e_fit_norm

    if not (math.isfinite(delta_hat_norm) and math.isfinite(e_fit_norm)):
        base_res["skip_reason"] = "nonfinite"
        return base_res

    base_res["has_delta_hat"] = True
    if return_vector:
        nz_dh = np.flatnonzero(np.abs(delta_hat) > 1e-12)
        base_res["delta_hat_sparse"] = {int(union_ids[k_i]): float(delta_hat[k_i]) for k_i in nz_dh}

    if cfg.check_residual_compat:
        if e_fit_norm > eps_n:
            base_res["skip_reason"] = "efit_exceeded"
            return base_res
        if delta_hat_norm > math.sqrt(2.0) + radius:
            base_res["skip_reason"] = "delta_norm_exceeded"
            return base_res

    num_norm = float(np.linalg.norm(num))
    if num_norm <= eps_n * gamma:
        base_res["w"] = 0.0
        base_res["skip_reason"] = "below_noise_radius"
        return base_res

    w_val = c_ab * min(2.0, max(0.0, delta_hat_norm - radius) ** 2)

    if qb_full is not None:
        r_full = u_vec - qb_full @ (qb_full.T @ u_vec)
        r_full = r_full - qb_full @ (qb_full.T @ r_full)
        gam_full = float(np.linalg.norm(r_full))
        if not math.isfinite(gam_full) or gam_full <= 0.0 or (gam_full / math.sqrt(n)) < float(cfg.min_gamma_per_sqrt_n):
            base_res["w"] = 0.0
            base_res["skip_reason"] = "rank_truncated_below_noise"
            return base_res
        pi_y_full = y_mat - qb_full @ (qb_full.T @ y_mat)
        if perm_shuf is not None:
            pi_y_full = pi_y_full[perm_shuf]
        num_full = pi_y_full.T @ r_full
        rad_full = eps_n / gam_full
        dh_full = num_full / (gam_full * gam_full)
        dh_full_norm = float(np.linalg.norm(dh_full))
        e_fit_full_norm = float(np.linalg.norm(pi_y_full - np.outer(r_full, dh_full), ord="fro"))
        if not (math.isfinite(dh_full_norm) and math.isfinite(e_fit_full_norm)):
            base_res["w"] = 0.0
            base_res["skip_reason"] = "nonfinite"
            return base_res
        if cfg.check_residual_compat and (e_fit_full_norm > eps_n or dh_full_norm > math.sqrt(2.0) + rad_full):
            base_res["w"] = 0.0
            base_res["skip_reason"] = "rank_truncated_residual_exceeded"
            return base_res
        if float(np.linalg.norm(num_full)) <= eps_n * gam_full:
            base_res["w"] = 0.0
            base_res["skip_reason"] = "rank_truncated_below_noise"
            return base_res
        w_full = c_ab * min(2.0, max(0.0, dh_full_norm - rad_full) ** 2)
        if w_full < w_val:
            w_val = float(w_full)
            base_res["rank_effective"] = rank_full_used
            base_res["used_full_projection"] = True
            base_res["gamma"] = gam_full
            base_res["gamma_per_sqrt_n"] = gam_full / math.sqrt(n)
            base_res["radius"] = rad_full
            base_res["delta_hat_norm"] = dh_full_norm
            base_res["e_fit_norm"] = e_fit_full_norm
            if return_vector:
                nz_full = np.flatnonzero(np.abs(dh_full) > 1e-12)
                base_res["delta_hat_sparse"] = {int(union_ids[k_i]): float(dh_full[k_i]) for k_i in nz_full}

    base_res["w"] = float(w_val)
    base_res["skip_reason"] = "ok"
    return base_res


def _dp_group_table_and_risk(
    *,
    log_omega: np.ndarray,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    k_eff: int,
    m_vec: np.ndarray | None = None,
    forced_on: Sequence[int] = (),
    forced_off: Sequence[int] = (),
) -> dict[str, Any]:
    """Exact O(kM) log-space backward DP for partition weight, D(S), additive Rbar(S), and sum(s_i)."""
    n_m = int(log_omega.shape[0])
    on_set = set(int(x) for x in forced_on)
    off_set = set(int(x) for x in forced_off)
    if on_set & off_set:
        return {
            "feasible": False, "logW": _NEG_INF, "d_exp": 0.0, "rbar_exp": 0.0, "s_exp": 0.0, "p_take": None
        }

    s_arr = m_vec if m_vec is not None else np.zeros((n_m,), dtype=np.float64)
    log_w = np.full((n_m + 1, k_eff + 1), _NEG_INF, dtype=np.float64)
    d_exp = np.zeros((n_m + 1, k_eff + 1), dtype=np.float64)
    rbar_exp = np.zeros((n_m + 1, k_eff + 1), dtype=np.float64)
    s_exp = np.zeros((n_m + 1, k_eff + 1), dtype=np.float64)
    p_take = np.zeros((n_m, k_eff + 1), dtype=np.float64)
    log_w[n_m, 0] = 0.0

    for j in range(n_m - 1, -1, -1):
        a0 = 0.0 if j in on_set else 1.0
        a1 = 0.0 if j in off_set else 1.0
        lw_j = float(log_omega[j])
        b_j = float(b_vec[j])
        c_j = float(c_vec[j])
        s_j = float(s_arr[j])

        max_l = min(k_eff, n_m - j)
        for l_rem in range(0, max_l + 1):
            lw_skip = float(log_w[j + 1, l_rem]) if a0 > 0.0 else _NEG_INF
            lw_pick = (lw_j + float(log_w[j + 1, l_rem - 1])) if (a1 > 0.0 and l_rem >= 1) else _NEG_INF
            lw_tot = _logaddexp(lw_skip, lw_pick)
            log_w[j, l_rem] = lw_tot
            if lw_tot <= -1e290:
                p_take[j, l_rem] = 0.0
                d_exp[j, l_rem] = 0.0
                rbar_exp[j, l_rem] = 0.0
                s_exp[j, l_rem] = 0.0
                continue
            if lw_pick <= -1e290:
                pt = 0.0
            elif lw_skip <= -1e290:
                pt = 1.0
            else:
                pt = math.exp(min(0.0, lw_pick - lw_tot))
            p_take[j, l_rem] = pt
            d_exp[j, l_rem] = (1.0 - pt) * float(d_exp[j + 1, l_rem]) + (
                pt * (b_j + c_j * float(d_exp[j + 1, l_rem - 1])) if l_rem >= 1 else 0.0
            )
            rbar_exp[j, l_rem] = (1.0 - pt) * float(rbar_exp[j + 1, l_rem]) + (
                pt * (b_j + float(rbar_exp[j + 1, l_rem - 1])) if l_rem >= 1 else 0.0
            )
            s_exp[j, l_rem] = (1.0 - pt) * float(s_exp[j + 1, l_rem]) + (
                pt * (s_j + float(s_exp[j + 1, l_rem - 1])) if l_rem >= 1 else 0.0
            )

    root_lw = float(log_w[0, k_eff])
    feasible = root_lw > -1e290
    return {
        "feasible": feasible,
        "logW": root_lw,
        "d_exp": float(d_exp[0, k_eff]) if feasible else 0.0,
        "rbar_exp": float(rbar_exp[0, k_eff]) if feasible else 0.0,
        "s_exp": float(s_exp[0, k_eff]) if feasible else 0.0,
        "p_take": p_take,
    }


def _sample_from_dp_table(
    *,
    p_take: np.ndarray,
    k_eff: int,
    n_m: int,
    generator: torch.Generator | None,
    device: torch.device,
    uniforms: Sequence[float] | None = None,
) -> list[int]:
    """Sample exact size-k_eff local indices without bias from backward DP probabilities."""
    if k_eff <= 0:
        return []
    picked: list[int] = []
    rem = int(k_eff)
    u_vals = (torch.rand((n_m,), generator=generator, device=device, dtype=torch.float64).tolist()
              if uniforms is None else uniforms)
    for j in range(n_m):
        if rem <= 0:
            break
        pt = float(p_take[j, rem])
        if pt >= 1.0 or (pt > 0.0 and u_vals[j] < pt):
            picked.append(j)
            rem -= 1
    if rem != 0:
        raise RuntimeError(f"DP sampling invariant violated: remaining={rem} after {n_m} slots")
    return picked


def _exact_kl_vs_cp(
    *,
    kl_vs_p0: float,
    exp_rbar_q: float,
    exp_s_q: float,
    log_z_p0: float,
    log_z_cp: float,
    tau: float,
    tau_ref: float,
    lam: float,
) -> float:
    """Exact KL(Q || CP(tau_ref)) = KL(Q || P_0) + (1/tau - 1/tau_ref)E_Q[sum s_i] - lam*E_Q[Rbar] + logZ_CP - logZ_0."""
    val = (
        float(kl_vs_p0)
        + (1.0 / float(tau) - 1.0 / float(tau_ref)) * float(exp_s_q)
        - float(lam) * float(exp_rbar_q)
        + (float(log_z_cp) - float(log_z_p0))
    )
    return max(0.0, val)


def _delay_branch(
    *, mass: float, log_src: float, log_dst: float, risk_src: float, risk_dst: float,
    theta: float, cfg: PCDConfig, enabled: bool = True,
) -> dict[str, Any]:
    """Conditional binary KL projection within fixed L membership, i1 -> i0."""
    norm = _logaddexp(log_src, log_dst)
    log_rho = log_src - norm if log_src > -1e290 else _NEG_INF
    log_rest = log_dst - norm if log_dst > -1e290 else _NEG_INF
    rho = math.exp(min(0.0, log_rho))
    rest = math.exp(min(0.0, log_rest))
    eligible = enabled and mass > 0.0 and 0.0 < rho < 1.0 and rest > 0.0
    z, complement = rho, rest
    proposed = 0.0
    if not enabled:
        reason = "insufficient_slack"
    elif not eligible:
        reason = "missing_group_c_or_f"
    elif theta <= 0.0:
        reason = "zero_theta"
    else:
        den = _logaddexp(log_rest, log_rho - theta)
        candidate = math.exp(min(0.0, log_rho - theta - den))
        proposed = mass * max(0.0, rho - candidate)
        reason = "ok"
        if cfg.enforce_risk_constraint and max(risk_dst, risk_src) != 0.0:
            if abs(risk_src - risk_dst) < cfg.risk_sign_tol:
                reason = "risk_sign_ambiguous"
            elif risk_dst > risk_src:
                reason = "risk_guard_blocked"
        if reason == "ok":
            z, complement = candidate, math.exp(min(0.0, log_rest - den))
    return dict(rho=rho, rest=rest, z=z, complement=complement, eligible=eligible,
                proposed=proposed, d=mass * max(0.0, rho - z), reason=reason,
                kl=mass * _bernoulli_kl(z, rho) if reason == "ok" else 0.0)


def solve_pcd_group_weights(
    *,
    log_w_c: float,
    log_w_f: float,
    log_w_ac: float,
    d_c: float,
    d_f: float,
    d_ac: float,
    rbar_c: float = 0.0,
    rbar_f: float = 0.0,
    rbar_ac: float = 0.0,
    s_c: float = 0.0,
    s_f: float = 0.0,
    s_ac: float = 0.0,
    ell_l: float,
    eta_t: float,
    beta: float,
    w: float,
    cfg: PCDConfig,
) -> dict[str, Any]:
    """Solve Theorem 1 (exploration floor) and Theorems 5–7 (delay Q_z) in log-odds space."""
    feas_ac = log_w_ac > -1e290

    log_w_a = _logaddexp(log_w_c, log_w_f)
    log_w_tot = _logaddexp(log_w_a, log_w_ac)
    if log_w_tot <= -1e290:
        raise ValueError("No feasible subset exists in any group")

    p_0 = math.exp(min(0.0, log_w_a - log_w_tot)) if log_w_a > -1e290 else 0.0
    one_minus_p0 = math.exp(min(0.0, log_w_ac - log_w_tot)) if feas_ac else 0.0

    # Step 1: Exploration floor (Theorem 1)
    if log_w_a > -1e290 and feas_ac:
        floor_target = float(eta_t) * float(ell_l)
        p = max(p_0, floor_target)
        floor_active = p > p_0 + 1e-15
        kl_floor = _bernoulli_kl(p, p_0) if floor_active else 0.0
        tv_floor = max(0.0, p - p_0)
    else:
        p = p_0
        floor_active = False
        kl_floor = 0.0
        tv_floor = 0.0
    one_minus_p = max(0.0, 1.0 - p) if floor_active else one_minus_p0

    # Step 2: Precedence delay Q_z (Theorems 5–7)
    theta = float(beta) * float(w)
    branch = _delay_branch(mass=p, log_src=log_w_c, log_dst=log_w_f,
                           risk_src=d_c, risk_dst=d_f, theta=theta, cfg=cfg)
    rho, one_minus_rho = branch["rho"], branch["rest"]
    z_star, one_minus_z = branch["z"], branch["complement"]
    d_shift, kl_delay = branch["d"], branch["kl"]

    d_a = rho * d_c + one_minus_rho * d_f
    exp_d_p0 = p_0 * d_a + one_minus_p0 * d_ac
    exp_d_p = p * d_a + one_minus_p * d_ac
    exp_d_q = p * (z_star * d_c + one_minus_z * d_f) + one_minus_p * d_ac

    rbar_a = rho * rbar_c + one_minus_rho * rbar_f
    exp_rbar_p0 = p_0 * rbar_a + one_minus_p0 * rbar_ac
    exp_rbar_q = p * (z_star * rbar_c + one_minus_z * rbar_f) + one_minus_p * rbar_ac
    exp_s_q = p * (z_star * s_c + one_minus_z * s_f) + one_minus_p * s_ac

    return {
        "p_0": float(p_0),
        "p": float(p),
        "one_minus_p": float(one_minus_p),
        "rho": float(rho),
        "z_star": float(z_star),
        "one_minus_z": float(one_minus_z),
        "theta": float(theta),
        "d": float(d_shift),
        "kl_floor": float(kl_floor),
        "kl_delay": float(kl_delay),
        "kl_vs_p0": float(kl_floor + kl_delay),
        "tv_floor": float(tv_floor),
        "tv_delay": float(d_shift),
        "floor_active": bool(floor_active),
        "delay_eligible": bool(branch["eligible"]),
        "delay_active": bool(d_shift > 0.0),
        "delay_reason": branch["reason"],
        "proposed_d1": branch["proposed"],
        "exp_D_P0": float(exp_d_p0),
        "exp_D_P": float(exp_d_p),
        "exp_D_Q": float(exp_d_q),
        "exp_rbar_P0": float(exp_rbar_p0),
        "exp_rbar_Q": float(exp_rbar_q),
        "exp_s_Q": float(exp_s_q),
        "prob_C": float(p * z_star),
        "prob_F": float(p * one_minus_z),
        "prob_Ac": float(one_minus_p),
        "logW_tot": float(log_w_tot),
    }


def _extend_four_group(
    sol: dict[str, Any], dp_01: dict[str, Any], dp_00: dict[str, Any],
    *, slack: bool, cfg: PCDConfig, theta0: float | None = None,
) -> dict[str, Any]:
    """Split A^c, keeping P(L), the 11 -> 10 solution and within-group laws fixed."""
    mass = sol["one_minus_p"]
    if theta0 is None:
        theta0 = sol["theta"]
    zero = _delay_branch(
        mass=mass, log_src=dp_01["logW"], log_dst=dp_00["logW"],
        risk_src=dp_01["d_exp"], risk_dst=dp_00["d_exp"],
        theta=theta0, cfg=cfg, enabled=slack,
    )
    d0, d1 = zero["d"], sol["d"]
    result = dict(sol, d0=d0, d1=d1, proposed_d0=zero["proposed"], theta0=theta0,
                  D01=dp_01["d_exp"], D00=dp_00["d_exp"],
                  rho0=zero["rho"], z0=zero["z"],
                  prob_01=mass * zero["z"], prob_00=mass * zero["complement"],
                  eligible0=zero["eligible"], eligible1=sol["delay_eligible"],
                  reason0=zero["reason"], reason1=sol["delay_reason"],
                  delay_eligible=zero["eligible"] or sol["delay_eligible"],
                  delay_active=d0 + d1 > 0.0, tv_delay=d0 + d1,
                  kl_delay=sol["kl_delay"] + zero["kl"],
                  kl_vs_p0=sol["kl_vs_p0"] + zero["kl"])
    # Legacy d, rho, z_star still refer to C=11. TV includes both disjoint transfers.
    for key, moment in (("exp_D_Q", "d_exp"), ("exp_rbar_Q", "rbar_exp"), ("exp_s_Q", "s_exp")):
        result[key] += d0 * (dp_00[moment] - dp_01[moment])
    for i in (0, 1):
        reason = result[f"reason{i}"]
        result[f"attempt{i}"] = result[f"eligible{i}"] and (sol["theta"] if i else theta0) > 0.0
        result[f"stop_blocked{i}"] = reason == "risk_guard_blocked"
        result[f"ambiguous{i}"] = reason == "risk_sign_ambiguous"
    if result["delay_active"]:
        result["delay_reason"] = "ok"
    elif not result["eligible1"] or result["attempt0"]:
        result["delay_reason"] = result["reason0"]
    return result


def solve_pcd_wide_simplex_prop4(
    *,
    log_omega: np.ndarray,
    b_vec: np.ndarray,
    c_vec: np.ndarray,
    idx_l: int,
    idx_r: int,
    p: float,
    theta: float,
    m_vec: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact Proposition 4 wide-simplex solver U_alpha for k=2 (theory ablation §9.2)."""
    n_m = int(log_omega.shape[0])
    s_arr = m_vec if m_vec is not None else np.zeros((n_m,), dtype=np.float64)

    subsets_a: list[tuple[int, int]] = []
    logw_a, d_a, rbar_a, s_a, is_c_a = [], [], [], [], []
    subsets_ac: list[tuple[int, int]] = []
    logw_ac, d_ac, rbar_ac, s_ac = [], [], [], []

    for i in range(n_m):
        for j in range(i + 1, n_m):
            lw = float(log_omega[i] + log_omega[j])
            d_val = float(b_vec[i] + c_vec[i] * b_vec[j])
            rb_val = float(b_vec[i] + b_vec[j])
            sv_val = float(s_arr[i] + s_arr[j])
            if i == idx_l or j == idx_l:
                subsets_a.append((i, j))
                logw_a.append(lw)
                d_a.append(d_val)
                rbar_a.append(rb_val)
                s_a.append(sv_val)
                is_c_a.append(1.0 if (i == idx_l and j == idx_r) or (j == idx_l and i == idx_r) else 0.0)
            else:
                subsets_ac.append((i, j))
                logw_ac.append(lw)
                d_ac.append(d_val)
                rbar_ac.append(rb_val)
                s_ac.append(sv_val)

    def _softmax_log(arr: np.ndarray) -> np.ndarray:
        mx = float(np.max(arr))
        ex = np.exp(arr - mx)
        return ex / float(np.sum(ex))

    lw_a_arr = np.asarray(logw_a, dtype=np.float64)
    d_a_arr = np.asarray(d_a, dtype=np.float64)
    rb_a_arr = np.asarray(rbar_a, dtype=np.float64)
    s_a_arr = np.asarray(s_a, dtype=np.float64)
    c_a_arr = np.asarray(is_c_a, dtype=np.float64)
    p_a_base = _softmax_log(lw_a_arr) if lw_a_arr.size else np.empty((0,), dtype=np.float64)

    lw_ac_arr = np.asarray(logw_ac, dtype=np.float64)
    d_ac_arr = np.asarray(d_ac, dtype=np.float64)
    rb_ac_arr = np.asarray(rbar_ac, dtype=np.float64)
    s_ac_arr = np.asarray(s_ac, dtype=np.float64)
    p_ac_base = _softmax_log(lw_ac_arr) if lw_ac_arr.size else np.empty((0,), dtype=np.float64)

    exp_d_p = (p * float(np.dot(p_a_base, d_a_arr)) if p_a_base.size else 0.0) + (
        (1.0 - p) * float(np.dot(p_ac_base, d_ac_arr)) if p_ac_base.size else 0.0
    )

    def _eval_alpha(alpha: float) -> tuple[float, np.ndarray, np.ndarray]:
        ua = _softmax_log(lw_a_arr - theta * c_a_arr - alpha * d_a_arr) if lw_a_arr.size else p_a_base
        uac = _softmax_log(lw_ac_arr - alpha * d_ac_arr) if lw_ac_arr.size else p_ac_base
        ed = (p * float(np.dot(ua, d_a_arr)) if ua.size else 0.0) + (
            (1.0 - p) * float(np.dot(uac, d_ac_arr)) if uac.size else 0.0
        )
        return ed, ua, uac

    ed0, ua0, uac0 = _eval_alpha(0.0)
    if ed0 <= exp_d_p + 1e-13:
        alpha_star, ua_star, uac_star, ed_star = 0.0, ua0, uac0, ed0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            ed_hi, _, _ = _eval_alpha(hi)
            if ed_hi <= exp_d_p:
                break
            hi *= 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            ed_mid, _, _ = _eval_alpha(mid)
            if ed_mid > exp_d_p:
                lo = mid
            else:
                hi = mid
        alpha_star = 0.5 * (lo + hi)
        ed_star, ua_star, uac_star = _eval_alpha(alpha_star)

    prob_c_p = p * float(np.dot(p_a_base, c_a_arr)) if p_a_base.size else 0.0
    prob_c_u = p * float(np.dot(ua_star, c_a_arr)) if ua_star.size else 0.0
    kl_a = float(np.sum(ua_star * np.log(np.maximum(ua_star, 1e-300) / np.maximum(p_a_base, 1e-300)))) if ua_star.size else 0.0
    kl_ac = float(np.sum(uac_star * np.log(np.maximum(uac_star, 1e-300) / np.maximum(p_ac_base, 1e-300)))) if uac_star.size else 0.0
    tv_u_p = 0.5 * (
        (p * float(np.sum(np.abs(ua_star - p_a_base))) if ua_star.size else 0.0)
        + ((1.0 - p) * float(np.sum(np.abs(uac_star - p_ac_base))) if uac_star.size else 0.0)
    )
    exp_rbar_u = (p * float(np.dot(ua_star, rb_a_arr)) if ua_star.size else 0.0) + (
        (1.0 - p) * float(np.dot(uac_star, rb_ac_arr)) if uac_star.size else 0.0
    )
    exp_s_u = (p * float(np.dot(ua_star, s_a_arr)) if ua_star.size else 0.0) + (
        (1.0 - p) * float(np.dot(uac_star, s_ac_arr)) if uac_star.size else 0.0
    )

    return {
        "alpha_star": float(alpha_star),
        "subsets_a": subsets_a,
        "p_a_base": p_a_base,
        "probs_a": ua_star,
        "subsets_ac": subsets_ac,
        "p_ac_base": p_ac_base,
        "probs_ac": uac_star,
        "prob_C_P": float(prob_c_p),
        "prob_C_U": float(prob_c_u),
        "d_C_shift": float(prob_c_p - prob_c_u),
        "tv_vs_P": float(tv_u_p),
        "kl_vs_P": float(p * kl_a + (1.0 - p) * kl_ac),
        "exp_D_P": float(exp_d_p),
        "exp_D_U": float(ed_star),
        "exp_rbar_U": float(exp_rbar_u),
        "exp_s_U": float(exp_s_u),
    }


@torch.no_grad()
def select_pcd_positions_batch(
    *,
    max_prob: torch.Tensor,
    sample_probs: torch.Tensor,
    gen_tokens: torch.Tensor,
    gen_mask: torch.Tensor,
    role_table: RoleLookupTable,
    k_per_row: int | Sequence[int] | torch.Tensor,
    step_idx: int,
    total_steps: int,
    history_buffer: PCDHistoryBuffer | None = None,
    block_index: int = 0,
    exposure_scope: str = "full_canvas",
    config: PCDConfig | None = None,
    boundary_pos_override: torch.Tensor | Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    shuffle_seed_base: int = 0,
    return_distributions: bool = False,
    score_only: bool = False,
) -> dict[str, Any]:
    """In score_only mode compute the four-group law without drawing any positions."""
    t0 = time.perf_counter()
    cfg = config if config is not None else PCDConfig()
    four = cfg.solver_mode in FOUR_MODES
    paired = cfg.solver_mode in PAIRED_MODES
    future = cfg.solver_mode in completion.MODES
    if future and history_buffer is None:
        raise ValueError("Completion modes require per-draw PCD history")
    if score_only and not four:
        raise ValueError("score_only requires solver_mode='four_group'")
    dev = gen_tokens.device
    bsz, _ = gen_tokens.shape
    # Fixed allocation per row and step: group, transfer, original and replacement
    # subset draws. Neither STOP nor a transfer can advance a neighbour's stream.
    width = gen_tokens.shape[1]
    tape = (torch.rand((bsz, 2 + 2 * width), generator=generator,
                       device=dev, dtype=torch.float64).tolist()
            if paired and not score_only else None)
    mask_b = gen_mask.bool()
    tbl = role_table.to(dev)

    if isinstance(k_per_row, int):
        k_vec = torch.full((bsz,), int(k_per_row), dtype=torch.long, device=dev)
    elif isinstance(k_per_row, torch.Tensor):
        k_vec = k_per_row.to(device=dev, dtype=torch.long)
    else:
        k_vec = torch.tensor([int(v) for v in k_per_row], dtype=torch.long, device=dev)

    sig = compute_rcd_role_signals(sample_probs, tbl)
    exp = compute_rcd_exposure(
        gen_tokens,
        mask_b,
        sig["e"],
        sig["ell"],
        tbl,
        boundary_pos_override=boundary_pos_override,
    )

    n_m_vec = mask_b.sum(dim=1)
    k_eff_vec = torch.minimum(k_vec.clamp_min(0), n_m_vec)
    if four and bool(((k_eff_vec != 2) & (k_eff_vec < n_m_vec) & (k_eff_vec > 0)).any()):
        raise ValueError("four_group requires a fixed k=2 schedule")
    b_pos = exp["boundary_pos"]
    e_full = sig["e"].double()
    ell_full = sig["ell"].double()
    m_full = max_prob.double()
    b_full = exp["r"].double()

    role_ids_np = tbl.role_ids.detach().cpu().numpy()
    eta_t = cfg.effective_eta(step_idx)
    beta_t = cfg.effective_beta()
    has_next_step = int(step_idx) < int(total_steps) - 1

    if history_buffer is not None:
        if history_buffer.batch_size != bsz:
            raise ValueError(f"history_buffer batch_size={history_buffer.batch_size} != bsz={bsz}")
        for r in range(bsz):
            history_buffer.push_step(
                row_idx=r,
                step_idx=int(step_idx),
                block_index=int(block_index),
                boundary_pos=int(b_pos[r].item()),
                mask_row=mask_b[r],
                sample_probs_row=sample_probs[r],
            )

    selected_mask = torch.zeros_like(mask_b, dtype=torch.bool)
    selected_idx_list: list[torch.Tensor] = [torch.empty((0,), dtype=torch.long, device=dev) for _ in range(bsz)]

    float_keys = (
        "p_0", "p", "rho", "z_star", "w", "d", "theta",
        "d_C", "d_F", "d_Ac", "exp_D_P0", "exp_D_P", "exp_D_Q",
        "exp_rbar_P0", "exp_rbar_Q", "exp_s_Q", "kl_floor", "kl_delay", "kl_vs_p0", "kl_vs_cp",
        "tv_floor", "tv_delay", "c_ab", "delta_hat_norm", "e_fit_norm", "eps_n",
        "gamma", "gamma_per_sqrt_n", "radius", "ell_L", "e_R",
    )
    if four:
        float_keys += _FOUR_FLOATS
    if paired:
        float_keys += ("w0", "theta0")
    if future:
        float_keys += completion.FIELDS
    stat_tensors: dict[str, torch.Tensor] = {
        k: torch.zeros((bsz,), dtype=torch.float64, device=dev) for k in float_keys
    }
    stat_tensors["lead_L"] = torch.full((bsz,), -1, dtype=torch.long, device=dev)
    stat_tensors["right_R"] = torch.full((bsz,), -1, dtype=torch.long, device=dev)
    stat_tensors["n_hist"] = torch.zeros((bsz,), dtype=torch.long, device=dev)
    stat_tensors["rank_z"] = torch.zeros((bsz,), dtype=torch.long, device=dev)
    stat_tensors["floor_active"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["delay_eligible"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["delay_active"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["selected_C"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["near_rank_threshold"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stat_tensors["nonfinite_flag"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    if four:
        for key in _FOUR_FLAGS + (_PAIRED_FLAGS if paired else ()):
            stat_tensors[key] = torch.zeros((bsz,), dtype=torch.bool, device=dev)

    skip_reasons: list[str] = ["ok" for _ in range(bsz)]
    row_details: list[dict[str, Any] | None] | None = (
        [None for _ in range(bsz)] if return_distributions else None
    )

    for r in range(bsz):
        coins = tape[r] if tape is not None else None
        original = coins[2:2+width] if coins is not None else None
        n_m = int(n_m_vec[r].item())
        k_eff = int(k_eff_vec[r].item())
        b_r = int(b_pos[r].item())
        if k_eff <= 0 or n_m <= 0:
            skip_reasons[r] = "trivial_k0"
            continue

        mask_pos_t = torch.where(mask_b[r])[0]
        mask_pos_np = mask_pos_t.detach().cpu().numpy()

        inputs_finite = bool(
            torch.isfinite(m_full[r, mask_pos_t]).all().item()
            and torch.isfinite(b_full[r, mask_pos_t]).all().item()
            and torch.isfinite(e_full[r, mask_pos_t]).all().item()
            and torch.isfinite(ell_full[r, mask_pos_t]).all().item()
            and torch.isfinite(sample_probs[r, mask_pos_t]).all().item()
        )
        if not inputs_finite:
            stat_tensors["nonfinite_flag"][r] = True
            skip_reasons[r] = "nonfinite"
            if not score_only:
                abs_sel = mask_pos_t[:k_eff]
                selected_mask[r, abs_sel] = True
                selected_idx_list[r] = abs_sel
            continue

        if k_eff >= n_m:
            if not score_only:
                selected_mask[r, mask_pos_t] = True
                selected_idx_list[r] = mask_pos_t
            skip_reasons[r] = "trivial_k_ge_m"
            b_arr = b_full[r, mask_pos_t].detach().cpu().numpy()
            e_arr = e_full[r, mask_pos_t].detach().cpu().numpy()
            m_arr = m_full[r, mask_pos_t].detach().cpu().numpy()
            rexact = 0.0
            surv = 1.0
            for j_i in range(n_m):
                rexact += float(b_arr[j_i]) * surv
                surv *= max(0.0, min(1.0, 1.0 - float(e_arr[j_i])))
            rbar = float(np.sum(b_arr))
            s_sum = float(np.sum(m_arr))
            stat_tensors["exp_D_P0"][r] = rexact
            stat_tensors["exp_D_P"][r] = rexact
            stat_tensors["exp_D_Q"][r] = rexact
            stat_tensors["exp_rbar_P0"][r] = rbar
            stat_tensors["exp_rbar_Q"][r] = rbar
            stat_tensors["exp_s_Q"][r] = s_sum
            if row_details is not None:
                row_details[r] = {
                    "mode": "1group",
                    "mask_pos": mask_pos_np.tolist(),
                    "picked_loc": [] if score_only else list(range(n_m)),
                }
            continue

        m_arr = m_full[r, mask_pos_t].detach().cpu().numpy()
        b_arr = b_full[r, mask_pos_t].detach().cpu().numpy()
        e_arr = e_full[r, mask_pos_t].detach().cpu().numpy()
        ell_arr = ell_full[r, mask_pos_t].detach().cpu().numpy()
        c_arr = np.clip(1.0 - e_arr, 0.0, 1.0)
        log_omega = m_arr / float(cfg.tau) - float(cfg.lam) * b_arr
        log_omega_cp = m_arr / float(cfg.tau_ref)

        before_b_local = np.flatnonzero(mask_pos_np < b_r)
        if before_b_local.size == 0:
            dp0 = _dp_group_table_and_risk(
                log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr
            )
            dp_cp = _dp_group_table_and_risk(
                log_omega=log_omega_cp, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr
            )
            picked_loc = [] if score_only else _sample_from_dp_table(
                p_take=dp0["p_take"], k_eff=k_eff, n_m=n_m, generator=generator, device=dev,
                uniforms=original,
            )
            abs_sel = mask_pos_t[torch.tensor(picked_loc, dtype=torch.long, device=dev)]
            selected_mask[r, abs_sel] = True
            selected_idx_list[r] = abs_sel
            skip_reasons[r] = "no_L_before_B"
            stat_tensors["exp_D_P0"][r] = dp0["d_exp"]
            stat_tensors["exp_D_P"][r] = dp0["d_exp"]
            stat_tensors["exp_D_Q"][r] = dp0["d_exp"]
            stat_tensors["exp_rbar_P0"][r] = dp0["rbar_exp"]
            stat_tensors["exp_rbar_Q"][r] = dp0["rbar_exp"]
            stat_tensors["exp_s_Q"][r] = dp0["s_exp"]
            stat_tensors["kl_vs_cp"][r] = _exact_kl_vs_cp(
                kl_vs_p0=0.0,
                exp_rbar_q=dp0["rbar_exp"],
                exp_s_q=dp0["s_exp"],
                log_z_p0=dp0["logW"],
                log_z_cp=dp_cp["logW"],
                tau=cfg.tau,
                tau_ref=cfg.tau_ref,
                lam=cfg.lam,
            )
            if row_details is not None:
                row_details[r] = {"mode": "1group", "mask_pos": mask_pos_np.tolist(), "dp0": dp0, "picked_loc": picked_loc}
            continue

        idx_l_loc = int(before_b_local[0])
        abs_l = int(mask_pos_np[idx_l_loc])
        abs_r = abs_l + 1
        ell_l = float(ell_arr[idx_l_loc])
        stat_tensors["lead_L"][r] = abs_l
        stat_tensors["ell_L"][r] = ell_l
        eta_row = eta_t
        if future:
            current = history_buffer._rows[r][-1].sparse_probs[abs_l]
            novel_l = completion.novelty(current, role_ids_np, lexical=True)
            if cfg.solver_mode == "paired_frontier":
                eta_row = completion.adaptive_eta(eta_t, novel_l)
            stat_tensors["novel_l"][r] = novel_l
            stat_tensors["eta_row"][r] = eta_row

        has_r = (
            abs_r < b_r
            and idx_l_loc + 1 < n_m
            and int(mask_pos_np[idx_l_loc + 1]) == abs_r
        )
        idx_r_loc = idx_l_loc + 1 if has_r else -1
        if has_r:
            stat_tensors["right_R"][r] = abs_r
            stat_tensors["e_R"][r] = float(e_arr[idx_r_loc])

        can_delay_struct = bool(cfg.intervention_enable and k_eff >= 2 and has_r and has_next_step)

        if not can_delay_struct:
            dp_a = _dp_group_table_and_risk(
                log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr, forced_on=(idx_l_loc,)
            )
            dp_ac = _dp_group_table_and_risk(
                log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr, forced_off=(idx_l_loc,)
            )
            dp_cp = _dp_group_table_and_risk(
                log_omega=log_omega_cp, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr
            )
            sol = solve_pcd_group_weights(
                log_w_c=_NEG_INF,
                log_w_f=dp_a["logW"],
                log_w_ac=dp_ac["logW"],
                d_c=0.0,
                d_f=dp_a["d_exp"],
                d_ac=dp_ac["d_exp"],
                rbar_c=0.0,
                rbar_f=dp_a["rbar_exp"],
                rbar_ac=dp_ac["rbar_exp"],
                s_c=0.0,
                s_f=dp_a["s_exp"],
                s_ac=dp_ac["s_exp"],
                ell_l=ell_l,
                eta_t=eta_row,
                beta=0.0,
                w=0.0,
                cfg=cfg,
            )
            u_g = (0.0 if score_only else coins[0] if coins is not None
                   else float(torch.rand((), generator=generator, device=dev, dtype=torch.float64).item()))
            chosen_dp = dp_a if (sol["p"] > 0.0 and (sol["p"] >= 1.0 or u_g < sol["p"])) else dp_ac
            picked_loc = [] if score_only else _sample_from_dp_table(
                p_take=chosen_dp["p_take"], k_eff=k_eff, n_m=n_m, generator=generator, device=dev,
                uniforms=original,
            )
            abs_sel = mask_pos_t[torch.tensor(picked_loc, dtype=torch.long, device=dev)]
            selected_mask[r, abs_sel] = True
            selected_idx_list[r] = abs_sel

            if not cfg.intervention_enable:
                skip_reasons[r] = "intervention_disabled"
            elif k_eff < 2:
                skip_reasons[r] = "k_lt_2"
            elif not has_r:
                skip_reasons[r] = "no_R_open"
            else:
                skip_reasons[r] = "last_step"

            stat_tensors["p_0"][r] = sol["p_0"]
            stat_tensors["p"][r] = sol["p"]
            stat_tensors["floor_active"][r] = sol["floor_active"]
            stat_tensors["kl_floor"][r] = sol["kl_floor"]
            stat_tensors["kl_vs_p0"][r] = sol["kl_floor"]
            stat_tensors["tv_floor"][r] = sol["tv_floor"]
            stat_tensors["exp_D_P0"][r] = sol["exp_D_P0"]
            stat_tensors["exp_D_P"][r] = sol["exp_D_P"]
            stat_tensors["exp_D_Q"][r] = sol["exp_D_Q"]
            stat_tensors["exp_rbar_P0"][r] = sol["exp_rbar_P0"]
            stat_tensors["exp_rbar_Q"][r] = sol["exp_rbar_Q"]
            stat_tensors["exp_s_Q"][r] = sol["exp_s_Q"]
            stat_tensors["kl_vs_cp"][r] = _exact_kl_vs_cp(
                kl_vs_p0=sol["kl_vs_p0"],
                exp_rbar_q=sol["exp_rbar_Q"],
                exp_s_q=sol["exp_s_Q"],
                log_z_p0=sol["logW_tot"],
                log_z_cp=dp_cp["logW"],
                tau=cfg.tau,
                tau_ref=cfg.tau_ref,
                lam=cfg.lam,
            )
            if row_details is not None:
                row_details[r] = {
                    "mode": "2group",
                    "mask_pos": mask_pos_np.tolist(),
                    "dp_a": dp_a,
                    "dp_ac": dp_ac,
                    "sol": sol,
                    "picked_loc": picked_loc,
                }
            continue

        # 3-group DP (C, F, A^c)
        dp_c = _dp_group_table_and_risk(
            log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr, forced_on=(idx_l_loc, idx_r_loc)
        )
        dp_f = _dp_group_table_and_risk(
            log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr, forced_on=(idx_l_loc,), forced_off=(idx_r_loc,)
        )
        dp_ac = _dp_group_table_and_risk(
            log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr, forced_off=(idx_l_loc,)
        )
        dp_cp = _dp_group_table_and_risk(
            log_omega=log_omega_cp, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr
        )

        w_val = 0.0
        sig_reason = "ok"
        if beta_t <= 0.0 or cfg.signal_mode == "zero":
            sig_reason = "zero_beta" if beta_t <= 0.0 else "signal_zero"
        elif cfg.signal_mode == "ler":
            w_val = ell_l * float(e_arr[idx_r_loc])
        elif cfg.signal_mode == "const":
            w_val = float(cfg.const_signal_value)
        else:
            if history_buffer is not None and history_buffer._rows[r]:
                cur_entry = history_buffer._rows[r][-1]
                l_ids, l_probs = cur_entry.sparse_probs.get(
                    abs_l, (np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64))
                )
            else:
                p_l_t = sample_probs[r, abs_l]
                nz_l = torch.where(p_l_t > 0.0)[0]
                l_ids = nz_l.detach().cpu().numpy().astype(np.int32)
                l_probs = p_l_t[nz_l].detach().cpu().numpy().astype(np.float64)

            top2 = select_top2_lex_ids(l_ids, l_probs, role_ids_np)
            if top2 is None:
                sig_reason = "fewer_than_2_lex"
            else:
                id_a, id_b, p_a, p_b = top2
                c_ab_val = (p_a * p_b) / (p_a + p_b)
                stat_tensors["c_ab"][r] = c_ab_val
                if cfg.signal_mode == "cab":
                    w_val = c_ab_val
                else:
                    if history_buffer is None:
                        sig_reason = "history_too_short"
                    else:
                        win = history_buffer.get_consecutive_window(
                            row_idx=r,
                            cur_step_idx=int(step_idx),
                            cur_block_index=int(block_index),
                            left_pos=abs_l,
                            right_pos=abs_r,
                            max_len=cfg.history_len,
                        )
                        est = estimate_conditional_contrast(
                            window=win,
                            left_pos=abs_l,
                            right_pos=abs_r,
                            id_a=id_a,
                            id_b=id_b,
                            p_a=p_a,
                            p_b=p_b,
                            cfg=cfg,
                            shuffle_seed=(int(shuffle_seed_base) * 1000003 + r * 1009 + int(step_idx)),
                        )
                        w_val = float(est["w"])
                        sig_reason = str(est["skip_reason"])
                        stat_tensors["delta_hat_norm"][r] = est["delta_hat_norm"]
                        stat_tensors["e_fit_norm"][r] = est["e_fit_norm"]
                        stat_tensors["eps_n"][r] = est["eps_n"]
                        stat_tensors["gamma"][r] = est["gamma"]
                        stat_tensors["gamma_per_sqrt_n"][r] = est["gamma_per_sqrt_n"]
                        if math.isfinite(est["radius"]):
                            stat_tensors["radius"][r] = est["radius"]
                        stat_tensors["n_hist"][r] = est["n_hist"]
                        stat_tensors["rank_z"][r] = est["rank_z"]
                        stat_tensors["near_rank_threshold"][r] = bool(est["near_rank_threshold"])
                        if sig_reason in ("nonfinite", "svd_failed"):
                            stat_tensors["nonfinite_flag"][r] = True

        sol = solve_pcd_group_weights(
            log_w_c=dp_c["logW"],
            log_w_f=dp_f["logW"],
            log_w_ac=dp_ac["logW"],
            d_c=dp_c["d_exp"],
            d_f=dp_f["d_exp"],
            d_ac=dp_ac["d_exp"],
            rbar_c=dp_c["rbar_exp"],
            rbar_f=dp_f["rbar_exp"],
            rbar_ac=dp_ac["rbar_exp"],
            s_c=dp_c["s_exp"],
            s_f=dp_f["s_exp"],
            s_ac=dp_ac["s_exp"],
            ell_l=ell_l,
            eta_t=eta_row,
            beta=beta_t,
            w=w_val,
            cfg=cfg,
        )

        if four:
            common = dict(log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff, m_vec=m_arr)
            dp_01 = _dp_group_table_and_risk(**common, forced_off=(idx_l_loc,), forced_on=(idx_r_loc,))
            dp_00 = _dp_group_table_and_risk(**common, forced_off=(idx_l_loc, idx_r_loc))
            # With M=4 a 00 move forces 11 next. Never spend mass on that move.
            slack = n_m >= 6 and step_idx + 2 < total_steps
            theta0 = None
            if paired:
                w0 = 0.0
                gain0 = 1.0
                if slack and cfg.solver_mode != "paired_partner":
                    rho0 = math.exp(min(0.0, dp_01["logW"] - _logaddexp(dp_01["logW"], dp_00["logW"])))
                    w0 = left_first_score(p=sol["p"], rho1=sol["rho"], rho0=rho0,
                        ell_l=ell_l, e_r=float(e_arr[idx_r_loc]), masks=n_m,
                        non_stop=future or cfg.solver_mode == "paired_nonstop")
                    if future:
                        entries = history_buffer.get_consecutive_window(
                            row_idx=r, cur_step_idx=int(step_idx), cur_block_index=int(block_index),
                            left_pos=abs_l, right_pos=abs_r, max_len=cfg.history_len)
                        w0, features = completion.completion_score(
                            cfg.solver_mode, entries, abs_r, role_ids_np, novel_l, w0,
                            p=sol["p"], rho0=rho0, rho1=sol["rho"], masks=n_m)
                        gain0 = features["gain0"]
                        for key, value in features.items():
                            stat_tensors[key][r] = value
                theta0 = beta_t * gain0 * w0
                stat_tensors["w0"][r] = w0
                stat_tensors["theta0"][r] = theta0
            sol = _extend_four_group(sol, dp_01, dp_00, cfg=cfg, slack=slack, theta0=theta0)
            for key in _FOUR_FLOATS + _FOUR_FLAGS:
                stat_tensors[key][r] = sol[key]

        used_wide = False
        if score_only:
            picked_loc = []
        elif coins is not None:
            # Maximal one-step coupling to the floor distribution. Move only
            # source i1, using an independent conditional draw in i0.
            u_g = coins[0]
            base_dp = (dp_c if u_g < sol["p"] * sol["rho"] else
                       dp_f if u_g < sol["p"] else dp_ac)
            picked_loc = _sample_from_dp_table(p_take=base_dp["p_take"], k_eff=k_eff,
                n_m=n_m, generator=generator, device=dev, uniforms=original)
            if idx_r_loc in picked_loc:
                i = int(idx_l_loc in picked_loc)
                stat_tensors[f"source{i}1"][r] = True
                source = sol["p"] * sol["rho"] if i else sol["one_minus_p"] * sol["rho0"]
                if source > 0.0 and coins[1] < sol[f"d{i}"] / source:
                    target = dp_f if i else dp_00
                    picked_loc = _sample_from_dp_table(p_take=target["p_take"], k_eff=k_eff,
                        n_m=n_m, generator=generator, device=dev, uniforms=coins[2+width:])
                    stat_tensors[f"moved{i}"][r] = True
        elif cfg.solver_mode == "wide_simplex" and k_eff == 2 and sol["delay_eligible"] and sol["theta"] > 0.0:
            used_wide = True
            ws = solve_pcd_wide_simplex_prop4(
                log_omega=log_omega,
                b_vec=b_arr,
                c_vec=c_arr,
                idx_l=idx_l_loc,
                idx_r=idx_r_loc,
                p=sol["p"],
                theta=sol["theta"],
                m_vec=m_arr,
            )
            u_g = float(torch.rand((), generator=generator, device=dev, dtype=torch.float64).item())
            if sol["p"] > 0.0 and (sol["p"] >= 1.0 or u_g < sol["p"]):
                probs_sub = ws["probs_a"]
                subs_list = ws["subsets_a"]
            else:
                probs_sub = ws["probs_ac"]
                subs_list = ws["subsets_ac"]
            u_s = float(torch.rand((), generator=generator, device=dev, dtype=torch.float64).item())
            cdf = np.cumsum(probs_sub)
            pick_idx = min(int(np.searchsorted(cdf, u_s, side="right")), len(subs_list) - 1)
            picked_loc = list(subs_list[pick_idx])
            sol["d"] = float(ws["d_C_shift"])
            sol["prob_C"] = float(ws["prob_C_U"])
            sol["prob_F"] = float(max(0.0, sol["p"] - ws["prob_C_U"]))
            sol["z_star"] = float(sol["prob_C"] / sol["p"]) if sol["p"] > 0.0 else sol["z_star"]
            sol["one_minus_z"] = float(1.0 - sol["z_star"])
            sol["kl_delay"] = float(ws["kl_vs_P"])
            sol["kl_vs_p0"] = float(sol["kl_floor"] + ws["kl_vs_P"])
            sol["tv_delay"] = float(ws["tv_vs_P"])
            sol["exp_D_Q"] = float(ws["exp_D_U"])
            sol["exp_rbar_Q"] = float(ws["exp_rbar_U"])
            sol["exp_s_Q"] = float(ws["exp_s_U"])
            sol["delay_active"] = bool(ws["tv_vs_P"] > 1e-12)
            sol["delay_reason"] = "ok" if sol["delay_active"] else "zero_shift"
        else:
            u_g = float(torch.rand((), generator=generator, device=dev, dtype=torch.float64).item())
            if u_g < sol["prob_C"] and dp_c["feasible"]:
                chosen_dp = dp_c
            elif u_g < sol["prob_C"] + sol["prob_F"] and dp_f["feasible"]:
                chosen_dp = dp_f
            elif four and sol["d0"] > 0.0:
                # If d0=0 use the original A^c table, including its RNG coupling.
                chosen_dp = dp_01 if u_g < sol["p"] + sol["prob_01"] else dp_00
            elif dp_ac["feasible"]:
                chosen_dp = dp_ac
            elif dp_f["feasible"]:
                chosen_dp = dp_f
            else:
                chosen_dp = dp_c
            picked_loc = _sample_from_dp_table(
                p_take=chosen_dp["p_take"], k_eff=k_eff, n_m=n_m, generator=generator, device=dev
            )

        abs_sel = mask_pos_t[torch.tensor(picked_loc, dtype=torch.long, device=dev)]
        selected_mask[r, abs_sel] = True
        selected_idx_list[r] = abs_sel
        in_c = (idx_l_loc in picked_loc) and (idx_r_loc in picked_loc)
        stat_tensors["selected_C"][r] = bool(in_c)

        if paired and (sol["delay_active"] or sol["attempt0"]):
            skip_reasons[r] = sol["delay_reason"]
        elif sig_reason != "ok":
            skip_reasons[r] = sig_reason
        elif not sol["delay_active"]:
            skip_reasons[r] = sol["delay_reason"]
        else:
            skip_reasons[r] = "ok"

        stat_tensors["p_0"][r] = sol["p_0"]
        stat_tensors["p"][r] = sol["p"]
        stat_tensors["rho"][r] = sol["rho"]
        stat_tensors["z_star"][r] = sol["z_star"]
        stat_tensors["w"][r] = w_val
        stat_tensors["d"][r] = sol["d"]
        stat_tensors["theta"][r] = sol["theta"]
        stat_tensors["d_C"][r] = dp_c["d_exp"]
        stat_tensors["d_F"][r] = dp_f["d_exp"]
        stat_tensors["d_Ac"][r] = dp_ac["d_exp"]
        stat_tensors["exp_D_P0"][r] = sol["exp_D_P0"]
        stat_tensors["exp_D_P"][r] = sol["exp_D_P"]
        stat_tensors["exp_D_Q"][r] = sol["exp_D_Q"]
        stat_tensors["exp_rbar_P0"][r] = sol["exp_rbar_P0"]
        stat_tensors["exp_rbar_Q"][r] = sol["exp_rbar_Q"]
        stat_tensors["exp_s_Q"][r] = sol["exp_s_Q"]
        stat_tensors["kl_floor"][r] = sol["kl_floor"]
        stat_tensors["kl_delay"][r] = sol["kl_delay"]
        stat_tensors["kl_vs_p0"][r] = sol["kl_vs_p0"]
        stat_tensors["tv_floor"][r] = sol["tv_floor"]
        stat_tensors["tv_delay"][r] = sol["tv_delay"]
        stat_tensors["floor_active"][r] = sol["floor_active"]
        stat_tensors["delay_eligible"][r] = sol["delay_eligible"]
        stat_tensors["delay_active"][r] = sol["delay_active"]
        stat_tensors["kl_vs_cp"][r] = _exact_kl_vs_cp(
            kl_vs_p0=sol["kl_vs_p0"],
            exp_rbar_q=sol["exp_rbar_Q"],
            exp_s_q=sol["exp_s_Q"],
            log_z_p0=sol["logW_tot"],
            log_z_cp=dp_cp["logW"],
            tau=cfg.tau,
            tau_ref=cfg.tau_ref,
            lam=cfg.lam,
        )

        if row_details is not None:
            row_details[r] = {
                "mode": "4group" if four else ("wide_simplex" if used_wide else "3group"),
                **({"dp_01": dp_01, "dp_00": dp_00, "signal_reason": sig_reason} if four else {}),
                "mask_pos": mask_pos_np.tolist(),
                "dp_c": dp_c,
                "dp_f": dp_f,
                "dp_ac": dp_ac,
                "sol": sol,
                "wide_simplex": ws if used_wide else None,
                "picked_loc": picked_loc,
            }

    for r in range(bsz):
        for fk in float_keys:
            if not bool(torch.isfinite(stat_tensors[fk][r]).item()):
                stat_tensors["nonfinite_flag"][r] = True
                skip_reasons[r] = "nonfinite"
                break

    step_ms = (time.perf_counter() - t0) * 1000.0
    hist_mem_bytes = history_buffer.estimate_memory_bytes() if history_buffer is not None else 0

    return {
        "selected_mask": selected_mask,
        "selected_idx": selected_idx_list,
        "boundary_pos": b_pos,
        "e": sig["e"],
        "ell": sig["ell"],
        "r": exp["r"],
        "metrics": stat_tensors,
        "skip_reasons": skip_reasons,
        "row_details": row_details,
        "step_ms": float(step_ms),
        "hist_mem_bytes": int(hist_mem_bytes),
        "exposure_scope": exposure_scope,
    }


class PCDTelemetryTracker:
    """Trajectory-level telemetry accumulator for PCD v0.3 rollouts."""

    def __init__(
        self,
        total_steps: int,
        role_table: RoleLookupTable,
        *,
        config: PCDConfig | None = None,
    ) -> None:
        self.total_steps = int(total_steps)
        self.role_table = role_table
        self.config = config if config is not None else PCDConfig()
        self.step_count = 0
        self.row_step_count = 0
        self.nonfinite_steps = 0
        self.near_rank_threshold_steps = 0
        self.hist_mem_bytes_peak = 0
        self.exposure_scope = "full_canvas"
        self.skip_reasons: Counter[str] = Counter()
        self.phase_stats: dict[str, dict[str, Any]] = {
            ph: {
                "n_rows": 0,
                "floor_active": 0,
                "delay_eligible": 0,
                "delay_active": 0,
                "event_C_active": 0,
                "sum_w": 0.0,
                "sum_d": 0.0,
                "sum_kl_floor": 0.0,
                "sum_kl_delay": 0.0,
                "sum_kl_vs_p0": 0.0,
                "sum_kl_vs_cp": 0.0,
                "sum_exp_rbar_Q": 0.0,
                "sum_exp_D_P0": 0.0,
                "sum_exp_D_P": 0.0,
                "sum_exp_D_Q": 0.0,
            }
            for ph in ("early", "mid", "late")
        }
        self._row_ever_delay_active: list[bool] = []
        self._row_ever_floor_active: list[bool] = []
        self._row_ever_event_C: list[bool] = []
        self._trace_rows: dict[str, list[Any]] = {
            "step_idx": [],
            "draw_idx": [],
            "block_index": [],
            "lead_L": [],
            "right_R": [],
            "n_hist": [],
            "p_0": [],
            "p": [],
            "rho": [],
            "z_star": [],
            "w": [],
            "d": [],
            "kl_floor": [],
            "kl_delay": [],
            "exp_D_P0": [],
            "exp_D_P": [],
            "exp_D_Q": [],
            "delay_active": [],
            "floor_active": [],
            "selected_C": [],
            "skip_reason": [],
        }
        self._extra_trace = (_FOUR_FLOATS + _FOUR_FLAGS + ("tv_delay", "d_C", "d_F")
                             if self.config.solver_mode in FOUR_MODES else ())
        if self.config.solver_mode in PAIRED_MODES:
            self._extra_trace += _PAIRED_FLAGS + _PAIRED_FLOATS
        if self.config.solver_mode in completion.MODES:
            self._extra_trace += completion.FIELDS
        self._trace_rows.update({key: [] for key in self._extra_trace})

    @torch.no_grad()
    def record_batch(
        self,
        *,
        step_idx: int,
        pcd_out: dict[str, Any],
        x0: torch.Tensor,
        gen_tokens: torch.Tensor,
        gen_mask: torch.Tensor,
        block_index: int | None = None,
    ) -> None:
        m = pcd_out["metrics"]
        bsz = int(gen_tokens.shape[0])
        if len(self._row_ever_delay_active) < bsz:
            pad = bsz - len(self._row_ever_delay_active)
            self._row_ever_delay_active.extend([False] * pad)
            self._row_ever_floor_active.extend([False] * pad)
            self._row_ever_event_C.extend([False] * pad)

        self.step_count += 1
        self.row_step_count += bsz
        self.hist_mem_bytes_peak = max(self.hist_mem_bytes_peak, int(pcd_out.get("hist_mem_bytes", 0)))
        self.exposure_scope = str(pcd_out.get("exposure_scope", self.exposure_scope))
        ph = _phase_name(step_idx, self.total_steps)
        ps = self.phase_stats[ph]
        blk = 0 if block_index is None else int(block_index)

        m_cpu: dict[str, list[Any]] = {
            k: m[k].detach().cpu().tolist()
            for k in (
                "delay_active", "floor_active", "delay_eligible", "selected_C",
                "nonfinite_flag", "near_rank_threshold",
                "lead_L", "right_R", "n_hist",
                "p_0", "p", "rho", "z_star", "w", "d",
                "kl_floor", "kl_delay", "kl_vs_p0", "kl_vs_cp",
                "exp_rbar_Q", "exp_D_P0", "exp_D_P", "exp_D_Q", *self._extra_trace,
            )
        }

        for r in range(bsz):
            reason = str(pcd_out["skip_reasons"][r])
            self.skip_reasons[reason] += 1
            d_act = bool(m_cpu["delay_active"][r])
            f_act = bool(m_cpu["floor_active"][r])
            d_elig = bool(m_cpu["delay_eligible"][r])
            sel_c = bool(m_cpu["selected_C"][r])
            ev_c = (m_cpu["d1"][r] > 0.0 if self._extra_trace else d_act) and sel_c
            if d_act:
                self._row_ever_delay_active[r] = True
            if f_act:
                self._row_ever_floor_active[r] = True
            if ev_c:
                self._row_ever_event_C[r] = True
            if bool(m_cpu["nonfinite_flag"][r]):
                self.nonfinite_steps += 1
            if bool(m_cpu["near_rank_threshold"][r]):
                self.near_rank_threshold_steps += 1

            ps["n_rows"] += 1
            ps["floor_active"] += int(f_act)
            ps["delay_eligible"] += int(d_elig)
            ps["delay_active"] += int(d_act)
            ps["event_C_active"] += int(ev_c)
            ps["sum_w"] += float(m_cpu["w"][r])
            ps["sum_d"] += float(m_cpu["d"][r])
            ps["sum_kl_floor"] += float(m_cpu["kl_floor"][r])
            ps["sum_kl_delay"] += float(m_cpu["kl_delay"][r])
            ps["sum_kl_vs_p0"] += float(m_cpu["kl_vs_p0"][r])
            ps["sum_kl_vs_cp"] += float(m_cpu["kl_vs_cp"][r])
            ps["sum_exp_rbar_Q"] += float(m_cpu["exp_rbar_Q"][r])
            ps["sum_exp_D_P0"] += float(m_cpu["exp_D_P0"][r])
            ps["sum_exp_D_P"] += float(m_cpu["exp_D_P"][r])
            ps["sum_exp_D_Q"] += float(m_cpu["exp_D_Q"][r])

            self._trace_rows["step_idx"].append(int(step_idx))
            self._trace_rows["draw_idx"].append(int(r))
            self._trace_rows["block_index"].append(blk)
            self._trace_rows["lead_L"].append(int(m_cpu["lead_L"][r]))
            self._trace_rows["right_R"].append(int(m_cpu["right_R"][r]))
            self._trace_rows["n_hist"].append(int(m_cpu["n_hist"][r]))
            self._trace_rows["p_0"].append(float(m_cpu["p_0"][r]))
            self._trace_rows["p"].append(float(m_cpu["p"][r]))
            self._trace_rows["rho"].append(float(m_cpu["rho"][r]))
            self._trace_rows["z_star"].append(float(m_cpu["z_star"][r]))
            self._trace_rows["w"].append(float(m_cpu["w"][r]))
            self._trace_rows["d"].append(float(m_cpu["d"][r]))
            self._trace_rows["kl_floor"].append(float(m_cpu["kl_floor"][r]))
            self._trace_rows["kl_delay"].append(float(m_cpu["kl_delay"][r]))
            self._trace_rows["exp_D_P0"].append(float(m_cpu["exp_D_P0"][r]))
            self._trace_rows["exp_D_P"].append(float(m_cpu["exp_D_P"][r]))
            self._trace_rows["exp_D_Q"].append(float(m_cpu["exp_D_Q"][r]))
            self._trace_rows["delay_active"].append(d_act)
            self._trace_rows["floor_active"].append(f_act)
            self._trace_rows["selected_C"].append(sel_c)
            self._trace_rows["skip_reason"].append(reason)
            for key in self._extra_trace:
                self._trace_rows[key].append(m_cpu[key][r])

    def summary(self) -> dict[str, Any]:
        n_traj = max(1, len(self._row_ever_delay_active))
        n_rows = max(1, self.row_step_count)
        d_vals = self._trace_rows["d"]
        w_vals = self._trace_rows["w"]
        return {
            "telemetry_type": "pcd",
            "pcd_version": PCD_VERSION,
            "pcd_config_hash": self.config.config_hash(),
            **({f"sum_{key}_per_trajectory": sum(self._trace_rows[key]) / n_traj
                for key in ("d0", "d1", "tv_delay")} if self._extra_trace else {}),
            "exposure_scope": self.exposure_scope,
            "step_count": int(self.step_count),
            "row_step_count": int(self.row_step_count),
            "n_trajectories": int(len(self._row_ever_delay_active)),
            "pcd_nonfinite_steps": int(self.nonfinite_steps),
            "near_rank_threshold_steps": int(self.near_rank_threshold_steps),
            "hist_mem_bytes_peak": int(self.hist_mem_bytes_peak),
            "p_E_delay_trajectory": float(sum(self._row_ever_delay_active) / n_traj),
            "p_E_floor_trajectory": float(sum(self._row_ever_floor_active) / n_traj),
            "p_E_event_C_trajectory": float(sum(self._row_ever_event_C) / n_traj),
            "mean_d": float(np.mean(d_vals)) if d_vals else 0.0,
            "p95_d": float(np.percentile(d_vals, 95.0)) if d_vals else 0.0,
            "mean_w": float(np.mean(w_vals)) if w_vals else 0.0,
            "sum_d_per_trajectory": float(sum(d_vals) / n_traj),
            "sum_kl_delay_per_trajectory": float(sum(self._trace_rows["kl_delay"]) / n_traj),
            "sum_kl_floor_per_trajectory": float(sum(self._trace_rows["kl_floor"]) / n_traj),
            "delay_active_step_rate": float(sum(self._trace_rows["delay_active"]) / n_rows),
            "floor_active_step_rate": float(sum(self._trace_rows["floor_active"]) / n_rows),
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "phase_stats": self.phase_stats,
        }

    def export_step_trace_npz_dict(self) -> dict[str, np.ndarray]:
        reasons_vocab = sorted(set(self._trace_rows["skip_reason"]))
        rmap = {name: i for i, name in enumerate(reasons_vocab)}
        return {
            "step_idx": np.asarray(self._trace_rows["step_idx"], dtype=np.int16),
            "draw_idx": np.asarray(self._trace_rows["draw_idx"], dtype=np.int16),
            "block_index": np.asarray(self._trace_rows["block_index"], dtype=np.int16),
            "lead_L": np.asarray(self._trace_rows["lead_L"], dtype=np.int16),
            "right_R": np.asarray(self._trace_rows["right_R"], dtype=np.int16),
            "n_hist": np.asarray(self._trace_rows["n_hist"], dtype=np.int16),
            "p_0": np.asarray(self._trace_rows["p_0"], dtype=np.float32),
            "p": np.asarray(self._trace_rows["p"], dtype=np.float32),
            "rho": np.asarray(self._trace_rows["rho"], dtype=np.float32),
            "z_star": np.asarray(self._trace_rows["z_star"], dtype=np.float32),
            "w": np.asarray(self._trace_rows["w"], dtype=np.float32),
            "d": np.asarray(self._trace_rows["d"], dtype=np.float32),
            "kl_floor": np.asarray(self._trace_rows["kl_floor"], dtype=np.float32),
            "kl_delay": np.asarray(self._trace_rows["kl_delay"], dtype=np.float32),
            "exp_D_P0": np.asarray(self._trace_rows["exp_D_P0"], dtype=np.float32),
            "exp_D_P": np.asarray(self._trace_rows["exp_D_P"], dtype=np.float32),
            "exp_D_Q": np.asarray(self._trace_rows["exp_D_Q"], dtype=np.float32),
            "delay_active": np.asarray(self._trace_rows["delay_active"], dtype=np.bool_),
            "floor_active": np.asarray(self._trace_rows["floor_active"], dtype=np.bool_),
            "selected_C": np.asarray(self._trace_rows["selected_C"], dtype=np.bool_),
            "skip_reason_id": np.asarray([rmap[x] for x in self._trace_rows["skip_reason"]], dtype=np.int16),
            "skip_reason_vocab": np.asarray(reasons_vocab),
            **{key: np.asarray(self._trace_rows[key], dtype=np.bool_ if key in _FOUR_FLAGS + _PAIRED_FLAGS else np.float64)
               for key in self._extra_trace},
        }
