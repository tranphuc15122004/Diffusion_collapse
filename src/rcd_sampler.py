"""Role-Constrained Decoding (RCD): 4-tier tokenizer role partition, batched GPU O(kM) DP,
vectorized dual solver, telemetry, and unconstrained control calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence
import unicodedata

import torch
import torch.nn.functional as F

ROLE_MASK: int = 0
ROLE_STOP: int = 1
ROLE_FMT: int = 2
ROLE_LEX: int = 3

_NEG_INF: float = -1e300
_ROLE_TABLE_CACHE: dict[tuple[Any, ...], "RoleLookupTable"] = {}


@dataclass(frozen=True)
class RoleLookupTable:
    """Frozen 4-tier vocabulary role lookup table for RCD position selection."""

    role_ids: torch.Tensor       # uint8 [V]
    stop_mask: torch.Tensor      # float32 [V]
    lex_mask: torch.Tensor       # float32 [V]
    fmt_mask: torch.Tensor       # float32 [V]
    unmapped_mask: torch.Tensor  # float32 [V]
    stop_ids: tuple[int, ...]
    mask_token_id: int | None
    audit_meta: dict[str, Any]

    def to(self, device: torch.device | str) -> "RoleLookupTable":
        dev = torch.device(device)
        if self.role_ids.device == dev:
            return self
        return RoleLookupTable(
            role_ids=self.role_ids.to(dev),
            stop_mask=self.stop_mask.to(dev),
            lex_mask=self.lex_mask.to(dev),
            fmt_mask=self.fmt_mask.to(dev),
            unmapped_mask=self.unmapped_mask.to(dev),
            stop_ids=self.stop_ids,
            mask_token_id=self.mask_token_id,
            audit_meta=self.audit_meta,
        )


def is_fmt_text(text: str) -> bool:
    """Return True iff text contains only Unicode whitespace or Cc/Cf control/format chars."""
    return all(ch.isspace() or unicodedata.category(ch) in {"Cc", "Cf"} for ch in text)


def _piece_represents_literal_ufffd(piece: Any) -> bool:
    if not isinstance(piece, str):
        return False
    # Byte-level BPE pieces use 'ï¿½' (bytes EF BF BD) or literal '\ufffd'
    return ("\ufffd" in piece) or ("ï¿½" in piece)


def build_binary_role_table(
    vocab_size: int,
    stop_token_ids: Sequence[int],
    mask_token_id: int | None = None,
    fmt_token_ids: Sequence[int] = (),
    device: torch.device | str = "cpu",
) -> RoleLookupTable:
    """Lightweight deterministic role table for synthetic/mock tests without an HF tokenizer."""
    v = int(vocab_size)
    stop_set = {int(s) for s in stop_token_ids if 0 <= int(s) < v}
    fmt_set = {int(f) for f in fmt_token_ids if 0 <= int(f) < v} - stop_set
    if mask_token_id is not None and 0 <= int(mask_token_id) < v:
        m_id: int | None = int(mask_token_id)
        fmt_set.discard(m_id)
    else:
        m_id = None

    role_ids = torch.full((v,), ROLE_LEX, dtype=torch.uint8)
    for fid in fmt_set:
        role_ids[fid] = ROLE_FMT
    for sid in stop_set:
        role_ids[sid] = ROLE_STOP
    if m_id is not None:
        role_ids[m_id] = ROLE_MASK

    unmapped_mask = torch.zeros((v,), dtype=torch.float32)
    stop_mask = (role_ids == ROLE_STOP).float()
    lex_mask = (role_ids == ROLE_LEX).float()
    fmt_mask = (role_ids == ROLE_FMT).float()
    audit_meta = {
        "unicode_version": unicodedata.unidata_version,
        "vocab_size": v,
        "tok_vocab_len": v,
        "n_mask": int((role_ids == ROLE_MASK).sum().item()),
        "n_stop": int(len(stop_set)),
        "n_fmt_special": 0,
        "n_lex_unmapped": 0,
        "n_fmt_unicode": int(len(fmt_set)),
        "n_lex": int((role_ids == ROLE_LEX).sum().item()),
        "n_incomplete_utf8": 0,
        "stop_ids": sorted(stop_set),
        "mask_token_id": m_id,
    }
    tbl = RoleLookupTable(
        role_ids=role_ids,
        stop_mask=stop_mask,
        lex_mask=lex_mask,
        fmt_mask=fmt_mask,
        unmapped_mask=unmapped_mask,
        stop_ids=tuple(sorted(stop_set)),
        mask_token_id=m_id,
        audit_meta=audit_meta,
    )
    return tbl.to(device)


def build_role_lookup_table(
    tokenizer: Any,
    vocab_size: int,
    stop_token_ids: Sequence[int],
    mask_token_id: int | None = None,
    device: torch.device | str = "cpu",
) -> RoleLookupTable:
    """Build and cache the 4-tier MASK -> STOP -> FMT -> LEX lookup table for a tokenizer."""
    v = int(vocab_size)
    if tokenizer is None:
        return build_binary_role_table(v, stop_token_ids, mask_token_id=mask_token_id, device=device)

    stop_tuple = tuple(sorted({int(s) for s in stop_token_ids if 0 <= int(s) < v}))
    m_id = int(mask_token_id) if (mask_token_id is not None and 0 <= int(mask_token_id) < v) else None
    tok_name = str(getattr(tokenizer, "name_or_path", "") or id(tokenizer))
    try:
        tok_len = int(len(tokenizer))
    except Exception:
        tok_len = v

    cache_key = (tok_name, v, tok_len, stop_tuple, m_id, unicodedata.unidata_version)
    cached = _ROLE_TABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached.to(device)

    stop_set = set(stop_tuple)
    raw_specials = set(int(x) for x in (getattr(tokenizer, "all_special_ids", None) or []) if 0 <= int(x) < v)
    suppressed_specials = raw_specials - stop_set - ({m_id} if m_id is not None else set())

    role_ids = torch.full((v,), ROLE_LEX, dtype=torch.uint8)
    unmapped_mask = torch.zeros((v,), dtype=torch.float32)

    n_fmt_special = 0
    n_lex_unmapped = 0
    n_fmt_unicode = 0
    n_incomplete_utf8 = 0

    has_convert = hasattr(tokenizer, "convert_ids_to_tokens")
    conv_fn = getattr(tokenizer, "convert_ids_to_tokens", None)
    decode_fn = getattr(tokenizer, "decode", None)

    # Batch convert ids to pieces when available for speed
    pieces: list[Any] | None = None
    if has_convert and callable(conv_fn):
        try:
            pieces = conv_fn(list(range(min(v, tok_len))))
        except Exception:
            pieces = None

    for tid in range(v):
        if m_id is not None and tid == m_id:
            role_ids[tid] = ROLE_MASK
            continue
        if tid in stop_set:
            role_ids[tid] = ROLE_STOP
            continue
        if tid >= tok_len:
            role_ids[tid] = ROLE_LEX
            unmapped_mask[tid] = 1.0
            n_lex_unmapped += 1
            continue
        if tid in suppressed_specials:
            role_ids[tid] = ROLE_FMT
            n_fmt_special += 1
            continue

        piece = pieces[tid] if (pieces is not None and tid < len(pieces)) else None
        if piece is None and callable(conv_fn):
            try:
                piece = conv_fn(tid)
            except Exception:
                piece = None
        if piece is None and callable(decode_fn) is False:
            role_ids[tid] = ROLE_LEX
            unmapped_mask[tid] = 1.0
            n_lex_unmapped += 1
            continue

        try:
            text = decode_fn([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False) if callable(decode_fn) else str(piece or "")
        except Exception:
            # Conservative fallback: undecodable fragments remain LEX
            n_incomplete_utf8 += 1
            role_ids[tid] = ROLE_LEX
            continue

        if "\ufffd" in text and not _piece_represents_literal_ufffd(piece):
            n_incomplete_utf8 += 1
            role_ids[tid] = ROLE_LEX
            continue

        if is_fmt_text(text):
            role_ids[tid] = ROLE_FMT
            n_fmt_unicode += 1
        else:
            role_ids[tid] = ROLE_LEX

    stop_mask = (role_ids == ROLE_STOP).float()
    lex_mask = (role_ids == ROLE_LEX).float()
    fmt_mask = (role_ids == ROLE_FMT).float()
    audit_meta = {
        "unicode_version": unicodedata.unidata_version,
        "vocab_size": v,
        "tok_vocab_len": tok_len,
        "n_mask": int((role_ids == ROLE_MASK).sum().item()),
        "n_stop": int(len(stop_set)),
        "n_fmt_special": int(n_fmt_special),
        "n_lex_unmapped": int(n_lex_unmapped),
        "n_fmt_unicode": int(n_fmt_unicode),
        "n_lex": int((role_ids == ROLE_LEX).sum().item()),
        "n_incomplete_utf8": int(n_incomplete_utf8),
        "stop_ids": list(stop_tuple),
        "mask_token_id": m_id,
    }
    tbl = RoleLookupTable(
        role_ids=role_ids,
        stop_mask=stop_mask,
        lex_mask=lex_mask,
        fmt_mask=fmt_mask,
        unmapped_mask=unmapped_mask,
        stop_ids=stop_tuple,
        mask_token_id=m_id,
        audit_meta=audit_meta,
    )
    _ROLE_TABLE_CACHE[cache_key] = tbl
    return tbl.to(device)


@torch.no_grad()
def compute_rcd_role_signals(
    sample_probs: torch.Tensor,
    role_table: RoleLookupTable,
) -> dict[str, torch.Tensor]:
    """Compute post-nucleus (e, ell, fmt, unmapped_mass) on [..., V] probabilities."""
    tbl = role_table.to(sample_probs.device)
    work_dtype = torch.float64 if sample_probs.dtype == torch.float64 else torch.float32
    p = sample_probs.to(dtype=work_dtype)
    if tbl.stop_ids:
        stop_idx = torch.tensor(tbl.stop_ids, dtype=torch.long, device=p.device)
        e = p.index_select(-1, stop_idx).sum(dim=-1).clamp(0.0, 1.0)
    else:
        e = torch.zeros(p.shape[:-1], dtype=work_dtype, device=p.device)
    ell = torch.matmul(p, tbl.lex_mask.to(dtype=work_dtype)).clamp(0.0, 1.0)
    fmt = (1.0 - e - ell).clamp(0.0, 1.0)
    unmapped_mass = torch.matmul(p, tbl.unmapped_mask.to(dtype=work_dtype)).clamp(0.0, 1.0)
    return {
        "e": e,
        "ell": ell,
        "fmt": fmt,
        "unmapped_mass": unmapped_mass,
    }


@torch.no_grad()
def compute_rcd_exposure(
    gen_tokens: torch.Tensor,
    gen_mask: torch.Tensor,
    e: torch.Tensor,
    ell: torch.Tensor,
    role_table: RoleLookupTable,
    boundary_pos_override: torch.Tensor | Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute boundary B_t, D^l, strict right lexical mass, and normalized additive r_i."""
    tbl = role_table.to(gen_tokens.device)
    bsz, seq_len = gen_tokens.shape
    mask_b = gen_mask.bool()

    if boundary_pos_override is None:
        safe_tok = gen_tokens.clamp(0, tbl.role_ids.shape[0] - 1)
        is_comm_stop = (~mask_b) & (tbl.role_ids[safe_tok] == ROLE_STOP)
        pos_grid = torch.arange(seq_len, device=gen_tokens.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        b_pos = torch.where(is_comm_stop, pos_grid, torch.full_like(pos_grid, seq_len)).min(dim=1).values
    else:
        if isinstance(boundary_pos_override, torch.Tensor):
            b_pos = boundary_pos_override.to(device=gen_tokens.device, dtype=torch.long).clamp(0, seq_len)
        else:
            b_pos = torch.tensor(list(boundary_pos_override), device=gen_tokens.device, dtype=torch.long).clamp(0, seq_len)

    pos_grid = torch.arange(seq_len, device=gen_tokens.device, dtype=torch.long).unsqueeze(0)
    before_b = pos_grid < b_pos.unsqueeze(1)

    work_dtype = torch.float64 if (e.dtype == torch.float64 or ell.dtype == torch.float64) else torch.float32
    safe_tok = gen_tokens.clamp(0, tbl.role_ids.shape[0] - 1)
    is_comm_lex = (~mask_b) & (tbl.role_ids[safe_tok] == ROLE_LEX)
    tilde_ell = torch.where(mask_b, ell.to(dtype=work_dtype), is_comm_lex.to(dtype=work_dtype))
    tilde_ell = tilde_ell * before_b.to(dtype=work_dtype)

    d_l = tilde_ell.sum(dim=1).clamp_min(1.0)
    rev_cum = torch.flip(torch.cumsum(torch.flip(tilde_ell, dims=[1]), dim=1), dims=[1])
    right_lex = (rev_cum - tilde_ell).clamp_min(0.0) * before_b.to(dtype=work_dtype)
    r = torch.where(before_b, e.to(dtype=work_dtype) * right_lex / d_l.unsqueeze(1), torch.zeros_like(tilde_ell))

    return {
        "boundary_pos": b_pos,
        "D_l": d_l,
        "tilde_ell": tilde_ell,
        "right_lex": right_lex,
        "r": r,
    }


def _solve_uniform_k_batch(
    *,
    u_rows: torch.Tensor,          # float64 [B, M]
    a_rows: torch.Tensor,          # float64 [B, M]
    r_rows: torch.Tensor,          # float64 [B, M]
    m_rows: torch.Tensor,          # float64 [B, M]
    mask_pos: torch.Tensor,        # long [B, M] absolute canvas indices
    boundary_pos: torch.Tensor,    # long [B]
    e_rows: torch.Tensor,          # float64 [B, M]
    ell_rows: torch.Tensor,        # float64 [B, M]
    d_l: torch.Tensor,             # float64 [B]
    k_eff: int,
    tau: float,
    lam: float,
    eta: float,
    floor_mode: str,
    neighbor_bit: bool,
    generator: torch.Generator | None,
) -> dict[str, Any]:
    """Exact batched O(kM + IM) ordinary-KL RCD solver on uniform-(M, k_eff) batch."""
    bsz, n_m = u_rows.shape
    dev = u_rows.device
    neg_inf = torch.tensor(_NEG_INF, dtype=torch.float64, device=dev)

    if k_eff <= 0:
        return {
            "picked_local": torch.empty((bsz, 0), dtype=torch.long, device=dev),
            "A_star": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "base_opp": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "achieved_opp": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "opp_deficit": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "binding": torch.zeros((bsz,), dtype=torch.bool, device=dev),
            "nu": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "zeta_star": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "zeta_hi": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "kl_vs_cp": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "kl_vs_plam": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "tv_vs_plam": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "exp_rbar": torch.zeros((bsz,), dtype=torch.float64, device=dev),
            "logit_tv_cert": torch.zeros((bsz,), dtype=torch.float64, device=dev),
        }

    # Precompute neighbor penalty when neighbor_bit=True
    if neighbor_bit:
        adj = torch.zeros((bsz, n_m), dtype=torch.bool, device=dev)
        if n_m > 1:
            adj[:, 1:] = (mask_pos[:, 1:] == (mask_pos[:, :-1] + 1)) & (mask_pos[:, 1:] < boundary_pos.unsqueeze(1))
        e_prev = torch.zeros((bsz, n_m), dtype=torch.float64, device=dev)
        if n_m > 1:
            e_prev[:, 1:] = e_rows[:, :-1]
        nbr_r = torch.where(adj, e_prev * ell_rows / d_l.unsqueeze(1), torch.zeros_like(e_rows))
        nbr_pen = float(lam) * nbr_r
    else:
        nbr_r = torch.zeros_like(r_rows)
        nbr_pen = torch.zeros_like(u_rows)

    if k_eff >= n_m:
        picked = torch.arange(n_m, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, n_m)
        a_val = a_rows[:, 0]
        exp_rb = r_rows.sum(dim=1) - (nbr_r.sum(dim=1) if neighbor_bit else 0.0)
        return {
            "picked_local": picked,
            "A_star": a_val,
            "base_opp": a_val,
            "achieved_opp": a_val,
            "opp_deficit": torch.zeros_like(a_val),
            "binding": torch.zeros((bsz,), dtype=torch.bool, device=dev),
            "nu": torch.zeros_like(a_val),
            "zeta_star": torch.zeros_like(a_val),
            "zeta_hi": torch.zeros_like(a_val),
            "kl_vs_cp": torch.zeros_like(a_val),
            "kl_vs_plam": torch.zeros_like(a_val),
            "tv_vs_plam": torch.zeros_like(a_val),
            "exp_rbar": exp_rb,
            "logit_tv_cert": torch.zeros_like(a_val),
        }

    # Build CP15 log-partition E_cp[0, k] (pure confidence, for kl_vs_cp diagnostic)
    u_cp = m_rows / float(tau)
    E_cp = torch.full((bsz, n_m + 1, k_eff + 1), _NEG_INF, dtype=torch.float64, device=dev)
    E_cp[:, :, 0] = 0.0
    for j in range(n_m - 1, -1, -1):
        max_b = min(k_eff, n_m - j)
        E_cp[:, j, 1 : max_b + 1] = torch.logaddexp(
            E_cp[:, j + 1, 1 : max_b + 1],
            u_cp[:, j : j + 1] + E_cp[:, j + 1, 0:max_b],
        )
    logZ_cp = E_cp[:, 0, k_eff]

    # Build risk-adjusted suffix DP E[j, b] (or E[j, b, z] when neighbor_bit=True), independent of nu
    if not neighbor_bit:
        E = torch.full((bsz, n_m + 1, k_eff + 1), _NEG_INF, dtype=torch.float64, device=dev)
        E[:, :, 0] = 0.0
        for j in range(n_m - 1, -1, -1):
            max_b = min(k_eff, n_m - j)
            E[:, j, 1 : max_b + 1] = torch.logaddexp(
                E[:, j + 1, 1 : max_b + 1],
                u_rows[:, j : j + 1] + E[:, j + 1, 0:max_b],
            )
        # Exact expected rbar in suffix via backward DP R_dp[j, b]
        R_dp = torch.zeros((bsz, n_m + 1, k_eff + 1), dtype=torch.float64, device=dev)
        for j in range(n_m - 1, -1, -1):
            max_b = min(k_eff, n_m - j)
            log_take = (u_rows[:, j : j + 1] + E[:, j + 1, 0:max_b] - E[:, j, 1 : max_b + 1]).clamp(max=0.0)
            p_take = torch.where(E[:, j, 1 : max_b + 1] > -1e290, torch.exp(log_take), torch.zeros_like(log_take))
            R_dp[:, j, 1 : max_b + 1] = (
                p_take * (r_rows[:, j : j + 1] + R_dp[:, j + 1, 0:max_b])
                + (1.0 - p_take) * R_dp[:, j + 1, 1 : max_b + 1]
            )
        n_lead = n_m - k_eff + 1
        d_lead = u_rows[:, :n_lead] + E[:, 1 : n_lead + 1, k_eff - 1]
        r_lead = r_rows[:, :n_lead] + R_dp[:, 1 : n_lead + 1, k_eff - 1]
    else:
        E_nb = torch.full((bsz, n_m + 1, k_eff + 1, 2), _NEG_INF, dtype=torch.float64, device=dev)
        E_nb[:, :, 0, :] = 0.0
        for j in range(n_m - 1, -1, -1):
            max_b = min(k_eff, n_m - j)
            u_j = u_rows[:, j : j + 1]
            pen_j = nbr_pen[:, j : j + 1]
            E_nb[:, j, 1 : max_b + 1, 0] = torch.logaddexp(
                E_nb[:, j + 1, 1 : max_b + 1, 0],
                u_j + E_nb[:, j + 1, 0:max_b, 1],
            )
            E_nb[:, j, 1 : max_b + 1, 1] = torch.logaddexp(
                E_nb[:, j + 1, 1 : max_b + 1, 0],
                (u_j + pen_j) + E_nb[:, j + 1, 0:max_b, 1],
            )
        R_dp_nb = torch.zeros((bsz, n_m + 1, k_eff + 1, 2), dtype=torch.float64, device=dev)
        for j in range(n_m - 1, -1, -1):
            max_b = min(k_eff, n_m - j)
            u_j = u_rows[:, j : j + 1]
            pen_j = nbr_pen[:, j : j + 1]
            for pt in (0, 1):
                eff_u = (u_j + pen_j) if pt == 1 else u_j
                eff_r = (r_rows[:, j : j + 1] - nbr_r[:, j : j + 1]) if pt == 1 else r_rows[:, j : j + 1]
                log_take = (eff_u + E_nb[:, j + 1, 0:max_b, 1] - E_nb[:, j, 1 : max_b + 1, pt]).clamp(max=0.0)
                p_take = torch.where(E_nb[:, j, 1 : max_b + 1, pt] > -1e290, torch.exp(log_take), torch.zeros_like(log_take))
                R_dp_nb[:, j, 1 : max_b + 1, pt] = (
                    p_take * (eff_r + R_dp_nb[:, j + 1, 0:max_b, 1])
                    + (1.0 - p_take) * R_dp_nb[:, j + 1, 1 : max_b + 1, 0]
                )
        n_lead = n_m - k_eff + 1
        d_lead = u_rows[:, :n_lead] + E_nb[:, 1 : n_lead + 1, k_eff - 1, 1]
        r_lead = r_rows[:, :n_lead] + R_dp_nb[:, 1 : n_lead + 1, k_eff - 1, 1]

    a_lead = a_rows[:, :n_lead]
    A_star = a_lead.max(dim=-1).values.clamp(0.0, 1.0)
    logZ_plam = torch.logsumexp(d_lead, dim=-1)
    p_lead0 = F.softmax(d_lead, dim=-1)
    base_opp = (p_lead0 * a_lead).sum(dim=-1)

    if floor_mode == "squared":
        target = float(eta) * (A_star * A_star)
    elif floor_mode == "proportional":
        target = float(eta) * A_star
    elif floor_mode == "none":
        target = torch.zeros_like(A_star)
    else:
        raise ValueError(f"Unknown rcd floor_mode={floor_mode!r}")

    safe_A = A_star.clamp_min(1e-30)
    x = a_lead / safe_A.unsqueeze(-1)
    b_prime = (target / safe_A).clamp(0.0, 1.0 - 1e-12)
    mean_x0 = (p_lead0 * x).sum(dim=-1)

    active = (A_star > 0.0) & (float(eta) > 0.0) & (floor_mode != "none") & (mean_x0 < b_prime - 1e-13)
    p_star = (p_lead0 * (a_lead >= (A_star.unsqueeze(-1) - 1e-14)).to(torch.float64)).sum(dim=-1).clamp_min(1e-300)
    zeta_hi = (-torch.log(p_star)) / (1.0 - b_prime).clamp_min(1e-12)

    if bool(torch.any(active)):
        lo = torch.zeros_like(A_star)
        hi = torch.where(active, zeta_hi.clamp_min(1.0), torch.zeros_like(A_star))
        # Safeguard bracket expansion if numerical rounding leaves mean_x(hi) < b_prime
        for _ in range(8):
            lw_hi = d_lead + hi.unsqueeze(-1) * (x - b_prime.unsqueeze(-1))
            ps_hi = F.softmax(lw_hi, dim=-1)
            mx_hi = (ps_hi * x).sum(dim=-1)
            need_expand = active & (mx_hi < b_prime)
            if not bool(torch.any(need_expand)):
                break
            hi = torch.where(need_expand, hi * 2.0, hi)

        zeta = 0.5 * (lo + hi)
        for _ in range(40):
            lw = d_lead + zeta.unsqueeze(-1) * (x - b_prime.unsqueeze(-1))
            ps = F.softmax(lw, dim=-1)
            mx = (ps * x).sum(dim=-1)
            vx = (ps * (x - mx.unsqueeze(-1)) ** 2).sum(dim=-1)
            diff = mx - b_prime

            not_done = active & (diff.abs() > 1e-13) & ((hi - lo) > 1e-13 * zeta.clamp_min(1.0))
            if not bool(torch.any(not_done)):
                break

            lo = torch.where(not_done & (diff < 0.0), zeta, lo)
            hi = torch.where(not_done & (diff >= 0.0), zeta, hi)

            cand = zeta - diff / vx.clamp_min(1e-30)
            use_newton = not_done & (vx > 1e-18) & (cand > lo) & (cand < hi)
            next_zeta = torch.where(use_newton, cand, 0.5 * (lo + hi))
            zeta = torch.where(not_done, next_zeta, zeta)

        zeta_star = torch.where(active, zeta, torch.zeros_like(A_star))
    else:
        zeta_star = torch.zeros_like(A_star)

    nu = torch.where(active, zeta_star / safe_A, torch.zeros_like(A_star))
    lw_q = d_lead + zeta_star.unsqueeze(-1) * (x - b_prime.unsqueeze(-1))
    logZ_q = torch.logsumexp(lw_q, dim=-1) + zeta_star * b_prime
    p_lead = F.softmax(lw_q, dim=-1)

    achieved_opp = (p_lead * a_lead).sum(dim=-1)
    opp_deficit = (A_star - base_opp).clamp_min(0.0)
    exp_rbar = (p_lead * r_lead).sum(dim=-1)
    kl_vs_plam = (nu * achieved_opp - (logZ_q - logZ_plam)).clamp_min(0.0)
    tv_vs_plam = 0.5 * (p_lead - p_lead0).abs().sum(dim=-1)
    kl_vs_cp = (nu * achieved_opp - float(lam) * exp_rbar - (logZ_q - logZ_cp)).clamp_min(0.0)

    # Arbitrary-k logit-only TV(Q_R, Q_Rbar) certificate: min(1, (lam/4) * sum_{j=1}^{k-1} r_{(j)})
    if k_eff <= 1:
        logit_tv_cert = torch.zeros_like(A_star)
    else:
        top_r = torch.topk(r_rows, k=k_eff - 1, dim=-1).values.sum(dim=-1)
        logit_tv_cert = (0.25 * float(lam) * top_r).clamp(0.0, 1.0)

    # Vectorized exact conditional sampling across batch using pre-drawn uniforms
    u_lead = torch.rand((bsz,), device=dev, dtype=torch.float64, generator=generator)
    cdf_lead = p_lead.cumsum(dim=-1)
    lead_idx = (cdf_lead <= u_lead.unsqueeze(-1)).sum(dim=-1).clamp(0, n_lead - 1)

    picked = torch.empty((bsz, k_eff), dtype=torch.long, device=dev)
    picked[:, 0] = lead_idx

    if k_eff > 1:
        u_seq = torch.rand((bsz, n_m), device=dev, dtype=torch.float64, generator=generator)
        b_rem = torch.full((bsz,), k_eff - 1, dtype=torch.long, device=dev)
        pt_state = torch.ones((bsz,), dtype=torch.long, device=dev)
        slot_cursor = torch.ones((bsz,), dtype=torch.long, device=dev)
        batch_arange = torch.arange(bsz, device=dev, dtype=torch.long)

        for j in range(1, n_m):
            active_j = (j > lead_idx) & (b_rem > 0)
            if not bool(torch.any(active_j)):
                continue
            b_safe = b_rem.clamp(1, k_eff)
            if not neighbor_bit:
                e_take = E[batch_arange, j + 1, b_safe - 1]
                e_cur = E[batch_arange, j, b_safe]
                eff_u = u_rows[:, j]
            else:
                e_take = E_nb[batch_arange, j + 1, b_safe - 1, 1]
                e_cur = E_nb[batch_arange, j, b_safe, pt_state]
                eff_u = u_rows[:, j] + torch.where(pt_state == 1, nbr_pen[:, j], torch.zeros_like(nbr_pen[:, j]))
            p_take = torch.exp((eff_u + e_take - e_cur).clamp(max=0.0))
            force_take = b_rem >= (n_m - j)
            take = active_j & ((u_seq[:, j] < p_take) | force_take)

            if bool(torch.any(take)):
                rows_take = batch_arange[take]
                cols_take = slot_cursor[take].clamp(0, k_eff - 1)
                picked[rows_take, cols_take] = j
                slot_cursor = torch.where(take, slot_cursor + 1, slot_cursor)
                b_rem = torch.where(take, b_rem - 1, b_rem)
            pt_state = torch.where(active_j, take.long(), pt_state)

    return {
        "picked_local": picked,
        "A_star": A_star,
        "base_opp": base_opp,
        "achieved_opp": achieved_opp,
        "opp_deficit": opp_deficit,
        "binding": active,
        "nu": nu,
        "zeta_star": zeta_star,
        "zeta_hi": zeta_hi,
        "kl_vs_cp": kl_vs_cp,
        "kl_vs_plam": kl_vs_plam,
        "tv_vs_plam": tv_vs_plam,
        "exp_rbar": exp_rbar,
        "logit_tv_cert": logit_tv_cert,
    }


@torch.no_grad()
def select_rcd_positions_batch(
    *,
    max_prob: torch.Tensor,
    sample_probs: torch.Tensor,
    gen_tokens: torch.Tensor,
    gen_mask: torch.Tensor,
    role_table: RoleLookupTable,
    k_per_row: int | Sequence[int] | torch.Tensor,
    tau: float = 0.15,
    lam: float = 18.0,
    eta: float = 0.02,
    floor_mode: str = "squared",
    neighbor_bit: bool = False,
    boundary_pos_override: torch.Tensor | Sequence[int] | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Batched GPU Role-Constrained Decoding (RCD) position selector for arbitrary k >= 0."""
    t0 = time.perf_counter()
    dev = gen_tokens.device
    bsz, seq_len = gen_tokens.shape
    mask_b = gen_mask.bool()

    if isinstance(k_per_row, int):
        k_vec = torch.full((bsz,), int(k_per_row), dtype=torch.long, device=dev)
    elif isinstance(k_per_row, torch.Tensor):
        k_vec = k_per_row.to(device=dev, dtype=torch.long)
    else:
        k_vec = torch.tensor([int(v) for v in k_per_row], dtype=torch.long, device=dev)

    sig = compute_rcd_role_signals(sample_probs, role_table)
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
    e_full = sig["e"].double()
    ell_full = sig["ell"].double()
    m_full = max_prob.double()
    r_full = exp["r"].double()
    d_l = exp["D_l"].double()

    selected_mask = torch.zeros_like(mask_b, dtype=torch.bool)
    selected_idx_list: list[torch.Tensor] = [torch.empty((0,), dtype=torch.long, device=dev) for _ in range(bsz)]

    # Fast single-batch path when all rows share identical (n_m, k_eff)
    unique_pairs = {(int(n_m_vec[r].item()), int(k_eff_vec[r].item())) for r in range(bsz)}
    stat_tensors: dict[str, torch.Tensor] = {
        k: torch.zeros((bsz,), dtype=torch.float64, device=dev)
        for k in (
            "A_star", "base_opp", "achieved_opp", "opp_deficit",
            "nu", "zeta_star", "zeta_hi", "kl_vs_cp", "kl_vs_plam",
            "tv_vs_plam", "exp_rbar", "logit_tv_cert", "pos0_prob", "pos1_prob",
        )
    }
    stat_tensors["binding"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)

    # Group rows by (n_m, k_eff) (usually 1 group for entire batch!)
    groups: dict[tuple[int, int], list[int]] = {}
    for r in range(bsz):
        groups.setdefault((int(n_m_vec[r].item()), int(k_eff_vec[r].item())), []).append(r)

    for (n_m, k_eff), rows in groups.items():
        r_idx = torch.tensor(rows, dtype=torch.long, device=dev)
        if k_eff <= 0 or n_m <= 0:
            continue
        # Gather sorted mask indices per row in the group
        # torch.where on [G, L] gives row-major sorted positions!
        sub_mask = mask_b.index_select(0, r_idx)
        mask_pos = torch.where(sub_mask)[1].view(len(rows), n_m)

        m_g = m_full.index_select(0, r_idx).gather(1, mask_pos)
        r_g = r_full.index_select(0, r_idx).gather(1, mask_pos)
        e_g = e_full.index_select(0, r_idx).gather(1, mask_pos)
        ell_g = ell_full.index_select(0, r_idx).gather(1, mask_pos)
        b_g = b_pos.index_select(0, r_idx)
        dl_g = d_l.index_select(0, r_idx)

        u_g = m_g / float(tau) - float(lam) * r_g
        a_g = torch.where(mask_pos < b_g.unsqueeze(1), ell_g, torch.zeros_like(ell_g))

        solved = _solve_uniform_k_batch(
            u_rows=u_g,
            a_rows=a_g,
            r_rows=r_g,
            m_rows=m_g,
            mask_pos=mask_pos,
            boundary_pos=b_g,
            e_rows=e_g,
            ell_rows=ell_g,
            d_l=dl_g,
            k_eff=k_eff,
            tau=float(tau),
            lam=float(lam),
            eta=float(eta),
            floor_mode=floor_mode,
            neighbor_bit=neighbor_bit,
            generator=generator,
        )
        abs_sel = mask_pos.gather(1, solved["picked_local"])  # [G, k_eff]
        selected_mask[r_idx.unsqueeze(1), abs_sel] = True
        for local_i, orig_r in enumerate(rows):
            selected_idx_list[orig_r] = abs_sel[local_i]
        for key in (
            "A_star", "base_opp", "achieved_opp", "opp_deficit", "binding",
            "nu", "zeta_star", "zeta_hi", "kl_vs_cp", "kl_vs_plam",
            "tv_vs_plam", "exp_rbar", "logit_tv_cert",
        ):
            stat_tensors[key][r_idx] = solved[key]

    if seq_len >= 1:
        stat_tensors["pos0_prob"] = selected_mask[:, 0].double()
    if seq_len >= 2:
        stat_tensors["pos1_prob"] = selected_mask[:, 1].double()

    wall_ms = (time.perf_counter() - t0) * 1000.0
    unmapped_masked = float(
        ((sig["unmapped_mass"] * mask_b.float()).sum() / mask_b.float().sum().clamp_min(1.0)).item()
    )

    metrics = {
        "n_groups": len(unique_pairs),
        "A_star": stat_tensors["A_star"],
        "base_opp": stat_tensors["base_opp"],
        "achieved_opp": stat_tensors["achieved_opp"],
        "opp_deficit": stat_tensors["opp_deficit"],
        "binding": stat_tensors["binding"],
        "nu": stat_tensors["nu"],
        "zeta_star": stat_tensors["zeta_star"],
        "zeta_hi": stat_tensors["zeta_hi"],
        "kl_vs_cp": stat_tensors["kl_vs_cp"],
        "kl_vs_plam": stat_tensors["kl_vs_plam"],
        "tv_vs_plam": stat_tensors["tv_vs_plam"],
        "exp_rbar": stat_tensors["exp_rbar"],
        "logit_tv_cert": stat_tensors["logit_tv_cert"],
        "pos0_prob": stat_tensors["pos0_prob"],
        "pos1_prob": stat_tensors["pos1_prob"],
        "unmapped_mass_mean": unmapped_masked,
        "wall_ms": wall_ms,
    }

    return {
        "selected_idx": selected_idx_list,
        "selected_mask": selected_mask,
        "boundary_pos": b_pos,
        "e": sig["e"],
        "ell": sig["ell"],
        "fmt": sig["fmt"],
        "unmapped_mass": sig["unmapped_mass"],
        "r": exp["r"],
        "D_l": exp["D_l"],
        "metrics": metrics,
    }


def _phase_name(step_idx: int, total_steps: int) -> str:
    frac = float(step_idx) / float(max(1, int(total_steps)))
    if frac < 1.0 / 3.0:
        return "early"
    if frac < 2.0 / 3.0:
        return "mid"
    return "late"


class RCDTelemetryTracker:
    """Online batch telemetry + post-forward R_t^change tracker for RCD (0 extra NFE)."""

    def __init__(self, total_steps: int, role_table: RoleLookupTable) -> None:
        self.total_steps = max(1, int(total_steps))
        self.role_table = role_table
        self._prev_state: dict[str, Any] | None = None
        self.n_row_steps: int = 0
        self.sums: dict[str, float] = {
            "A_star": 0.0,
            "base_opp": 0.0,
            "achieved_opp": 0.0,
            "opp_deficit": 0.0,
            "binding": 0.0,
            "nu": 0.0,
            "kl_vs_cp": 0.0,
            "kl_vs_plam": 0.0,
            "tv_vs_plam": 0.0,
            "exp_rbar": 0.0,
            "logit_tv_cert": 0.0,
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
                "A_star": 0.0,
                "opp_deficit": 0.0,
                "binding": 0.0,
                "kl_vs_cp": 0.0,
                "kl_vs_plam": 0.0,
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
        r"""Compute R_t^change = sum_{j in M_t \ S_t, j < B_{t+1}} (ell_{t+1,j} - ell_{t,j}) on same domain."""
        if self._prev_state is None:
            return
        prev = self._prev_state
        if prev["block_index"] != block_index:
            return
        surv_mask = prev["gen_mask"] & (~prev["selected_mask"])
        seq_len = ell_cur.shape[1]
        pos_grid = torch.arange(seq_len, device=ell_cur.device, dtype=torch.long).unsqueeze(0)
        before_b_next = pos_grid < boundary_cur.unsqueeze(1)
        valid_surv = surv_mask & before_b_next
        delta = (ell_cur.float() - prev["ell"].float()) * valid_surv.float()
        r_chg = delta.sum(dim=1)
        self.sums["r_change_sum"] += float(r_chg.sum().item())
        self.sums["r_change_count"] += float(ell_cur.shape[0])

    @torch.no_grad()
    def record_batch(
        self,
        *,
        step_idx: int,
        rcd_out: dict[str, Any],
        x0: torch.Tensor,
        gen_tokens: torch.Tensor,
        gen_mask: torch.Tensor,
        block_index: int | None = None,
    ) -> None:
        bsz = gen_tokens.shape[0]
        m = rcd_out["metrics"]
        b_pos = rcd_out["boundary_pos"]
        sel_mask = rcd_out["selected_mask"]
        ell = rcd_out["ell"]

        # Update R_t^change for previous step on identical block domain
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
        # Strictly between (new_b, B_t)
        between = has_new_b.unsqueeze(1) & (pos_grid > new_b.unsqueeze(1)) & before_b
        comm_between = between & (~gen_mask.bool())
        comm_lex_occ = (comm_between & (tbl.role_ids[safe_gen] == ROLE_LEX)).sum(dim=1)
        comm_fmt_occ = (comm_between & (tbl.role_ids[safe_gen] == ROLE_FMT)).sum(dim=1)
        mask_lex_occ = (torch.where(between & gen_mask.bool() & (~sel_mask), ell.float(), torch.zeros_like(ell))).sum(dim=1)

        self.n_row_steps += bsz
        for key in (
            "A_star", "base_opp", "achieved_opp", "opp_deficit",
            "nu", "kl_vs_cp", "kl_vs_plam", "tv_vs_plam",
            "exp_rbar", "logit_tv_cert", "pos0_prob", "pos1_prob",
        ):
            self.sums[key] += float(m[key].sum().item())
        self.sums["binding"] += float(m["binding"].float().sum().item())
        self.sums["unmapped_mass"] += float(m["unmapped_mass_mean"]) * float(bsz)
        self.sums["wall_ms"] += float(m["wall_ms"]) * float(bsz)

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
        for key in ("A_star", "opp_deficit", "kl_vs_cp", "kl_vs_plam", "exp_rbar"):
            ps[key] += float(m[key].sum().item())
        ps["binding"] += float(m["binding"].float().sum().item())
        ps["boundary_eos_events"] += n_b_events
        ps["eos_before_boundary"] += n_before
        ps["eos_behind_boundary"] += n_behind
        ps["occluded_lex_tokens"] += n_lex_occ

        if block_index is not None:
            bk = self.by_block.setdefault(
                int(block_index),
                {"n_steps": 0.0, "binding": 0.0, "boundary_eos_events": 0.0, "opp_deficit": 0.0},
            )
            bk["n_steps"] += float(bsz)
            bk["binding"] += float(m["binding"].float().sum().item())
            bk["boundary_eos_events"] += n_b_events
            bk["opp_deficit"] += float(m["opp_deficit"].sum().item())

        # Compute boundary after commit for R_t^change matching next forward
        b_next = torch.where(has_new_b, new_b, b_pos)
        self._prev_state = {
            "gen_mask": gen_mask.bool().clone(),
            "selected_mask": sel_mask.bool().clone(),
            "ell": ell.detach().clone(),
            "boundary_after": b_next,
            "block_index": block_index,
        }

    def summary(self) -> dict[str, Any]:
        tot = max(1.0, float(self.n_row_steps))
        rc_cnt = self.sums["r_change_count"]
        out: dict[str, Any] = {
            "telemetry_type": "rcd",
            "n_steps": int(self.n_row_steps),
            # Compatibility aliases with Stage2StepTelemetryAccumulator
            "expected_u": round(self.sums["achieved_opp"] / tot, 5),
            "expected_r": round(self.sums["exp_rbar"] / tot, 5),
            "expected_h": 0.0,
            "std_q0_u": 0.0,
            "std_q0_r": 0.0,
            "cov_q0_ur": 0.0,
            "policy_kl_vs_q0": round(self.sums["kl_vs_plam"] / tot, 5),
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
            # RCD-specific exact diagnostics
            "rcd_mean_A_star": round(self.sums["A_star"] / tot, 5),
            "rcd_mean_base_opp": round(self.sums["base_opp"] / tot, 5),
            "rcd_mean_achieved_opp": round(self.sums["achieved_opp"] / tot, 5),
            "rcd_mean_opp_deficit": round(self.sums["opp_deficit"] / tot, 5),
            "rcd_binding_rate": round(self.sums["binding"] / tot, 5),
            "rcd_mean_nu": round(self.sums["nu"] / tot, 5),
            "rcd_mean_kl_vs_cp": round(self.sums["kl_vs_cp"] / tot, 5),
            "rcd_mean_kl_vs_plam": round(self.sums["kl_vs_plam"] / tot, 5),
            "rcd_mean_tv_vs_plam": round(self.sums["tv_vs_plam"] / tot, 5),
            "rcd_mean_exp_rbar": round(self.sums["exp_rbar"] / tot, 5),
            "rcd_mean_logit_tv_cert": round(self.sums["logit_tv_cert"] / tot, 5),
            "rcd_mean_pos0_prob": round(self.sums["pos0_prob"] / tot, 5),
            "rcd_mean_pos1_prob": round(self.sums["pos1_prob"] / tot, 5),
            "rcd_mean_unmapped_mass": round(self.sums["unmapped_mass"] / tot, 6),
            "rcd_mean_r_change": round(self.sums["r_change_sum"] / max(1.0, rc_cnt), 5) if rc_cnt > 0 else 0.0,
            "rcd_r_change_count": int(rc_cnt),
            "rcd_mean_wall_ms": round(self.sums["wall_ms"] / tot, 4),
            "occluded_lex_tokens_total": int(self.sums["occluded_lex_tokens"]),
            "occluded_fmt_tokens_total": int(self.sums["occluded_fmt_tokens"]),
            "by_phase": {},
            "by_block": {},
        }
        for ph, ps in self.phases.items():
            pn = ps["n_steps"]
            dpn = max(1.0, pn)
            out["by_phase"][ph] = {
                "n_steps": int(pn),
                "expected_u": round(ps["A_star"] / dpn, 5) if pn else 0.0,
                "expected_r": round(ps["exp_rbar"] / dpn, 5) if pn else 0.0,
                "expected_h": 0.0,
                "std_q0_u": 0.0,
                "std_q0_r": 0.0,
                "policy_kl_vs_q0": round(ps["kl_vs_plam"] / dpn, 5) if pn else 0.0,
                "ess": 1.0,
                "boundary_eos_event_rate": round(ps["boundary_eos_events"] / dpn, 4) if pn else 0.0,
                "eos_before_boundary": int(ps["eos_before_boundary"]),
                "eos_behind_boundary": int(ps["eos_behind_boundary"]),
                "committed_content_occluded_tokens": int(ps["occluded_lex_tokens"]),
                "rcd_mean_opp_deficit": round(ps["opp_deficit"] / dpn, 5) if pn else 0.0,
                "rcd_binding_rate": round(ps["binding"] / dpn, 5) if pn else 0.0,
                "rcd_mean_kl_vs_cp": round(ps["kl_vs_cp"] / dpn, 5) if pn else 0.0,
            }
        for b_idx, bk in sorted(self.by_block.items()):
            bn = max(1.0, bk["n_steps"])
            out["by_block"][str(b_idx)] = {
                "n_steps": int(bk["n_steps"]),
                "binding_rate": round(bk["binding"] / bn, 5),
                "boundary_eos_event_rate": round(bk["boundary_eos_events"] / bn, 4),
                "mean_opp_deficit": round(bk["opp_deficit"] / bn, 5),
            }
        return out


@torch.no_grad()
def _eval_unconstrained_cp_stats(
    states: Sequence[tuple[torch.Tensor, torch.Tensor, int]],
    *,
    tau_prime: float,
    lam_prime: float,
    tau_ref: float = 0.15,
) -> tuple[float, float]:
    """Compute mean (KL(Q_ctrl || CP_ref), E_{Q_ctrl}[R_bar]) across sampled states."""
    if not states:
        return 0.0, 0.0
    tot_kl = 0.0
    tot_r = 0.0
    for m_vec, r_vec, k_val in states:
        m64 = m_vec.double()
        r64 = r_vec.double()
        n_m = m64.numel()
        k_eff = min(int(k_val), n_m)
        if k_eff <= 0 or k_eff >= n_m:
            tot_r += float(r64[:k_eff].sum().item()) if k_eff > 0 else 0.0
            continue
        u_ref = m64 / float(tau_ref)
        u_ctrl = m64 / float(tau_prime) - float(lam_prime) * r64
        E_ref = torch.full((n_m + 1, k_eff + 1), _NEG_INF, dtype=torch.float64, device=m64.device)
        E_ctrl = torch.full((n_m + 1, k_eff + 1), _NEG_INF, dtype=torch.float64, device=m64.device)
        E_ref[:, 0] = 0.0
        E_ctrl[:, 0] = 0.0
        for j in range(n_m - 1, -1, -1):
            max_b = min(k_eff, n_m - j)
            E_ref[j, 1 : max_b + 1] = torch.logaddexp(E_ref[j + 1, 1 : max_b + 1], u_ref[j] + E_ref[j + 1, 0:max_b])
            E_ctrl[j, 1 : max_b + 1] = torch.logaddexp(E_ctrl[j + 1, 1 : max_b + 1], u_ctrl[j] + E_ctrl[j + 1, 0:max_b])

        # Exact expected m and r under Q_ctrl via forward marginal DP
        M_dp = torch.zeros((n_m + 1, k_eff + 1), dtype=torch.float64, device=m64.device)
        R_dp = torch.zeros((n_m + 1, k_eff + 1), dtype=torch.float64, device=m64.device)
        for j in range(n_m - 1, -1, -1):
            max_b = min(k_eff, n_m - j)
            log_take = (u_ctrl[j] + E_ctrl[j + 1, 0:max_b] - E_ctrl[j, 1 : max_b + 1]).clamp(max=0.0)
            p_take = torch.where(E_ctrl[j, 1 : max_b + 1] > -1e290, torch.exp(log_take), torch.zeros_like(log_take))
            M_dp[j, 1 : max_b + 1] = p_take * (m64[j] + M_dp[j + 1, 0:max_b]) + (1.0 - p_take) * M_dp[j + 1, 1 : max_b + 1]
            R_dp[j, 1 : max_b + 1] = p_take * (r64[j] + R_dp[j + 1, 0:max_b]) + (1.0 - p_take) * R_dp[j + 1, 1 : max_b + 1]

        exp_m = float(M_dp[0, k_eff].item())
        exp_r = float(R_dp[0, k_eff].item())
        kl = (
            (1.0 / float(tau_prime) - 1.0 / float(tau_ref)) * exp_m
            - float(lam_prime) * exp_r
            - float((E_ctrl[0, k_eff] - E_ref[0, k_eff]).item())
        )
        tot_kl += max(0.0, kl)
        tot_r += exp_r

    n = float(len(states))
    return tot_kl / n, tot_r / n


def calibrate_unconstrained_control(
    states: Sequence[tuple[torch.Tensor, torch.Tensor, int]],
    *,
    target_kl: float,
    target_rbar: float,
    tau_ref: float = 0.15,
) -> dict[str, float]:
    """Calibrate (tau', lam') for Q_ctrl(S) \\propto exp(sum m/tau' - lam' R_bar) to match RCD."""
    if not states:
        return {
            "tau_prime": float(tau_ref),
            "lam_prime": 18.0,
            "target_kl": float(target_kl),
            "achieved_kl": 0.0,
            "target_rbar": float(target_rbar),
            "achieved_rbar": 0.0,
            "residual_kl": float(target_kl),
            "residual_rbar": float(target_rbar),
        }

    kl_scale = max(float(target_kl), 1e-4)
    r_scale = max(float(target_rbar), 1e-4)

    def loss_fn(tp: float, lp: float) -> tuple[float, float, float]:
        ak, ar = _eval_unconstrained_cp_stats(states, tau_prime=tp, lam_prime=lp, tau_ref=tau_ref)
        err = ((ak - target_kl) / kl_scale) ** 2 + ((ar - target_rbar) / r_scale) ** 2
        return err, ak, ar

    best = (float("inf"), float(tau_ref), 18.0, 0.0, 0.0)
    tau_grid = [0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.35, 0.50]
    lam_grid = [0.0, 6.0, 12.0, 18.0, 24.0, 36.0]
    for tp in tau_grid:
        for lp in lam_grid:
            err, ak, ar = loss_fn(tp, lp)
            if err < best[0]:
                best = (err, tp, lp, ak, ar)

    # Coordinate refinement around best grid point
    _, cur_t, cur_l, cur_ak, cur_ar = best
    dt, dl = 0.04, 4.0
    for _ in range(10):
        improved = False
        for nt, nl in (
            (cur_t + dt, cur_l),
            (max(0.03, cur_t - dt), cur_l),
            (cur_t, cur_l + dl),
            (cur_t, max(0.0, cur_l - dl)),
            (cur_t + dt, max(0.0, cur_l - dl)),
            (max(0.03, cur_t - dt), cur_l + dl),
        ):
            err, ak, ar = loss_fn(nt, nl)
            if err < best[0]:
                best = (err, nt, nl, ak, ar)
                cur_t, cur_l, cur_ak, cur_ar = nt, nl, ak, ar
                improved = True
        if not improved:
            dt *= 0.5
            dl *= 0.5

    return {
        "tau_prime": round(float(best[1]), 6),
        "lam_prime": round(float(best[2]), 6),
        "target_kl": float(target_kl),
        "achieved_kl": float(best[3]),
        "target_rbar": float(target_rbar),
        "achieved_rbar": float(best[4]),
        "residual_kl": float(best[3] - target_kl),
        "residual_rbar": float(best[4] - target_rbar),
    }
