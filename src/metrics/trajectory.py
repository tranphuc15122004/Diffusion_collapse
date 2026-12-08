"""Tier-3 diffusion trajectory diagnostics (EBLR, H_order, rho_LTR, Delta C_wrong)."""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from scipy.stats import spearmanr

DEFAULT_STOP_TOKEN_IDS = (151643, 151645)  # <|endoftext|>, <|im_end|>


def safe_decode_ids(tokenizer: Any, ids: Sequence[int] | Iterable[int], skip_special_tokens: bool = False) -> str:
    """Decode token IDs safely even when padded/unmapped logit IDs produce None tokens."""
    id_list = [int(tid) for tid in ids]
    try:
        return tokenizer.decode(id_list, skip_special_tokens=skip_special_tokens)
    except (TypeError, ValueError):
        clean_ids = [
            tid for tid in id_list
            if tokenizer.convert_ids_to_tokens(tid) is not None
        ]
        if not clean_ids:
            return ""
        return tokenizer.decode(clean_ids, skip_special_tokens=skip_special_tokens)


def mask_tau_active_pre_eos(
    gen_ids: np.ndarray,
    tau_matrix: np.ndarray,
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero out unmask steps at/after the first EOS/IM_END token per sample.

    Returns:
        (masked_tau, active_lengths) where active_lengths has shape (N,).
    """
    gen = np.asarray(gen_ids)
    tau = np.asarray(tau_matrix, dtype=np.int64).copy()
    if gen.shape != tau.shape:
        raise ValueError(f"Shape mismatch: gen_ids {gen.shape} vs tau {tau.shape}")

    stop_set = set(int(x) for x in stop_token_ids)
    active_lengths = np.zeros(gen.shape[0], dtype=np.int64)
    for r in range(gen.shape[0]):
        cut = gen.shape[1]
        for idx, tid in enumerate(gen[r].tolist()):
            if tid in stop_set:
                cut = idx
                break
        active_lengths[r] = cut
        if cut < tau.shape[1]:
            tau[r, cut:] = 0
    return tau, active_lengths


def compute_eblr(
    token_ids: Sequence[int],
    unmask_steps: Sequence[int],
    tokenizer: Any,
    boilerplate_tokens: Iterable[str],
    total_steps: int,
    early_frac: float = 0.25,
    eos_ids: Iterable[int] = DEFAULT_STOP_TOKEN_IDS,
) -> float:
    """Fraction of early-unmasked tokens (1 <= tau <= floor(early_frac * T)) that are boilerplate/function words."""
    bp_set = {str(t).lower() for t in boilerplate_tokens}
    early_cutoff = max(1, int(math.floor(early_frac * total_steps)))
    eos_set = set(eos_ids)

    early_total = 0
    early_bp = 0
    for tid, step in zip(token_ids, unmask_steps):
        if int(tid) in eos_set or int(step) <= 0:
            continue
        if int(step) <= early_cutoff:
            early_total += 1
            surf = safe_decode_ids(tokenizer, [int(tid)], skip_special_tokens=True).strip().lower()
            if not surf or surf in bp_set or all(not ch.isalnum() for ch in surf):
                early_bp += 1
    return float(early_bp / early_total) if early_total > 0 else 0.0


def compute_unmask_order_metrics(
    tau_matrix: np.ndarray,
    min_active_tokens: int = 4,
) -> dict[str, float]:
    """Compute Unmasking Order Entropy (H_order, bits) and Left-to-Right correlation (rho_LTR).

    Args:
        tau_matrix: Array of shape (K, L) containing 1-indexed unmask steps per sample k and position j.
                    Positions with tau <= 0 (e.g. post-EOS padding) are ignored.
        min_active_tokens: Minimum number of active tokens required in a sequence to compute rho_LTR.
    """
    tau = np.asarray(tau_matrix, dtype=np.int64)
    if tau.ndim != 2 or tau.shape[0] == 0 or tau.shape[1] == 0:
        raise ValueError(f"Expected 2D non-empty tau_matrix, got {tau.shape}")

    k_runs, seq_len = tau.shape

    pos_entropies: list[float] = []
    for j in range(seq_len):
        col = tau[:, j]
        col = col[col > 0]
        if col.size < 2:
            continue
        _, counts = np.unique(col, return_counts=True)
        probs = counts / counts.sum()
        ent = -np.sum(probs * np.log2(probs))
        pos_entropies.append(float(ent))

    rhos: list[float] = []
    active_counts = (tau > 0).sum(axis=1)
    for k in range(k_runs):
        row = tau[k]
        valid = row > 0
        if valid.sum() < min_active_tokens:
            continue
        vals = row[valid]
        if np.all(vals == vals[0]):
            rhos.append(0.0)
            continue
        idx = np.arange(vals.size)
        corr = spearmanr(idx, vals).statistic
        if np.isfinite(corr):
            rhos.append(float(corr))

    return {
        "h_order_bits": float(np.mean(pos_entropies)) if pos_entropies else 0.0,
        "rho_ltr": float(np.mean(rhos)) if rhos else float("nan"),
        "n_valid_rho_seqs": float(len(rhos)),
        "mean_active_tokens": float(np.mean(active_counts)),
    }


def compute_early_eos_flood_metrics(
    gen_ids: np.ndarray,
    unmask_steps: np.ndarray,
    total_steps: int,
    stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    early_frac: float = 0.20,
    trunc_threshold: int = 16,
) -> dict[str, float]:
    """Quantify Early EOS Backward Flood and premature sequence truncation."""
    gen = np.asarray(gen_ids)
    tau = np.asarray(unmask_steps, dtype=np.int64)
    if gen.shape != tau.shape or gen.ndim != 2 or gen.shape[0] == 0:
        raise ValueError(f"Expected non-empty matching 2D arrays, got {gen.shape} vs {tau.shape}")

    stop_set = {int(x) for x in stop_token_ids}
    early_cutoff = max(1, int(math.floor(early_frac * max(1, total_steps))))
    half_len = max(1, gen.shape[1] // 2)
    _, active_lens = mask_tau_active_pre_eos(gen, tau, stop_token_ids=stop_token_ids)

    early_total = 0
    early_eos = 0
    early_prefix_flood = 0
    for r in range(gen.shape[0]):
        early_mask = (tau[r] > 0) & (tau[r] <= early_cutoff)
        early_total += int(early_mask.sum())
        row_ids = gen[r]
        is_stop = np.isin(row_ids, list(stop_set))
        early_eos += int((early_mask & is_stop).sum())
        first_eos = int(active_lens[r])
        if first_eos < half_len and tau[r, first_eos] > 0 and tau[r, first_eos] <= early_cutoff:
            early_prefix_flood += 1

    return {
        "early_eos_token_frac": float(early_eos / early_total) if early_total > 0 else 0.0,
        "early_prefix_eos_rate": float(early_prefix_flood / gen.shape[0]),
        "trunc_rate": float(np.mean(active_lens < trunc_threshold)),
        "mean_active_tokens": float(np.mean(active_lens)),
    }


@torch.no_grad()
def compute_leave_entity_masked_prob(
    model: Any,
    full_sequence_ids: torch.Tensor,
    entity_span: tuple[int, int],
    mask_token_id: int,
    shift_logits: bool = True,
    attention_mask_mode: str = "full",
) -> float:
    """Evaluate final-step probability on a generated entity span with ONLY that span masked.

    Masks positions [start, end) in `full_sequence_ids` (shape [1, L_total]) while keeping
    bidirectional context intact, runs 1 forward pass, and optionally applies Dream's 1-position
    right logit shift (`shift_logits=True`). Set `attention_mask_mode="none"` for LLaDA.
    """
    start, end = entity_span
    if full_sequence_ids.ndim != 2 or full_sequence_ids.shape[0] != 1:
        raise ValueError(f"Expected shape [1, L], got {tuple(full_sequence_ids.shape)}")
    if not (0 <= start < end <= full_sequence_ids.shape[1]):
        raise ValueError(f"Invalid entity_span {entity_span} for length {full_sequence_ids.shape[1]}")

    masked_ids = full_sequence_ids.clone()
    masked_ids[:, start:end] = mask_token_id
    target_ids = full_sequence_ids[0, start:end]

    if attention_mask_mode == "full":
        outputs = model(masked_ids, attention_mask="full")
    elif attention_mask_mode == "none":
        outputs = model(masked_ids, attention_mask=None)
    else:
        raise ValueError(f"Unknown attention_mask_mode: {attention_mask_mode}")
    logits = outputs.logits
    if shift_logits:
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

    span_logits = logits[0, start:end].float()
    probs = torch.softmax(span_logits, dim=-1)
    token_probs = probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return float(token_probs.mean().item())


def extract_entity_token_span(
    gen_ids_row: Sequence[int] | np.ndarray,
    active_len: int,
    tokenizer: Any,
    dataset: str = "popqa_stratified",
) -> tuple[int, int]:
    """Locate the token span [start, end) of the cleaned entity answer within active_len."""
    n_act = min(int(active_len), len(gen_ids_row))
    if n_act <= 0:
        return (0, 0)

    ids = [int(t) for t in gen_ids_row[:n_act]]
    if tokenizer is None:
        return (0, n_act)

    cum_ends: list[int] = []
    for k in range(1, n_act + 1):
        cum_ends.append(len(safe_decode_ids(tokenizer, ids[:k], skip_special_tokens=False)))
    full_text = safe_decode_ids(tokenizer, ids, skip_special_tokens=False)
    if not full_text or not full_text.strip():
        return (0, n_act)

    # Locate the first non-empty QA line (trimming trailing extra turns)
    line_start = 0
    line_end = len(full_text)
    if dataset in ("coverageqa", "popqa_stratified"):
        for stop in ("\nQuestion:", "\n\n"):
            if stop in full_text:
                line_end = min(line_end, full_text.index(stop))
        sub = full_text[:line_end]
        pos = 0
        found = False
        for ln in sub.splitlines(keepends=True):
            if ln.strip():
                line_start = pos
                line_end = pos + len(ln.rstrip("\r\n"))
                found = True
                break
            pos += len(ln)
        if not found:
            return (0, n_act)

    seg = full_text[line_start:line_end]
    rel_start = 0
    rel_end = len(seg)

    # Strip leading whitespace, QA boilerplate prefixes, and surrounding punctuation
    while rel_start < rel_end and seg[rel_start] in " \t\n\"'`.,;:":
        rel_start += 1
    lowered = seg[rel_start:rel_end].lower()
    for prefix in ("answer:", "the answer is", "a:"):
        if lowered.startswith(prefix):
            rel_start += len(prefix)
            break
    while rel_start < rel_end and seg[rel_start] in " \t\n\"'`.,;:":
        rel_start += 1
    while rel_end > rel_start and seg[rel_end - 1] in " \t\n\"'`.,;:":
        rel_end -= 1

    c_start = line_start + rel_start
    c_end = line_start + rel_end
    if c_end <= c_start:
        return (0, n_act)

    tok_start: int | None = None
    tok_end = 0
    prev_end = 0
    for idx, cur_end in enumerate(cum_ends):
        if cur_end > c_start and prev_end < c_end:
            if tok_start is None:
                tok_start = idx
            tok_end = idx + 1
        prev_end = cur_end

    if tok_start is None or tok_end <= tok_start:
        return (0, n_act)
    return (tok_start, tok_end)
