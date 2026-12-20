"""CPSC: contrast each content token against what the model expected on the blank canvas (torch only).

For a masked position j with current logits z and blank-canvas log-probabilities log p0:

    P(stop)        = the model's own softmax mass on the stop tokens (never altered)
    P(token v)     ∝ exp(log_softmax(z)[v] - lam * log p0[v])   for v in the content head,
    content head   = {v : p(v) >= alpha * max content p}

The head is the plausibility constraint of contrastive decoding: without it, tokens the blank canvas found
nearly impossible would be promoted. Nothing is subtracted while the response canvas is still fully masked.
`lam = 0` is plain T=1 sampling restricted to the head. See docs/current/PHASE_B_THEME_COUNCIL.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

# Keeps `lam * log p0` finite when the prior underflows to zero.
MIN_LOG_PRIOR = -100.0


@dataclass(frozen=True)
class PriorContrast:
    """Settings of one contrasted run.

    Controls: `static_log_prior` [V] replaces the blank canvas (token frequency); `self_prior` subtracts the
    current prediction instead, which is exactly temperature 1 / (1 - lam) inside the same head.
    """

    lam: float
    alpha: float = 0.1
    static_log_prior: torch.Tensor | None = None
    self_prior: bool = False


def prior_contrast_probs(
    logits: torch.Tensor,
    stop_token_ids: Sequence[int],
    log_prior: torch.Tensor,
    lam: float | torch.Tensor,
    alpha: float,
    raw_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sampling distribution described in the module docstring. `log_prior` and `lam` broadcast to `logits`."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    logits = logits.float()
    stop_ids = [int(s) for s in stop_token_ids if 0 <= int(s) < logits.shape[-1]]
    if raw_probs is None:
        raw_probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    log_probs[..., stop_ids] = float("-inf")
    outside = log_probs < log_probs.amax(dim=-1, keepdim=True) + math.log(alpha)
    scores = log_probs - lam * log_prior.clamp_min(MIN_LOG_PRIOR)
    scores.masked_fill_(outside, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    del log_probs, outside, scores
    stop_raw = raw_probs[..., stop_ids]
    probs *= (1.0 - stop_raw.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    probs[..., stop_ids] = stop_raw
    return probs


class ContrastState:
    """Per-batch memory of the blank-canvas prediction, filled by the first forward pass."""

    def __init__(self, config: PriorContrast) -> None:
        self.config = config
        self._blank: torch.Tensor | None = None

    def probs(
        self,
        gen_logits: torch.Tensor,
        gen_mask: torch.Tensor,
        stop_token_ids: Sequence[int],
        raw_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`gen_logits` [B, L, V] over the response canvas, `gen_mask` [B, L] true where still masked."""
        if self._blank is None:
            if not bool(gen_mask.all()):
                raise ValueError("prior contrast needs the first forward pass to see a fully masked response")
            self._blank = F.log_softmax(gen_logits.float(), dim=-1)
        static = self.config.static_log_prior
        if self.config.self_prior:
            prior = F.log_softmax(gen_logits.float(), dim=-1)
        else:
            prior = self._blank if static is None else static.to(gen_logits.device)
        revealed = (~gen_mask).any(dim=1)
        lam = (self.config.lam * revealed.float())[:, None, None]
        return prior_contrast_probs(gen_logits, stop_token_ids, prior, lam, self.config.alpha, raw_probs=raw_probs)


def static_log_prior(counts_path: str | Path, question_id: str, vocab_size: int) -> torch.Tensor:
    """Add-one log frequency of every token over the outputs to all OTHER questions.

    The file (scripts/build_token_freq.py) holds `ids` [Q] and sparse rows `question`, `token`, `count`.
    """
    data = np.load(counts_path)
    ids = [str(q) for q in data["ids"]]
    if question_id not in ids:
        raise KeyError(f"question {question_id!r} is not in {counts_path}")
    keep = data["question"] != ids.index(question_id)
    counts = np.bincount(data["token"][keep], weights=data["count"][keep], minlength=vocab_size)
    if counts.shape[0] != vocab_size:
        raise ValueError(f"token ids in {counts_path} exceed vocab size {vocab_size}")
    return torch.from_numpy(np.log((counts + 1.0) / (counts.sum() + vocab_size))).float()
