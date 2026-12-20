"""Which tokens outside the content head may be sampled at a masked position (torch only).

Every mode samples at T=1 from the model's own probabilities restricted to an admitted set, and leaves the stop
decision at the model's raw probability. The head is {v : p(v) >= alpha * max content p}; the modes differ in
which tokens BELOW the head are admitted as well:

    persist  tokens in the top-k of this step AND of the previous forward pass at the same position (history rule)
    topk     tokens in the top-k of this step only (the same rule without history: the control that matters)
    random   each tail token independently, with the probability that makes the expected admitted tail mass
             equal to the `persist` rule's (control: same amount of tail, no information)

At the first forward pass there is no history, so only the head is admitted. See docs/current/PHASE_B_METHOD.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

MODES = ("persist", "topk", "random")


@dataclass(frozen=True)
class TailAdmission:
    mode: str = "persist"
    k: int = 20
    alpha: float = 0.1
    exempt_stop: bool = True  # False: stop tokens go through the filter like any other token (ablation, topk only)
    use_head: bool = True  # False: no head threshold, the admitted set is the top-k alone (ablation, topk only)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.mode != "topk" and not (self.exempt_stop and self.use_head):
            raise ValueError("exempt_stop=False and use_head=False are ablations of the topk mode only")


class TailState:
    """Per-batch memory of the previous step's top-k tokens, one row per answer and position."""

    def __init__(self, config: TailAdmission) -> None:
        self.config = config
        self._previous: torch.Tensor | None = None  # [B, L, k] token ids

    def probs(
        self,
        gen_logits: torch.Tensor,
        gen_mask: torch.Tensor,
        stop_token_ids: Sequence[int],
        raw_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        logits = gen_logits.float()
        stop_ids = [int(s) for s in stop_token_ids if 0 <= int(s) < logits.shape[-1]]
        if raw_probs is None:
            raw_probs = F.softmax(logits, dim=-1)
        content = F.log_softmax(logits, dim=-1)
        if cfg.exempt_stop:
            content[..., stop_ids] = float("-inf")

        if cfg.use_head:
            head = content >= content.amax(dim=-1, keepdim=True) + math.log(cfg.alpha)
        else:
            head = torch.zeros_like(content, dtype=torch.bool)
        current_ids = content.topk(min(cfg.k, content.shape[-1]), dim=-1).indices
        in_current = torch.zeros_like(head).scatter_(-1, current_ids, True)

        if cfg.mode == "topk":
            admitted = head | in_current
        else:
            persistent = torch.zeros_like(head)
            if self._previous is not None:
                in_previous = torch.zeros_like(head).scatter_(-1, self._previous, True)
                persistent = in_current & in_previous
            if cfg.mode == "persist":
                admitted = head | persistent
            else:
                tail = ~head & content.isfinite()
                share = content.exp().masked_fill(~content.isfinite(), 0.0)
                kept = (share * (persistent & tail)).sum(-1, keepdim=True)
                total = (share * tail).sum(-1, keepdim=True)
                keep_probability = torch.where(total > 0, kept / total.clamp_min(1e-30), torch.zeros_like(total))
                admitted = head | (tail & (torch.rand_like(content) < keep_probability))
        self._previous = current_ids

        scores = content.masked_fill(~admitted, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        if not cfg.exempt_stop:
            return probs
        stop_raw = raw_probs[..., stop_ids]
        probs *= (1.0 - stop_raw.sum(dim=-1, keepdim=True)).clamp_min(0.0)
        probs[..., stop_ids] = stop_raw
        return probs
