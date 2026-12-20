"""Phase B training-free decoder shared by Dream-7B and LLaDA-8B.

One selection step = one forward pass (iso-NFE). Two mechanisms:

1. Prefix-aware EOS deferral. The *frontier* is the first still-masked position, so only there is the
   whole prefix committed. Elsewhere, a position whose stop-token mass is >= `eos_defer_threshold`
   stays masked, and a position that is committed anyway never draws a stop token. A stop token can
   therefore not be committed ahead of its prefix (except in the final step, where every remaining
   position is committed at once).
2. Phase-annealed position noise. Gumbel noise of temperature tau(t) is added to the position scores
   and decays to zero, after which selection is the plain base rule.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from typing import NamedTuple, Sequence

import torch
import torch.nn.functional as F

from src.llada_sampler import _top_p_logits

POSITION_SCORES = ("entropy", "maskgit_plus", "topk_margin")


@dataclass(frozen=True)
class PhaseAwareConfig:
    base_alg: str = "entropy"
    late_alg: str | None = None  # position score used from `switch_frac` onwards
    switch_frac: float = 0.5
    tau_max: float = 1.0
    anneal_end_frac: float = 0.5  # fraction of steps after which tau is 0
    schedule: str = "linear"  # "linear" | "cosine" | "constant"
    eos_gate: str = "defer"  # "defer" | "off"
    eos_defer_threshold: float = 0.5  # 0 => only the frontier is eligible (strict left to right)
    min_active_tokens: int = 1  # leading positions that may never be a stop token

    def __post_init__(self) -> None:
        for name in (self.base_alg, self.late_alg):
            if name is not None and name not in POSITION_SCORES:
                raise ValueError(f"Unknown position score '{name}', expected one of {POSITION_SCORES}")
        if self.schedule not in ("linear", "cosine", "constant"):
            raise ValueError(f"Unknown schedule '{self.schedule}'")
        if self.eos_gate not in ("defer", "off"):
            raise ValueError(f"Unknown eos_gate '{self.eos_gate}'")
        if not 0.0 <= self.eos_defer_threshold <= 1.0:
            raise ValueError("eos_defer_threshold must be in [0, 1]")
        if self.tau_max < 0.0 or self.min_active_tokens < 0:
            raise ValueError("tau_max and min_active_tokens must be non-negative")


def parse_pa_config(text: str | None) -> PhaseAwareConfig:
    """Build a config from a JSON object of overrides; unknown keys are errors."""
    if not text:
        return PhaseAwareConfig()
    overrides = json.loads(text)
    unknown = set(overrides) - {f.name for f in fields(PhaseAwareConfig)}
    if unknown:
        raise ValueError(f"Unknown phase-aware config keys: {sorted(unknown)}")
    return PhaseAwareConfig(**overrides)


def tau_alg_at(step: int, total_steps: int, cfg: PhaseAwareConfig) -> float:
    """Position-noise temperature at 0-based `step`."""
    if cfg.schedule == "constant":
        return cfg.tau_max
    end = cfg.anneal_end_frac * total_steps
    if end <= 0 or step >= end:
        return 0.0
    progress = step / end
    if cfg.schedule == "linear":
        return cfg.tau_max * (1.0 - progress)
    return cfg.tau_max * 0.5 * (1.0 + math.cos(math.pi * progress))


class PhaseStep(NamedTuple):
    tokens: torch.Tensor  # [B, L] canvas after this step
    newly: torch.Tensor  # [B, L] bool, positions committed in this step
    raw_probs: torch.Tensor  # [B, L] T=1 probability of the drawn token (same basis as LEM)
    entropy_bits: torch.Tensor  # [B, L] entropy of the sampling distribution


def phase_aware_step(
    gen_logits: torch.Tensor,
    x_gen: torch.Tensor,
    *,
    mask_token_id: int,
    stop_token_ids: Sequence[int],
    step: int,
    total_steps: int,
    n_transfer: Sequence[int],
    temperature: float,
    top_p: float,
    cfg: PhaseAwareConfig,
) -> PhaseStep:
    """Commit up to `n_transfer[row]` masked positions of the generation canvas.

    Args:
        gen_logits: [B, L, V] logits aligned with `x_gen` (apply any model shift beforehand).
        x_gen: [B, L] current generation canvas.
        step: 0-based step index; the last step commits every remaining position.
    """
    logits = gen_logits.float()
    masked = x_gen == mask_token_id
    gate = cfg.eos_gate == "defer"
    final = step >= total_steps - 1
    stop_ids = [int(s) for s in stop_token_ids if 0 <= int(s) < logits.shape[-1]]
    # Log-normaliser of the untouched logits: T=1 probabilities without holding a [B, L, V] copy.
    log_norm = torch.logsumexp(logits, dim=-1)

    # Leading positions may not be a stop token; edit those logits in place and restore them after.
    head = cfg.min_active_tokens if gate and stop_ids else 0
    saved = logits[:, :head, stop_ids].clone()
    logits[:, :head, stop_ids] = float("-inf")
    if temperature > 0.0:
        scaled = logits / temperature
        if top_p is not None and top_p < 1.0:
            scaled = _top_p_logits(scaled, top_p)
        probs = F.softmax(scaled, dim=-1)
        del scaled
    else:
        probs = F.softmax(logits, dim=-1)
    logits[:, :head, stop_ids] = saved

    # Everything that depends on the full sampling distribution is read before `probs` is edited.
    neg_entropy = torch.special.xlogy(probs, probs).sum(dim=-1)
    margin = None
    if "topk_margin" in (cfg.base_alg, cfg.late_alg):
        top2 = torch.topk(probs, k=2, dim=-1).values
        margin = top2[..., 0] - top2[..., 1]

    eligible = masked
    if gate and stop_ids and not final:
        positions = torch.arange(x_gen.shape[1], device=x_gen.device).unsqueeze(0)
        first_masked = torch.where(masked, positions, x_gen.shape[1]).min(dim=1, keepdim=True).values
        beyond = positions != first_masked
        stop_mass = probs[..., stop_ids].sum(dim=-1)
        # The cap keeps a nucleus made only of stop tokens (mass 1 up to rounding) deferred.
        deferred = beyond & (stop_mass >= min(cfg.eos_defer_threshold, 1.0 - 1e-6))
        eligible = masked & ~deferred
        strip = (beyond & ~deferred).unsqueeze(-1)
        probs[..., stop_ids] = probs[..., stop_ids].masked_fill(strip, 0.0)

    if temperature > 0.0:
        drawn = torch.distributions.Categorical(probs=probs).sample()
    else:
        drawn = probs.argmax(dim=-1)

    late = cfg.late_alg is not None and step >= cfg.switch_frac * total_steps
    score_name = cfg.late_alg if late else cfg.base_alg
    if score_name == "maskgit_plus":
        # Stripping never touches a drawn token, so this is its probability before the edit.
        scores = probs.gather(-1, drawn.unsqueeze(-1)).squeeze(-1)
    elif score_name == "topk_margin":
        scores = margin
    else:
        scores = neg_entropy
    tau = tau_alg_at(step, total_steps, cfg)
    if tau > 0.0:
        uniform = torch.rand_like(scores).clamp(1e-9, 1.0 - 1e-7)
        scores = scores / tau - torch.log(-torch.log(uniform))
    scores = scores.masked_fill(~eligible, float("-inf"))

    newly = torch.zeros_like(masked)
    for row in range(x_gen.shape[0]):
        available = int(eligible[row].sum())
        k = available if final else min(int(n_transfer[row]), available)
        if k > 0:
            newly[row, torch.topk(scores[row], k=k).indices] = True

    tokens = torch.where(newly, drawn, x_gen)
    chosen_raw = (logits.gather(-1, drawn.unsqueeze(-1)).squeeze(-1) - log_norm).exp()
    return PhaseStep(tokens, newly, chosen_raw, -neg_entropy / math.log(2.0))
