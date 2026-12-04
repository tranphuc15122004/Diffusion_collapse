"""Faithful EOSER, ASS, and TAPS inference interventions for WS-5 factorial & ablation checks."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn


def compute_eoser_gamma(
    step_idx: int,
    total_steps: int,
    min_gamma: float = 0.4,
    max_gamma: float = 1.0,
    mode: str = "linear",
) -> float:
    """Compute step-dependent EOS confidence scaling factor matching yjyddq/EOSER-ASS-RL.

    Args:
        step_idx: 0-indexed step index.
        total_steps: Total denoising steps.
        min_gamma: Initial scaling factor (`0.4` default in `sampling`, `0.01` in `ass_sampling`).
        max_gamma: Final scaling factor (`1.0`).
        mode: `"linear"` (`sampling`) or `"ass"` (`ass_sampling` power-of-2 schedule).
    """
    if float(min_gamma) >= float(max_gamma):
        return float(max_gamma)
    if total_steps <= 1:
        return float(max_gamma)
    if mode == "linear":
        t = min(max(step_idx, 0), total_steps - 1) / float(total_steps - 1)
    elif mode == "ass":
        t = float((2 ** (step_idx + 1) - 1) / (2**total_steps))
        t = min(max(t, 0.0), 1.0)
    else:
        raise ValueError(f"Unknown EOSER mode='{mode}'. Expected 'linear' or 'ass'.")
    return float(min_gamma + (max_gamma - min_gamma) * t)


def apply_eoser_confidence_scaling(
    scores: torch.Tensor,
    x0: torch.Tensor,
    stop_token_ids: Sequence[int],
    step_idx: int,
    total_steps: int,
    min_gamma: float = 1.0,
    max_gamma: float = 1.0,
    mode: str = "linear",
    score_space: str = "prob",
) -> torch.Tensor:
    """Scale position confidence for predicted stop tokens without modifying sampling logits."""
    if float(min_gamma) >= 1.0 and float(max_gamma) >= 1.0:
        return scores
    if not stop_token_ids:
        return scores

    gamma = compute_eoser_gamma(
        step_idx=step_idx,
        total_steps=total_steps,
        min_gamma=min_gamma,
        max_gamma=max_gamma,
        mode=mode,
    )
    if gamma >= 1.0:
        return scores

    is_eos = torch.zeros_like(x0, dtype=torch.bool)
    for sid in stop_token_ids:
        is_eos |= x0 == int(sid)
    if not bool(torch.any(is_eos)):
        return scores

    if score_space == "prob":
        return torch.where(is_eos, scores * gamma, scores)
    if score_space == "neg_entropy":
        return torch.where(is_eos, scores + math.log(max(gamma, 1e-6)), scores)
    raise ValueError(f"Unknown score_space='{score_space}'. Expected 'prob' or 'neg_entropy'.")


def apply_pos0_stop_veto(
    gen_logits: torch.Tensor,
    gen_mask: torch.Tensor,
    stop_token_ids: Sequence[int],
) -> torch.Tensor:
    """Forbid stop tokens at generation position 0 while position 0 remains masked."""
    if not stop_token_ids or gen_logits.ndim != 3 or gen_logits.shape[1] == 0:
        return gen_logits
    pos0_masked = gen_mask[:, 0].bool()
    if not bool(torch.any(pos0_masked)):
        return gen_logits
    out = gen_logits.clone()
    vocab_n = out.shape[-1]
    for sid in stop_token_ids:
        sid_i = int(sid)
        if 0 <= sid_i < vocab_n:
            out[pos0_masked, 0, sid_i] = -1e9
    return out


def get_ass_transfer_counts(max_new_tokens: int) -> list[int]:
    """Build Ascending Step-Size (ASS) power-of-2 token budget covering all `max_new_tokens`."""
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    counts: list[int] = []
    remaining = int(max_new_tokens)
    step = 0
    while remaining > 0:
        k = 2**step
        if remaining - k <= k:
            counts.append(remaining)
            break
        counts.append(k)
        remaining -= k
        step += 1
    return counts


def _cads_rescale_patch(perturbed: torch.Tensor, clean: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match per-sample mean/std of perturbed prompt patch `[T, D]` to clean patch `[T, D]`."""
    clean_mean = clean.mean(dim=(-2, -1), keepdim=True)
    clean_std = clean.std(dim=(-2, -1), keepdim=True) + eps
    pert_mean = perturbed.mean(dim=(-2, -1), keepdim=True)
    pert_std = perturbed.std(dim=(-2, -1), keepdim=True) + eps
    normed = (perturbed - pert_mean) / pert_std
    return normed * clean_std + clean_mean


class TAPSEmbeddingPerturber:
    """Faithful TAPS (NeurIPS 2026, arXiv:2601.22629v3) prompt-embedding perturbation hook.

    Perturbs ONLY valid non-pad prompt embeddings inside `[start, until]` with cosine annealing,
    CADS-style rescaling, `psi` clean-embedding mix, and per-token L2 norm projection, using a
    dedicated `torch.Generator` independent of token/order sampling RNG.
    """

    def __init__(
        self,
        model: Any,
        prompt_len: int,
        prompt_mask: torch.Tensor | None,
        sigma_max: float = 0.0,
        psi: float = 0.90,
        start: float = 0.10,
        until: float = 0.70,
        anneal: str = "cosine",
        enable_rescale: bool = True,
        noise_seed: int = 42,
    ) -> None:
        self.model = model
        self.prompt_len = int(prompt_len)
        self.prompt_mask = prompt_mask[:, : self.prompt_len].bool() if prompt_mask is not None else None
        self.sigma_max = float(sigma_max)
        self.psi = float(max(0.0, min(1.0, psi)))
        self.start = float(start)
        self.until = float(until)
        self.anneal = str(anneal)
        self.enable_rescale = bool(enable_rescale)
        self.noise_seed = int(noise_seed)
        self.sigma_t = 0.0
        self._handle: Any = None
        self._rng = torch.Generator(device="cpu").manual_seed(self.noise_seed)

    def set_step(self, step_idx: int, total_steps: int) -> float:
        """Update annealed perturbation strength `sigma_t` for 0-indexed `step_idx`."""
        if self.sigma_max <= 0.0 or total_steps <= 0:
            self.sigma_t = 0.0
            return 0.0
        progress = float(np.clip((step_idx + 1) / float(total_steps), 0.0, 1.0))
        if not (self.start <= progress <= self.until):
            self.sigma_t = 0.0
            return 0.0
        if self.anneal == "cosine":
            self.sigma_t = self.sigma_max * float(math.cos(0.5 * math.pi * progress))
        elif self.anneal == "linear":
            self.sigma_t = self.sigma_max * (1.0 - progress)
        else:
            raise ValueError(f"Unknown anneal='{self.anneal}'. Expected 'cosine' or 'linear'.")
        return self.sigma_t

    def _hook(self, module: nn.Module, inp: tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
        if self.sigma_t <= 0.0 or self.sigma_max <= 0.0:
            return out
        if out.ndim != 3 or out.shape[1] < self.prompt_len or self.prompt_len <= 0:
            return out

        out2 = out.clone()
        bsz = out.shape[0]
        for b in range(bsz):
            if self.prompt_mask is not None and b < self.prompt_mask.shape[0]:
                valid_idx = torch.where(self.prompt_mask[b])[0]
            else:
                valid_idx = torch.arange(self.prompt_len, device=out.device)
            n_valid = int(valid_idx.numel())
            if n_valid == 0:
                continue

            clean = out[b, valid_idx, :].float()  # [T_valid, D]
            length_scale = max(0.5, min(1.0, float(n_valid) / 32.0))
            actual_sigma = self.sigma_t * length_scale

            noise_cpu = torch.randn(clean.shape, generator=self._rng, dtype=torch.float32)
            perturbed = clean + noise_cpu.to(device=clean.device) * actual_sigma
            if self.enable_rescale and n_valid >= 2:
                perturbed = _cads_rescale_patch(perturbed, clean, eps=1e-6)

            mixed = self.psi * perturbed + (1.0 - self.psi) * clean
            orig_norm = torch.norm(clean, dim=-1, keepdim=True)
            mixed_norm = torch.norm(mixed, dim=-1, keepdim=True)
            final = (mixed / (mixed_norm + 1e-6)) * orig_norm
            out2[b, valid_idx, :] = final.to(dtype=out.dtype)
        return out2

    def __enter__(self) -> "TAPSEmbeddingPerturber":
        if self.sigma_max > 0.0 and hasattr(self.model, "get_input_embeddings"):
            emb = self.model.get_input_embeddings()
            if emb is not None:
                self._handle = emb.register_forward_hook(self._hook)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
