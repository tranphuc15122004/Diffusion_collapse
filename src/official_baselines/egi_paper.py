"""Paper-faithful EGI (Entropy-Guided Initialization, Jeon et al., 2026, arXiv:2609.34509).

No official public GitHub repository exists for arXiv:2609.34509 as of 2026-12.
This module faithfully follows Algorithm 1:
  - Step 1: Compute Shannon entropy H_i = -sum_v p_i(v) log p_i(v) over masked positions
    (at `egi_entropy_temp`), pick EXACTLY k=1 position i* = argmax_i H_i, sample x_{i*}
    at `egi_init_temp` (paper default: 0.9), and commit only that single position.
  - Steps 2..T: Switch to deterministic Top-Probability Position Selection (Strict TPP),
    evenly distributing the remaining L-1 masked tokens across the remaining T-1 steps.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn.functional as F


def _sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample token indices and their sampling probabilities from 1D or 2D logits."""
    if temperature <= 0.0:
        probs = F.softmax(logits.float(), dim=-1)
        idx = torch.argmax(probs, dim=-1)
        chosen_p = torch.gather(probs, dim=-1, index=idx.unsqueeze(-1)).squeeze(-1)
        return idx, chosen_p

    scaled = logits.float() / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        filtered = sorted_probs.masked_fill(remove, 0.0)
        denom = filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        filtered = filtered / denom
        probs = torch.zeros_like(probs).scatter(-1, sorted_indices, filtered)

    flat = probs.reshape(-1, probs.shape[-1])
    sampled_flat = torch.multinomial(flat, num_samples=1, generator=generator).squeeze(-1)
    sampled = sampled_flat.reshape(probs.shape[:-1])
    chosen_p = torch.gather(probs, dim=-1, index=sampled.unsqueeze(-1)).squeeze(-1)
    return sampled, chosen_p


def _even_transfer_schedule(remaining_masks: int, remaining_steps: int) -> list[int]:
    if remaining_steps <= 0:
        return []
    base = remaining_masks // remaining_steps
    rem = remaining_masks % remaining_steps
    return [base + (1 if s < rem else 0) for s in range(remaining_steps)]


def _forward_logits(
    model: Any,
    x: torch.Tensor,
    *,
    arch: str,
    device: torch.device,
    prompt_len: int | None = None,
) -> torch.Tensor:
    if arch == "dream":
        out = model(x, attention_mask="full", tok_idx=None) if _accepts_tok_idx(model) else model(x)
        logits = out.logits
        if prompt_len is not None and prompt_len > 0:
            # Exact equivalent of torch.cat([logits[:, :1], logits[:, :-1]], dim=1)[:, prompt_len:]
            gen_logits = logits[:, prompt_len - 1 : -1].float()
        else:
            gen_logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1).float()
        del out, logits
        return gen_logits
    out = model(x)
    logits = out.logits
    gen_logits = logits[:, prompt_len:].float() if (prompt_len is not None and prompt_len > 0) else logits.float()
    del out, logits
    return gen_logits


def _accepts_tok_idx(model: Any) -> bool:
    import inspect

    try:
        sig = inspect.signature(model.forward)
        return (
            "tok_idx" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )
    except (TypeError, ValueError):
        return True


@torch.no_grad()
def generate_egi_paper_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    arch: str,
    max_new_tokens: int,
    steps: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    rank_temperature: float = 0.6,
    egi_init_temp: float = 0.9,
    egi_entropy_temp: float = 1.0,
    seed: int = 42,
    mask_token_id: int = 126336,
    stop_token_ids: Sequence[int] = (),
    exclude_mask_logit: bool = True,
) -> dict[str, Any]:
    """Run paper-faithful EGI (k=1 max-entropy init step, then Strict TPP)."""
    bsz = len(prompts)
    if bsz == 0:
        raise ValueError("prompts must be non-empty")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be > 0")
    if steps <= 0:
        raise ValueError("steps must be > 0")

    device = getattr(model, "device", None)
    if device is None:
        try:
            device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device("cpu")

    encoded = tokenizer(prompts, return_tensors="pt", padding=False, add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    prompt_len = int(input_ids.shape[1])

    x = torch.full((bsz, prompt_len + max_new_tokens), int(mask_token_id), dtype=torch.long, device=device)
    x[:, :prompt_len] = input_ids

    unmask_steps = torch.zeros((bsz, max_new_tokens), dtype=torch.int32, device="cpu")
    unmask_probs = torch.zeros((bsz, max_new_tokens), dtype=torch.float32, device="cpu")

    gen_device = device if device.type == "cuda" else torch.device("cpu")
    generator = torch.Generator(device=gen_device)
    generator.manual_seed(int(seed))

    remaining_schedule = [max_new_tokens] if steps == 1 else ([1] + _even_transfer_schedule(max_new_tokens - 1, steps - 1))
    step_mask_entropy_list: list[torch.Tensor] = []
    egi_step1_positions: list[int] = []
    nfe = 0

    for s_idx, k_step in enumerate(remaining_schedule):
        gen_mask = x[:, prompt_len:] == int(mask_token_id)
        if not bool(gen_mask.any()):
            break
        k_eff = min(int(k_step), int(gen_mask.sum(dim=1).max().item()))
        if k_eff <= 0:
            continue

        gen_logits = _forward_logits(model, x, arch=arch, device=device, prompt_len=prompt_len)
        nfe += 1
        if exclude_mask_logit and 0 <= int(mask_token_id) < gen_logits.shape[-1]:
            gen_logits[..., int(mask_token_id)] = float("-inf")

        # Log mask entropy for diagnostics (at egi_entropy_temp)
        ent_probs = F.softmax(gen_logits / max(float(egi_entropy_temp), 1e-6), dim=-1)
        pos_ent = -(torch.special.xlogy(ent_probs, ent_probs)).sum(dim=-1)
        del ent_probs
        row_ent = []
        for b in range(bsz):
            mb = gen_mask[b]
            row_ent.append(float(pos_ent[b, mb].mean().item()) if bool(mb.any()) else 0.0)
        step_mask_entropy_list.append(torch.tensor(row_ent, dtype=torch.float32))

        if s_idx == 0 and steps > 1:
            # Step 1 (EGI Algorithm 1): pick EXACTLY k=1 highest-entropy masked position
            scores = pos_ent.masked_fill(~gen_mask, float("-inf"))
            selected_pos = torch.argmax(scores, dim=-1, keepdim=True)  # (bsz, 1)
            sel_logits = torch.gather(
                gen_logits,
                dim=1,
                index=selected_pos.unsqueeze(-1).expand(-1, -1, gen_logits.shape[-1]),
            ).squeeze(1)
            toks, probs = _sample_from_logits(
                sel_logits,
                temperature=float(egi_init_temp),
                top_p=float(top_p),
                generator=generator,
            )
            for b in range(bsz):
                p_loc = int(selected_pos[b, 0].item())
                if bool(gen_mask[b, p_loc]):
                    x[b, prompt_len + p_loc] = int(toks[b].item())
                    unmask_steps[b, p_loc] = 1
                    unmask_probs[b, p_loc] = float(probs[b].item())
                    egi_step1_positions.append(p_loc)
        else:
            # Steps 2..T: deterministic Strict TPP (rank by max_prob pre-top-p, independent token sample)
            rank_probs = F.softmax(gen_logits / max(float(rank_temperature), 1e-6), dim=-1)
            max_prob = rank_probs.max(dim=-1).values
            del rank_probs
            scores = max_prob.masked_fill(~gen_mask, float("-inf"))
            for b in range(bsz):
                m_cnt = int(gen_mask[b].sum().item())
                kb = min(int(k_step), m_cnt)
                if kb <= 0:
                    continue
                sel_b = torch.topk(scores[b], k=kb).indices  # (kb,)
                sel_logits_b = gen_logits[b, sel_b]
                toks_b, probs_b = _sample_from_logits(
                    sel_logits_b,
                    temperature=float(temperature),
                    top_p=float(top_p),
                    generator=generator,
                )
                for j in range(kb):
                    p_loc = int(sel_b[j].item())
                    x[b, prompt_len + p_loc] = int(toks_b[j].item())
                    unmask_steps[b, p_loc] = s_idx + 1
                    unmask_probs[b, p_loc] = float(probs_b[j].item())
        del gen_logits

    gen_ids = x[:, prompt_len:].detach().cpu()
    texts = [tokenizer.decode(gen_ids[b].tolist(), skip_special_tokens=False) for b in range(bsz)]
    sequences = torch.cat([input_ids.detach().cpu(), gen_ids], dim=1)
    ent_tensor = (
        torch.stack(step_mask_entropy_list, dim=1)
        if step_mask_entropy_list
        else torch.empty((bsz, 0), dtype=torch.float32)
    )
    return {
        "sequences": sequences,
        "gen_ids": gen_ids,
        "texts": texts,
        "prompt_len": prompt_len,
        "step_mask_entropy": ent_tensor,
        "unmask_steps": unmask_steps,
        "unmask_probs": unmask_probs,
        "nfe": int(nfe),
        "egi_step1_positions": egi_step1_positions,
        "official_baseline_meta": {
            "alg": "egi_paper",
            "egi_init_temp": float(egi_init_temp),
            "egi_entropy_temp": float(egi_entropy_temp),
            "step1_k": 1 if steps > 1 else max_new_tokens,
            "step1_positions": egi_step1_positions,
            "nfe": int(nfe),
        },
    }
