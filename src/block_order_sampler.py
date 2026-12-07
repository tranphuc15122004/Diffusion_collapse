"""Fixed-budget block diffusion for the SDAR and LLaDA 2 order contrast."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from src.llada_sampler import _sample_block_predictions, select_nonstop_positions

BLOCK_ARCHS = ("sdar", "llada2")


@torch.no_grad()
def generate_block_order_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    arch: str,
    max_new_tokens: int,
    steps: int,
    block_length: int,
    temperature: float,
    top_p: float,
    alg_temp: float,
    seed: int,
    mask_token_id: int,
    stop_token_ids: tuple[int, ...],
) -> dict[str, Any]:
    """Decode aligned blocks with the same number of forwards in both arms."""
    if arch not in BLOCK_ARCHS or block_length <= 0 or max_new_tokens % block_length:
        raise ValueError("Block order decoding requires supported architecture and whole output blocks")
    n_blocks = max_new_tokens // block_length
    if not n_blocks or steps % n_blocks or not 0 < steps // n_blocks <= block_length:
        raise ValueError("Denoising steps must divide evenly into the generated blocks")
    steps_per_block = steps // n_blocks

    torch.manual_seed(seed)
    position_rng = torch.Generator(device=model.device).manual_seed(seed ^ 0x6A09E667)
    encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    ids, valid = (encoded[key].to(model.device) for key in ("input_ids", "attention_mask"))
    pad = (-ids.shape[1]) % block_length
    prompt_len = ids.shape[1] + pad
    x = F.pad(F.pad(ids, (pad, 0), value=tokenizer.pad_token_id), (0, max_new_tokens), value=mask_token_id)
    valid = F.pad(F.pad(valid, (pad, 0)), (0, max_new_tokens), value=1).bool()
    position_ids = (valid.long().cumsum(-1) - 1).clamp_min(0)
    block_ids = torch.arange(x.shape[-1], device=x.device) // block_length
    allowed = (block_ids[:, None] >= block_ids[None, :]) & valid[:, None, :]
    # Let padding queries attend to themselves so no attention row is fully masked.
    allowed |= (~valid[:, :, None]) & torch.eye(x.shape[-1], device=x.device, dtype=torch.bool)
    attention = allowed[:, None]
    if arch == "llada2":
        attention = attention.to(torch.bfloat16).log()

    bsz = x.shape[0]
    unmask_steps = torch.zeros((bsz, max_new_tokens), dtype=torch.long, device=x.device)
    unmask_probs = torch.zeros_like(unmask_steps, dtype=torch.float32)
    mask_entropy = []
    stop_ids = x.new_tensor(stop_token_ids)
    per_step, extra = divmod(block_length, steps_per_block)
    nfe = 0
    for offset in range(0, max_new_tokens, block_length):
        start = prompt_len + offset
        end = start + block_length
        block = x[:, start:end]
        for step in range(steps_per_block):
            masked = block == mask_token_id
            out = model(x[:, :end], attention_mask=attention[:, :, :end, :end],
                        position_ids=position_ids[:, :end], use_cache=False)
            nfe += 1
            logits = out.logits[:, start:end].float()
            logits[..., mask_token_id] = -torch.inf
            tokens, raw_prob, scores, _, _, _, entropy = _sample_block_predictions(logits, temperature, top_p)
            mask_entropy.append(((entropy * masked).sum(1) / masked.sum(1).clamp_min(1)).cpu())
            k = per_step + int(step < extra)
            if alg_temp > 0:
                stops = torch.isin(tokens, stop_ids)
                selected = torch.stack([
                    select_nonstop_positions(scores[i], masked[i], stops[i], k, alg_temp, position_rng)[0]
                    for i in range(bsz)
                ])
            else:
                selected = scores.masked_fill(~masked, -torch.inf).topk(k, dim=-1).indices
            block.scatter_(1, selected, tokens.gather(1, selected))
            positions = selected + offset
            unmask_steps.scatter_(1, positions, nfe)
            unmask_probs.scatter_(1, positions, raw_prob.gather(1, selected))

    gen_ids = x[:, prompt_len:].cpu()
    stop_mask = torch.isin(gen_ids, stop_ids.cpu())
    lengths = torch.where(stop_mask.any(1), stop_mask.long().argmax(1), max_new_tokens)
    texts = [tokenizer.decode(row[:n].tolist(), skip_special_tokens=True) for row, n in zip(gen_ids, lengths)]
    return {
        "texts": texts,
        "gen_ids": gen_ids,
        "unmask_steps": unmask_steps.cpu(),
        "unmask_probs": unmask_probs.cpu(),
        "step_mask_entropy": torch.stack(mask_entropy, dim=1),
        "nfe": nfe,
    }
