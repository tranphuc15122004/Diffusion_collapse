"""Faithful training-free DAEDAL sampler (Li et al., ICLR 2026) for LLaDA & Dream."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F


def _forward_daedal_logits(
    model: Any,
    x: torch.Tensor,
    full_attn_mask: torch.Tensor,
    arch: str,
) -> torch.Tensor:
    """Run one forward pass and return float32 logits aligned with token positions."""
    has_pad_or_mask = bool(torch.any(full_attn_mask == 0))
    if arch == "dream":
        if has_pad_or_mask:
            tok_idx = full_attn_mask.long().cumsum(-1) - 1
            tok_idx.masked_fill_(full_attn_mask == 0, 1)
            attn_arg: Any = torch.logical_and(
                full_attn_mask.unsqueeze(1).unsqueeze(-2),
                full_attn_mask.unsqueeze(1).unsqueeze(-1),
            )
        else:
            tok_idx = None
            attn_arg = "full"
        logits = model(x, attention_mask=attn_arg, tok_idx=tok_idx).logits
        # Dream shifts logits 1 token right so position j predicts x[:, j]
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return logits.float()

    use_mask = full_attn_mask if has_pad_or_mask else None
    logits = model(x, attention_mask=use_mask, use_cache=False).logits
    return logits.float()


def _calculate_eos_confidence(
    logits: torch.Tensor,
    total_lengths: torch.Tensor,
    prompt_len: int,
    eos_check_tokens: int,
    stop_token_ids: Sequence[int],
) -> torch.Tensor:
    """Measure trailing-window EOS probability mass over predicted stop tokens."""
    bsz, _, vocab_n = logits.shape
    valid_stops = [int(sid) for sid in stop_token_ids if 0 <= int(sid) < vocab_n]
    if not valid_stops:
        return torch.zeros(bsz, device=logits.device, dtype=torch.float32)

    stop_set = set(valid_stops)
    confidences = F.softmax(logits.float(), dim=-1)
    predicted_tokens = torch.argmax(logits, dim=-1)
    batch_eos_confidences: list[float] = []
    denom = float(max(1, eos_check_tokens))

    for i in range(bsz):
        eos_confs: list[float] = []
        start_scan = int(total_lengths[i].item()) - 1
        for pos in range(start_scan, prompt_len - 1, -1):
            if len(eos_confs) >= eos_check_tokens:
                break
            if int(predicted_tokens[i, pos].item()) in stop_set:
                eos_mass = float(sum(confidences[i, pos, sid].item() for sid in valid_stops))
                eos_confs.append(eos_mass)
        batch_eos_confidences.append(sum(eos_confs) / denom)
    return torch.tensor(batch_eos_confidences, device=logits.device, dtype=torch.float32)


@torch.no_grad()
def generate_daedal_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    arch: str,
    max_new_tokens: int,
    temperature: float = 0.6,
    block_length: int = 32,
    high_conf_threshold: float = 0.90,
    low_conf_threshold: float = 0.10,
    expansion_factor: int = 8,
    eos_confidence_threshold: float = 0.50,
    expand_eos_confidence_threshold: float = 0.90,
    initial_gen_length: int | None = None,
    eos_check_tokens: int | None = None,
    mask_token_id: int = 126336,
    stop_token_ids: Sequence[int] = (126081, 126348),
    seed: int = 42,
) -> dict[str, Any]:
    """Run DAEDAL two-stage dynamic-length denoising on a batch for LLaDA or Dream."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    prompt_mask = enc["attention_mask"].to(model.device)
    bsz, prompt_len = input_ids.shape
    device = input_ids.device

    stop_tuple = tuple(int(s) for s in stop_token_ids)
    primary_eos = stop_tuple[0]

    init_len = initial_gen_length if initial_gen_length is not None else (32 if max_new_tokens <= 64 else 64)
    init_len = max(1, min(max_new_tokens, int(init_len)))
    if eos_check_tokens is None:
        check_toks = min(32, max(1, init_len // 2 if max_new_tokens <= 64 else 32))
    else:
        check_toks = max(1, min(init_len, int(eos_check_tokens)))

    def _build_attn_mask(total_lengths: torch.Tensor, cur_width: int) -> torch.Tensor:
        ar = torch.arange(cur_width, device=device).unsqueeze(0).expand(bsz, -1)
        m = (ar < total_lengths.unsqueeze(1)).long()
        m[:, :prompt_len] = prompt_mask.long()
        return m

    gen_lengths = torch.full((bsz,), init_len, dtype=torch.long, device=device)
    x = torch.full((bsz, prompt_len + init_len), mask_token_id, dtype=torch.long, device=device)
    x[:, :prompt_len] = input_ids
    nfe = 0
    stage1_nfe = 0

    # Stage 1: Initial Length Adjustment via trailing EOS confidence
    max_stage1_iters = max(1, (max_new_tokens - init_len) // max(1, expansion_factor) + 2)
    for _ in range(max_stage1_iters):
        total_lengths = prompt_len + gen_lengths
        attn_pre = _build_attn_mask(total_lengths, x.shape[1])
        logits_pre = _forward_daedal_logits(model, x, attn_pre, arch=arch)
        nfe += 1
        stage1_nfe += 1
        eos_conf = _calculate_eos_confidence(logits_pre, total_lengths, prompt_len, check_toks, stop_tuple)
        to_expand = (eos_conf < eos_confidence_threshold) & (gen_lengths < max_new_tokens)
        if not bool(torch.any(to_expand).item()):
            break
        new_gen_lengths = gen_lengths.clone()
        new_gen_lengths[to_expand] = torch.clamp(gen_lengths[to_expand] + expansion_factor, max=max_new_tokens)
        if int(new_gen_lengths.max().item()) <= int(gen_lengths.max().item()):
            break
        new_width = prompt_len + int(new_gen_lengths.max().item())
        new_x = torch.full((bsz, new_width), primary_eos, dtype=torch.long, device=device)
        for i in range(bsz):
            old_tot = prompt_len + int(gen_lengths[i].item())
            new_x[i, :old_tot] = x[i, :old_tot]
            if bool(to_expand[i].item()):
                new_tot = prompt_len + int(new_gen_lengths[i].item())
                new_x[i, old_tot:new_tot] = mask_token_id
        x = new_x
        gen_lengths = new_gen_lengths

    # Allocate trailing EOS buffer capped at max_new_tokens
    eos_buffer = check_toks // 2
    new_gen_lengths_eos = torch.clamp(gen_lengths + eos_buffer, max=max_new_tokens)
    inter_width = prompt_len + int(new_gen_lengths_eos.max().item())
    inter_x = torch.full((bsz, inter_width), primary_eos, dtype=torch.long, device=device)
    for i in range(bsz):
        inter_x[i, :prompt_len] = x[i, :prompt_len]
        inter_x[i, prompt_len : prompt_len + int(gen_lengths[i].item())] = mask_token_id
    x = inter_x
    gen_lengths = new_gen_lengths_eos

    # Stage 2: Blockwise Denoising + Iterative Mask Insertion
    current_pos = torch.full((bsz,), prompt_len, dtype=torch.long, device=device)
    denoise_only = torch.zeros(bsz, dtype=torch.bool, device=device)
    step_mask_entropy_list: list[torch.Tensor] = []

    unmask_steps_lists: list[list[int]] = [[0] * int(gen_lengths[i].item()) for i in range(bsz)]
    unmask_probs_lists: list[list[float]] = [[0.0] * int(gen_lengths[i].item()) for i in range(bsz)]

    max_stage2_steps = max_new_tokens + 32
    stage2_step = 0
    stage2_nfe = 0
    while bool((current_pos < prompt_len + gen_lengths).any().item()) and stage2_step < max_stage2_steps:
        stage2_step += 1
        total_lengths = prompt_len + gen_lengths
        x_before = x.clone()
        for i in range(bsz):
            if int(gen_lengths[i].item()) >= max_new_tokens and not bool(denoise_only[i].item()):
                if int(current_pos[i].item()) < int(total_lengths[i].item()):
                    denoise_only[i] = True

        attn_cur = _build_attn_mask(total_lengths, x.shape[1])
        logits = _forward_daedal_logits(model, x, attn_cur, arch=arch)
        nfe += 1
        stage2_nfe += 1

        if temperature > 0.0:
            u = torch.rand_like(logits, dtype=torch.float32)
            noisy_logits = logits - float(temperature) * torch.log(-torch.log(u.clamp(1e-20, 1.0 - 1e-7)))
        else:
            noisy_logits = logits

        predicted_tokens = torch.argmax(noisy_logits, dim=-1)
        confidences = F.softmax(logits, dim=-1)
        predicted_confidences = torch.gather(confidences, dim=-1, index=predicted_tokens.unsqueeze(-1)).squeeze(-1)
        eos_conf = _calculate_eos_confidence(logits, total_lengths, prompt_len, check_toks, stop_tuple)

        # Track Shannon entropy (bits) over masked tokens within active gen_lengths
        xlogy_vals = torch.special.xlogy(confidences[:, prompt_len:, :], confidences[:, prompt_len:, :])
        tok_ent_bits = -(xlogy_vals / math.log(2.0)).sum(dim=-1)
        ent_row = torch.zeros((bsz,), dtype=torch.float32)
        for i in range(bsz):
            active_end = prompt_len + int(gen_lengths[i].item())
            active_mask = (x[i, prompt_len:active_end] == mask_token_id).float()
            if float(active_mask.sum().item()) > 0.0:
                ent_row[i] = float(
                    (tok_ent_bits[i, : active_end - prompt_len] * active_mask).sum().item()
                    / float(active_mask.sum().item())
                )
        step_mask_entropy_list.append(ent_row)

        block_mask = torch.zeros_like(x, dtype=torch.bool, device=device)
        for i in range(bsz):
            cp = int(current_pos[i].item())
            tl = int(total_lengths[i].item())
            if cp < tl:
                block_mask[i, cp : min(cp + block_length, tl)] = True

        currently_masked = x == mask_token_id
        high_conf_indices = (
            (predicted_confidences > high_conf_threshold)
            & block_mask
            & currently_masked
            & (predicted_tokens != mask_token_id)
        )

        for i in range(bsz):
            cp = int(current_pos[i].item())
            tl = int(total_lengths[i].item())
            if cp >= tl:
                continue
            start_idx, end_idx = cp, min(cp + block_length, tl)
            if not bool(high_conf_indices[i, start_idx:end_idx].any().item()):
                valid_fallback = block_mask[i] & currently_masked[i]
                if not bool(valid_fallback.any().item()):
                    continue
                cand_idx = torch.where(valid_fallback)[0]
                cand_confs = predicted_confidences[i, cand_idx]
                cand_toks = predicted_tokens[i, cand_idx]
                _, sort_order = torch.sort(cand_confs, descending=True)
                best_pos = -1
                for s_idx in sort_order:
                    if int(cand_toks[s_idx].item()) != mask_token_id:
                        best_pos = int(cand_idx[s_idx].item())
                        break
                if best_pos != -1:
                    high_conf_indices[i, best_pos] = True
                else:
                    stuck_logits = logits[i, cand_idx].clone()
                    if 0 <= mask_token_id < stuck_logits.shape[-1]:
                        stuck_logits[:, mask_token_id] = float("-inf")
                    new_confs = F.softmax(stuck_logits, dim=-1)
                    best_confs, best_toks = torch.max(new_confs, dim=-1)
                    pick = int(torch.argmax(best_confs).item())
                    pos_to_fill = int(cand_idx[pick].item())
                    predicted_tokens[i, pos_to_fill] = best_toks[pick]
                    predicted_confidences[i, pos_to_fill] = best_confs[pick]
                    high_conf_indices[i, pos_to_fill] = True

        potential_expand = (
            (predicted_confidences < low_conf_threshold)
            & block_mask
            & currently_masked
            & (~high_conf_indices)
        )
        expand_indices = torch.zeros_like(x, dtype=torch.bool, device=device)
        for i in range(bsz):
            if float(eos_conf[i].item()) >= expand_eos_confidence_threshold or int(gen_lengths[i].item()) >= max_new_tokens:
                continue
            if bool(denoise_only[i].item()) or int(current_pos[i].item()) >= int(total_lengths[i].item()):
                continue
            cand = torch.where(potential_expand[i])[0]
            if cand.numel() > 0:
                _, lowest_local = torch.topk(predicted_confidences[i, cand], k=1, largest=False)
                expand_indices[i, cand[lowest_local]] = True

        # Fill committed positions and log step/prob
        x[high_conf_indices] = predicted_tokens[high_conf_indices]
        for i in range(bsz):
            filled_global = torch.where(high_conf_indices[i])[0]
            for gpos_t in filled_global:
                rel = int(gpos_t.item()) - prompt_len
                if 0 <= rel < len(unmask_steps_lists[i]):
                    unmask_steps_lists[i][rel] = stage2_step
                    unmask_probs_lists[i][rel] = float(predicted_confidences[i, int(gpos_t.item())].item())

        # Expand uncertain [MASK] positions when requested
        if bool(expand_indices.any().item()):
            temp_new_lens = gen_lengths.clone()
            for i in range(bsz):
                exp_cnt = int(expand_indices[i].sum().item())
                if exp_cnt > 0:
                    temp_new_lens[i] = min(int(gen_lengths[i].item()) + exp_cnt * (expansion_factor - 1), max_new_tokens)
            max_new_width = prompt_len + int(temp_new_lens.max().item())
            new_x = torch.full((bsz, max_new_width), primary_eos, dtype=torch.long, device=device)
            new_gen_lengths = torch.zeros_like(gen_lengths)
            new_steps_lists: list[list[int]] = []
            new_probs_lists: list[list[float]] = []

            for i in range(bsz):
                if not bool(expand_indices[i].any().item()):
                    tl = prompt_len + int(gen_lengths[i].item())
                    new_x[i, :tl] = x[i, :tl]
                    new_gen_lengths[i] = gen_lengths[i]
                    new_steps_lists.append(unmask_steps_lists[i])
                    new_probs_lists.append(unmask_probs_lists[i])
                    continue
                new_x[i, :prompt_len] = x[i, :prompt_len]
                write_ptr = prompt_len
                max_row_end = prompt_len + max_new_tokens
                s_list: list[int] = []
                p_list: list[float] = []
                old_tot = prompt_len + int(gen_lengths[i].item())
                for j in range(prompt_len, old_tot):
                    if write_ptr >= max_row_end:
                        break
                    rel = j - prompt_len
                    if bool(expand_indices[i, j].item()):
                        end_write = min(write_ptr + expansion_factor, max_row_end)
                        span = end_write - write_ptr
                        new_x[i, write_ptr:end_write] = mask_token_id
                        s_list.extend([0] * span)
                        p_list.extend([0.0] * span)
                        write_ptr = end_write
                    else:
                        new_x[i, write_ptr] = x[i, j]
                        s_list.append(unmask_steps_lists[i][rel] if rel < len(unmask_steps_lists[i]) else 0)
                        p_list.append(unmask_probs_lists[i][rel] if rel < len(unmask_probs_lists[i]) else 0.0)
                        write_ptr += 1
                new_gen_lengths[i] = write_ptr - prompt_len
                new_steps_lists.append(s_list)
                new_probs_lists.append(p_list)

            x = new_x
            gen_lengths = new_gen_lengths
            unmask_steps_lists = new_steps_lists
            unmask_probs_lists = new_probs_lists

        for i in range(bsz):
            tl = prompt_len + int(gen_lengths[i].item())
            while int(current_pos[i].item()) < tl:
                sc = int(current_pos[i].item())
                ec = min(sc + block_length, tl)
                if sc == ec:
                    break
                if not bool((x[i, sc:ec] == mask_token_id).any().item()):
                    current_pos[i] = sc + block_length
                else:
                    break

        if torch.equal(x, x_before):
            break

    # Normalize output width to exact max_new_tokens (padding shorter dynamic completions with primary_eos)
    gen_ids = torch.full((bsz, max_new_tokens), primary_eos, dtype=torch.long, device="cpu")
    unmask_steps = torch.zeros((bsz, max_new_tokens), dtype=torch.int32, device="cpu")
    unmask_probs = torch.zeros((bsz, max_new_tokens), dtype=torch.float32, device="cpu")

    texts: list[str] = []
    for i in range(bsz):
        gl = min(max_new_tokens, int(gen_lengths[i].item()))
        if gl > 0:
            row_ids = x[i, prompt_len : prompt_len + gl].detach().cpu()
            gen_ids[i, :gl] = row_ids
            s_vals = unmask_steps_lists[i][:gl]
            p_vals = unmask_probs_lists[i][:gl]
            unmask_steps[i, : len(s_vals)] = torch.tensor(s_vals, dtype=torch.int32)
            unmask_probs[i, : len(p_vals)] = torch.tensor(p_vals, dtype=torch.float32)
            texts.append(tokenizer.decode(row_ids.tolist(), skip_special_tokens=False))
        else:
            texts.append("")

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
        "nfe": nfe,
        "stage1_nfe": int(stage1_nfe),
        "stage2_nfe": int(stage2_nfe),
        "final_gen_lengths": [int(v) for v in gen_lengths.tolist()],
    }
