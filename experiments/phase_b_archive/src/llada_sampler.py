"""White-box reverse diffusion sampler for LLaDA-8B matching DreamTrajectoryLogger outputs."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.distributions as dists
import torch.nn.functional as F

from src.ws5_samplers import (
    TAPSEmbeddingPerturber,
    apply_eoser_confidence_scaling,
    apply_pos0_stop_veto,
    get_ass_transfer_counts,
)
from src.prior_contrast import ContrastState, PriorContrast
from src.tail_admission import TailAdmission, TailState


VALID_ALG_TEMP_SCHEDULES = ("constant", "high_to_low", "low_to_high", "first_step")


def compute_step_alg_temp(
    base_alg_temp: float,
    schedule: str,
    step_idx: int,
    total_steps: int,
) -> float:
    """Return position-selection temperature at 0-indexed `step_idx` out of `total_steps`."""
    if schedule not in VALID_ALG_TEMP_SCHEDULES:
        raise ValueError(f"Unknown alg_temp_schedule='{schedule}'. Valid: {VALID_ALG_TEMP_SCHEDULES}")
    if base_alg_temp <= 0.0:
        return 0.0
    if schedule == "constant":
        return float(base_alg_temp)
    if schedule == "first_step":
        return float(base_alg_temp) if step_idx == 0 else 0.0
    if total_steps <= 1:
        return float(base_alg_temp)
    frac = float(step_idx) / float(total_steps - 1)
    if schedule == "high_to_low":
        return float(base_alg_temp) * (1.0 - frac)
    # "low_to_high" is exact time-reversal of "high_to_low"
    return float(base_alg_temp) * frac


def compute_normalized_selection_entropy(
    conf_row: torch.Tensor,
    mask_row: torch.Tensor,
    cur_alg_temp: float,
    is_origin: bool = False,
) -> float:
    """Compute normalized position-selection entropy H_pi(t) / log(|M_t|) in [0, 1]."""
    n_masked = int(mask_row.sum().item())
    if n_masked < 2:
        return 0.0
    if is_origin:
        return 1.0
    if cur_alg_temp <= 0.0:
        return 0.0
    masked_scores = conf_row[mask_row].float()
    probs = F.softmax(masked_scores / float(cur_alg_temp), dim=-1)
    ent = -float(torch.special.xlogy(probs, probs).sum().item())
    return float(max(0.0, min(1.0, ent / math.log(n_masked))))


def select_nonstop_positions(
    scores: torch.Tensor,
    masked: torch.Tensor,
    stop_candidates: torch.Tensor,
    k: int,
    temperature: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, float]:
    """Keep the deterministic top-k stop decisions, then sample the other slots."""
    deterministic = torch.topk(scores.masked_fill(~masked, -torch.inf), k=k).indices
    selected_stops = deterministic[stop_candidates[deterministic]]
    remaining = k - selected_stops.numel()
    if remaining == 0:
        return selected_stops, 0.0

    eligible = masked & ~stop_candidates
    positions = torch.where(eligible)[0]
    if remaining == positions.numel():
        return torch.cat((selected_stops, positions)), 0.0
    probs = F.softmax(scores[positions].float() / temperature, dim=-1).clamp_min(1e-12)
    sampled = torch.multinomial(probs, remaining, replacement=False, generator=generator)
    entropy = compute_normalized_selection_entropy(scores, eligible, temperature)
    return torch.cat((selected_stops, positions[sampled])), entropy


def get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """Compute exact per-step token unmask budgets matching LLaDA's uniform transfer schedule."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, : int(remainder[i].item())] += 1
    return num_transfer_tokens


def _top_p_logits(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False
    mask = torch.zeros_like(logits, dtype=torch.bool, device=logits.device)
    mask = mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
    return logits.masked_fill(mask, torch.finfo(logits.dtype).min)


def stop_exact_probs(
    logits: torch.Tensor,
    stop_token_ids: Sequence[int],
    temperature: float,
    top_p: float,
    raw_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sampling distribution in which temperature/top-p never touch the decision to stop.

    Each stop token keeps its T=1 probability; the remaining mass is spread over the other tokens
    according to their tempered, nucleus-truncated distribution. With T=1 and top_p=1 this is the model's
    own softmax. See docs/current/PHASE_B_COUNCIL.md.
    """
    if temperature <= 0.0:
        raise ValueError("stop-exact sampling needs temperature > 0")
    logits = logits.float()
    stop_ids = [int(s) for s in stop_token_ids if 0 <= int(s) < logits.shape[-1]]
    if raw_probs is None:
        raw_probs = F.softmax(logits, dim=-1)
    content = logits.clone()
    content[..., stop_ids] = float("-inf")
    scaled = content / temperature
    if top_p is not None and top_p < 1.0:
        scaled = _top_p_logits(scaled, top_p)
    probs = F.softmax(scaled, dim=-1)
    stop_raw = raw_probs[..., stop_ids]
    probs *= (1.0 - stop_raw.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    probs[..., stop_ids] = stop_raw
    return probs


def _sample_block_predictions(
    logits_3d: torch.Tensor,
    temperature: float,
    top_p: float,
    stop_exact_ids: Sequence[int] | None = None,
    contrast: tuple[ContrastState, torch.Tensor, Sequence[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample candidate tokens and compute float32 raw/sampling probs, max_prob, margin, and entropy.

    Separates p_raw = softmax(logits) (used for diagnostic unmask_probs & LEM consistency) from
    p_sample = TopP(softmax(logits / temperature)) (used for sampling, tpp, margin, entropy, and maskgit_plus).
    """
    logits_f = logits_3d.float()
    raw_probs = F.softmax(logits_f, dim=-1)

    if contrast is not None:
        state, gen_mask, stop_ids = contrast
        sample_probs = state.probs(logits_f, gen_mask, stop_ids, raw_probs=raw_probs)
        x0 = dists.Categorical(probs=sample_probs).sample()
    elif stop_exact_ids is not None:
        sample_probs = stop_exact_probs(logits_f, stop_exact_ids, temperature, top_p, raw_probs=raw_probs)
        x0 = dists.Categorical(probs=sample_probs).sample()
    elif temperature > 0.0:
        scaled = logits_f / temperature
        if top_p is not None and top_p < 1.0:
            scaled = _top_p_logits(scaled, top_p)
        sample_probs = F.softmax(scaled, dim=-1)
        x0 = dists.Categorical(probs=sample_probs).sample()
    else:
        sample_probs = raw_probs
        x0 = torch.argmax(sample_probs, dim=-1)

    chosen_raw_probs = torch.gather(raw_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    chosen_sample_probs = torch.gather(sample_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    max_prob = sample_probs.max(dim=-1).values
    top2_probs, _ = torch.topk(sample_probs, k=min(2, sample_probs.shape[-1]), dim=-1)
    margin = top2_probs[..., 0] - top2_probs[..., 1] if top2_probs.shape[-1] > 1 else top2_probs[..., 0]

    # NaN-free entropy in float32 via torch.special.xlogy (0 * log(0) == 0)
    xlogy_vals = torch.special.xlogy(sample_probs, sample_probs)
    neg_entropy = xlogy_vals.sum(dim=-1)
    tok_entropy_bits = -(xlogy_vals / math.log(2.0)).sum(dim=-1)
    return x0, chosen_raw_probs, chosen_sample_probs, max_prob, margin, neg_entropy, tok_entropy_bits


@torch.no_grad()
def generate_llada_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    steps: int,
    alg: str = "entropy",
    temperature: float = 0.6,
    top_p: float = 0.95,
    block_length: int | None = None,
    alg_temp: float = 0.0,
    alg_temp_schedule: str = "constant",
    seed: int = 42,
    mask_token_id: int = 126336,
    stop_token_ids: Sequence[int] = (126081, 126348),
    eos_suppress_frac: float = 0.0,
    eoser_min_gamma: float = 1.0,
    eoser_mode: str = "linear",
    taps_sigma: float = 0.0,
    taps_psi: float = 0.90,
    taps_start: float = 0.10,
    taps_until: float = 0.70,
    use_ass_schedule: bool = False,
    noise_seed: int | None = None,
    forbid_stop_at_pos0: bool = False,
    preserve_stop_commitments: bool = False,
    pa_config: Any = None,
    stop_exact: bool = False,
    contrast: PriorContrast | None = None,
    tail: TailAdmission | None = None,
) -> dict[str, Any]:
    """Run LLaDA discrete diffusion sampling with online white-box trajectory logging.

    Supports global regimes ('origin', 'entropy', 'maskgit_plus'/'low_confidence',
    'topk_margin', 'tpp', 'egi', 'explicit_ltr') and semi-autoregressive block decoding
    ('semi_ar_b32') at strict iso-NFE (`total forwards == steps`, or dynamic steps under ASS).
    'phase_aware' runs the Phase B decoder configured by `pa_config` (see src/phase_aware_sampler.py).
    `stop_exact` draws the stop decision at T=1 and applies temperature/top-p to content tokens only.
    """
    if alg == "phase_aware":
        # Imported here: phase_aware_sampler reuses this module's top-p helper.
        from src.phase_aware_sampler import PhaseAwareConfig, phase_aware_step

        if alg_temp > 0.0 or eos_suppress_frac > 0.0 or block_length is not None or stop_exact:
            raise ValueError("phase_aware replaces alg_temp, eos_suppress_frac, block_length and stop_exact")
        pa_config = pa_config or PhaseAwareConfig()

    if contrast is not None and tail is not None:
        raise ValueError("choose either prior contrast or tail admission")
    if contrast is not None and alg == "phase_aware":
        raise ValueError("prior contrast is not available for phase_aware; tail admission is")
    if (contrast is not None or tail is not None) and (
        stop_exact or alg_temp > 0.0 or eos_suppress_frac > 0.0 or temperature != 1.0 or top_p != 1.0
    ):
        raise ValueError("prior contrast and tail admission run at temperature=1, top_p=1 and replace the other interventions")
    if (alg == "phase_aware" or stop_exact or contrast is not None or tail is not None) and (
        eoser_min_gamma < 1.0 or taps_sigma > 0.0 or use_ass_schedule or preserve_stop_commitments
    ):
        raise ValueError("Phase B decoders do not combine with EOSER, TAPS, ASS or preserve_stop_commitments")
    contrast_state = ContrastState(contrast) if contrast is not None else (TailState(tail) if tail is not None else None)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    prompt_mask = enc["attention_mask"].to(model.device)
    bsz, prompt_len = input_ids.shape

    x = torch.full((bsz, prompt_len + max_new_tokens), mask_token_id, dtype=torch.long, device=model.device)
    position_rng = (
        torch.Generator(device=x.device).manual_seed(seed ^ 0x6A09E667)
        if preserve_stop_commitments and alg_temp > 0.0 else None
    )
    x[:, :prompt_len] = input_ids
    full_attn_mask = torch.cat(
        [prompt_mask, torch.ones((bsz, max_new_tokens), dtype=prompt_mask.dtype, device=model.device)],
        dim=1,
    )
    use_attn_mask = full_attn_mask if bool(torch.any(prompt_mask == 0)) else None

    if alg == "semi_ar_b32":
        blk_len = block_length or 32
        remasking = "maskgit_plus"
    else:
        blk_len = block_length or max_new_tokens
        remasking = "maskgit_plus" if alg == "low_confidence" else alg

    if max_new_tokens % blk_len != 0:
        raise ValueError(f"max_new_tokens={max_new_tokens} must be divisible by block_length={blk_len}")
    num_blocks = max_new_tokens // blk_len
    ass_counts = get_ass_transfer_counts(blk_len) if use_ass_schedule else None
    eff_steps = (len(ass_counts) * num_blocks) if ass_counts is not None else steps
    if eff_steps % num_blocks != 0:
        raise ValueError(f"steps={eff_steps} must be divisible by num_blocks={num_blocks}")
    steps_per_block = eff_steps // num_blocks

    step_mask_entropy_list: list[torch.Tensor] = []
    step_sel_entropy_list: list[torch.Tensor] = []
    unmask_steps = torch.zeros((bsz, max_new_tokens), dtype=torch.int32, device="cpu")
    unmask_probs = torch.zeros((bsz, max_new_tokens), dtype=torch.float32, device="cpu")
    stop_ids_tuple = tuple(int(s) for s in stop_token_ids)
    eos_suppress_steps = int(math.floor(float(eos_suppress_frac) * eff_steps)) if eos_suppress_frac > 0.0 else 0
    taps_seed = (seed + 7919) if noise_seed is None else int(noise_seed)

    global_step = 0
    with TAPSEmbeddingPerturber(
        model=model,
        prompt_len=prompt_len,
        prompt_mask=prompt_mask,
        sigma_max=taps_sigma,
        psi=taps_psi,
        start=taps_start,
        until=taps_until,
        anneal="cosine",
        enable_rescale=True,
        noise_seed=taps_seed,
    ) as taps_hook:
        for b_idx in range(num_blocks):
            b_start = prompt_len + b_idx * blk_len
            b_end = b_start + blk_len
            block_mask_init = x[:, b_start:b_end] == mask_token_id
            if ass_counts is not None:
                num_transfer = (
                    torch.tensor(ass_counts, device=x.device, dtype=torch.int64)
                    .unsqueeze(0)
                    .expand(bsz, -1)
                    .clone()
                )
            else:
                num_transfer = get_num_transfer_tokens(block_mask_init, steps_per_block)

            for local_step in range(steps_per_block):
                global_step += 1
                taps_hook.set_step(global_step - 1, eff_steps)
                mask_index_full = x == mask_token_id
                block_mask = mask_index_full[:, b_start:b_end]

                outputs = model(x, attention_mask=use_attn_mask, use_cache=False)
                # LLaDA predicts logits aligned directly with position j (NO 1-token shift)
                gen_logits = outputs.logits[:, prompt_len:, :].float()
                if alg == "phase_aware":
                    masked_gen = mask_index_full[:, prompt_len:]
                    steps_left = steps - local_step
                    if contrast_state is not None:  # tail admission: hand the finished distribution to the step (T=1)
                        gen_logits = torch.log(contrast_state.probs(gen_logits, masked_gen, stop_ids_tuple))
                    res = phase_aware_step(
                        gen_logits,
                        x[:, prompt_len:],
                        mask_token_id=mask_token_id,
                        stop_token_ids=stop_ids_tuple,
                        step=local_step,
                        total_steps=steps,
                        # Uniform budget over what is still masked, so deferred positions are caught up.
                        n_transfer=[math.ceil(int(m) / steps_left) for m in masked_gen.sum(dim=1)],
                        temperature=temperature,
                        top_p=top_p,
                        cfg=pa_config,
                    )
                    n_masked = masked_gen.sum(dim=-1).clamp_min(1)
                    step_mask_entropy_list.append(((res.entropy_bits * masked_gen).sum(dim=-1) / n_masked).cpu())
                    x[:, prompt_len:] = res.tokens
                    newly_cpu = res.newly.cpu()
                    unmask_steps[newly_cpu] = global_step
                    unmask_probs[newly_cpu] = res.raw_probs.cpu()[newly_cpu]
                    continue
                if global_step <= eos_suppress_steps and stop_ids_tuple:
                    vocab_n = gen_logits.shape[-1]
                    for sid in stop_ids_tuple:
                        if 0 <= sid < vocab_n:
                            gen_logits[:, :, sid] = -1e4
                if forbid_stop_at_pos0 and stop_ids_tuple:
                    gen_logits = apply_pos0_stop_veto(gen_logits, mask_index_full[:, prompt_len:], stop_ids_tuple)
                (
                    x0_gen,
                    chosen_raw_gen,
                    chosen_sample_gen,
                    max_prob_gen,
                    margin_gen,
                    neg_ent_gen,
                    tok_ent_gen,
                ) = _sample_block_predictions(
                    gen_logits,
                    temperature=temperature,
                    top_p=top_p,
                    stop_exact_ids=stop_ids_tuple if stop_exact else None,
                    contrast=(contrast_state, mask_index_full[:, prompt_len:], stop_ids_tuple) if contrast_state else None,
                )

                # Record Shannon entropy over ALL currently masked generated positions (matching DreamTrajectoryLogger)
                gen_mask_f = mask_index_full[:, prompt_len:].float()
                mean_ent = (tok_ent_gen * gen_mask_f).sum(dim=-1) / gen_mask_f.sum(dim=-1).clamp_min(1.0)
                step_mask_entropy_list.append(mean_ent.detach().cpu())

                loc_s = b_idx * blk_len
                loc_e = loc_s + blk_len
                block_chosen_raw = chosen_raw_gen[:, loc_s:loc_e]
                block_chosen_sample = chosen_sample_gen[:, loc_s:loc_e]
                block_x0 = x0_gen[:, loc_s:loc_e]

                score_space: str | None = "prob"
                if remasking == "origin":
                    conf_block = torch.rand((bsz, blk_len), device=model.device, dtype=torch.float32)
                    score_space = None
                elif remasking == "maskgit_plus":
                    conf_block = block_chosen_sample
                elif remasking == "tpp":
                    conf_block = max_prob_gen[:, loc_s:loc_e]
                elif remasking == "egi":
                    # EGI (Jeon et al., 2026): Step 1 picks highest-entropy position, then TPP
                    if global_step == 1:
                        conf_block = tok_ent_gen[:, loc_s:loc_e]
                        score_space = None
                    else:
                        conf_block = max_prob_gen[:, loc_s:loc_e]
                elif remasking == "topk_margin":
                    conf_block = margin_gen[:, loc_s:loc_e]
                elif remasking == "entropy":
                    conf_block = neg_ent_gen[:, loc_s:loc_e]
                    score_space = "neg_entropy"
                elif remasking == "explicit_ltr":
                    conf_block = -torch.arange(blk_len, device=model.device, dtype=torch.float32).unsqueeze(0).expand(bsz, blk_len)
                    score_space = None
                else:
                    raise ValueError(f"Unknown LLaDA remasking alg: {remasking}")

                if score_space is not None and float(eoser_min_gamma) < 1.0:
                    conf_block = apply_eoser_confidence_scaling(
                        scores=conf_block,
                        x0=block_x0,
                        stop_token_ids=stop_ids_tuple,
                        step_idx=global_step - 1,
                        total_steps=eff_steps,
                        min_gamma=eoser_min_gamma,
                        max_gamma=1.0,
                        mode=eoser_mode,
                        score_space=score_space,
                    )

                cur_alg_temp = compute_step_alg_temp(alg_temp, alg_temp_schedule, global_step - 1, eff_steps)
                is_stochastic = cur_alg_temp > 0.0 and remasking not in ("origin", "explicit_ltr")
                if remasking == "egi" and global_step == 1:
                    is_stochastic = False
                stop_candidates = (
                    torch.isin(block_x0, block_x0.new_tensor(stop_ids_tuple))
                    if is_stochastic and position_rng is not None else None
                )

                sel_ent_row = torch.zeros((bsz,), dtype=torch.float32)
                conf_block_masked = conf_block.masked_fill(~block_mask, float("-inf"))
                transfer_block = torch.zeros_like(block_mask, dtype=torch.bool)
                for r in range(bsz):
                    n_masked_r = int(block_mask[r].sum().item())
                    k_tok = min(int(num_transfer[r, local_step].item()), n_masked_r)
                    if stop_candidates is not None:
                        if k_tok:
                            selected, sel_ent_row[r] = select_nonstop_positions(
                                conf_block[r], block_mask[r], stop_candidates[r], k_tok,
                                cur_alg_temp, position_rng,
                            )
                            transfer_block[r, selected] = True
                        continue
                    sel_ent_row[r] = compute_normalized_selection_entropy(
                        conf_block[r],
                        block_mask[r],
                        cur_alg_temp=cur_alg_temp if is_stochastic else 0.0,
                        is_origin=(remasking == "origin"),
                    )
                    if k_tok > 0:
                        if k_tok >= n_masked_r:
                            select_idx = torch.where(block_mask[r])[0]
                        elif is_stochastic:
                            masked_vals = conf_block[r][block_mask[r]].float()
                            masked_idx = torch.where(block_mask[r])[0]
                            probs_pos = F.softmax(masked_vals / cur_alg_temp, dim=-1).clamp_min(1e-12)
                            probs_pos = probs_pos / probs_pos.sum()
                            picked = torch.multinomial(probs_pos, num_samples=k_tok, replacement=False)
                            select_idx = masked_idx[picked]
                        else:
                            _, select_idx = torch.topk(conf_block_masked[r], k=k_tok)
                        transfer_block[r, select_idx] = True

                step_sel_entropy_list.append(sel_ent_row)
                if torch.any(transfer_block):
                    x[:, b_start:b_end][transfer_block] = x0_gen[:, loc_s:loc_e][transfer_block]
                    tb_cpu = transfer_block.detach().cpu()
                    unmask_steps[:, loc_s:loc_e][tb_cpu] = global_step
                    unmask_probs[:, loc_s:loc_e][tb_cpu] = block_chosen_raw.detach().cpu()[tb_cpu]

                del outputs, gen_logits, x0_gen, chosen_raw_gen, chosen_sample_gen, max_prob_gen, margin_gen, neg_ent_gen, tok_ent_gen

    gen_ids = x[:, prompt_len:].detach().cpu()
    texts = [tokenizer.decode(row.tolist(), skip_special_tokens=False) for row in gen_ids]
    ent_tensor = (
        torch.stack(step_mask_entropy_list, dim=1)
        if step_mask_entropy_list
        else torch.empty((bsz, 0), dtype=torch.float32)
    )
    sel_ent_tensor = (
        torch.stack(step_sel_entropy_list, dim=1)
        if step_sel_entropy_list
        else torch.empty((bsz, 0), dtype=torch.float32)
    )
    return {
        "sequences": x.detach().cpu(),
        "gen_ids": gen_ids,
        "texts": texts,
        "prompt_len": prompt_len,
        "step_mask_entropy": ent_tensor,
        "step_sel_entropy": sel_ent_tensor,
        "unmask_steps": unmask_steps,
        "unmask_probs": unmask_probs,
        "nfe": int(eff_steps),
    }
