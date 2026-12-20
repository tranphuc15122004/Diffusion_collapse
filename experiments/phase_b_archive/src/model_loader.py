"""Model loading and batched generation wrappers under NF4 (T4) or native BF16 (RTX 3090)."""

from __future__ import annotations

import gc
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data_utils import get_hardware_profile
from src.llada_sampler import (
    _top_p_logits,
    compute_normalized_selection_entropy,
    compute_step_alg_temp,
    select_nonstop_positions,
)
from src.phase_aware_sampler import PhaseAwareConfig, phase_aware_step
from src.prior_contrast import PriorContrast
from src.tail_admission import TailAdmission
from src.trajectory_logger import DreamTrajectoryLogger
from src.ws5_samplers import (
    TAPSEmbeddingPerturber,
    apply_eoser_confidence_scaling,
    apply_pos0_stop_veto,
    get_ass_transfer_counts,
)


def build_bnb_config(protocol: dict[str, Any], precision: str | None = None) -> BitsAndBytesConfig:
    hw = get_hardware_profile(protocol, precision=precision)
    qcfg = hw["quantization"]
    compute_dtype = getattr(torch, qcfg["bnb_4bit_compute_dtype"])
    return BitsAndBytesConfig(
        load_in_4bit=bool(qcfg["load_in_4bit"]),
        bnb_4bit_quant_type=qcfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=bool(qcfg["bnb_4bit_use_double_quant"]),
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_model_and_tokenizer(
    model_id: str,
    protocol: dict[str, Any],
    is_diffusion: bool,
    device_index: int = 0,
    precision: str | None = None,
    revision: str | None = None,
    block_diffusion: bool = False,
) -> tuple[Any, Any]:
    """Load Dream/LLaDA (AutoModel) or AR (AutoModelForCausalLM) in 4-bit NF4 or native BF16."""
    hw = get_hardware_profile(protocol, precision=precision)
    torch_dtype = getattr(torch, hw["torch_dtype"])
    attn_impl = hw.get("attn_implementation", "sdpa")
    use_4bit = bool(hw.get("quantization", {}).get("load_in_4bit", False))

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=is_diffusion, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    auto_cls = AutoModel if is_diffusion and not block_diffusion else AutoModelForCausalLM
    kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": {"": device_index},
        "trust_remote_code": is_diffusion,
        "revision": revision,
    }
    if use_4bit:
        kwargs["quantization_config"] = build_bnb_config(protocol, precision=precision)
    if not is_diffusion:
        kwargs["attn_implementation"] = attn_impl

    model = auto_cls.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, tokenizer


def unload_model(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


@torch.no_grad()
def generate_dream_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    steps: int,
    alg: str,
    temperature: float,
    top_p: float,
    alg_temp: float = 0.0,
    alg_temp_schedule: str = "constant",
    eps: float = 1e-3,
    seed: int = 42,
    stop_token_ids: tuple[int, ...] = (151643, 151645),
    eos_suppress_frac: float = 0.0,
    log_sel_entropy: bool = False,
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
    pa_config: PhaseAwareConfig | None = None,
    stop_exact: bool = False,
    contrast: PriorContrast | None = None,
    tail: TailAdmission | None = None,
) -> dict[str, Any]:
    """Run Dream diffusion_generate on a left-padded batch with online trajectory logging."""
    if alg == "phase_aware" and (alg_temp > 0.0 or eos_suppress_frac > 0.0 or stop_exact):
        raise ValueError("phase_aware replaces alg_temp, eos_suppress_frac and stop_exact; leave them unset")
    if contrast is not None and tail is not None:
        raise ValueError("choose either prior contrast or tail admission")
    if contrast is not None and alg == "phase_aware":
        raise ValueError("prior contrast is not available for phase_aware; tail admission is")
    if (contrast is not None or tail is not None) and (stop_exact or alg_temp > 0.0 or eos_suppress_frac > 0.0):
        raise ValueError("prior contrast and tail admission replace stop_exact, alg_temp and eos_suppress_frac")
    if (alg == "phase_aware" or stop_exact or contrast is not None or tail is not None) and (
        eoser_min_gamma < 1.0 or taps_sigma > 0.0 or use_ass_schedule or preserve_stop_commitments
    ):
        raise ValueError("Phase B decoders do not combine with EOSER, TAPS, ASS or preserve_stop_commitments")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    prompt_len = input_ids.shape[1]

    ass_counts = get_ass_transfer_counts(max_new_tokens) if use_ass_schedule else None
    eff_steps = len(ass_counts) if ass_counts is not None else steps
    mask_token_id = model.config.mask_token_id
    logger = DreamTrajectoryLogger(
        prompt_len=prompt_len,
        total_steps=eff_steps,
        mask_token_id=mask_token_id,
        stop_token_ids=stop_token_ids,
        eos_suppress_frac=eos_suppress_frac,
        stop_exact=(temperature, top_p) if stop_exact else None,
        contrast=contrast,
        tail=tail,
    )
    if stop_exact or contrast is not None or tail is not None:
        # The logger hands over a finished distribution; do not temper or truncate it again.
        temperature, top_p = 1.0, 1.0

    if alg == "phase_aware":
        return _generate_dream_phase_aware_batch(
            model=model,
            tokenizer=tokenizer,
            input_ids=input_ids,
            attention_mask=attention_mask,
            logger=logger,
            max_new_tokens=max_new_tokens,
            steps=steps,
            temperature=temperature,
            top_p=top_p,
            eps=eps,
            cfg=pa_config or PhaseAwareConfig(),
        )

    if (
        alg in ("explicit_ltr", "tpp", "egi")
        or alg_temp_schedule != "constant"
        or log_sel_entropy
        or float(eoser_min_gamma) < 1.0
        or float(taps_sigma) > 0.0
        or use_ass_schedule
        or forbid_stop_at_pos0
        or preserve_stop_commitments
    ):
        return _generate_dream_custom_batch(
            model=model,
            tokenizer=tokenizer,
            input_ids=input_ids,
            attention_mask=attention_mask,
            logger=logger,
            max_new_tokens=max_new_tokens,
            steps=eff_steps,
            alg=alg,
            temperature=temperature,
            top_p=top_p,
            alg_temp=alg_temp,
            alg_temp_schedule=alg_temp_schedule,
            eps=eps,
            stop_token_ids=stop_token_ids,
            eoser_min_gamma=eoser_min_gamma,
            eoser_mode=eoser_mode,
            taps_sigma=taps_sigma,
            taps_psi=taps_psi,
            taps_start=taps_start,
            taps_until=taps_until,
            ass_counts=ass_counts,
            noise_seed=(seed + 7919) if noise_seed is None else int(noise_seed),
            forbid_stop_at_pos0=forbid_stop_at_pos0,
            position_rng=(
                torch.Generator(device=input_ids.device).manual_seed(seed ^ 0x6A09E667)
                if preserve_stop_commitments and alg_temp > 0.0 else None
            ),
        )

    out = model.diffusion_generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        steps=steps,
        temperature=temperature,
        top_p=top_p,
        alg=alg,
        alg_temp=alg_temp,
        eps=eps,
        return_dict_in_generate=True,
        output_history=False,
        generation_logits_hook_func=logger.logits_hook,
        generation_tokens_hook_func=logger.tokens_hook,
    )

    gen_ids = out.sequences[:, prompt_len:].detach().cpu()
    texts = [tokenizer.decode(row.tolist(), skip_special_tokens=False) for row in gen_ids]
    traj = logger.summary()

    return {
        "sequences": out.sequences.detach().cpu(),
        "gen_ids": gen_ids,
        "texts": texts,
        "prompt_len": prompt_len,
        "step_mask_entropy": traj["step_mask_entropy"],
        "unmask_steps": traj["unmask_steps"],
        "unmask_probs": traj["unmask_probs"],
    }


def _dream_canvas(
    model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor | None, max_new_tokens: int
) -> tuple[torch.Tensor, Any, torch.Tensor | None]:
    """Masked canvas plus the attention/position arguments Dream's own `_sample` builds."""
    x = F.pad(input_ids, (0, max_new_tokens), value=model.config.mask_token_id)
    if attention_mask is None or not torch.any(attention_mask == 0):
        return x, "full", None
    full_mask = F.pad(attention_mask, (0, max_new_tokens), value=1)
    tok_idx = full_mask.long().cumsum(-1) - 1
    tok_idx.masked_fill_(full_mask == 0, 1)
    attn_arg = torch.logical_and(full_mask.unsqueeze(1).unsqueeze(-2), full_mask.unsqueeze(1).unsqueeze(-1))
    return x, attn_arg, tok_idx


def _dream_output(
    tokenizer: Any, x: torch.Tensor, prompt_len: int, logger: DreamTrajectoryLogger
) -> dict[str, Any]:
    gen_ids = x[:, prompt_len:].detach().cpu()
    texts = [tokenizer.decode(row.tolist(), skip_special_tokens=False) for row in gen_ids]
    traj = logger.summary()
    return {
        "sequences": x.detach().cpu(),
        "gen_ids": gen_ids,
        "texts": texts,
        "prompt_len": prompt_len,
        "step_mask_entropy": traj["step_mask_entropy"],
        "unmask_steps": traj["unmask_steps"],
        "unmask_probs": traj["unmask_probs"],
    }


@torch.no_grad()
def _generate_dream_phase_aware_batch(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    logger: DreamTrajectoryLogger,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    eps: float,
    cfg: PhaseAwareConfig,
) -> dict[str, Any]:
    """Phase B decoder on Dream, using Dream's native per-step transfer schedule (one forward per step)."""
    prompt_len = input_ids.shape[1]
    mask_token_id = model.config.mask_token_id
    x, attn_arg, tok_idx = _dream_canvas(model, input_ids, attention_mask, max_new_tokens)
    timesteps = torch.linspace(1.0, eps, steps + 1, device=x.device)
    x = logger.tokens_hook(None, x, None)

    for i in range(steps):
        logits = model(x, attention_mask=attn_arg, tok_idx=tok_idx).logits
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        logits = logger.logits_hook(i, x, logits)

        remaining = (x[:, prompt_len:] == mask_token_id).sum(dim=1)
        # Per row (rows diverge once positions are deferred); the last step commits everything.
        share = 1.0 - timesteps[i + 1] / timesteps[i]
        n_transfer = [int(m * share) for m in remaining]
        res = phase_aware_step(
            logits[:, prompt_len:],
            x[:, prompt_len:],
            mask_token_id=mask_token_id,
            stop_token_ids=logger.stop_token_ids,
            step=i,
            total_steps=steps,
            n_transfer=n_transfer,
            temperature=temperature,
            top_p=top_p,
            cfg=cfg,
        )
        x = x.clone()
        x[:, prompt_len:] = res.tokens
        x = logger.tokens_hook(i, x, logits)

    return _dream_output(tokenizer, x, prompt_len, logger)


@torch.no_grad()
def _generate_dream_custom_batch(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    logger: DreamTrajectoryLogger,
    max_new_tokens: int,
    steps: int,
    alg: str,
    temperature: float,
    top_p: float,
    alg_temp: float = 0.0,
    alg_temp_schedule: str = "constant",
    eps: float = 1e-3,
    stop_token_ids: tuple[int, ...] = (151643, 151645),
    eoser_min_gamma: float = 1.0,
    eoser_mode: str = "linear",
    taps_sigma: float = 0.0,
    taps_psi: float = 0.90,
    taps_start: float = 0.10,
    taps_until: float = 0.70,
    ass_counts: list[int] | None = None,
    noise_seed: int = 7961,
    forbid_stop_at_pos0: bool = False,
    position_rng: torch.Generator | None = None,
) -> dict[str, Any]:
    """Unified custom Dream reverse-diffusion loop for TPP, EGI, explicit_ltr, EOSER, ASS, and TAPS."""
    prompt_len = input_ids.shape[1]
    mask_token_id = model.config.mask_token_id
    x, attn_arg, tok_idx = _dream_canvas(model, input_ids, attention_mask, max_new_tokens)

    timesteps = torch.linspace(1.0, eps, steps + 1, device=x.device)
    x = logger.tokens_hook(None, x, None)
    bsz = x.shape[0]
    step_sel_entropy_list: list[torch.Tensor] = []
    egi_initialized = False

    with TAPSEmbeddingPerturber(
        model=model,
        prompt_len=prompt_len,
        prompt_mask=attention_mask,
        sigma_max=taps_sigma,
        psi=taps_psi,
        start=taps_start,
        until=taps_until,
        anneal="cosine",
        enable_rescale=True,
        noise_seed=noise_seed,
    ) as taps_hook:
        for i in range(steps):
            taps_hook.set_step(i, steps)
            mask_index = x == mask_token_id
            out_m = model(x, attention_mask=attn_arg, tok_idx=tok_idx)
            logits = out_m.logits
            logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            logits = logger.logits_hook(i, x, logits)

            t = timesteps[i]
            s = timesteps[i + 1]
            if ass_counts is not None:
                n_transfer = int(ass_counts[i])
            else:
                num_mask_token = mask_index.sum() / bsz
                n_transfer = int(num_mask_token * (1.0 - s / t)) if i < steps - 1 else int(num_mask_token)

            gen_logits = logits[:, prompt_len:, :].float()
            gen_mask = mask_index[:, prompt_len:]
            if forbid_stop_at_pos0:
                gen_logits = apply_pos0_stop_veto(gen_logits, gen_mask, stop_token_ids)
            if temperature > 0.0:
                scaled = gen_logits / temperature
                if top_p is not None and top_p < 1.0:
                    scaled = _top_p_logits(scaled, top_p)
                sample_probs = F.softmax(scaled, dim=-1)
                x0 = torch.distributions.Categorical(probs=sample_probs).sample()
            else:
                sample_probs = F.softmax(gen_logits, dim=-1)
                x0 = torch.argmax(sample_probs, dim=-1)

            use_egi_init = (alg == "egi") and (not egi_initialized)
            score_space: str | None = "prob"
            if alg == "explicit_ltr":
                pos_scores = -torch.arange(max_new_tokens, device=x.device, dtype=torch.float32).unsqueeze(0).expand(bsz, max_new_tokens)
                score_space = None
            elif alg == "origin":
                pos_scores = torch.rand((bsz, max_new_tokens), device=x.device, dtype=torch.float32)
                score_space = None
            elif alg == "tpp":
                pos_scores = sample_probs.max(dim=-1).values
            elif alg == "egi":
                if use_egi_init:
                    xlogy_vals = torch.special.xlogy(sample_probs, sample_probs)
                    pos_scores = -(xlogy_vals).sum(dim=-1)
                    score_space = None
                else:
                    pos_scores = sample_probs.max(dim=-1).values
            elif alg == "entropy":
                pos_scores = torch.special.xlogy(sample_probs, sample_probs).sum(dim=-1)
                score_space = "neg_entropy"
            elif alg in ("maskgit_plus", "low_confidence"):
                pos_scores = torch.gather(sample_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
            elif alg == "topk_margin":
                top2, _ = torch.topk(sample_probs, k=min(2, sample_probs.shape[-1]), dim=-1)
                pos_scores = top2[..., 0] - top2[..., 1] if top2.shape[-1] > 1 else top2[..., 0]
            else:
                raise ValueError(f"Unknown Dream custom alg: {alg}")

            if score_space is not None and float(eoser_min_gamma) < 1.0:
                pos_scores = apply_eoser_confidence_scaling(
                    scores=pos_scores,
                    x0=x0,
                    stop_token_ids=stop_token_ids,
                    step_idx=i,
                    total_steps=steps,
                    min_gamma=eoser_min_gamma,
                    max_gamma=1.0,
                    mode=eoser_mode,
                    score_space=score_space,
                )

            cur_alg_temp = compute_step_alg_temp(alg_temp, alg_temp_schedule, i, steps)
            is_stochastic = cur_alg_temp > 0.0 and alg not in ("origin", "explicit_ltr") and (not use_egi_init)
            stop_candidates = (
                torch.isin(x0, x0.new_tensor(stop_token_ids))
                if is_stochastic and position_rng is not None else None
            )

            sel_ent_row = torch.zeros((bsz,), dtype=torch.float32)
            masked_scores = pos_scores.masked_fill(~gen_mask, float("-inf"))
            transfer = torch.zeros_like(gen_mask, dtype=torch.bool)
            for r in range(bsz):
                n_masked_r = int(gen_mask[r].sum().item())
                k_tok = min(n_transfer, n_masked_r)
                if stop_candidates is not None:
                    if k_tok:
                        selected, sel_ent_row[r] = select_nonstop_positions(
                            pos_scores[r], gen_mask[r], stop_candidates[r], k_tok,
                            cur_alg_temp, position_rng,
                        )
                        transfer[r, selected] = True
                    continue
                sel_ent_row[r] = compute_normalized_selection_entropy(
                    pos_scores[r],
                    gen_mask[r],
                    cur_alg_temp=cur_alg_temp if is_stochastic else 0.0,
                    is_origin=(alg == "origin"),
                )
                if k_tok > 0:
                    if k_tok >= n_masked_r:
                        sel = torch.where(gen_mask[r])[0]
                    elif is_stochastic:
                        m_vals = pos_scores[r][gen_mask[r]].float()
                        m_idx = torch.where(gen_mask[r])[0]
                        probs_pos = F.softmax(m_vals / cur_alg_temp, dim=-1).clamp_min(1e-12)
                        probs_pos = probs_pos / probs_pos.sum()
                        picked = torch.multinomial(probs_pos, num_samples=k_tok, replacement=False)
                        sel = m_idx[picked]
                    else:
                        _, sel = torch.topk(masked_scores[r], k=k_tok)
                    transfer[r, sel] = True

            step_sel_entropy_list.append(sel_ent_row)
            if torch.any(transfer):
                x[:, prompt_len:][transfer] = x0[transfer]
                if use_egi_init:
                    egi_initialized = True

            x = logger.tokens_hook(i, x, logits)

    gen_ids = x[:, prompt_len:].detach().cpu()
    texts = [tokenizer.decode(row.tolist(), skip_special_tokens=False) for row in gen_ids]
    traj = logger.summary()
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
        "step_mask_entropy": traj["step_mask_entropy"],
        "step_sel_entropy": sel_ent_tensor,
        "unmask_steps": traj["unmask_steps"],
        "unmask_probs": traj["unmask_probs"],
        "nfe": int(steps),
    }


@torch.no_grad()
def generate_dream_semi_ar_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    steps: int,
    block_length: int = 32,
    inner_alg: str = "maskgit_plus",
    temperature: float = 0.6,
    top_p: float = 0.95,
    alg_temp: float = 0.0,
    eps: float = 1e-3,
    seed: int = 42,
    stop_token_ids: tuple[int, ...] = (151643, 151645),
    eos_suppress_frac: float = 0.0,
) -> dict[str, Any]:
    """Run iso-NFE Semi-Autoregressive Block Decoding on Dream-7B and stitch block trajectories."""
    if max_new_tokens % block_length != 0:
        raise ValueError(f"max_new_tokens={max_new_tokens} must be divisible by block_length={block_length}")
    num_blocks = max_new_tokens // block_length
    if steps % num_blocks != 0:
        raise ValueError(f"steps={steps} must be divisible by num_blocks={num_blocks}")
    steps_per_block = steps // num_blocks

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    cur_ids = enc["input_ids"].to(model.device)
    cur_mask = enc["attention_mask"].to(model.device)
    orig_prompt_len = cur_ids.shape[1]
    mask_token_id = model.config.mask_token_id

    gen_chunks: list[torch.Tensor] = []
    ustep_chunks: list[torch.Tensor] = []
    uprob_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []

    suppress_global_steps = int(eos_suppress_frac * steps) if eos_suppress_frac > 0.0 else 0

    for b_idx in range(num_blocks):
        cur_plen = cur_ids.shape[1]
        rem_sup = max(0, suppress_global_steps - b_idx * steps_per_block)
        blk_sup_frac = min(1.0, rem_sup / steps_per_block) if rem_sup > 0 else 0.0
        logger = DreamTrajectoryLogger(
            prompt_len=cur_plen,
            total_steps=steps_per_block,
            mask_token_id=mask_token_id,
            stop_token_ids=stop_token_ids,
            eos_suppress_frac=blk_sup_frac,
        )
        out = model.diffusion_generate(
            cur_ids,
            attention_mask=cur_mask,
            max_new_tokens=block_length,
            steps=steps_per_block,
            temperature=temperature,
            top_p=top_p,
            alg=inner_alg,
            alg_temp=alg_temp,
            eps=eps,
            return_dict_in_generate=True,
            output_history=False,
            generation_logits_hook_func=logger.logits_hook,
            generation_tokens_hook_func=logger.tokens_hook,
        )
        traj = logger.summary()
        block_ids = out.sequences[:, cur_plen:]
        gen_chunks.append(block_ids.detach().cpu())
        ustep_chunks.append(traj["unmask_steps"] + b_idx * steps_per_block)
        uprob_chunks.append(traj["unmask_probs"])
        ent_chunks.append(traj["step_mask_entropy"])

        cur_ids = out.sequences
        cur_mask = torch.cat(
            [cur_mask, torch.ones((cur_mask.shape[0], block_length), dtype=cur_mask.dtype, device=cur_mask.device)],
            dim=1,
        )

    gen_ids = torch.cat(gen_chunks, dim=1)
    texts = [tokenizer.decode(row.tolist(), skip_special_tokens=False) for row in gen_ids]
    return {
        "sequences": cur_ids.detach().cpu(),
        "gen_ids": gen_ids,
        "texts": texts,
        "prompt_len": orig_prompt_len,
        "step_mask_entropy": torch.cat(ent_chunks, dim=1),
        "unmask_steps": torch.cat(ustep_chunks, dim=1),
        "unmask_probs": torch.cat(uprob_chunks, dim=1),
    }


@torch.no_grad()
def generate_ar_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Run autoregressive batch generation matching diffusion stochastic decoding settings."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    prompt_len = input_ids.shape[1]

    do_sample = temperature > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    seq = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
    gen_ids = seq[:, prompt_len:].detach().cpu()
    texts = [tokenizer.decode(row.tolist(), skip_special_tokens=False) for row in gen_ids]

    return {
        "sequences": seq.detach().cpu(),
        "gen_ids": gen_ids,
        "texts": texts,
        "prompt_len": prompt_len,
    }
