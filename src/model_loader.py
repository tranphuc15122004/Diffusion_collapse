"""Model loading and batched generation wrappers under NF4 (T4) or native BF16 (RTX 3090)."""

from __future__ import annotations

import gc
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data_utils import get_hardware_profile
from src.llada_sampler import _top_p_logits
from src.trajectory_logger import DreamTrajectoryLogger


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
) -> tuple[Any, Any]:
    """Load Dream/LLaDA (AutoModel) or AR (AutoModelForCausalLM) in 4-bit NF4 or native BF16."""
    hw = get_hardware_profile(protocol, precision=precision)
    torch_dtype = getattr(torch, hw["torch_dtype"])
    attn_impl = hw.get("attn_implementation", "sdpa")
    use_4bit = bool(hw.get("quantization", {}).get("load_in_4bit", False))

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=is_diffusion)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    auto_cls = AutoModel if is_diffusion else AutoModelForCausalLM
    kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": {"": device_index},
        "trust_remote_code": is_diffusion,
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
    eps: float = 1e-3,
    seed: int = 42,
    stop_token_ids: tuple[int, ...] = (151643, 151645),
    eos_suppress_frac: float = 0.0,
) -> dict[str, Any]:
    """Run Dream diffusion_generate on a left-padded batch with online trajectory logging."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc["attention_mask"].to(model.device)
    prompt_len = input_ids.shape[1]

    mask_token_id = model.config.mask_token_id
    logger = DreamTrajectoryLogger(
        prompt_len=prompt_len,
        total_steps=steps,
        mask_token_id=mask_token_id,
        stop_token_ids=stop_token_ids,
        eos_suppress_frac=eos_suppress_frac,
    )

    if alg == "explicit_ltr":
        return _generate_dream_explicit_ltr_batch(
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


@torch.no_grad()
def _generate_dream_explicit_ltr_batch(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    logger: DreamTrajectoryLogger,
    max_new_tokens: int,
    steps: int,
    temperature: float,
    top_p: float,
    eps: float = 1e-3,
) -> dict[str, Any]:
    """Deterministic left-to-right parallel Dream baseline matching Dream's exact step schedule."""
    prompt_len = input_ids.shape[1]
    mask_token_id = model.config.mask_token_id
    x = F.pad(input_ids, (0, max_new_tokens), value=mask_token_id)

    if attention_mask is not None and torch.any(attention_mask == 0):
        full_mask = F.pad(attention_mask, (0, max_new_tokens), value=1)
        tok_idx = full_mask.long().cumsum(-1) - 1
        tok_idx.masked_fill_(full_mask == 0, 1)
        attn_arg: Any = torch.logical_and(
            full_mask.unsqueeze(1).unsqueeze(-2),
            full_mask.unsqueeze(1).unsqueeze(-1),
        )
    else:
        tok_idx = None
        attn_arg = "full"

    timesteps = torch.linspace(1.0, eps, steps + 1, device=x.device)
    x = logger.tokens_hook(None, x, None)
    bsz = x.shape[0]

    for i in range(steps):
        mask_index = x == mask_token_id
        out_m = model(x, attention_mask=attn_arg, tok_idx=tok_idx)
        logits = out_m.logits
        logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        logits = logger.logits_hook(i, x, logits)

        t = timesteps[i]
        s = timesteps[i + 1]
        num_mask_token = mask_index.sum() / bsz
        n_transfer = int(num_mask_token * (1.0 - s / t)) if i < steps - 1 else int(num_mask_token)

        if n_transfer > 0:
            gen_logits = logits[:, prompt_len:, :].float()
            if temperature > 0.0:
                scaled = gen_logits / temperature
                if top_p is not None and top_p < 1.0:
                    scaled = _top_p_logits(scaled, top_p)
                probs = F.softmax(scaled, dim=-1)
                x0 = torch.distributions.Categorical(probs=probs).sample()
            else:
                x0 = torch.argmax(gen_logits, dim=-1)

            gen_mask = mask_index[:, prompt_len:]
            pos_score = -torch.arange(max_new_tokens, device=x.device, dtype=torch.float32)
            pos_scores = pos_score.unsqueeze(0).expand(bsz, max_new_tokens).masked_fill(~gen_mask, float("-inf"))
            k_eff = min(n_transfer, int(gen_mask.sum(dim=-1).min().item()))
            if k_eff > 0:
                _, sel = torch.topk(pos_scores, k=k_eff, dim=-1)
                row_idx = torch.arange(bsz, device=x.device).unsqueeze(1).expand_as(sel)
                x[:, prompt_len:][row_idx, sel] = x0[row_idx, sel]

        x = logger.tokens_hook(i, x, logits)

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
