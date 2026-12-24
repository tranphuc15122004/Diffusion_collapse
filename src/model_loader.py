"""Model loading and batched generation wrappers under NF4 (T4) or native BF16 (RTX 3090)."""

from __future__ import annotations

import gc
import importlib.machinery
import sys
import types
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.data_utils import decode_ids_clipped_at_stop, get_hardware_profile
from src.metrics.trajectory import safe_decode_ids
from src.llada_sampler import (
    CandidateAcceptanceTracker,
    compute_normalized_selection_entropy,
    compute_step_alg_temp,
    sample_candidates_and_rank_stats,
    select_nonstop_positions,
)
from src.rac_sampler import (
    DEFAULT_PRIOR_MODE,
    Stage2StepTelemetryAccumulator,
    compute_boundary_pos,
    compute_stop_content_signals,
    select_stage2_positions,
)
from src.rcd_sampler import (
    RCDTelemetryTracker,
    RoleLookupTable,
    apply_hnr_head_repulsion,
    build_role_lookup_table,
    select_rcd_positions_batch,
)
from src.rcd_v2_sampler import (
    RCDv2Config,
    RCDv2TelemetryTracker,
    select_rcd_v2_positions_batch,
)
from src.pcd_sampler import (
    PCDConfig,
    PCDHistoryBuffer,
    PCDTelemetryTracker,
    select_pcd_positions_batch,
)
from src.trajectory_logger import DreamTrajectoryLogger
from src.ws5_samplers import (
    TAPSEmbeddingPerturber,
    apply_eoser_confidence_scaling,
    apply_pos0_stop_veto,
    compute_sas_commit_eligibility,
    get_ass_transfer_counts,
    select_decoupled_positions,
)


def _pytorch_rms_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    x1: torch.Tensor | None = None,
    weight1: torch.Tensor | None = None,
    bias1: torch.Tensor | None = None,
    eps: float = 1e-6,
    dropout_p: float = 0.0,
    rowscale: torch.Tensor | None = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    zero_centered_weight: bool = False,
    return_dropout_mask: bool = False,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
    residual_out: torch.Tensor | None = None,
) -> Any:
    """Exact FP32-accumulated PyTorch RMSNorm fallback when flash_attn Triton kernels are unavailable."""
    x_in = F.dropout(x, p=float(dropout_p), training=bool(dropout_p > 0.0 and x.requires_grad))
    if rowscale is not None:
        x_in = x_in * rowscale

    if residual is not None:
        res_dtype = torch.float32 if residual_in_fp32 else residual.dtype
        res_val = x_in.to(res_dtype) + residual.to(res_dtype)
        if x1 is not None:
            res_val = res_val + x1.to(res_dtype)
        x_f = res_val.float()
    else:
        res_val = x_in.float() if (prenorm and residual_in_fp32) else (x_in if prenorm else None)
        x_f = x_in.float()

    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w = (weight.float() + 1.0) if zero_centered_weight else weight.float()
    y_f = (x_f * inv_rms) * w
    if bias is not None:
        y_f = y_f + bias.float()

    target_dtype = out_dtype if out_dtype is not None else x.dtype
    y = y_f.to(target_dtype)
    if out is not None:
        out.copy_(y)
        y = out

    if prenorm:
        if residual_out is not None and res_val is not None:
            residual_out.copy_(res_val)
            res_val = residual_out
        if return_dropout_mask:
            return y, res_val, None
        return y, res_val

    if return_dropout_mask:
        return y, None
    return y


def ensure_sdar_flash_attn_fallback() -> bool:
    """Provide PyTorch `rms_norm_fn` stub for SDAR when `flash_attn` is missing or ABI-incompatible.

    Returns True if fallback stub was installed/active, False if native `flash_attn` Triton
    `rms_norm_fn` imported cleanly.
    """
    existing = sys.modules.get("flash_attn.ops.triton.layer_norm")
    if getattr(existing, "_dc_is_fallback", False):
        return True
    try:
        from flash_attn.ops.triton.layer_norm import rms_norm_fn as _native_rms  # noqa: F401
        return False
    except Exception:
        pass

    def _make_stub_mod(name: str, *, is_pkg: bool) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=is_pkg)
        if is_pkg:
            mod.__path__ = []  # type: ignore[attr-defined]
        mod._dc_is_fallback = True  # type: ignore[attr-defined]
        return mod

    fa = _make_stub_mod("flash_attn", is_pkg=True)
    fa_ops = _make_stub_mod("flash_attn.ops", is_pkg=True)
    fa_triton = _make_stub_mod("flash_attn.ops.triton", is_pkg=True)
    fa_ln = _make_stub_mod("flash_attn.ops.triton.layer_norm", is_pkg=False)
    fa_ln.rms_norm_fn = _pytorch_rms_norm_fn  # type: ignore[attr-defined]
    fa_triton.layer_norm = fa_ln  # type: ignore[attr-defined]
    fa_ops.triton = fa_triton  # type: ignore[attr-defined]
    fa.ops = fa_ops  # type: ignore[attr-defined]

    sys.modules["flash_attn"] = fa
    sys.modules["flash_attn.ops"] = fa_ops
    sys.modules["flash_attn.ops.triton"] = fa_triton
    sys.modules["flash_attn.ops.triton.layer_norm"] = fa_ln
    return True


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
    if block_diffusion and "sdar" in str(model_id).lower():
        if ensure_sdar_flash_attn_fallback():
            kwargs["attn_implementation"] = "sdpa"
    if use_4bit:
        kwargs["quantization_config"] = build_bnb_config(protocol, precision=precision)
    if not is_diffusion and "attn_implementation" not in kwargs:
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
    rank_temperature: float | None = None,
    rank_apply_top_p: bool = True,
    log_candidate_acceptance: bool = False,
    sas_commit: bool = False,
    sas_early_frac: float = 0.85,
    sas_min_content_tokens: int = 1,
    sn_coe_mode: str = "none",
    sn_coe_target_disp: float = 0.35,
    sn_coe_z_temp: float = 0.40,
    tlc_tpos: float = 1.0,
    rac_enable: bool = False,
    rac_prior: str = DEFAULT_PRIOR_MODE,
    rac_alpha: float = 3.0,
    rac_gamma: float = 6.0,
    rac_eta_h: float = 0.0,
    rac_risk_mode: str = "all",
    rac_u_mode: str = "visible",
    rac_interaction_mode: str | None = None,
    rac_kl_cap: float = 0.0,
    rac_early_window_frac: float | None = None,
    hazard_eta_max: float = 0.0,
    hazard_kl_budget: float = 0.02,
    rcd_enable: bool = False,
    rcd_tau: float = 0.15,
    rcd_lam: float = 18.0,
    rcd_eta: float = 0.02,
    rcd_floor_mode: str = "squared",
    rcd_neighbor_bit: bool = False,
    rcd_leftmost_only: bool = False,
    rcd_floor_start_step: int = 0,
    rcd_role_table: RoleLookupTable | None = None,
    hnr_enable: bool = False,
    hnr_gamma: float = 64.0 / 7.0,
    hnr_temp: float = 0.6,
    hnr_predict: bool = False,
    rcd_v2_enable: bool = False,
    rcd_v2_config: RCDv2Config | None = None,
    pcd_enable: bool = False,
    pcd_config: PCDConfig | None = None,
    exclude_mask_logit: bool = False,
) -> dict[str, Any]:
    """Run Dream diffusion_generate on a left-padded batch with online trajectory logging."""
    if sum(bool(x) for x in (rcd_enable, rcd_v2_enable, rac_enable, pcd_enable)) > 1:
        raise ValueError("rcd_enable, rcd_v2_enable, rac_enable, and pcd_enable are mutually exclusive")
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
    )

    if (
        alg in ("explicit_ltr", "tpp", "strict_tpp", "egi", "tlc")
        or rcd_enable
        or rcd_v2_enable
        or pcd_enable
        or hnr_enable
        or exclude_mask_logit
        or rac_enable
        or float(hazard_eta_max) > 0.0
        or alg_temp_schedule != "constant"
        or log_sel_entropy
        or float(eoser_min_gamma) < 1.0
        or float(taps_sigma) > 0.0
        or use_ass_schedule
        or forbid_stop_at_pos0
        or preserve_stop_commitments
        or rank_temperature is not None
        or not rank_apply_top_p
        or log_candidate_acceptance
        or sas_commit
        or sn_coe_mode != "none"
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
            preserve_stop_commitments=preserve_stop_commitments,
            rank_temperature=rank_temperature,
            rank_apply_top_p=rank_apply_top_p,
            log_candidate_acceptance=log_candidate_acceptance,
            sas_commit=sas_commit,
            sas_early_frac=sas_early_frac,
            sas_min_content_tokens=sas_min_content_tokens,
            sn_coe_mode=sn_coe_mode,
            sn_coe_target_disp=sn_coe_target_disp,
            sn_coe_z_temp=sn_coe_z_temp,
            tlc_tpos=tlc_tpos,
            rac_enable=rac_enable,
            rac_prior=rac_prior,
            rac_alpha=rac_alpha,
            rac_gamma=rac_gamma,
            rac_eta_h=rac_eta_h,
            rac_risk_mode=rac_risk_mode,
            rac_u_mode=rac_u_mode,
            rac_interaction_mode=rac_interaction_mode,
            rac_kl_cap=rac_kl_cap,
            rac_early_window_frac=rac_early_window_frac,
            hazard_eta_max=hazard_eta_max,
            hazard_kl_budget=hazard_kl_budget,
            rcd_enable=rcd_enable,
            rcd_tau=rcd_tau,
            rcd_lam=rcd_lam,
            rcd_eta=rcd_eta,
            rcd_floor_mode=rcd_floor_mode,
            rcd_neighbor_bit=rcd_neighbor_bit,
            rcd_leftmost_only=rcd_leftmost_only,
            rcd_floor_start_step=rcd_floor_start_step,
            rcd_role_table=rcd_role_table,
            hnr_enable=hnr_enable,
            hnr_gamma=hnr_gamma,
            hnr_temp=hnr_temp,
            hnr_predict=hnr_predict,
            hnr_rng=(
                torch.Generator(device=input_ids.device).manual_seed(int(seed) + 104729)
                if hnr_enable
                else None
            ),
            rcd_v2_enable=rcd_v2_enable,
            rcd_v2_config=rcd_v2_config,
            pcd_enable=pcd_enable,
            pcd_config=pcd_config,
            exclude_mask_logit=exclude_mask_logit,
            position_rng=(
                torch.Generator(device=input_ids.device).manual_seed(seed ^ 0x6A09E667)
                if (
                    rcd_enable
                    or rcd_v2_enable
                    or pcd_enable
                    or rac_enable
                    or alg == "tlc"
                    or (
                        (preserve_stop_commitments or alg == "strict_tpp" or sn_coe_mode != "none")
                        and (alg_temp > 0.0 or sn_coe_mode != "none")
                    )
                )
                else None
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
    texts = [safe_decode_ids(tokenizer, row.tolist(), skip_special_tokens=False) for row in gen_ids]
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
    preserve_stop_commitments: bool = False,
    rank_temperature: float | None = None,
    rank_apply_top_p: bool = True,
    log_candidate_acceptance: bool = False,
    position_rng: torch.Generator | None = None,
    sas_commit: bool = False,
    sas_early_frac: float = 0.85,
    sas_min_content_tokens: int = 1,
    sn_coe_mode: str = "none",
    sn_coe_target_disp: float = 0.35,
    sn_coe_z_temp: float = 0.40,
    tlc_tpos: float = 1.0,
    rac_enable: bool = False,
    rac_prior: str = DEFAULT_PRIOR_MODE,
    rac_alpha: float = 3.0,
    rac_gamma: float = 6.0,
    rac_eta_h: float = 0.0,
    rac_risk_mode: str = "all",
    rac_u_mode: str = "visible",
    rac_interaction_mode: str | None = None,
    rac_kl_cap: float = 0.0,
    rac_early_window_frac: float | None = None,
    hazard_eta_max: float = 0.0,
    hazard_kl_budget: float = 0.02,
    rcd_enable: bool = False,
    rcd_tau: float = 0.15,
    rcd_lam: float = 18.0,
    rcd_eta: float = 0.02,
    rcd_floor_mode: str = "squared",
    rcd_neighbor_bit: bool = False,
    rcd_leftmost_only: bool = False,
    rcd_floor_start_step: int = 0,
    rcd_role_table: RoleLookupTable | None = None,
    hnr_enable: bool = False,
    hnr_gamma: float = 64.0 / 7.0,
    hnr_temp: float = 0.6,
    hnr_predict: bool = False,
    hnr_rng: torch.Generator | None = None,
    rcd_v2_enable: bool = False,
    rcd_v2_config: RCDv2Config | None = None,
    pcd_enable: bool = False,
    pcd_config: PCDConfig | None = None,
    exclude_mask_logit: bool = False,
) -> dict[str, Any]:
    """Unified custom Dream reverse-diffusion loop for TPP, Strict TPP, TLC, RAC, RCD, PCD, EGI, EOSER, ASS, and TAPS."""
    if sum(bool(x) for x in (rcd_enable, rcd_v2_enable, rac_enable, pcd_enable)) > 1:
        raise ValueError("rcd_enable, rcd_v2_enable, rac_enable, and pcd_enable are mutually exclusive")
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
    step_sel_entropy_list: list[torch.Tensor] = []
    egi_initialized = False
    acceptance_tracker = CandidateAcceptanceTracker(stop_token_ids, total_steps=steps) if log_candidate_acceptance else None
    stage2_telemetry = (
        Stage2StepTelemetryAccumulator(total_steps=steps)
        if (not rcd_enable and not rcd_v2_enable and not pcd_enable and (rac_enable or alg == "tlc" or float(hazard_eta_max) > 0.0 or log_candidate_acceptance))
        else None
    )
    rcd_telemetry: RCDTelemetryTracker | None = None
    rcd_v2_telemetry: RCDv2TelemetryTracker | None = None
    rcd_v2_cfg = rcd_v2_config if rcd_v2_config is not None else RCDv2Config()
    rcd_v2_used = torch.zeros((bsz,), dtype=torch.bool, device=x.device)
    pcd_telemetry: PCDTelemetryTracker | None = None
    pcd_cfg = pcd_config if pcd_config is not None else PCDConfig()
    pcd_history = PCDHistoryBuffer(bsz, max_len=pcd_cfg.history_len, dtype=pcd_cfg.history_dtype) if pcd_enable else None
    active_role_table: RoleLookupTable | None = rcd_role_table
    stop_tensor_dev = x.new_tensor(stop_token_ids) if stop_token_ids else x.new_empty((0,), dtype=torch.long)
    sas_fallback_steps = 0
    sas_total_steps = 0
    sas_fallback_slots = 0
    sas_total_slots = 0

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
            gen_mask = mask_index[:, prompt_len:]
            if ass_counts is not None:
                n_transfer = int(ass_counts[i])
            else:
                num_mask_token = gen_mask.sum() / bsz
                n_transfer = int(num_mask_token * (1.0 - s / t)) if i < steps - 1 else int(num_mask_token)

            gen_logits = logits[:, prompt_len:, :].float()
            del out_m, logits
            if (rcd_enable or rcd_v2_enable or pcd_enable or exclude_mask_logit) and mask_token_id is not None and 0 <= int(mask_token_id) < gen_logits.shape[-1]:
                gen_logits[:, :, int(mask_token_id)] = -torch.inf
            if forbid_stop_at_pos0:
                gen_logits = apply_pos0_stop_veto(gen_logits, gen_mask, stop_token_ids)
            need_full_probs = bool(
                rcd_enable
                or rcd_v2_enable
                or pcd_enable
                or rac_enable
                or hnr_enable
                or alg in ("egi", "tlc")
                or float(hazard_eta_max) > 0.0
            )
            cand_stats = sample_candidates_and_rank_stats(
                gen_logits,
                temperature=temperature,
                top_p=top_p,
                rank_temperature=rank_temperature,
                rank_apply_top_p=rank_apply_top_p,
                rank_chunk_size=(1 if (bsz > 1 and max_new_tokens >= 64) else None),
                keep_full_probs=need_full_probs,
            )
            vocab_size_gen = int(gen_logits.shape[-1])
            del gen_logits
            if hnr_enable:
                cand_stats = apply_hnr_head_repulsion(
                    cand_stats,
                    x[:, prompt_len:],
                    gen_mask,
                    mask_token_id=int(mask_token_id),
                    gamma=float(hnr_gamma),
                    temp=float(hnr_temp),
                    predict=bool(hnr_predict),
                    per_step=max(1, int(n_transfer)),
                    generator=hnr_rng,
                )
            x0 = cand_stats["x0"]
            chosen_sample_probs = cand_stats["chosen_sample_probs"]
            rank_probs = cand_stats.get("rank_probs")

            use_egi_init = (alg == "egi") and (not egi_initialized)
            score_space: str | None = "prob"
            if alg == "explicit_ltr":
                pos_scores = -torch.arange(max_new_tokens, device=x.device, dtype=torch.float32).unsqueeze(0).expand(bsz, max_new_tokens)
                score_space = None
            elif alg == "origin":
                pos_scores = torch.rand((bsz, max_new_tokens), device=x.device, dtype=torch.float32)
                score_space = None
            elif alg in ("tpp", "strict_tpp", "tlc"):
                pos_scores = cand_stats["max_prob"]
            elif alg == "egi":
                if use_egi_init:
                    xlogy_vals = torch.special.xlogy(rank_probs, rank_probs)
                    pos_scores = -(xlogy_vals).sum(dim=-1)
                    score_space = None
                else:
                    pos_scores = cand_stats["max_prob"]
            elif alg == "entropy":
                pos_scores = cand_stats["neg_entropy"]
                score_space = "neg_entropy"
            elif alg in ("maskgit_plus", "low_confidence"):
                pos_scores = cand_stats["chosen_rank_probs"]
            elif alg == "topk_margin":
                pos_scores = cand_stats["margin"]
            else:
                raise ValueError(f"Unknown Dream custom alg: {alg}")

            if score_space is not None and float(eoser_min_gamma) < 1.0 and alg != "strict_tpp":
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
            use_sn_coe = (
                sn_coe_mode != "none"
                and alg not in ("origin", "explicit_ltr")
                and not use_egi_init
            )
            is_stochastic = (cur_alg_temp > 0.0 or use_sn_coe) and alg not in ("origin", "explicit_ltr") and (not use_egi_init)
            stop_candidates = (
                torch.isin(x0, stop_tensor_dev)
                if is_stochastic and preserve_stop_commitments and alg != "strict_tpp" and position_rng is not None else None
            )

            sel_ent_row = torch.zeros((bsz,), dtype=torch.float32)
            masked_scores = pos_scores.masked_fill(~gen_mask, float("-inf"))
            transfer = torch.zeros_like(gen_mask, dtype=torch.bool)
            committed_nonstop_gen = (~gen_mask) & ~torch.isin(x[:, prompt_len:], stop_tensor_dev) if sas_commit else None
            x0_eff = x0.clone() if float(hazard_eta_max) > 0.0 else x0
            if rcd_enable:
                if active_role_table is None:
                    active_role_table = build_role_lookup_table(
                        tokenizer,
                        vocab_size_gen,
                        stop_token_ids,
                        mask_token_id=mask_token_id,
                        device=x.device,
                    )
                if rcd_telemetry is None:
                    rcd_telemetry = RCDTelemetryTracker(steps, active_role_table)
                k_batch = [min(int(n_transfer), int(gen_mask[r].sum().item())) for r in range(bsz)]
                eff_rcd_eta = float(rcd_eta) if i >= int(rcd_floor_start_step) else 0.0
                eff_rcd_floor_mode = str(rcd_floor_mode) if eff_rcd_eta > 0.0 else "none"
                rcd_out = select_rcd_positions_batch(
                    max_prob=pos_scores,
                    sample_probs=cand_stats["sample_probs"],
                    gen_tokens=x[:, prompt_len:],
                    gen_mask=gen_mask,
                    role_table=active_role_table,
                    k_per_row=k_batch,
                    tau=float(rcd_tau),
                    lam=float(rcd_lam),
                    eta=eff_rcd_eta,
                    floor_mode=eff_rcd_floor_mode,
                    neighbor_bit=bool(rcd_neighbor_bit),
                    leftmost_only=bool(rcd_leftmost_only),
                    generator=position_rng,
                )
                transfer = rcd_out["selected_mask"]
                if acceptance_tracker is not None:
                    for r in range(bsz):
                        k_tok = k_batch[r]
                        if k_tok <= 0:
                            continue
                        det_idx = torch.topk(masked_scores[r], k=k_tok).indices
                        acceptance_tracker.update(
                            step_idx=i,
                            mask_row=gen_mask[r],
                            sample_probs_chosen_row=chosen_sample_probs[r],
                            x0_row=x0_eff[r],
                            selected_idx=rcd_out["selected_idx"][r],
                            det_idx=det_idx,
                        )
                rcd_telemetry.record_batch(
                    step_idx=i,
                    rcd_out=rcd_out,
                    x0=x0_eff,
                    gen_tokens=x[:, prompt_len:],
                    gen_mask=gen_mask,
                )
            elif rcd_v2_enable:
                if active_role_table is None:
                    active_role_table = build_role_lookup_table(
                        tokenizer,
                        vocab_size_gen,
                        stop_token_ids,
                        mask_token_id=mask_token_id,
                        device=x.device,
                    )
                if rcd_v2_telemetry is None:
                    rcd_v2_telemetry = RCDv2TelemetryTracker(steps, active_role_table, config=rcd_v2_cfg)
                k_batch = [min(int(n_transfer), int(gen_mask[r].sum().item())) for r in range(bsz)]
                rcd_v2_out = select_rcd_v2_positions_batch(
                    max_prob=pos_scores,
                    sample_probs=cand_stats["sample_probs"],
                    gen_tokens=x[:, prompt_len:],
                    gen_mask=gen_mask,
                    role_table=active_role_table,
                    k_per_row=k_batch,
                    step_idx=i,
                    total_steps=steps,
                    used_intervention=rcd_v2_used,
                    config=rcd_v2_cfg,
                    generator=position_rng,
                )
                rcd_v2_used = rcd_v2_out["used_intervention_next"]
                transfer = rcd_v2_out["selected_mask"]
                if acceptance_tracker is not None:
                    for r in range(bsz):
                        k_tok = k_batch[r]
                        if k_tok <= 0:
                            continue
                        det_idx = torch.topk(masked_scores[r], k=k_tok).indices
                        acceptance_tracker.update(
                            step_idx=i,
                            mask_row=gen_mask[r],
                            sample_probs_chosen_row=chosen_sample_probs[r],
                            x0_row=x0_eff[r],
                            selected_idx=rcd_v2_out["selected_idx"][r],
                            det_idx=det_idx,
                        )
                rcd_v2_telemetry.record_batch(
                    step_idx=i,
                    rcd_v2_out=rcd_v2_out,
                    x0=x0_eff,
                    gen_tokens=x[:, prompt_len:],
                    gen_mask=gen_mask,
                )
            elif pcd_enable:
                if active_role_table is None:
                    active_role_table = build_role_lookup_table(
                        tokenizer,
                        vocab_size_gen,
                        stop_token_ids,
                        mask_token_id=mask_token_id,
                        device=x.device,
                    )
                if pcd_telemetry is None:
                    pcd_telemetry = PCDTelemetryTracker(steps, active_role_table, config=pcd_cfg)
                k_batch = [min(int(n_transfer), int(gen_mask[r].sum().item())) for r in range(bsz)]
                pcd_out = select_pcd_positions_batch(
                    max_prob=pos_scores,
                    sample_probs=cand_stats["sample_probs"],
                    gen_tokens=x[:, prompt_len:],
                    gen_mask=gen_mask,
                    role_table=active_role_table,
                    k_per_row=k_batch,
                    step_idx=i,
                    total_steps=steps,
                    history_buffer=pcd_history,
                    block_index=0,
                    exposure_scope="full_canvas",
                    config=pcd_cfg,
                    generator=position_rng,
                    shuffle_seed_base=int(noise_seed),
                )
                transfer = pcd_out["selected_mask"]
                if acceptance_tracker is not None:
                    for r in range(bsz):
                        k_tok = k_batch[r]
                        if k_tok <= 0:
                            continue
                        det_idx = torch.topk(masked_scores[r], k=k_tok).indices
                        acceptance_tracker.update(
                            step_idx=i,
                            mask_row=gen_mask[r],
                            sample_probs_chosen_row=chosen_sample_probs[r],
                            x0_row=x0_eff[r],
                            selected_idx=pcd_out["selected_idx"][r],
                            det_idx=det_idx,
                        )
                pcd_telemetry.record_batch(
                    step_idx=i,
                    pcd_out=pcd_out,
                    x0=x0_eff,
                    gen_tokens=x[:, prompt_len:],
                    gen_mask=gen_mask,
                )
            else:
                for r in range(bsz):
                    n_masked_r = int(gen_mask[r].sum().item())
                    k_tok = min(n_transfer, n_masked_r)
                    det_idx = torch.topk(masked_scores[r], k=k_tok).indices if k_tok > 0 else torch.empty((0,), dtype=torch.long, device=x.device)
                    if rac_enable or alg == "tlc":
                        if k_tok > 0:
                            s2 = select_stage2_positions(
                                max_prob_row=pos_scores[r],
                                sample_probs_row=cand_stats["sample_probs"][r],
                                gen_tokens_row=x[r, prompt_len:],
                                gen_mask_row=gen_mask[r],
                                stop_token_ids=stop_token_ids,
                                k_tok=k_tok,
                                step_idx=i,
                                total_steps=steps,
                                alg=alg,
                                tlc_tpos=tlc_tpos,
                                rac_enable=rac_enable,
                                rac_prior=rac_prior,
                                rac_alpha=rac_alpha,
                                rac_gamma=rac_gamma,
                                rac_eta_h=rac_eta_h,
                                rac_risk_mode=rac_risk_mode,
                                rac_u_mode=rac_u_mode,
                                rac_interaction_mode=rac_interaction_mode,
                                rac_kl_cap=rac_kl_cap,
                                rac_early_window_frac=rac_early_window_frac,
                                hazard_eta_max=hazard_eta_max,
                                hazard_kl_budget=hazard_kl_budget,
                                generator=position_rng,
                            )
                            sel = s2["selected_idx"]
                            if s2["tilde_probs_sel"] is not None:
                                new_tok = (
                                    torch.multinomial(s2["tilde_probs_sel"], num_samples=1).squeeze(-1)
                                    if temperature > 0.0
                                    else torch.argmax(s2["tilde_probs_sel"], dim=-1)
                                )
                                x0_eff[r, sel] = new_tok
                                chosen_sample_probs[r, sel] = s2["tilde_probs_sel"].gather(-1, new_tok.unsqueeze(-1)).squeeze(-1)
                            transfer[r, sel] = True
                            if acceptance_tracker is not None:
                                acceptance_tracker.update(
                                    step_idx=i,
                                    mask_row=gen_mask[r],
                                    sample_probs_chosen_row=chosen_sample_probs[r],
                                    x0_row=x0_eff[r],
                                    selected_idx=sel,
                                    det_idx=det_idx,
                                )
                            if stage2_telemetry is not None:
                                stage2_telemetry.record(
                                    step_idx=i,
                                    rac_res=s2["rac_res"],
                                    selected_idx=sel,
                                    x0_row=x0_eff[r],
                                    gen_tokens_row=x[r, prompt_len:],
                                    gen_mask_row=gen_mask[r],
                                    stop_token_ids=stop_token_ids,
                                    boundary_pos=s2["boundary_pos"],
                                    sample_c_row=s2["sample_c"],
                                    hazard_info=s2["hazard_res"],
                                    wall_ms=s2["wall_ms"],
                                )
                        continue
                    if stop_candidates is not None:
                        if k_tok:
                            selected, sel_ent_row[r] = select_nonstop_positions(
                                pos_scores[r], gen_mask[r], stop_candidates[r], k_tok,
                                cur_alg_temp, position_rng,
                            )
                            transfer[r, selected] = True
                            if acceptance_tracker is not None:
                                acceptance_tracker.update(
                                    step_idx=i,
                                    mask_row=gen_mask[r],
                                    sample_probs_chosen_row=chosen_sample_probs[r],
                                    x0_row=x0[r],
                                    selected_idx=selected,
                                    det_idx=det_idx,
                                    eligible_row=gen_mask[r] & ~stop_candidates[r],
                                )
                        continue
                    if sas_commit or use_sn_coe:
                        if sas_commit and committed_nonstop_gen is not None:
                            elig_r, _ = compute_sas_commit_eligibility(
                                gen_mask[r],
                                x0[r],
                                committed_nonstop_gen[r],
                                stop_token_ids,
                                step_idx=i,
                                total_steps=steps,
                                sas_early_frac=sas_early_frac,
                                sas_min_content_tokens=sas_min_content_tokens,
                                prior_nonstop_count=0,
                            )
                        else:
                            elig_r = gen_mask[r]
                        if k_tok > 0:
                            sel, sel_ent_row[r], fb_slots = select_decoupled_positions(
                                pos_scores[r],
                                gen_mask[r],
                                k_tok,
                                eligible_row=elig_r,
                                sn_coe_mode=sn_coe_mode if use_sn_coe else "none",
                                sn_coe_target_disp=sn_coe_target_disp,
                                sn_coe_z_temp=sn_coe_z_temp,
                                alg_temp=cur_alg_temp if is_stochastic else 0.0,
                                generator=position_rng,
                            )
                            transfer[r, sel] = True
                            if sas_commit:
                                sas_total_steps += 1
                                sas_total_slots += k_tok
                                if fb_slots > 0:
                                    sas_fallback_steps += 1
                                    sas_fallback_slots += fb_slots
                            if acceptance_tracker is not None:
                                acceptance_tracker.update(
                                    step_idx=i,
                                    mask_row=gen_mask[r],
                                    sample_probs_chosen_row=chosen_sample_probs[r],
                                    x0_row=x0[r],
                                    selected_idx=sel,
                                    det_idx=det_idx,
                                    eligible_row=elig_r,
                                )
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
                            if position_rng is not None:
                                picked = torch.multinomial(probs_pos, num_samples=k_tok, replacement=False, generator=position_rng)
                            else:
                                picked = torch.multinomial(probs_pos, num_samples=k_tok, replacement=False)
                            sel = m_idx[picked]
                        else:
                            sel = det_idx
                        transfer[r, sel] = True
                        if acceptance_tracker is not None:
                            acceptance_tracker.update(
                                step_idx=i,
                                mask_row=gen_mask[r],
                                sample_probs_chosen_row=chosen_sample_probs[r],
                                x0_row=x0[r],
                                selected_idx=sel,
                                det_idx=det_idx,
                            )
                        if stage2_telemetry is not None:
                            b_pos_r = compute_boundary_pos(x[r, prompt_len:], gen_mask[r], stop_token_ids)
                            sig_r = compute_stop_content_signals(cand_stats["sample_probs"][r], stop_token_ids, return_content_probs=False)
                            stage2_telemetry.record(
                                step_idx=i,
                                rac_res=None,
                                selected_idx=sel,
                                x0_row=x0[r],
                                gen_tokens_row=x[r, prompt_len:],
                                gen_mask_row=gen_mask[r],
                                stop_token_ids=stop_token_ids,
                                boundary_pos=b_pos_r,
                                sample_c_row=sig_r["c"],
                            )

            step_sel_entropy_list.append(sel_ent_row)
            if torch.any(transfer):
                x[:, prompt_len:][transfer] = x0_eff[transfer]
                if use_egi_init:
                    egi_initialized = True

            x = logger.tokens_hook(i, x, None)

    gen_ids = x[:, prompt_len:].detach().cpu()
    if rcd_enable or rcd_v2_enable or pcd_enable or exclude_mask_logit:
        texts = [
            decode_ids_clipped_at_stop(tokenizer, row.tolist(), stop_token_ids, skip_special_tokens=True)
            for row in gen_ids
        ]
    else:
        texts = [safe_decode_ids(tokenizer, row.tolist(), skip_special_tokens=False) for row in gen_ids]
    traj = logger.summary()
    sel_ent_tensor = (
        torch.stack(step_sel_entropy_list, dim=1)
        if step_sel_entropy_list
        else torch.empty((bsz, 0), dtype=torch.float32)
    )
    out_dict = {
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
    if acceptance_tracker is not None:
        out_dict["candidate_acceptance_summary"] = acceptance_tracker.summary()
    if stage2_telemetry is not None:
        out_dict["stage2_telemetry"] = stage2_telemetry.summary()
    elif rcd_telemetry is not None:
        out_dict["stage2_telemetry"] = rcd_telemetry.summary()
    elif rcd_v2_telemetry is not None:
        out_dict["stage2_telemetry"] = rcd_v2_telemetry.summary()
        out_dict["rcd_v2_step_trace"] = rcd_v2_telemetry.export_step_trace_npz_dict()
    elif pcd_telemetry is not None:
        out_dict["stage2_telemetry"] = pcd_telemetry.summary()
        out_dict["pcd_step_trace"] = pcd_telemetry.export_step_trace_npz_dict()
    if sas_commit:
        out_dict["sas_stats"] = {
            "sas_fallback_steps": int(sas_fallback_steps),
            "sas_total_steps": int(sas_total_steps),
            "sas_fallback_slots": int(sas_fallback_slots),
            "sas_total_slots": int(sas_total_slots),
        }
    return out_dict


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
    texts = [safe_decode_ids(tokenizer, row.tolist(), skip_special_tokens=False) for row in gen_ids]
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
    texts = [safe_decode_ids(tokenizer, row.tolist(), skip_special_tokens=False) for row in gen_ids]

    return {
        "sequences": seq.detach().cpu(),
        "gen_ids": gen_ids,
        "texts": texts,
        "prompt_len": prompt_len,
    }
