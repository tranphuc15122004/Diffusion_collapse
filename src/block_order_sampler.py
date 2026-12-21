"""Fixed-budget block diffusion for the SDAR and LLaDA 2 order contrast."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from src.llada_sampler import (
    CandidateAcceptanceTracker,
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
from src.ws5_samplers import (
    compute_sas_commit_eligibility,
    select_decoupled_positions,
)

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
    alg: str = "maskgit_plus",
    rank_temperature: float | None = None,
    rank_apply_top_p: bool = True,
    preserve_stop_commitments: bool = True,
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
    rcd_role_table: RoleLookupTable | None = None,
    rcd_v2_enable: bool = False,
    rcd_v2_config: RCDv2Config | None = None,
    pcd_enable: bool = False,
    pcd_config: PCDConfig | None = None,
) -> dict[str, Any]:
    """Decode aligned blocks with the same number of forwards in both arms."""
    if sum(bool(x) for x in (rcd_enable, rcd_v2_enable, rac_enable, pcd_enable)) > 1:
        raise ValueError("rcd_enable, rcd_v2_enable, rac_enable, and pcd_enable are mutually exclusive")
    if arch not in BLOCK_ARCHS or block_length <= 0 or max_new_tokens % block_length:
        raise ValueError("Block order decoding requires supported architecture and whole output blocks")
    if alg not in ("maskgit_plus", "strict_tpp", "tpp", "tlc", "egi"):
        raise ValueError(
            f"Unsupported block order alg='{alg}'. Expected maskgit_plus, strict_tpp, tpp, tlc, or egi"
        )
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
    acceptance_tracker = CandidateAcceptanceTracker(stop_token_ids, total_steps=steps) if log_candidate_acceptance else None
    stage2_telemetry = (
        Stage2StepTelemetryAccumulator(total_steps=steps)
        if (not rcd_enable and not rcd_v2_enable and not pcd_enable and (rac_enable or alg == "tlc" or float(hazard_eta_max) > 0.0 or log_candidate_acceptance))
        else None
    )
    rcd_telemetry: RCDTelemetryTracker | None = None
    rcd_v2_telemetry: RCDv2TelemetryTracker | None = None
    rcd_v2_cfg = rcd_v2_config if rcd_v2_config is not None else RCDv2Config()
    # Trajectory-level max-once flag persists across blocks (05 §6.3).
    rcd_v2_used = torch.zeros((bsz,), dtype=torch.bool, device=x.device)
    pcd_telemetry: PCDTelemetryTracker | None = None
    pcd_cfg = pcd_config if pcd_config is not None else PCDConfig()
    pcd_history = PCDHistoryBuffer(bsz, max_len=pcd_cfg.history_len, dtype=pcd_cfg.history_dtype) if pcd_enable else None
    active_role_table: RoleLookupTable | None = rcd_role_table
    per_step, extra = divmod(block_length, steps_per_block)
    nfe = 0
    sas_fallback_steps = 0
    sas_total_steps = 0
    sas_fallback_slots = 0
    sas_total_slots = 0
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
            st = sample_candidates_and_rank_stats(
                logits,
                temperature=temperature,
                top_p=top_p,
                rank_temperature=rank_temperature,
                rank_apply_top_p=rank_apply_top_p,
            )
            tokens = st["x0"]
            raw_prob = st["chosen_raw_probs"]
            chosen_sample = st["chosen_sample_probs"]
            raw_probs_full = st["raw_probs"]
            sample_probs_full = st["sample_probs"]
            entropy = st["tok_entropy_bits"]
            use_egi_init = (alg == "egi") and (nfe == 1)
            if use_egi_init:
                scores = entropy
            elif alg in ("strict_tpp", "tpp", "tlc", "egi"):
                scores = st["max_prob"]
            else:
                scores = st["chosen_rank_probs"]
            mask_entropy.append(((entropy * masked).sum(1) / masked.sum(1).clamp_min(1)).cpu())
            k = per_step + int(step < extra)
            det_selected = scores.masked_fill(~masked, -torch.inf).topk(k, dim=-1).indices
            if rcd_enable and not use_egi_init:
                if active_role_table is None:
                    active_role_table = build_role_lookup_table(
                        tokenizer,
                        logits.shape[-1],
                        stop_token_ids,
                        mask_token_id=mask_token_id,
                        device=x.device,
                    )
                if rcd_telemetry is None:
                    rcd_telemetry = RCDTelemetryTracker(steps, active_role_table)
                b_local_list = []
                for i in range(bsz):
                    b_global = compute_boundary_pos(
                        x[i, prompt_len:end],
                        x[i, prompt_len:end] == mask_token_id,
                        stop_token_ids,
                    )
                    b_local_list.append(max(0, min(block_length, b_global - offset)))
                rcd_out = select_rcd_positions_batch(
                    max_prob=scores,
                    sample_probs=sample_probs_full,
                    gen_tokens=block,
                    gen_mask=masked,
                    role_table=active_role_table,
                    k_per_row=k,
                    tau=float(rcd_tau),
                    lam=float(rcd_lam),
                    eta=float(rcd_eta),
                    floor_mode=str(rcd_floor_mode),
                    neighbor_bit=bool(rcd_neighbor_bit),
                    boundary_pos_override=b_local_list,
                    generator=position_rng,
                )
                selected = torch.stack(rcd_out["selected_idx"])
                if acceptance_tracker is not None:
                    for i in range(bsz):
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=selected[i],
                            det_idx=det_selected[i],
                        )
                rcd_telemetry.record_batch(
                    step_idx=nfe - 1,
                    rcd_out=rcd_out,
                    x0=tokens,
                    gen_tokens=block,
                    gen_mask=masked,
                    block_index=offset // block_length,
                )
            elif rcd_v2_enable and not use_egi_init:
                if active_role_table is None:
                    active_role_table = build_role_lookup_table(
                        tokenizer,
                        logits.shape[-1],
                        stop_token_ids,
                        mask_token_id=mask_token_id,
                        device=x.device,
                    )
                if rcd_v2_telemetry is None:
                    rcd_v2_telemetry = RCDv2TelemetryTracker(steps, active_role_table, config=rcd_v2_cfg)
                b_local_list = []
                for i in range(bsz):
                    b_global = compute_boundary_pos(
                        x[i, prompt_len:end],
                        x[i, prompt_len:end] == mask_token_id,
                        stop_token_ids,
                    )
                    b_local_list.append(max(0, min(block_length, b_global - offset)))
                rcd_v2_out = select_rcd_v2_positions_batch(
                    max_prob=scores,
                    sample_probs=sample_probs_full,
                    gen_tokens=block,
                    gen_mask=masked,
                    role_table=active_role_table,
                    k_per_row=k,
                    step_idx=nfe - 1,
                    total_steps=steps,
                    used_intervention=rcd_v2_used,
                    config=rcd_v2_cfg,
                    boundary_pos_override=b_local_list,
                    generator=position_rng,
                )
                rcd_v2_used = rcd_v2_out["used_intervention_next"]
                selected = torch.stack(rcd_v2_out["selected_idx"])
                if acceptance_tracker is not None:
                    for i in range(bsz):
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=selected[i],
                            det_idx=det_selected[i],
                        )
                rcd_v2_telemetry.record_batch(
                    step_idx=nfe - 1,
                    rcd_v2_out=rcd_v2_out,
                    x0=tokens,
                    gen_tokens=block,
                    gen_mask=masked,
                    block_index=offset // block_length,
                )
            elif pcd_enable and not use_egi_init:
                if active_role_table is None:
                    active_role_table = build_role_lookup_table(
                        tokenizer,
                        logits.shape[-1],
                        stop_token_ids,
                        mask_token_id=mask_token_id,
                        device=x.device,
                    )
                if pcd_telemetry is None:
                    pcd_telemetry = PCDTelemetryTracker(steps, active_role_table, config=pcd_cfg)
                b_local_list = []
                for i in range(bsz):
                    b_global = compute_boundary_pos(
                        x[i, prompt_len:end],
                        x[i, prompt_len:end] == mask_token_id,
                        stop_token_ids,
                    )
                    b_local_list.append(max(0, min(block_length, b_global - offset)))
                pcd_out = select_pcd_positions_batch(
                    max_prob=scores,
                    sample_probs=sample_probs_full,
                    gen_tokens=block,
                    gen_mask=masked,
                    role_table=active_role_table,
                    k_per_row=k,
                    step_idx=nfe - 1,
                    total_steps=steps,
                    history_buffer=pcd_history,
                    block_index=offset // block_length,
                    exposure_scope="block_local",
                    config=pcd_cfg,
                    boundary_pos_override=b_local_list,
                    generator=position_rng,
                    shuffle_seed_base=int(seed),
                )
                selected = torch.stack(pcd_out["selected_idx"])
                if acceptance_tracker is not None:
                    for i in range(bsz):
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=selected[i],
                            det_idx=det_selected[i],
                        )
                pcd_telemetry.record_batch(
                    step_idx=nfe - 1,
                    pcd_out=pcd_out,
                    x0=tokens,
                    gen_tokens=block,
                    gen_mask=masked,
                    block_index=offset // block_length,
                )
            elif (rac_enable or alg == "tlc") and not use_egi_init:
                sel_rows = []
                for i in range(bsz):
                    b_global = compute_boundary_pos(
                        x[i, prompt_len:end],
                        x[i, prompt_len:end] == mask_token_id,
                        stop_token_ids,
                    )
                    b_local = max(0, min(block_length, b_global - offset))
                    s2 = select_stage2_positions(
                        max_prob_row=scores[i],
                        sample_probs_row=sample_probs_full[i],
                        gen_tokens_row=block[i],
                        gen_mask_row=masked[i],
                        stop_token_ids=stop_token_ids,
                        k_tok=k,
                        step_idx=nfe - 1,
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
                        boundary_pos_override=b_local,
                        hazard_eta_max=hazard_eta_max,
                        hazard_kl_budget=hazard_kl_budget,
                        generator=position_rng,
                    )
                    sel_i = s2["selected_idx"]
                    if s2["tilde_probs_sel"] is not None:
                        new_tok = (
                            torch.multinomial(s2["tilde_probs_sel"], num_samples=1).squeeze(-1)
                            if temperature > 0.0
                            else torch.argmax(s2["tilde_probs_sel"], dim=-1)
                        )
                        tokens[i, sel_i] = new_tok
                        chosen_sample[i, sel_i] = s2["tilde_probs_sel"].gather(-1, new_tok.unsqueeze(-1)).squeeze(-1)
                        raw_prob[i, sel_i] = raw_probs_full[i, sel_i].gather(-1, new_tok.unsqueeze(-1)).squeeze(-1)
                    sel_rows.append(sel_i)
                    if acceptance_tracker is not None:
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=sel_i,
                            det_idx=det_selected[i],
                        )
                    if stage2_telemetry is not None:
                        stage2_telemetry.record(
                            step_idx=nfe - 1,
                            rac_res=s2["rac_res"],
                            selected_idx=sel_i,
                            x0_row=tokens[i],
                            gen_tokens_row=block[i],
                            gen_mask_row=masked[i],
                            stop_token_ids=stop_token_ids,
                            boundary_pos=b_local,
                            sample_c_row=s2["sample_c"],
                            hazard_info=s2["hazard_res"],
                            wall_ms=s2["wall_ms"],
                        )
                selected = torch.stack(sel_rows)
            elif alg_temp > 0 and preserve_stop_commitments and alg not in ("strict_tpp", "egi") and not use_egi_init:
                stops = torch.isin(tokens, stop_ids)
                selected = torch.stack([
                    select_nonstop_positions(scores[i], masked[i], stops[i], k, alg_temp, position_rng)[0]
                    for i in range(bsz)
                ])
                if acceptance_tracker is not None:
                    for i in range(bsz):
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=selected[i],
                            det_idx=det_selected[i],
                            eligible_row=masked[i] & ~stops[i],
                        )
            elif (sas_commit or sn_coe_mode != "none") and not use_egi_init:
                committed_nonstop_blk = (~masked) & ~torch.isin(block, stop_ids) if sas_commit else None
                prior_nonstop = (
                    (~torch.isin(x[:, prompt_len:start], stop_ids) & (x[:, prompt_len:start] != mask_token_id)).sum(dim=1)
                    if (sas_commit and offset > 0)
                    else None
                )
                sel_rows = []
                for i in range(bsz):
                    if sas_commit and committed_nonstop_blk is not None:
                        prior_c = int(prior_nonstop[i].item()) if prior_nonstop is not None else 0
                        elig_i, _ = compute_sas_commit_eligibility(
                            masked[i],
                            tokens[i],
                            committed_nonstop_blk[i],
                            stop_token_ids,
                            step_idx=step,
                            total_steps=steps_per_block,
                            sas_early_frac=sas_early_frac,
                            sas_min_content_tokens=sas_min_content_tokens,
                            prior_nonstop_count=prior_c,
                        )
                    else:
                        elig_i = masked[i]
                    k_eff = min(k, int(masked[i].sum().item()))
                    sel_i, _, fb_slots = select_decoupled_positions(
                        scores[i],
                        masked[i],
                        k_eff,
                        eligible_row=elig_i,
                        sn_coe_mode=sn_coe_mode,
                        sn_coe_target_disp=sn_coe_target_disp,
                        sn_coe_z_temp=sn_coe_z_temp,
                        alg_temp=alg_temp,
                        generator=position_rng,
                    )
                    sel_rows.append(sel_i)
                    if sas_commit and k_eff > 0:
                        sas_total_steps += 1
                        sas_total_slots += k_eff
                        if fb_slots > 0:
                            sas_fallback_steps += 1
                            sas_fallback_slots += fb_slots
                    if acceptance_tracker is not None:
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=sel_i,
                            det_idx=det_selected[i],
                            eligible_row=elig_i,
                        )
                selected = torch.stack(sel_rows)
            elif alg_temp > 0 and not use_egi_init:
                sel_rows = []
                for i in range(bsz):
                    n_m = int(masked[i].sum().item())
                    if k >= n_m:
                        sel_i = torch.where(masked[i])[0]
                    else:
                        m_vals = scores[i][masked[i]].float()
                        m_idx = torch.where(masked[i])[0]
                        probs_pos = F.softmax(m_vals / alg_temp, dim=-1).clamp_min(1e-12)
                        probs_pos = probs_pos / probs_pos.sum()
                        picked = torch.multinomial(probs_pos, num_samples=k, replacement=False, generator=position_rng)
                        sel_i = m_idx[picked]
                    sel_rows.append(sel_i)
                    if acceptance_tracker is not None:
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=sel_i,
                            det_idx=det_selected[i],
                        )
                selected = torch.stack(sel_rows)
            else:
                selected = det_selected
                if acceptance_tracker is not None:
                    for i in range(bsz):
                        acceptance_tracker.update(
                            step_idx=nfe - 1,
                            mask_row=masked[i],
                            sample_probs_chosen_row=chosen_sample[i],
                            x0_row=tokens[i],
                            selected_idx=selected[i],
                            det_idx=det_selected[i],
                        )
            if stage2_telemetry is not None and not ((rac_enable or alg == "tlc") and not use_egi_init):
                for i in range(bsz):
                    b_global = compute_boundary_pos(
                        x[i, prompt_len:end],
                        x[i, prompt_len:end] == mask_token_id,
                        stop_token_ids,
                    )
                    b_local = max(0, min(block_length, b_global - offset))
                    sig_i = compute_stop_content_signals(sample_probs_full[i], stop_token_ids, return_content_probs=False)
                    stage2_telemetry.record(
                        step_idx=nfe - 1,
                        rac_res=None,
                        selected_idx=selected[i],
                        x0_row=tokens[i],
                        gen_tokens_row=block[i],
                        gen_mask_row=masked[i],
                        stop_token_ids=stop_token_ids,
                        boundary_pos=b_local,
                        sample_c_row=sig_i["c"],
                    )
            block.scatter_(1, selected, tokens.gather(1, selected))
            positions = selected + offset
            unmask_steps.scatter_(1, positions, nfe)
            unmask_probs.scatter_(1, positions, raw_prob.gather(1, selected))

    gen_ids = x[:, prompt_len:].cpu()
    stop_mask = torch.isin(gen_ids, stop_ids.cpu())
    lengths = torch.where(stop_mask.any(1), stop_mask.long().argmax(1), max_new_tokens)
    texts = [tokenizer.decode(row[:n].tolist(), skip_special_tokens=True) for row, n in zip(gen_ids, lengths)]
    out_dict = {
        "texts": texts,
        "gen_ids": gen_ids,
        "stop_lengths": lengths.cpu(),
        "unmask_steps": unmask_steps.cpu(),
        "unmask_probs": unmask_probs.cpu(),
        "step_mask_entropy": torch.stack(mask_entropy, dim=1),
        "nfe": nfe,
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
