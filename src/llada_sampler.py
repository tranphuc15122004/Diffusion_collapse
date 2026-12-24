"""White-box reverse diffusion sampler for LLaDA-8B matching DreamTrajectoryLogger outputs."""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.distributions as dists
import torch.nn.functional as F

from src.data_utils import decode_ids_clipped_at_stop
from src.metrics.trajectory import safe_decode_ids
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
from src.ws5_samplers import (
    TAPSEmbeddingPerturber,
    apply_eoser_confidence_scaling,
    apply_pos0_stop_veto,
    compute_sas_commit_eligibility,
    get_ass_transfer_counts,
    select_decoupled_positions,
)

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


def compute_rank_distribution_probs(
    logits_f: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    rank_temperature: float | None = None,
    rank_apply_top_p: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float32 (sample_probs, rank_probs), decoupling rank temperature and top-p truncation."""
    raw_probs: torch.Tensor | None = None
    if temperature > 0.0:
        scaled_s = logits_f / float(temperature)
        if top_p is not None and top_p < 1.0:
            scaled_s = _top_p_logits(scaled_s, top_p)
        sample_probs = F.softmax(scaled_s, dim=-1)
    else:
        raw_probs = F.softmax(logits_f, dim=-1)
        sample_probs = raw_probs

    eff_rank_temp = float(temperature) if rank_temperature is None else float(rank_temperature)
    if (rank_temperature is None or float(rank_temperature) == float(temperature)) and rank_apply_top_p:
        rank_probs = sample_probs
    elif eff_rank_temp > 0.0:
        scaled_r = logits_f / eff_rank_temp
        if rank_apply_top_p and top_p is not None and top_p < 1.0:
            scaled_r = _top_p_logits(scaled_r, top_p)
        rank_probs = F.softmax(scaled_r, dim=-1)
    else:
        if raw_probs is None:
            raw_probs = F.softmax(logits_f, dim=-1)
        rank_probs = raw_probs
    return sample_probs, rank_probs


def _solver_phase(step_idx: int, total_steps: int | None) -> str:
    if total_steps is not None and int(total_steps) > 0:
        frac = float(step_idx) / float(max(1, int(total_steps)))
        if frac < (1.0 / 3.0):
            return "early"
        if frac < (2.0 / 3.0):
            return "mid"
        return "late"
    if step_idx < 10:
        return "early"
    if step_idx < 21:
        return "mid"
    return "late"


class CandidateAcceptanceTracker:
    """Lightweight 0-extra-NFE tracker for empirical commitment acceptance a_hat(B) and decomposed local d_t."""

    def __init__(self, stop_token_ids: Sequence[int], total_steps: int | None = None) -> None:
        self.stop_ids = tuple(int(s) for s in stop_token_ids)
        self.total_steps = int(total_steps) if total_steps is not None else None
        self.buckets: dict[tuple[int, int, int, int], list[int]] = {}
        self.displacement_sum: float = 0.0
        self.displacement_content_sum: float = 0.0
        self.displacement_stop_sum: float = 0.0
        self.displacement_count: int = 0
        self.content_cond_disp_sum: float = 0.0
        self.content_cond_disp_count: int = 0
        self.sel_stop_share_sum: float = 0.0
        self.det_stop_share_sum: float = 0.0
        self.phase_stats: dict[str, dict[str, float]] = {
            ph: {
                "dt_total_sum": 0.0,
                "dt_content_sum": 0.0,
                "dt_stop_sum": 0.0,
                "sel_stop_share_sum": 0.0,
                "det_stop_share_sum": 0.0,
                "count": 0.0,
            }
            for ph in ("early", "mid", "late")
        }

    def update(
        self,
        *,
        step_idx: int,
        mask_row: torch.Tensor,
        sample_probs_chosen_row: torch.Tensor,
        x0_row: torch.Tensor,
        selected_idx: torch.Tensor,
        det_idx: torch.Tensor,
        eligible_row: torch.Tensor | None = None,
        total_steps: int | None = None,
    ) -> None:
        masked_pos = torch.where(mask_row)[0]
        if masked_pos.numel() == 0:
            return
        elig = mask_row if eligible_row is None else eligible_row
        sel_set = set(int(i) for i in selected_idx.detach().cpu().tolist())
        det_set = set(int(i) for i in det_idx.detach().cpu().tolist())
        stop_set = set(self.stop_ids)
        x0_all_cpu = x0_row.detach().cpu().tolist()
        k_tok = len(sel_set)
        if k_tok > 0 and masked_pos.numel() > k_tok and len(det_set) == k_tok:
            m_swapped = k_tok - len(sel_set & det_set)
            swapped_out = det_set - sel_set
            swapped_in = sel_set - det_set
            out_stop = sum(1 for p in swapped_out if int(x0_all_cpu[p]) in stop_set)
            in_stop = sum(1 for p in swapped_in if int(x0_all_cpu[p]) in stop_set)
            pure_stop_swaps = min(out_stop, in_stop)
            content_swaps = m_swapped - pure_stop_swaps

            dt_tot = m_swapped / float(k_tok)
            dt_cont = content_swaps / float(k_tok)
            dt_stop = pure_stop_swaps / float(k_tok)
            sel_stop_sh = sum(1 for p in sel_set if int(x0_all_cpu[p]) in stop_set) / float(k_tok)
            det_stop_sh = sum(1 for p in det_set if int(x0_all_cpu[p]) in stop_set) / float(k_tok)

            self.displacement_sum += dt_tot
            self.displacement_content_sum += dt_cont
            self.displacement_stop_sum += dt_stop
            self.sel_stop_share_sum += sel_stop_sh
            self.det_stop_share_sum += det_stop_sh
            self.displacement_count += 1

            det_content = {p for p in det_set if int(x0_all_cpu[p]) not in stop_set}
            sel_content = {p for p in sel_set if int(x0_all_cpu[p]) not in stop_set}
            if det_content:
                self.content_cond_disp_sum += 1.0 - (len(sel_content & det_content) / float(len(det_content)))
                self.content_cond_disp_count += 1

            ph = _solver_phase(int(step_idx), total_steps if total_steps is not None else self.total_steps)
            ps = self.phase_stats[ph]
            ps["dt_total_sum"] += dt_tot
            ps["dt_content_sum"] += dt_cont
            ps["dt_stop_sum"] += dt_stop
            ps["sel_stop_share_sum"] += sel_stop_sh
            ps["det_stop_share_sum"] += det_stop_sh
            ps["count"] += 1.0

        pos_list = masked_pos.detach().cpu().tolist()
        probs_cpu = sample_probs_chosen_row[masked_pos].detach().float().cpu().tolist()
        elig_cpu = elig[masked_pos].detach().bool().cpu().tolist()

        for pos, p_val, is_el in zip(pos_list, probs_cpu, elig_cpu):
            p_bin = min(9, max(0, int(float(p_val) * 10.0)))
            is_stop = 1 if int(x0_all_cpu[pos]) in stop_set else 0
            key = (int(step_idx), p_bin, is_stop, 1 if is_el else 0)
            rec = self.buckets.get(key)
            if rec is None:
                rec = [0, 0, 0]
                self.buckets[key] = rec
            rec[0] += 1
            if pos in sel_set:
                rec[1] += 1
            if pos in det_set:
                rec[2] += 1

    def summary(self) -> dict[str, Any]:
        bins = [
            {
                "step": st,
                "prob_bin": pb,
                "is_stop": bool(is_s),
                "is_eligible": bool(is_e),
                "n_sampled": vals[0],
                "n_selected": vals[1],
                "n_selected_by_det": vals[2],
            }
            for (st, pb, is_s, is_e), vals in sorted(self.buckets.items())
        ]
        n = self.displacement_count
        by_phase: dict[str, dict[str, Any]] = {}
        for ph, ps in self.phase_stats.items():
            cnt = int(ps["count"])
            by_phase[ph] = {
                "n_steps": cnt,
                "dt_total": float(ps["dt_total_sum"] / cnt) if cnt > 0 else 0.0,
                "dt_content": float(ps["dt_content_sum"] / cnt) if cnt > 0 else 0.0,
                "dt_stop": float(ps["dt_stop_sum"] / cnt) if cnt > 0 else 0.0,
                "sel_stop_budget_share": float(ps["sel_stop_share_sum"] / cnt) if cnt > 0 else 0.0,
                "det_stop_budget_share": float(ps["det_stop_share_sum"] / cnt) if cnt > 0 else 0.0,
            }
        return {
            "local_displacement_dt": float(self.displacement_sum / n) if n > 0 else 0.0,
            "local_displacement_dt_content": float(self.displacement_content_sum / n) if n > 0 else 0.0,
            "local_displacement_dt_stop": float(self.displacement_stop_sum / n) if n > 0 else 0.0,
            "content_cond_displacement_dt": (
                float(self.content_cond_disp_sum / self.content_cond_disp_count)
                if self.content_cond_disp_count > 0
                else 0.0
            ),
            "n_content_cond_steps": int(self.content_cond_disp_count),
            "sel_stop_budget_share": float(self.sel_stop_share_sum / n) if n > 0 else 0.0,
            "det_stop_budget_share": float(self.det_stop_share_sum / n) if n > 0 else 0.0,
            "n_displacement_steps": int(n),
            "by_phase": by_phase,
            "bins": bins,
        }


def sample_candidates_and_rank_stats(
    logits_3d: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    rank_temperature: float | None = None,
    rank_apply_top_p: bool = True,
    rank_chunk_size: int | None = None,
    keep_full_probs: bool = True,
) -> dict[str, torch.Tensor]:
    """Sample candidate tokens and compute raw, sampling, and ranking statistics."""
    logits_f = logits_3d.float()
    def distributions(rows):
        return compute_rank_distribution_probs(
            rows, temperature=temperature, top_p=top_p,
            rank_temperature=rank_temperature, rank_apply_top_p=rank_apply_top_p,
        )
    if rank_chunk_size is None:
        sample_probs, rank_probs = distributions(logits_f)
    else:
        # Bound temporary sort storage. Keep a single full-batch Categorical
        # draw below, preserving the RNG stream and the full vocabulary.
        if rank_chunk_size < 1:
            raise ValueError("rank_chunk_size must be positive")
        alias_rank = (rank_temperature is None or float(rank_temperature) == float(temperature)) and rank_apply_top_p
        sample_probs = torch.empty_like(logits_f)
        rank_probs = sample_probs if alias_rank else torch.empty_like(logits_f)
        for start in range(0, len(logits_f), rank_chunk_size):
            chunk = slice(start, start + rank_chunk_size)
            s_c, r_c = distributions(logits_f[chunk])
            sample_probs[chunk] = s_c
            if not alias_rank:
                rank_probs[chunk] = r_c
    if temperature > 0.0:
        x0 = dists.Categorical(probs=sample_probs).sample()
    else:
        x0 = torch.argmax(sample_probs, dim=-1)

    raw_probs = F.softmax(logits_f, dim=-1)
    chosen_raw_probs = torch.gather(raw_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    chosen_sample_probs = torch.gather(sample_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    chosen_rank_probs = torch.gather(rank_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
    max_prob = rank_probs.max(dim=-1).values
    top2_probs, _ = torch.topk(rank_probs, k=min(2, rank_probs.shape[-1]), dim=-1)
    margin = top2_probs[..., 0] - top2_probs[..., 1] if top2_probs.shape[-1] > 1 else top2_probs[..., 0]

    neg_entropy = torch.special.xlogy(rank_probs, rank_probs).sum(dim=-1)
    tok_entropy_bits = -(torch.special.xlogy(sample_probs, sample_probs) / math.log(2.0)).sum(dim=-1)
    out: dict[str, torch.Tensor] = {
        "x0": x0,
        "chosen_raw_probs": chosen_raw_probs,
        "chosen_sample_probs": chosen_sample_probs,
        "chosen_rank_probs": chosen_rank_probs,
        "max_prob": max_prob,
        "margin": margin,
        "neg_entropy": neg_entropy,
        "tok_entropy_bits": tok_entropy_bits,
    }
    if keep_full_probs:
        out["raw_probs"] = raw_probs
        out["sample_probs"] = sample_probs
        out["rank_probs"] = rank_probs
    return out


def _sample_block_predictions(
    logits_3d: torch.Tensor,
    temperature: float,
    top_p: float,
    *,
    rank_temperature: float | None = None,
    rank_apply_top_p: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample candidate tokens and compute float32 raw/ranking probs, max_prob, margin, and entropy."""
    st = sample_candidates_and_rank_stats(
        logits_3d,
        temperature=temperature,
        top_p=top_p,
        rank_temperature=rank_temperature,
        rank_apply_top_p=rank_apply_top_p,
    )
    return (
        st["x0"],
        st["chosen_raw_probs"],
        st["chosen_rank_probs"],
        st["max_prob"],
        st["margin"],
        st["neg_entropy"],
        st["tok_entropy_bits"],
    )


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
    rank_chunk_size: int | None = None,
) -> dict[str, Any]:
    """Run LLaDA discrete diffusion sampling with online white-box trajectory logging.

    Supports global regimes ('origin', 'entropy', 'maskgit_plus'/'low_confidence',
    'topk_margin', 'tpp', 'strict_tpp', 'egi', 'explicit_ltr') and semi-autoregressive block decoding
    ('semi_ar_b32') at strict iso-NFE (`total forwards == steps`, or dynamic steps under ASS).
    """
    if sum(bool(x) for x in (rcd_enable, rcd_v2_enable, rac_enable, pcd_enable)) > 1:
        raise ValueError("rcd_enable, rcd_v2_enable, rac_enable, and pcd_enable are mutually exclusive")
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
    acceptance_tracker = CandidateAcceptanceTracker(stop_ids_tuple, total_steps=eff_steps) if log_candidate_acceptance else None
    stage2_telemetry = (
        Stage2StepTelemetryAccumulator(total_steps=eff_steps)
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
    stop_tensor_dev = x.new_tensor(stop_ids_tuple) if stop_ids_tuple else x.new_empty((0,), dtype=torch.long)
    sas_fallback_steps = 0
    sas_total_steps = 0
    sas_fallback_slots = 0
    sas_total_slots = 0
    eos_suppress_steps = int(math.floor(float(eos_suppress_frac) * eff_steps)) if eos_suppress_frac > 0.0 else 0
    taps_seed = (seed + 7919) if noise_seed is None else int(noise_seed)
    hnr_rng = torch.Generator(device=x.device).manual_seed(int(seed) + 104729) if hnr_enable else None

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
                del outputs
                if (rcd_enable or rcd_v2_enable or pcd_enable or exclude_mask_logit) and 0 <= int(mask_token_id) < gen_logits.shape[-1]:
                    gen_logits[:, :, int(mask_token_id)] = -torch.inf
                if global_step <= eos_suppress_steps and stop_ids_tuple:
                    vocab_n = gen_logits.shape[-1]
                    for sid in stop_ids_tuple:
                        if 0 <= sid < vocab_n:
                            gen_logits[:, :, sid] = -1e4
                if forbid_stop_at_pos0 and stop_ids_tuple:
                    gen_logits = apply_pos0_stop_veto(gen_logits, mask_index_full[:, prompt_len:], stop_ids_tuple)
                need_full_probs = bool(
                    rcd_enable
                    or rcd_v2_enable
                    or pcd_enable
                    or rac_enable
                    or hnr_enable
                    or remasking == "tlc"
                    or float(hazard_eta_max) > 0.0
                )
                eff_rank_chunk = rank_chunk_size if rank_chunk_size is not None else (1 if (bsz > 1 and max_new_tokens >= 64) else None)
                cand_stats = sample_candidates_and_rank_stats(
                    gen_logits,
                    temperature=temperature,
                    top_p=top_p,
                    rank_temperature=rank_temperature,
                    rank_apply_top_p=rank_apply_top_p,
                    rank_chunk_size=eff_rank_chunk,
                    keep_full_probs=need_full_probs,
                )
                vocab_size_gen = int(gen_logits.shape[-1])
                del gen_logits
                if hnr_enable and b_idx == 0:
                    cand_stats = apply_hnr_head_repulsion(
                        cand_stats,
                        x[:, prompt_len:],
                        mask_index_full[:, prompt_len:],
                        mask_token_id=int(mask_token_id),
                        gamma=float(hnr_gamma),
                        temp=float(hnr_temp),
                        predict=bool(hnr_predict),
                        per_step=max(1, int(num_transfer[0, local_step].item())),
                        generator=hnr_rng,
                    )
                x0_gen = cand_stats["x0"]
                chosen_raw_gen = cand_stats["chosen_raw_probs"]
                chosen_sample_gen = cand_stats["chosen_sample_probs"]
                chosen_rank_gen = cand_stats["chosen_rank_probs"]
                max_prob_gen = cand_stats["max_prob"]
                margin_gen = cand_stats["margin"]
                neg_ent_gen = cand_stats["neg_entropy"]
                tok_ent_gen = cand_stats["tok_entropy_bits"]

                # Record Shannon entropy over ALL currently masked generated positions (matching DreamTrajectoryLogger)
                gen_mask_f = mask_index_full[:, prompt_len:].float()
                mean_ent = (tok_ent_gen * gen_mask_f).sum(dim=-1) / gen_mask_f.sum(dim=-1).clamp_min(1.0)
                step_mask_entropy_list.append(mean_ent.detach().cpu())

                loc_s = b_idx * blk_len
                loc_e = loc_s + blk_len
                block_chosen_raw = chosen_raw_gen[:, loc_s:loc_e]
                block_chosen_sample = chosen_sample_gen[:, loc_s:loc_e]
                block_chosen_rank = chosen_rank_gen[:, loc_s:loc_e]
                block_x0 = x0_gen[:, loc_s:loc_e]

                score_space: str | None = "prob"
                if remasking == "origin":
                    conf_block = torch.rand((bsz, blk_len), device=model.device, dtype=torch.float32)
                    score_space = None
                elif remasking == "maskgit_plus":
                    conf_block = block_chosen_rank
                elif remasking in ("tpp", "strict_tpp", "tlc"):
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

                if score_space is not None and float(eoser_min_gamma) < 1.0 and remasking != "strict_tpp":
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
                use_sn_coe = (
                    sn_coe_mode != "none"
                    and remasking not in ("origin", "explicit_ltr")
                    and not (remasking == "egi" and global_step == 1)
                )
                is_stochastic = (cur_alg_temp > 0.0 or use_sn_coe) and remasking not in ("origin", "explicit_ltr")
                if remasking == "egi" and global_step == 1:
                    is_stochastic = False
                stop_candidates = (
                    torch.isin(block_x0, stop_tensor_dev)
                    if is_stochastic and preserve_stop_commitments and remasking != "strict_tpp" and position_rng is not None else None
                )

                sel_ent_row = torch.zeros((bsz,), dtype=torch.float32)
                conf_block_masked = conf_block.masked_fill(~block_mask, float("-inf"))
                transfer_block = torch.zeros_like(block_mask, dtype=torch.bool)
                cur_block_tokens = x[:, b_start:b_end]
                committed_nonstop_block = (~block_mask) & ~torch.isin(cur_block_tokens, stop_tensor_dev) if sas_commit else None
                prior_nonstop_rows = (
                    (~torch.isin(x[:, prompt_len:b_start], stop_tensor_dev) & (x[:, prompt_len:b_start] != mask_token_id)).sum(dim=1)
                    if (sas_commit and b_idx > 0)
                    else None
                )
                raw_probs_gen = cand_stats.get("raw_probs")
                sample_probs_gen = cand_stats.get("sample_probs")
                block_x0_eff = block_x0.clone() if float(hazard_eta_max) > 0.0 else block_x0
                if rcd_enable:
                    if active_role_table is None:
                        active_role_table = build_role_lookup_table(
                            tokenizer,
                            vocab_size_gen,
                            stop_ids_tuple,
                            mask_token_id=mask_token_id,
                            device=x.device,
                        )
                    if rcd_telemetry is None:
                        rcd_telemetry = RCDTelemetryTracker(eff_steps, active_role_table)
                    k_batch = [
                        min(int(num_transfer[r, local_step].item()), int(block_mask[r].sum().item()))
                        for r in range(bsz)
                    ]
                    b_over_vec = None
                    if blk_len < max_new_tokens:
                        b_over_list = []
                        for r in range(bsz):
                            b_glob = compute_boundary_pos(
                                x[r, prompt_len:b_end],
                                x[r, prompt_len:b_end] == mask_token_id,
                                stop_ids_tuple,
                            )
                            b_over_list.append(max(0, min(blk_len, b_glob - loc_s)))
                        b_over_vec = b_over_list
                    step0 = global_step - 1
                    eff_rcd_eta = float(rcd_eta) if step0 >= int(rcd_floor_start_step) else 0.0
                    eff_rcd_floor_mode = str(rcd_floor_mode) if eff_rcd_eta > 0.0 else "none"
                    rcd_out = select_rcd_positions_batch(
                        max_prob=conf_block,
                        sample_probs=sample_probs_gen[:, loc_s:loc_e],
                        gen_tokens=cur_block_tokens,
                        gen_mask=block_mask,
                        role_table=active_role_table,
                        k_per_row=k_batch,
                        tau=float(rcd_tau),
                        lam=float(rcd_lam),
                        eta=eff_rcd_eta,
                        floor_mode=eff_rcd_floor_mode,
                        neighbor_bit=bool(rcd_neighbor_bit),
                        leftmost_only=bool(rcd_leftmost_only),
                        boundary_pos_override=b_over_vec,
                        generator=position_rng,
                    )
                    transfer_block = rcd_out["selected_mask"]
                    if acceptance_tracker is not None:
                        for r in range(bsz):
                            k_tok = k_batch[r]
                            if k_tok <= 0:
                                continue
                            det_idx = torch.topk(conf_block_masked[r], k=k_tok).indices
                            acceptance_tracker.update(
                                step_idx=global_step - 1,
                                mask_row=block_mask[r],
                                sample_probs_chosen_row=block_chosen_sample[r],
                                x0_row=block_x0_eff[r],
                                selected_idx=rcd_out["selected_idx"][r],
                                det_idx=det_idx,
                            )
                    rcd_telemetry.record_batch(
                        step_idx=global_step - 1,
                        rcd_out=rcd_out,
                        x0=block_x0_eff,
                        gen_tokens=cur_block_tokens,
                        gen_mask=block_mask,
                        block_index=b_idx if blk_len < max_new_tokens else None,
                    )
                elif rcd_v2_enable:
                    if active_role_table is None:
                        active_role_table = build_role_lookup_table(
                            tokenizer,
                            vocab_size_gen,
                            stop_ids_tuple,
                            mask_token_id=mask_token_id,
                            device=x.device,
                        )
                    if rcd_v2_telemetry is None:
                        rcd_v2_telemetry = RCDv2TelemetryTracker(eff_steps, active_role_table, config=rcd_v2_cfg)
                    k_batch = [
                        min(int(num_transfer[r, local_step].item()), int(block_mask[r].sum().item()))
                        for r in range(bsz)
                    ]
                    b_over_vec = None
                    if blk_len < max_new_tokens:
                        b_over_list = []
                        for r in range(bsz):
                            b_glob = compute_boundary_pos(
                                x[r, prompt_len:b_end],
                                x[r, prompt_len:b_end] == mask_token_id,
                                stop_ids_tuple,
                            )
                            b_over_list.append(max(0, min(blk_len, b_glob - loc_s)))
                        b_over_vec = b_over_list
                    rcd_v2_out = select_rcd_v2_positions_batch(
                        max_prob=conf_block,
                        sample_probs=sample_probs_gen[:, loc_s:loc_e],
                        gen_tokens=cur_block_tokens,
                        gen_mask=block_mask,
                        role_table=active_role_table,
                        k_per_row=k_batch,
                        step_idx=global_step - 1,
                        total_steps=eff_steps,
                        used_intervention=rcd_v2_used,
                        config=rcd_v2_cfg,
                        boundary_pos_override=b_over_vec,
                        generator=position_rng,
                    )
                    rcd_v2_used = rcd_v2_out["used_intervention_next"]
                    transfer_block = rcd_v2_out["selected_mask"]
                    if acceptance_tracker is not None:
                        for r in range(bsz):
                            k_tok = k_batch[r]
                            if k_tok <= 0:
                                continue
                            det_idx = torch.topk(conf_block_masked[r], k=k_tok).indices
                            acceptance_tracker.update(
                                step_idx=global_step - 1,
                                mask_row=block_mask[r],
                                sample_probs_chosen_row=block_chosen_sample[r],
                                x0_row=block_x0_eff[r],
                                selected_idx=rcd_v2_out["selected_idx"][r],
                                det_idx=det_idx,
                            )
                    rcd_v2_telemetry.record_batch(
                        step_idx=global_step - 1,
                        rcd_v2_out=rcd_v2_out,
                        x0=block_x0_eff,
                        gen_tokens=cur_block_tokens,
                        gen_mask=block_mask,
                        block_index=b_idx if blk_len < max_new_tokens else None,
                    )
                elif pcd_enable:
                    if active_role_table is None:
                        active_role_table = build_role_lookup_table(
                            tokenizer,
                            vocab_size_gen,
                            stop_ids_tuple,
                            mask_token_id=mask_token_id,
                            device=x.device,
                        )
                    if pcd_telemetry is None:
                        pcd_telemetry = PCDTelemetryTracker(eff_steps, active_role_table, config=pcd_cfg)
                    k_batch = [
                        min(int(num_transfer[r, local_step].item()), int(block_mask[r].sum().item()))
                        for r in range(bsz)
                    ]
                    b_over_vec = None
                    if blk_len < max_new_tokens:
                        b_over_list = []
                        for r in range(bsz):
                            b_glob = compute_boundary_pos(
                                x[r, prompt_len:b_end],
                                x[r, prompt_len:b_end] == mask_token_id,
                                stop_ids_tuple,
                            )
                            b_over_list.append(max(0, min(blk_len, b_glob - loc_s)))
                        b_over_vec = b_over_list
                    pcd_out = select_pcd_positions_batch(
                        max_prob=conf_block,
                        sample_probs=sample_probs_gen[:, loc_s:loc_e],
                        gen_tokens=cur_block_tokens,
                        gen_mask=block_mask,
                        role_table=active_role_table,
                        k_per_row=k_batch,
                        step_idx=global_step - 1,
                        total_steps=eff_steps,
                        history_buffer=pcd_history,
                        block_index=b_idx if blk_len < max_new_tokens else 0,
                        exposure_scope="block_prefix_canvas" if blk_len < max_new_tokens else "full_canvas",
                        config=pcd_cfg,
                        boundary_pos_override=b_over_vec,
                        generator=position_rng,
                        shuffle_seed_base=int(seed),
                    )
                    transfer_block = pcd_out["selected_mask"]
                    if acceptance_tracker is not None:
                        for r in range(bsz):
                            k_tok = k_batch[r]
                            if k_tok <= 0:
                                continue
                            det_idx = torch.topk(conf_block_masked[r], k=k_tok).indices
                            acceptance_tracker.update(
                                step_idx=global_step - 1,
                                mask_row=block_mask[r],
                                sample_probs_chosen_row=block_chosen_sample[r],
                                x0_row=block_x0_eff[r],
                                selected_idx=pcd_out["selected_idx"][r],
                                det_idx=det_idx,
                            )
                    pcd_telemetry.record_batch(
                        step_idx=global_step - 1,
                        pcd_out=pcd_out,
                        x0=block_x0_eff,
                        gen_tokens=cur_block_tokens,
                        gen_mask=block_mask,
                        block_index=b_idx if blk_len < max_new_tokens else None,
                    )
                else:
                    for r in range(bsz):
                        n_masked_r = int(block_mask[r].sum().item())
                        k_tok = min(int(num_transfer[r, local_step].item()), n_masked_r)
                        det_idx = torch.topk(conf_block_masked[r], k=k_tok).indices if k_tok > 0 else torch.empty((0,), dtype=torch.long, device=x.device)
                        if rac_enable or remasking == "tlc":
                            if k_tok > 0:
                                b_pos_override = None
                                if blk_len < max_new_tokens:
                                    b_global = compute_boundary_pos(
                                        x[r, prompt_len:b_end],
                                        x[r, prompt_len:b_end] == mask_token_id,
                                        stop_ids_tuple,
                                    )
                                    b_pos_override = max(0, min(blk_len, b_global - loc_s))
                                s2 = select_stage2_positions(
                                    max_prob_row=conf_block[r],
                                    sample_probs_row=sample_probs_gen[r, loc_s:loc_e],
                                    gen_tokens_row=cur_block_tokens[r],
                                    gen_mask_row=block_mask[r],
                                    stop_token_ids=stop_ids_tuple,
                                    k_tok=k_tok,
                                    step_idx=global_step - 1,
                                    total_steps=eff_steps,
                                    alg=remasking,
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
                                    boundary_pos_override=b_pos_override,
                                    hazard_eta_max=hazard_eta_max,
                                    hazard_kl_budget=hazard_kl_budget,
                                    generator=position_rng,
                                )
                                select_idx = s2["selected_idx"]
                                if s2["tilde_probs_sel"] is not None:
                                    new_tok = (
                                        torch.multinomial(s2["tilde_probs_sel"], num_samples=1).squeeze(-1)
                                        if temperature > 0.0
                                        else torch.argmax(s2["tilde_probs_sel"], dim=-1)
                                    )
                                    block_x0_eff[r, select_idx] = new_tok
                                    block_chosen_sample[r, select_idx] = s2["tilde_probs_sel"].gather(-1, new_tok.unsqueeze(-1)).squeeze(-1)
                                    block_chosen_raw[r, select_idx] = raw_probs_gen[r, loc_s:loc_e][select_idx].gather(-1, new_tok.unsqueeze(-1)).squeeze(-1)
                                transfer_block[r, select_idx] = True
                                if acceptance_tracker is not None:
                                    acceptance_tracker.update(
                                        step_idx=global_step - 1,
                                        mask_row=block_mask[r],
                                        sample_probs_chosen_row=block_chosen_sample[r],
                                        x0_row=block_x0_eff[r],
                                        selected_idx=select_idx,
                                        det_idx=det_idx,
                                    )
                                if stage2_telemetry is not None:
                                    stage2_telemetry.record(
                                        step_idx=global_step - 1,
                                        rac_res=s2["rac_res"],
                                        selected_idx=select_idx,
                                        x0_row=block_x0_eff[r],
                                        gen_tokens_row=cur_block_tokens[r],
                                        gen_mask_row=block_mask[r],
                                        stop_token_ids=stop_ids_tuple,
                                        boundary_pos=s2["boundary_pos"],
                                        sample_c_row=s2["sample_c"],
                                        hazard_info=s2["hazard_res"],
                                        wall_ms=s2["wall_ms"],
                                    )
                            continue
                        if stop_candidates is not None:
                            if k_tok:
                                selected, sel_ent_row[r] = select_nonstop_positions(
                                    conf_block[r], block_mask[r], stop_candidates[r], k_tok,
                                    cur_alg_temp, position_rng,
                                )
                                transfer_block[r, selected] = True
                                if acceptance_tracker is not None:
                                    acceptance_tracker.update(
                                        step_idx=global_step - 1,
                                        mask_row=block_mask[r],
                                        sample_probs_chosen_row=block_chosen_sample[r],
                                        x0_row=block_x0[r],
                                        selected_idx=selected,
                                        det_idx=det_idx,
                                        eligible_row=block_mask[r] & ~stop_candidates[r],
                                    )
                            continue
                        if sas_commit or use_sn_coe:
                            if sas_commit and committed_nonstop_block is not None:
                                prior_c = int(prior_nonstop_rows[r].item()) if prior_nonstop_rows is not None else 0
                                elig_r, _ = compute_sas_commit_eligibility(
                                    block_mask[r],
                                    block_x0[r],
                                    committed_nonstop_block[r],
                                    stop_ids_tuple,
                                    step_idx=global_step - 1,
                                    total_steps=eff_steps,
                                    sas_early_frac=sas_early_frac,
                                    sas_min_content_tokens=sas_min_content_tokens,
                                    prior_nonstop_count=prior_c,
                                )
                            else:
                                elig_r = block_mask[r]
                            if k_tok > 0:
                                select_idx, sel_ent_row[r], fb_slots = select_decoupled_positions(
                                    conf_block[r],
                                    block_mask[r],
                                    k_tok,
                                    eligible_row=elig_r,
                                    sn_coe_mode=sn_coe_mode if use_sn_coe else "none",
                                    sn_coe_target_disp=sn_coe_target_disp,
                                    sn_coe_z_temp=sn_coe_z_temp,
                                    alg_temp=cur_alg_temp if is_stochastic else 0.0,
                                    generator=position_rng,
                                )
                                transfer_block[r, select_idx] = True
                                if sas_commit:
                                    sas_total_steps += 1
                                    sas_total_slots += k_tok
                                    if fb_slots > 0:
                                        sas_fallback_steps += 1
                                        sas_fallback_slots += fb_slots
                                if acceptance_tracker is not None:
                                    acceptance_tracker.update(
                                        step_idx=global_step - 1,
                                        mask_row=block_mask[r],
                                        sample_probs_chosen_row=block_chosen_sample[r],
                                        x0_row=block_x0[r],
                                        selected_idx=select_idx,
                                        det_idx=det_idx,
                                        eligible_row=elig_r,
                                    )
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
                                if position_rng is not None:
                                    picked = torch.multinomial(probs_pos, num_samples=k_tok, replacement=False, generator=position_rng)
                                else:
                                    picked = torch.multinomial(probs_pos, num_samples=k_tok, replacement=False)
                                select_idx = masked_idx[picked]
                            else:
                                select_idx = det_idx
                            transfer_block[r, select_idx] = True
                            if acceptance_tracker is not None:
                                acceptance_tracker.update(
                                    step_idx=global_step - 1,
                                    mask_row=block_mask[r],
                                    sample_probs_chosen_row=block_chosen_sample[r],
                                    x0_row=block_x0[r],
                                    selected_idx=select_idx,
                                    det_idx=det_idx,
                                )
                            if stage2_telemetry is not None:
                                b_pos_r = compute_boundary_pos(cur_block_tokens[r], block_mask[r], stop_ids_tuple)
                                sig_r = compute_stop_content_signals(sample_probs_gen[r, loc_s:loc_e], stop_ids_tuple, return_content_probs=False)
                                stage2_telemetry.record(
                                    step_idx=global_step - 1,
                                    rac_res=None,
                                    selected_idx=select_idx,
                                    x0_row=block_x0[r],
                                    gen_tokens_row=cur_block_tokens[r],
                                    gen_mask_row=block_mask[r],
                                    stop_token_ids=stop_ids_tuple,
                                    boundary_pos=b_pos_r,
                                    sample_c_row=sig_r["c"],
                                )

                step_sel_entropy_list.append(sel_ent_row)
                if torch.any(transfer_block):
                    x[:, b_start:b_end][transfer_block] = block_x0_eff[transfer_block]
                    tb_cpu = transfer_block.detach().cpu()
                    unmask_steps[:, loc_s:loc_e][tb_cpu] = global_step
                    unmask_probs[:, loc_s:loc_e][tb_cpu] = block_chosen_raw.detach().cpu()[tb_cpu]

                del cand_stats, x0_gen, chosen_raw_gen, chosen_sample_gen, chosen_rank_gen, max_prob_gen, margin_gen, neg_ent_gen, tok_ent_gen, raw_probs_gen, sample_probs_gen

    gen_ids = x[:, prompt_len:].detach().cpu()
    if rcd_enable or rcd_v2_enable or pcd_enable or exclude_mask_logit:
        texts = [
            decode_ids_clipped_at_stop(tokenizer, row.tolist(), stop_ids_tuple, skip_special_tokens=True)
            for row in gen_ids
        ]
    else:
        texts = [safe_decode_ids(tokenizer, row.tolist(), skip_special_tokens=False) for row in gen_ids]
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
    out_dict = {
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
