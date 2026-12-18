"""RCD v2 (DEV 0.1) F0 matched-state replay, per-model x task Q_ctrl calibration, and F2 coupled forks.

Implements:
- Chronological prefix replay on Strict Det & PL15 (for Q_ctrl calibration) + separate
  CP15 + Risk18 (P) prefix tracking (for Theorem 4 first-activation TV bound), with
  per-trajectory max-once flags constructed strictly BEFORE stratified sampling.
- Compact replay state cache (.pt) carrying subtraction-free float64 LEX moments
  (c2, c3, c4, pair_sum, three_draw_sum) for offline zero-logit parameter sweeps.
- Strict per-model x task Q_ctrl recalibration against CP15 (P_0) with phase-level
  and exact-exposure (rexact) diagnostics and matching tolerance verification.
- First-eligible-history F2 coupled forks on CoverageQA DEV (no max-score substitution)
  plus deterministic P-vs-P negative control and unrounded group/equal-hit scoring.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize as scipy_minimize
import torch

from src.data_utils import decode_ids_clipped_at_stop, strip_generation_text
from src.llada_sampler import compute_rank_distribution_probs, get_num_transfer_tokens
from src.metrics.knowledge import match_coverageqa_group, match_coverageqa_group_strict_symbols
from src.metrics.stats import (
    bootstrap_ci,
    exact_hypergeometric_expected_groups,
    paired_non_inferiority_ci,
    paired_permutation_test,
)
from src.phase2f_replay import _fork_slot_seed, _role_name
from src.rcd_sampler import (
    RoleLookupTable,
    _build_qctrl_batches,
    _eval_qctrl_batches,
    _phase_name,
    calibrate_unconstrained_control,
    compute_rcd_exposure,
    compute_rcd_role_signals,
)
from src.rcd_v2_sampler import (
    RCD_V2_VERSION,
    RCDv2Config,
    _NEG_INF,
    _batch_full_subset_rexact_afull,
    compute_rcd_v2_lead_dp,
    compute_rcd_v2_signals,
    compute_score_from_signals,
    select_rcd_v2_positions_batch,
    solve_rcd_v2_dual_batch,
)

CALIB_REF_POLICIES: tuple[str, ...] = ("strict_det", "strict_pl15")
P_REF_POLICY: str = "cp15_risk18"


def compute_v2_step_budget(
    arch: str,
    n_mask: int,
    step_idx: int,
    total_steps: int,
    *,
    dream_ts: torch.Tensor | None = None,
    llada_sched: torch.Tensor | None = None,
) -> int:
    """Return exact scheduled unmask budget matching Dream/LLaDA production samplers."""
    n_m = max(0, int(n_mask))
    if n_m == 0:
        return 0
    s_i = int(step_idx)
    t_tot = max(1, int(total_steps))
    if arch == "dream":
        if s_i >= t_tot - 1:
            return n_m
        if dream_ts is None:
            raise ValueError("dream_ts is required for arch='dream'")
        raw = int(float(n_m) * (1.0 - float(dream_ts[s_i + 1] / dream_ts[s_i])))
        return max(0, min(n_m, raw))
    if llada_sched is None:
        raise ValueError("llada_sched is required for arch!='dream'")
    return max(0, min(n_m, int(llada_sched[s_i].item())))


def _make_empty_bucket_stats() -> dict[str, Any]:
    return {
        "n_row_steps": 0,
        "n_in_window_nonforced": 0,
        "n_eligible": 0,
        "n_active": 0,
        "n_uncertified": 0,
        "skip_reasons": defaultdict(int),
        "uncertified_records": [],
        "v_free_all_in_window": [],
        "v_free_eligible": [],
        "active_sums": defaultdict(float),
        "active_slack_sums": defaultdict(float),
        "active_dual_sums": defaultdict(float),
        "active_bind_counts": defaultdict(int),
        "max_dual_gap_active": 0.0,
        "max_primal_viol": 0.0,
        "overall_sums": defaultdict(float),
        "phases": {
            ph: {"n_steps": 0.0, "n_active": 0.0, "sums": defaultdict(float)}
            for ph in ("early", "mid", "late")
        },
        "trajectories": {},  # (ref_policy, prompt_id, draw_idx) -> traj dict
    }


def _summarize_v_free_dist(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0, "frac_ge_gamma": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "p50": round(float(np.percentile(arr, 50.0)), 6),
        "p90": round(float(np.percentile(arr, 90.0)), 6),
        "p95": round(float(np.percentile(arr, 95.0)), 6),
        "max": round(float(arr.max()), 6),
    }


class RCDv2ReplayAccumulator:
    """F0 replay accumulator tracking Det/PL15 (calibration) and CP15+Risk18 (Theorem 4) separately."""

    def __init__(
        self,
        role_table: RoleLookupTable,
        *,
        config: RCDv2Config | None = None,
        max_calib_states: int = 2000,
        store_state_cache: bool = True,
        seed: int = 101,
    ) -> None:
        self.role_table = role_table
        self.config = config if config is not None else RCDv2Config()
        self.max_calib_states = int(max_calib_states)
        self.store_state_cache = bool(store_state_cache)
        self.seed = int(seed)

        self._traj_used: dict[tuple[str, str, int], bool] = {}
        self._buckets: dict[str, dict[str, Any]] = {
            "det_pl15": _make_empty_bucket_stats(),
            "p_prefix": _make_empty_bucket_stats(),
        }
        self._calib_strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.state_cache: list[dict[str, Any]] = []

    def _get_traj(self, bucket_name: str, tkey: tuple[str, str, int]) -> dict[str, Any]:
        trajs = self._buckets[bucket_name]["trajectories"]
        if tkey not in trajs:
            trajs[tkey] = {
                "ref_policy": tkey[0],
                "prompt_id": tkey[1],
                "draw_idx": tkey[2],
                "ever_potential_in_window": False,
                "ever_activated": False,
                "first_act_step": None,
                "first_act_tv": 0.0,
                "max_v_free_in_window": 0.0,
                "n_active_steps": 0,
            }
        return trajs[tkey]

    @torch.no_grad()
    def _compute_step_v_free_uncond(
        self,
        *,
        max_prob_row: torch.Tensor,
        r_row: torch.Tensor,
        e_row: torch.Tensor,
        ell_row: torch.Tensor,
        a_row: torch.Tensor,
        score_row: torch.Tensor,
        k_eff: int,
    ) -> float:
        dp = compute_rcd_v2_lead_dp(
            m_rows=max_prob_row.unsqueeze(0).double(),
            r_rows=r_row.unsqueeze(0).double(),
            e_rows=e_row.unsqueeze(0).double(),
            ell_rows=ell_row.unsqueeze(0).double(),
            a_rows=a_row.unsqueeze(0).double(),
            score_rows=score_row.unsqueeze(0).double(),
            k_eff=k_eff,
            tau=float(self.config.tau),
            lam=float(self.config.lam),
            tau_ref=float(self.config.tau_ref),
        )
        w_g = float((dp["g_lead"].max() - dp["g_lead"].min()).item())
        mu_a = float((dp["pi"] * dp["a_lead"]).sum().item())
        if w_g <= 0.0 or mu_a <= 0.0:
            return 0.0
        mu_g = (dp["pi"] * dp["g_lead"]).sum(dim=-1, keepdim=True)
        v_free_t = torch.logsumexp(dp["log_pi"] + float(self.config.beta) * (dp["g_lead"] - mu_g), dim=-1) / float(self.config.beta)
        return float(v_free_t.clamp_min(0.0).item())

    @torch.no_grad()
    def record_step(
        self,
        *,
        logits_gen: torch.Tensor,
        gen_tokens: torch.Tensor,
        gen_mask: torch.Tensor,
        k_per_row: Sequence[int] | int,
        temperature: float = 0.6,
        top_p: float = 0.95,
        rank_temperature: float | None = 0.6,
        rank_apply_top_p: bool = False,
        ref_policy: str = "strict_det",
        prompt_id: str | Sequence[str] = "",
        draw_idx: int | Sequence[int] = 0,
        step_idx: int = 0,
        total_steps: int = 1,
        diag_generator: torch.Generator | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Record one denoising step chronologically, updating max-once trajectory state before sampling."""
        eff_rng = diag_generator if diag_generator is not None else generator
        bsz, gen_len, vocab_n = logits_gen.shape
        k_list = [int(k_per_row)] * bsz if isinstance(k_per_row, int) else [int(v) for v in k_per_row]
        pids = [str(prompt_id)] * bsz if isinstance(prompt_id, str) else [str(v) for v in prompt_id]
        draws = [int(draw_idx)] * bsz if isinstance(draw_idx, int) else [int(v) for v in draw_idx]
        if len(pids) != bsz or len(draws) != bsz or len(k_list) != bsz:
            raise ValueError("Mismatched batch length in record_step")

        logits_f = logits_gen.float().clone()
        if self.role_table.mask_token_id is not None and 0 <= int(self.role_table.mask_token_id) < vocab_n:
            logits_f[:, :, int(self.role_table.mask_token_id)] = -torch.inf

        sample_probs, rank_probs = compute_rank_distribution_probs(
            logits_f,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=rank_temperature,
            rank_apply_top_p=rank_apply_top_p,
        )
        max_prob = rank_probs.max(dim=-1).values

        used_prev_list = [self._traj_used.get((str(ref_policy), pids[r], draws[r]), False) for r in range(bsz)]
        used_prev_t = torch.tensor(used_prev_list, dtype=torch.bool, device=gen_tokens.device)

        v2_out = select_rcd_v2_positions_batch(
            max_prob=max_prob,
            sample_probs=sample_probs,
            gen_tokens=gen_tokens,
            gen_mask=gen_mask,
            role_table=self.role_table,
            k_per_row=k_list,
            step_idx=int(step_idx),
            total_steps=int(total_steps),
            used_intervention=used_prev_t,
            config=self.config,
            generator=eff_rng,
            return_distributions=True,
        )

        m = v2_out["metrics"]
        phase = _phase_name(int(step_idx), int(total_steps))
        in_window = bool(m["in_window"])
        pos_grid = torch.arange(gen_len, device=gen_tokens.device, dtype=torch.long)
        tbl = self.role_table.to(gen_tokens.device)
        d5_all = m["duals_5"].detach().cpu() if "duals_5" in m else torch.zeros((bsz, 5), dtype=torch.float64)
        s5_all = m["slacks_q_5"].detach().cpu() if "slacks_q_5" in m else torch.zeros((bsz, 5), dtype=torch.float64)

        for r in range(bsz):
            pid_r = pids[r]
            draw_r = draws[r]
            mask_r = gen_mask[r].bool()
            n_m = int(mask_r.sum().item())
            k_eff = min(int(k_list[r]), n_m)
            elig = bool(m["eligible"][r].item())
            act = bool(m["activated"][r].item())
            unc = bool(m["uncertified"][r].item())
            reason = str(m["skip_reasons"][r])

            v_free_step = 0.0
            a_mask_row: torch.Tensor | None = None
            m_mask: torch.Tensor | None = None
            e_mask: torch.Tensor | None = None
            ell_mask: torch.Tensor | None = None
            r_mask: torch.Tensor | None = None
            b_r = int(v2_out["boundary_pos"][r].item())

            if k_eff > 0 and n_m > 0:
                m_mask = max_prob[r][mask_r]
                e_mask = v2_out["e"][r][mask_r]
                ell_mask = v2_out["ell"][r][mask_r]
                r_mask = v2_out["r"][r][mask_r]
                before_mask = pos_grid[mask_r] < b_r
                a_mask_row = torch.where(before_mask, ell_mask.double(), torch.zeros_like(ell_mask, dtype=torch.float64))
                score_mask = v2_out["score"][r][mask_r]
                if in_window and 0 < k_eff < n_m:
                    if elig:
                        v_free_step = float(m["V_free"][r].item())
                    else:
                        v_free_step = self._compute_step_v_free_uncond(
                            max_prob_row=m_mask,
                            r_row=r_mask,
                            e_row=e_mask,
                            ell_row=ell_mask,
                            a_row=a_mask_row,
                            score_row=score_mask,
                            k_eff=k_eff,
                        )

            self._accumulate_row_step(
                ref_policy=str(ref_policy),
                prompt_id=pid_r,
                draw_idx=draw_r,
                step_idx=int(step_idx),
                phase=phase,
                in_window=in_window,
                n_m=n_m,
                k_eff=k_eff,
                elig=elig,
                act=act,
                unc=unc,
                reason=reason,
                v_free_step=v_free_step,
                row_metrics={
                    k: float(m[k][r].item())
                    for k in (
                        "kl_vs_cp", "kl_vs_p", "tv_vs_p", "exp_rbar", "exp_rexact",
                        "mu_a", "q_a", "mu_a_full", "q_a_full", "mu_g", "q_g", "delta_g",
                        "mu_c", "q_c", "mu_rbar", "mu_rexact",
                        "V_free", "V_lower", "V_upper", "dual_gap", "omega", "primal_viol",
                        "pos0_prob", "pos1_prob",
                    )
                },
                dual_iters=float(m["dual_iters"][r].item()),
                used_mixing=bool(m["used_mixing"][r].item()),
                duals_5=d5_all[r].tolist(),
                slacks_5=s5_all[r].tolist(),
                used_next=bool(v2_out["used_intervention_next"][r].item()),
                calib_payload=(
                    {
                        "m_vec": m_mask.detach().cpu(),
                        "r_vec": r_mask.detach().cpu(),
                        "e_vec": e_mask.detach().cpu(),
                        "ell_vec": ell_mask.detach().cpu(),
                        "a_vec": a_mask_row.detach().cpu(),
                        "mask_pos": pos_grid[mask_r].to(dtype=torch.int16).cpu(),
                        "boundary_pos": int(b_r),
                        "gen_len": int(gen_len),
                        "k_eff": int(k_eff),
                        "ref_policy": str(ref_policy),
                        "prompt_id": pid_r,
                        "draw_idx": int(draw_r),
                        "step_idx": int(step_idx),
                        "phase": phase,
                        "used_prev": bool(used_prev_list[r]),
                        "activated": bool(act),
                        "v2_kl_vs_cp": float(m["kl_vs_cp"][r].item()),
                        "v2_exp_rbar": float(m["exp_rbar"][r].item()),
                        "v2_exp_rexact": float(m["exp_rexact"][r].item()),
                    }
                    if (str(ref_policy) in CALIB_REF_POLICIES and 0 < k_eff < n_m and m_mask is not None and r_mask is not None and e_mask is not None and ell_mask is not None and a_mask_row is not None)
                    else None
                ),
            )

            if self.store_state_cache and k_eff > 0 and n_m > 0 and m_mask is not None and r_mask is not None and e_mask is not None and ell_mask is not None:
                safe_gen = gen_tokens[r].clamp(0, tbl.role_ids.shape[0] - 1)
                self.state_cache.append({
                    "ref_policy": str(ref_policy),
                    "prompt_id": pid_r,
                    "draw_idx": int(draw_r),
                    "step_idx": int(step_idx),
                    "total_steps": int(total_steps),
                    "phase": phase,
                    "k_eff": int(k_eff),
                    "is_forced": bool(k_eff >= n_m),
                    "boundary_pos": int(b_r),
                    "gen_len": int(gen_len),
                    "mask_pos": pos_grid[mask_r].to(dtype=torch.int16).cpu(),
                    "committed_roles": tbl.role_ids[safe_gen].detach().to(dtype=torch.uint8).cpu(),
                    "m": m_mask.detach().to(dtype=torch.float64).cpu(),
                    "e": e_mask.detach().to(dtype=torch.float64).cpu(),
                    "ell": ell_mask.detach().to(dtype=torch.float64).cpu(),
                    "r": r_mask.detach().to(dtype=torch.float64).cpu(),
                    "c2": v2_out["c2"][r][mask_r].detach().to(dtype=torch.float64).cpu(),
                    "c3": v2_out["c3"][r][mask_r].detach().to(dtype=torch.float64).cpu(),
                    "c4": v2_out["c4"][r][mask_r].detach().to(dtype=torch.float64).cpu(),
                    "pair_sum": v2_out["pair_sum"][r][mask_r].detach().to(dtype=torch.float64).cpu(),
                    "three_draw_sum": v2_out["three_draw_sum"][r][mask_r].detach().to(dtype=torch.float64).cpu(),
                })

        return v2_out

    def _accumulate_row_step(
        self,
        *,
        ref_policy: str,
        prompt_id: str,
        draw_idx: int,
        step_idx: int,
        phase: str,
        in_window: bool,
        n_m: int,
        k_eff: int,
        elig: bool,
        act: bool,
        unc: bool,
        reason: str,
        v_free_step: float,
        row_metrics: dict[str, float],
        dual_iters: float,
        used_mixing: bool,
        duals_5: Sequence[float],
        slacks_5: Sequence[float],
        used_next: bool,
        calib_payload: dict[str, Any] | None,
    ) -> None:
        """Shared per-row-step accumulation used identically by online F0 and offline_replay_cache."""
        bucket_name = "p_prefix" if str(ref_policy) == P_REF_POLICY else "det_pl15"
        bk = self._buckets[bucket_name]
        tkey = (str(ref_policy), str(prompt_id), int(draw_idx))
        self._traj_used[tkey] = bool(used_next)
        traj = self._get_traj(bucket_name, tkey)

        bk["n_row_steps"] += 1
        if elig:
            bk["n_eligible"] += 1
        if act:
            bk["n_active"] += 1
        if unc:
            bk["n_uncertified"] += 1
            if len(bk["uncertified_records"]) < 10000:
                bk["uncertified_records"].append({
                    "ref_policy": str(ref_policy),
                    "prompt_id": str(prompt_id),
                    "draw_idx": int(draw_idx),
                    "step_idx": int(step_idx),
                    "reason": reason,
                    "V_lower": float(row_metrics["V_lower"]),
                    "V_upper": float(row_metrics["V_upper"]),
                    "dual_gap": float(row_metrics["dual_gap"]),
                })
        bk["skip_reasons"][reason] += 1

        ph_rec = bk["phases"][phase]
        ph_rec["n_steps"] += 1.0
        if act:
            ph_rec["n_active"] += 1.0
        for key in (
            "kl_vs_cp", "kl_vs_p", "tv_vs_p", "exp_rbar", "exp_rexact",
            "mu_a", "q_a", "q_a_full", "mu_g", "q_g", "delta_g",
            "mu_c", "q_c", "pos0_prob", "pos1_prob",
        ):
            val = float(row_metrics[key])
            bk["overall_sums"][key] += val
            if key in ("kl_vs_cp", "kl_vs_p", "exp_rbar", "exp_rexact", "q_a", "q_a_full", "q_g", "delta_g", "pos0_prob", "pos1_prob"):
                ph_rec["sums"][key] += val

        if k_eff <= 0 or n_m <= 0:
            return

        if in_window and 0 < k_eff < n_m:
            bk["n_in_window_nonforced"] += 1
            if elig:
                bk["v_free_eligible"].append(float(v_free_step))
            bk["v_free_all_in_window"].append(float(v_free_step))
            if v_free_step > traj["max_v_free_in_window"]:
                traj["max_v_free_in_window"] = float(v_free_step)
            if v_free_step >= float(self.config.gamma):
                traj["ever_potential_in_window"] = True

        if act:
            traj["n_active_steps"] += 1
            if not traj["ever_activated"]:
                traj["ever_activated"] = True
                traj["first_act_step"] = int(step_idx)
                traj["first_act_tv"] = float(row_metrics["tv_vs_p"])

            for key in (
                "V_free", "V_lower", "V_upper", "dual_gap", "tv_vs_p", "kl_vs_p", "kl_vs_cp",
                "delta_g", "mu_a", "q_a", "q_a_full", "mu_c", "q_c",
                "mu_rbar", "exp_rbar", "mu_rexact", "exp_rexact", "omega", "primal_viol",
                "pos0_prob", "pos1_prob",
            ):
                bk["active_sums"][key] += float(row_metrics[key])
            bk["active_sums"]["dual_iters"] += float(dual_iters)
            bk["active_sums"]["used_mixing"] += 1.0 if used_mixing else 0.0
            bk["active_sums"]["delta_a"] += float(row_metrics["q_a"] - row_metrics["mu_a"])
            bk["active_sums"]["delta_a_full"] += float(row_metrics["q_a_full"] - row_metrics["mu_a_full"])
            bk["active_sums"]["delta_c"] += float(row_metrics["q_c"] - row_metrics["mu_c"])
            bk["active_sums"]["delta_rbar"] += float(row_metrics["exp_rbar"] - row_metrics["mu_rbar"])
            bk["active_sums"]["delta_rexact"] += float(row_metrics["exp_rexact"] - row_metrics["mu_rexact"])
            bk["max_dual_gap_active"] = max(bk["max_dual_gap_active"], float(row_metrics["dual_gap"]))
            bk["max_primal_viol"] = max(bk["max_primal_viol"], float(row_metrics["primal_viol"]))

            con_names = ("A", "C", "R_add", "R_exact", "KL")
            for idx_c, cname in enumerate(con_names):
                sv = float(slacks_5[idx_c])
                bk["active_slack_sums"][cname] += sv
                if not (cname in ("R_add", "R_exact") and not self.config.enforce_exposure_constraints):
                    if sv <= 1e-4:
                        bk["active_bind_counts"][cname] += 1
                bk["active_dual_sums"][cname] += float(duals_5[idx_c])

        if calib_payload is not None:
            self._calib_strata[(str(ref_policy), phase)].append(calib_payload)

    def select_stratified_calibration_records(self, max_total: int | None = None) -> list[dict[str, Any]]:
        """Stratify non-forced Det/PL15 records evenly by (ref_policy, phase) in canonical prompt-draw-step order."""
        cap = int(max_total) if max_total is not None else self.max_calib_states
        non_empty = [
            (
                k,
                sorted(v, key=lambda r: (str(r["prompt_id"]), int(r["draw_idx"]), int(r["step_idx"]))),
            )
            for k, v in sorted(self._calib_strata.items())
            if v
        ]
        if not non_empty or cap <= 0:
            return []
        total_avail = sum(len(v) for _, v in non_empty)
        if total_avail <= cap:
            out: list[dict[str, Any]] = []
            for _, recs in non_empty:
                out.extend(recs)
            return out

        quotas = {k: 0 for k, _ in non_empty}
        avail = {k: len(v) for k, v in non_empty}
        rem = cap
        active_keys = [k for k, _ in non_empty]
        while rem > 0 and active_keys:
            share = max(1, rem // len(active_keys))
            next_active: list[tuple[str, str]] = []
            for k in active_keys:
                if rem <= 0:
                    break
                take = min(share, avail[k] - quotas[k], rem)
                quotas[k] += take
                rem -= take
                if quotas[k] < avail[k]:
                    next_active.append(k)
            active_keys = next_active

        selected: list[dict[str, Any]] = []
        for k, recs in non_empty:
            q = quotas[k]
            if q <= 0:
                continue
            n = len(recs)
            if q >= n:
                selected.extend(recs)
            else:
                idxs = sorted({int((i * n) // q) for i in range(q)})
                cursor = 0
                while len(idxs) < q:
                    if cursor not in idxs:
                        idxs.append(cursor)
                    cursor += 1
                idxs.sort()
                selected.extend(recs[i] for i in idxs)
        return selected

    def save_state_cache(self, path: Path, meta: dict[str, Any]) -> Path:
        """Persist compact F0 replay state cache carrying float64 LEX moments."""
        path.parent.mkdir(parents=True, exist_ok=True)
        source_pids = sorted({str(s["prompt_id"]) for s in self.state_cache if s.get("prompt_id")})
        payload = {
            "rcd_v2_version": RCD_V2_VERSION,
            "config": self.config.to_dict(),
            "config_hash": self.config.config_hash(),
            "role_table_hash": str(self.role_table.audit_meta.get("role_table_hash", "")),
            "meta": dict(meta),
            "source_prompt_ids": source_pids,
            "n_states": len(self.state_cache),
            "states": self.state_cache,
        }
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        return path

    def _summarize_bucket(self, bucket_name: str) -> dict[str, Any]:
        bk = self._buckets[bucket_name]
        n_rows = int(bk["n_row_steps"])
        d_rows = max(1.0, float(n_rows))
        n_act = int(bk["n_active"])
        d_act = max(1.0, float(n_act))
        trajs = list(bk["trajectories"].values())
        n_traj = len(trajs)
        d_traj = max(1.0, float(n_traj))
        act_steps = [int(t["first_act_step"]) for t in trajs if t["first_act_step"] is not None]
        pot_traj = sum(1 for t in trajs if t["ever_potential_in_window"])
        act_traj = len(act_steps)
        mean_first_act_tv = float(sum(float(t["first_act_tv"]) for t in trajs) / d_traj) if n_traj > 0 else 0.0

        # Per-prompt aggregates
        by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tr in trajs:
            by_prompt[str(tr["prompt_id"])].append(tr)
        prompt_act_rates = [
            float(sum(1.0 if t["ever_activated"] else 0.0 for t in lst) / len(lst))
            for lst in by_prompt.values() if lst
        ]
        prompt_pot_rates = [
            float(sum(1.0 if t["ever_potential_in_window"] else 0.0 for t in lst) / len(lst))
            for lst in by_prompt.values() if lst
        ]
        prompt_tv_first = [
            float(sum(float(t["first_act_tv"]) for t in lst) / len(lst))
            for lst in by_prompt.values() if lst
        ]

        vf_all = _summarize_v_free_dist(bk["v_free_all_in_window"])
        if bk["v_free_all_in_window"]:
            vf_all["frac_ge_gamma"] = round(
                sum(1.0 for v in bk["v_free_all_in_window"] if v >= float(self.config.gamma)) / float(len(bk["v_free_all_in_window"])),
                6,
            )
        vf_elig = _summarize_v_free_dist(bk["v_free_eligible"])
        if bk["v_free_eligible"]:
            vf_elig["frac_ge_gamma"] = round(
                sum(1.0 for v in bk["v_free_eligible"] if v >= float(self.config.gamma)) / float(len(bk["v_free_eligible"])),
                6,
            )

        out = {
            "n_row_steps": n_rows,
            "n_in_window_nonforced": int(bk["n_in_window_nonforced"]),
            "n_eligible_steps": int(bk["n_eligible"]),
            "n_active_steps": n_act,
            "n_uncertified_steps": int(bk["n_uncertified"]),
            "uncertified_rate": round(float(bk["n_uncertified"]) / d_rows, 6),
            "uncertified_records": list(bk["uncertified_records"]),
            "skip_reasons": dict(sorted(bk["skip_reasons"].items())),
            "n_trajectories": n_traj,
            "n_traj_potential_in_window": int(pot_traj),
            "traj_potential_rate": round(float(pot_traj) / d_traj, 6) if n_traj > 0 else 0.0,
            "n_traj_activated": int(act_traj),
            "traj_activation_rate": round(float(act_traj) / d_traj, 6) if n_traj > 0 else 0.0,
            "mean_first_act_step": round(float(sum(act_steps)) / float(act_traj), 4) if act_traj > 0 else 0.0,
            "mean_first_act_tv_all_traj": round(mean_first_act_tv, 6),
            "v_free_in_window": vf_all,
            "v_free_eligible": vf_elig,
            "active_means": {
                k: (v / d_act if k == "dual_gap" else round(v / d_act, 6))
                for k, v in sorted(bk["active_sums"].items())
            } if n_act > 0 else {},
            "active_constraint_slacks_mean": {
                k: round(v / d_act, 6) for k, v in sorted(bk["active_slack_sums"].items())
            } if n_act > 0 else {},
            "active_dual_multipliers_mean": {
                k: round(v / d_act, 6) for k, v in sorted(bk["active_dual_sums"].items())
            } if n_act > 0 else {},
            "active_binding_rates": {
                k: round(float(bk["active_bind_counts"].get(k, 0)) / d_act, 6)
                for k in ("A", "C", "R_add", "R_exact", "KL")
            } if n_act > 0 else {},
            "max_dual_gap_active": float(bk["max_dual_gap_active"]),
            "max_primal_viol": float(bk["max_primal_viol"]),
            "overall_means": {
                k: round(v / d_rows, 6) for k, v in sorted(bk["overall_sums"].items())
            } if n_rows > 0 else {},
            "by_phase": {
                ph: {
                    "n_steps": int(ps["n_steps"]),
                    "n_active": int(ps["n_active"]),
                    **({
                        k: round(v / max(1.0, ps["n_steps"]), 6) for k, v in sorted(ps["sums"].items())
                    } if ps["n_steps"] > 0 else {}),
                }
                for ph, ps in bk["phases"].items()
            },
            "per_prompt_distributions": {
                "n_prompts": len(by_prompt),
                "traj_activation_rate": bootstrap_ci(prompt_act_rates, n_boot=5000, seed=42) if prompt_act_rates else {},
                "traj_potential_rate": bootstrap_ci(prompt_pot_rates, n_boot=5000, seed=42) if prompt_pot_rates else {},
                "first_act_tv_all_traj": bootstrap_ci(prompt_tv_first, n_boot=5000, seed=42) if prompt_tv_first else {},
            },
        }
        return out

    def summary(self, *, run_calib: bool = False) -> dict[str, Any]:
        det_pl15 = self._summarize_bucket("det_pl15")
        p_pref = self._summarize_bucket("p_prefix")
        retained = self.select_stratified_calibration_records()
        strata_counts: dict[str, int] = defaultdict(int)
        ref_counts: dict[str, int] = defaultdict(int)
        uniq_prompts: set[str] = set()
        for rec in retained:
            strata_counts[f"{rec['ref_policy']}/{rec['phase']}"] += 1
            ref_counts[rec["ref_policy"]] += 1
            if rec["prompt_id"]:
                uniq_prompts.add(rec["prompt_id"])
        all_source_pids = sorted({
            str(t["prompt_id"])
            for bname in ("det_pl15", "p_prefix")
            for t in self._buckets[bname]["trajectories"].values()
            if t.get("prompt_id")
        })
        retained_state_ids = [
            [str(r["ref_policy"]), str(r["prompt_id"]), int(r["draw_idx"]), int(r["step_idx"])]
            for r in retained
        ]

        total_uncert = int(det_pl15["n_uncertified_steps"]) + int(p_pref["n_uncertified_steps"])
        calib_out: dict[str, Any] | None = None
        if run_calib and retained:
            calib_out = calibrate_rcd_v2_qctrl(
                retained,
                tau_ref=float(self.config.tau_ref),
                config=self.config,
            )

        role_hash = str(self.role_table.audit_meta.get("role_table_hash", "")) if hasattr(self, "role_table") and self.role_table is not None else ""
        return {
            "rcd_v2_version": RCD_V2_VERSION,
            "rcd_v2_config": self.config.to_dict(),
            "rcd_v2_config_hash": self.config.config_hash(),
            "role_table_hash": role_hash,
            "source_prompt_ids": all_source_pids,
            "n_row_steps_total": int(det_pl15["n_row_steps"] + p_pref["n_row_steps"]),
            "n_row_steps_det_pl15": int(det_pl15["n_row_steps"]),
            "n_row_steps_p_prefix": int(p_pref["n_row_steps"]),
            "n_calib_states": len(retained),
            "uncertified_steps": total_uncert,
            "calib_provenance": {
                "ref_policies": list(CALIB_REF_POLICIES),
                "p_prefix_excluded_from_calib": True,
                "n_retained": len(retained),
                "n_unique_prompts": len(uniq_prompts),
                "ref_policy_counts": dict(sorted(ref_counts.items())),
                "strata_counts": dict(sorted(strata_counts.items())),
                "retained_state_ids": retained_state_ids,
            },
            "det_pl15_diagnostics": det_pl15,
            "p_prefix_theorem4": p_pref,
            "q_ctrl_calibration": calib_out,
        }


@torch.no_grad()
def _eval_qctrl_exact_rexact(
    records: Sequence[dict[str, Any]],
    *,
    tau_prime: float,
    lam_prime: float,
    tau_ref: float,
) -> float:
    """Compute exact-exposure E_{Q_ctrl}[R_exact] grouped by (M, k_eff) on retained records."""
    if not records:
        return 0.0
    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        n_m = int(rec["m_vec"].numel())
        k_eff = int(rec["k_eff"])
        groups[(n_m, k_eff)].append(rec)

    tot_r = 0.0
    tot_w = 0.0
    for (n_m, k_eff), grp in groups.items():
        if k_eff <= 0:
            tot_w += float(len(grp))
            continue
        m_b = torch.stack([g["m_vec"].double() for g in grp], dim=0)
        r_b = torch.stack([g["r_vec"].double() for g in grp], dim=0)
        e_b = torch.stack([g["e_vec"].double() for g in grp], dim=0)
        ell_b = torch.stack([g["ell_vec"].double() for g in grp], dim=0)
        a_b = torch.stack([g["a_vec"].double() for g in grp], dim=0)
        if k_eff >= n_m:
            rex_full, _ = _batch_full_subset_rexact_afull(r_b, e_b, a_b, ell_b)
            tot_r += float(rex_full.sum().item())
        else:
            dp = compute_rcd_v2_lead_dp(
                m_rows=m_b,
                r_rows=r_b,
                e_rows=e_b,
                ell_rows=ell_b,
                a_rows=a_b,
                score_rows=torch.zeros_like(m_b),
                k_eff=k_eff,
                tau=float(tau_prime),
                lam=float(lam_prime),
                tau_ref=float(tau_ref),
            )
            rex = (dp["pi"] * dp["rexact_lead"]).sum(dim=-1)
            tot_r += float(rex.sum().item())
        tot_w += float(len(grp))
    return tot_r / max(1.0, tot_w)


def evaluate_qctrl_matching_residuals(
    *,
    records: Sequence[dict[str, Any]],
    tau_prime: float,
    lam_prime: float,
    tau_ref: float = 0.15,
    tol_rel: float = 0.10,
    tol_kl_min: float = 0.001,
    tol_rbar_min: float = 1e-5,
) -> dict[str, Any]:
    """Evaluate exact overall, per-phase, and exact-exposure matching for Q_ctrl against candidate."""
    if not records:
        return {
            "tau_prime": float(tau_prime),
            "lam_prime": float(lam_prime),
            "n_states": 0,
            "matching_pass": False,
            "kl_pass": False,
            "rbar_pass": False,
        }

    states = [(r["m_vec"], r["r_vec"], int(r["k_eff"])) for r in records]
    n_ret = float(len(records))
    target_kl = sum(float(r["v2_kl_vs_cp"]) for r in records) / n_ret
    target_rbar = sum(float(r["v2_exp_rbar"]) for r in records) / n_ret
    target_rexact = sum(float(r["v2_exp_rexact"]) for r in records) / n_ret

    cache_all = _build_qctrl_batches(states, tau_ref=tau_ref)
    ach_kl, ach_rbar = _eval_qctrl_batches(cache_all, tau_prime=tau_prime, lam_prime=lam_prime)
    ach_rexact = _eval_qctrl_exact_rexact(records, tau_prime=tau_prime, lam_prime=lam_prime, tau_ref=tau_ref)

    kl_tol = max(float(tol_rel) * abs(target_kl), float(tol_kl_min))
    rbar_tol = max(float(tol_rel) * abs(target_rbar), float(tol_rbar_min))
    res_kl = ach_kl - target_kl
    res_rbar = ach_rbar - target_rbar
    kl_pass = abs(res_kl) <= kl_tol
    rbar_pass = abs(res_rbar) <= rbar_tol

    by_phase: dict[str, Any] = {}
    for ph in ("early", "mid", "late"):
        sub = [r for r in records if r.get("phase") == ph]
        if not sub:
            by_phase[ph] = {"n_states": 0}
            continue
        sub_states = [(r["m_vec"], r["r_vec"], int(r["k_eff"])) for r in sub]
        ph_cache = _build_qctrl_batches(sub_states, tau_ref=tau_ref)
        ph_kl, ph_rbar = _eval_qctrl_batches(ph_cache, tau_prime=tau_prime, lam_prime=lam_prime)
        ph_rexact = _eval_qctrl_exact_rexact(sub, tau_prime=tau_prime, lam_prime=lam_prime, tau_ref=tau_ref)
        t_ph_kl = sum(float(r["v2_kl_vs_cp"]) for r in sub) / float(len(sub))
        t_ph_rbar = sum(float(r["v2_exp_rbar"]) for r in sub) / float(len(sub))
        t_ph_rexact = sum(float(r["v2_exp_rexact"]) for r in sub) / float(len(sub))
        by_phase[ph] = {
            "n_states": len(sub),
            "target_kl": float(t_ph_kl),
            "achieved_kl": float(ph_kl),
            "residual_kl": float(ph_kl - t_ph_kl),
            "target_rbar": float(t_ph_rbar),
            "achieved_rbar": float(ph_rbar),
            "residual_rbar": float(ph_rbar - t_ph_rbar),
            "target_rexact": float(t_ph_rexact),
            "achieved_rexact": float(ph_rexact),
            "residual_rexact": float(ph_rexact - t_ph_rexact),
        }

    return {
        "tau_prime": float(tau_prime),
        "lam_prime": float(lam_prime),
        "n_states": len(records),
        "target_kl": float(target_kl),
        "achieved_kl": float(ach_kl),
        "residual_kl": float(res_kl),
        "abs_err_kl": float(abs(res_kl)),
        "kl_tol": float(kl_tol),
        "kl_pass": bool(kl_pass),
        "target_rbar": float(target_rbar),
        "achieved_rbar": float(ach_rbar),
        "residual_rbar": float(res_rbar),
        "abs_err_rbar": float(abs(res_rbar)),
        "rbar_tol": float(rbar_tol),
        "rbar_pass": bool(rbar_pass),
        "target_rexact": float(target_rexact),
        "achieved_rexact": float(ach_rexact),
        "residual_rexact": float(ach_rexact - target_rexact),
        "matching_pass": bool(kl_pass and rbar_pass),
        "by_phase": by_phase,
    }


def calibrate_rcd_v2_qctrl(
    retained_records: Sequence[dict[str, Any]],
    *,
    tau_ref: float = 0.15,
    tol_rel: float = 0.10,
    tol_kl_min: float = 0.001,
    tol_rbar_min: float = 1e-5,
    config: RCDv2Config | None = None,
) -> dict[str, Any]:
    """Calibrate Q_ctrl(tau', lam') per model x task against CP15 and check 04/06 tolerances."""
    cfg = config if config is not None else RCDv2Config(tau_ref=tau_ref)
    if not retained_records:
        return evaluate_qctrl_matching_residuals(
            records=retained_records,
            tau_prime=float(cfg.tau),
            lam_prime=float(cfg.lam),
            tau_ref=float(tau_ref),
            tol_rel=tol_rel,
            tol_kl_min=tol_kl_min,
            tol_rbar_min=tol_rbar_min,
        )

    states = [(r["m_vec"], r["r_vec"], int(r["k_eff"])) for r in retained_records]
    n_ret = float(len(retained_records))
    target_kl = sum(float(r["v2_kl_vs_cp"]) for r in retained_records) / n_ret
    target_rbar = sum(float(r["v2_exp_rbar"]) for r in retained_records) / n_ret
    kl_tol = max(float(tol_rel) * abs(target_kl), float(tol_kl_min))
    rbar_tol = max(float(tol_rel) * abs(target_rbar), float(tol_rbar_min))

    cache = _build_qctrl_batches(states, tau_ref=tau_ref)
    eval_mem: dict[tuple[float, float], tuple[float, float, float]] = {}

    def _score(tp: float, lp: float) -> tuple[float, float, float]:
        if tp < 0.02 or tp > 2.0 or lp < 0.0 or lp > 100.0:
            return (1e18, 0.0, 0.0)
        key = (round(float(tp), 7), round(float(lp), 7))
        if key in eval_mem:
            return eval_mem[key]
        ak, ar = _eval_qctrl_batches(cache, tau_prime=key[0], lam_prime=key[1])
        loss = ((ak - target_kl) / kl_tol) ** 2 + ((ar - target_rbar) / rbar_tol) ** 2
        eval_mem[key] = (float(loss), float(ak), float(ar))
        return eval_mem[key]

    # Seed from v1 grid/coord fit plus tight local candidates around (cfg.tau, cfg.lam)
    v1_fit = calibrate_unconstrained_control(
        states, target_kl=target_kl, target_rbar=target_rbar, tau_ref=tau_ref,
    )
    candidates: list[tuple[float, float]] = [
        (float(v1_fit["tau_prime"]), float(v1_fit["lam_prime"])),
        (float(cfg.tau), float(cfg.lam)),
    ]
    for tp in (0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20, 0.25):
        for lp in (10.0, 14.0, 16.0, 17.5, 18.0, 19.0, 22.0, 26.0):
            candidates.append((tp, lp))

    scored = [( _score(tp, lp)[0], tp, lp ) for tp, lp in candidates]
    scored.sort(key=lambda z: z[0])
    best_loss, best_tp, best_lp = scored[0]

    # Nelder-Mead polish from top 2 distinct starting seeds
    seen_starts: set[tuple[float, float]] = set()
    for _, st_t, st_l in scored[:4]:
        sk = (round(st_t, 4), round(st_l, 4))
        if sk in seen_starts:
            continue
        seen_starts.add(sk)
        res = scipy_minimize(
            lambda z: _score(float(z[0]), float(z[1]))[0],
            x0=np.array([st_t, st_l], dtype=np.float64),
            method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-12, "maxiter": 250},
        )
        cand_t = float(np.clip(res.x[0], 0.02, 2.0))
        cand_l = float(np.clip(res.x[1], 0.0, 100.0))
        c_loss = _score(cand_t, cand_l)[0]
        if c_loss < best_loss:
            best_loss, best_tp, best_lp = c_loss, cand_t, cand_l

    best_tp = round(float(best_tp), 6)
    best_lp = round(float(best_lp), 6)

    out = evaluate_qctrl_matching_residuals(
        records=retained_records,
        tau_prime=best_tp,
        lam_prime=best_lp,
        tau_ref=float(tau_ref),
        tol_rel=tol_rel,
        tol_kl_min=tol_kl_min,
        tol_rbar_min=tol_rbar_min,
    )
    out["n_unique_prompts"] = len({str(r["prompt_id"]) for r in retained_records if r.get("prompt_id")})
    out["ref_policy_counts"] = dict(Counter(str(r["ref_policy"]) for r in retained_records))
    out["rcd_v2_config_hash"] = cfg.config_hash()
    return out


@torch.no_grad()
def offline_replay_cache(
    cache_path: Path,
    config: RCDv2Config,
    *,
    max_calib_states: int = 2000,
    run_calib: bool = False,
) -> dict[str, Any]:
    """Re-evaluate any RCDv2Config on a saved F0 state cache with exact online/offline parity."""
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    states: list[dict[str, Any]] = list(payload["states"])

    states_sorted = sorted(
        states,
        key=lambda r: (str(r["ref_policy"]), str(r["prompt_id"]), int(r["draw_idx"]), int(r["step_idx"])),
    )

    acc = RCDv2ReplayAccumulator.__new__(RCDv2ReplayAccumulator)
    acc.role_table = None
    acc.config = config
    acc.max_calib_states = int(max_calib_states)
    acc.store_state_cache = False
    acc.seed = int((payload.get("meta") or {}).get("seed", 101))
    acc._traj_used = {}
    acc._buckets = {
        "det_pl15": _make_empty_bucket_stats(),
        "p_prefix": _make_empty_bucket_stats(),
    }
    acc._calib_strata = defaultdict(list)
    acc.state_cache = []

    for rec in states_sorted:
        ref_pol = str(rec["ref_policy"])
        pid = str(rec["prompt_id"])
        draw_i = int(rec["draw_idx"])
        step_i = int(rec["step_idx"])
        tot_s = int(rec["total_steps"])
        phase = str(rec["phase"])
        k_eff = int(rec["k_eff"])
        b_pos = int(rec["boundary_pos"])
        gen_len = int(rec["gen_len"])
        m_pos = rec["mask_pos"].long()
        n_m = int(m_pos.numel())
        if k_eff <= 0 or n_m <= 0:
            continue

        m_row = rec["m"].double().unsqueeze(0)
        r_row = rec["r"].double().unsqueeze(0)
        e_row = rec["e"].double().unsqueeze(0)
        ell_row = rec["ell"].double().unsqueeze(0)
        before_b = (m_pos < b_pos).unsqueeze(0)
        a_row = torch.where(before_b, ell_row, torch.zeros_like(ell_row))
        sig_row = {
            "ell": ell_row,
            "pair_sum": rec["pair_sum"].double().unsqueeze(0),
            "three_draw_sum": rec["three_draw_sum"].double().unsqueeze(0),
        }
        s_row = compute_score_from_signals(sig_row, before_b, score_mode=config.score_mode)

        in_window = config.is_in_window(step_i, tot_s)
        tkey = (ref_pol, pid, draw_i)
        used_prev = acc._traj_used.get(tkey, False)
        is_forced = bool(rec.get("is_forced", k_eff >= n_m))

        if is_forced or k_eff >= n_m:
            a_val = float(a_row[0, 0].item())
            g_val = float(s_row[0, 0].item())
            c_val = float(m_row.sum().item())
            rbar_val = float(r_row.sum().item())
            rexact_t, afull_t = _batch_full_subset_rexact_afull(r_row, e_row, a_row, ell_row)
            rexact_val = float(rexact_t[0].item())
            afull_val = float(afull_t[0].item())
            p0 = 1.0 if int(m_pos[0].item()) == 0 else 0.0
            p1 = 1.0 if int(m_pos[0].item()) == 1 else 0.0
            if not config.intervention_enable:
                reason = "intervention_disabled"
            elif used_prev:
                reason = "already_intervened"
            elif not in_window:
                reason = "outside_window"
            else:
                reason = "trivial_k"
            acc._accumulate_row_step(
                ref_policy=ref_pol,
                prompt_id=pid,
                draw_idx=draw_i,
                step_idx=step_i,
                phase=phase,
                in_window=in_window,
                n_m=n_m,
                k_eff=k_eff,
                elig=False,
                act=False,
                unc=False,
                reason=reason,
                v_free_step=0.0,
                row_metrics={
                    "kl_vs_cp": 0.0, "kl_vs_p": 0.0, "tv_vs_p": 0.0,
                    "exp_rbar": rbar_val, "exp_rexact": rexact_val,
                    "mu_a": a_val, "q_a": a_val, "mu_a_full": afull_val, "q_a_full": afull_val,
                    "mu_g": g_val, "q_g": g_val, "delta_g": 0.0,
                    "mu_c": c_val, "q_c": c_val, "mu_rbar": rbar_val, "mu_rexact": rexact_val,
                    "V_free": 0.0, "V_lower": 0.0, "V_upper": 0.0, "dual_gap": 0.0,
                    "omega": 1.0, "primal_viol": 0.0,
                    "pos0_prob": p0, "pos1_prob": p1,
                },
                dual_iters=0.0,
                used_mixing=False,
                duals_5=[0.0] * 5,
                slacks_5=[0.0] * 5,
                used_next=used_prev,
                calib_payload=None,
            )
            continue

        dp = compute_rcd_v2_lead_dp(
            m_rows=m_row,
            r_rows=r_row,
            e_rows=e_row,
            ell_rows=ell_row,
            a_rows=a_row,
            score_rows=s_row,
            k_eff=k_eff,
            tau=float(config.tau),
            lam=float(config.lam),
            tau_ref=float(config.tau_ref),
        )
        elig = bool(in_window and config.intervention_enable and (not used_prev))
        dual_res = solve_rcd_v2_dual_batch(
            log_pi=dp["log_pi"],
            pi=dp["pi"],
            g=dp["g_lead"],
            a=dp["a_lead"],
            c=dp["c_lead"],
            rbar=dp["rbar_lead"],
            rexact=dp["rexact_lead"],
            solve_mask=torch.tensor([elig], dtype=torch.bool),
            config=config,
        )
        if elig:
            reason = str(dual_res["skip_reasons"][0])
        elif not config.intervention_enable:
            reason = "intervention_disabled"
        elif used_prev:
            reason = "already_intervened"
        else:
            reason = "outside_window"

        q_lead = dual_res["q"]
        pi_lead = dp["pi"]
        n_lead = pi_lead.shape[1]
        q_a = float((q_lead * dp["a_lead"]).sum().item())
        mu_a_full = float((pi_lead * dp["a_full_lead"]).sum().item())
        q_a_full = float((q_lead * dp["a_full_lead"]).sum().item())
        q_g = float((q_lead * dp["g_lead"]).sum().item())
        q_c = float((q_lead * dp["c_lead"]).sum().item())
        exp_rbar = float((q_lead * dp["rbar_lead"]).sum().item())
        exp_rexact = float((q_lead * dp["rexact_lead"]).sum().item())
        delta_g = float(((q_lead - pi_lead) * dp["g_lead"]).sum().item())
        kl_p = float(dual_res["kl_vs_p"][0].item())
        tv_p = float(0.5 * (q_lead - pi_lead).abs().sum().item())
        inv_tau_diff = 1.0 / float(config.tau) - 1.0 / float(config.tau_ref)
        kl_cp = max(0.0, kl_p + inv_tau_diff * q_c - float(config.lam) * exp_rbar - float(dp["logZ_p"][0].item() - dp["logZ_cp"][0].item()))

        pos0_prob = float(q_lead[0, 0].item()) if int(m_pos[0].item()) == 0 else 0.0
        if n_lead >= 2:
            if int(m_pos[0].item()) == 1:
                pos1_prob = float(q_lead[0, 0].item())
            elif int(m_pos[1].item()) == 1:
                pos1_prob = float(q_lead[0, 1].item())
            else:
                pos1_prob = 0.0
        else:
            pos1_prob = float(q_lead[0, 0].item()) if int(m_pos[0].item()) == 1 else 0.0

        if in_window:
            if elig:
                v_free_step = float(dual_res["V_free"][0].item())
            else:
                v_free_step = acc._compute_step_v_free_uncond(
                    max_prob_row=m_row.squeeze(0),
                    r_row=r_row.squeeze(0),
                    e_row=e_row.squeeze(0),
                    ell_row=ell_row.squeeze(0),
                    a_row=a_row.squeeze(0),
                    score_row=s_row.squeeze(0),
                    k_eff=k_eff,
                )
        else:
            v_free_step = 0.0

        act = bool(dual_res["activated"][0].item())
        unc = bool(dual_res["uncertified"][0].item())
        omega_v = float(dual_res["omega"][0].item())
        acc._accumulate_row_step(
            ref_policy=ref_pol,
            prompt_id=pid,
            draw_idx=draw_i,
            step_idx=step_i,
            phase=phase,
            in_window=in_window,
            n_m=n_m,
            k_eff=k_eff,
            elig=elig,
            act=act,
            unc=unc,
            reason=reason,
            v_free_step=v_free_step,
            row_metrics={
                "kl_vs_cp": kl_cp, "kl_vs_p": kl_p, "tv_vs_p": tv_p,
                "exp_rbar": exp_rbar, "exp_rexact": exp_rexact,
                "mu_a": float(dual_res["mu_a"][0].item()), "q_a": q_a,
                "mu_a_full": mu_a_full, "q_a_full": q_a_full,
                "mu_g": float(dual_res["mu_g"][0].item()), "q_g": q_g, "delta_g": delta_g,
                "mu_c": float(dual_res["mu_c"][0].item()), "q_c": q_c,
                "mu_rbar": float(dual_res["mu_rbar"][0].item()),
                "mu_rexact": float(dual_res["mu_rexact"][0].item()),
                "V_free": float(dual_res["V_free"][0].item()),
                "V_lower": float(dual_res["V_lower"][0].item()),
                "V_upper": float(dual_res["V_upper"][0].item()),
                "dual_gap": float(dual_res["dual_gap"][0].item()),
                "omega": omega_v,
                "primal_viol": float(dual_res["primal_viol"][0].item()),
                "pos0_prob": pos0_prob, "pos1_prob": pos1_prob,
            },
            dual_iters=float(dual_res["dual_iters"][0].item()),
            used_mixing=bool(act and omega_v < 1.0 - 1e-12),
            duals_5=dual_res["duals_5"][0].detach().cpu().tolist(),
            slacks_5=dual_res["slacks_q_5"][0].detach().cpu().tolist(),
            used_next=bool(used_prev or act),
            calib_payload=(
                {
                    "m_vec": rec["m"].clone(),
                    "r_vec": rec["r"].clone(),
                    "e_vec": rec["e"].clone(),
                    "ell_vec": rec["ell"].clone(),
                    "a_vec": a_row.squeeze(0).clone(),
                    "mask_pos": m_pos.to(dtype=torch.int16).cpu(),
                    "boundary_pos": b_pos,
                    "gen_len": gen_len,
                    "k_eff": k_eff,
                    "ref_policy": ref_pol,
                    "prompt_id": pid,
                    "draw_idx": draw_i,
                    "step_idx": step_i,
                    "phase": phase,
                    "used_prev": used_prev,
                    "activated": act,
                    "v2_kl_vs_cp": kl_cp,
                    "v2_exp_rbar": exp_rbar,
                    "v2_exp_rexact": exp_rexact,
                }
                if ref_pol in CALIB_REF_POLICIES
                else None
            ),
        )

    out = acc.summary(run_calib=run_calib)
    out["role_table_hash"] = str(payload.get("role_table_hash", ""))
    out["source_cache"] = str(cache_path)
    return out


@torch.no_grad()
def run_rcd_v2_forks(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    prompt_ids: Sequence[str],
    arch: str,
    role_table: RoleLookupTable,
    max_new_tokens: int,
    steps: int,
    seed: int = 303,
    k_draws: int = 8,
    temperature: float = 0.6,
    top_p: float = 0.95,
    rank_temperature: float = 0.6,
    config: RCDv2Config | None = None,
    prefix_mode: str = "strict_det",
) -> dict[str, Any]:
    """Run F2 coupled continuation forks on the FIRST eligible history H* of each prompt.

    Never substitutes the max-score step when no eligible history exists in window.
    Also executes a coupled P-vs-P negative control verifying exact subset/text match.
    """
    if k_draws < 1 or not 0 < steps <= max_new_tokens or len(prompts) != len(prompt_ids):
        raise ValueError("Invalid F2 schedule, k_draws, or prompt_ids length")
    if arch not in ("dream", "llada"):
        raise ValueError(f"Unsupported F2 arch={arch!r}")
    if prefix_mode not in ("strict_det", "p"):
        raise ValueError(f"Unsupported F2 prefix_mode={prefix_mode!r}")

    v2_cfg = config if config is not None else RCDv2Config()
    if not v2_cfg.intervention_enable:
        raise ValueError("run_rcd_v2_forks requires intervention_enable=True on candidate config")
    p_cfg = replace(v2_cfg, intervention_enable=False)

    tbl = role_table.to(model.device)
    mask_id = tbl.mask_token_id if tbl.mask_token_id is not None else int(getattr(model.config, "mask_token_id", 126336))
    shift_logits = (arch == "dream")
    win_end = v2_cfg.window_end(steps)

    def _predict(canvas: torch.Tensor, p_len: int) -> dict[str, torch.Tensor]:
        attn = "full" if arch == "dream" else None
        out = model(canvas, attention_mask=attn, use_cache=False)
        lg = out.logits
        if shift_logits:
            lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
        lg_gen = lg[:, p_len:, :].float()
        if 0 <= mask_id < lg_gen.shape[-1]:
            lg_gen[:, :, mask_id] = -torch.inf
        s_probs, r_probs = compute_rank_distribution_probs(
            lg_gen,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=rank_temperature,
            rank_apply_top_p=False,
        )
        return {"sample_probs": s_probs, "max_prob": r_probs.max(dim=-1).values}

    def _write_tokens(canvas: torch.Tensor, stats: dict[str, torch.Tensor], positions: Sequence[int], p_len: int, pid: str, draw: int, step: int) -> None:
        for pos in positions:
            rng = torch.Generator(device=canvas.device).manual_seed(_fork_slot_seed(seed, pid, draw, step, pos))
            probs = stats["sample_probs"][0, pos]
            tok = torch.multinomial(probs, 1, generator=rng) if temperature > 0.0 else probs.argmax()
            canvas[0, p_len + pos] = tok

    mask0 = torch.ones((1, max_new_tokens), dtype=torch.bool, device=model.device)
    dream_ts = torch.linspace(1.0, 1e-3, steps + 1, device=model.device) if arch == "dream" else None
    llada_sched = get_num_transfer_tokens(mask0, steps)[0] if arch != "dream" else None

    def _budget(n_m: int, step: int) -> int:
        return compute_v2_step_budget(arch, n_m, step, steps, dream_ts=dream_ts, llada_sched=llada_sched)

    def _rollout_det_cont(
        canvas: torch.Tensor,
        stats0: dict[str, torch.Tensor],
        positions0: Sequence[int],
        p_len: int,
        pid: str,
        draw: int,
        fork_step: int,
        sel_out: dict[str, Any],
    ) -> dict[str, Any]:
        xb = canvas.clone()
        _write_tokens(xb, stats0, positions0, p_len, pid, draw, fork_step)
        r_change = 0.0
        hazard = 0.0
        ell0 = sel_out["ell"][0]
        e0 = sel_out["e"][0]
        pos_grid = torch.arange(max_new_tokens, device=xb.device)

        for t in range(fork_step + 1, steps):
            mask = xb[:, p_len:] == mask_id
            n_m = int(mask.sum().item())
            if n_m <= 0:
                break
            st = _predict(xb, p_len)
            if t == fork_step + 1:
                sig = compute_rcd_role_signals(st["sample_probs"], tbl)
                exp = compute_rcd_exposure(xb[:, p_len:], mask, sig["e"], sig["ell"], tbl)
                surv = mask[0] & (pos_grid < exp["boundary_pos"][0])
                r_change = float((sig["ell"][0] - ell0)[surv].sum().item())
                if bool(surv.any().item()):
                    hazard = float((sig["e"][0] - e0)[surv].mean().item())
            k_cont = _budget(n_m, t)
            if k_cont <= 0:
                continue
            pos_det = torch.topk(st["max_prob"][0].masked_fill(~mask[0], -torch.inf), k_cont).indices.tolist()
            _write_tokens(xb, st, pos_det, p_len, pid, draw, t)

        ids = xb[0, p_len:].tolist()
        sorted_pos = sorted(int(p) for p in positions0)
        lead_pos = int(positions0[0]) if positions0 else -1
        b_step = int(sel_out["boundary_pos"][0].item())
        raw_t = decode_ids_clipped_at_stop(tokenizer, ids, tbl.stop_ids, skip_special_tokens=True)
        clean_t = strip_generation_text(raw_t, "coverageqa")
        return {
            "lead_slot": lead_pos,
            "first_slot": sorted_pos[0] if sorted_pos else -1,
            "slots": sorted_pos,
            "k0_used": len(sorted_pos),
            "a1": float(ell0[lead_pos].item()) if (0 <= lead_pos < b_step) else 0.0,
            "confidence_sum": float(stats0["max_prob"][0, sorted_pos].sum().item()) if sorted_pos else 0.0,
            "realized_role_lead": _role_name(int(tbl.role_ids[ids[lead_pos]].item())) if 0 <= lead_pos < len(ids) else "MASK",
            "r_change_step": r_change,
            "delta_mean_e_surv": hazard,
            "rbar_selected": float(sel_out["r"][0, sorted_pos].sum().item()) if sorted_pos else 0.0,
            "gen_ids": ids,
            "raw_text": raw_t,
            "text": clean_t,
        }

    forks: list[dict[str, Any]] = []
    ineligible_prompts: list[dict[str, Any]] = []
    neg_ctrl_rows: list[dict[str, Any]] = []
    uncertified_probe_steps = 0
    uncertified_arm_a_steps = 0
    neg_slot_matches = 0
    neg_gen_ids_matches = 0
    neg_text_matches = 0
    neg_total = 0

    for pid, ptext in zip(prompt_ids, prompts):
        enc = tokenizer([ptext], return_tensors="pt", padding=True)
        in_ids = enc["input_ids"].to(model.device)
        p_len = int(in_ids.shape[1])
        x_hist = torch.full((1, p_len + max_new_tokens), mask_id, dtype=torch.long, device=model.device)
        x_hist[:, :p_len] = in_ids

        found_step: int | None = None
        found_stats: dict[str, torch.Tensor] | None = None
        found_mask: torch.Tensor | None = None
        found_k: int = 0
        found_probe: dict[str, Any] | None = None
        max_v_free = 0.0
        max_v_lower = 0.0
        steps_checked = 0
        skip_trace: list[str] = []

        st_cur: dict[str, torch.Tensor] | None = None
        for t in range(win_end):
            mask = x_hist[:, p_len:] == mask_id
            n_m = int(mask.sum().item())
            k_step = _budget(n_m, t)
            if k_step == 0:
                continue
            if k_step >= n_m:
                break
            steps_checked += 1
            if st_cur is None:
                st_cur = _predict(x_hist, p_len)

            probe_rng = torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, -2, t, -1))
            probe = select_rcd_v2_positions_batch(
                max_prob=st_cur["max_prob"],
                sample_probs=st_cur["sample_probs"],
                gen_tokens=x_hist[:, p_len:],
                gen_mask=mask,
                role_table=tbl,
                k_per_row=k_step,
                step_idx=t,
                total_steps=steps,
                used_intervention=torch.tensor([False], dtype=torch.bool, device=model.device),
                config=v2_cfg,
                generator=probe_rng,
                return_distributions=True,
            )
            pm = probe["metrics"]
            max_v_free = max(max_v_free, float(pm["V_free"][0].item()))
            max_v_lower = max(max_v_lower, float(pm["V_lower"][0].item()))
            skip_trace.append(str(pm["skip_reasons"][0]))

            if bool(pm["uncertified"][0].item()):
                uncertified_probe_steps += 1
            elif bool(pm["activated"][0].item()):
                found_step = t
                found_stats = st_cur
                found_mask = mask.clone()
                found_k = k_step
                found_probe = probe
                break

            # Advance pre-treatment history chronologically with draw index -1
            if prefix_mode == "strict_det":
                step_pos = torch.topk(st_cur["max_prob"][0].masked_fill(~mask[0], -torch.inf), k_step).indices.tolist()
            else:
                pref_rng = torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, -1, t, -1))
                p_sel = select_rcd_v2_positions_batch(
                    max_prob=st_cur["max_prob"],
                    sample_probs=st_cur["sample_probs"],
                    gen_tokens=x_hist[:, p_len:],
                    gen_mask=mask,
                    role_table=tbl,
                    k_per_row=k_step,
                    step_idx=t,
                    total_steps=steps,
                    used_intervention=torch.tensor([False], dtype=torch.bool, device=model.device),
                    config=p_cfg,
                    generator=pref_rng,
                )
                step_pos = p_sel["selected_idx"][0].tolist()
            _write_tokens(x_hist, st_cur, step_pos, p_len, pid, -1, t)
            st_cur = None

        if found_step is None or found_stats is None or found_mask is None or found_probe is None:
            ineligible_prompts.append({
                "prompt_id": pid,
                "steps_checked": steps_checked,
                "max_V_free_in_window": round(max_v_free, 6),
                "max_V_lower_in_window": round(max_v_lower, 6),
                "skip_reasons": skip_trace,
            })
            continue

        pm = found_probe["metrics"]
        for draw in range(k_draws):
            def _pick_and_roll(cfg_use: RCDv2Config, draw_stream: int) -> tuple[dict[str, Any], dict[str, Any]]:
                act_rng = torch.Generator(device=model.device).manual_seed(
                    _fork_slot_seed(seed, pid, draw_stream, found_step, -1)
                )
                sel = select_rcd_v2_positions_batch(
                    max_prob=found_stats["max_prob"],
                    sample_probs=found_stats["sample_probs"],
                    gen_tokens=x_hist[:, p_len:],
                    gen_mask=found_mask,
                    role_table=tbl,
                    k_per_row=found_k,
                    step_idx=found_step,
                    total_steps=steps,
                    used_intervention=torch.tensor([False], dtype=torch.bool, device=model.device),
                    config=cfg_use,
                    generator=act_rng,
                )
                pos_list = sel["selected_idx"][0].tolist()
                roll = _rollout_det_cont(x_hist, found_stats, pos_list, p_len, pid, draw_stream, found_step, sel)
                return sel, roll

            sel_a, roll_a = _pick_and_roll(v2_cfg, draw)
            if bool(sel_a["metrics"]["uncertified"][0].item()):
                uncertified_arm_a_steps += 1
            _sel_b, roll_b = _pick_and_roll(p_cfg, draw)
            _sel_ref, roll_ref = _pick_and_roll(p_cfg, k_draws + draw)
            _sel_neg, roll_neg = _pick_and_roll(p_cfg, draw)

            slot_match = (roll_b["lead_slot"] == roll_neg["lead_slot"]) and (roll_b["slots"] == roll_neg["slots"])
            gid_match = roll_b["gen_ids"] == roll_neg["gen_ids"]
            txt_match = roll_b["text"] == roll_neg["text"]
            neg_total += 1
            if slot_match:
                neg_slot_matches += 1
            if gid_match:
                neg_gen_ids_matches += 1
            if txt_match:
                neg_text_matches += 1
            neg_ctrl_rows.append({
                "prompt_id": pid,
                "draw": draw,
                "slot_match": slot_match,
                "gen_ids_match": gid_match,
                "text_match": txt_match,
            })

            forks.append({
                "prompt_id": pid,
                "fork_type": "first_eligible_v2",
                "prefix_mode": prefix_mode,
                "step": int(found_step),
                "draw": int(draw),
                "k0": int(found_k),
                "boundary": int(found_probe["boundary_pos"][0].item()),
                "V_free": float(pm["V_free"][0].item()),
                "V_lower": float(pm["V_lower"][0].item()),
                "V_upper": float(pm["V_upper"][0].item()),
                "dual_gap": float(pm["dual_gap"][0].item()),
                "tv_vs_p": float(pm["tv_vs_p"][0].item()),
                "kl_vs_p": float(pm["kl_vs_p"][0].item()),
                "kl_vs_cp": float(pm["kl_vs_cp"][0].item()),
                "delta_g": float(pm["delta_g"][0].item()),
                "mu_a": float(pm["mu_a"][0].item()),
                "q_a": float(pm["q_a"][0].item()),
                "mu_c": float(pm["mu_c"][0].item()),
                "q_c": float(pm["q_c"][0].item()),
                "mu_rbar": float(pm["mu_rbar"][0].item()),
                "exp_rbar": float(pm["exp_rbar"][0].item()),
                "mu_rexact": float(pm["mu_rexact"][0].item()),
                "exp_rexact": float(pm["exp_rexact"][0].item()),
                "arm_a": roll_a,
                "arm_b": roll_b,
                "reference": roll_ref,
                "neg_ctrl_raw_text": roll_neg["raw_text"],
                "neg_ctrl_text": roll_neg["text"],
            })

    return {
        "protocol": f"rcd_v2_first_eligible_fork_{prefix_mode}",
        "rcd_v2_version": RCD_V2_VERSION,
        "rcd_v2_config": v2_cfg.to_dict(),
        "rcd_v2_config_hash": v2_cfg.config_hash(),
        "role_table_hash": str(tbl.audit_meta.get("role_table_hash", "")),
        "source_prompt_ids": [str(p) for p in prompt_ids],
        "arch": arch,
        "seed": int(seed),
        "k_draws": int(k_draws),
        "steps": int(steps),
        "max_new_tokens": int(max_new_tokens),
        "prefix_mode": prefix_mode,
        "n_prompts_total": len(prompt_ids),
        "n_eligible_prompts": len(prompt_ids) - len(ineligible_prompts),
        "n_ineligible_prompts": len(ineligible_prompts),
        "n_forks": len(forks),
        "uncertified_probe_steps": int(uncertified_probe_steps),
        "uncertified_arm_a_steps": int(uncertified_arm_a_steps),
        "negative_control": {
            "n_pairs": neg_total,
            "slot_match_rate": float(neg_slot_matches / neg_total) if neg_total > 0 else 1.0,
            "gen_ids_match_rate": float(neg_gen_ids_matches / neg_total) if neg_total > 0 else 1.0,
            "text_match_rate": float(neg_text_matches / neg_total) if neg_total > 0 else 1.0,
            "all_exact_match": bool(
                neg_slot_matches == neg_total and neg_gen_ids_matches == neg_total and neg_text_matches == neg_total
            ),
            "details": neg_ctrl_rows,
        },
        "ineligible_prompts": ineligible_prompts,
        "forks": forks,
    }


def score_rcd_v2_forks(
    fork_result: dict[str, Any],
    items_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score F2 v2 forks unrounded at the prompt level using exact CoverageQA rollout normalization."""
    forks = list(fork_result.get("forks") or [])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in forks:
        pid = str(row["prompt_id"])
        item = items_by_id[pid]
        if not item.get("answers"):
            raise ValueError(f"Missing CoverageQA answers for {pid}")
        for branch_key in ("arm_a", "arm_b", "reference"):
            if branch_key not in row:
                continue
            br = row[branch_key]
            raw_src = br.get("raw_text") if br.get("raw_text") is not None else br.get("text")
            txt = strip_generation_text(str(raw_src or ""), "coverageqa").strip()
            br["text"] = txt
            g = match_coverageqa_group(txt, item["answers"], category=item.get("category"))
            g_strict = match_coverageqa_group_strict_symbols(txt, item["answers"], category=item.get("category"))
            br["matched_group"] = g
            br["valid_outcome"] = g is not None
            br["strict_symbol_group"] = g_strict
            br["symbol_sensitive"] = bool(g_strict != g)
        # Score neg_ctrl text group match using the exact same CoverageQA normalization
        neg_src = row.get("neg_ctrl_raw_text") if row.get("neg_ctrl_raw_text") is not None else row.get("neg_ctrl_text")
        neg_txt = strip_generation_text(str(neg_src or ""), "coverageqa").strip()
        row["neg_ctrl_text"] = neg_txt
        row["neg_ctrl_group"] = match_coverageqa_group(neg_txt, item["answers"], category=item.get("category"))
        row["neg_ctrl_group_match"] = bool(row["neg_ctrl_group"] == row["arm_b"]["matched_group"])
        grouped[pid].append(row)

    neg_grp_ok = sum(1 for r in forks if r.get("neg_ctrl_group_match", False))
    neg_info = dict(fork_result.get("negative_control") or {})
    neg_n = int(neg_info.get("n_pairs", len(forks)))
    neg_info["group_match_rate"] = float(neg_grp_ok / neg_n) if neg_n > 0 else 1.0
    neg_info["all_exact_match"] = bool(neg_info.get("all_exact_match", False) and (neg_grp_ok == neg_n))

    per_prompt: dict[str, Any] = {}
    eq_a_list: list[float] = []
    eq_b_list: list[float] = []
    acc_a_list: list[float] = []
    acc_b_list: list[float] = []
    grp_a_list: list[float] = []
    grp_b_list: list[float] = []
    diff_a_list: list[float] = []
    diff_b_list: list[float] = []
    nov_a_list: list[float] = []
    nov_b_list: list[float] = []
    nov_gv_a_list: list[float] = []
    nov_gv_b_list: list[float] = []

    tot_pairs = 0
    tot_subset_chg = 0
    tot_lead_chg = 0
    tot_text_chg = 0
    tot_both_valid = 0
    tot_group_chg_both_valid = 0
    sym_disagreements = 0

    expected_k = int(fork_result.get("k_draws", 8))
    incomplete_draw_prompts: list[dict[str, Any]] = []
    for pid in sorted(grouped):
        draws = grouped[pid]
        n_draws = len(draws)
        draw_set = {int(d.get("draw", -1)) for d in draws}
        if n_draws != expected_k or draw_set != set(range(expected_k)):
            incomplete_draw_prompts.append({
                "prompt_id": pid,
                "n_draws": n_draws,
                "expected_k": expected_k,
            })
        hits_a = [d["arm_a"]["matched_group"] for d in draws if d["arm_a"]["valid_outcome"]]
        hits_b = [d["arm_b"]["matched_group"] for d in draws if d["arm_b"]["valid_outcome"]]
        ref_groups = {d["reference"]["matched_group"] for d in draws if "reference" in d and d["reference"]["valid_outcome"]}
        m = min(len(hits_a), len(hits_b))

        eq_a = float(exact_hypergeometric_expected_groups(hits_a, m))
        eq_b = float(exact_hypergeometric_expected_groups(hits_b, m))
        acc_a = float(len(hits_a) / n_draws)
        acc_b = float(len(hits_b) / n_draws)
        grp_a = float(len(set(hits_a)))
        grp_b = float(len(set(hits_b)))

        eq_a_list.append(eq_a)
        eq_b_list.append(eq_b)
        acc_a_list.append(acc_a)
        acc_b_list.append(acc_b)
        grp_a_list.append(grp_a)
        grp_b_list.append(grp_b)

        diff_a = None
        diff_b = None
        if len(hits_a) >= 2 and len(hits_b) >= 2:
            na, nb = len(hits_a), len(hits_b)
            diff_a = 1.0 - sum(c * (c - 1) for c in Counter(hits_a).values()) / float(na * (na - 1))
            diff_b = 1.0 - sum(c * (c - 1) for c in Counter(hits_b).values()) / float(nb * (nb - 1))
            diff_a_list.append(diff_a)
            diff_b_list.append(diff_b)

        nov_a = sum(1 for g in hits_a if g not in ref_groups) / float(n_draws)
        nov_b = sum(1 for g in hits_b if g not in ref_groups) / float(n_draws)
        nov_a_list.append(nov_a)
        nov_b_list.append(nov_b)

        if hits_a and hits_b:
            nov_gv_a_list.append(sum(1 for g in hits_a if g not in ref_groups) / float(len(hits_a)))
            nov_gv_b_list.append(sum(1 for g in hits_b if g not in ref_groups) / float(len(hits_b)))

        p_sub_chg = 0
        p_txt_chg = 0
        p_bv = 0
        p_gchg = 0
        for d in draws:
            tot_pairs += 1
            if d["arm_a"]["lead_slot"] != d["arm_b"]["lead_slot"]:
                tot_lead_chg += 1
            if d["arm_a"]["slots"] != d["arm_b"]["slots"]:
                tot_subset_chg += 1
                p_sub_chg += 1
            if d["arm_a"]["text"] != d["arm_b"]["text"]:
                tot_text_chg += 1
                p_txt_chg += 1
            if d["arm_a"]["valid_outcome"] and d["arm_b"]["valid_outcome"]:
                tot_both_valid += 1
                p_bv += 1
                if d["arm_a"]["matched_group"] != d["arm_b"]["matched_group"]:
                    tot_group_chg_both_valid += 1
                    p_gchg += 1
            for bk in ("arm_a", "arm_b", "reference"):
                if bk in d and d[bk].get("symbol_sensitive"):
                    sym_disagreements += 1

        per_prompt[pid] = {
            "step": int(draws[0]["step"]),
            "matched_hits": int(m),
            "hits_a": int(len(hits_a)),
            "hits_b": int(len(hits_b)),
            "equal_hit_a": eq_a,
            "equal_hit_b": eq_b,
            "delta_equal_hit": eq_a - eq_b,
            "acc_a": acc_a,
            "acc_b": acc_b,
            "groups_a": int(grp_a),
            "groups_b": int(grp_b),
            "different_given_valid_a": diff_a,
            "different_given_valid_b": diff_b,
            "novel_valid_a": nov_a,
            "novel_valid_b": nov_b,
            "subset_changes": p_sub_chg,
            "text_changes": p_txt_chg,
            "both_valid_pairs": p_bv,
            "group_changes_both_valid": p_gchg,
        }

    n_tot_p = int(fork_result.get("n_prompts_total", len(items_by_id)))
    n_elig_p = len(per_prompt)
    n_m_ge_2 = sum(1 for v in per_prompt.values() if v["matched_hits"] >= 2)

    eq_diff = [a - b for a, b in zip(eq_a_list, eq_b_list)]
    eq_ci = bootstrap_ci(eq_diff, n_boot=5000, seed=42)
    eq_perm = paired_permutation_test(eq_b_list, eq_a_list, n_perm=10000, seed=42)
    ni_acc = paired_non_inferiority_ci(acc_b_list, acc_a_list, margin=-0.03, n_boot=5000, seed=42)
    grp_ci = bootstrap_ci([a - b for a, b in zip(grp_a_list, grp_b_list)], n_boot=5000, seed=42)
    diff_gv_ci = bootstrap_ci([a - b for a, b in zip(diff_a_list, diff_b_list)], n_boot=5000, seed=42) if diff_a_list else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    nov_ci = bootstrap_ci([a - b for a, b in zip(nov_a_list, nov_b_list)], n_boot=5000, seed=42)
    nov_gv_ci = bootstrap_ci([a - b for a, b in zip(nov_gv_a_list, nov_gv_b_list)], n_boot=5000, seed=42) if nov_gv_a_list else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}

    return {
        "n_prompts_total": n_tot_p,
        "n_eligible_prompts": n_elig_p,
        "n_ineligible_prompts": int(fork_result.get("n_ineligible_prompts", n_tot_p - n_elig_p)),
        "eligibility_rate": float(n_elig_p / max(1, n_tot_p)),
        "n_prompts_m_ge_2": int(n_m_ge_2),
        "n_paired_draws": tot_pairs,
        "incomplete_draw_prompts": incomplete_draw_prompts,
        "negative_control": neg_info,
        "symbol_disagreements": sym_disagreements,
        "equal_hit": {
            "mean_arm_a": float(np.mean(eq_a_list)) if eq_a_list else float("nan"),
            "mean_arm_b": float(np.mean(eq_b_list)) if eq_b_list else float("nan"),
            "delta_a_minus_b": float(eq_ci["mean"]),
            "ci95": [float(eq_ci["ci_low"]), float(eq_ci["ci_high"])],
            "p_value": float(eq_perm["p_value"]),
            "n_prompts": len(eq_diff),
        },
        "accuracy": {
            "mean_arm_a": float(np.mean(acc_a_list)) if acc_a_list else float("nan"),
            "mean_arm_b": float(np.mean(acc_b_list)) if acc_b_list else float("nan"),
            "delta_a_minus_b": float(ni_acc["diff_mean"]),
            "ci95": [float(ni_acc["ci_low"]), float(ni_acc["ci_high"])],
            "ni_pass_ci": bool(ni_acc["non_inferior_ci"]),
        },
        "groups": {
            "mean_arm_a": float(np.mean(grp_a_list)) if grp_a_list else float("nan"),
            "mean_arm_b": float(np.mean(grp_b_list)) if grp_b_list else float("nan"),
            "delta_a_minus_b": float(grp_ci["mean"]),
            "ci95": [float(grp_ci["ci_low"]), float(grp_ci["ci_high"])],
        },
        "different_given_valid": {
            "n_common_prompts": len(diff_a_list),
            "mean_arm_a": float(np.mean(diff_a_list)) if diff_a_list else float("nan"),
            "mean_arm_b": float(np.mean(diff_b_list)) if diff_b_list else float("nan"),
            "delta_a_minus_b": float(diff_gv_ci["mean"]),
            "ci95": [float(diff_gv_ci["ci_low"]), float(diff_gv_ci["ci_high"])],
        },
        "novel_valid": {
            "mean_arm_a": float(np.mean(nov_a_list)) if nov_a_list else float("nan"),
            "mean_arm_b": float(np.mean(nov_b_list)) if nov_b_list else float("nan"),
            "delta_a_minus_b": float(nov_ci["mean"]),
            "ci95": [float(nov_ci["ci_low"]), float(nov_ci["ci_high"])],
        },
        "novel_given_valid": {
            "n_common_prompts": len(nov_gv_a_list),
            "mean_arm_a": float(np.mean(nov_gv_a_list)) if nov_gv_a_list else float("nan"),
            "mean_arm_b": float(np.mean(nov_gv_b_list)) if nov_gv_b_list else float("nan"),
            "delta_a_minus_b": float(nov_gv_ci["mean"]),
            "ci95": [float(nov_gv_ci["ci_low"]), float(nov_gv_ci["ci_high"])],
        },
        "change_rates": {
            "n_pairs": tot_pairs,
            "lead_slot_changes": tot_lead_chg,
            "lead_slot_change_rate": float(tot_lead_chg / tot_pairs) if tot_pairs > 0 else 0.0,
            "subset_changes": tot_subset_chg,
            "subset_change_rate": float(tot_subset_chg / tot_pairs) if tot_pairs > 0 else 0.0,
            "text_changes": tot_text_chg,
            "text_change_rate": float(tot_text_chg / tot_pairs) if tot_pairs > 0 else 0.0,
            "both_valid_pairs": tot_both_valid,
            "group_changes_given_both_valid": tot_group_chg_both_valid,
            "group_change_rate_given_both_valid": float(tot_group_chg_both_valid / tot_both_valid) if tot_both_valid > 0 else 0.0,
        },
        "per_prompt": per_prompt,
    }
