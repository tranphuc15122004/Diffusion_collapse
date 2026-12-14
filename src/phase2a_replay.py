"""Stage II Phase II-A Kernel Replay Accumulator (12 policies, zero extra forwards).

Evaluates DCR/LCR, Strict TPP baselines, faithful TLC, RAC ablations (U-only, R-only,
Full across PL05 / PL15 / Midrank15 / Stability), and Content-Conditioned Inclusion
Calibration on identical canvas states `z_t` using pre-top-p ranking (`rank_apply_top_p=False`).
"""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import torch

from src.llada_sampler import _solver_phase, compute_rank_distribution_probs
from src.rac_sampler import (
    compute_boundary_pos,
    compute_stop_content_signals,
    evaluate_inclusion_calibration,
    evaluate_rac_subset_policy,
    select_tlc_faithful,
)


PHASE2A_POLICIES = (
    "lcr_det",
    "strict_tpp_det",
    "strict_tpp_pl05",
    "strict_tpp_pl20",
    "tlc_tpos20",
    "rac_u_only_pl05",
    "rac_r_only_pl05",
    "rac_full_pl05",
    "rac_full_pl15",
    "rac_full_midrank",
    "rac_full_midrank_stab",
    "inclusion_calib",
)


def _bucket_prob_3way(p: float) -> str:
    if p <= 0.30:
        return "tail_le03"
    if p <= 0.70:
        return "mid_03_07"
    return "head_gt07"


def _new_phase_dict() -> dict[str, Any]:
    return {
        "n_steps": 0,
        "stop_budget_sum": 0.0,
        "dt_vs_stpp_total_sum": 0.0,
        "dt_vs_stpp_content_sum": 0.0,
        "dt_vs_stpp_stop_sum": 0.0,
        "content_cond_steps": 0,
        "content_cond_dt_total_sum": 0.0,
        "content_cond_dt_content_sum": 0.0,
        "boundary_eos_events": 0,
        "tail_content_sampled": 0,
        "tail_content_selected": 0,
        "visible_tail_content_selected": 0,
    }


def _new_policy_dict() -> dict[str, Any]:
    return {
        "buckets": {
            (is_s, pb): [0, 0]
            for is_s in ("stop", "content")
            for pb in ("tail_le03", "mid_03_07", "head_gt07")
        },
        "by_phase": {ph: _new_phase_dict() for ph in ("early", "mid", "late")},
        "n_steps": 0,
        "n_dist_evals": 0,
        "stop_budget_sum": 0.0,
        "dt_vs_stpp_total_sum": 0.0,
        "dt_vs_stpp_content_sum": 0.0,
        "dt_vs_stpp_stop_sum": 0.0,
        "content_cond_steps": 0,
        "content_cond_dt_total_sum": 0.0,
        "content_cond_dt_content_sum": 0.0,
        "boundary_eos_events": 0,
        "tail_content_sampled": 0,
        "tail_content_selected": 0,
        "visible_tail_content_selected": 0,
        "expected_content_commits_sum": 0.0,
        "expected_visible_content_commits_sum": 0.0,
        "expected_boundary_risk_sum": 0.0,
        "expected_u_sum": 0.0,
        "policy_kl_vs_q0_sum": 0.0,
        "ess_sum": 0.0,
        "exact_steps": 0,
        "chosen_tau_sum": 0.0,
        "wall_ms_sum": 0.0,
    }


class Phase2AReplayAccumulator:
    """Aggregates counterfactual kernel, boundary, and A2 proxy diagnostics."""

    def __init__(self, stop_token_ids: Sequence[int]) -> None:
        self.stop_ids = tuple(sorted({int(s) for s in stop_token_ids}))
        self.stats: dict[str, dict[str, Any]] = {pol: _new_policy_dict() for pol in PHASE2A_POLICIES}
        self.peak_vram_gb: float = 0.0
        # A2 proxy accumulators (per step-phase)
        self.a2_traces: dict[str, dict[str, float]] = {
            "early": {
                "n_obs": 0.0,
                "content_entropy_bits_sum": 0.0,
                "top2_margin_sum": 0.0,
                "mean_w_sum": 0.0,
                "max_w_sum": 0.0,
                "mean_b_stab_sum": 0.0,
                "mean_eos_mass_sum": 0.0,
                "mean_stab_sum": 0.0,
            },
            "mid": {
                "n_obs": 0.0,
                "content_entropy_bits_sum": 0.0,
                "top2_margin_sum": 0.0,
                "mean_w_sum": 0.0,
                "max_w_sum": 0.0,
                "mean_b_stab_sum": 0.0,
                "mean_eos_mass_sum": 0.0,
                "mean_stab_sum": 0.0,
            },
        }
        self.first_boundary_steps: dict[int, int] = {}

    def merge_from(self, other: "Phase2AReplayAccumulator") -> None:
        self.peak_vram_gb = max(self.peak_vram_gb, other.peak_vram_gb)
        for pol, p_src in other.stats.items():
            p_dst = self.stats[pol]
            for k_int in ("n_steps", "n_dist_evals", "content_cond_steps", "boundary_eos_events",
                          "tail_content_sampled", "tail_content_selected", "visible_tail_content_selected", "exact_steps"):
                p_dst[k_int] += p_src[k_int]
            for k_flt in (
                "stop_budget_sum", "dt_vs_stpp_total_sum", "dt_vs_stpp_content_sum", "dt_vs_stpp_stop_sum",
                "content_cond_dt_total_sum", "content_cond_dt_content_sum", "expected_content_commits_sum",
                "expected_visible_content_commits_sum", "expected_boundary_risk_sum", "expected_u_sum",
                "policy_kl_vs_q0_sum", "ess_sum", "chosen_tau_sum", "wall_ms_sum",
            ):
                p_dst[k_flt] += p_src[k_flt]
            for b_k, b_v in p_src["buckets"].items():
                p_dst["buckets"][b_k][0] += b_v[0]
                p_dst["buckets"][b_k][1] += b_v[1]
            for ph_k, ph_src in p_src["by_phase"].items():
                ph_dst = p_dst["by_phase"][ph_k]
                for fk, fv in ph_src.items():
                    ph_dst[fk] += fv

    @staticmethod
    def _decompose_swap(
        sel_set: set[int],
        ref_set: set[int],
        stop_flags: list[bool],
        k_tok: int,
    ) -> tuple[float, float, float]:
        if k_tok <= 0:
            return 0.0, 0.0, 0.0
        m = k_tok - len(sel_set & ref_set)
        out_stop = sum(1 for p in (ref_set - sel_set) if stop_flags[p])
        in_stop = sum(1 for p in (sel_set - ref_set) if stop_flags[p])
        pure_stop = min(out_stop, in_stop)
        cont = m - pure_stop
        return m / float(k_tok), cont / float(k_tok), pure_stop / float(k_tok)

    @torch.no_grad()
    def record_step(
        self,
        logits_gen: torch.Tensor,
        gen_tokens: torch.Tensor,
        gen_mask: torch.Tensor,
        k_per_row: Sequence[int] | int,
        *,
        step_idx: int,
        total_steps: int,
        temperature: float = 0.6,
        top_p: float = 0.95,
        n_candidate_resamples: int = 8,
        prev_content_probs: list[torch.Tensor | None] | None = None,
        generator: torch.Generator | None = None,
        beta: float = 6.0,
        lam: float = 1.0,
    ) -> list[torch.Tensor]:
        """Evaluate all 12 policies on identical `(logits_gen, gen_tokens, gen_mask)` and return updated `content_probs`."""
        bsz, seq_len, vocab_n = logits_gen.shape
        k_list = [int(k_per_row)] * bsz if isinstance(k_per_row, int) else [int(v) for v in k_per_row]

        logits_f = logits_gen.float()
        sample_probs, rank_probs_post = compute_rank_distribution_probs(
            logits_f,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=temperature if temperature > 0.0 else None,
            rank_apply_top_p=True,
        )
        _, rank_probs_pre = compute_rank_distribution_probs(
            logits_f,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=temperature if temperature > 0.0 else None,
            rank_apply_top_p=False,
        )
        max_prob_stpp = rank_probs_pre.max(dim=-1).values
        phase = _solver_phase(int(step_idx), int(total_steps))
        stop_set = set(self.stop_ids)
        flat_sample = sample_probs.reshape(-1, vocab_n)

        # Precompute per-row signals & Subset Distributions ONCE per step (x0-independent)
        next_prev_r: list[torch.Tensor] = []
        row_prep: list[dict[str, Any] | None] = []
        for r in range(bsz):
            prev_r = prev_content_probs[r] if (prev_content_probs is not None and r < len(prev_content_probs)) else None
            sig = compute_stop_content_signals(rank_probs_pre[r], self.stop_ids, prev_content_probs=prev_r)
            next_prev_r.append(sig["content_probs"])

            mask_r = gen_mask[r].bool()
            b_pos = compute_boundary_pos(gen_tokens[r], mask_r, self.stop_ids)
            if r not in self.first_boundary_steps and b_pos < seq_len:
                self.first_boundary_steps[r] = int(step_idx)

            # A2 prompt-early/mid proxy traces over pos 0..7 masked slots
            if phase in ("early", "mid"):
                prefix_end = min(8, seq_len)
                pmask = mask_r[:prefix_end]
                if bool(torch.any(pmask)):
                    tr = self.a2_traces[phase]
                    tr["n_obs"] += 1.0
                    tr["content_entropy_bits_sum"] += float(sig["content_entropy_bits"][:prefix_end][pmask].mean().item())
                    tr["top2_margin_sum"] += float(sig["top2_margin"][:prefix_end][pmask].mean().item())
                    w_sub = sig["w"][:prefix_end][pmask]
                    tr["mean_w_sum"] += float(w_sub.mean().item())
                    tr["max_w_sum"] += float(w_sub.max().item())
                    tr["mean_b_stab_sum"] += float(sig["b_stab"][:prefix_end][pmask].mean().item())
                    tr["mean_eos_mass_sum"] += float(sig["e"][:prefix_end][pmask].mean().item())
                    tr["mean_stab_sum"] += float(sig["s_stab"][:prefix_end][pmask].mean().item())

            n_m = int(mask_r.sum().item())
            k_tok = min(k_list[r], n_m)
            if k_tok <= 0 or n_m <= k_tok:
                row_prep.append(None)
                continue

            m_idx = torch.where(mask_r)[0]
            stpp_m = max_prob_stpp[r][m_idx].float()
            sel_stpp_det = set(m_idx[torch.topk(stpp_m, k=k_tok).indices].detach().cpu().tolist())

            prep_policies: dict[str, dict[str, Any]] = {}

            def _timed_rac(pname: str, **kw: Any) -> None:
                t_s = time.perf_counter()
                res = evaluate_rac_subset_policy(
                    max_prob_stpp[r], sig["e"], sig["c"], kw.pop("w_vec", sig["w"]),
                    mask_r, b_pos, k_tok, generator=generator, prepare_only=True, **kw,
                )
                dt_ms = (time.perf_counter() - t_s) * 1000.0
                res["wall_ms"] = dt_ms
                res["chosen_tau"] = float("nan")
                prep_policies[pname] = res

            _timed_rac("strict_tpp_pl05", prior_mode="pl05", beta=0.0, lam=0.0, use_u=False, use_r=False)
            _timed_rac("rac_u_only_pl05", prior_mode="pl05", beta=beta, lam=lam, use_u=True, use_r=False)
            _timed_rac("rac_r_only_pl05", prior_mode="pl05", beta=beta, lam=lam, use_u=False, use_r=True)
            _timed_rac("rac_full_pl05", prior_mode="pl05", beta=beta, lam=lam, use_u=True, use_r=True)
            _timed_rac("rac_full_pl15", prior_mode="pl15", beta=beta, lam=lam, use_u=True, use_r=True)
            _timed_rac("rac_full_midrank", prior_mode="midrank15", beta=beta, lam=lam, use_u=True, use_r=True)
            _timed_rac("rac_full_midrank_stab", prior_mode="midrank15", beta=beta, lam=lam, use_u=True, use_r=True, w_vec=sig["b_stab"])

            t_ic = time.perf_counter()
            ic_res = evaluate_inclusion_calibration(
                max_prob_stpp[r], sig["e"], sig["c"], sig["b_stab"],
                mask_r, b_pos, k_tok, generator=generator, prepare_only=True,
            )
            ic_res["wall_ms"] = (time.perf_counter() - t_ic) * 1000.0
            prep_policies["inclusion_calib"] = ic_res

            # Deterministic & non-RAC baselines expected metrics via exact k=2 or sampled stats
            # Record one dist eval per row for policies with distribution summaries
            for pname, res in prep_policies.items():
                ps = self.stats[pname]
                ps["n_dist_evals"] += 1
                ps["expected_content_commits_sum"] += float(res["expected_content_commits"])
                ps["expected_visible_content_commits_sum"] += float(res["expected_visible_content_commits"])
                ps["expected_boundary_risk_sum"] += float(res["expected_r"])
                ps["expected_u_sum"] += float(res["expected_u"])
                ps["policy_kl_vs_q0_sum"] += float(res["policy_kl_vs_q0"])
                ps["ess_sum"] += float(res["ess"])
                ps["exact_steps"] += 1 if res["is_exact"] else 0
                if not math.isnan(res["chosen_tau"]):
                    ps["chosen_tau_sum"] += float(res["chosen_tau"])
                ps["wall_ms_sum"] += float(res["wall_ms"])

            # Also compute analytical expected boundary risk/content commits for Det & PL20 via exact k=2 evaluator
            in_A = (m_idx < b_pos).double()
            e_m = sig["e"][m_idx].double()
            c_m = sig["c"][m_idx].double()
            c_A = c_m * in_A
            c_tot = c_A.sum()
            s_right = torch.flip(torch.cumsum(torch.flip(c_A, dims=[0]), dim=0), dims=[0]) - c_A

            # Strict Det analytical U/R/vis_c
            det_local = torch.sort(torch.topk(stpp_m, k=k_tok).indices).values
            e_sub = e_m[det_local]
            surv_det = torch.ones((k_tok,), dtype=torch.float64, device=m_idx.device)
            if k_tok > 1:
                surv_det[1:] = torch.cumprod((1.0 - e_sub[:-1]).clamp_min(0.0), dim=0)
            det_r = float(((surv_det * e_sub * s_right[det_local]).sum() / (1e-6 + c_tot)).item()) if float(c_tot.item()) > 1e-8 else 0.0
            det_u = float((sig["w"][m_idx][det_local].double() * in_A[det_local] * surv_det).mean().item())
            det_c = float(c_m[det_local].sum().item())
            det_vis_c = float((c_A[det_local] * surv_det).sum().item())

            ps_det = self.stats["strict_tpp_det"]
            ps_det["n_dist_evals"] += 1
            ps_det["expected_content_commits_sum"] += det_c
            ps_det["expected_visible_content_commits_sum"] += det_vis_c
            ps_det["expected_boundary_risk_sum"] += det_r
            ps_det["expected_u_sum"] += det_u
            ps_det["ess_sum"] += 1.0
            ps_det["exact_steps"] += 1

            # Shared helper for PL baselines (`strict_tpp_pl20` & `tlc_tpos20`)
            from src.rac_sampler import compute_pl_pair_log_probs

            def _record_pl_baseline(pol_name: str, lw_vec: torch.Tensor) -> Any:
                t_b = time.perf_counter()
                if k_tok == 2:
                    idx_p, idx_q, log_qb = compute_pl_pair_log_probs(lw_vec)
                    qb = torch.exp(log_qb)
                    ep = e_m[idx_p]
                    ub = 0.5 * ((sig["w"][m_idx].double() * in_A)[idx_p] + (1.0 - ep) * (sig["w"][m_idx].double() * in_A)[idx_q])
                    rb = ((ep * s_right[idx_p] + (1.0 - ep) * e_m[idx_q] * s_right[idx_q]) / (1e-6 + c_tot)) if float(c_tot.item()) > 1e-8 else torch.zeros_like(ep)
                    pib = torch.zeros((n_m,), dtype=torch.float64, device=m_idx.device)
                    pib.index_add_(0, idx_p, qb)
                    pib.index_add_(0, idx_q, qb)
                    vpib = torch.zeros((n_m,), dtype=torch.float64, device=m_idx.device)
                    vpib.index_add_(0, idx_p, qb * in_A[idx_p])
                    vpib.index_add_(0, idx_q, qb * (1.0 - ep) * in_A[idx_q])
                    exp_vals = (float((pib * c_m).sum().item()), float((vpib * c_m).sum().item()), float((qb * rb).sum().item()), float((qb * ub).sum().item()), float((1.0 / (qb * qb).sum().clamp_min(1e-15)).item()), 1)

                    def _draw_b(gen: torch.Generator | None = None, _q: torch.Tensor = qb, _ip: torch.Tensor = idx_p, _iq: torch.Tensor = idx_q, _m: torch.Tensor = m_idx) -> torch.Tensor:
                        pick = int(torch.multinomial(_q, 1, generator=gen).item()) if gen is not None else int(torch.multinomial(_q, 1).item())
                        return torch.stack((_m[_ip[pick]], _m[_iq[pick]]))
                else:
                    pb_vec = torch.softmax(lw_vec - lw_vec.max(), dim=-1).clamp_min(1e-12)
                    pb_vec = pb_vec / pb_vec.sum()
                    exp_vals = (det_c, det_vis_c, det_r, det_u, 1.0, 0)

                    def _draw_b(gen: torch.Generator | None = None, _p: torch.Tensor = pb_vec, _k: int = k_tok, _m: torch.Tensor = m_idx) -> torch.Tensor:
                        pick = torch.multinomial(_p, _k, replacement=False, generator=gen) if gen is not None else torch.multinomial(_p, _k, replacement=False)
                        return _m[pick]

                b_ms = (time.perf_counter() - t_b) * 1000.0
                ps_b = self.stats[pol_name]
                ps_b["n_dist_evals"] += 1
                ps_b["expected_content_commits_sum"] += exp_vals[0]
                ps_b["expected_visible_content_commits_sum"] += exp_vals[1]
                ps_b["expected_boundary_risk_sum"] += exp_vals[2]
                ps_b["expected_u_sum"] += exp_vals[3]
                ps_b["ess_sum"] += exp_vals[4]
                ps_b["exact_steps"] += exp_vals[5]
                ps_b["wall_ms_sum"] += b_ms
                return _draw_b

            draw_pl20 = _record_pl_baseline("strict_tpp_pl20", stpp_m.double() / 0.20)
            draw_tlc = _record_pl_baseline("tlc_tpos20", torch.log(stpp_m.double().clamp_min(1e-12)) / 0.20)

            row_prep.append({
                "m_idx": m_idx,
                "m_idx_cpu": m_idx.detach().cpu().tolist(),
                "k_tok": k_tok,
                "b_pos": b_pos,
                "sel_stpp_det": sel_stpp_det,
                "stpp_m": stpp_m,
                "e_m": e_m,
                "c_m": c_m,
                "w_vis_m": sig["w"][m_idx].double() * in_A,
                "c_A": c_A,
                "s_right": s_right,
                "c_tot": c_tot,
                "prep_policies": prep_policies,
                "draw_pl20": draw_pl20,
                "draw_tlc": draw_tlc,
            })

        # Candidate x0 resample loop
        for _ in range(max(1, int(n_candidate_resamples))):
            if temperature > 0.0:
                sampled_flat = torch.multinomial(flat_sample, num_samples=1, generator=generator).squeeze(-1)
                x0 = sampled_flat.view(bsz, seq_len)
            else:
                x0 = torch.argmax(sample_probs, dim=-1)
            chosen_sample = torch.gather(sample_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
            chosen_rank_post = torch.gather(rank_probs_post, -1, x0.unsqueeze(-1)).squeeze(-1)

            for r in range(bsz):
                rp = row_prep[r]
                if rp is None:
                    continue
                m_idx = rp["m_idx"]
                m_idx_cpu = rp["m_idx_cpu"]
                k_tok = rp["k_tok"]
                b_pos = rp["b_pos"]
                sel_stpp_det = rp["sel_stpp_det"]
                stpp_m = rp["stpp_m"]

                x0_list = x0[r].detach().cpu().tolist()
                stop_flags = [int(tok) in stop_set for tok in x0_list]
                p_samp_list = chosen_sample[r].detach().float().cpu().tolist()
                det_has_content = any(not stop_flags[p] for p in sel_stpp_det)

                lcr_m = chosen_rank_post[r][m_idx].float()
                lcr_local = torch.sort(torch.topk(lcr_m, k=k_tok).indices).values
                sel_lcr_det = set(m_idx[lcr_local].detach().cpu().tolist())
                # Record realized LCR expected metrics per resample
                e_sub_l = rp["e_m"][lcr_local]
                surv_l = torch.ones((k_tok,), dtype=torch.float64, device=m_idx.device)
                if k_tok > 1:
                    surv_l[1:] = torch.cumprod((1.0 - e_sub_l[:-1]).clamp_min(0.0), dim=0)
                ps_lcr = self.stats["lcr_det"]
                ps_lcr["n_dist_evals"] += 1
                ps_lcr["expected_content_commits_sum"] += float(rp["c_m"][lcr_local].sum().item())
                ps_lcr["expected_visible_content_commits_sum"] += float((rp["c_A"][lcr_local] * surv_l).sum().item())
                if float(rp["c_tot"].item()) > 1e-8:
                    ps_lcr["expected_boundary_risk_sum"] += float(((surv_l * e_sub_l * rp["s_right"][lcr_local]).sum() / (1e-6 + rp["c_tot"])).item())
                ps_lcr["expected_u_sum"] += float((rp["w_vis_m"][lcr_local] * surv_l).mean().item())
                ps_lcr["ess_sum"] += 1.0
                ps_lcr["exact_steps"] += 1

                sel_tlc = set(rp["draw_tlc"](generator).detach().cpu().tolist())
                sel_pl20 = set(rp["draw_pl20"](generator).detach().cpu().tolist())

                selections: dict[str, set[int]] = {
                    "lcr_det": sel_lcr_det,
                    "strict_tpp_det": sel_stpp_det,
                    "strict_tpp_pl20": sel_pl20,
                    "tlc_tpos20": sel_tlc,
                }
                for pname, pres in rp["prep_policies"].items():
                    selections[pname] = set(pres["draw_sample"](generator).detach().cpu().tolist())

                for pol, sel_set in selections.items():
                    ps = self.stats[pol]
                    ph = ps["by_phase"][phase]
                    ps["n_steps"] += 1
                    ph["n_steps"] += 1

                    stop_sh = sum(1 for p in sel_set if stop_flags[p]) / float(k_tok)
                    ps["stop_budget_sum"] += stop_sh
                    ph["stop_budget_sum"] += stop_sh

                    dt_tot, dt_cont, dt_stop = self._decompose_swap(sel_set, sel_stpp_det, stop_flags, k_tok)
                    ps["dt_vs_stpp_total_sum"] += dt_tot
                    ps["dt_vs_stpp_content_sum"] += dt_cont
                    ps["dt_vs_stpp_stop_sum"] += dt_stop
                    ph["dt_vs_stpp_total_sum"] += dt_tot
                    ph["dt_vs_stpp_content_sum"] += dt_cont
                    ph["dt_vs_stpp_stop_sum"] += dt_stop

                    if det_has_content:
                        ps["content_cond_steps"] += 1
                        ps["content_cond_dt_total_sum"] += dt_tot
                        ps["content_cond_dt_content_sum"] += dt_cont
                        ph["content_cond_steps"] += 1
                        ph["content_cond_dt_total_sum"] += dt_tot
                        ph["content_cond_dt_content_sum"] += dt_cont

                    new_stops = [p for p in sel_set if stop_flags[p]]
                    b_next = min([b_pos] + new_stops) if new_stops else b_pos
                    if b_next < b_pos:
                        ps["boundary_eos_events"] += 1
                        ph["boundary_eos_events"] += 1

                    for p in m_idx_cpu:
                        is_s = "stop" if stop_flags[p] else "content"
                        pb = _bucket_prob_3way(p_samp_list[p])
                        rec = ps["buckets"][(is_s, pb)]
                        rec[0] += 1
                        in_sel = p in sel_set
                        if in_sel:
                            rec[1] += 1
                        if is_s == "content" and pb == "tail_le03":
                            ps["tail_content_sampled"] += 1
                            ph["tail_content_sampled"] += 1
                            if in_sel:
                                ps["tail_content_selected"] += 1
                                ph["tail_content_selected"] += 1
                                if p < b_next:
                                    ps["visible_tail_content_selected"] += 1
                                    ph["visible_tail_content_selected"] += 1

        if torch.cuda.is_available() and logits_gen.device.type == "cuda":
            self.peak_vram_gb = max(
                self.peak_vram_gb,
                float(torch.cuda.max_memory_allocated(logits_gen.device) / 1e9),
            )
        return next_prev_r

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for pol, ps in self.stats.items():
            n = max(1, int(ps["n_steps"]))
            nd = max(1, int(ps["n_dist_evals"]))
            nc = int(ps["content_cond_steps"])
            acc_table: dict[str, dict[str, Any]] = {}
            cont_sampled = 0
            cont_selected = 0
            cont_sampled_bins: list[int] = []
            cont_selected_bins: list[int] = []
            for is_s in ("content", "stop"):
                for pb in ("tail_le03", "mid_03_07", "head_gt07"):
                    ns, nsel = ps["buckets"][(is_s, pb)]
                    acc_table[f"{is_s}_{pb}"] = {
                        "n_sampled": int(ns),
                        "n_selected": int(nsel),
                        "a_hat": (nsel / float(ns)) if ns > 0 else float("nan"),
                    }
                    if is_s == "content":
                        cont_sampled += ns
                        cont_selected += nsel
                        cont_sampled_bins.append(ns)
                        cont_selected_bins.append(nsel)

            kl_cont = 0.0
            if cont_sampled > 0 and cont_selected > 0:
                eps = 1e-6
                q = [(s + eps) / (cont_sampled + 3 * eps) for s in cont_sampled_bins]
                p = [(c + eps) / (cont_selected + 3 * eps) for c in cont_selected_bins]
                kl_cont = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0.0 and qi > 0.0)

            ts = int(ps["tail_content_sampled"])
            phase_out: dict[str, Any] = {}
            for ph, phs in ps["by_phase"].items():
                pn = int(phs["n_steps"])
                dpn = max(1, pn)
                pnc = int(phs["content_cond_steps"])
                pts = int(phs["tail_content_sampled"])
                phase_out[ph] = {
                    "n_steps": pn,
                    "stop_budget_share": round(phs["stop_budget_sum"] / dpn, 4) if pn else float("nan"),
                    "dt_vs_stpp_total": round(phs["dt_vs_stpp_total_sum"] / dpn, 4) if pn else float("nan"),
                    "dt_vs_stpp_content": round(phs["dt_vs_stpp_content_sum"] / dpn, 4) if pn else float("nan"),
                    "dt_vs_stpp_stop": round(phs["dt_vs_stpp_stop_sum"] / dpn, 4) if pn else float("nan"),
                    "content_cond_dt_total": round(phs["content_cond_dt_total_sum"] / pnc, 4) if pnc else float("nan"),
                    "boundary_eos_event_rate": round(phs["boundary_eos_events"] / dpn, 4) if pn else float("nan"),
                    "tail_content_a_hat": (phs["tail_content_selected"] / float(pts)) if pts > 0 else float("nan"),
                    "visible_tail_acceptance": (phs["visible_tail_content_selected"] / float(pts)) if pts > 0 else float("nan"),
                    "tail_content_n_sampled": pts,
                }

            out[pol] = {
                "n_steps": int(ps["n_steps"]),
                "n_dist_evals": int(ps["n_dist_evals"]),
                "stop_budget_share": round(ps["stop_budget_sum"] / n, 4),
                "dt_vs_stpp_total": round(ps["dt_vs_stpp_total_sum"] / n, 4),
                "dt_vs_stpp_content": round(ps["dt_vs_stpp_content_sum"] / n, 4),
                "dt_vs_stpp_stop": round(ps["dt_vs_stpp_stop_sum"] / n, 4),
                "content_cond_steps": nc,
                "content_cond_dt_total": round(ps["content_cond_dt_total_sum"] / nc, 4) if nc else float("nan"),
                "content_cond_dt_content": round(ps["content_cond_dt_content_sum"] / nc, 4) if nc else float("nan"),
                "boundary_eos_event_rate": round(ps["boundary_eos_events"] / n, 4),
                "tail_content_a_hat": (ps["tail_content_selected"] / float(ts)) if ts > 0 else float("nan"),
                "visible_tail_acceptance": (ps["visible_tail_content_selected"] / float(ts)) if ts > 0 else float("nan"),
                "kl_commit_vs_sample_content_3bin": round(float(kl_cont), 5),
                "expected_content_commits": round(ps["expected_content_commits_sum"] / nd, 4) if ps["n_dist_evals"] else float("nan"),
                "expected_visible_content_commits": round(ps["expected_visible_content_commits_sum"] / nd, 4) if ps["n_dist_evals"] else float("nan"),
                "expected_boundary_risk": round(ps["expected_boundary_risk_sum"] / nd, 4) if ps["n_dist_evals"] else float("nan"),
                "expected_u": round(ps["expected_u_sum"] / nd, 4) if ps["n_dist_evals"] else float("nan"),
                "policy_kl_vs_q0": round(ps["policy_kl_vs_q0_sum"] / nd, 4) if ps["n_dist_evals"] else float("nan"),
                "mean_ess": round(ps["ess_sum"] / nd, 2) if ps["n_dist_evals"] else float("nan"),
                "exact_step_frac": round(ps["exact_steps"] / nd, 4) if ps["n_dist_evals"] else float("nan"),
                "mean_chosen_tau": round(ps["chosen_tau_sum"] / nd, 4) if pol == "inclusion_calib" and ps["n_dist_evals"] else float("nan"),
                "policy_wall_ms": round(ps["wall_ms_sum"] / nd, 3) if ps["n_dist_evals"] else 0.0,
                "buckets": acc_table,
                "by_phase": phase_out,
            }
        return out

    def a2_summary(self, total_steps: int, n_rows: int = 4) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ph in ("early", "mid"):
            tr = self.a2_traces[ph]
            d = max(1.0, tr["n_obs"])
            out[ph] = {
                "n_obs": int(tr["n_obs"]),
                "content_entropy_bits": round(tr["content_entropy_bits_sum"] / d, 4) if tr["n_obs"] else float("nan"),
                "top2_margin": round(tr["top2_margin_sum"] / d, 4) if tr["n_obs"] else float("nan"),
                "mean_w": round(tr["mean_w_sum"] / d, 4) if tr["n_obs"] else float("nan"),
                "max_w": round(tr["max_w_sum"] / d, 4) if tr["n_obs"] else float("nan"),
                "mean_b_stab": round(tr["mean_b_stab_sum"] / d, 4) if tr["n_obs"] else float("nan"),
                "mean_eos_mass": round(tr["mean_eos_mass_sum"] / d, 4) if tr["n_obs"] else float("nan"),
                "mean_stab": round(tr["mean_stab_sum"] / d, 4) if tr["n_obs"] else float("nan"),
            }
        b_steps = [self.first_boundary_steps.get(r, total_steps) for r in range(max(1, int(n_rows)))]
        out["first_boundary_step_mean"] = round(sum(b_steps) / float(len(b_steps)), 2)
        return out
