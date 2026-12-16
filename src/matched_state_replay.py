"""Matched-state counterfactual commitment kernel replay (zero extra model forwards).

Given identical canvas states z_t, logits, and candidate draws x0^(m) ~ p_sample(. | z_t),
evaluates LCR, Strict TPP, Plackett-Luce order exploration, and EOSER side by side to
quantify empirical acceptance a_hat(B | z_t), token-stratum KL distortion, stop-budget
capture, and decomposed content vs stop displacement (d_t_content vs d_t_stop).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.llada_sampler import _solver_phase, compute_rank_distribution_probs
from src.ws5_samplers import apply_eoser_confidence_scaling


REPLAY_POLICIES = (
    "lcr_det",
    "lcr_pl20",
    "strict_tpp_det",
    "strict_tpp_pl20",
    "eoser04_det",
)


def _bucket_prob_3way(p: float) -> str:
    if p <= 0.30:
        return "tail_le03"
    if p <= 0.70:
        return "mid_03_07"
    return "head_gt07"


class MatchedStateReplayAccumulator:
    """Aggregates matched-state counterfactual diagnostics across steps and prompts."""

    def __init__(self, stop_token_ids: Sequence[int], *, rank_mode: str = "legacy") -> None:
        if rank_mode not in {"legacy", "pre", "post"}:
            raise ValueError(f"Unknown replay rank mode: {rank_mode}")
        self.rank_mode = rank_mode
        self.stop_ids = tuple(int(s) for s in stop_token_ids)
        self.stats: dict[str, dict[str, Any]] = {}
        for pol in REPLAY_POLICIES:
            self.stats[pol] = {
                "buckets": {
                    (is_s, pb): [0, 0]
                    for is_s in ("stop", "content")
                    for pb in ("tail_le03", "mid_03_07", "head_gt07")
                },
                "by_phase": {
                    ph: {
                        "n_steps": 0,
                        "stop_budget_sum": 0.0,
                        "dt_vs_stpp_total_sum": 0.0,
                        "dt_vs_stpp_content_sum": 0.0,
                        "dt_vs_stpp_stop_sum": 0.0,
                        "dt_vs_own_total_sum": 0.0,
                        "dt_vs_own_content_sum": 0.0,
                        "dt_vs_own_stop_sum": 0.0,
                        "tail_content_sampled": 0,
                        "tail_content_selected": 0,
                    }
                    for ph in ("early", "mid", "late")
                },
                "n_steps": 0,
                "stop_budget_sum": 0.0,
                "dt_vs_stpp_total_sum": 0.0,
                "dt_vs_stpp_content_sum": 0.0,
                "dt_vs_stpp_stop_sum": 0.0,
                "dt_vs_own_total_sum": 0.0,
                "dt_vs_own_content_sum": 0.0,
                "dt_vs_own_stop_sum": 0.0,
            }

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
        gen_mask: torch.Tensor,
        k_per_row: Sequence[int] | int,
        *,
        step_idx: int,
        total_steps: int,
        temperature: float = 0.6,
        top_p: float = 0.95,
        alg_temp: float = 0.20,
        n_candidate_resamples: int = 8,
        generator: torch.Generator | None = None,
    ) -> None:
        """Evaluate all 5 counterfactual commitment policies on identical `(logits_gen, gen_mask)`."""
        bsz, seq_len, vocab_n = logits_gen.shape
        if isinstance(k_per_row, int):
            k_list = [int(k_per_row)] * bsz
        else:
            k_list = [int(v) for v in k_per_row]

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
        # Legacy compares post-top-p LCR against pre-top-p TPP.
        stpp_probs = rank_probs_post if self.rank_mode == "post" else rank_probs_pre
        lcr_probs = rank_probs_pre if self.rank_mode == "pre" else rank_probs_post
        max_prob_stpp = stpp_probs.max(dim=-1).values
        phase = _solver_phase(int(step_idx), int(total_steps))
        stop_set = set(self.stop_ids)
        flat_sample = sample_probs.reshape(-1, vocab_n)

        for _ in range(max(1, int(n_candidate_resamples))):
            if temperature > 0.0:
                sampled_flat = torch.multinomial(flat_sample, num_samples=1, generator=generator).squeeze(-1)
                x0 = sampled_flat.view(bsz, seq_len)
            else:
                x0 = torch.argmax(sample_probs, dim=-1)

            chosen_sample = torch.gather(sample_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
            chosen_rank = torch.gather(lcr_probs, -1, x0.unsqueeze(-1)).squeeze(-1)
            eoser_scores = apply_eoser_confidence_scaling(
                scores=chosen_rank,
                x0=x0,
                stop_token_ids=self.stop_ids,
                step_idx=step_idx,
                total_steps=total_steps,
                min_gamma=0.4,
                max_gamma=1.0,
                mode="linear",
                score_space="prob",
            )

            for r in range(bsz):
                mask_r = gen_mask[r].bool()
                n_m = int(mask_r.sum().item())
                k_tok = min(k_list[r], n_m)
                if k_tok <= 0 or n_m <= k_tok:
                    continue
                m_idx = torch.where(mask_r)[0]
                x0_list = x0[r].detach().cpu().tolist()
                stop_flags = [int(tok) in stop_set for tok in x0_list]
                p_samp_list = chosen_sample[r].detach().float().cpu().tolist()
                m_idx_cpu = m_idx.detach().cpu().tolist()

                # Deterministic reference sets
                lcr_m = chosen_rank[r][m_idx].float()
                stpp_m = max_prob_stpp[r][m_idx].float()
                eos_m = eoser_scores[r][m_idx].float()

                sel_lcr_det = set(m_idx[torch.topk(lcr_m, k=k_tok).indices].detach().cpu().tolist())
                sel_stpp_det = set(m_idx[torch.topk(stpp_m, k=k_tok).indices].detach().cpu().tolist())
                sel_eoser_det = set(m_idx[torch.topk(eos_m, k=k_tok).indices].detach().cpu().tolist())

                p_lcr = torch.softmax(lcr_m / float(alg_temp), dim=-1).clamp_min(1e-12)
                p_lcr = p_lcr / p_lcr.sum()
                pick_lcr = torch.multinomial(p_lcr, num_samples=k_tok, replacement=False, generator=generator)
                sel_lcr_pl = set(m_idx[pick_lcr].detach().cpu().tolist())

                p_stpp = torch.softmax(stpp_m / float(alg_temp), dim=-1).clamp_min(1e-12)
                p_stpp = p_stpp / p_stpp.sum()
                pick_stpp = torch.multinomial(p_stpp, num_samples=k_tok, replacement=False, generator=generator)
                sel_stpp_pl = set(m_idx[pick_stpp].detach().cpu().tolist())

                selections = {
                    "lcr_det": (sel_lcr_det, sel_lcr_det),
                    "lcr_pl20": (sel_lcr_pl, sel_lcr_det),
                    "strict_tpp_det": (sel_stpp_det, sel_stpp_det),
                    "strict_tpp_pl20": (sel_stpp_pl, sel_stpp_det),
                    "eoser04_det": (sel_eoser_det, sel_eoser_det),
                }

                for pol, (sel_set, own_det_set) in selections.items():
                    ps = self.stats[pol]
                    ph = ps["by_phase"][phase]
                    ps["n_steps"] += 1
                    ph["n_steps"] += 1

                    stop_sh = sum(1 for p in sel_set if stop_flags[p]) / float(k_tok)
                    ps["stop_budget_sum"] += stop_sh
                    ph["stop_budget_sum"] += stop_sh

                    dt_s_tot, dt_s_cont, dt_s_stop = self._decompose_swap(sel_set, sel_stpp_det, stop_flags, k_tok)
                    dt_o_tot, dt_o_cont, dt_o_stop = self._decompose_swap(sel_set, own_det_set, stop_flags, k_tok)

                    ps["dt_vs_stpp_total_sum"] += dt_s_tot
                    ps["dt_vs_stpp_content_sum"] += dt_s_cont
                    ps["dt_vs_stpp_stop_sum"] += dt_s_stop
                    ps["dt_vs_own_total_sum"] += dt_o_tot
                    ps["dt_vs_own_content_sum"] += dt_o_cont
                    ps["dt_vs_own_stop_sum"] += dt_o_stop

                    ph["dt_vs_stpp_total_sum"] += dt_s_tot
                    ph["dt_vs_stpp_content_sum"] += dt_s_cont
                    ph["dt_vs_stpp_stop_sum"] += dt_s_stop
                    ph["dt_vs_own_total_sum"] += dt_o_tot
                    ph["dt_vs_own_content_sum"] += dt_o_cont
                    ph["dt_vs_own_stop_sum"] += dt_o_stop

                    for p in m_idx_cpu:
                        is_s = "stop" if stop_flags[p] else "content"
                        pb = _bucket_prob_3way(p_samp_list[p])
                        rec = ps["buckets"][(is_s, pb)]
                        rec[0] += 1
                        if p in sel_set:
                            rec[1] += 1
                        if is_s == "content" and pb == "tail_le03":
                            ph["tail_content_sampled"] += 1
                            if p in sel_set:
                                ph["tail_content_selected"] += 1

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for pol, ps in self.stats.items():
            n = max(1, int(ps["n_steps"]))
            acc_table: dict[str, dict[str, Any]] = {}
            cont_sampled = 0
            cont_selected = 0
            cont_sampled_bins: list[int] = []
            cont_selected_bins: list[int] = []
            for is_s in ("content", "stop"):
                for pb in ("tail_le03", "mid_03_07", "head_gt07"):
                    ns, nsel = ps["buckets"][(is_s, pb)]
                    key = f"{is_s}_{pb}"
                    acc_table[key] = {
                        "n_sampled": int(ns),
                        "n_selected": int(nsel),
                        "a_hat": (nsel / float(ns)) if ns > 0 else float("nan"),
                    }
                    if is_s == "content":
                        cont_sampled += ns
                        cont_selected += nsel
                        cont_sampled_bins.append(ns)
                        cont_selected_bins.append(nsel)

            # Empirical KL(p_commit || p_sample) across the 3 content probability strata
            kl_cont = 0.0
            if cont_sampled > 0 and cont_selected > 0:
                eps = 1e-6
                q = [(s + eps) / (cont_sampled + 3 * eps) for s in cont_sampled_bins]
                p = [(c + eps) / (cont_selected + 3 * eps) for c in cont_selected_bins]
                kl_cont = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q) if pi > 0.0 and qi > 0.0)

            phase_out: dict[str, Any] = {}
            for ph, phs in ps["by_phase"].items():
                pn = int(phs["n_steps"])
                d_pn = max(1, pn)
                ts, tc = phs["tail_content_sampled"], phs["tail_content_selected"]
                phase_out[ph] = {
                    "n_steps": pn,
                    "stop_budget_share": round(phs["stop_budget_sum"] / d_pn, 4) if pn else float("nan"),
                    "dt_vs_stpp_total": round(phs["dt_vs_stpp_total_sum"] / d_pn, 4) if pn else float("nan"),
                    "dt_vs_stpp_content": round(phs["dt_vs_stpp_content_sum"] / d_pn, 4) if pn else float("nan"),
                    "dt_vs_stpp_stop": round(phs["dt_vs_stpp_stop_sum"] / d_pn, 4) if pn else float("nan"),
                    "dt_vs_own_content": round(phs["dt_vs_own_content_sum"] / d_pn, 4) if pn else float("nan"),
                    "tail_content_a_hat": (tc / float(ts)) if ts > 0 else float("nan"),
                    "tail_content_n_sampled": int(ts),
                }

            out[pol] = {
                "n_steps": int(ps["n_steps"]),
                "stop_budget_share": round(ps["stop_budget_sum"] / n, 4),
                "dt_vs_stpp_total": round(ps["dt_vs_stpp_total_sum"] / n, 4),
                "dt_vs_stpp_content": round(ps["dt_vs_stpp_content_sum"] / n, 4),
                "dt_vs_stpp_stop": round(ps["dt_vs_stpp_stop_sum"] / n, 4),
                "dt_vs_own_total": round(ps["dt_vs_own_total_sum"] / n, 4),
                "dt_vs_own_content": round(ps["dt_vs_own_content_sum"] / n, 4),
                "dt_vs_own_stop": round(ps["dt_vs_own_stop_sum"] / n, 4),
                "kl_commit_vs_sample_content_3bin": round(float(kl_cont), 5),
                "buckets": acc_table,
                "by_phase": phase_out,
            }
        return out
