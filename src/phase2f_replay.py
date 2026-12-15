"""Stage II-F Matched-State Replay (F0), Q_ctrl calibration, and Continuation Forks (F2)."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.llada_sampler import compute_rank_distribution_probs, sample_candidates_and_rank_stats
from src.rac_sampler import compute_pl_pair_log_probs
from src.rcd_sampler import (
    ROLE_LEX,
    ROLE_STOP,
    RoleLookupTable,
    calibrate_unconstrained_control,
    compute_rcd_exposure,
    compute_rcd_role_signals,
    select_rcd_positions_batch,
)


_DEFICIT_BINS = ("zero", "low_le005", "mid_le025", "high_gt025")


def _deficit_bin(val: float) -> str:
    if val <= 1e-12:
        return "zero"
    if val <= 0.05:
        return "low_le005"
    if val <= 0.25:
        return "mid_le025"
    return "high_gt025"


class Phase2FReplayAccumulator:
    """Evaluate all Stage II-F0 policies on identical scheduled logits and calibrate Q_ctrl."""

    POLICY_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
        ("cp10", {"tau": 0.10, "lam": 0.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("cp15", {"tau": 0.15, "lam": 0.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("cp20", {"tau": 0.20, "lam": 0.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("cp15_add_r18", {"tau": 0.15, "lam": 18.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("rcd_sq_02", {"tau": 0.15, "lam": 18.0, "eta": 0.02, "floor_mode": "squared", "neighbor_bit": False}),
        ("rcd_sq_05", {"tau": 0.15, "lam": 18.0, "eta": 0.05, "floor_mode": "squared", "neighbor_bit": False}),
        ("rcd_prop_02", {"tau": 0.15, "lam": 18.0, "eta": 0.02, "floor_mode": "proportional", "neighbor_bit": False}),
        ("rcd_prop_05", {"tau": 0.15, "lam": 18.0, "eta": 0.05, "floor_mode": "proportional", "neighbor_bit": False}),
        ("rcd_sq_02_nbr", {"tau": 0.15, "lam": 18.0, "eta": 0.02, "floor_mode": "squared", "neighbor_bit": True}),
        ("rcd_sq_05_nbr", {"tau": 0.15, "lam": 18.0, "eta": 0.05, "floor_mode": "squared", "neighbor_bit": True}),
    )

    def __init__(self, role_table: RoleLookupTable, max_calib_states: int = 2000) -> None:
        self.role_table = role_table
        self.max_calib_states = int(max_calib_states)
        self.n_row_steps: int = 0
        self.policy_sums: dict[str, dict[str, float]] = defaultdict(
            lambda: {
                "n": 0.0,
                "A_star": 0.0,
                "base_opp": 0.0,
                "achieved_opp": 0.0,
                "opp_deficit": 0.0,
                "binding": 0.0,
                "kl_vs_cp": 0.0,
                "kl_vs_plam": 0.0,
                "tv_vs_plam": 0.0,
                "exp_rbar": 0.0,
                "logit_tv_cert": 0.0,
                "pos0_prob": 0.0,
                "pos1_prob": 0.0,
                "wall_ms": 0.0,
            }
        )
        self.pair_sums: dict[str, float] = {
            "n_k2": 0.0,
            "tv_pl15_cp15": 0.0,
            "pl15_wall_ms": 0.0,
            "afull_minus_a1_cp15": 0.0,
            "afull_minus_a1_rcd02": 0.0,
            "tv_exact_vs_add_r18": 0.0,
            "cert_replay_r18": 0.0,
            "tv_exact_vs_add_rcd02": 0.0,
            "cert_replay_rcd02": 0.0,
        }
        self.deficit_joint: dict[str, dict[str, float]] = {
            b: {"n": 0.0, "deficit_sum": 0.0, "exp_rbar_sum": 0.0, "bind02_sum": 0.0, "bind05_sum": 0.0}
            for b in _DEFICIT_BINS
        }
        self._calib_states: list[tuple[torch.Tensor, torch.Tensor, int]] = []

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
        generator: torch.Generator | None = None,
    ) -> None:
        bsz, seq_len, vocab_n = logits_gen.shape
        k_list = [int(k_per_row)] * bsz if isinstance(k_per_row, int) else [int(v) for v in k_per_row]
        logits_f = logits_gen.float().clone()
        if self.role_table.mask_token_id is not None and 0 <= self.role_table.mask_token_id < vocab_n:
            logits_f[:, :, self.role_table.mask_token_id] = -torch.inf

        sample_probs, rank_probs = compute_rank_distribution_probs(
            logits_f,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=rank_temperature,
            rank_apply_top_p=rank_apply_top_p,
        )
        max_prob = rank_probs.max(dim=-1).values

        # Evaluate all RCD/CP policies in batched GPU calls
        per_policy_out: dict[str, dict[str, Any]] = {}
        for pname, kw in self.POLICY_SPECS:
            out = select_rcd_positions_batch(
                max_prob=max_prob,
                sample_probs=sample_probs,
                gen_tokens=gen_tokens,
                gen_mask=gen_mask,
                role_table=self.role_table,
                k_per_row=k_list,
                tau=kw["tau"],
                lam=kw["lam"],
                eta=kw["eta"],
                floor_mode=kw["floor_mode"],
                neighbor_bit=kw["neighbor_bit"],
                generator=generator,
            )
            per_policy_out[pname] = out
            m = out["metrics"]
            ps = self.policy_sums[pname]
            ps["n"] += float(bsz)
            for key in (
                "A_star", "base_opp", "achieved_opp", "opp_deficit",
                "kl_vs_cp", "kl_vs_plam", "tv_vs_plam", "exp_rbar",
                "logit_tv_cert", "pos0_prob", "pos1_prob",
            ):
                ps[key] += float(m[key].sum().item())
            ps["binding"] += float(m["binding"].float().sum().item())
            ps["wall_ms"] += float(m["wall_ms"])

        self.n_row_steps += bsz

        # Joint (opp_deficit, risk) distribution using rcd_sq_02 / rcd_sq_05 base_opp
        m02 = per_policy_out["rcd_sq_02"]["metrics"]
        m05 = per_policy_out["rcd_sq_05"]["metrics"]
        for r in range(bsz):
            d_val = float(m02["opp_deficit"][r].item())
            bname = _deficit_bin(d_val)
            jb = self.deficit_joint[bname]
            jb["n"] += 1.0
            jb["deficit_sum"] += d_val
            jb["exp_rbar_sum"] += float(m02["exp_rbar"][r].item())
            jb["bind02_sum"] += 1.0 if bool(m02["binding"][r].item()) else 0.0
            jb["bind05_sum"] += 1.0 if bool(m05["binding"][r].item()) else 0.0

        # Exact k==2 pair comparisons: PL15 vs CP15, Exact R vs Additive R_bar, A_full vs A_1
        sig = compute_rcd_role_signals(sample_probs, self.role_table)
        exp = compute_rcd_exposure(gen_tokens, gen_mask, sig["e"], sig["ell"], self.role_table)
        for r in range(bsz):
            mask_r = gen_mask[r].bool()
            n_m = int(mask_r.sum().item())
            k_eff = min(k_list[r], n_m)
            if k_eff <= 0 or k_eff >= n_m:
                continue
            m_vec = max_prob[r][mask_r].detach().cpu()
            r_vec = exp["r"][r][mask_r].detach().cpu()
            if len(self._calib_states) < self.max_calib_states:
                self._calib_states.append((m_vec, r_vec, k_eff))

            if k_eff == 2:
                m_idx = torch.where(mask_r)[0]
                m_d = max_prob[r, m_idx].double()
                e_d = sig["e"][r, m_idx].double()
                ell_d = sig["ell"][r, m_idx].double()
                fmt_d = sig["fmt"][r, m_idx].double()
                r_d = exp["r"][r, m_idx].double()
                b_r = int(exp["boundary_pos"][r].item())

                t_pl0 = time.perf_counter()
                lw_pl = (m_d / 0.15).clamp(-80.0, 80.0)
                idx_p, idx_q, log_pl15 = compute_pl_pair_log_probs(lw_pl)
                pl_ms = (time.perf_counter() - t_pl0) * 1000.0
                p_pl15 = torch.exp(log_pl15 - torch.logsumexp(log_pl15, dim=0))

                # CP15 exact pair probs
                log_cp15 = (m_d[idx_p] + m_d[idx_q]) / 0.15
                p_cp15 = torch.exp(log_cp15 - torch.logsumexp(log_cp15, dim=0))
                tv_pl_cp = float(0.5 * (p_pl15 - p_cp15).abs().sum().item())

                # A1 and A_full on pairs (idx_p < idx_q)
                bef_p = (m_idx[idx_p] < b_r).double()
                bef_q = (m_idx[idx_q] < b_r).double()
                a1 = bef_p * ell_d[idx_p]
                afull = a1 + bef_q * fmt_d[idx_p] * ell_d[idx_q]

                # Additive R_bar vs Exact R on pairs
                r_add = r_d[idx_p] + r_d[idx_q]
                r_ex = r_d[idx_p] + (1.0 - e_d[idx_p]) * r_d[idx_q]
                delta = (r_add - r_ex).clamp_min(0.0)

                def _solve_pair(r_cost: torch.Tensor, eta_val: float) -> torch.Tensor:
                    base = log_cp15 - 18.0 * r_cost
                    p0 = torch.exp(base - torch.logsumexp(base, dim=0))
                    a_st = float(a1.max().item())
                    if a_st <= 0.0 or eta_val <= 0.0:
                        return p0
                    targ = eta_val * (a_st ** 2)
                    if float((p0 * a1).sum().item()) >= targ - 1e-13:
                        return p0
                    lo, hi = 0.0, 1.0
                    while float((F.softmax(base + hi * a1, dim=0) * a1).sum().item()) < targ and hi < 1e8:
                        hi *= 2.0
                    for _ in range(50):
                        mid = 0.5 * (lo + hi)
                        if float((F.softmax(base + mid * a1, dim=0) * a1).sum().item()) < targ:
                            lo = mid
                        else:
                            hi = mid
                    return F.softmax(base + 0.5 * (lo + hi) * a1, dim=0)

                q_add_0 = _solve_pair(r_add, 0.0)
                q_ex_0 = _solve_pair(r_ex, 0.0)
                q_add_02 = _solve_pair(r_add, 0.02)
                q_ex_02 = _solve_pair(r_ex, 0.02)

                tv_0 = float(0.5 * (q_ex_0 - q_add_0).abs().sum().item())
                cert_0 = min(1.0, 0.5 * math.sqrt(max(0.0, 18.0 * float((q_ex_0 * delta).sum().item()))))
                tv_02 = float(0.5 * (q_ex_02 - q_add_02).abs().sum().item())
                cert_02 = min(1.0, 0.5 * math.sqrt(max(0.0, 18.0 * float((q_ex_02 * delta).sum().item()))))

                gap_cp = float((p_cp15 * (afull - a1)).sum().item())
                gap_02 = float((q_add_02 * (afull - a1)).sum().item())

                self.pair_sums["n_k2"] += 1.0
                self.pair_sums["tv_pl15_cp15"] += tv_pl_cp
                self.pair_sums["pl15_wall_ms"] += pl_ms
                self.pair_sums["afull_minus_a1_cp15"] += gap_cp
                self.pair_sums["afull_minus_a1_rcd02"] += gap_02
                self.pair_sums["tv_exact_vs_add_r18"] += tv_0
                self.pair_sums["cert_replay_r18"] += cert_0
                self.pair_sums["tv_exact_vs_add_rcd02"] += tv_02
                self.pair_sums["cert_replay_rcd02"] += cert_02

    def summary(self) -> dict[str, Any]:
        policies_out: dict[str, Any] = {}
        for pname, ps in self.policy_sums.items():
            d = max(1.0, ps["n"])
            policies_out[pname] = {
                "n_row_steps": int(ps["n"]),
                **{
                    k: round(ps[k] / d, 6)
                    for k in (
                        "A_star", "base_opp", "achieved_opp", "opp_deficit",
                        "binding", "kl_vs_cp", "kl_vs_plam", "tv_vs_plam",
                        "exp_rbar", "logit_tv_cert", "pos0_prob", "pos1_prob", "wall_ms",
                    )
                },
            }

        dk2 = max(1.0, self.pair_sums["n_k2"])
        pair_out = {
            "n_k2_states": int(self.pair_sums["n_k2"]),
            **{k: round(v / dk2, 6) for k, v in self.pair_sums.items() if k != "n_k2"},
        }

        joint_out: dict[str, Any] = {}
        for bname, jb in self.deficit_joint.items():
            dn = max(1.0, jb["n"])
            joint_out[bname] = {
                "n_states": int(jb["n"]),
                "frac": round(jb["n"] / max(1.0, float(self.n_row_steps)), 5),
                "mean_deficit": round(jb["deficit_sum"] / dn, 5) if jb["n"] else 0.0,
                "mean_exp_rbar": round(jb["exp_rbar_sum"] / dn, 5) if jb["n"] else 0.0,
                "bind_rate_02": round(jb["bind02_sum"] / dn, 5) if jb["n"] else 0.0,
                "bind_rate_05": round(jb["bind05_sum"] / dn, 5) if jb["n"] else 0.0,
            }

        # Calibrate Q_ctrl against both RCD-02 and RCD-05 on recorded states
        q_ctrl_calib: dict[str, Any] = {}
        for cand in ("rcd_sq_02", "rcd_sq_05"):
            if cand in policies_out and self._calib_states:
                q_ctrl_calib[cand] = calibrate_unconstrained_control(
                    self._calib_states,
                    target_kl=policies_out[cand]["kl_vs_cp"],
                    target_rbar=policies_out[cand]["exp_rbar"],
                    tau_ref=0.15,
                )

        return {
            "n_row_steps": int(self.n_row_steps),
            "n_calib_states": len(self._calib_states),
            "policies": policies_out,
            "k2_pair_diagnostics": pair_out,
            "deficit_joint_distribution": joint_out,
            "q_ctrl_calibration": q_ctrl_calib,
        }


def _fork_slot_seed(seed: int, prompt_id: str, draw_idx: int, step_idx: int, slot: int) -> int:
    payload = f"{int(seed)}|{prompt_id}|{int(draw_idx)}|{int(step_idx)}|{int(slot)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


@torch.no_grad()
def run_stage2f_forks(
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
    k_draws: int = 4,
    temperature: float = 0.6,
    top_p: float = 0.95,
    rank_temperature: float = 0.6,
) -> dict[str, Any]:
    """Run Stage II-F2 coupled continuation forks (timing, left-neighbor delay, terminal EOS vs content)."""
    tbl = role_table.to(model.device)
    mask_id = tbl.mask_token_id if tbl.mask_token_id is not None else int(getattr(model.config, "mask_token_id", 126336))
    shift_logits = (arch == "dream")
    use_ass = False

    def _forward_gen(x_seq: torch.Tensor, attn_arg: Any, tok_idx: Any) -> torch.Tensor:
        out = model(x_seq, attention_mask=attn_arg, tok_idx=tok_idx) if arch == "dream" else model(x_seq, attention_mask=attn_arg, use_cache=False)
        lg = out.logits
        if shift_logits:
            lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
        return lg

    forks: list[dict[str, Any]] = []
    for pid, ptext in zip(prompt_ids, prompts):
        enc = tokenizer([ptext], return_tensors="pt", padding=True)
        in_ids = enc["input_ids"].to(model.device)
        p_len = in_ids.shape[1]
        for draw_idx in range(k_draws):
            x0_canvas = torch.full((1, p_len + max_new_tokens), mask_id, dtype=torch.long, device=model.device)
            x0_canvas[:, :p_len] = in_ids
            lg0 = _forward_gen(x0_canvas, "full" if arch == "dream" else None, None)[:, p_len:, :].float()
            if 0 <= mask_id < lg0.shape[-1]:
                lg0[:, :, mask_id] = -torch.inf
            st0 = sample_candidates_and_rank_stats(
                lg0, temperature=temperature, top_p=top_p, rank_temperature=rank_temperature, rank_apply_top_p=False,
            )
            sig0 = compute_rcd_role_signals(st0["sample_probs"], tbl)
            ell0 = sig0["ell"][0]
            e0 = sig0["e"][0]
            m0 = st0["max_prob"][0]

            # Identify candidate step-0 intervention pairs (a vs b) on the 3 F2 fork types
            # 1) Opportunity timing: top lexical slot vs top stop/filler slot
            # 2) Neighbor exposure: stop at j>=1 with unresolved lex left neighbor j-1 vs safer filler/distant stop
            # 3) Terminal conditioning: early distant EOS vs early content slot
            lex_idx = int(torch.argmax(ell0).item())
            stop_idx = int(torch.argmax(e0).item())
            pairs_to_run: list[tuple[str, int, int]] = []
            if float(ell0[lex_idx].item()) > 0.25 and float(e0[stop_idx].item()) > 0.50 and lex_idx != stop_idx:
                pairs_to_run.append(("opportunity_timing", lex_idx, stop_idx))
            if max_new_tokens >= 8:
                # Neighbor: stop at pos 1..6 when pos-1 has high ell vs trailing stop at last pos
                best_nbr = None
                best_score = -1.0
                for j in range(1, min(12, max_new_tokens - 1)):
                    sc = float((e0[j] * ell0[j - 1]).item())
                    if sc > best_score:
                        best_score = sc
                        best_nbr = j
                far_stop = max_new_tokens - 1
                if best_nbr is not None and best_score > 0.10 and best_nbr != far_stop:
                    pairs_to_run.append(("neighbor_exposure", far_stop, best_nbr))
                if float(ell0[0].item()) > 0.25 and float(e0[far_stop].item()) > 0.50:
                    pairs_to_run.append(("terminal_conditioning", 0, far_stop))

            for ftype, pos_a, pos_b in pairs_to_run:
                branch_outputs: dict[str, dict[str, Any]] = {}
                for bname, first_slot in (("arm_a", pos_a), ("arm_b", pos_b)):
                    # Coupled per-(prompt, draw, step, abs_slot) token & position RNG streams
                    xb = x0_canvas.clone()
                    # Step 0 forced 1-slot commit at first_slot with identical slot-coupled token draw
                    slot_gen = torch.Generator(device=xb.device).manual_seed(_fork_slot_seed(seed, pid, draw_idx, 0, first_slot))
                    tok0 = torch.multinomial(st0["sample_probs"][0, first_slot], num_samples=1, generator=slot_gen) if temperature > 0.0 else torch.argmax(st0["sample_probs"][0, first_slot], keepdim=True)
                    xb[0, p_len + first_slot] = tok0
                    r_chg_step0 = 0.0

                    # Run remaining steps under deterministic Strict TPP continuation
                    ts = torch.linspace(1.0, 1e-3, steps + 1, device=xb.device)
                    for step_idx in range(1, steps):
                        mask_gen = (xb[:, p_len:] == mask_id)
                        n_m = int(mask_gen.sum().item())
                        if n_m <= 0:
                            break
                        lg = _forward_gen(xb, "full" if arch == "dream" else None, None)[:, p_len:, :].float()
                        if 0 <= mask_id < lg.shape[-1]:
                            lg[:, :, mask_id] = -torch.inf
                        st = sample_candidates_and_rank_stats(
                            lg, temperature=temperature, top_p=top_p, rank_temperature=rank_temperature, rank_apply_top_p=False,
                        )
                        if step_idx == 1:
                            sig1 = compute_rcd_role_signals(st["sample_probs"], tbl)
                            exp1 = compute_rcd_exposure(xb[:, p_len:], mask_gen, sig1["e"], sig1["ell"], tbl)
                            b1 = int(exp1["boundary_pos"][0].item())
                            surv = mask_gen[0] & (torch.arange(max_new_tokens, device=xb.device) < b1)
                            r_chg_step0 = float(((sig1["ell"][0] - ell0) * surv.float()).sum().item())

                        if arch == "dream":
                            k_tok = min(n_m, max(1, int(n_m * (1.0 - float(ts[step_idx + 1] / ts[step_idx])))) if step_idx < steps - 1 else n_m)
                        else:
                            per_s = max(1, max_new_tokens // steps)
                            k_tok = min(n_m, per_s if step_idx < steps - 1 else n_m)
                        scores = st["max_prob"][0].masked_fill(~mask_gen[0], -torch.inf)
                        sel = torch.topk(scores, k=k_tok).indices
                        for s_pos in sel.tolist():
                            sg = torch.Generator(device=xb.device).manual_seed(_fork_slot_seed(seed, pid, draw_idx, step_idx, s_pos))
                            pr = st["sample_probs"][0, s_pos]
                            tk = torch.multinomial(pr, num_samples=1, generator=sg) if temperature > 0.0 else torch.argmax(pr, keepdim=True)
                            xb[0, p_len + s_pos] = tk

                    gen_ids_out = xb[0, p_len:].detach().cpu().tolist()
                    txt_out = tokenizer.decode(gen_ids_out, skip_special_tokens=False)
                    branch_outputs[bname] = {
                        "first_slot": int(first_slot),
                        "r_change_step0": round(r_chg_step0, 5),
                        "gen_ids": gen_ids_out,
                        "text": txt_out,
                    }

                forks.append({
                    "prompt_id": pid,
                    "draw": draw_idx,
                    "fork_type": ftype,
                    **branch_outputs,
                })

    return {"arch": arch, "seed": seed, "n_forks": len(forks), "forks": forks}
