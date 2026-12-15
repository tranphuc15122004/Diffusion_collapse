"""Stage II-F Matched-State Replay (F0), Stratified Q_ctrl calibration, and Matched Forks (F2)."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from src.data_utils import decode_ids_clipped_at_stop
from src.llada_sampler import (
    compute_rank_distribution_probs,
    get_num_transfer_tokens,
    sample_candidates_and_rank_stats,
)
from src.rac_sampler import compute_pl_pair_log_probs
from src.rcd_sampler import (
    ROLE_FMT,
    ROLE_LEX,
    ROLE_STOP,
    RoleLookupTable,
    _phase_name,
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


def _role_name(role_id: int) -> str:
    if role_id == ROLE_STOP:
        return "STOP"
    if role_id == ROLE_FMT:
        return "FMT"
    if role_id == ROLE_LEX:
        return "LEX"
    return "MASK"


class Phase2FReplayAccumulator:
    """Evaluate Stage II-F0 policies on matched logits and perform stratified Q_ctrl calibration."""

    CORE_POLICY_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
        ("cp10", {"tau": 0.10, "lam": 0.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("cp15", {"tau": 0.15, "lam": 0.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("cp20", {"tau": 0.20, "lam": 0.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("cp15_add_r18", {"tau": 0.15, "lam": 18.0, "eta": 0.0, "floor_mode": "none", "neighbor_bit": False}),
        ("rcd_sq_02", {"tau": 0.15, "lam": 18.0, "eta": 0.02, "floor_mode": "squared", "neighbor_bit": False}),
        ("rcd_sq_05", {"tau": 0.15, "lam": 18.0, "eta": 0.05, "floor_mode": "squared", "neighbor_bit": False}),
        ("rcd_prop_02", {"tau": 0.15, "lam": 18.0, "eta": 0.02, "floor_mode": "proportional", "neighbor_bit": False}),
        ("rcd_prop_05", {"tau": 0.15, "lam": 18.0, "eta": 0.05, "floor_mode": "proportional", "neighbor_bit": False}),
    )
    NEIGHBOR_POLICY_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
        ("rcd_sq_02_nbr", {"tau": 0.15, "lam": 18.0, "eta": 0.02, "floor_mode": "squared", "neighbor_bit": True}),
        ("rcd_sq_05_nbr", {"tau": 0.15, "lam": 18.0, "eta": 0.05, "floor_mode": "squared", "neighbor_bit": True}),
    )

    def __init__(
        self,
        role_table: RoleLookupTable,
        max_calib_states: int = 2000,
        include_neighbor_bit: bool = False,
    ) -> None:
        self.role_table = role_table
        self.max_calib_states = int(max_calib_states)
        self.include_neighbor_bit = bool(include_neighbor_bit)
        self.policy_specs = (
            self.CORE_POLICY_SPECS + self.NEIGHBOR_POLICY_SPECS
            if include_neighbor_bit
            else self.CORE_POLICY_SPECS
        )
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
            "afull_minus_a1_rcd05": 0.0,
            "tv_exact_vs_add_r18": 0.0,
            "cert_replay_r18": 0.0,
            "tv_exact_vs_add_rcd02": 0.0,
            "cert_replay_rcd02": 0.0,
            "tv_exact_vs_add_rcd05": 0.0,
            "cert_replay_rcd05": 0.0,
        }
        self.deficit_joint: dict[str, dict[str, float]] = {
            b: {"n": 0.0, "deficit_sum": 0.0, "exp_rbar_sum": 0.0, "bind02_sum": 0.0, "bind05_sum": 0.0}
            for b in _DEFICIT_BINS
        }
        # Stratified non-forced calibration pool: stratum (ref_policy, phase) -> list of state dicts
        self._calib_strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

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
        prompt_id: str = "",
        step_idx: int = 0,
        total_steps: int = 1,
        diag_generator: torch.Generator | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        eff_diag_rng = diag_generator if diag_generator is not None else generator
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

        per_policy_out: dict[str, dict[str, Any]] = {}
        for pname, kw in self.policy_specs:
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
                generator=eff_diag_rng,
                tau_ref=0.15,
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

        m02 = per_policy_out["rcd_sq_02"]["metrics"]
        m05 = per_policy_out["rcd_sq_05"]["metrics"]
        phase = _phase_name(step_idx, total_steps)
        for r in range(bsz):
            d_val = float(m02["opp_deficit"][r].item())
            bname = _deficit_bin(d_val)
            jb = self.deficit_joint[bname]
            jb["n"] += 1.0
            jb["deficit_sum"] += d_val
            jb["exp_rbar_sum"] += float(m02["exp_rbar"][r].item())
            jb["bind02_sum"] += 1.0 if bool(m02["binding"][r].item()) else 0.0
            jb["bind05_sum"] += 1.0 if bool(m05["binding"][r].item()) else 0.0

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
            self._calib_strata[(str(ref_policy), phase)].append({
                "m_vec": m_vec,
                "r_vec": r_vec,
                "k_eff": k_eff,
                "prompt_id": str(prompt_id),
                "ref_policy": str(ref_policy),
                "phase": phase,
                "rcd_sq_02_kl": float(m02["kl_vs_cp"][r].item()),
                "rcd_sq_02_rbar": float(m02["exp_rbar"][r].item()),
                "rcd_sq_05_kl": float(m05["kl_vs_cp"][r].item()),
                "rcd_sq_05_rbar": float(m05["exp_rbar"][r].item()),
            })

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

                log_cp15 = (m_d[idx_p] + m_d[idx_q]) / 0.15
                p_cp15 = torch.exp(log_cp15 - torch.logsumexp(log_cp15, dim=0))
                tv_pl_cp = float(0.5 * (p_pl15 - p_cp15).abs().sum().item())

                bef_p = (m_idx[idx_p] < b_r).double()
                bef_q = (m_idx[idx_q] < b_r).double()
                a1 = bef_p * ell_d[idx_p]
                afull = a1 + bef_q * fmt_d[idx_p] * ell_d[idx_q]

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
                q_add_05 = _solve_pair(r_add, 0.05)
                q_ex_05 = _solve_pair(r_ex, 0.05)

                tv_0 = float(0.5 * (q_ex_0 - q_add_0).abs().sum().item())
                cert_0 = min(1.0, 0.5 * math.sqrt(max(0.0, 18.0 * float((q_ex_0 * delta).sum().item()))))
                tv_02 = float(0.5 * (q_ex_02 - q_add_02).abs().sum().item())
                cert_02 = min(1.0, 0.5 * math.sqrt(max(0.0, 18.0 * float((q_ex_02 * delta).sum().item()))))
                tv_05 = float(0.5 * (q_ex_05 - q_add_05).abs().sum().item())
                cert_05 = min(1.0, 0.5 * math.sqrt(max(0.0, 18.0 * float((q_ex_05 * delta).sum().item()))))

                self.pair_sums["n_k2"] += 1.0
                self.pair_sums["tv_pl15_cp15"] += tv_pl_cp
                self.pair_sums["pl15_wall_ms"] += pl_ms
                self.pair_sums["afull_minus_a1_cp15"] += float((p_cp15 * (afull - a1)).sum().item())
                self.pair_sums["afull_minus_a1_rcd02"] += float((q_add_02 * (afull - a1)).sum().item())
                self.pair_sums["afull_minus_a1_rcd05"] += float((q_add_05 * (afull - a1)).sum().item())
                self.pair_sums["tv_exact_vs_add_r18"] += tv_0
                self.pair_sums["cert_replay_r18"] += cert_0
                self.pair_sums["tv_exact_vs_add_rcd02"] += tv_02
                self.pair_sums["cert_replay_rcd02"] += cert_02
                self.pair_sums["tv_exact_vs_add_rcd05"] += tv_05
                self.pair_sums["cert_replay_rcd05"] += cert_05

    def select_stratified_calibration_records(self, max_total: int | None = None) -> list[dict[str, Any]]:
        """Select a balanced, cross-prompt/cross-phase/cross-policy subset of non-forced states."""
        cap = int(max_total) if max_total is not None else self.max_calib_states
        non_empty = sorted((k, v) for k, v in self._calib_strata.items() if v)
        if not non_empty or cap <= 0:
            return []
        total_avail = sum(len(v) for _, v in non_empty)
        if total_avail <= cap:
            out: list[dict[str, Any]] = []
            for _, v in non_empty:
                out.extend(v)
            return out

        # Equal target quota per (ref_policy, phase) stratum with remainder redistribution
        quotas: dict[tuple[str, str], int] = {k: 0 for k, _ in non_empty}
        rem = cap
        avail = {k: len(v) for k, v in non_empty}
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
        for k, records in non_empty:
            q = quotas[k]
            if q <= 0:
                continue
            n = len(records)
            if q >= n:
                selected.extend(records)
            else:
                # Uniformly strided indices cover all prompts chronologically rather than taking only head items
                idxs = sorted({int((i * n) // q) for i in range(q)})
                cursor = 0
                while len(idxs) < q:
                    if cursor not in idxs:
                        idxs.append(cursor)
                    cursor += 1
                idxs.sort()
                for ix in idxs:
                    selected.append(records[ix])
        return selected

    def summary(self, *, run_calib: bool = True) -> dict[str, Any]:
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

        retained = self.select_stratified_calibration_records()
        strata_counts: dict[str, int] = defaultdict(int)
        ref_counts: dict[str, int] = defaultdict(int)
        uniq_prompts: set[str] = set()
        for rec in retained:
            strata_counts[f"{rec['ref_policy']}/{rec['phase']}"] += 1
            ref_counts[rec["ref_policy"]] += 1
            if rec["prompt_id"]:
                uniq_prompts.add(rec["prompt_id"])

        q_ctrl_calib: dict[str, Any] = {}
        if run_calib and retained:
            states = [(r["m_vec"], r["r_vec"], int(r["k_eff"])) for r in retained]
            n_ret = float(len(retained))
            for cand in ("rcd_sq_02", "rcd_sq_05"):
                # Unrounded targets computed strictly on the identical retained non-forced states
                t_kl = sum(float(r[f"{cand}_kl"]) for r in retained) / n_ret
                t_r = sum(float(r[f"{cand}_rbar"]) for r in retained) / n_ret
                res_c = calibrate_unconstrained_control(
                    states,
                    target_kl=t_kl,
                    target_rbar=t_r,
                    tau_ref=0.15,
                )
                res_c["n_calib_states"] = len(retained)
                res_c["n_unique_prompts"] = len(uniq_prompts)
                res_c["ref_policy_counts"] = dict(ref_counts)
                q_ctrl_calib[cand] = res_c

        return {
            "n_row_steps": int(self.n_row_steps),
            "n_calib_states": len(retained),
            "calib_provenance": {
                "n_retained": len(retained),
                "n_unique_prompts": len(uniq_prompts),
                "ref_policy_counts": dict(ref_counts),
                "strata_counts": dict(strata_counts),
            },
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
    """Run Stage II-F2 randomized, exposure-matched continuation forks on real scheduled cardinalities."""
    tbl = role_table.to(model.device)
    mask_id = tbl.mask_token_id if tbl.mask_token_id is not None else int(getattr(model.config, "mask_token_id", 126336))
    shift_logits = (arch == "dream")

    def _forward_gen(x_seq: torch.Tensor, attn_arg: Any) -> torch.Tensor:
        out = model(x_seq, attention_mask=attn_arg, use_cache=False) if arch == "dream" else model(x_seq, attention_mask=attn_arg, use_cache=False)
        lg = out.logits
        if shift_logits:
            lg = torch.cat([lg[:, :1], lg[:, :-1]], dim=1)
        return lg

    forks: list[dict[str, Any]] = []
    eligibility_counts: dict[str, int] = defaultdict(int)
    for pid, ptext in zip(prompt_ids, prompts):
        enc = tokenizer([ptext], return_tensors="pt", padding=True)
        in_ids = enc["input_ids"].to(model.device)
        p_len = in_ids.shape[1]
        x0_canvas = torch.full((1, p_len + max_new_tokens), mask_id, dtype=torch.long, device=model.device)
        x0_canvas[:, :p_len] = in_ids

        # One shared initial forward per prompt (step-0 logits depend only on masked canvas)
        lg0 = _forward_gen(x0_canvas, "full" if arch == "dream" else None)[:, p_len:, :].float()
        if 0 <= mask_id < lg0.shape[-1]:
            lg0[:, :, mask_id] = -torch.inf
        st0 = sample_candidates_and_rank_stats(
            lg0, temperature=temperature, top_p=top_p, rank_temperature=rank_temperature, rank_apply_top_p=False,
        )
        sig0 = compute_rcd_role_signals(st0["sample_probs"], tbl)
        mask0 = torch.ones((1, max_new_tokens), dtype=torch.bool, device=model.device)
        exp0 = compute_rcd_exposure(torch.full((1, max_new_tokens), mask_id, dtype=torch.long, device=model.device), mask0, sig0["e"], sig0["ell"], tbl)
        ell0 = sig0["ell"][0]
        e0 = sig0["e"][0]
        r0 = exp0["r"][0]
        m0 = st0["max_prob"][0]

        if arch == "dream":
            ts = torch.linspace(1.0, 1e-3, steps + 1, device=model.device)
            k0 = min(max_new_tokens, max(1, int(max_new_tokens * (1.0 - float(ts[1] / ts[0])))) if steps > 1 else max_new_tokens)
            llada_sched = None
        else:
            llada_sched = get_num_transfer_tokens(mask0, steps)[0]
            k0 = min(max_new_tokens, int(llada_sched[0].item()))

        # Enumerate eligible exposure-matched intervention pairs per fork type
        lex_slots = [j for j in range(max_new_tokens) if float(ell0[j].item()) > 0.25]
        fill_stop_slots = [j for j in range(max_new_tokens) if float(ell0[j].item()) < 0.10]
        opp_elig = [
            (ia, ib)
            for ia in lex_slots
            for ib in fill_stop_slots
            if ia != ib and abs(float(r0[ia].item()) - float(r0[ib].item())) <= 0.15
        ]
        nbr_elig = []
        if max_new_tokens >= 8:
            nbr_left = [j for j in range(1, max_new_tokens - 1) if float(e0[j].item()) > 0.40 and float(ell0[j - 1].item()) > 0.25]
            far_safe = [j for j in range(max_new_tokens // 2, max_new_tokens) if float(e0[j].item()) > 0.40 and float(ell0[j - 1].item()) < 0.15]
            nbr_elig = [
                (jf, jn)
                for jf in far_safe
                for jn in nbr_left
                if jf != jn and abs(float(r0[jf].item()) - float(r0[jn].item())) <= 0.15
            ]
        term_elig = []
        if max_new_tokens >= 8:
            early_c = [j for j in range(max(1, max_new_tokens // 4)) if float(ell0[j].item()) > 0.25]
            late_e = [j for j in range((3 * max_new_tokens) // 4, max_new_tokens) if float(e0[j].item()) > 0.50]
            term_elig = [(ia, ib) for ia in early_c for ib in late_e if ia != ib]

        for draw_idx in range(k_draws):
            fork_rng = torch.Generator(device="cpu").manual_seed(_fork_slot_seed(seed, pid, draw_idx, -1, 0))
            pairs_to_run: list[tuple[str, int, int, int]] = []
            seen_unordered: set[tuple[int, int]] = set()
            if opp_elig:
                eligibility_counts["opportunity_timing"] += 1
                pick_i = int(torch.randint(len(opp_elig), (1,), generator=fork_rng).item())
                pa, pb = opp_elig[pick_i]
                pairs_to_run.append(("opportunity_timing", pa, pb, len(opp_elig)))
                seen_unordered.add(tuple(sorted((pa, pb))))
            if nbr_elig:
                eligibility_counts["neighbor_exposure"] += 1
                pick_i = int(torch.randint(len(nbr_elig), (1,), generator=fork_rng).item())
                pa, pb = nbr_elig[pick_i]
                pairs_to_run.append(("neighbor_exposure", pa, pb, len(nbr_elig)))
                seen_unordered.add(tuple(sorted((pa, pb))))
            if term_elig:
                dedup_term = [pr for pr in term_elig if tuple(sorted(pr)) not in seen_unordered]
                if dedup_term:
                    eligibility_counts["terminal_conditioning"] += 1
                    pick_i = int(torch.randint(len(dedup_term), (1,), generator=fork_rng).item())
                    pa, pb = dedup_term[pick_i]
                    pairs_to_run.append(("terminal_conditioning", pa, pb, len(dedup_term)))

            for ftype, pos_a, pos_b, n_elig in pairs_to_run:
                # Preserve exact step-0 cardinality k0 by sharing remaining (k0 - 1) companion slots across branches
                companion_slots: list[int] = []
                if k0 > 1:
                    cands = [j for j in torch.argsort(m0, descending=True).tolist() if j not in (pos_a, pos_b)]
                    companion_slots = cands[: k0 - 1]

                branch_outputs: dict[str, dict[str, Any]] = {}
                for bname, first_slot in (("arm_a", pos_a), ("arm_b", pos_b)):
                    xb = x0_canvas.clone()
                    step0_slots = [first_slot, *companion_slots]
                    step0_roles: list[str] = []
                    for s_pos in step0_slots:
                        sg0 = torch.Generator(device=xb.device).manual_seed(_fork_slot_seed(seed, pid, draw_idx, 0, s_pos))
                        pr0 = st0["sample_probs"][0, s_pos]
                        tk0 = torch.multinomial(pr0, num_samples=1, generator=sg0) if temperature > 0.0 else torch.argmax(pr0, keepdim=True)
                        xb[0, p_len + s_pos] = tk0
                        if s_pos == first_slot:
                            r_id = int(tbl.role_ids[int(tk0.item())].item())
                            step0_roles.append(_role_name(r_id))

                    r_chg_step0 = 0.0
                    delta_mean_e_surv = 0.0

                    for step_idx in range(1, steps):
                        mask_gen = (xb[:, p_len:] == mask_id)
                        n_m = int(mask_gen.sum().item())
                        if n_m <= 0:
                            break
                        lg = _forward_gen(xb, "full" if arch == "dream" else None)[:, p_len:, :].float()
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
                            if bool(surv.any().item()):
                                delta_mean_e_surv = float((sig1["e"][0] - e0)[surv].mean().item())

                        if arch == "dream":
                            k_tok = min(n_m, max(1, int(n_m * (1.0 - float(ts[step_idx + 1] / ts[step_idx])))) if step_idx < steps - 1 else n_m)
                        else:
                            k_tok = min(n_m, int(llada_sched[step_idx].item()) if step_idx < steps - 1 else n_m)
                        scores = st["max_prob"][0].masked_fill(~mask_gen[0], -torch.inf)
                        sel = torch.topk(scores, k=k_tok).indices
                        for s_pos in sel.tolist():
                            sg = torch.Generator(device=xb.device).manual_seed(_fork_slot_seed(seed, pid, draw_idx, step_idx, s_pos))
                            pr = st["sample_probs"][0, s_pos]
                            tk = torch.multinomial(pr, num_samples=1, generator=sg) if temperature > 0.0 else torch.argmax(pr, keepdim=True)
                            xb[0, p_len + s_pos] = tk

                    gen_ids_out = xb[0, p_len:].detach().cpu().tolist()
                    txt_out = decode_ids_clipped_at_stop(tokenizer, gen_ids_out, tbl.stop_ids, skip_special_tokens=True)
                    branch_outputs[bname] = {
                        "first_slot": int(first_slot),
                        "k0_used": len(step0_slots),
                        "realized_role_step0": step0_roles[0] if step0_roles else "UNKNOWN",
                        "r0_slot": round(float(r0[first_slot].item()), 5),
                        "r_change_step0": round(r_chg_step0, 5),
                        "delta_mean_e_surv": round(delta_mean_e_surv, 5),
                        "gen_ids": gen_ids_out,
                        "text": txt_out,
                    }

                forks.append({
                    "prompt_id": pid,
                    "draw": draw_idx,
                    "fork_type": ftype,
                    "n_eligible_pairs": int(n_elig),
                    "exposure_diff_init": round(abs(float(r0[pos_a].item()) - float(r0[pos_b].item())), 5),
                    **branch_outputs,
                })

    return {
        "arch": arch,
        "seed": seed,
        "n_forks": len(forks),
        "eligibility_counts": dict(eligibility_counts),
        "forks": forks,
    }
