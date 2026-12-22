"""Offline F0 replay, Q_ctrl_pcd calibration, unbiased multi-companion V_ab probe,
and F2 coupled continuation forks for PCD v0.3 (14_PCD_METHOD_SPEC.md §§14–15).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import spearmanr
import torch

from src.data_utils import decode_ids_clipped_at_stop, strip_generation_text
from src.llada_sampler import compute_rank_distribution_probs, get_num_transfer_tokens
from src.metrics.stats import bootstrap_ci
from src.pcd_sampler import (
    FOUR_MODES,
    PCD_VERSION,
    PCDConfig,
    PCDHistoryBuffer,
    _dp_group_table_and_risk,
    _logaddexp,
    _sample_from_dp_table,
    estimate_conditional_contrast,
    select_pcd_positions_batch,
    select_top2_lex_ids,
)
from src.rcd_sampler import (
    RoleLookupTable,
    _phase_name,
    calibrate_unconstrained_control,
    compute_rcd_exposure,
    compute_rcd_role_signals,
)
from src.rcd_v2_replay import (
    _build_qctrl_batches,
    _eval_qctrl_batches,
    _fork_slot_seed,
    _role_name,
    compute_v2_step_budget,
    evaluate_qctrl_matching_residuals,
    score_rcd_v2_forks,
)


def _w_bucket(w_val: float, delay_eligible: bool, skip_reason: str) -> str:
    if not delay_eligible:
        return "ineligible"
    if w_val <= 0.0:
        return f"zero_{skip_reason}" if skip_reason in ("efit_exceeded", "gamma_too_small", "below_noise_radius") else "zero_other"
    if w_val < 0.02:
        return "low"
    if w_val < 0.10:
        return "mid"
    return "high"


class PCDReplayAccumulator:
    """Streaming F0 replay accumulator collecting PCD funnel, Q_ctrl records, and V_probe states."""

    def __init__(self, *, config: PCDConfig | None = None, max_probe_pool_per_bucket: int = 120) -> None:
        self.config = config if config is not None else PCDConfig()
        self.max_probe_pool_per_bucket = int(max_probe_pool_per_bucket)
        self.total_steps = 0
        self.total_trajectories = 0
        self.trajectories_with_delay = 0
        self.trajectories_with_floor = 0
        self.trajectories_with_event_c = 0
        self.trajectories_with_event_c_q = 0
        self.total_p_ref_trajectories = 0
        self.p_ref_trajectories_with_event_c = 0
        self.ref_policies_seen: set[str] = set()
        self.skip_reasons: Counter[str] = Counter()
        self.phase_stats: dict[str, dict[str, Any]] = {
            ph: {
                "n_steps": 0,
                "floor_active": 0,
                "delay_eligible": 0,
                "delay_active": 0,
                "event_C_active": 0,
                "sum_w": 0.0,
                "sum_d": 0.0,
                "sum_kl_floor": 0.0,
                "sum_kl_delay": 0.0,
                "sum_kl_vs_p0": 0.0,
                "sum_kl_vs_cp": 0.0,
                "sum_exp_rbar_q": 0.0,
                "sum_exp_rexact_q": 0.0,
            }
            for ph in ("early", "mid", "late")
        }
        self.qctrl_records: list[dict[str, Any]] = []
        self.probe_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._seen_bucket_counts: Counter[str] = Counter()

    def add_trajectory_step(
        self,
        *,
        prompt_id: str,
        ref_policy: str,
        step_idx: int,
        total_steps: int,
        canvas_row: torch.Tensor,
        p_len: int,
        max_prob_row: torch.Tensor,
        sample_probs_row: torch.Tensor,
        gen_mask_row: torch.Tensor,
        role_table: RoleLookupTable,
        k_eff: int,
        history_buffer: PCDHistoryBuffer,
        pcd_out: dict[str, Any],
        rng_reservoir: np.random.Generator,
        include_in_qctrl: bool = True,
        selected_c_override: bool | None = None,
    ) -> None:
        self.total_steps += 1
        self.ref_policies_seen.add(str(ref_policy))
        reason = str(pcd_out["skip_reasons"][0])
        self.skip_reasons[reason] += 1
        m = pcd_out["metrics"]
        ph = _phase_name(step_idx, total_steps)
        ps = self.phase_stats[ph]
        ps["n_steps"] += 1
        f_act = bool(m["floor_active"][0].item())
        d_elig = bool(m["delay_eligible"][0].item())
        d_act = bool(m["delay_active"][0].item())
        sel_c = bool(selected_c_override) if selected_c_override is not None else bool(m["selected_C"][0].item())
        w_val = float(m["w"][0].item())
        d_val = float(m["d"][0].item())
        kl_fl = float(m["kl_floor"][0].item())
        kl_dl = float(m["kl_delay"][0].item())
        kl_p0 = float(m["kl_vs_p0"][0].item())
        kl_cp = float(m["kl_vs_cp"][0].item())
        exp_rbar = float(m["exp_rbar_Q"][0].item())
        exp_rexact = float(m["exp_D_Q"][0].item())

        ps["floor_active"] += int(f_act)
        ps["delay_eligible"] += int(d_elig)
        ps["delay_active"] += int(d_act)
        c_active = d_val > 0.0 if "d1" in m else d_act
        ps["event_C_active"] += int(c_active and sel_c)
        ps["sum_w"] += w_val
        ps["sum_d"] += d_val
        ps["sum_kl_floor"] += kl_fl
        ps["sum_kl_delay"] += kl_dl
        ps["sum_kl_vs_p0"] += kl_p0
        ps["sum_kl_vs_cp"] += kl_cp
        ps["sum_exp_rbar_q"] += exp_rbar
        ps["sum_exp_rexact_q"] += exp_rexact

        n_m = int(gen_mask_row.sum().item())
        if include_in_qctrl and 1 <= k_eff < n_m:
            mask_pos = torch.where(gen_mask_row)[0]
            m_vec_t = max_prob_row[mask_pos].detach().double().cpu()
            r_vec_t = pcd_out["r"][0, mask_pos].detach().double().cpu()
            e_vec_t = pcd_out["e"][0, mask_pos].detach().double().cpu()
            ell_vec_t = pcd_out["ell"][0, mask_pos].detach().double().cpu()
            b_pos_val = int(pcd_out["boundary_pos"][0].item())
            a_vec_t = torch.where(mask_pos.cpu() < b_pos_val, ell_vec_t, torch.zeros_like(ell_vec_t))
            self.qctrl_records.append(
                {
                    "prompt_id": str(prompt_id),
                    "ref_policy": str(ref_policy),
                    "step_idx": int(step_idx),
                    "phase": ph,
                    "k_eff": int(k_eff),
                    "m_vec": m_vec_t,
                    "r_vec": r_vec_t,
                    "e_vec": e_vec_t,
                    "ell_vec": ell_vec_t,
                    "a_vec": a_vec_t,
                    "v2_kl_vs_cp": kl_cp,
                    "v2_exp_rbar": exp_rbar,
                    "v2_exp_rexact": exp_rexact,
                }
            )

        abs_l = int(m["lead_L"][0].item())
        abs_r = int(m["right_R"][0].item())
        if d_elig and abs_l >= 0 and abs_r >= 0:
            role_ids_np = role_table.role_ids.detach().cpu().numpy()
            cur_entry = history_buffer._rows[0][-1] if history_buffer._rows[0] else None
            if cur_entry is not None:
                l_ids, l_probs = cur_entry.sparse_probs.get(
                    abs_l, (np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float64))
                )
                top2 = select_top2_lex_ids(l_ids, l_probs, role_ids_np)
                if top2 is not None:
                    id_a, id_b, p_a, p_b = top2
                    win = history_buffer.get_consecutive_window(
                        row_idx=0,
                        cur_step_idx=int(step_idx),
                        cur_block_index=0,
                        left_pos=abs_l,
                        right_pos=abs_r,
                        max_len=self.config.history_len,
                    )
                    delta_hat_dict: dict[int, float] = {}
                    has_delta_hat = False
                    w_shuf = 0.0
                    r_vol = 0.0
                    if len(win) >= self.config.min_history:
                        est_main = estimate_conditional_contrast(
                            window=win,
                            left_pos=abs_l,
                            right_pos=abs_r,
                            id_a=id_a,
                            id_b=id_b,
                            p_a=p_a,
                            p_b=p_b,
                            cfg=self.config,
                            return_vector=True,
                        )
                        has_delta_hat = bool(est_main.get("has_delta_hat", False))
                        delta_hat_dict = dict(est_main.get("delta_hat_sparse") or {})
                        shuf_cfg = replace(self.config, signal_mode="history_shuffled")
                        est_shuf = estimate_conditional_contrast(
                            window=win,
                            left_pos=abs_l,
                            right_pos=abs_r,
                            id_a=id_a,
                            id_b=id_b,
                            p_a=p_a,
                            p_b=p_b,
                            cfg=shuf_cfg,
                            shuffle_seed=int(step_idx * 997 + abs_l),
                        )
                        w_shuf = float(est_shuf["w"])

                        u_ids_parts = [
                            hs.sparse_probs[abs_r][0]
                            for hs in win
                            if abs_r in hs.sparse_probs and hs.sparse_probs[abs_r][0].size > 0
                        ]
                        if u_ids_parts:
                            u_ids = np.unique(np.concatenate(u_ids_parts))
                            ym = np.zeros((len(win), u_ids.size), dtype=np.float64)
                            for ri, hs in enumerate(win):
                                if abs_r in hs.sparse_probs:
                                    ri_ids, ri_pr = hs.sparse_probs[abs_r]
                                    if ri_ids.size > 0:
                                        ym[ri, np.searchsorted(u_ids, ri_ids)] = ri_pr
                            r_vol = float(np.mean(np.var(ym, axis=0)))

                    p_l_full = sample_probs_row[abs_l].detach().cpu().double().numpy()
                    gini_l = float(1.0 - np.sum(p_l_full * p_l_full))
                    e_r = float(m["e_R"][0].item())
                    ell_l = float(m["ell_L"][0].item())
                    b_key = f"{ph}:{_w_bucket(w_val, d_elig, reason)}"
                    cand = {
                        "prompt_id": str(prompt_id),
                        "ref_policy": str(ref_policy),
                        "step_idx": int(step_idx),
                        "total_steps": int(total_steps),
                        "phase": ph,
                        "k_eff": int(k_eff),
                        "canvas_gen_ids": canvas_row[p_len:].detach().cpu().tolist(),
                        "lead_L": abs_l,
                        "right_R": abs_r,
                        "id_a": int(id_a),
                        "id_b": int(id_b),
                        "p_a": float(p_a),
                        "p_b": float(p_b),
                        "c_ab": float(m["c_ab"][0].item()),
                        "w": w_val,
                        "w_shuffled": w_shuf,
                        "ler": float(ell_l * e_r),
                        "gini_L": gini_l,
                        "r_volatility": r_vol,
                        "e_R": e_r,
                        "ell_L": ell_l,
                        "n_hist": int(m["n_hist"][0].item()),
                        "gamma": float(m["gamma"][0].item()),
                        "e_fit_norm": float(m["e_fit_norm"][0].item()),
                        "eps_n": float(m["eps_n"][0].item()),
                        "delta_hat_norm": float(m["delta_hat_norm"][0].item()),
                        "has_delta_hat": has_delta_hat,
                        "delta_hat_sparse": delta_hat_dict,
                        "skip_reason": reason,
                        "bucket": b_key,
                    }
                    self._seen_bucket_counts[b_key] += 1
                    pool = self.probe_pool[b_key]
                    if len(pool) < self.max_probe_pool_per_bucket:
                        pool.append(cand)
                    else:
                        j_idx = int(rng_reservoir.integers(0, self._seen_bucket_counts[b_key]))
                        if j_idx < self.max_probe_pool_per_bucket:
                            pool[j_idx] = cand

    def summary(self) -> dict[str, Any]:
        n_t = max(1, self.total_trajectories)
        has_pref = self.total_p_ref_trajectories > 0
        n_pref = max(1, self.total_p_ref_trajectories)
        p_event_c_pref = float(self.p_ref_trajectories_with_event_c / n_pref) if has_pref else None
        return {
            "pcd_version": PCD_VERSION,
            "pcd_config_hash": self.config.config_hash(),
            "total_steps": int(self.total_steps),
            "total_trajectories": int(self.total_trajectories),
            "total_p_ref_trajectories": int(self.total_p_ref_trajectories),
            "p_E_delay": float(self.trajectories_with_delay / n_t),
            "p_E_floor": float(self.trajectories_with_floor / n_t),
            "p_E_event_C": float(p_event_c_pref) if p_event_c_pref is not None else float(self.trajectories_with_event_c / n_t),
            "p_E_event_C_under_P": p_event_c_pref,
            "p_E_event_C_Q": float(self.trajectories_with_event_c_q / n_t),
            "event_C_law": "P" if has_pref else "Q_counterfactual_on_ref",
            "ref_policies": sorted(self.ref_policies_seen),
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "phase_stats": self.phase_stats,
            "n_qctrl_records": len(self.qctrl_records),
            "probe_pool_counts": {k: len(v) for k, v in sorted(self.probe_pool.items())},
        }


def calibrate_pcd_qctrl(
    retained_records: Sequence[dict[str, Any]],
    *,
    tau_ref: float = 0.15,
    tol_rel: float = 0.10,
    tol_kl_min: float = 0.001,
    tol_rbar_min: float = 1e-5,
    config: PCDConfig | None = None,
) -> dict[str, Any]:
    """Calibrate Q_ctrl_pcd(tau', lam') per model x task against CP(tau_ref) (04 §3-4)."""
    from scipy.optimize import minimize as scipy_minimize

    cfg = config if config is not None else PCDConfig(tau_ref=tau_ref)
    if not retained_records:
        out = evaluate_qctrl_matching_residuals(
            records=retained_records,
            tau_prime=float(cfg.tau),
            lam_prime=float(cfg.lam),
            tau_ref=float(tau_ref),
            tol_rel=tol_rel,
            tol_kl_min=tol_kl_min,
            tol_rbar_min=tol_rbar_min,
        )
        out["pcd_config_hash"] = cfg.config_hash()
        return out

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

    v1_fit = calibrate_unconstrained_control(
        states, target_kl=target_kl, target_rbar=target_rbar, tau_ref=tau_ref
    )
    candidates: list[tuple[float, float]] = [
        (float(v1_fit["tau_prime"]), float(v1_fit["lam_prime"])),
        (float(cfg.tau), float(cfg.lam)),
    ]
    for tp in (0.10, 0.12, 0.14, 0.15, 0.16, 0.18, 0.20, 0.25):
        for lp in (10.0, 14.0, 16.0, 17.5, 18.0, 19.0, 22.0, 26.0):
            candidates.append((tp, lp))

    scored = [(_score(tp, lp)[0], tp, lp) for tp, lp in candidates]
    scored.sort(key=lambda z: z[0])
    best_loss, best_tp, best_lp = scored[0]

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

    out = evaluate_qctrl_matching_residuals(
        records=retained_records,
        tau_prime=round(float(best_tp), 6),
        lam_prime=round(float(best_lp), 6),
        tau_ref=float(tau_ref),
        tol_rel=tol_rel,
        tol_kl_min=tol_kl_min,
        tol_rbar_min=tol_rbar_min,
    )
    out["n_unique_prompts"] = len({str(r["prompt_id"]) for r in retained_records if r.get("prompt_id")})
    out["ref_policy_counts"] = dict(Counter(str(r["ref_policy"]) for r in retained_records))
    out["pcd_config_hash"] = cfg.config_hash()
    return out


@torch.no_grad()
def offline_pcd_replay_cache(
    *,
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    prompt_ids: Sequence[str],
    arch: str,
    role_table: RoleLookupTable,
    max_new_tokens: int,
    steps: int,
    seed: int = 101,
    temperature: float = 0.6,
    top_p: float = 0.95,
    rank_temperature: float = 0.6,
    config: PCDConfig | None = None,
    ref_policies: Sequence[str] = ("det", "pl15", "p_ref"),
) -> dict[str, Any]:
    """Run F0 offline replay on Det, PL15, and P_ref trajectories for Q_ctrl calibration, §12.3 P(E), and V_probe pool."""
    if arch not in ("dream", "llada"):
        raise ValueError(f"Unsupported replay arch={arch!r}")
    if len(prompts) != len(prompt_ids):
        raise ValueError(f"prompts ({len(prompts)}) and prompt_ids ({len(prompt_ids)}) length mismatch")
    if len(set(str(pid) for pid in prompt_ids)) != len(prompt_ids):
        raise ValueError("Duplicate prompt_ids in offline_pcd_replay_cache")
    cfg = config if config is not None else PCDConfig()
    tbl = role_table.to(model.device)
    mask_id = tbl.mask_token_id if tbl.mask_token_id is not None else int(getattr(model.config, "mask_token_id", 126336))
    shift_logits = (arch == "dream")

    acc = PCDReplayAccumulator(config=cfg)
    rng_res = np.random.default_rng(seed)

    mask0 = torch.ones((1, max_new_tokens), dtype=torch.bool, device=model.device)
    dream_ts = torch.linspace(1.0, 1e-3, steps + 1, device=model.device) if arch == "dream" else None
    llada_sched = get_num_transfer_tokens(mask0, steps)[0] if arch != "dream" else None

    for ref_pol in ref_policies:
        for pid, ptext in zip(prompt_ids, prompts):
            enc = tokenizer([ptext], return_tensors="pt", padding=True)
            in_ids = enc["input_ids"].to(model.device)
            p_len = int(in_ids.shape[1])
            x = torch.full((1, p_len + max_new_tokens), mask_id, dtype=torch.long, device=model.device)
            x[:, :p_len] = in_ids

            hist_buf = PCDHistoryBuffer(1, max_len=cfg.history_len, dtype=cfg.history_dtype)
            ever_delay = False
            ever_floor = False
            ever_event_c = False
            ever_event_c_q = False

            for t in range(steps):
                gen_mask = x[:, p_len:] == mask_id
                n_m = int(gen_mask.sum().item())
                if n_m <= 0:
                    break
                k_eff = compute_v2_step_budget(arch, n_m, t, steps, dream_ts=dream_ts, llada_sched=llada_sched)
                if k_eff <= 0:
                    continue

                attn = "full" if arch == "dream" else None
                out = model(x, attention_mask=attn, use_cache=False)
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
                max_prob = r_probs.max(dim=-1).values
                pcd_out = select_pcd_positions_batch(
                    max_prob=max_prob,
                    sample_probs=s_probs,
                    gen_tokens=x[:, p_len:],
                    gen_mask=gen_mask,
                    role_table=tbl,
                    k_per_row=k_eff,
                    step_idx=t,
                    total_steps=steps,
                    history_buffer=hist_buf,
                    block_index=0,
                    exposure_scope="full_canvas",
                    config=cfg,
                    generator=torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 0, t, 9001)),
                    shuffle_seed_base=int(seed),
                    return_distributions=(ref_pol == "p_ref"),
                )
                d_act = bool(pcd_out["metrics"]["delay_active"][0].item())
                f_act = bool(pcd_out["metrics"]["floor_active"][0].item())
                sel_c_q = bool(pcd_out["metrics"]["selected_C"][0].item())

                if ref_pol == "det":
                    sel_pos = torch.topk(max_prob[0].masked_fill(~gen_mask[0], -torch.inf), k_eff).indices
                    sel_c_eff = sel_c_q
                elif ref_pol == "pl15":
                    masked_idx = torch.where(gen_mask[0])[0]
                    rng_p = torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 1, t, 777))
                    wts = torch.exp(max_prob[0, masked_idx].double() / 0.15)
                    wts = wts / wts.sum().clamp_min(1e-30)
                    sel_pos = masked_idx[torch.multinomial(wts.float(), k_eff, replacement=False, generator=rng_p)]
                    sel_c_eff = sel_c_q
                elif ref_pol == "p_ref":
                    # Sample action from P (floor-only, beta=0), measuring delay event on P's trajectory & action (14 §12.3)
                    det_row = (pcd_out.get("row_details") or [None])[0]
                    mask_pos_t = torch.where(gen_mask[0])[0]
                    if det_row is not None and det_row["mode"] in ("3group", "4group", "wide_simplex"):
                        sol_r = det_row["sol"]
                        u_gp = float(torch.rand((), generator=torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 2, t, 8001)), device=model.device, dtype=torch.float64).item())
                        u_ap = float(torch.rand((), generator=torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 2, t, 8002)), device=model.device, dtype=torch.float64).item())
                        if u_gp < sol_r["p"]:
                            grp_p = det_row["dp_c"] if (u_ap < sol_r["rho"] and det_row["dp_c"]["feasible"]) else det_row["dp_f"]
                        else:
                            grp_p = det_row["dp_ac"] if det_row["dp_ac"]["feasible"] else det_row["dp_f"]
                        loc_p = _sample_from_dp_table(
                            p_take=grp_p["p_take"], k_eff=k_eff, n_m=int(mask_pos_t.numel()),
                            generator=torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 2, t, 8003)),
                            device=model.device,
                        )
                        sel_pos = mask_pos_t[torch.tensor(loc_p, dtype=torch.long, device=model.device)]
                    elif det_row is not None and det_row["mode"] == "2group":
                        sol_r = det_row["sol"]
                        u_gp = float(torch.rand((), generator=torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 2, t, 8001)), device=model.device, dtype=torch.float64).item())
                        grp_p = det_row["dp_a"] if (u_gp < sol_r["p"] and det_row["dp_a"]["feasible"]) else det_row["dp_ac"]
                        loc_p = _sample_from_dp_table(
                            p_take=grp_p["p_take"], k_eff=k_eff, n_m=int(mask_pos_t.numel()),
                            generator=torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 2, t, 8003)),
                            device=model.device,
                        )
                        sel_pos = mask_pos_t[torch.tensor(loc_p, dtype=torch.long, device=model.device)]
                    else:
                        sel_pos = pcd_out["selected_idx"][0]
                    abs_l = int(pcd_out["metrics"]["lead_L"][0].item())
                    abs_r = int(pcd_out["metrics"]["right_R"][0].item())
                    sel_set = {int(v) for v in sel_pos.tolist()}
                    sel_c_eff = bool(abs_l >= 0 and abs_r >= 0 and abs_l in sel_set and abs_r in sel_set)
                else:
                    raise ValueError(f"Unknown ref_policy={ref_pol!r}")

                if d_act:
                    ever_delay = True
                if f_act:
                    ever_floor = True
                c_active = (float(pcd_out["metrics"]["d1"][0].item()) > 0.0
                            if cfg.solver_mode in FOUR_MODES else d_act)
                if c_active and sel_c_q:
                    ever_event_c_q = True
                if c_active and sel_c_eff:
                    ever_event_c = True

                acc.add_trajectory_step(
                    prompt_id=pid,
                    ref_policy=ref_pol,
                    step_idx=t,
                    total_steps=steps,
                    canvas_row=x[0],
                    p_len=p_len,
                    max_prob_row=max_prob[0],
                    sample_probs_row=s_probs[0],
                    gen_mask_row=gen_mask[0],
                    role_table=tbl,
                    k_eff=k_eff,
                    history_buffer=hist_buf,
                    pcd_out=pcd_out,
                    rng_reservoir=rng_res,
                    include_in_qctrl=(ref_pol in ("det", "pl15")),
                    selected_c_override=sel_c_eff,
                )

                for pos in sel_pos.tolist():
                    rng_tok = torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, 0, t, pos))
                    pr = s_probs[0, pos]
                    tok = torch.multinomial(pr, 1, generator=rng_tok) if temperature > 0.0 else pr.argmax()
                    x[0, p_len + pos] = tok

            acc.total_trajectories += 1
            if ref_pol == "p_ref":
                acc.total_p_ref_trajectories += 1
                if ever_event_c:
                    acc.p_ref_trajectories_with_event_c += 1
            if ever_delay:
                acc.trajectories_with_delay += 1
            if ever_floor:
                acc.trajectories_with_floor += 1
            if ever_event_c:
                acc.trajectories_with_event_c += 1
            if ever_event_c_q:
                acc.trajectories_with_event_c_q += 1

    return {
        "summary": acc.summary(),
        "qctrl_records": acc.qctrl_records,
        "probe_pool": dict(acc.probe_pool),
    }


def _select_stratified_probe_states(
    probe_pool: dict[str, list[dict[str, Any]]],
    *,
    max_states: int,
    seed: int = 303,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    buckets = sorted(probe_pool.keys())
    if not buckets:
        return []
    selected: list[dict[str, Any]] = []
    shuffled_pools: dict[str, list[dict[str, Any]]] = {}
    for bk in buckets:
        arr = list(probe_pool[bk])
        idx = rng.permutation(len(arr))
        shuffled_pools[bk] = [arr[i] for i in idx]

    ptr = {bk: 0 for bk in buckets}
    while len(selected) < int(max_states):
        progressed = False
        for bk in buckets:
            if len(selected) >= int(max_states):
                break
            if ptr[bk] < len(shuffled_pools[bk]):
                selected.append(shuffled_pools[bk][ptr[bk]])
                ptr[bk] += 1
                progressed = True
        if not progressed:
            break
    return selected


@torch.no_grad()
def run_pcd_v_probe(
    *,
    model: Any,
    tokenizer: Any,
    prompts_by_id: dict[str, str],
    probe_pool: dict[str, list[dict[str, Any]]],
    arch: str,
    role_table: RoleLookupTable,
    max_states: int = 60,
    j0_companions: int = 4,
    seed: int = 303,
    temperature: float = 0.6,
    top_p: float = 0.95,
    rank_temperature: float = 0.6,
    config: PCDConfig | None = None,
) -> dict[str, Any]:
    """Run controlled multi-companion counterfactual probe for V_ab (14_PCD_METHOD_SPEC.md §14.1–14.2)."""
    if int(j0_companions) < 2:
        raise ValueError(f"j0_companions must be >= 2 for unbiased cross-product V_ab, got {j0_companions}")
    cfg = config if config is not None else PCDConfig()
    tbl = role_table.to(model.device)
    mask_id = tbl.mask_token_id if tbl.mask_token_id is not None else int(getattr(model.config, "mask_token_id", 126336))
    shift_logits = (arch == "dream")

    chosen_states = _select_stratified_probe_states(probe_pool, max_states=max_states, seed=seed)
    records: list[dict[str, Any]] = []

    for st_idx, st in enumerate(chosen_states):
        pid = str(st["prompt_id"])
        ptext = prompts_by_id[pid]
        enc = tokenizer([ptext], return_tensors="pt", padding=True)
        in_ids = enc["input_ids"].to(model.device)
        p_len = int(in_ids.shape[1])
        gen_ids_t = torch.tensor(st["canvas_gen_ids"], dtype=torch.long, device=model.device).unsqueeze(0)
        canvas0 = torch.cat([in_ids, gen_ids_t], dim=1)

        abs_l = int(st["lead_L"])
        abs_r = int(st["right_R"])
        id_a = int(st["id_a"])
        id_b = int(st["id_b"])
        c_ab = float(st["c_ab"])
        k_eff = int(st["k_eff"])

        attn = "full" if arch == "dream" else None
        out0 = model(canvas0, attention_mask=attn, use_cache=False)
        lg0 = out0.logits
        if shift_logits:
            lg0 = torch.cat([lg0[:, :1], lg0[:, :-1]], dim=1)
        lg0_gen = lg0[:, p_len:, :].float()
        if 0 <= mask_id < lg0_gen.shape[-1]:
            lg0_gen[:, :, mask_id] = -torch.inf
        s_probs0, r_probs0 = compute_rank_distribution_probs(
            lg0_gen, temperature=temperature, top_p=top_p, rank_temperature=rank_temperature, rank_apply_top_p=False
        )
        max_prob0 = r_probs0.max(dim=-1).values
        gen_mask0 = canvas0[:, p_len:] == mask_id
        mask_pos = torch.where(gen_mask0[0])[0]
        mask_pos_np = mask_pos.detach().cpu().numpy()

        sig0 = compute_rcd_role_signals(s_probs0, tbl)
        exp0 = compute_rcd_exposure(canvas0[:, p_len:], gen_mask0, sig0["e"], sig0["ell"], tbl)
        m_arr = max_prob0[0, mask_pos].detach().cpu().double().numpy()
        b_arr = exp0["r"][0, mask_pos].detach().cpu().double().numpy()
        c_arr = np.clip(1.0 - sig0["e"][0, mask_pos].detach().cpu().double().numpy(), 0.0, 1.0)
        log_omega = m_arr / float(cfg.tau) - float(cfg.lam) * b_arr

        idx_l_loc = int(np.flatnonzero(mask_pos_np == abs_l)[0])
        idx_r_loc = int(np.flatnonzero(mask_pos_np == abs_r)[0])
        dp_f = _dp_group_table_and_risk(
            log_omega=log_omega, b_vec=b_arr, c_vec=c_arr, k_eff=k_eff,
            forced_on=(idx_l_loc,), forced_off=(idx_r_loc,),
        )
        if not dp_f["feasible"]:
            continue

        d_vecs: list[dict[int, float]] = []
        for j_comp in range(int(j0_companions)):
            rng_c = torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, j_comp, st["step_idx"], 5000 + st_idx))
            picked_loc = _sample_from_dp_table(
                p_take=dp_f["p_take"], k_eff=k_eff, n_m=len(mask_pos_np), generator=rng_c, device=model.device
            )
            comp_abs = [int(mask_pos_np[li]) for li in picked_loc if int(mask_pos_np[li]) != abs_l]
            comp_toks: list[tuple[int, int]] = []
            for cp in comp_abs:
                rng_t = torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid, j_comp, st["step_idx"], cp))
                pr_cp = s_probs0[0, cp]
                tok_cp = int((torch.multinomial(pr_cp, 1, generator=rng_t) if temperature > 0.0 else pr_cp.argmax()).item())
                comp_toks.append((cp, tok_cp))

            q_branches: list[np.ndarray] = []
            for forced_id in (id_a, id_b):
                xb = canvas0.clone()
                xb[0, p_len + abs_l] = forced_id
                for cp, tok_cp in comp_toks:
                    xb[0, p_len + cp] = tok_cp
                out_b = model(xb, attention_mask=attn, use_cache=False)
                lg_b = out_b.logits
                if shift_logits:
                    lg_b = torch.cat([lg_b[:, :1], lg_b[:, :-1]], dim=1)
                lg_b_gen = lg_b[:, p_len:, :].float()
                if 0 <= mask_id < lg_b_gen.shape[-1]:
                    lg_b_gen[:, :, mask_id] = -torch.inf
                s_b, _ = compute_rank_distribution_probs(
                    lg_b_gen, temperature=temperature, top_p=top_p, rank_temperature=rank_temperature, rank_apply_top_p=False
                )
                q_branches.append(s_b[0, abs_r].detach().cpu().double().numpy())

            diff_arr = q_branches[0] - q_branches[1]
            nz_d = np.flatnonzero(np.abs(diff_arr) > 1e-12)
            d_vecs.append({int(k_i): float(diff_arr[k_i]) for k_i in nz_d})

        j0 = len(d_vecs)
        cross_sum = 0.0
        for j1 in range(j0):
            for j2 in range(j0):
                if j1 == j2:
                    continue
                v1, v2 = d_vecs[j1], d_vecs[j2]
                if len(v1) > len(v2):
                    v1, v2 = v2, v1
                cross_sum += sum(val * v2.get(k_i, 0.0) for k_i, val in v1.items())
        v_tilde_ab = c_ab * cross_sum / float(j0 * (j0 - 1))

        delta_tilde: dict[int, float] = defaultdict(float)
        for dv in d_vecs:
            for k_i, val in dv.items():
                delta_tilde[k_i] += val / float(j0)

        dh_sparse: dict[int, float] = {int(k): float(v) for k, v in (st.get("delta_hat_sparse") or {}).items()}
        has_dh = bool(st.get("has_delta_hat", bool(dh_sparse)))
        if has_dh and c_ab > 0.0:
            dh_norm_sq = sum(v * v for v in dh_sparse.values())
            ip_hat_tilde = sum(v * delta_tilde.get(k_i, 0.0) for k_i, v in dh_sparse.items())
            l_hat = float(dh_norm_sq - 2.0 * ip_hat_tilde + (v_tilde_ab / c_ab))
            n_h = max(1, int(st["n_hist"]))
            gam = float(st["gamma"])
            efit = float(st["e_fit_norm"])
            a3_ratio = gam * math.sqrt(max(0.0, l_hat)) / math.sqrt(n_h)
            a3_full_ratio = math.sqrt(max(0.0, efit * efit + gam * gam * max(0.0, l_hat))) / math.sqrt(n_h)
            align_ip = float(ip_hat_tilde)
        else:
            l_hat = None
            a3_ratio = None
            a3_full_ratio = None
            align_ip = None

        records.append({
            "prompt_id": pid,
            "ref_policy": st["ref_policy"],
            "step_idx": int(st["step_idx"]),
            "phase": st["phase"],
            "bucket": st["bucket"],
            "w": float(st["w"]),
            "w_shuffled": float(st["w_shuffled"]),
            "ler": float(st["ler"]),
            "c_ab": c_ab,
            "e_R": float(st.get("e_R", 0.0)),
            "ell_L": float(st.get("ell_L", 0.0)),
            "gini_L": float(st["gini_L"]),
            "r_volatility": float(st["r_volatility"]),
            "v_tilde_ab": float(v_tilde_ab),
            "l_hat": l_hat,
            "a3_ratio": a3_ratio,
            "a3_full_ratio": a3_full_ratio,
            "align_ip": align_ip,
            "delta": float(cfg.delta),
            "n_hist": int(st["n_hist"]),
            "gamma": float(st["gamma"]),
            "e_fit_norm": float(st["e_fit_norm"]),
            "eps_n": float(st["eps_n"]),
        })

    return {
        "pcd_version": PCD_VERSION,
        "pcd_config_hash": cfg.config_hash(),
        "j0_companions": int(j0_companions),
        "n_states": len(records),
        "records": records,
    }


def score_pcd_v_probe(probe_result: dict[str, Any], *, seed: int = 42) -> dict[str, Any]:
    """Score V_probe out-of-sample predictiveness and A3 calibration with prompt-level bootstrap."""
    recs = list(probe_result.get("records") or [])
    if not recs:
        return {"n_states": 0, "n_prompts": 0, "out_of_sample_valid": False}

    prompts = sorted({str(r["prompt_id"]) for r in recs})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(prompts))
    if len(prompts) >= 2:
        half = len(prompts) // 2
        calib_prompts = {prompts[i] for i in perm[:half]}
        eval_prompts = {prompts[i] for i in perm[half:]}
        oos_valid = True
    else:
        calib_prompts = set(prompts)
        eval_prompts = set(prompts)
        oos_valid = False

    def _agg_prompt(sub: list[dict[str, Any]], key: str) -> list[float]:
        by_p: dict[str, list[float]] = defaultdict(list)
        for r in sub:
            val = r.get(key)
            if val is not None and math.isfinite(float(val)):
                by_p[str(r["prompt_id"])].append(float(val))
        return [float(np.mean(vs)) for vs in by_p.values() if vs]

    eval_recs = [r for r in recs if str(r["prompt_id"]) in eval_prompts]
    calib_recs = [r for r in recs if str(r["prompt_id"]) in calib_prompts]

    v_arr = np.asarray([float(r["v_tilde_ab"]) for r in eval_recs], dtype=np.float64)
    predictors = ("w", "w_shuffled", "ler", "c_ab", "gini_L", "r_volatility")
    corr_summary: dict[str, Any] = {}
    for pk in predictors:
        x_arr = np.asarray([float(r.get(pk, 0.0)) for r in eval_recs], dtype=np.float64)
        if x_arr.size >= 3 and np.std(x_arr) > 0.0 and np.std(v_arr) > 0.0:
            sp = spearmanr(x_arr, v_arr)
            rho_val = float(sp.statistic) if hasattr(sp, "statistic") else float(sp[0])
            pear = float(np.corrcoef(x_arr, v_arr)[0, 1])
        else:
            rho_val, pear = float("nan"), float("nan")
        corr_summary[pk] = {"spearman": rho_val, "pearson": pear}

    bins: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eval_recs:
        if r["w"] <= 0.0:
            bins["w_zero"].append(r)
        elif r["w"] < 0.02:
            bins["w_low"].append(r)
        elif r["w"] < 0.10:
            bins["w_mid"].append(r)
        else:
            bins["w_high"].append(r)

    bin_table: dict[str, Any] = {}
    for bk, sub in sorted(bins.items()):
        v_p = _agg_prompt(sub, "v_tilde_ab")
        w_p = _agg_prompt(sub, "w")
        bin_table[bk] = {
            "n_states": len(sub),
            "n_prompts": len(v_p),
            "mean_w": float(np.mean(w_p)) if w_p else 0.0,
            "v_tilde_ab": bootstrap_ci(v_p, n_boot=5000, seed=seed) if v_p else None,
        }

    delta_val = float(eval_recs[0]["delta"]) if eval_recs else 0.02
    a3_calib_vals = [float(r["a3_ratio"]) for r in calib_recs if r.get("a3_ratio") is not None]
    a3_eval_vals = [float(r["a3_ratio"]) for r in eval_recs if r.get("a3_ratio") is not None]
    a3_full_eval = [float(r["a3_full_ratio"]) for r in eval_recs if r.get("a3_full_ratio") is not None]
    q90_calib = float(np.percentile(a3_calib_vals, 90.0)) if (oos_valid and a3_calib_vals) else None
    viol_rate_delta = float(np.mean([v > delta_val for v in a3_eval_vals])) if a3_eval_vals else None
    viol_rate_full_delta = float(np.mean([v > delta_val for v in a3_full_eval])) if a3_full_eval else None
    viol_rate_q90 = (
        float(np.mean([v > q90_calib for v in a3_eval_vals]))
        if (oos_valid and a3_eval_vals and q90_calib is not None)
        else None
    )

    # Prompt-clustered ratio bootstrap matching state-weighted estimand p = sum(k_i)/sum(n_i) (P1-05)
    def _clustered_ratio_ci(prompt_kn: dict[str, list[int]], n_boot: int = 5000) -> dict[str, Any] | None:
        if not prompt_kn:
            return None
        items = list(prompt_kn.values())
        k_arr = np.asarray([kn[0] for kn in items], dtype=np.float64)
        n_arr = np.asarray([kn[1] for kn in items], dtype=np.float64)
        tot_n = float(np.sum(n_arr))
        if tot_n <= 0.0:
            return None
        pt_est = float(np.sum(k_arr) / tot_n)
        m_p = len(items)
        if m_p < 2:
            return {
                "mean": pt_est,
                "ci95": None,
                "insufficient_clusters": True,
                "n_prompts": int(m_p),
                "n_states": int(tot_n),
            }
        boot_rng = np.random.default_rng(seed)
        idx = boot_rng.integers(0, m_p, size=(n_boot, m_p))
        k_sum = np.sum(k_arr[idx], axis=1)
        n_sum = np.maximum(1.0, np.sum(n_arr[idx], axis=1))
        vals = k_sum / n_sum
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {
            "mean": pt_est,
            "ci95": [float(lo), float(hi)],
            "n_prompts": int(m_p),
            "n_states": int(tot_n),
        }

    viol_prompt_kn: dict[str, list[int]] = {}
    full_viol_prompt_kn: dict[str, list[int]] = {}
    unclamped_lhat_kn: dict[str, list[float]] = {}
    viol_by_phase_kn: dict[str, dict[str, list[int]]] = defaultdict(dict)
    phase_counts: Counter[str] = Counter(str(r.get("phase", "unknown")) for r in recs)
    for r in eval_recs:
        pid_s = str(r["prompt_id"])
        ph_s = str(r.get("phase", "unknown"))
        if r.get("a3_ratio") is not None:
            hit_v = int(float(r["a3_ratio"]) > delta_val)
            ent = viol_prompt_kn.setdefault(pid_s, [0, 0])
            ent[0] += hit_v
            ent[1] += 1
            phe = viol_by_phase_kn[ph_s].setdefault(pid_s, [0, 0])
            phe[0] += hit_v
            phe[1] += 1
        if r.get("a3_full_ratio") is not None:
            hit_f = int(float(r["a3_full_ratio"]) > delta_val)
            fent = full_viol_prompt_kn.setdefault(pid_s, [0, 0])
            fent[0] += hit_f
            fent[1] += 1
        if r.get("l_hat") is not None and math.isfinite(float(r["l_hat"])):
            lent = unclamped_lhat_kn.setdefault(pid_s, [0.0, 0.0])
            lent[0] += float(r["l_hat"])
            lent[1] += 1.0

    lhat_ci = _clustered_ratio_ci(
        {k_s: [v_s[0], int(v_s[1])] for k_s, v_s in unclamped_lhat_kn.items()}  # type: ignore[arg-type]
    )

    # Stratify eval states by ref_policy and STOP-saturation (e_R >= 0.5 at companion R; R5-P2-03)
    ref_pol_bins: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stop_sat_bins: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eval_recs:
        ref_pol_bins[str(r.get("ref_policy", "unknown"))].append(r)
        if r.get("e_R") is not None and math.isfinite(float(r["e_R"])):
            stop_sat_bins["e_R_ge_0.5_saturated" if float(r["e_R"]) >= 0.5 else "e_R_lt_0.5_unsaturated"].append(r)
        elif r.get("c_ab") is not None and math.isfinite(float(r["c_ab"])):
            stop_sat_bins["c_ab_lt_0.1_proxy" if float(r["c_ab"]) < 0.1 else "c_ab_ge_0.1_proxy"].append(r)

    def _strata_summary(groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        out_g: dict[str, Any] = {}
        for gname, gsub in sorted(groups.items()):
            vp_g = _agg_prompt(gsub, "v_tilde_ab")
            wp_g = _agg_prompt(gsub, "w")
            mw_prompt = float(np.mean(wp_g)) if wp_g else 0.0
            mw_state = float(np.mean([float(x["w"]) for x in gsub])) if gsub else 0.0
            mv_state = float(np.mean([float(x["v_tilde_ab"]) for x in gsub])) if gsub else 0.0
            mv_prompt = float(np.mean(vp_g)) if vp_g else 0.0
            out_g[gname] = {
                "n_states": len(gsub),
                "n_prompts": len(vp_g),
                "mean_w": mw_prompt,
                "mean_w_prompt_weighted": mw_prompt,
                "mean_w_state_weighted": mw_state,
                "mean_v_tilde_ab": mv_state,
                "mean_v_tilde_ab_state_weighted": mv_state,
                "mean_v_tilde_ab_prompt_weighted": mv_prompt,
            }
        return out_g

    return {
        "n_states": len(recs),
        "n_prompts": len(prompts),
        "out_of_sample_valid": oos_valid,
        "n_calib_prompts": len(calib_prompts) if oos_valid else 0,
        "n_eval_prompts": len(eval_prompts),
        "phase_counts": dict(sorted(phase_counts.items())),
        "correlations_eval": corr_summary,
        "bin_calibration_eval": bin_table,
        "by_ref_policy_eval": _strata_summary(ref_pol_bins),
        "by_stop_saturation_eval": _strata_summary(stop_sat_bins),
        "a3_calibration": {
            "delta": delta_val,
            "calib_q90": q90_calib,
            "eval_violation_rate_at_delta": viol_rate_delta,
            "eval_violation_ci95_at_delta": _clustered_ratio_ci(viol_prompt_kn),
            "eval_full_violation_rate_at_delta": viol_rate_full_delta,
            "eval_full_violation_ci95_at_delta": _clustered_ratio_ci(full_viol_prompt_kn),
            "eval_violation_rate_at_calib_q90": viol_rate_q90,
            "eval_violation_rate_by_phase": {
                ph: {
                    "n_states": sum(kn[1] for kn in pdict.values()),
                    "n_prompts": len(pdict),
                    "rate": float(sum(kn[0] for kn in pdict.values()) / max(1, sum(kn[1] for kn in pdict.values()))),
                    "ci95": (_clustered_ratio_ci(pdict) or {}).get("ci95"),
                }
                for ph, pdict in sorted(viol_by_phase_kn.items())
            },
            "unclamped_lhat_state_mean": lhat_ci,
            "n_a3_eval_states": len(a3_eval_vals),
            "n_a3_eval_prompts": len(viol_prompt_kn),
        },
    }


@torch.no_grad()
def run_pcd_forks(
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
    config: PCDConfig | None = None,
    fork_mode: str = "policy",
) -> dict[str, Any]:
    """Run F2 coupled continuation forks on CoverageQA DEV first eligible history.

    fork_mode:
      - 'policy': coupled Q vs P at first delay_active (d > 0) history + P-vs-P neg_ctrl
      - 'candidate_vs_risk_only': coupled Q vs P_0 at first active (floor_active or delay_active) history + P_0-vs-P_0 neg_ctrl (04 §4)
      - 'forced_cf': forced F vs C at first delay_active history (with companion stratification)
      - 'floor_only': coupled P vs P_0 at first floor_active history + P_0-vs-P_0 neg_ctrl
    """
    if fork_mode not in ("policy", "candidate_vs_risk_only", "forced_cf", "floor_only"):
        raise ValueError(f"Unsupported fork_mode={fork_mode!r}")
    if k_draws < 1 or not 0 < steps <= max_new_tokens or len(prompts) != len(prompt_ids):
        raise ValueError("Invalid F2 fork schedule or inputs")
    cfg = config if config is not None else PCDConfig()
    if cfg.solver_mode in FOUR_MODES:
        raise ValueError("F2 couples only 11 -> 10. Use scripts/replay_lfstart2_pcd.py for four-group diagnostics.")
    tbl = role_table.to(model.device)
    mask_id = tbl.mask_token_id if tbl.mask_token_id is not None else int(getattr(model.config, "mask_token_id", 126336))
    shift_logits = (arch == "dream")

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
            lg_gen, temperature=temperature, top_p=top_p, rank_temperature=rank_temperature, rank_apply_top_p=False
        )
        return {"sample_probs": s_probs, "max_prob": r_probs.max(dim=-1).values}

    def _write_tokens(canvas: torch.Tensor, stats: dict[str, torch.Tensor], positions: Sequence[int], p_len: int, pid: str, draw: int, step: int) -> None:
        for pos in positions:
            rng = torch.Generator(device=canvas.device).manual_seed(_fork_slot_seed(seed, pid, draw, step, pos))
            pr = stats["sample_probs"][0, pos]
            tok = torch.multinomial(pr, 1, generator=rng) if temperature > 0.0 else pr.argmax()
            canvas[0, p_len + pos] = tok

    mask0 = torch.ones((1, max_new_tokens), dtype=torch.bool, device=model.device)
    dream_ts = torch.linspace(1.0, 1e-3, steps + 1, device=model.device) if arch == "dream" else None
    llada_sched = get_num_transfer_tokens(mask0, steps)[0] if arch != "dream" else None

    def _rollout_det(
        canvas: torch.Tensor,
        stats0: dict[str, torch.Tensor],
        positions0: Sequence[int],
        p_len: int,
        pid: str,
        draw: int,
        fork_step: int,
    ) -> dict[str, Any]:
        xb = canvas.clone()
        _write_tokens(xb, stats0, positions0, p_len, pid, draw, fork_step)
        for t in range(fork_step + 1, steps):
            mask = xb[:, p_len:] == mask_id
            n_m = int(mask.sum().item())
            if n_m <= 0:
                break
            st = _predict(xb, p_len)
            k_cont = compute_v2_step_budget(arch, n_m, t, steps, dream_ts=dream_ts, llada_sched=llada_sched)
            if k_cont <= 0:
                continue
            pos_det = torch.topk(st["max_prob"][0].masked_fill(~mask[0], -torch.inf), k_cont).indices.tolist()
            _write_tokens(xb, st, pos_det, p_len, pid, draw, t)
        ids = xb[0, p_len:].tolist()
        sorted_pos = sorted(int(p) for p in positions0)
        lead_pos = int(sorted_pos[0]) if sorted_pos else -1
        raw_t = decode_ids_clipped_at_stop(tokenizer, ids, tbl.stop_ids, skip_special_tokens=True)
        clean_t = strip_generation_text(raw_t, "coverageqa")
        return {
            "lead_slot": lead_pos,
            "first_slot": lead_pos,
            "slots": sorted_pos,
            "k0_used": len(sorted_pos),
            "realized_role_lead": _role_name(int(tbl.role_ids[ids[lead_pos]].item())) if 0 <= lead_pos < len(ids) else "MASK",
            "gen_ids": ids,
            "raw_text": raw_t,
            "text": clean_t,
        }

    def _rng_at(pid_s: str, draw_i: int, step_i: int, salt: int) -> torch.Generator:
        return torch.Generator(device=model.device).manual_seed(_fork_slot_seed(seed, pid_s, draw_i, step_i, salt))

    def _sample_from_A(det_row: dict[str, Any], k_eff: int, n_m: int, u_in_a: float, rng_sub: torch.Generator) -> tuple[list[int], str]:
        if det_row["mode"] == "2group":
            return _sample_from_dp_table(p_take=det_row["dp_a"]["p_take"], k_eff=k_eff, n_m=n_m, generator=rng_sub, device=model.device), "A"
        rho_v = float(det_row["sol"]["rho"])
        if u_in_a < rho_v and det_row["dp_c"]["feasible"]:
            return _sample_from_dp_table(p_take=det_row["dp_c"]["p_take"], k_eff=k_eff, n_m=n_m, generator=rng_sub, device=model.device), "C"
        return _sample_from_dp_table(p_take=det_row["dp_f"]["p_take"], k_eff=k_eff, n_m=n_m, generator=rng_sub, device=model.device), "F"

    forks: list[dict[str, Any]] = []
    ineligible_prompts: list[dict[str, Any]] = []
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
        hist_buf = PCDHistoryBuffer(1, max_len=cfg.history_len, dtype=cfg.history_dtype)

        found_step: int | None = None
        found_stats: dict[str, torch.Tensor] | None = None
        found_probe: dict[str, Any] | None = None
        found_k = 0
        skip_trace: list[str] = []

        for t in range(steps):
            gen_mask = x_hist[:, p_len:] == mask_id
            n_m = int(gen_mask.sum().item())
            if n_m <= 0:
                break
            k_t = compute_v2_step_budget(arch, n_m, t, steps, dream_ts=dream_ts, llada_sched=llada_sched)
            if k_t <= 0:
                continue
            st = _predict(x_hist, p_len)
            probe = select_pcd_positions_batch(
                max_prob=st["max_prob"],
                sample_probs=st["sample_probs"],
                gen_tokens=x_hist[:, p_len:],
                gen_mask=gen_mask,
                role_table=tbl,
                k_per_row=k_t,
                step_idx=t,
                total_steps=steps,
                history_buffer=hist_buf,
                block_index=0,
                config=cfg,
                generator=_rng_at(pid, 0, t, 4040),
                return_distributions=True,
            )
            skip_trace.append(str(probe["skip_reasons"][0]))
            pm = probe["metrics"]
            f_act = bool(pm["floor_active"][0].item())
            d_act = bool(pm["delay_active"][0].item())
            if fork_mode == "floor_only":
                is_hit = f_act
            elif fork_mode == "candidate_vs_risk_only":
                is_hit = f_act or d_act
            else:
                is_hit = d_act

            if is_hit:
                found_step = t
                found_stats = st
                found_probe = probe
                found_k = k_t
                break

            pos_det = torch.topk(st["max_prob"][0].masked_fill(~gen_mask[0], -torch.inf), k_t).indices.tolist()
            _write_tokens(x_hist, st, pos_det, p_len, pid, 0, t)

        if found_step is None or found_stats is None or found_probe is None:
            ineligible_prompts.append({"prompt_id": pid, "skip_trace": skip_trace})
            continue

        det_row = found_probe["row_details"][0]
        assert det_row is not None
        mask_pos = det_row["mask_pos"]
        sol = det_row["sol"]
        n_m_f = len(mask_pos)
        abs_l = int(found_probe["metrics"]["lead_L"][0].item())
        abs_r = int(found_probe["metrics"]["right_R"][0].item())

        # Independent uncoupled P0 / P baseline sampler from raw DP log-weights (catches sol/rho tampering in P1-06)
        def _sample_discrete_cdf(probs_arr: np.ndarray, rng_sub: torch.Generator) -> int:
            u_s = float(torch.rand((), generator=rng_sub, device=model.device, dtype=torch.float64).item())
            cdf = np.cumsum(probs_arr)
            return min(int(np.searchsorted(cdf, u_s, side="right")), int(probs_arr.shape[0]) - 1)

        def _maximal_couple_discrete(
            p_arr: np.ndarray,
            q_arr: np.ndarray,
            subs: list[tuple[int, int]],
            u_switch: float,
            rng_b_sub: torch.Generator,
            rng_a_sub: torch.Generator,
        ) -> tuple[list[int], list[int]]:
            idx_b = _sample_discrete_cdf(p_arr, rng_b_sub)
            pb_i = float(p_arr[idx_b])
            qb_i = float(q_arr[idx_b])
            if pb_i > 0.0 and u_switch <= min(1.0, qb_i / pb_i):
                idx_a = idx_b
            else:
                excess = np.maximum(0.0, q_arr - p_arr)
                tot_ex = float(np.sum(excess))
                if tot_ex > 1e-15:
                    idx_a = _sample_discrete_cdf(excess / tot_ex, rng_a_sub)
                else:
                    idx_a = idx_b
            return list(subs[idx_b]), list(subs[idx_a])

        sig_f = compute_rcd_role_signals(found_stats["sample_probs"], tbl)
        exp_f = compute_rcd_exposure(x_hist[:, p_len:], x_hist[:, p_len:] == mask_id, sig_f["e"], sig_f["ell"], tbl)

        ws_active = bool(
            det_row.get("mode") == "wide_simplex"
            and det_row.get("wide_simplex") is not None
            and fork_mode in ("policy", "candidate_vs_risk_only", "floor_only")
        )
        ws_bundle: dict[str, Any] | None = None
        if ws_active:
            ws_obj = det_row["wide_simplex"]
            all_subs_ws = list(ws_obj["subsets_a"]) + list(ws_obj["subsets_ac"])
            p0_ws = float(sol["p_0"])
            p_ws = float(sol["p"])
            pmf_p0 = np.concatenate([p0_ws * ws_obj["p_a_base"], (1.0 - p0_ws) * ws_obj["p_ac_base"]]).astype(np.float64)
            pmf_p = np.concatenate([p_ws * ws_obj["p_a_base"], (1.0 - p_ws) * ws_obj["p_ac_base"]]).astype(np.float64)
            pmf_u = np.concatenate([p_ws * ws_obj["probs_a"], (1.0 - p_ws) * ws_obj["probs_ac"]]).astype(np.float64)
            for arr_w in (pmf_p0, pmf_p, pmf_u):
                s_w = float(np.sum(arr_w))
                if s_w > 0.0:
                    arr_w /= s_w
            ws_pmf_b = pmf_p if fork_mode == "policy" else pmf_p0
            ws_pmf_a = pmf_p if fork_mode == "floor_only" else pmf_u
            ws_bundle = {"subs": all_subs_ws, "pmf_b": ws_pmf_b, "pmf_a": ws_pmf_a}

        def _neg_ctrl_independent_draw(u_g_v: float, u_in_a_v: float, rng_sub: torch.Generator) -> list[int]:
            if fork_mode == "forced_cf":
                return _sample_from_dp_table(
                    p_take=det_row["dp_c"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=rng_sub, device=model.device
                )
            if ws_bundle is not None:
                return list(ws_bundle["subs"][_sample_discrete_cdf(ws_bundle["pmf_b"], rng_sub)])
            if det_row["mode"] == "2group":
                log_wa = float(det_row["dp_a"]["logW"])
                log_wac = float(det_row["dp_ac"]["logW"])
                log_wtot = _logaddexp(log_wa, log_wac)
                p0_ind = math.exp(min(0.0, log_wa - log_wtot)) if log_wa > -1e290 else 0.0
                if fork_mode == "policy":
                    ell_v = float(found_probe["metrics"]["ell_L"][0].item())
                    p_ind = max(p0_ind, cfg.effective_eta(found_step) * ell_v)
                else:
                    p_ind = p0_ind
                grp = det_row["dp_a"] if (u_g_v < p_ind and det_row["dp_a"]["feasible"]) else det_row["dp_ac"]
                return _sample_from_dp_table(p_take=grp["p_take"], k_eff=found_k, n_m=n_m_f, generator=rng_sub, device=model.device)
            log_wc = float(det_row["dp_c"]["logW"])
            log_wf = float(det_row["dp_f"]["logW"])
            log_wac = float(det_row["dp_ac"]["logW"])
            log_wa = _logaddexp(log_wc, log_wf)
            log_wtot = _logaddexp(log_wa, log_wac)
            p0_ind = math.exp(min(0.0, log_wa - log_wtot)) if log_wa > -1e290 else 0.0
            rho_ind = math.exp(min(0.0, log_wc - log_wa)) if (det_row["dp_c"]["feasible"] and det_row["dp_f"]["feasible"]) else (1.0 if det_row["dp_c"]["feasible"] else 0.0)
            if fork_mode == "policy":
                ell_v = float(found_probe["metrics"]["ell_L"][0].item())
                p_ind = max(p0_ind, cfg.effective_eta(found_step) * ell_v)
            else:
                p_ind = p0_ind
            if u_g_v < p_ind:
                grp = det_row["dp_c"] if (u_in_a_v < rho_ind and det_row["dp_c"]["feasible"]) else det_row["dp_f"]
            else:
                grp = det_row["dp_ac"]
            return _sample_from_dp_table(p_take=grp["p_take"], k_eff=found_k, n_m=n_m_f, generator=rng_sub, device=model.device)

        for draw in range(int(k_draws)):
            u_g = float(torch.rand((), generator=_rng_at(pid, draw, found_step, 1001), device=model.device, dtype=torch.float64).item())
            u_in_a = float(torch.rand((), generator=_rng_at(pid, draw, found_step, 1002), device=model.device, dtype=torch.float64).item())
            u_sw = float(torch.rand((), generator=_rng_at(pid, draw, found_step, 1003), device=model.device, dtype=torch.float64).item())

            if ws_bundle is not None:
                # Global maximal coupling over full discrete subset PMFs (exact across policy, candidate_vs_risk_only, floor_only)
                pos_b_loc, pos_a_loc = _maximal_couple_discrete(
                    ws_bundle["pmf_b"], ws_bundle["pmf_a"], ws_bundle["subs"], u_sw,
                    _rng_at(pid, draw, found_step, 1004), _rng_at(pid, draw, found_step, 1005),
                )

            elif fork_mode == "policy":
                # B ~ P, A ~ Q coupled via independent u_sw on C -> F (prob d / (p*rho))
                p_val = float(sol["p"])
                rho_val = float(sol["rho"])
                d_val = float(sol["d"])
                if u_g < p_val:
                    grp_b = det_row["dp_c"] if (u_in_a < rho_val and det_row["dp_c"]["feasible"]) else det_row["dp_f"]
                else:
                    grp_b = det_row["dp_ac"]
                pos_b_loc = _sample_from_dp_table(
                    p_take=grp_b["p_take"], k_eff=found_k, n_m=n_m_f,
                    generator=_rng_at(pid, draw, found_step, 1004), device=model.device,
                )
                c_prob = p_val * rho_val
                if grp_b is det_row["dp_c"] and c_prob > 0.0 and u_sw < min(1.0, d_val / c_prob):
                    pos_a_loc = _sample_from_dp_table(
                        p_take=det_row["dp_f"]["p_take"], k_eff=found_k, n_m=n_m_f,
                        generator=_rng_at(pid, draw, found_step, 1005), device=model.device,
                    )
                else:
                    pos_a_loc = list(pos_b_loc)

            elif fork_mode == "floor_only":
                # B ~ P_0, A ~ P coupled on A vs A^c, preserving conditional rho inside A (C vs F)
                p0_val = float(sol["p_0"])
                p_val = float(sol["p"])
                if u_g < p0_val:
                    pos_b_loc, _ = _sample_from_A(det_row, found_k, n_m_f, u_in_a, _rng_at(pid, draw, found_step, 1004))
                    pos_a_loc = list(pos_b_loc)
                elif u_g < p_val:
                    pos_b_loc = _sample_from_dp_table(
                        p_take=det_row["dp_ac"]["p_take"], k_eff=found_k, n_m=n_m_f,
                        generator=_rng_at(pid, draw, found_step, 1004), device=model.device,
                    )
                    pos_a_loc, _ = _sample_from_A(det_row, found_k, n_m_f, u_in_a, _rng_at(pid, draw, found_step, 1005))
                else:
                    pos_b_loc = _sample_from_dp_table(
                        p_take=det_row["dp_ac"]["p_take"], k_eff=found_k, n_m=n_m_f,
                        generator=_rng_at(pid, draw, found_step, 1004), device=model.device,
                    )
                    pos_a_loc = list(pos_b_loc)

            elif fork_mode == "candidate_vs_risk_only":
                # B ~ P_0 (risk-only), A ~ Q (full PCD candidate: floor + delay)
                p0_val = float(sol["p_0"])
                p_val = float(sol["p"])
                if det_row["mode"] == "2group":
                    if u_g < p0_val:
                        pos_b_loc = _sample_from_dp_table(p_take=det_row["dp_a"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1004), device=model.device)
                        pos_a_loc = list(pos_b_loc)
                    elif u_g < p_val:
                        pos_b_loc = _sample_from_dp_table(p_take=det_row["dp_ac"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1004), device=model.device)
                        pos_a_loc = _sample_from_dp_table(p_take=det_row["dp_a"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1005), device=model.device)
                    else:
                        pos_b_loc = _sample_from_dp_table(p_take=det_row["dp_ac"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1004), device=model.device)
                        pos_a_loc = list(pos_b_loc)
                else:
                    rho_v = float(sol["rho"])
                    z_v = float(sol["z_star"])
                    if u_g < p0_val:
                        grp_b = det_row["dp_c"] if u_in_a < rho_v else det_row["dp_f"]
                        pos_b_loc = _sample_from_dp_table(p_take=grp_b["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1004), device=model.device)
                        if grp_b is det_row["dp_c"] and rho_v > 0.0 and u_sw < min(1.0, max(0.0, (rho_v - z_v) / rho_v)):
                            pos_a_loc = _sample_from_dp_table(p_take=det_row["dp_f"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1005), device=model.device)
                        else:
                            pos_a_loc = list(pos_b_loc)
                    elif u_g < p_val:
                        pos_b_loc = _sample_from_dp_table(p_take=det_row["dp_ac"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1004), device=model.device)
                        grp_a = det_row["dp_c"] if u_in_a < z_v else det_row["dp_f"]
                        pos_a_loc = _sample_from_dp_table(p_take=grp_a["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1005), device=model.device)
                    else:
                        pos_b_loc = _sample_from_dp_table(p_take=det_row["dp_ac"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 1004), device=model.device)
                        pos_a_loc = list(pos_b_loc)

            else:  # forced_cf: F vs C
                pos_a_loc = _sample_from_dp_table(
                    p_take=det_row["dp_f"]["p_take"], k_eff=found_k, n_m=n_m_f,
                    generator=_rng_at(pid, draw, found_step, 1004), device=model.device,
                )
                pos_b_loc = _sample_from_dp_table(
                    p_take=det_row["dp_c"]["p_take"], k_eff=found_k, n_m=n_m_f,
                    generator=_rng_at(pid, draw, found_step, 1005), device=model.device,
                )

            rng_neg_draw = _rng_at(pid, draw, found_step, 1005 if fork_mode == "forced_cf" else 1004)
            pos_neg_loc = _neg_ctrl_independent_draw(u_g, u_in_a, rng_neg_draw)

            # Independent reference draw from Arm B's law for novelty G_0 (dedicated RNG stream 2001..2003)
            u_ref = float(torch.rand((), generator=_rng_at(pid, draw, found_step, 2001), device=model.device, dtype=torch.float64).item())
            u_ref_a = float(torch.rand((), generator=_rng_at(pid, draw, found_step, 2002), device=model.device, dtype=torch.float64).item())
            if ws_bundle is not None:
                pos_ref_loc = list(ws_bundle["subs"][_sample_discrete_cdf(ws_bundle["pmf_b"], _rng_at(pid, draw, found_step, 2003))])
            elif fork_mode == "policy":
                if u_ref < sol["p"]:
                    grp_ref = det_row["dp_c"] if u_ref_a < sol["rho"] else det_row["dp_f"]
                else:
                    grp_ref = det_row["dp_ac"]
                pos_ref_loc = _sample_from_dp_table(p_take=grp_ref["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 2003), device=model.device)
            elif fork_mode == "forced_cf":
                pos_ref_loc = _sample_from_dp_table(p_take=det_row["dp_c"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 2003), device=model.device)
            else:
                if u_ref < sol["p_0"]:
                    pos_ref_loc, _ = _sample_from_A(det_row, found_k, n_m_f, u_ref_a, _rng_at(pid, draw, found_step, 2003))
                else:
                    pos_ref_loc = _sample_from_dp_table(p_take=det_row["dp_ac"]["p_take"], k_eff=found_k, n_m=n_m_f, generator=_rng_at(pid, draw, found_step, 2003), device=model.device)

            pos_a = [int(mask_pos[i]) for i in pos_a_loc]
            pos_b = [int(mask_pos[i]) for i in pos_b_loc]
            pos_neg = [int(mask_pos[i]) for i in pos_neg_loc]
            pos_ref = [int(mask_pos[i]) for i in pos_ref_loc]

            res_a = _rollout_det(x_hist, found_stats, pos_a, p_len, pid, draw, found_step)
            res_b = _rollout_det(x_hist, found_stats, pos_b, p_len, pid, draw, found_step)
            res_neg = _rollout_det(x_hist, found_stats, pos_neg, p_len, pid, draw, found_step)
            res_ref = _rollout_det(x_hist, found_stats, pos_ref, p_len, pid, draw + 1000, found_step)

            neg_total += 1
            if res_neg["slots"] == res_b["slots"]:
                neg_slot_matches += 1
            if res_neg["gen_ids"] == res_b["gen_ids"]:
                neg_gen_ids_matches += 1
            if res_neg["text"] == res_b["text"]:
                neg_text_matches += 1

            comp_positions = [p for p in pos_a if p != abs_l]
            comp_dist = min((abs(p - abs_l) for p in comp_positions), default=0)
            sub_conf = float(found_stats["max_prob"][0, comp_positions].mean().item()) if comp_positions else 0.0
            comp_risk = float(exp_f["r"][0, comp_positions].max().item()) if comp_positions else 0.0
            comp_stop_p = float(sig_f["e"][0, comp_positions].max().item()) if comp_positions else 0.0
            comp_role = "STOP" if comp_stop_p > 0.5 else "LEX"

            pm = found_probe["metrics"]
            forks.append({
                "prompt_id": pid,
                "draw": int(draw),
                "step": int(found_step),
                "fork_step": int(found_step),
                "lead_L": abs_l,
                "right_R": abs_r,
                "w": float(pm["w"][0].item()),
                "d": float(sol["d"]),
                "tv_delay": float(pm["tv_delay"][0].item()),
                "kl_vs_p0": float(pm["kl_vs_p0"][0].item()),
                "p_0": float(sol["p_0"]),
                "p": float(sol["p"]),
                "rho": float(sol["rho"]),
                "z_star": float(sol["z_star"]),
                "exp_D_P0": float(sol["exp_D_P0"]),
                "exp_D_Q": float(sol["exp_D_Q"]),
                "c_ab": float(pm["c_ab"][0].item()),
                "ell_L": float(pm["ell_L"][0].item()),
                "e_R": float(pm["e_R"][0].item()),
                "floor_active": bool(pm["floor_active"][0].item()),
                "delay_active": bool(pm["delay_active"][0].item()),
                "substitute_conf": sub_conf,
                "companion_risk": comp_risk,
                "companion_stop_prob": comp_stop_p,
                "companion_role": comp_role,
                "companion_dist": int(comp_dist),
                "arm_a": res_a,
                "arm_b": res_b,
                "reference": res_ref,
                "neg_ctrl_slots": sorted(pos_neg),
                "neg_ctrl_lead_slot": int(min(pos_neg)) if pos_neg else -1,
                "neg_ctrl_gen_ids": list(res_neg["gen_ids"]),
                "neg_ctrl_raw_text": res_neg["raw_text"],
                "neg_ctrl_text": res_neg["text"],
                "neg_ctrl_exact": bool(res_neg["slots"] == res_b["slots"] and res_neg["gen_ids"] == res_b["gen_ids"]),
            })

    return {
        "protocol": f"pcd_f2_{fork_mode}",
        "pcd_version": PCD_VERSION,
        "pcd_config_hash": cfg.config_hash(),
        "fork_mode": fork_mode,
        "seed": int(seed),
        "k_draws": int(k_draws),
        "n_prompts_total": len(prompts),
        "n_eligible_prompts": len(prompts) - len(ineligible_prompts),
        "ineligible_prompts": ineligible_prompts,
        "negative_control": {
            "n_pairs": neg_total,
            "has_pairs": neg_total > 0,
            "slot_match_rate": float(neg_slot_matches / neg_total) if neg_total else None,
            "gen_ids_match_rate": float(neg_gen_ids_matches / neg_total) if neg_total else None,
            "text_match_rate": float(neg_text_matches / neg_total) if neg_total else None,
            "all_exact_match": bool(neg_total > 0 and neg_slot_matches == neg_total and neg_gen_ids_matches == neg_total),
        },
        "forks": forks,
    }


def score_pcd_forks(
    fork_result: dict[str, Any],
    items_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score PCD F2 forks using exact CoverageQA normalization + mechanism & companion diagnostics."""
    base = score_rcd_v2_forks(fork_result, items_by_id)
    forks = list(fork_result.get("forks") or [])
    if not forks:
        base["negative_control"]["has_pairs"] = False
        base["negative_control"]["all_exact_match"] = False
        return base

    floor_only_n = sum(1 for r in forks if bool(r.get("floor_active")) and not bool(r.get("delay_active")))
    d_gt_0_n = sum(1 for r in forks if float(r.get("d", 0.0)) > 0.0)
    d_weights = [max(0.0, float(r.get("d", 0.0))) for r in forks]
    d_acc_diffs = [float(r["arm_a"]["valid_outcome"]) - float(r["arm_b"]["valid_outcome"]) for r in forks]
    w_sum_d = float(sum(d_weights))
    base["mechanism_telemetry"] = {
        "n_pairs_floor_only": int(floor_only_n),
        "n_pairs_d_gt_0": int(d_gt_0_n),
        "mean_d": float(np.mean([float(r.get("d", 0.0)) for r in forks])),
        "mean_tv_delay": float(np.mean([float(r.get("tv_delay", 0.0)) for r in forks])),
        "mean_kl_vs_p0": float(np.mean([float(r.get("kl_vs_p0", 0.0)) for r in forks])),
        "mean_exp_D_P0": float(np.mean([float(r.get("exp_D_P0", 0.0)) for r in forks])),
        "mean_exp_D_Q": float(np.mean([float(r.get("exp_D_Q", 0.0)) for r in forks])),
        "mean_c_ab": float(np.mean([float(r.get("c_ab", 0.0)) for r in forks])),
        "mean_ell_L": float(np.mean([float(r.get("ell_L", 0.0)) for r in forks])),
        "mean_e_R": float(np.mean([float(r.get("e_R", 0.0)) for r in forks])),
        "mean_substitute_conf": float(np.mean([float(r.get("substitute_conf", 0.0)) for r in forks])),
        "mean_companion_risk": float(np.mean([float(r.get("companion_risk", 0.0)) for r in forks])),
        "companion_stop_share": float(np.mean([float(r.get("companion_role") == "STOP") for r in forks])),
        "d_weighted_delta_acc": float(sum(dw * da for dw, da in zip(d_weights, d_acc_diffs)) / w_sum_d) if w_sum_d > 0.0 else None,
        "natural_d_weighted_delta_acc": float(np.mean([dw * da for dw, da in zip(d_weights, d_acc_diffs)])),
    }
    if fork_result.get("fork_mode") == "forced_cf":
        near_rows = [r for r in forks if int(r.get("companion_dist", 0)) <= 3]
        far_rows = [r for r in forks if int(r.get("companion_dist", 0)) > 3]
        med_w = float(np.median([float(r.get("w", 0.0)) for r in forks]))
        w_lo = [r for r in forks if float(r.get("w", 0.0)) <= med_w]
        w_hi = [r for r in forks if float(r.get("w", 0.0)) > med_w]
        base["companion_stratification"] = {
            "near_dist_le_3": {
                "n_pairs": len(near_rows),
                "delta_acc": float(
                    np.mean([float(r["arm_a"]["valid_outcome"]) - float(r["arm_b"]["valid_outcome"]) for r in near_rows])
                ) if near_rows else None,
            },
            "far_dist_gt_3": {
                "n_pairs": len(far_rows),
                "delta_acc": float(
                    np.mean([float(r["arm_a"]["valid_outcome"]) - float(r["arm_b"]["valid_outcome"]) for r in far_rows])
                ) if far_rows else None,
            },
            "w_le_median": {
                "n_pairs": len(w_lo),
                "delta_acc": float(np.mean([float(r["arm_a"]["valid_outcome"]) - float(r["arm_b"]["valid_outcome"]) for r in w_lo])) if w_lo else None,
            },
            "w_gt_median": {
                "n_pairs": len(w_hi),
                "delta_acc": float(np.mean([float(r["arm_a"]["valid_outcome"]) - float(r["arm_b"]["valid_outcome"]) for r in w_hi])) if w_hi else None,
            },
        }
    return base
