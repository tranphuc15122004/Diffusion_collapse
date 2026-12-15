"""Independent numerical verification and validation checks for RCD_METHOD_SPEC.md."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from random import Random
import json
import math
import unicodedata


NEG_INF = -1e300


def logsumexp(vals: list[float]) -> float:
    finite = [v for v in vals if v > -1e290]
    if not finite:
        return NEG_INF
    mx = max(finite)
    return mx + math.log(sum(math.exp(v - mx) for v in finite))


def kl_bern(p: float, q: float) -> float:
    out = 0.0
    if p > 1e-18:
        out += p * math.log(p / q)
    if 1.0 - p > 1e-18:
        out += (1.0 - p) * math.log((1.0 - p) / (1.0 - q))
    return out


def compute_slot_stats(
    masks: list[int],
    B: int,
    e: list[float],
    l_prob: list[float],
    committed_lex: list[int] | None = None,
) -> tuple[float, list[float]]:
    """Compute D^l and normalized additive lexical exposure r_i for each mask."""
    M = len(masks)
    committed_before_B = [j for j in (committed_lex or []) if j < B]
    D_l = max(1.0, float(len(committed_before_B)) + sum(l_prob[idx] for idx, pos in enumerate(masks) if pos < B))

    # Build sparse sorted pre-boundary lexical contributions for suffix scan in O(M + |committed_lex|)
    items: list[tuple[int, float]] = [(pos, 1.0) for pos in committed_before_B]
    for idx, pos in enumerate(masks):
        if pos < B:
            items.append((pos, l_prob[idx]))
    items.sort(key=lambda x: x[0])

    # Suffix sum strictly to the right of pos
    suffix_by_pos: dict[int, float] = {}
    running = 0.0
    for pos, mass in reversed(items):
        suffix_by_pos[pos] = running
        running += mass

    r = [
        (e[idx] * suffix_by_pos[pos] / D_l) if pos < B else 0.0
        for idx, pos in enumerate(masks)
    ]
    return D_l, r


def solve_rcd_dp(
    masks: list[int],
    B: int,
    m: list[float],
    e: list[float],
    l_prob: list[float],
    k: int,
    tau: float = 0.15,
    lam: float = 18.0,
    eta: float = 0.02,
    floor_mode: str = "squared",
    neighbor_bit: bool = False,
    committed_lex: list[int] | None = None,
) -> dict:
    """Exact O(kM + IM) ordinary-KL RCD DP + centered safeguarded dual solver."""
    M = len(masks)
    assert masks == sorted(masks) and len(set(masks)) == M
    assert 0 <= k <= M
    assert floor_mode in ("squared", "proportional")

    if k == 0:
        return {
            "nu": 0.0,
            "zeta_star": 0.0,
            "zeta_hi": 0.0,
            "A_star": 0.0,
            "target": 0.0,
            "logZ": 0.0,
            "subset_prob": (lambda S: 1.0 if len(S) == 0 else 0.0),
        }

    D_l, r = compute_slot_stats(masks, B, e, l_prob, committed_lex=committed_lex)
    u = [m[j] / tau - lam * r[j] for j in range(M)]
    a = [l_prob[j] if masks[j] < B else 0.0 for j in range(M)]

    if k == M:
        A_val = a[0]
        return {
            "nu": 0.0,
            "zeta_star": 0.0,
            "zeta_hi": 0.0,
            "A_star": A_val,
            "target": eta * (A_val ** 2 if floor_mode == "squared" else A_val),
            "logZ": sum(u),
            "subset_prob": (lambda S: 1.0 if tuple(S) == tuple(range(M)) else 0.0),
        }

    if not neighbor_bit:
        E = [[NEG_INF] * (k + 1) for _ in range(M + 1)]
        for j in range(M + 1):
            E[j][0] = 0.0
        for j in range(M - 1, -1, -1):
            for b in range(1, min(k, M - j) + 1):
                E[j][b] = logsumexp([E[j + 1][b], u[j] + E[j + 1][b - 1]])
        d_lead = [u[j] + E[j + 1][k - 1] for j in range(M - k + 1)]
        nbr_pen = [0.0] * M
    else:
        nbr_pen = [
            (lam * e[j] * l_prob[j - 1] / D_l)
            if (masks[j] < B and j > 0 and masks[j - 1] == masks[j] - 1)
            else 0.0
            for j in range(M)
        ]
        E_nb = [[[NEG_INF, NEG_INF] for _ in range(k + 1)] for _ in range(M + 1)]
        for j in range(M + 1):
            E_nb[j][0][0] = 0.0
            E_nb[j][0][1] = 0.0
        for j in range(M - 1, -1, -1):
            for b in range(1, min(k, M - j) + 1):
                for pt in (0, 1):
                    pen = nbr_pen[j] if pt == 0 else 0.0
                    E_nb[j][b][pt] = logsumexp([E_nb[j + 1][b][0], u[j] - pen + E_nb[j + 1][b - 1][1]])
        d_lead = [(u[j] - nbr_pen[j]) + E_nb[j + 1][k - 1][1] for j in range(M - k + 1)]

    a_lead = a[: M - k + 1]
    A_star = max(a_lead)
    logZ_ref = logsumexp(d_lead)

    def eval_zeta(zeta: float) -> tuple[float, float, float, list[float]]:
        if A_star <= 0.0:
            lw = d_lead
            Z = logZ_ref
            ps = [math.exp(x - Z) for x in lw]
            return 0.0, 0.0, Z, ps
        x = [aj / A_star for aj in a_lead]
        b_prime = (eta * A_star) if floor_mode == "squared" else eta
        # Center logits around b_prime to preserve machine precision at large zeta
        lw = [d_lead[j] + zeta * (x[j] - b_prime) for j in range(len(d_lead))]
        Z_cent = logsumexp(lw)
        ps = [math.exp(v - Z_cent) for v in lw]
        mean_x = sum(p * xj for p, xj in zip(ps, x))
        var_x = sum(p * (xj - mean_x) ** 2 for p, xj in zip(ps, x))
        logZ_full = Z_cent + zeta * b_prime
        return mean_x, var_x, logZ_full, ps

    target = (eta * A_star * A_star) if floor_mode == "squared" else (eta * A_star)
    b_prime = (eta * A_star) if floor_mode == "squared" else eta

    if A_star <= 0.0 or eta <= 0.0:
        zeta_star = 0.0
        zeta_hi = 0.0
        _, _, logZ_full, p_lead = eval_zeta(0.0)
    else:
        mean_x0, _, logZ0, p_lead0 = eval_zeta(0.0)
        p_star = sum(p for p, aj in zip(p_lead0, a_lead) if abs(aj - A_star) <= 1e-14)
        zeta_hi = (-math.log(max(p_star, 1e-300))) / max(1.0 - b_prime, 1e-15)
        if mean_x0 >= b_prime - 1e-14:
            zeta_star = 0.0
            logZ_full = logZ0
            p_lead = p_lead0
        else:
            lo, hi = 0.0, max(1.0, zeta_hi)
            # Ensure bracket covers target even in sub-ulp edge cases
            while eval_zeta(hi)[0] < b_prime:
                hi *= 2.0
            zeta = 0.5 * (lo + hi)
            for _ in range(100):
                mx, vx, logZ_full, p_lead = eval_zeta(zeta)
                diff = mx - b_prime
                if abs(diff) < 1e-14 or (hi - lo) <= 1e-14 * max(1.0, zeta):
                    break
                if diff < 0.0:
                    lo = zeta
                else:
                    hi = zeta
                if vx > 1e-18:
                    cand = zeta - diff / vx
                    zeta = cand if (lo < cand < hi) else 0.5 * (lo + hi)
                else:
                    zeta = 0.5 * (lo + hi)
            zeta_star = zeta
            _, _, logZ_full, p_lead = eval_zeta(zeta_star)

    nu = (zeta_star / A_star) if A_star > 0.0 else 0.0

    def subset_prob(S: tuple[int, ...]) -> float:
        if len(S) != k:
            return 0.0
        i1 = S[0]
        if i1 > M - k:
            return 0.0
        prob = p_lead[i1]
        b_rem = k - 1
        S_rest = set(S[1:])
        pt = 1
        for j in range(i1 + 1, M):
            if b_rem == 0:
                break
            if not neighbor_bit:
                log_take = u[j] + E[j + 1][b_rem - 1] - E[j][b_rem]
            else:
                pen = nbr_pen[j] if pt == 0 else 0.0
                log_take = (u[j] - pen) + E_nb[j + 1][b_rem - 1][1] - E_nb[j][b_rem][pt]
            p_take = min(1.0, max(0.0, math.exp(log_take)))
            if j in S_rest:
                prob *= p_take
                b_rem -= 1
                pt = 1
            else:
                prob *= (1.0 - p_take)
                pt = 0
        return prob

    return {
        "nu": nu,
        "zeta_star": zeta_star,
        "zeta_hi": zeta_hi,
        "A_star": A_star,
        "target": target,
        "logZ": logZ_full,
        "D_l": D_l,
        "r": r,
        "nbr_pen": nbr_pen,
        "subset_prob": subset_prob,
    }


def verify_dp_grid() -> dict:
    rng = Random(20261215)
    configs = 0
    total_subsets = 0
    binding_cases = 0
    max_prob_err = 0.0
    max_norm_err = 0.0
    max_constr_viol = 0.0
    max_logz_err = 0.0
    max_suffix_err = 0.0
    max_level_err = 0.0
    bracket_violations = 0

    for M in range(1, 9):
        for k in range(1, M + 1):
            for _ in range(30):
                canvas_L = M + rng.randint(0, 6)
                masks = sorted(rng.sample(range(canvas_L), M))
                committed_lex = [pos for pos in range(canvas_L) if pos not in masks and rng.random() < 0.35]
                B = rng.choice([canvas_L, masks[-1], masks[M // 2], masks[0]])
                m = [rng.uniform(0.05, 0.99) for _ in range(M)]
                e = []
                l_prob = []
                for _i in range(M):
                    mode = rng.random()
                    if mode < 0.2:
                        # Saturated stop
                        e.append(1.0)
                        l_prob.append(0.0)
                    elif mode < 0.4:
                        # Pure formatting/stop
                        ei = rng.uniform(0.0, 0.9)
                        e.append(ei)
                        l_prob.append(0.0)
                    else:
                        ei = rng.uniform(0.0, 0.9)
                        li = (1.0 - ei) * rng.uniform(0.1, 1.0)
                        e.append(ei)
                        l_prob.append(li)
                tau = 0.15
                lam = rng.choice([0.0, 6.0, 18.0])
                eta = rng.choice([0.0, 0.02, 0.05, 0.5, 0.99])
                floor_mode = rng.choice(["squared", "proportional"])
                neighbor_bit = rng.choice([False, True])

                res = solve_rcd_dp(
                    masks, B, m, e, l_prob, k,
                    tau=tau, lam=lam, eta=eta,
                    floor_mode=floor_mode, neighbor_bit=neighbor_bit,
                    committed_lex=committed_lex,
                )

                subs = list(combinations(range(M), k))
                total_subsets += len(subs)
                D_l = res.get("D_l", 1.0)
                r = res.get("r", [0.0] * M)
                nbr_pen = res.get("nbr_pen", [0.0] * M)
                nu = res["nu"]

                # Brute-force reference P_lam and Q*
                ref_lws = []
                q_lws = []
                A1_vals = []
                Rbar_vals = []
                Ptau_lws = []
                for S in subs:
                    S_set = set(S)
                    ptau = sum(m[idx] / tau for idx in S)
                    rbar = sum(r[idx] for idx in S)
                    if neighbor_bit and k > 0:
                        for idx in S:
                            if (idx - 1) not in S_set and (masks[idx] < B) and idx > 0 and masks[idx - 1] == masks[idx] - 1:
                                rbar += (e[idx] * l_prob[idx - 1] / D_l)
                    a1 = l_prob[S[0]] if masks[S[0]] < B else 0.0
                    base_lw = ptau - lam * rbar
                    ref_lws.append(base_lw)
                    q_lws.append(base_lw + nu * a1)
                    Ptau_lws.append(ptau)
                    A1_vals.append(a1)
                    Rbar_vals.append(rbar)

                Z_ref = logsumexp(ref_lws)
                Z_q = logsumexp(q_lws)
                Q_bf = [math.exp(lw - Z_q) for lw in q_lws]
                P_lam_bf = [math.exp(lw - Z_ref) for lw in ref_lws]
                Q_dp = [res["subset_prob"](S) for S in subs]

                max_prob_err = max(max_prob_err, max(abs(a - b) for a, b in zip(Q_dp, Q_bf)))
                max_norm_err = max(max_norm_err, abs(sum(Q_dp) - 1.0))
                if 0 < k < M:
                    max_logz_err = max(max_logz_err, abs(res["logZ"] - Z_q))

                mean_A = sum(q * a1 for q, a1 in zip(Q_dp, A1_vals))
                max_constr_viol = max(max_constr_viol, res["target"] - mean_A)

                if nu > 1e-12:
                    binding_cases += 1
                    if res["zeta_star"] > res["zeta_hi"] + 1e-12:
                        bracket_violations += 1

                # Conditional suffix invariance check wrt P_lam
                by_lead: dict[int, list[int]] = {}
                for idx, S in enumerate(subs):
                    by_lead.setdefault(S[0], []).append(idx)
                for idxs in by_lead.values():
                    if len(idxs) <= 1:
                        continue
                    q_sum = sum(Q_dp[idx] for idx in idxs)
                    p_sum = sum(P_lam_bf[idx] for idx in idxs)
                    for idx in idxs:
                        max_suffix_err = max(max_suffix_err, abs(Q_dp[idx] / q_sum - P_lam_bf[idx] / p_sum))

                # Level-set P_tau preservation (non-neighbor base case)
                if not neighbor_bit and len(subs) >= 2:
                    buckets: dict[tuple[float, float], list[int]] = {}
                    for idx in range(len(subs)):
                        key = (round(A1_vals[idx], 11), round(Rbar_vals[idx], 11))
                        buckets.setdefault(key, []).append(idx)
                    for idxs in buckets.values():
                        if len(idxs) >= 2:
                            i_a, i_b = idxs[0], idxs[1]
                            if abs(A1_vals[i_a] - A1_vals[i_b]) < 1e-13 and abs(Rbar_vals[i_a] - Rbar_vals[i_b]) < 1e-13:
                                ratio_q = Q_dp[i_a] / Q_dp[i_b]
                                ratio_ptau = math.exp(Ptau_lws[i_a] - Ptau_lws[i_b])
                                max_level_err = max(max_level_err, abs(math.log(ratio_q / ratio_ptau)))

                configs += 1

    assert max_prob_err < 1e-12, max_prob_err
    assert max_norm_err < 1e-12, max_norm_err
    assert max_constr_viol < 1e-12, max_constr_viol
    assert max_logz_err < 1e-12, max_logz_err
    assert max_suffix_err < 1e-12, max_suffix_err
    assert max_level_err < 1e-12, max_level_err
    assert bracket_violations == 0, bracket_violations

    return {
        "configs": configs,
        "total_subsets": total_subsets,
        "binding_cases": binding_cases,
        "max_prob_err": max_prob_err,
        "max_norm_err": max_norm_err,
        "max_constr_viol": max_constr_viol,
        "max_logz_err": max_logz_err,
        "max_suffix_err": max_suffix_err,
        "max_level_err": max_level_err,
        "bracket_violations": bracket_violations,
    }


def _solve_enum(log_base: list[float], A1: list[float], target: float) -> tuple[float, list[float], list[float]]:
    Zb = logsumexp(log_base)
    PR = [math.exp(x - Zb) for x in log_base]
    A_star = max(A1)
    if A_star <= 0.0 or target <= 0.0:
        return 0.0, PR, PR
    m0 = sum(p * a for p, a in zip(PR, A1))
    if m0 >= target - 1e-14:
        return 0.0, PR, PR
    b_prime = target / A_star
    x = [a / A_star for a in A1]

    def eval_zeta(z: float) -> tuple[float, float, list[float]]:
        lw = [log_base[idx] + z * (x[idx] - b_prime) for idx in range(len(log_base))]
        Z = logsumexp(lw)
        ps = [math.exp(v - Z) for v in lw]
        mx = sum(p * xi for p, xi in zip(ps, x))
        vx = sum(p * (xi - mx) ** 2 for p, xi in zip(ps, x))
        return mx, vx, ps

    lo, hi = 0.0, 1.0
    while eval_zeta(hi)[0] < b_prime:
        hi *= 2.0
    z = 0.5 * (lo + hi)
    for _ in range(100):
        mx, vx, ps = eval_zeta(z)
        diff = mx - b_prime
        if abs(diff) < 1e-14 or (hi - lo) <= 1e-14 * max(1.0, z):
            break
        if diff < 0.0:
            lo = z
        else:
            hi = z
        if vx > 1e-18:
            cand = z - diff / vx
            z = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        else:
            z = 0.5 * (lo + hi)
    _, _, ps = eval_zeta(z)
    return z / A_star, ps, PR


def verify_theorems() -> dict:
    rng = Random(20261215)
    max_cp_pl_viol = 0.0
    max_exp_factor_viol = 0.0
    max_sym_kl_viol = 0.0
    max_replay_tv_viol = 0.0
    max_logit_tv_viol = 0.0
    max_vanish_viol = 0.0
    max_explicit_vanish_viol = 0.0
    max_monotone_viol = 0.0
    max_binary_kl_err = 0.0
    max_a_full_gap_viol = 0.0
    max_schur_deriv_err = 0.0
    schur_checked = 0

    for trial in range(400):
        M = rng.randint(3, 7)
        k = rng.randint(1, min(4, M))
        B = rng.choice([M, M - 1, max(1, M - 2)])
        m = [rng.uniform(0.05, 0.99) for _ in range(M)]
        e = [rng.uniform(0.0, 0.95) for _ in range(M)]
        l_prob = [(1.0 - e[i]) * rng.uniform(0.0, 1.0) for i in range(M)]
        f_prob = [max(0.0, 1.0 - e[i] - l_prob[i]) for i in range(M)]
        if trial % 5 == 0:
            l_prob = [x * 0.02 for x in l_prob]
            f_prob = [max(0.0, 1.0 - e[i] - l_prob[i]) for i in range(M)]

        tau = 0.15
        lam = rng.choice([0.0, 6.0, 18.0])
        eta = rng.choice([0.02, 0.05, 0.25])

        D_l = max(1.0, sum(l_prob[j] for j in range(B)))
        Lam = [sum(l_prob[j] for j in range(i + 1, B)) if i < B else 0.0 for i in range(M)]
        r = [(e[i] * Lam[i] / D_l) if i < B else 0.0 for i in range(M)]

        subs = list(combinations(range(M), k))
        log_cp = [sum(m[i] / tau for i in S) for S in subs]
        Z_cp = logsumexp(log_cp)
        P_cp = [math.exp(x - Z_cp) for x in log_cp]

        if k == 2:
            v = [math.exp(mi / tau) for mi in m]
            sv = sum(v)
            xmax = max(vi / sv for vi in v)
            P_pl = [(v[i] * v[j] / sv) * (1.0 / (sv - v[i]) + 1.0 / (sv - v[j])) for i, j in subs]
            tv_cp_pl = 0.5 * sum(abs(a - b) for a, b in zip(P_pl, P_cp))
            bnd_cp_pl = (1.0 - math.sqrt(1.0 - xmax)) / (1.0 + math.sqrt(1.0 - xmax))
            max_cp_pl_viol = max(max_cp_pl_viol, tv_cp_pl - bnd_cp_pl)

        R_ex, R_bar, A1, A_full = [], [], [], []
        for S in subs:
            surv = 1.0
            re_s = 0.0
            ra_s = 0.0
            for i in S:
                if i < B:
                    re_s += surv * r[i]
                    ra_s += r[i]
                    surv *= (1.0 - e[i])
            max_exp_factor_viol = max(max_exp_factor_viol, re_s - ra_s, ra_s - k * re_s)
            R_ex.append(re_s)
            R_bar.append(ra_s)
            a1 = l_prob[S[0]] if S[0] < B else 0.0
            A1.append(a1)
            # Full lexical opportunity within subset S
            af = 0.0
            f_prod = 1.0
            for i in S:
                if i >= B:
                    break
                af += f_prod * l_prob[i]
                f_prod *= f_prob[i]
            A_full.append(af)
            f0 = f_prob[S[0]] if S[0] < B else 0.0
            max_a_full_gap_viol = max(max_a_full_gap_viol, a1 - af, (af - a1) - f0)

        A_star = max(A1)
        target = eta * (A_star ** 2)

        nu_bar, Q_bar, P_lam = _solve_enum([lp - lam * rb for lp, rb in zip(log_cp, R_bar)], A1, target)
        nu_ex, Q_ex, _ = _solve_enum([lp - lam * re for lp, re in zip(log_cp, R_ex)], A1, target)

        # Theorem 2: Q_R vs Q_Rbar certificates
        Delta = [rb - re for rb, re in zip(R_bar, R_ex)]
        sym_kl = sum(
            (qe * math.log(qe / qa) if qe > 1e-18 else 0.0)
            + (qa * math.log(qa / qe) if qa > 1e-18 else 0.0)
            for qe, qa in zip(Q_ex, Q_bar)
        )
        rhs = lam * (sum(qe * d for qe, d in zip(Q_ex, Delta)) - sum(qa * d for qa, d in zip(Q_bar, Delta)))
        tv_ea = 0.5 * sum(abs(qe - qa) for qe, qa in zip(Q_ex, Q_bar))
        tv_replay_bnd = 0.5 * math.sqrt(max(0.0, lam * sum(qe * d for qe, d in zip(Q_ex, Delta))))
        r_sorted = sorted(r, reverse=True)
        tv_logit_bnd = min(1.0, (lam / 4.0) * sum(r_sorted[: max(0, k - 1)]))
        max_sym_kl_viol = max(max_sym_kl_viol, sym_kl - rhs)
        max_replay_tv_viol = max(max_replay_tv_viol, tv_ea - tv_replay_bnd)
        max_logit_tv_viol = max(max_logit_tv_viol, tv_ea - tv_logit_bnd)

        # Theorem 3: vanishing intervention + explicit log(1/P_lam(G_*)) bound
        if A_star > 0.0:
            p_G = sum(p for p, a in zip(P_lam, A1) if abs(a - A_star) <= 1e-14)
            kl_qp = sum(q * math.log(q / p) for q, p in zip(Q_bar, P_lam) if q > 1e-18)
            bnd1 = eta * A_star * math.log(1.0 / p_G)
            bnd2 = eta * A_star * (math.log(math.comb(M, k)) + k / tau + lam * k)
            max_vanish_viol = max(max_vanish_viol, kl_qp - bnd1)
            max_explicit_vanish_viol = max(max_explicit_vanish_viol, math.log(1.0 / p_G) - (math.log(math.comb(M, k)) + k / tau + lam * k))

        # Theorem 3: risk monotonicity in lambda
        lam2 = lam + 3.5
        _, Q_bar2, _ = _solve_enum([lp - lam2 * rb for lp, rb in zip(log_cp, R_bar)], A1, target)
        ER1 = sum(q * rb for q, rb in zip(Q_bar, R_bar))
        ER2 = sum(q * rb for q, rb in zip(Q_bar2, R_bar))
        max_monotone_viol = max(max_monotone_viol, ER2 - ER1)

        # Theorem 3: binary starvation KL check
        if trial < 50:
            A_bin = [1.0 if (a >= A_star * 0.5 and A_star > 0.0) else 0.0 for a in A1]
            if 0.0 < max(A_bin) and min(A_bin) < max(A_bin):
                p_bin = sum(p for p, ab in zip(P_lam, A_bin) if ab == 1.0)
                if p_bin < eta:
                    _, Q_bin, _ = _solve_enum([lp - lam * rb for lp, rb in zip(log_cp, R_bar)], A_bin, eta)
                    kl_bin = sum(q * math.log(q / p) for q, p in zip(Q_bin, P_lam) if q > 1e-18)
                    max_binary_kl_err = max(max_binary_kl_err, abs(kl_bin - kl_bern(eta, p_bin)))

        # Appendix A: Schur-complement derivative check on regular binding states
        if nu_bar > 1e-6 and schur_checked < 40:
            var_A = sum(q * (a - target) ** 2 for q, a in zip(Q_bar, A1))
            if var_A > 1e-8:
                eps = 1e-5
                _, Q_p, _ = _solve_enum([lp - (lam + eps) * rb for lp, rb in zip(log_cp, R_bar)], A1, target)
                _, Q_m, _ = _solve_enum([lp - (lam - eps) * rb for lp, rb in zip(log_cp, R_bar)], A1, target)
                dER_fd = (sum(q * rb for q, rb in zip(Q_p, R_bar)) - sum(q * rb for q, rb in zip(Q_m, R_bar))) / (2.0 * eps)
                mean_R = sum(q * rb for q, rb in zip(Q_bar, R_bar))
                var_R = sum(q * (rb - mean_R) ** 2 for q, rb in zip(Q_bar, R_bar))
                cov_RA = sum(q * (rb - mean_R) * (a - target) for q, rb, a in zip(Q_bar, R_bar, A1))
                dER_exact = -var_R + (cov_RA ** 2) / var_A
                max_schur_deriv_err = max(max_schur_deriv_err, abs(dER_fd - dER_exact))
                schur_checked += 1

    assert max_cp_pl_viol <= 1e-12, max_cp_pl_viol
    assert max_exp_factor_viol <= 1e-12, max_exp_factor_viol
    assert max_sym_kl_viol <= 1e-12, max_sym_kl_viol
    assert max_replay_tv_viol <= 1e-12, max_replay_tv_viol
    assert max_logit_tv_viol <= 1e-12, max_logit_tv_viol
    assert max_vanish_viol <= 1e-12, max_vanish_viol
    assert max_explicit_vanish_viol <= 1e-12, max_explicit_vanish_viol
    assert max_monotone_viol <= 1e-12, max_monotone_viol
    assert max_binary_kl_err <= 1e-12, max_binary_kl_err
    assert max_a_full_gap_viol <= 1e-12, max_a_full_gap_viol
    assert max_schur_deriv_err <= 1e-5, max_schur_deriv_err

    return {
        "trials": 400,
        "schur_checked": schur_checked,
        "max_cp_pl_viol": max_cp_pl_viol,
        "max_exp_factor_viol": max_exp_factor_viol,
        "max_sym_kl_viol": max_sym_kl_viol,
        "max_replay_tv_viol": max_replay_tv_viol,
        "max_logit_tv_viol": max_logit_tv_viol,
        "max_vanish_viol": max_vanish_viol,
        "max_explicit_vanish_viol": max_explicit_vanish_viol,
        "max_monotone_viol": max_monotone_viol,
        "max_binary_kl_err": max_binary_kl_err,
        "max_a_full_gap_viol": max_a_full_gap_viol,
        "max_schur_deriv_err": max_schur_deriv_err,
    }


def is_fmt_text(text: str) -> bool:
    """Narrow Unicode formatting predicate: whitespace + Cc/Cf only (preserves private-use & combining marks)."""
    return all(ch.isspace() or unicodedata.category(ch) in {"Cc", "Cf"} for ch in text)


def verify_examples_and_tokenizer() -> dict:
    # 1. Proportional-floor singularity vs squared floor (l=0.02, e=0.98, P_R(G)=5e-5, eta=0.05)
    a, p_r, eta = 0.02, 0.00005, 0.05
    q_prop = max(p_r, eta)
    kl_prop = kl_bern(q_prop, p_r)
    q_sq = max(p_r, eta * a)
    kl_sq = kl_bern(q_sq, p_r)
    assert abs(q_prop - 0.05) < 1e-12
    assert abs(kl_prop - 0.296706635) < 1e-6
    assert abs(q_sq - 0.001) < 1e-12

    # 2. Additive vs exact reversal: l=(0, 0.5, 0, 0, 1, 0), lam=18
    l_ex = [0.0, 0.5, 0.0, 0.0, 1.0, 0.0]
    e_ex = [1.0 - x for x in l_ex]
    D_l = sum(l_ex)
    Lam = [sum(l_ex[i + 1 :]) for i in range(6)]
    r = [e_ex[i] * Lam[i] / D_l for i in range(6)]
    R_23 = r[2] + (1.0 - e_ex[2]) * r[3]
    Rb_23 = r[2] + r[3]
    R_05 = r[0] + (1.0 - e_ex[0]) * r[5]
    Rb_05 = r[0] + r[5]
    assert abs(R_23 - 2.0 / 3.0) < 1e-12
    assert abs(Rb_23 - 4.0 / 3.0) < 1e-12
    assert abs(R_05 - 1.0) < 1e-12
    assert abs(Rb_05 - 1.0) < 1e-12

    # 3. CP15 vs PL15 four synthetic k=2 configs
    cp_pl_rows = []
    for label, m_vec in [
        ("61@0.99+3@0.125", [0.99] * 61 + [0.125] * 3),
        ("61@0.99+3@0.50", [0.99] * 61 + [0.50] * 3),
        ("63@0.35+1@1.00", [0.35] * 63 + [1.00]),
        ("127@0.40+1@1.00", [0.40] * 127 + [1.00]),
    ]:
        v = [math.exp(mi / 0.15) for mi in m_vec]
        sv = sum(v)
        # Compute exact TV by grouping slot types (identical weights)
        subs = list(combinations(range(len(m_vec)), 2))
        Z_cp = sum(v[i] * v[j] for i, j in subs)
        tv = 0.0
        for i, j in subs:
            p_cp = (v[i] * v[j]) / Z_cp
            p_pl = (v[i] * v[j] / sv) * (1.0 / (sv - v[i]) + 1.0 / (sv - v[j]))
            tv += 0.5 * abs(p_pl - p_cp)
        cp_pl_rows.append((label, tv))

    # 4. Tokenizer FMT predicate unit checks
    assert is_fmt_text("")
    assert is_fmt_text("\n")
    assert is_fmt_text("  \t\r\n")
    assert is_fmt_text("\u200b")
    assert not is_fmt_text("\ue000")  # Private-use Co -> LEX
    assert not is_fmt_text("\u0301")  # Combining mark Mn -> LEX
    assert not is_fmt_text("Flute")

    return {
        "prop_q": q_prop,
        "prop_kl": kl_prop,
        "sq_q": q_sq,
        "sq_kl": kl_sq,
        "cp_pl_rows": cp_pl_rows,
    }


def verify_archived_val_unseen() -> dict | None:
    root = Path(__file__).resolve().parents[2]
    split_path = root / "configs/split_manifest.json"
    p2c_dir = root / "results/stage2_phase2c"
    if not split_path.exists() or not p2c_dir.exists():
        return None
    try:
        import numpy as np
    except ImportError:
        return None

    manifest = json.loads(split_path.read_text())
    covqa_val = set(manifest["splits"]["coverageqa"]["val_unseen"])
    covqa_test = set(manifest["splits"]["coverageqa"]["test_unseen"])
    inf_val = set(manifest["splits"]["infinity_chat100"]["val_unseen"])
    inf_test = set(manifest["splits"]["infinity_chat100"]["test_unseen"])
    assert covqa_val.isdisjoint(covqa_test)
    assert inf_val.isdisjoint(inf_test)

    schedules: dict[str, set[tuple[int, ...]]] = {}
    for model in ("dream", "llada"):
        for task, ids in [("covqa", covqa_val), ("infchat", inf_val)]:
            key = f"{model}_{task}"
            schedules[key] = set()
            run_dir = p2c_dir / f"p2c_{model}_{task}_m3_rac318_s101" / "trajectories"
            if not run_dir.exists():
                continue
            for qid in sorted(ids):
                assert qid not in covqa_test and qid not in inf_test
                z = np.load(run_dir / f"{qid}.npz")
                us = z["unmask_steps"]
                # Count writes per 1-indexed step across all K=8 draws
                T_max = int(us.max())
                for draw_idx in range(us.shape[0]):
                    counts = tuple(int((us[draw_idx] == step).sum()) for step in range(1, T_max + 1))
                    schedules[key].add(counts)
    return {k: [sorted(set(s)), len(s), (min(next(iter(s))), next(iter(s))[0], next(iter(s))[-1]) if len(s) == 1 else None] for k, s in schedules.items() if s}


if __name__ == "__main__":
    dp_res = verify_dp_grid()
    print(f"DP Grid: {dp_res['configs']} configs, {dp_res['total_subsets']} subsets, "
          f"binding={dp_res['binding_cases']}, max_prob_err={dp_res['max_prob_err']:.3e}, "
          f"max_norm_err={dp_res['max_norm_err']:.3e}, max_constr_viol={dp_res['max_constr_viol']:.3e}, "
          f"max_logz_err={dp_res['max_logz_err']:.3e}, max_suffix_err={dp_res['max_suffix_err']:.3e}, "
          f"max_level_err={dp_res['max_level_err']:.3e}, bracket_viol={dp_res['bracket_violations']}")

    thm_res = verify_theorems()
    print(f"Theorems (400 random states, schur={thm_res['schur_checked']}): "
          f"CP-PL={thm_res['max_cp_pl_viol']:.3e}, R<=Rbar<=kR={thm_res['max_exp_factor_viol']:.3e}, "
          f"SymKL={thm_res['max_sym_kl_viol']:.3e}, ReplayTV={thm_res['max_replay_tv_viol']:.3e}, "
          f"LogitTV={thm_res['max_logit_tv_viol']:.3e}, Vanish={thm_res['max_vanish_viol']:.3e}, "
          f"LogBound={thm_res['max_explicit_vanish_viol']:.3e}, Monotone={thm_res['max_monotone_viol']:.3e}, "
          f"BinKL={thm_res['max_binary_kl_err']:.3e}, AfullGap={thm_res['max_a_full_gap_viol']:.3e}, "
          f"SchurDeriv={thm_res['max_schur_deriv_err']:.3e}")

    ex_res = verify_examples_and_tokenizer()
    print(f"Examples: prop(q={ex_res['prop_q']:.4f}, kl={ex_res['prop_kl']:.4f}) vs "
          f"sq(q={ex_res['sq_q']:.4f}, kl={ex_res['sq_kl']:.6f}); "
          f"CP-PL TV={[(lbl, round(val, 8)) for lbl, val in ex_res['cp_pl_rows']]}")

    arch_res = verify_archived_val_unseen()
    if arch_res is not None:
        print("Archived val_unseen schedules (s101):", {k: (v[1], v[2]) for k, v in arch_res.items()})
