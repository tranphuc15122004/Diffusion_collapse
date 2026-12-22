"""Causal per-draw controls for the PCD 01 -> 00 transfer. No model calls."""
from __future__ import annotations

import math
import numpy as np

from src.rcd_sampler import ROLE_LEX, ROLE_STOP

# Two batches of three predeclared ablations. K refers to the experiment,
# never to the number of rows present in a particular decoder call.
K = 8
MODES = ("paired_safe", "paired_collision", "paired_joint",
         "paired_bound", "paired_boost", "paired_frontier")
FIELDS = ("ns_score", "novel_l", "repeat_r", "drift_r", "drift_tail",
          "open_tail", "future_loss", "race_prob", "mean_wait", "eta_row",
          "gain0", "matched_history")


def novelty(sparse, roles, *, lexical: bool, k: int = K) -> float:
    """P(a token is absent from k-1 iid peers) under a conditional local law."""
    if k < 2:
        raise ValueError("k must be at least 2")
    ids, p = sparse
    keep = roles[ids] == ROLE_LEX if lexical else roles[ids] != ROLE_STOP
    q = p[keep].astype(np.float64, copy=False)
    total = float(q.sum())
    if total <= 0:
        return 0.0
    q = q / total
    return float(np.clip(q @ ((1.0 - q) ** (k - 1)), 0, 1))


def _drift(entries, position, roles):
    """Mean one-step TV on sparse token laws, plus current non-STOP mass."""
    previous = None
    changes = []
    mass = 0.0
    for entry in entries:
        row = entry.sparse_probs.get(position)
        if row is None:
            # Committed, out of canvas or beyond a written stop.
            previous, changes, mass = None, [], 0.0
            continue
        ids, p = row
        p = p.astype(np.float64, copy=False)
        p = p / p.sum()
        mass = float(np.clip(p[roles[ids] != ROLE_STOP].sum(), 0, 1))
        if previous is not None:
            old_ids, old_p = previous
            _, left, right = np.intersect1d(old_ids, ids, assume_unique=True, return_indices=True)
            overlap = np.minimum(old_p[left], p[right]).sum()
            changes.append(float(np.clip(1 - overlap, 0, 1)))
        previous = ids, p
    return (sum(changes) / len(changes) if changes else 0.0), mass


def race_loss(*, p, rho0, rho1, masks, open_r, drift_r, open_tail, drift_tail):
    """Frozen race after 00. Return P(L first), conditional loss proxy, mean R time.

    The final step is forced. Of the pre-L paths, only 10 enters the post-L
    state. Once there we approximate the R hazard by its current marginal.
    """
    horizon = masks // 2 - 1
    if horizon < 2:
        return 0.0, 0.0, 0.0
    a, b = p * (1 - rho1), (1 - p) * (1 - rho0)
    hazard = p * rho1 + (1 - p) * rho0
    pre, post = 1.0, 0.0
    success = loss = time = 0.0
    for h in range(1, horizon + 1):
        done = post if h == horizon else post * hazard
        # Union bound on loss of a currently open site by time h, given R open.
        union = min(open_r, h * drift_r) + min(open_tail, h * drift_tail)
        bound = min(1.0, union / open_r) if open_r > 0 else 1.0
        success += done
        loss += done * bound
        time += done * h
        post, pre = post - done + pre * a, pre * b
    if success <= 0:
        return 0.0, 0.0, 0.0
    return success, min(1.0, loss / success), time / success


def adaptive_eta(eta, n):
    """Bounded odds tilt. The original zero floor before step 2 stays zero."""
    odds_factor = 2.0 ** (2.0 * n - 1.0)
    return eta * odds_factor / (1 - eta + eta * odds_factor)


def control(mode, n, repeat, loss):
    """Multiplier for the NonStop score and separate inverse-KL gain."""
    joint = n * repeat * (1 - loss)
    if mode == "paired_safe":
        return 1 - loss, 1.0
    if mode == "paired_collision":
        return n * repeat, 1.0
    if mode == "paired_bound":
        return max(0.0, n + repeat - 1 - loss), 1.0
    if mode in ("paired_joint", "paired_boost", "paired_frontier"):
        return joint, float(K - 1 if mode == "paired_boost" else 1)
    raise ValueError(mode)


def completion_score(mode, entries, right, roles, n, ns, *, p, rho0, rho1, masks):
    """Only snapshots of one trajectory, up to and including the current step."""
    if not entries or right not in entries[-1].sparse_probs:
        raise ValueError("Expected a current R history")
    drift, u = _drift(entries, right, roles)
    tail_drift, tail_u = _drift(entries, right + 1, roles)
    repeat = 1 - novelty(entries[-1].sparse_probs[right], roles, lexical=False) if u else 0.
    g, loss, time = race_loss(p=p, rho0=rho0, rho1=rho1, masks=masks, open_r=u,
                              drift_r=drift, open_tail=tail_u, drift_tail=tail_drift)
    mult, gain = control(mode, n, repeat, loss)
    metrics = dict(ns_score=ns, repeat_r=repeat, drift_r=drift, drift_tail=tail_drift,
                   open_tail=tail_u, future_loss=loss, race_prob=g, mean_wait=time,
                   matched_history=len(entries), gain0=gain)
    if not all(math.isfinite(v) for v in metrics.values()):
        raise ArithmeticError("Nonfinite completion features")
    return ns * mult, metrics
