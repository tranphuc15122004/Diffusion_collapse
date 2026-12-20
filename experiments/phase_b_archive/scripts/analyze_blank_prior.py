#!/usr/bin/env python3
"""CPSC premise test. Does the blank-canvas prior say which tokens repeat across samples, beyond obvious predictors?

Rule written in docs/current/PHASE_B_THEME_COUNCIL.md (section 7) before the probe was run:
  tokens      pre-stop content tokens of the `entropy` stop-exact answers
  label       shared (token id in >= 4 of the 8 answers to the question) vs unique (<= 2)
  base        logistic regression on commit probability, token frequency in OTHER questions' outputs, log position
  extended    base + log p0 of that token at that position (all-[MASK] canvas)
  evaluation  leave one question out, pooled AUROC, 95% CI of the gain by bootstrap over questions
  PASS        gain >= 0.03 and CI lower bound > 0 on BOTH models
Results are only valid if p0 reproduces the stored probability of tokens committed at the first step.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ARMS = ["entropy_default", "entropy_t1", "entropy_stopexact", "lcr_stopexact", "ltr_default", "ltr_stopexact"]
MIN_GAIN = 0.03


def load_arm(run_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    stop = json.loads((run_dir / "run_meta.json").read_text())["stop_token_ids"]
    out = {}
    for line in (run_dir / "predictions.jsonl").read_text().splitlines():
        qid = json.loads(line)["id"]
        t = np.load(run_dir / "trajectories" / f"{qid}.npz")
        gen = t["gen_ids"].astype(np.int64)
        is_stop = np.isin(gen, stop)
        cut = np.where(is_stop.any(1), is_stop.argmax(1), gen.shape[1])
        out[qid] = {"gen": gen, "cut": cut, "steps": t["unmask_steps"], "probs": t["unmask_probs"].astype(np.float64)}
    return out


def alignment_error(runs: dict, ids: list[str], own: np.ndarray) -> np.ndarray:
    """|p0 - stored probability| for tokens committed at each sample's first step (the canvas was still all masked)."""
    errors = []
    for n, qid in enumerate(ids):
        r = runs[qid]
        for k in range(r["gen"].shape[0]):
            first = r["steps"][k] == r["steps"][k][r["steps"][k] > 0].min()
            errors.extend(np.abs(np.exp(own[n, k, first]) - r["probs"][k, first]))
    return np.asarray(errors)


def build_table(runs: dict, all_arms: list[dict], ids: list[str], own: np.ndarray, other: np.ndarray):
    per_question = {q: Counter() for q in ids}
    for arm in all_arms:
        for q in ids:
            r = arm[q]
            for k in range(r["gen"].shape[0]):
                per_question[q].update(r["gen"][k, : r["cut"][k]].tolist())
    total = Counter()
    for c in per_question.values():
        total.update(c)
    n_total = sum(total.values())

    base, y, groups, prior_own, prior_other = [], [], [], [], []
    for n, q in enumerate(ids):
        r = runs[q]
        in_answers = Counter(t for k in range(8) for t in set(r["gen"][k, : r["cut"][k]].tolist()))
        n_other = n_total - sum(per_question[q].values())
        for k in range(8):
            for j in range(r["cut"][k]):
                tok = int(r["gen"][k, j])
                c = in_answers[tok]
                if c == 3:
                    continue
                p = float(np.clip(r["probs"][k, j], 1e-6, 1 - 1e-6))
                freq = np.log(total[tok] - per_question[q][tok] + 1) - np.log(n_other + 1)
                base.append([np.log(p / (1 - p)), freq, np.log(j + 1)])
                y.append(int(c >= 4))
                groups.append(n)
                prior_own.append(own[n, k, j])
                prior_other.append(other[n, k, j])
    return np.array(base), np.array(y), np.array(groups), np.array(prior_own), np.array(prior_other)


def held_out_scores(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    scores = np.zeros(len(y))
    for g in np.unique(groups):
        train, test = groups != g, groups == g
        mean, std = x[train].mean(0), x[train].std(0) + 1e-12
        model = LogisticRegression(C=1.0, max_iter=2000).fit((x[train] - mean) / std, y[train])
        scores[test] = model.predict_proba((x[test] - mean) / std)[:, 1]
    return scores


def gain_with_ci(y, groups, base_s, ext_s, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    index = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    boot = []
    for _ in range(n_boot):
        sel = np.concatenate([index[i] for i in rng.integers(0, len(index), len(index))])
        boot.append(roc_auc_score(y[sel], ext_s[sel]) - roc_auc_score(y[sel], base_s[sel]))
    gain = roc_auc_score(y, ext_s) - roc_auc_score(y, base_s)
    return float(gain), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("results/phase_b_stop_exact"))
    parser.add_argument("--probe-dir", type=Path, default=Path("results/phase_b_cpsc_premise"))
    args = parser.parse_args()

    report, passed = {}, []
    for family in ("dream", "llada"):
        probe = np.load(args.probe_dir / f"{family}.npz")
        ids, own, other = [str(q) for q in probe["ids"]], probe["own"], probe["other"]
        arms = {a: load_arm(args.runs_dir / f"se_{family}_{a}") for a in ARMS}
        runs = arms["entropy_stopexact"]

        err = alignment_error(runs, ids, own)
        aligned = bool(np.percentile(err, 95) < 0.02)
        print(f"{family}: first-step check n={len(err)} median={np.median(err):.5f} p95={np.percentile(err, 95):.5f} -> {'OK' if aligned else 'MISALIGNED'}")

        base, y, groups, prior_own, prior_other = build_table(runs, list(arms.values()), ids, own, other)
        base_s = held_out_scores(base, y, groups)
        ext_s = held_out_scores(np.column_stack([base, prior_own]), y, groups)
        ctl_s = held_out_scores(np.column_stack([base, prior_other]), y, groups)
        gain, low, high = gain_with_ci(y, groups, base_s, ext_s)
        c_gain, c_low, c_high = gain_with_ci(y, groups, base_s, ctl_s)
        ok = aligned and gain >= MIN_GAIN and low > 0
        passed.append(ok)
        report[family] = {
            "aligned": aligned, "tokens": int(len(y)), "shared_share": float(y.mean()),
            "auroc_base": float(roc_auc_score(y, base_s)), "auroc_extended": float(roc_auc_score(y, ext_s)),
            "gain": gain, "ci": [low, high], "pass": bool(ok),
            "exploratory_other_question_prior": {"gain": c_gain, "ci": [c_low, c_high]},
        }
        r = report[family]
        print(f"  tokens={r['tokens']} shared={r['shared_share']:.3f} AUROC base={r['auroc_base']:.4f} extended={r['auroc_extended']:.4f}")
        print(f"  GAIN={gain:+.4f} [{low:+.4f}, {high:+.4f}] -> {'pass' if ok else 'fail'}")
        print(f"  exploratory: prior from a DIFFERENT question gain={c_gain:+.4f} [{c_low:+.4f}, {c_high:+.4f}]")
    verdict = "PASS" if all(passed) else "FAIL"
    print("CPSC premise:", verdict)
    (args.probe_dir / "premise_verdict.json").write_text(json.dumps({"verdict": verdict, "models": report}, indent=2))


if __name__ == "__main__":
    main()
