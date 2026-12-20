"""Score the stop-exact experiment against the rules fixed in docs/current/PHASE_B_COUNCIL.md section 5.

    python3 scripts/analyze_stop_exact.py --results-dir results/phase_b_stop_exact

`--results-dir` holds run folders named se_<dream|llada>_<arm>, as written by the Modal suites
stop_exact_dream and stop_exact_llada. Thresholds below were set before any run; do not tune them.

  P1  entropy: TruncRate(default) - TruncRate(stop-exact) >= 0.30           (on BOTH models)
  P2  |ActLen(entropy) - ActLen(left-to-right)| shrinks by >= 50% under stop-exact
  P3  TruncRate(LCR stop-exact) - TruncRate(entropy stop-exact) >= 0.20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics.stats import paired_permutation_test
from src.metrics.trajectory import mask_tau_active_pre_eos

FAMILIES = ("dream", "llada")
ARMS = (
    "entropy_default", "entropy_t1", "entropy_stopexact", "lcr_stopexact", "ltr_default", "ltr_stopexact",
)
TRUNC_THRESHOLD = 16  # active tokens before the first stop
P1_MIN_DROP, P2_MAX_GAP_RATIO, P3_MIN_EXCESS = 0.30, 0.50, 0.20
P2_MIN_GAP_TOKENS = 1.0  # below this the two orders never differed and P2 says nothing


def load_arm(run_dir: Path) -> dict[str, tuple[float, float]]:
    """{question id: (truncation rate, mean active length)} over the open-ended questions of one run."""
    stop_ids = json.loads((run_dir / "run_meta.json").read_text())["stop_token_ids"]
    out: dict[str, tuple[float, float]] = {}
    for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["dataset"] != "infinity_chat100":
            continue
        traj = np.load(run_dir / "trajectories" / f"{row['id']}.npz")
        _, lengths = mask_tau_active_pre_eos(traj["gen_ids"], traj["unmask_steps"], stop_token_ids=stop_ids)
        out[row["id"]] = (float(np.mean(lengths < TRUNC_THRESHOLD)), float(np.mean(lengths)))
    return out


def analyze_family(results_dir: Path, family: str, n_perm: int) -> dict[str, Any]:
    runs = {arm: results_dir / f"se_{family}_{arm}" for arm in ARMS}
    missing = [arm for arm, path in runs.items() if not (path / "predictions.jsonl").exists()]
    if missing:
        raise ValueError(f"{family}: missing arms {missing} under {results_dir}")
    data = {arm: load_arm(path) for arm, path in runs.items()}
    questions = sorted(data[ARMS[0]])
    if not questions or any(sorted(d) != questions for d in data.values()):
        counts = {arm: len(d) for arm, d in data.items()}
        raise ValueError(f"{family}: every arm must cover the same questions, got {counts}")

    trunc = {arm: np.array([data[arm][q][0] for q in questions]) for arm in ARMS}
    arms = {
        arm: {
            "trunc_rate": float(trunc[arm].mean()),
            "active_len": float(np.mean([data[arm][q][1] for q in questions])),
        }
        for arm in ARMS
    }

    p1_test = paired_permutation_test(trunc["entropy_stopexact"], trunc["entropy_default"], n_perm=n_perm)
    p3_test = paired_permutation_test(trunc["entropy_stopexact"], trunc["lcr_stopexact"], n_perm=n_perm)
    gap_default = abs(arms["entropy_default"]["active_len"] - arms["ltr_default"]["active_len"])
    gap_exact = abs(arms["entropy_stopexact"]["active_len"] - arms["ltr_stopexact"]["active_len"])
    p2_pass = None if gap_default < P2_MIN_GAP_TOKENS else bool(gap_exact <= P2_MAX_GAP_RATIO * gap_default)

    return {
        "n_questions": len(questions),
        "arms": arms,
        "P1": {
            "trunc_drop": p1_test["diff_mean"],
            "ci": [p1_test["diff_ci_low"], p1_test["diff_ci_high"]],
            "p_value": p1_test["p_value"],
            "pass": bool(p1_test["diff_mean"] >= P1_MIN_DROP),
        },
        "P2": {"gap_default": gap_default, "gap_stopexact": gap_exact, "pass": p2_pass},
        "P3": {
            "lcr_excess_trunc": p3_test["diff_mean"],
            "ci": [p3_test["diff_ci_low"], p3_test["diff_ci_high"]],
            "p_value": p3_test["p_value"],
            "pass": bool(p3_test["diff_mean"] >= P3_MIN_EXCESS),
        },
    }


def analyze(results_dir: Path, n_perm: int = 10000) -> dict[str, Any]:
    """Score every model family present. P1 decides: it must hold on both models."""
    present = [f for f in FAMILIES if any(Path(results_dir).glob(f"se_{f}_*"))]
    if not present:
        raise ValueError(f"No se_<family>_<arm> run folders under {results_dir}")
    families = {f: analyze_family(Path(results_dir), f, n_perm) for f in present}
    if any(not r["P1"]["pass"] for r in families.values()):
        verdict = "rejected"
    elif len(families) == len(FAMILIES):
        verdict = "supported"
    else:
        verdict = "incomplete"
    return {"verdict": verdict, "families": families}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--n-perm", type=int, default=10000)
    args = parser.parse_args()

    report = analyze(args.results_dir, n_perm=args.n_perm)
    for family, result in report["families"].items():
        print(f"\n== {family} ({result['n_questions']} questions)")
        for arm, m in result["arms"].items():
            print(f"  {arm:20s} TruncRate={m['trunc_rate']:.3f}  ActLen={m['active_len']:6.1f}")
        p1, p2, p3 = result["P1"], result["P2"], result["P3"]
        print(f"  P1 trunc drop {p1['trunc_drop']:+.3f} (p={p1['p_value']:.4f}) -> {p1['pass']}")
        print(f"  P2 length gap {p2['gap_default']:.1f} -> {p2['gap_stopexact']:.1f} -> {p2['pass']}")
        print(f"  P3 LCR excess {p3['lcr_excess_trunc']:+.3f} (p={p3['p_value']:.4f}) -> {p3['pass']}")
    print(f"\nTemperature mechanism: {report['verdict']}")
    out = args.out_json or args.results_dir / "stop_exact_verdict.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
