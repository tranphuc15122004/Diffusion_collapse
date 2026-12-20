#!/usr/bin/env python3
"""Per-question token counts from the stored stop-exact runs, for the static-frequency control of CPSC.

Counts pre-stop content tokens over all six arms; src/prior_contrast.static_log_prior leaves the asked question out.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_blank_prior import ARMS, load_arm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("results/phase_b_stop_exact"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/phase_b"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for family in ("dream", "llada"):
        arms = [load_arm(args.runs_dir / f"se_{family}_{a}") for a in ARMS]
        ids = list(arms[0])
        rows = []
        for n, qid in enumerate(ids):
            counts: Counter = Counter()
            for arm in arms:
                r = arm[qid]
                for k in range(r["gen"].shape[0]):
                    counts.update(r["gen"][k, : r["cut"][k]].tolist())
            rows.extend((n, token, c) for token, c in sorted(counts.items()))
        question, token, count = (np.array(col, dtype=np.int64) for col in zip(*rows))
        out = args.out_dir / f"token_freq_{family}.npz"
        np.savez_compressed(out, ids=np.array(ids), question=question, token=token, count=count)
        print(json.dumps({"family": family, "questions": len(ids), "tokens": int(count.sum()), "out": str(out)}))


if __name__ == "__main__":
    main()
