"""Execution plan registry for OpenFirst supplement stages (Groups B & C) on 1× RTX 3090 + 1× RTX A4000."""

from __future__ import annotations

import argparse
from typing import Any

from experiments.reach_dev.pool.supplement_3090.datasets import OPEN_DATASETS, dataset_ids

TWO = ("llada", "dream")
DEFAULT_STAGES = ("B1", "B3", "B2a", "B2b", "B2c", "B4", "C1", "C3", "C2a_abl")

# Stage definitions: name -> (description, requires_multi_gpu, [(models, datasets, arms, seeds)])
STAGES: dict[str, tuple[str, bool, list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[int, ...]]]]] = {
    "smoke": (
        "Quick smoke test (2 items/model) verifying new arms & CUDA fit on RTX 3090",
        False,
        [
            (TWO, ("dev50",), ("openfirst", "daedal_topp", "prior16", "release1", "of_always_open"), (1,)),
            (("qwen",), ("dev50",), ("ar_openfirst",), (1,)),
        ],
    ),
    "B1": (
        "Group B1: top-p=0.95 fair baseline control (DAEDAL, TCT, TLC) on covtest",
        False,
        [
            (TWO, ("covtest",), ("daedal_topp", "tct_topp", "tlc_topp"), (404, 505, 606)),
        ],
    ),
    "B1_ext": (
        "Group B1 (ext): top-p=0.95 fair baseline control (EOSER, TAPS) on covtest",
        False,
        [
            (TWO, ("covtest",), ("eoser_topp", "taps_topp"), (404, 505)),
        ],
    ),
    "B2a": (
        "Group B2a: unopened hold-out closed QA (newq2[120:183], 63q, seeds 909/1010)",
        False,
        [
            (TWO, ("newq2rest",), ("openfirst", "det_post", "egi_paper", "daedal", "tlc_off32"), (909, 1010)),
        ],
    ),
    "B2b": (
        "Group B2b: sealed short-answer guardrail (short_test_30, 30q, seeds 909/1010)",
        False,
        [
            (TWO, ("short_test",), ("openfirst", "det_post", "egi_paper", "daedal", "tlc_off32"), (909, 1010)),
        ],
    ),
    "B2c": (
        "Group B2c: unopened hold-out open prompts (newopen, 60p, seeds 909/1010)",
        False,
        [
            (TWO, ("newopen",), ("openfirst", "det_post", "egi_paper", "tlc_off32"), (909, 1010)),
        ],
    ),
    "B3": (
        "Group B3: clean mechanism controls (prior16 on covtest; release1 on covtest + inftest)",
        False,
        [
            (TWO, ("covtest",), ("prior16", "release1"), (404, 505)),
            (TWO, ("inftest",), ("release1",), (404, 505)),
        ],
    ),
    "B4": (
        "Group B4: shared-prefix & multi-word diagnostic (40q, seeds 909/1010)",
        False,
        [
            (TWO, ("shared_prefix",), ("openfirst", "det_post", "egi_paper", "lead"), (909, 1010)),
        ],
    ),
    "C1": (
        "Group C1: AR + OpenFirst on Qwen2.5-7B-Instruct (+ Llama-3.1-8B-Instruct if available)",
        False,
        [
            (("qwen", "llama"), ("covtest",), ("ar_openfirst",), (404, 505)),
            (("qwen", "llama"), ("dev50",), ("ar_openfirst",), (1,)),
        ],
    ),
    "C3": (
        "Group C3: heuristic routing & constant sensitivity on dev50 + infdev",
        False,
        [
            (TWO, ("dev50",), ("of_always_check", "of_always_open", "of_shown8", "of_shown16", "of_most8"), (1,)),
            (TWO, ("infdev",), ("of_always_check", "of_always_open", "of_shown8", "of_shown16", "of_most8"), (101,)),
        ],
    ),
    "C2a_abl": (
        "Group C2a (fast): LLaDA-8B-Base ablations on covtest (seeds 404/505)",
        False,
        [
            (("llada_base",), ("covtest",), ("beta0", "nocheck", "lead", "opendet"), (404, 505)),
        ],
    ),
    "C2a_seeds": (
        "Group C2a (full): LLaDA-8B-Base extra 3 seeds (606/707/808) on covtest + inftest",
        False,
        [
            (("llada_base",), ("covtest", "inftest"), ("openfirst", "det_post", "egi_paper", "daedal", "tlc_off32"), (606, 707, 808)),
        ],
    ),
    "C2b": (
        "Group C2b: Tier-3 Block-Diffusion transfer (LLaDA2.0-mini b=32, 3090+A4000 combined)",
        True,
        [
            (("llada2_mini",), ("covtest",), ("llada2_det", "llada2_ord20", "llada2_openfirst"), (404, 505)),
        ],
    ),
    "ref_local": (
        "Local 2-seed reference (covtest 7 arms seeds 404/505 + inftest 5 arms seed 404 & openfirst 505) for A1/A2/A3b-d/A5/B1/B3 without merged/",
        False,
        [
            (TWO, ("covtest",), ("openfirst", "beta0", "det_post", "egi_paper", "daedal", "tct", "tlc_off32"), (404, 505)),
            (TWO, ("inftest",), ("openfirst", "det_post", "egi_paper", "tlc_off32", "daedal"), (404,)),
            (TWO, ("inftest",), ("openfirst",), (505,)),
        ],
    ),
    "ref_hot": (
        "Local 1-seed hot0..3 + lead reference on covtest (seed 404) for A3a length-stratified audit",
        False,
        [
            (TWO, ("covtest",), ("lead", "hot0", "hot1", "hot2", "hot3"), (404,)),
        ],
    ),
}


def est_seconds_3090(model: str, data: str, arm: str) -> float:
    """Conservative per-cell seconds on a single RTX 3090 (BF16, lean rank chunking)."""
    base = 24.0 if data in OPEN_DATASETS else 7.0
    if model in ("qwen", "llama"):
        return 11.0 if arm == "ar_openfirst" else 2.5
    if model == "llada2_mini":
        return 18.0
    if arm in ("daedal", "daedal_topp", "tct", "tct_topp"):
        return base * 0.45
    if arm == "srd":
        return base * 0.25
    return base


def expand_stage(stage_name: str, skip_missing: bool = True) -> tuple[list[tuple[str, str, str, int, str]], list[str]]:
    """Expand one stage into concrete `(model, data, arm, seed, id)` tuples."""
    if stage_name not in STAGES:
        raise ValueError(f"Unknown stage '{stage_name}'. Available: {list(STAGES)}")
    _, _, specs = STAGES[stage_name]
    out: list[tuple[str, str, str, int, str]] = []
    warnings: list[str] = []
    id_cache: dict[str, list[str] | None] = {}
    for models, datasets, arms, seeds in specs:
        for d in datasets:
            if d not in id_cache:
                try:
                    ids = dataset_ids(d)
                    if stage_name == "smoke":
                        ids = ids[:2]
                    id_cache[d] = ids
                except FileNotFoundError as exc:
                    if not skip_missing:
                        raise
                    warnings.append(str(exc))
                    id_cache[d] = None
            ids = id_cache[d]
            if not ids:
                continue
            for s in seeds:
                for qid in ids:
                    for a in arms:
                        for m in models:
                            out.append((m, d, a, s, qid))
    # Deduplicate preserving order
    dedup = list(dict.fromkeys(out))
    return dedup, warnings


def parse_stages(spec: str) -> list[str]:
    if not spec or spec == "default":
        return list(DEFAULT_STAGES)
    if spec == "all":
        return [k for k in STAGES if k != "smoke"]
    names = [s.strip() for s in spec.split(",") if s.strip()]
    for n in names:
        if n not in STAGES:
            raise ValueError(f"Unknown stage '{n}'. Available: {list(STAGES)}")
    return names


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Inspect RTX 3090 + A4000 supplement plan")
    ap.add_argument("--stages", default="all", help="Comma-separated stages, 'default', or 'all'")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    stages = parse_stages(args.stages)
    total_cells = 0
    total_hrs = 0.0
    print(f"{'Stage':10s} {'Cells':>6s} {'Est(h)':>7s} {'MultiGPU':>8s}  Description")
    print("-" * 92)
    for st in stages:
        desc, multi_gpu, _ = STAGES[st]
        cells, warns = expand_stage(st, skip_missing=True)
        hrs = sum(est_seconds_3090(c[0], c[1], c[2]) for c in cells) / 3600.0
        total_cells += len(cells)
        total_hrs += hrs
        note = " [missing newopen -> skipped locally]" if warns else ""
        print(f"{st:10s} {len(cells):6d} {hrs:7.2f} {'yes' if multi_gpu else 'no':>8s}  {desc}{note}")
    print("-" * 92)
    print(f"{'TOTAL':10s} {total_cells:6d} {total_hrs:7.2f}  (llama gated skipped automatically if unavailable)")


if __name__ == "__main__":
    main()
