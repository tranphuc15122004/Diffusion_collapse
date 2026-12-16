#!/usr/bin/env python3
"""Colab A100 orchestrator for Stage II-F Wave 1 (Smoke -> LLaDA F0+F1a -> Dream F0+F1a).

Executes the first gated wave of the converged Argon + Astra 6.3 Stage II-F plan on Colab A100:
  - `smoke`:     Disposable `/tmp/s2f_colab_smoke` 1-item F0 + F2 + F1a(rcd02) + analyzer check
                 across Dream and LLaDA (leaves LLaDA cached on exit).
  - `llada_f0`:  Full pilot (30q, k_draws=2, seed=101) F0 replay + Q_ctrl calibration for LLaDA.
  - `llada_f1a`: 10 F1a rollout runs (pilot 30q, seed=101, 5 arms x 2 datasets) for LLaDA,
                 followed by HF cache cleanup.
  - `dream_f0`:  Full pilot (30q, k_draws=2, seed=101) F0 replay + merged Q_ctrl calibration for Dream.
  - `dream_f1a`: 10 F1a rollout runs (pilot 30q, seed=101, 5 arms x 2 datasets) for Dream,
                 followed by HF cache cleanup.

Hard Governance:
- Reuses `scripts/run_stage2f_b200.py` directly (never accesses sealed `test_unseen` / `short_test`).
- Production `q_ctrl_calibration.json` merges `llada` and `dream` atomically without overwrite loss.
- Resume-safe: completed `F0` families and `F1a` tasks are skipped automatically via config-verified checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_phase_b_stage1_colab import (  # noqa: E402
    DEFAULT_ROOT,
    clear_hf_model_cache,
    pin_transformers,
)
from scripts.run_stage2f_b200 import (  # noqa: E402
    MODELS,
    _run_f0_replay,
    _run_f2_forks,
    build_stage2f_tasks,
    execute_tasks,
    run_preflight,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _merge_qctrl_calib(calib_path: Path, prev: dict[str, Any] | None) -> dict[str, Any]:
    cur = json.loads(calib_path.read_text(encoding="utf-8"))
    if not prev or bool(prev.get("is_smoke", False)) or prev.get("split") != cur.get("split"):
        return cur
    merged = dict(cur)
    merged["role_table_hashes"] = {
        **(prev.get("role_table_hashes") or {}),
        **(cur.get("role_table_hashes") or {}),
    }
    merged["by_family"] = {
        **(prev.get("by_family") or {}),
        **(cur.get("by_family") or {}),
    }
    merged["by_family_dataset"] = {
        **(prev.get("by_family_dataset") or {}),
        **(cur.get("by_family_dataset") or {}),
    }
    _atomic_write_json(calib_path, merged)
    return merged


def _is_f0_family_complete(out_root: Path, fam: str, seed: int) -> bool:
    f0_dir = out_root / "f0_replay"
    calib_p = f0_dir / "q_ctrl_calibration.json"
    if not calib_p.exists():
        return False
    cov_p = f0_dir / f"{fam}_covqa_s{seed}_replay.json"
    inf_p = f0_dir / f"{fam}_infchat_s{seed}_replay.json"
    if not (cov_p.exists() and inf_p.exists()):
        return False
    calib = json.loads(calib_p.read_text(encoding="utf-8"))
    if bool(calib.get("is_smoke", False)) or calib.get("split") != "pilot":
        return False
    return fam in (calib.get("by_family") or {})


def run_smoke_stage(
    *,
    root: Path,
    smoke_root: Path,
    models_dir: Path,
    protocol_path: Path | None,
    clean_cache_end: bool,
) -> None:
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    smoke_root.mkdir(parents=True, exist_ok=True)

    run_preflight(
        root,
        protocol_path,
        models_dir,
        main_python=sys.executable,
        sdar_python=sys.executable,
    )

    f0_dir = smoke_root / "f0_replay"
    for fam in ("dream", "llada"):
        pin_transformers(MODELS[fam][5])
        prev_calib = (
            json.loads((f0_dir / "q_ctrl_calibration.json").read_text(encoding="utf-8"))
            if (f0_dir / "q_ctrl_calibration.json").exists()
            else None
        )
        _run_f0_replay(
            root=root,
            out_root=smoke_root,
            models=(fam,),
            datasets=("coverageqa", "infinity_chat100"),
            split_name="pilot",
            seed=101,
            k_draws=1,
            max_items=1,
            protocol_path=protocol_path,
            models_dir=models_dir,
            run_benchmark_microbench=(fam == "dream"),
        )
        if prev_calib is not None and (f0_dir / "q_ctrl_calibration.json").exists():
            # Keep merged smoke entries for both families
            cur = json.loads((f0_dir / "q_ctrl_calibration.json").read_text(encoding="utf-8"))
            cur["role_table_hashes"] = {**(prev_calib.get("role_table_hashes") or {}), **(cur.get("role_table_hashes") or {})}
            cur["by_family"] = {**(prev_calib.get("by_family") or {}), **(cur.get("by_family") or {})}
            cur["by_family_dataset"] = {**(prev_calib.get("by_family_dataset") or {}), **(cur.get("by_family_dataset") or {})}
            _atomic_write_json(f0_dir / "q_ctrl_calibration.json", cur)

        _run_f2_forks(
            root=root,
            out_root=smoke_root,
            models=(fam,),
            datasets=("coverageqa",),
            split_name="pilot",
            seed=303,
            k_draws=1,
            max_items=2,
            protocol_path=protocol_path,
            models_dir=models_dir,
        )

        tasks = build_stage2f_tasks(
            root=root,
            out_root=smoke_root,
            stage="f1a",
            models=(fam,),
            datasets=("coverageqa",),
            arms=("rcd02",),
            seeds=(101,),
            max_items=1,
            main_python=sys.executable,
            sdar_python=sys.executable,
            protocol_path=protocol_path,
            models_dir=models_dir,
        )
        execute_tasks(tasks, root=root, out_root=smoke_root, stage=f"smoke_{fam}", workers=1, stagger_sec=0.0)

        od = Path(tasks[0]["out_dir"])
        rows = [json.loads(s) for s in (od / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
        assert len(rows) == 1 and len(rows[0]["predictions"]) == 8, f"Smoke predictions invalid for {fam}: {rows}"
        acc = json.loads((od / "acceptance_summary.json").read_text(encoding="utf-8"))
        tele = json.loads((od / "stage2_telemetry.json").read_text(encoding="utf-8"))
        print(f"[SMOKE CHECK {fam}] acc_keys={sorted(acc.keys())} | tele_keys={sorted(tele.keys())}", flush=True)

        # Clean Dream before loading LLaDA; keep LLaDA warm if llada_f0 runs next.
        if fam == "dream" or clean_cache_end:
            clear_hf_model_cache()

    subprocess.run(
        [sys.executable, "-u", str(root / "scripts" / "analyze_stage2f.py"), "--results-root", str(smoke_root), "--no-bge"],
        cwd=str(root),
        check=True,
    )
    print(f"[SMOKE PASS] Completed disposable Stage II-F Colab smoke in {smoke_root}", flush=True)


def run_f0_family_stage(
    *,
    root: Path,
    out_root: Path,
    fam: str,
    seed: int,
    k_draws: int,
    models_dir: Path,
    protocol_path: Path | None,
) -> None:
    if _is_f0_family_complete(out_root, fam, seed):
        print(f"[SKIP] F0 replay & Q_ctrl calibration for {fam} already complete in {out_root / 'f0_replay'}", flush=True)
        return

    pin_transformers(MODELS[fam][5])
    f0_dir = out_root / "f0_replay"
    calib_p = f0_dir / "q_ctrl_calibration.json"
    prev_calib = json.loads(calib_p.read_text(encoding="utf-8")) if calib_p.exists() else None
    need_bench = not (f0_dir / "wallclock_benchmark.json").exists()

    _run_f0_replay(
        root=root,
        out_root=out_root,
        models=(fam,),
        datasets=("coverageqa", "infinity_chat100"),
        split_name="pilot",
        seed=seed,
        k_draws=k_draws,
        max_items=None,
        protocol_path=protocol_path,
        models_dir=models_dir,
        run_benchmark_microbench=need_bench,
    )
    merged = _merge_qctrl_calib(calib_p, prev_calib)
    print(
        f"[F0 MERGED] q_ctrl_calibration families={sorted((merged.get('by_family') or {}).keys())}",
        flush=True,
    )


def run_f1a_family_stage(
    *,
    root: Path,
    out_root: Path,
    fam: str,
    seed: int,
    models_dir: Path,
    protocol_path: Path | None,
    clean_cache_after: bool,
) -> list[dict[str, Any]]:
    pin_transformers(MODELS[fam][5])
    tasks = build_stage2f_tasks(
        root=root,
        out_root=out_root,
        stage="f1a",
        models=(fam,),
        datasets=("coverageqa", "infinity_chat100"),
        seeds=(seed,),
        require_qctrl_calib=False,
        batch_size_qa=8,
        batch_size_open=8,
        main_python=sys.executable,
        sdar_python=sys.executable,
        protocol_path=protocol_path,
        models_dir=models_dir,
    )
    recs = execute_tasks(
        tasks,
        root=root,
        out_root=out_root,
        stage=f"f1a_{fam}",
        workers=1,
        stagger_sec=0.0,
    )
    if clean_cache_after:
        clear_hf_model_cache()
    return recs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("smoke", "llada_f0", "llada_f1a", "dream_f0", "dream_f1a", "all"),
        required=True,
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--smoke-root", type=Path, default=Path("/tmp/s2f_colab_smoke"))
    parser.add_argument("--models-dir", type=Path, default=Path("/nonexistent"))
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--k-draws", type=int, default=2)
    parser.add_argument("--no-cache-clean", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root = args.out_root or (args.root / "results" / "stage2_phase2f")
    stages = ("smoke", "llada_f0", "llada_f1a", "dream_f0", "dream_f1a") if args.stage == "all" else (args.stage,)

    if args.dry_run:
        print(f"[DRY-RUN] root={args.root} out_root={out_root} stages={stages}")
        for stg in stages:
            if stg == "smoke":
                print("  [smoke] preflight + 1-item F0/F2(2q)/F1a(rcd02) for dream -> cache clean -> llada + analyzer(--no-bge)")
            elif stg in ("llada_f0", "dream_f0"):
                fam = stg.split("_")[0]
                done = _is_f0_family_complete(out_root, fam, args.seed)
                print(f"  [{stg}] {'DONE' if done else 'TODO'} | pilot 30q, k_draws={args.k_draws}, seed={args.seed}")
            elif stg in ("llada_f1a", "dream_f1a"):
                fam = stg.split("_")[0]
                tasks = build_stage2f_tasks(
                    root=args.root,
                    out_root=out_root,
                    stage="f1a",
                    models=(fam,),
                    datasets=("coverageqa", "infinity_chat100"),
                    seeds=(args.seed,),
                    require_qctrl_calib=False,
                    main_python=sys.executable,
                    sdar_python=sys.executable,
                    protocol_path=args.protocol,
                    models_dir=args.models_dir,
                )
                print(f"  [{stg}] {len(tasks)} F1a tasks for {fam} (pilot 30q, seed={args.seed})")
                for i, t in enumerate(tasks, 1):
                    print(f"    [{i:02d}/{len(tasks):02d}] {t['label']} -> {t['out_dir']}")
        return

    clean_after_smoke = (not args.no_cache_clean) and ("llada_f0" not in stages and "llada_f1a" not in stages and args.stage == "smoke")
    for stg in stages:
        if stg == "smoke":
            run_smoke_stage(
                root=args.root,
                smoke_root=args.smoke_root,
                models_dir=args.models_dir,
                protocol_path=args.protocol,
                clean_cache_end=clean_after_smoke,
            )
        elif stg == "llada_f0":
            run_f0_family_stage(
                root=args.root,
                out_root=out_root,
                fam="llada",
                seed=args.seed,
                k_draws=args.k_draws,
                models_dir=args.models_dir,
                protocol_path=args.protocol,
            )
        elif stg == "llada_f1a":
            run_f1a_family_stage(
                root=args.root,
                out_root=out_root,
                fam="llada",
                seed=args.seed,
                models_dir=args.models_dir,
                protocol_path=args.protocol,
                clean_cache_after=not args.no_cache_clean,
            )
        elif stg == "dream_f0":
            run_f0_family_stage(
                root=args.root,
                out_root=out_root,
                fam="dream",
                seed=args.seed,
                k_draws=args.k_draws,
                models_dir=args.models_dir,
                protocol_path=args.protocol,
            )
        elif stg == "dream_f1a":
            run_f1a_family_stage(
                root=args.root,
                out_root=out_root,
                fam="dream",
                seed=args.seed,
                models_dir=args.models_dir,
                protocol_path=args.protocol,
                clean_cache_after=not args.no_cache_clean,
            )


if __name__ == "__main__":
    main()
