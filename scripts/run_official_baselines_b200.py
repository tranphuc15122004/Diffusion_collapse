#!/usr/bin/env python3
"""YAML-config-driven B200 orchestrator for official upstream baselines and paper-faithful EGI.

Policy:
- External official baselines (`category: official_baseline`) and neutral references
  (`category: reference`) are allowed on `phase_c` out of the box (`phase_c_allowed: true`).
- Proposed methods (`category: proposed`: m3_rac318, rcd05, rcd_v2) remain strictly locked to
  DEV/VAL (`phase_c_allowed: false`) unless `--allow-proposed-on-phase-c` is explicitly passed.
- Multi-split presets (e.g., `baselines_all_splits` or `--split-mode all`) write into isolated
  per-split subdirectories (`<out_root>/<split>/rollout/...`) so splits never mix.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.official_baselines import (
    OFFICIAL_BASELINE_ALGS,
    get_official_baseline_provenance,
    load_third_party_manifest,
)

DEFAULT_CONFIG_PATH = ROOT / "configs" / "official_baselines_b200.yaml"
DEFAULT_PRESET_NAME = "baselines_phase_c"


def load_baselines_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Missing official baselines config: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config root in {config_path}")
    for key in ("defaults", "models", "splits", "arms", "presets"):
        if key not in cfg or not isinstance(cfg[key], dict):
            raise ValueError(f"Config {config_path} missing required mapping section: {key}")
    return cfg


def format_config_listing(cfg: dict[str, Any]) -> str:
    lines: list[str] = ["=== Presets ==="]
    for pname, p in cfg["presets"].items():
        splits = ",".join(p["splits"])
        seeds = p.get("seeds")
        seed_str = ",".join(str(s) for s in seeds) if seeds else "split-default"
        lines.append(
            f"  {pname:26s} | splits=[{splits}] | arms={len(p['arms']):2d} | seeds={seed_str:13s} | {p.get('description', '')}"
        )
    lines.append("\n=== Splits ===")
    for sname, s in cfg["splits"].items():
        ds_desc = ", ".join(f"{d['name']}({d['split']}:{d['expected_items']})" for d in s["datasets"])
        lines.append(f"  {sname:10s} | default_seeds={s['default_seeds']} | {ds_desc}")
    lines.append("\n=== Arms ===")
    for aname, a in cfg["arms"].items():
        pc = "phase_c:YES" if a.get("phase_c_allowed", False) else "phase_c:LOCKED"
        lines.append(
            f"  {aname:22s} | {a['category']:17s} | {pc:14s} | {a.get('description', '')}"
        )
        lines.append(f"      flags: {' '.join(a['flags'])}")
    return "\n".join(lines)


def _resolve_protocol_path(root: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    b200_proto = root / "configs" / "r6_protocol_b200.yaml"
    if b200_proto.exists():
        return b200_proto
    return root / "configs" / "r6_protocol.yaml"


def _resolve_model_arg(
    model_key: str,
    model_spec: dict[str, Any],
    models_dir: Path,
    extra_models_dirs: tuple[Path, ...] | list[Path] = (),
) -> tuple[str, str | None, str]:
    for base_dir in (models_dir, *extra_models_dirs):
        local_dir = base_dir / model_spec["local_subdir"]
        if local_dir.exists() and local_dir.is_dir():
            return str(local_dir), None, str(model_spec["arch"])
    rev = model_spec.get("revision")
    return str(model_spec["hf_id"]), (str(rev) if rev is not None else None), str(model_spec["arch"])


def _is_job_complete(out_dir: Path, expected_items: int, expected_k: int) -> bool:
    meta_p = out_dir / "run_meta.json"
    pred_p = out_dir / "predictions.jsonl"
    if not meta_p.exists() or not pred_p.exists():
        return False
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if int(meta.get("k", -1)) != int(expected_k):
            return False
        lines = [ln for ln in pred_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) < int(expected_items):
            return False
        for ln in lines[:expected_items]:
            rec = json.loads(ln)
            if len(rec.get("predictions", [])) < int(expected_k):
                return False
        return True
    except Exception:
        return False


def _arm_provenance(arm: str, arm_spec: dict[str, Any]) -> dict[str, Any]:
    flags = list(arm_spec["flags"])
    alg = flags[flags.index("--alg") + 1] if "--alg" in flags else "ar"
    if alg in OFFICIAL_BASELINE_ALGS:
        prov = get_official_baseline_provenance(alg)
        prov["arm"] = arm
        prov["category"] = arm_spec["category"]
        return prov
    return {
        "alg": alg,
        "arm": arm,
        "category": arm_spec["category"],
        "source_type": "internal_reference" if arm_spec["category"] == "reference" else "proposed_method",
    }


def build_jobs(
    *,
    root: Path,
    cfg: dict[str, Any],
    splits: list[str],
    allow_proposed_on_phase_c: bool,
    models: list[str],
    arms: list[str],
    datasets_filter: list[str] | None,
    seeds_override: list[int] | None,
    models_dir: Path,
    protocol_path: Path,
    out_root: Path,
    k: int,
    temperature: float,
    top_p: float,
    rank_temperature: float,
    batch_size_qa: int,
    batch_size_open: int,
    max_items: int | None,
    python_exe: str,
    prompt_mode_override: str | None = None,
    open_prompt_mode_override: str | None = None,
    extra_models_dirs: tuple[Path, ...] | list[Path] = (),
) -> list[dict[str, Any]]:
    splits_cfg = cfg["splits"]
    models_cfg = cfg["models"]
    arms_cfg = cfg["arms"]
    precision = str(cfg["defaults"].get("precision", "bf16"))
    default_prompt_mode = str(cfg["defaults"].get("prompt_mode", "chat_template"))
    default_open_prompt_mode = str(cfg["defaults"].get("open_prompt_mode", "chat_template"))

    # Validate splits, models, arms, and Phase C policy upfront
    for sp in splits:
        if sp not in splits_cfg:
            raise ValueError(f"Unknown split {sp!r}. Expected one of {list(splits_cfg)}")
    for model_key in models:
        if model_key not in models_cfg:
            raise ValueError(f"Unknown model key {model_key!r}. Expected one of {list(models_cfg)}")
    for arm in arms:
        if arm not in arms_cfg:
            raise ValueError(f"Unknown arm {arm!r}. Expected one of {list(arms_cfg)}")
        if "phase_c" in splits and not bool(arms_cfg[arm].get("phase_c_allowed", False)) and not allow_proposed_on_phase_c:
            raise PermissionError(
                f"Proposed arm {arm!r} (category={arms_cfg[arm]['category']}) is locked to DEV/VAL "
                f"and cannot run on phase_c without --allow-proposed-on-phase-c."
            )

    multi_split = len(splits) > 1
    jobs: list[dict[str, Any]] = []

    for sp in splits:
        sp_cfg = splits_cfg[sp]
        sp_out_root = (out_root / sp) if multi_split else out_root
        sp_seeds = list(seeds_override) if seeds_override is not None else [int(s) for s in sp_cfg["default_seeds"]]
        ds_entries = list(sp_cfg["datasets"])
        if datasets_filter:
            filt = set(datasets_filter)
            ds_entries = [d for d in ds_entries if d["name"] in filt or d["short_name"] in filt]
            if not ds_entries:
                raise ValueError(f"No datasets in split {sp!r} matched filter: {datasets_filter}")

        for model_key in models:
            model_arg, rev, arch = _resolve_model_arg(
                model_key,
                models_cfg[model_key],
                models_dir,
                extra_models_dirs=extra_models_dirs,
            )
            prompt_mode = prompt_mode_override or str(models_cfg[model_key].get("prompt_mode") or default_prompt_mode)
            open_prompt_mode = open_prompt_mode_override or str(models_cfg[model_key].get("open_prompt_mode") or default_open_prompt_mode)
            for ds in ds_entries:
                ds_name = str(ds["name"])
                ds_short = str(ds["short_name"])
                split_name = str(ds["split"])
                max_new = int(ds["max_new_tokens"])
                steps = int(ds["steps"])
                full_n = int(ds["expected_items"])
                expected_n = min(full_n, int(max_items)) if max_items is not None else full_n
                for arm in arms:
                    arm_spec = arms_cfg[arm]
                    arm_flags = list(arm_spec["flags"])
                    prov = _arm_provenance(arm, arm_spec)
                    for seed in sp_seeds:
                        job_id = f"{model_key}_{ds_short}_{arm}_s{seed}"
                        run_dir = sp_out_root / "rollout" / job_id
                        cmd = [
                            python_exe,
                            str(root / "scripts" / "run_benchmark.py"),
                            "--model", model_arg,
                            "--arch", arch,
                            "--precision", precision,
                            "--protocol", str(protocol_path),
                            "--datasets", ds_name,
                            "--split", split_name,
                            "--k", str(int(k)),
                            "--max-new-tokens", str(max_new),
                            "--steps", str(steps),
                            "--temperature", str(float(temperature)),
                            "--top-p", str(float(top_p)),
                            "--rank-temperature", str(float(rank_temperature)),
                            "--prompt-mode", prompt_mode,
                            "--open-prompt-mode", open_prompt_mode,
                            "--batch-size-qa", str(int(batch_size_qa)),
                            "--batch-size-open", str(int(batch_size_open)),
                            "--seed", str(int(seed)),
                            "--out-dir", str(run_dir),
                        ]
                        if rev is not None:
                            cmd.extend(["--revision", rev])
                        if max_items is not None:
                            cmd.extend(["--max-items", str(int(max_items))])
                        cmd.extend(arm_flags)
                        jobs.append({
                            "job_id": job_id,
                            "split_mode": sp,
                            "model": model_key,
                            "arch": arch,
                            "dataset": ds_name,
                            "ds_short": ds_short,
                            "split": split_name,
                            "arm": arm,
                            "category": arm_spec["category"],
                            "seed": int(seed),
                            "expected_items": int(expected_n),
                            "expected_k": int(k),
                            "run_dir": str(run_dir),
                            "log_path": str(sp_out_root / "logs" / f"{job_id}.log"),
                            "provenance": prov,
                            "cmd": cmd,
                        })
    return jobs


def _run_one_job(job: dict[str, Any], gpu_id: str) -> dict[str, Any]:
    run_dir = Path(job["run_dir"])
    log_path = Path(job["log_path"])
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if _is_job_complete(run_dir, job["expected_items"], job["expected_k"]):
        return {
            "job_id": job["job_id"],
            "split_mode": job["split_mode"],
            "status": "skipped_complete",
            "rc": 0,
            "wall_sec": 0.0,
            "gpu": gpu_id,
        }

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env.setdefault("PYTHONUNBUFFERED", "1")
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write(f"[START] {job['split_mode']}/{job['job_id']} gpu={gpu_id} cmd={' '.join(job['cmd'])}\n")
        lf.flush()
        proc = subprocess.run(job["cmd"], cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        wall = time.perf_counter() - t0
        lf.write(f"\n[END] {job['split_mode']}/{job['job_id']} rc={proc.returncode} wall_sec={wall:.2f}\n")
    ok = proc.returncode == 0 and _is_job_complete(run_dir, job["expected_items"], job["expected_k"])
    return {
        "job_id": job["job_id"],
        "split_mode": job["split_mode"],
        "status": "done" if ok else "failed",
        "rc": int(proc.returncode),
        "wall_sec": round(wall, 2),
        "gpu": gpu_id,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run YAML-configured official upstream baselines on B200.")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to official_baselines_b200.yaml")
    ap.add_argument("--list-configs", action="store_true", help="List all presets, splits, and arms from YAML and exit.")
    ap.add_argument("--preset", default=None, help=f"Preset name from YAML (default: {DEFAULT_PRESET_NAME} when --split-mode not set).")
    ap.add_argument("--split-mode", choices=["dev", "val", "phase_c", "all"], default=None, help="Override preset split(s).")
    ap.add_argument("--allow-proposed-on-phase-c", action="store_true", help="Explicitly allow proposed arms (m3/rcd05/rcd_v2) on phase_c.")
    ap.add_argument("--models", default=None, help="Override comma-separated model keys (e.g., dream,llada).")
    ap.add_argument("--arms", default=None, help="Override comma-separated arm names from YAML.")
    ap.add_argument("--datasets", default=None, help="Optional comma-separated dataset filter (e.g., coverageqa,infinity_chat100).")
    ap.add_argument("--seeds", default=None, help="Optional comma-separated seed override.")
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--shared-models-dir", default=None, help="Optional secondary local models directory (e.g. B200 /workspace/storage-shared/models).")
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--rank-temperature", type=float, default=None)
    ap.add_argument("--prompt-mode", choices=["unified_fewshot", "chat_template"], default=None)
    ap.add_argument("--open-prompt-mode", choices=["unified_fewshot", "chat_template"], default=None)
    ap.add_argument("--batch-size-qa", type=int, default=None)
    ap.add_argument("--batch-size-open", type=int, default=None)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--gpus", default="0", help="Comma-separated CUDA device IDs for parallel dispatch (e.g., 0 or 0,1).")
    ap.add_argument("--smoke", action="store_true", help="Fast verification: max_items=2, seed=101, k=4.")
    ap.add_argument("--dry-run", action="store_true", help="Print planned jobs and exit without launching.")
    ap.add_argument("--status-tag", default=None, help="Optional tag writing manifest_<tag>.json & run_status_<tag>.json for concurrent multi-GPU workers.")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(argv)

    cfg = load_baselines_config(Path(args.config))
    if args.list_configs:
        print(format_config_listing(cfg))
        return 0

    load_third_party_manifest()
    defaults = cfg["defaults"]

    # Resolve preset + optional overrides
    preset_name = args.preset
    if preset_name is None:
        if args.split_mode == "dev":
            preset_name = "baselines_dev"
        elif args.split_mode == "val":
            preset_name = "baselines_val"
        elif args.split_mode == "all":
            preset_name = "baselines_all_splits"
        else:
            preset_name = DEFAULT_PRESET_NAME
    if preset_name not in cfg["presets"]:
        raise ValueError(f"Unknown preset {preset_name!r}. Available: {list(cfg['presets'])}")
    preset = cfg["presets"][preset_name]

    if args.split_mode is not None:
        splits = list(cfg["splits"].keys()) if args.split_mode == "all" else [args.split_mode]
    else:
        splits = [str(s) for s in preset["splits"]]

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else [str(m) for m in preset["models"]]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else [str(a) for a in preset["arms"]]
    if args.datasets:
        ds_filter = [d.strip() for d in args.datasets.split(",") if d.strip()]
    elif preset.get("datasets"):
        ds_filter = [str(d) for d in preset["datasets"]]
    else:
        ds_filter = None

    if args.smoke:
        seeds_override: list[int] | None = [101]
        k = 4
        max_items = 2 if args.max_items is None else int(args.max_items)
        default_out = ROOT / "results" / "official_baselines_b200" / (f"smoke_{splits[0]}" if len(splits) == 1 else "smoke_multi")
    else:
        if args.seeds is not None:
            seeds_override = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        elif preset.get("seeds") is not None:
            seeds_override = [int(s) for s in preset["seeds"]]
        else:
            seeds_override = None
        k = int(args.k) if args.k is not None else int(defaults["k"])
        max_items = args.max_items
        default_out = ROOT / "results" / "official_baselines_b200" / (splits[0] if len(splits) == 1 else "")

    out_root = Path(args.out_root) if args.out_root else default_out
    models_dir = Path(args.models_dir) if args.models_dir else Path(defaults["models_dir"])
    shared_models_dir_val = (
        args.shared_models_dir
        if args.shared_models_dir is not None
        else defaults.get("shared_models_dir")
    )
    shared_models_dir = Path(shared_models_dir_val) if shared_models_dir_val else None
    extra_models_dirs: tuple[Path, ...] = (shared_models_dir,) if shared_models_dir is not None else ()
    temperature = (
        float(args.temperature)
        if args.temperature is not None
        else float(preset.get("temperature", defaults["temperature"]))
    )
    top_p = float(args.top_p) if args.top_p is not None else float(defaults["top_p"])
    rank_temperature = (
        float(args.rank_temperature)
        if args.rank_temperature is not None
        else float(preset.get("rank_temperature", defaults["rank_temperature"]))
    )
    batch_size_qa = int(args.batch_size_qa) if args.batch_size_qa is not None else int(defaults["batch_size_qa"])
    batch_size_open = int(args.batch_size_open) if args.batch_size_open is not None else int(defaults["batch_size_open"])
    proto_p = _resolve_protocol_path(ROOT, Path(args.protocol) if args.protocol else None)

    jobs = build_jobs(
        root=ROOT,
        cfg=cfg,
        splits=splits,
        allow_proposed_on_phase_c=bool(args.allow_proposed_on_phase_c),
        models=models,
        arms=arms,
        datasets_filter=ds_filter,
        seeds_override=seeds_override,
        models_dir=models_dir,
        protocol_path=proto_p,
        out_root=out_root,
        k=k,
        temperature=temperature,
        top_p=top_p,
        rank_temperature=rank_temperature,
        batch_size_qa=batch_size_qa,
        batch_size_open=batch_size_open,
        max_items=max_items,
        python_exe=args.python,
        prompt_mode_override=args.prompt_mode,
        open_prompt_mode_override=args.open_prompt_mode,
        extra_models_dirs=extra_models_dirs,
    )

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()] or ["0"]
    manifest = {
        "config_path": str(args.config),
        "preset": preset_name,
        "splits": splits,
        "smoke": bool(args.smoke),
        "allow_proposed_on_phase_c": bool(args.allow_proposed_on_phase_c),
        "protocol": str(proto_p),
        "models_dir": str(models_dir),
        "shared_models_dir": str(shared_models_dir) if shared_models_dir is not None else None,
        "out_root": str(out_root),
        "gpus": gpus,
        "k": k,
        "models": models,
        "arms": arms,
        "n_jobs": len(jobs),
        "jobs": jobs,
    }

    if args.dry_run:
        print(
            f"[DRY-RUN] preset={preset_name} splits={splits} arms={len(arms)} models={models} "
            f"n_jobs={len(jobs)} gpus={gpus} out_root={out_root}"
        )
        for j in jobs:
            src = j["provenance"].get("commit_sha") or j["provenance"].get("source_type")
            print(
                f"  [{j['split_mode']:7s}] {j['job_id']:42s} | items={j['expected_items']:2d} k={j['expected_k']} "
                f"| cat={j['category']:17s} | src={src[:12] if isinstance(src, str) else src}"
            )
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    tag_suffix = f"_{args.status_tag}" if args.status_tag else ""
    (out_root / f"manifest{tag_suffix}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[OFFICIAL_BASELINES] preset={preset_name} splits={splits} jobs={len(jobs)} gpus={gpus} -> {out_root}")
    gpu_q: queue.Queue[str] = queue.Queue()
    for g in gpus:
        gpu_q.put(g)

    def _worker(job: dict[str, Any]) -> dict[str, Any]:
        g = gpu_q.get()
        try:
            return _run_one_job(job, g)
        finally:
            gpu_q.put(g)

    results: list[dict[str, Any]] = []
    n_fail = 0
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futs = {pool.submit(_worker, j): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"  [{len(results)}/{len(jobs)}] [{res['split_mode']}] {res['job_id']} | "
                f"{res['status'].upper()} | gpu={res['gpu']} rc={res['rc']} wall={res['wall_sec']}s",
                flush=True,
            )
            if res["status"] == "failed":
                n_fail += 1

    status_summary = {
        "preset": preset_name,
        "splits": splits,
        "total": len(jobs),
        "done": sum(1 for r in results if r["status"] == "done"),
        "skipped_complete": sum(1 for r in results if r["status"] == "skipped_complete"),
        "failed": n_fail,
        "results": sorted(results, key=lambda x: (x["split_mode"], x["job_id"])),
    }
    (out_root / f"run_status{tag_suffix}.json").write_text(json.dumps(status_summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OFFICIAL_BASELINES] Complete: done={status_summary['done']} skipped={status_summary['skipped_complete']} failed={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
