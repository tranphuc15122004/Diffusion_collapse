"""Run and score the paired, TAPS-off order-only contrast on frozen CoverageQA."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0_closure import (
    compute_prompt_matched_rarefaction_pair,
    extract_covqa_matched_groups_per_question,
)
from src.data_utils import load_frozen_dataset, load_protocol
from src.metrics.stats import bootstrap_ci, holm_bonferroni, paired_permutation_test

PROTOCOL = ROOT / "configs/r6_protocol.yaml"
MANIFEST = ROOT / "configs/split_manifest.json"
DATASET = ROOT / "data/frozen/coverageqa.jsonl"
MODELS = {
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae"),
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07"),
    "sdar": ("JetLM/SDAR-8B-Chat-b32", "76fd4333a0c7e14a92e9873f05c295fd6954991a"),
    "llada2": ("inclusionAI/LLaDA2.0-mini", "dad945cac317da394b390f82c7b40691d8a881ed"),
    "llada2_flash": ("inclusionAI/LLaDA2.0-flash", "744c3f8c6c8317d2377d6d16d8a3d4be2caef563"),
}
CORE_MODELS = ("dream", "llada", "sdar", "llada2")
BLOCK_LENGTHS = {"sdar": 32, "llada2": 32}
CANVAS, STEPS, DRAWS, BATCH_SIZE = 64, 32, 32, 8
PRIMARY_K, SEED, TOKEN_TEMP, TOP_P, ORDER_TEMP = 8, 42, 0.6, 0.95, 0.20


@dataclass(frozen=True)
class Arm:
    directory: Path
    command: list[str]
    metadata: dict[str, Any]


def build_arms(
    directory: Path,
    checkpoint: str,
    split: str,
    *,
    order_temp: float = ORDER_TEMP,
    token_temp: float = TOKEN_TEMP,
) -> tuple[Arm, Arm]:
    model, revision = MODELS[checkpoint]
    arch = "llada2" if checkpoint == "llada2_flash" else checkpoint
    block_length = BLOCK_LENGTHS.get(arch)
    eoser_gamma = 1.0 if block_length else 0.4
    args = [
        "--protocol", str(PROTOCOL), "--model", model, "--revision", revision, "--arch", arch,
        "--datasets", "coverageqa", "--split", split, "--precision", "bf16",
        "--max-new-tokens", str(CANVAS), "--steps", str(STEPS), "--k", str(DRAWS),
        "--batch-size-qa", str(BATCH_SIZE), "--seed", str(SEED),
        "--prompt-mode", "unified_fewshot", "--temperature", str(token_temp),
        "--alg", "maskgit_plus", "--alg-temp-schedule", "constant",
        "--eoser-min-gamma", str(eoser_gamma), "--eoser-mode", "linear", "--taps-sigma", "0",
        "--eos-suppress-frac", "0", "--preserve-stop-commitments", "--log-sel-entropy",
    ]
    if block_length:
        args.extend(["--block-length", str(block_length)])
    metadata = {
        "model": model, "revision": revision, "arch": arch, "split": split, "precision": "bf16",
        "max_new_tokens": CANVAS, "steps": STEPS, "steps_ratio": None, "k": DRAWS,
        "mean_nfe": STEPS, "block_length": block_length, "batch_size_qa": BATCH_SIZE,
        "seed": SEED, "prompt_mode": "unified_fewshot", "temperature": float(token_temp), "top_p": TOP_P,
        "alg": "maskgit_plus", "alg_temp_schedule": "constant", "preserve_stop_commitments": True,
        "eoser_min_gamma": eoser_gamma, "eoser_mode": "linear", "taps_sigma": 0.0, "eos_suppress_frac": 0.0,
        "forbid_stop_at_pos0": False, "use_ass_schedule": False, "start_chunk": 0,
    }

    def arm(label: str, alg_temp: float) -> Arm:
        run_dir = directory / checkpoint / label
        command = [sys.executable, "-u", str(ROOT / "scripts/run_benchmark.py"), *args,
                   "--alg-temp", str(alg_temp), "--out-dir", str(run_dir)]
        return Arm(run_dir, command, {**metadata, "alg_temp": alg_temp})

    label = "block_confidence" if block_length else "c10"
    suffix = "" if abs(order_temp - ORDER_TEMP) < 1e-9 else f"_t{int(round(order_temp * 100)):03d}"
    return arm(label, 0.0), arm(f"{label}_nonstop_order{suffix}", float(order_temp))


def _stop_ids_for_model(model_id: str, proto: dict[str, Any]) -> tuple[int, ...]:
    for spec in proto.get("models", {}).values():
        if isinstance(spec, dict) and spec.get("id") == model_id and "stop_token_ids" in spec:
            return tuple(int(x) for x in spec["stop_token_ids"])
    return (151643, 151645)


def compute_first_eos_step_stats(
    orders: np.ndarray,
    gen_ids: np.ndarray,
    stop_token_ids: tuple[int, ...],
) -> dict[str, float | int | None]:
    """Compute prompt-level mean step of the first committed stop token (and pos-0 stop rate)."""
    stop_arr = np.asarray(stop_token_ids, dtype=gen_ids.dtype)
    is_stop = np.isin(gen_ids, stop_arr)
    has_stop = is_stop.any(axis=-1)
    first_pos = np.where(has_stop, is_stop.argmax(axis=-1), -1)
    n_prompts, n_draws, _ = orders.shape
    prompt_means: list[float] = []
    pos0_rates: list[float] = []
    for p in range(n_prompts):
        draw_steps = []
        pos0_cnt = 0
        for d in range(n_draws):
            pos = int(first_pos[p, d])
            if pos >= 0:
                draw_steps.append(float(orders[p, d, pos]))
                if pos == 0:
                    pos0_cnt += 1
        pos0_rates.append(pos0_cnt / float(n_draws))
        if draw_steps:
            prompt_means.append(float(np.mean(draw_steps)))
    return {
        "first_eos_step_mean": float(np.mean(prompt_means)) if prompt_means else None,
        "pos0_eos_rate": float(np.mean(pos0_rates)) if pos0_rates else 0.0,
        "n_prompts_with_eos": len(prompt_means),
    }


def validate_run(arm: Arm, expected_ids: set[str]) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Reject incomplete or mismatched arms before computing a paired score."""
    meta = json.loads((arm.directory / "run_meta.json").read_text())
    for key, expected in arm.metadata.items():
        if key not in meta or meta[key] != expected:
            raise ValueError(f"{arm.directory}: {key}={meta.get(key)!r}, expected {expected!r}")
    found = set()
    with (arm.directory / "predictions.jsonl").open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            qid = row["id"]
            if qid not in expected_ids or qid in found:
                raise ValueError(f"{arm.directory}: unexpected or duplicated prompt {qid}")
            if row["dataset"] != "coverageqa" or len(row["predictions"]) != DRAWS:
                raise ValueError(f"{arm.directory}: invalid predictions for {qid}")
            found.add(qid)
    if found != expected_ids:
        raise ValueError(f"{arm.directory}: missing prompts {sorted(expected_ids - found)}")

    order = []
    gids: list[np.ndarray] = []
    has_all_gids = True
    for qid in sorted(found):
        with np.load(arm.directory / "trajectories" / f"{qid}.npz") as traj:
            if (traj["unmask_steps"].shape != (DRAWS, CANVAS)
                    or traj["step_mask_entropy"].shape != (DRAWS, STEPS)):
                raise ValueError(f"{arm.directory}: invalid canvas or step count for {qid}")
            order.append(traj["unmask_steps"])
            if "gen_ids" in traj and traj["gen_ids"].shape == (DRAWS, CANVAS):
                gids.append(traj["gen_ids"])
            else:
                has_all_gids = False
    return np.stack(order), (np.stack(gids) if has_all_gids and gids else None), meta["runtime"]


def compare_predictions(control: Path, candidate: Path, reference: dict, k: int) -> dict[str, Any]:
    baseline = extract_covqa_matched_groups_per_question(control, reference, k_limit=k)
    variant = extract_covqa_matched_groups_per_question(candidate, reference, k_limit=k)
    ids = sorted(reference)

    def metrics(rows: dict) -> dict[str, np.ndarray]:
        values = {
            "coverage_recall": [len(set(rows[q]["valid_hits"])) / rows[q]["n_groups_gt"] for q in ids],
            "per_draw_accuracy": [len(rows[q]["valid_hits"]) / k for q in ids],
            "empty_rate": [rows[q]["n_empty"] / k for q in ids],
            "distinct_groups_per_prompt": [len(set(rows[q]["valid_hits"])) for q in ids],
        }
        return {key: np.asarray(v) for key, v in values.items()}

    c10, changed = metrics(baseline), metrics(variant)
    rarefaction = compute_prompt_matched_rarefaction_pair(variant, baseline, n_mc=500, seed=SEED)
    return {
        "prompts": len(ids),
        "control": {key: bootstrap_ci(v, n_boot=5000) for key, v in c10.items()},
        "order_only": {key: bootstrap_ci(v, n_boot=5000) for key, v in changed.items()},
        "delta": {key: bootstrap_ci(v - c10[key], n_boot=5000) for key, v in changed.items()},
        "coverage_recall_p": paired_permutation_test(
            c10["coverage_recall"], changed["coverage_recall"], n_perm=10000,
        )["p_value"],
        "equal_hit_rarefaction": rarefaction,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val_unseen", choices=("val_unseen", "test_unseen"))
    parser.add_argument("--out-root", type=Path, default=ROOT / "results/phase_b_order_control")
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=CORE_MODELS)
    parser.add_argument(
        "--order-temp",
        type=float,
        default=ORDER_TEMP,
        help="Non-stop position sampling temperature (default 0.20; use 0.50 with a separate --out-root for fallback probes)",
    )
    parser.add_argument(
        "--token-temp",
        type=float,
        default=TOKEN_TEMP,
        help="Token sampling temperature (default 0.60; use 1.0 with a separate --out-root for 2x2 probes)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print commands without running a model")
    mode.add_argument("--evaluate-only", action="store_true", help="Score completed arms on CPU")
    args = parser.parse_args()
    if args.order_temp <= 0.0:
        parser.error("--order-temp must be strictly positive")
    if args.token_temp < 0.0:
        parser.error("--token-temp must be non-negative")

    directory = args.out_root.resolve() / args.split
    pairs = {family: build_arms(directory, family, args.split, order_temp=args.order_temp, token_temp=args.token_temp) for family in MODELS}
    selected = {family: pairs[family] for family in dict.fromkeys(args.models)}
    if args.dry_run:
        for arms in selected.values():
            for arm in arms:
                print(shlex.join(arm.command))
        return

    if not args.evaluate_only:
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("Generation requires a CUDA GPU with native BF16 support. Use --dry-run or --evaluate-only on CPU.")
        if "sdar" in selected and find_spec("flash_attn") is None:
            parser.error("The pinned SDAR checkpoint imports flash_attn. Install it for SDAR or select the remaining models.")

    splits = json.loads(MANIFEST.read_text(encoding="utf-8"))["splits"]["coverageqa"]
    saved_ids = splits[args.split]
    ids = set(saved_ids)
    other_splits = (other for split, other in splits.items() if split != args.split and isinstance(other, list))
    if len(ids) != len(saved_ids) or not ids or any(ids.intersection(other) for other in other_splits):
        raise ValueError(f"Invalid CoverageQA split {args.split}")
    reference = {row["id"]: row for row in load_frozen_dataset("coverageqa") if row["id"] in ids}
    if reference.keys() != ids:
        raise ValueError(f"Frozen CoverageQA is missing IDs from {args.split}")
    if float(load_protocol(PROTOCOL)["decoding"]["top_p"]) != TOP_P:
        raise ValueError("Protocol top_p differs from the locked contrast")

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_plan = {
            "split": args.split,
            "primary_k": PRIMARY_K,
            "file_sha256": {
                str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (PROTOCOL, MANIFEST, DATASET, ROOT / "scripts/run_benchmark.py",
                             ROOT / "src/model_loader.py", ROOT / "src/llada_sampler.py",
                             ROOT / "src/block_order_sampler.py")
            },
            "arms": {family: [arm.metadata for arm in arms] for family, arms in pairs.items()},
        }
        plan_path = directory / "run_plan.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != run_plan:
            raise ValueError(f"Run plan differs from {plan_path}. Use a fresh output root.")
        if not plan_path.exists():
            if any((arm.directory / "predictions.jsonl").exists() for arms in pairs.values() for arm in arms):
                raise ValueError("Existing predictions lack a run plan. Use a fresh output root.")
            plan_path.write_text(json.dumps(run_plan, indent=2) + "\n", encoding="utf-8")

        proto_cfg = load_protocol(PROTOCOL)
        report = {"split": args.split, "primary_k": PRIMARY_K, "order_temp": args.order_temp, "n_prompts": len(ids), "models": {}}
        for family, (control, candidate) in selected.items():
            orders, gen_id_arrays, runtimes = [], [], []
            for arm in (control, candidate):
                if not args.evaluate_only:
                    print(f"Running {family}/{arm.directory.name}", flush=True)
                    subprocess.run(arm.command, cwd=ROOT, check=True)
                order, gen_ids, runtime = validate_run(arm, ids)
                orders.append(order)
                gen_id_arrays.append(gen_ids)
                runtimes.append(runtime)
            if runtimes[0] != runtimes[1]:
                raise ValueError(f"{family}: control and variant have different runtimes")
            by_k = {
                str(k): compare_predictions(control.directory / "predictions.jsonl",
                                            candidate.directory / "predictions.jsonl", reference, k)
                for k in range(PRIMARY_K, DRAWS + 1, PRIMARY_K)
            }
            eos_shift: dict[str, Any] = {}
            if gen_id_arrays[0] is not None and gen_id_arrays[1] is not None:
                stop_ids = _stop_ids_for_model(control.metadata["model"], proto_cfg)
                eos_ctrl = compute_first_eos_step_stats(orders[0], gen_id_arrays[0], stop_ids)
                eos_cand = compute_first_eos_step_stats(orders[1], gen_id_arrays[1], stop_ids)
                delta_step = (
                    float(eos_cand["first_eos_step_mean"] - eos_ctrl["first_eos_step_mean"])
                    if (eos_ctrl["first_eos_step_mean"] is not None and eos_cand["first_eos_step_mean"] is not None)
                    else None
                )
                eos_shift = {
                    "control": eos_ctrl,
                    "order_only": eos_cand,
                    "delta_first_eos_step": delta_step,
                }
            report["models"][family] = {
                "baseline": control.directory.name,
                "order_temp": args.order_temp,
                "runtime": runtimes[0],
                "fraction_positions_with_changed_commit_step": float(np.mean(orders[0] != orders[1])),
                "first_eos_step_shift": eos_shift,
                "by_k": by_k,
            }
            ci = by_k[str(PRIMARY_K)]["delta"]["coverage_recall"]
            print(f"{family} ΔRecall@8={ci['mean']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]", flush=True)

        if set(CORE_MODELS) <= selected.keys():
            primary = [report["models"][model]["by_k"][str(PRIMARY_K)] for model in CORE_MODELS]
            for row, adjusted in zip(primary, holm_bonferroni([row["coverage_recall_p"] for row in primary])):
                row["coverage_recall_p_holm_across_core_models"] = adjusted
        suffix = "" if selected.keys() == set(CORE_MODELS) else "." + "_".join(sorted(selected))
        report_path = directory / f"order_control{suffix}_report.json"
        temp_path = report_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp_path.replace(report_path)
        print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
