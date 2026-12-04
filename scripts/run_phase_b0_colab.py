"""Self-contained Colab A100/G4 remote runner for Phase B0 Track A (Dream + Qwen + E3 + E2 + E5/E8 + PPL + E6-T3).

Designed to run inside `/content/diffusion_collapse` on a persistent Colab A100 (or G4 fallback)
session after uploading the lightweight repo archive (`src/`, `scripts/`, `configs/`, `data/`, and
existing `WS-5` `chunk 0` prefixes for Dream/Qwen).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path("/content/diffusion_collapse")
OUT_ROOT = ROOT / "results" / "phase_b0"
WS5_DREAM_PREFIX = ROOT / "results" / "phase_a5_ws5" / "ws5_s2_dream"


def run_cmd(label: str, cmd: list[str], records: list[dict[str, Any]]) -> None:
    t0 = time.perf_counter()
    print(f"\n=== [{label}] START ===\n  cmd: {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["TOKENIZERS_PARALLELISM"] = "false"
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    dt = time.perf_counter() - t0
    rec = {"label": label, "returncode": int(proc.returncode), "wall_sec": round(dt, 2)}
    records.append(rec)
    print(f"=== [{label}] DONE rc={proc.returncode} wall={dt:.1f}s ===", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Task '{label}' failed with returncode={proc.returncode}")


def bench_cmd(
    out_name: str,
    model: str,
    arch: str,
    datasets: str,
    split: str,
    alg: str,
    k: int = 8,
    steps_ratio: float | None = None,
    eoser_min_gamma: float = 1.0,
    taps_sigma: float = 0.0,
    temperature: float | None = None,
    prompt_mode: str = "unified_fewshot",
    open_prompt_mode: str | None = None,
    log_sel_entropy: bool = False,
    forbid_stop_at_pos0: bool = False,
    start_chunk: int = 0,
    merge_prefix_dir: Path | None = None,
) -> list[str]:
    out_dir = OUT_ROOT / "colab_track_a" / out_name
    cmd = [
        sys.executable, "-u", str(ROOT / "scripts/run_benchmark.py"),
        "--protocol", str(ROOT / "configs/r6_protocol.yaml"),
        "--model", model,
        "--arch", arch,
        "--precision", "bf16",
        "--datasets", datasets,
        "--split", split,
        "--k", str(k),
        "--steps", "0",
        "--alg", alg,
        "--prompt-mode", prompt_mode,
        "--batch-size-qa", "8",
        "--batch-size-open", "8",
        "--out-dir", str(out_dir),
    ]
    if open_prompt_mode:
        cmd.extend(["--open-prompt-mode", open_prompt_mode])
    if steps_ratio is not None:
        cmd.extend(["--steps-ratio", str(steps_ratio)])
    if eoser_min_gamma < 1.0:
        cmd.extend(["--eoser-min-gamma", str(eoser_min_gamma), "--eoser-mode", "linear"])
    if taps_sigma > 0.0:
        cmd.extend(["--taps-sigma", str(taps_sigma), "--taps-psi", "0.90", "--taps-start", "0.10", "--taps-until", "0.70"])
    if temperature is not None:
        cmd.extend(["--temperature", str(temperature)])
    if log_sel_entropy:
        cmd.append("--log-sel-entropy")
    if forbid_stop_at_pos0:
        cmd.append("--forbid-stop-at-pos0")
    if start_chunk > 0:
        cmd.extend(["--start-chunk", str(start_chunk)])
    if merge_prefix_dir is not None:
        cmd.extend(["--merge-prefix-dir", str(merge_prefix_dir)])
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab Track A orchestrator for Phase B0.")
    parser.add_argument("--stage", choices=["all", "s2_dream", "s3_dream", "ppl_and_e6t3"], default="all")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    dream_inst = "Dream-org/Dream-v0-Instruct-7B"
    dream_base = "Dream-org/Dream-v0-Base-7B"
    qwen_inst = "Qwen/Qwen2.5-7B-Instruct"
    qwen_base = "Qwen/Qwen2.5-7B"

    if args.stage in ("all", "s2_dream"):
        # E3: Exact TAPS-onset step-s* logit margin diagnostic + pos-0 veto causal check
        run_cmd(
            "e3_dream_taps_onset",
            [sys.executable, "-u", str(ROOT / "scripts/diag_dream_taps_onset.py"),
             "--precision", "bf16", "--steps-list", "32,64",
             "--sigmas", "0.0,0.05,0.10,0.20,0.30",
             "--out-json", str(OUT_ROOT / "e3_dream_taps_onset.json")],
            records,
        )
        run_cmd(
            "b0_e3_dream_c01_veto",
            bench_cmd("b0_e3_dream_c01_veto", dream_inst, "dream", "coverageqa", "val_unseen", "maskgit_plus",
                      steps_ratio=0.5, taps_sigma=0.20, log_sel_entropy=True, forbid_stop_at_pos0=True),
            records,
        )
        run_cmd(
            "b0_e3_dream_c11_veto",
            bench_cmd("b0_e3_dream_c11_veto", dream_inst, "dream", "coverageqa", "val_unseen", "maskgit_plus",
                      steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, forbid_stop_at_pos0=True),
            records,
        )

        # E1-Dream: Complete 2x2 on val_unseen + short_suite
        e1_specs = [
            ("b0_val_dream_c00_tfull", "coverageqa,infinity_chat100", "val_unseen", None, 1.0, 0.0),
            ("b0_val_dream_c01_thalf", "coverageqa,infinity_chat100", "val_unseen", 0.5, 1.0, 0.20),
            ("b0_val_dream_c01_tfull", "coverageqa,infinity_chat100", "val_unseen", None, 1.0, 0.20),
            ("b0_val_dream_c10_thalf", "coverageqa,infinity_chat100", "val_unseen", 0.5, 0.4, 0.0),
            ("b0_val_dream_c10_tfull", "coverageqa,infinity_chat100", "val_unseen", None, 0.4, 0.0),
            ("b0_short_dream_c01_thalf", "short_suite", "short_suite", 0.5, 1.0, 0.20),
            ("b0_short_dream_c10_thalf", "short_suite", "short_suite", 0.5, 0.4, 0.0),
        ]
        for name, dsets, spl, sr, eg, ts in e1_specs:
            run_cmd(
                name,
                bench_cmd(name, dream_inst, "dream", dsets, spl, "maskgit_plus",
                          steps_ratio=sr, eoser_min_gamma=eg, taps_sigma=ts,
                          open_prompt_mode="chat_template", log_sel_entropy=True),
                records,
            )

        # E4: Dream-7B-Base & Qwen2.5-7B-Base on val_unseen (unified_fewshot)
        run_cmd(
            "b0_val_dream_base_c00_thalf",
            bench_cmd("b0_val_dream_base_c00_thalf", dream_base, "dream", "coverageqa,infinity_chat100", "val_unseen",
                      "maskgit_plus", steps_ratio=0.5, prompt_mode="unified_fewshot", log_sel_entropy=True),
            records,
        )
        run_cmd(
            "b0_val_qwen_base_ar_t10",
            bench_cmd("b0_val_qwen_base_ar_t10", qwen_base, "ar", "coverageqa,infinity_chat100", "val_unseen",
                      "ar", temperature=1.0, prompt_mode="unified_fewshot"),
            records,
        )

    if args.stage in ("all", "s3_dream"):
        # E2-Dream: Hyperparameter sweep (CovQA val_unseen, T=L/2, K=8)
        e2_specs = [
            ("b0_e2_dream_c01_s005", 1.0, 0.05),
            ("b0_e2_dream_c01_s010", 1.0, 0.10),
            ("b0_e2_dream_c01_s030", 1.0, 0.30),
            ("b0_e2_dream_c11_s005", 0.4, 0.05),
            ("b0_e2_dream_c11_s010", 0.4, 0.10),
            ("b0_e2_dream_c11_s030", 0.4, 0.30),
            ("b0_e2_dream_c10_g02", 0.2, 0.0),
            ("b0_e2_dream_c10_g06", 0.6, 0.0),
            ("b0_e2_dream_c10_g08", 0.8, 0.0),
        ]
        for name, eg, ts in e2_specs:
            run_cmd(
                name,
                bench_cmd(name, dream_inst, "dream", "coverageqa", "val_unseen", "maskgit_plus",
                          steps_ratio=0.5, eoser_min_gamma=eg, taps_sigma=ts, log_sel_entropy=True),
                records,
            )

        # Unified E5 + E8 (K=32, start_chunk=1, bsz=8 reusing WS-5 chunk 0)
        run_cmd(
            "b0_e58_dream_c00_k32",
            bench_cmd("b0_e58_dream_c00_k32", dream_inst, "dream", "coverageqa", "val_unseen", "maskgit_plus",
                      k=32, steps_ratio=0.5, log_sel_entropy=True, start_chunk=1,
                      merge_prefix_dir=WS5_DREAM_PREFIX / "ws5_val_dream_c00_thalf"),
            records,
        )
        run_cmd(
            "b0_e58_dream_c11_k32",
            bench_cmd("b0_e58_dream_c11_k32", dream_inst, "dream", "coverageqa", "val_unseen", "maskgit_plus",
                      k=32, steps_ratio=0.5, eoser_min_gamma=0.4, taps_sigma=0.20, log_sel_entropy=True, start_chunk=1,
                      merge_prefix_dir=WS5_DREAM_PREFIX / "ws5_val_dream_c11_thalf"),
            records,
        )
        run_cmd(
            "b0_e58_qwen_ar_k32",
            bench_cmd("b0_e58_qwen_ar_k32", qwen_inst, "ar", "coverageqa", "val_unseen", "ar",
                      k=32, temperature=1.0, start_chunk=1,
                      merge_prefix_dir=WS5_DREAM_PREFIX / "ws5_val_qwen_ar_t10"),
            records,
        )

    if args.stage in ("all", "ppl_and_e6t3"):
        # Mistral-7B-v0.3 PPL on all 7 new val_unseen runs in colab_track_a
        val_dirs = sorted(
            str(p) for p in (OUT_ROOT / "colab_track_a").iterdir()
            if p.is_dir() and p.name.startswith("b0_val_") and (p / "predictions.jsonl").exists()
        )
        if val_dirs:
            run_cmd(
                "ppl_colab_track_a",
                [sys.executable, "-u", str(ROOT / "scripts/evaluate_run.py"),
                 "--protocol", str(ROOT / "configs/r6_protocol.yaml"),
                 "--run-dirs", *val_dirs,
                 "--precision", "bf16",
                 "--compute-ppl",
                 "--out-json", str(OUT_ROOT / "b0_colab_track_a_eval.json"),
                 "--plot-dir", str(OUT_ROOT / "colab_plots")],
                records,
            )

        # E6 V2 Tier 3: Third-family Mistral-7B-Instruct-v0.3 Judge + >=90% Adversarial Gate
        run_cmd(
            "e6_v2_tier3_mistral_judge",
            [sys.executable, "-u", str(ROOT / "scripts/audit_covqa_e6_v2.py"),
             "--roots", f"{ROOT / 'results/phase_a5_ws5'},{OUT_ROOT / 'colab_track_a'}",
             "--tiers", "3",
             "--judge-precision", "bf16",
             "--out-json", str(OUT_ROOT / "e6_v2_tier3_mistral.json")],
            records,
        )

    status_path = OUT_ROOT / "colab_track_a_status.json"
    status_path.write_text(json.dumps({"stage": args.stage, "records": records}, indent=2), encoding="utf-8")
    print(f"\n[Colab Track A] ALL COMPLETE! Status saved to {status_path}", flush=True)


if __name__ == "__main__":
    main()
