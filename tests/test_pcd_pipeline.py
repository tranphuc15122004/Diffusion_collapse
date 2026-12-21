"""Integration, CLI-to-validator, F0 4-slot, V_probe, F2 512-pair, overnight launcher, and analyzer tests for PCD v0.1."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import analyze_pcd as analyze_pcd_mod
from scripts import analyze_stage2f as analyze_stage2f_mod
from scripts import run_benchmark as run_benchmark_mod
from scripts.analyze_pcd import analyze_pcd_dev, render_pcd_markdown_report
from scripts.analyze_rcd_v2 import audit_rcd_v2_zero_leakage
from scripts.run_benchmark import _merge_stage2_telemetry, build_parser, compute_checkpoint_fingerprint
from scripts.run_pcd_b200 import (
    PCD_ABLATION_ALL_ARMS,
    _run_f2_stage,
    _try_reuse_baseline_cell,
    build_pcd_tasks,
    execute_pcd_tasks,
    inspect_pcd_task_state,
)
from scripts.run_rcd_v2_b200 import DEFAULT_DEV_SEEDS, load_dev_split_items, validate_rcd_v2_dev_split
from src.block_order_sampler import generate_block_order_batch
from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.pcd_replay import (
    calibrate_pcd_qctrl,
    offline_pcd_replay_cache,
    run_pcd_forks,
    run_pcd_v_probe,
    score_pcd_forks,
    score_pcd_v_probe,
)
from src.pcd_sampler import PCD_VERSION, PCDConfig, select_pcd_positions_batch
from src.rcd_sampler import build_binary_role_table


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    mask_token_id = 2

    def __len__(self) -> int:
        return 32

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
        ids = torch.full((len(texts), 4), 5, dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, ids: list[int], skip_special_tokens: bool = True, **kwargs: Any) -> str:
        return " ".join(f"tok{int(x)}" for x in ids if not (skip_special_tokens and int(x) in (0, 1, 2)))


class _DummyDiffusionModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 32, *, coupled_lr: bool = False) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.coupled_lr = coupled_lr
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=2, vocab_size=vocab_size)
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        bsz, seqlen = input_ids.shape
        logits = torch.full((bsz, seqlen, self.vocab_size), -5.0, dtype=torch.float32)
        logits[:, :, 10] = 0.4
        logits[:, :, 11] = 0.4
        logits[:, :, 12] = 0.3
        logits[:, :, 13] = 0.3
        if self.coupled_lr and seqlen >= 6:
            for b in range(bsz):
                tok_l = int(input_ids[b, 4].item())
                if tok_l == 10:
                    logits[b, 5, 12] = 4.0
                    logits[b, 5, 13] = -4.0
                elif tok_l == 11:
                    logits[b, 5, 12] = -4.0
                    logits[b, 5, 13] = 4.0
        return SimpleNamespace(logits=logits)


class _ForkCoupled512Model(torch.nn.Module):
    """12-position / 6-step deterministic mock whose L=0,R=1 coupling varies cleanly with history."""

    def __init__(self, vocab_size: int = 32) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=2, vocab_size=vocab_size)
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.pa_sched = [0.6, 0.3, 0.6, 0.5, 0.5, 0.5]

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        bsz, seqlen = input_ids.shape
        p_len = seqlen - 12
        logits = torch.full((bsz, seqlen, self.vocab_size), -9.0, dtype=torch.float32)
        for b in range(bsz):
            gen = input_ids[b, p_len:]
            n_unmasked = int((gen != 2).sum().item())
            step_idx = min(n_unmasked // 2, 5)
            p_a = self.pa_sched[step_idx]
            p_b = 1.0 - p_a
            # Unmasked positions in tail 4..11 get higher confidence during steps 0..3
            # so step 4 leaves positions 0..3 masked as a 4-way tie
            logits[b, p_len + 0, 10] = math.log(p_a)
            logits[b, p_len + 0, 11] = math.log(p_b)
            tok0 = int(gen[0].item())
            if tok0 == 10:
                logits[b, p_len + 1, 12] = math.log(0.9)
                logits[b, p_len + 1, 13] = math.log(0.1)
            elif tok0 == 11:
                logits[b, p_len + 1, 12] = math.log(0.1)
                logits[b, p_len + 1, 13] = math.log(0.9)
            else:
                r12 = 0.1 + 0.8 * p_a
                logits[b, p_len + 1, 12] = math.log(r12)
                logits[b, p_len + 1, 13] = math.log(1.0 - r12)
            # Positions 2, 3 tied with p=0.5 (same logits scale as pos 0, 1); positions 4..11 higher confidence on early steps
            for pos in (2, 3):
                logits[b, p_len + pos, 14] = 0.0
                logits[b, p_len + pos, 15] = 0.0
            for pos in range(4, 12):
                logits[b, p_len + pos, 16] = 4.0
        return SimpleNamespace(logits=logits)


def test_mock_dream_llada_and_block_order_pcd() -> None:
    tok = _DummyTokenizer()
    model = _DummyDiffusionModel(vocab_size=32)
    cfg = PCDConfig(history_len=4, min_history=2)

    out_d = generate_dream_batch(
        model, tok, ["q1", "q2"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, seed=42, stop_token_ids=(1,),
        pcd_enable=True, pcd_config=cfg, exclude_mask_logit=True,
    )
    assert out_d["gen_ids"].shape == (2, 8)
    assert out_d["stage2_telemetry"]["telemetry_type"] == "pcd"
    assert "pcd_step_trace" in out_d

    out_l = generate_llada_batch(
        model, tok, ["q1", "q2"], max_new_tokens=8, steps=4, alg="strict_tpp",
        temperature=0.6, top_p=0.95, seed=42, mask_token_id=2, stop_token_ids=(1,),
        pcd_enable=True, pcd_config=cfg, exclude_mask_logit=True,
    )
    assert out_l["gen_ids"].shape == (2, 8)
    assert out_l["stage2_telemetry"]["telemetry_type"] == "pcd"

    out_b = generate_block_order_batch(
        model, tok, ["q1", "q2"], arch="sdar", max_new_tokens=8, steps=4, block_length=4,
        alg="strict_tpp", alg_temp=0.0, temperature=0.6, top_p=0.95, seed=42, mask_token_id=2, stop_token_ids=(1,),
        pcd_enable=True, pcd_config=cfg,
    )
    assert out_b["gen_ids"].shape == (2, 8)
    assert out_b["stage2_telemetry"]["exposure_scope"] == "block_local"

    with pytest.raises(ValueError):
        generate_llada_batch(
            model, tok, ["q1"], max_new_tokens=8, steps=4, alg="strict_tpp",
            rcd_enable=True, pcd_enable=True,
        )


def test_run_benchmark_cli_to_inspect_pcd_task_state_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise scripts/run_benchmark.py:main -> inspect_pcd_task_state across 6 PCD arms on Dream & LLaDA."""
    monkeypatch.setattr(run_benchmark_mod, "load_model_and_tokenizer", lambda *a, **kw: (_DummyDiffusionModel(), _DummyTokenizer()))
    monkeypatch.setattr(run_benchmark_mod, "unload_model", lambda m: None)

    def _mock_gen(*args: Any, **kwargs: Any) -> dict[str, Any]:
        bsz = len(args[2]) if len(args) > 2 else len(kwargs["prompts"])
        max_new = int(kwargs["max_new_tokens"])
        cfg = kwargs.get("pcd_config")
        steps_i = int(kwargs["steps"])
        phase_zero = {
            "n_rows": max(1, bsz),
            "floor_active": 0,
            "delay_eligible": 0,
            "delay_active": 0,
            "event_C_active": 0,
            "sum_w": 0.0,
            "sum_d": 0.0,
            "sum_kl_floor": 0.0,
            "sum_kl_delay": 0.0,
            "sum_kl_vs_p0": 0.0,
            "sum_kl_vs_cp": 0.0,
            "sum_exp_rbar_Q": 0.0,
            "sum_exp_D_P0": 0.0,
            "sum_exp_D_P": 0.0,
            "sum_exp_D_Q": 0.0,
        }
        out_d: dict[str, Any] = {
            "sequences": torch.zeros((bsz, 4 + max_new), dtype=torch.long),
            "gen_ids": torch.full((bsz, max_new), 10, dtype=torch.long),
            "texts": ["answer"] * bsz,
            "prompt_len": 4,
            "step_mask_entropy": torch.zeros((bsz, 2)),
            "unmask_steps": torch.zeros((bsz, max_new), dtype=torch.long),
            "unmask_probs": torch.ones((bsz, max_new)),
            "nfe": steps_i,
            "stage2_telemetry": {
                "telemetry_type": "pcd" if kwargs.get("pcd_enable") else "none",
                "n_steps": steps_i,
                "pcd_version": PCD_VERSION,
                "pcd_config_hash": cfg.config_hash() if cfg is not None else None,
                "n_trajectories": bsz,
                "row_step_count": bsz * max(2, steps_i),
                "pcd_nonfinite_steps": 0,
                "p_E_delay_trajectory": 0.0,
                "p_E_floor_trajectory": 0.0,
                "p_E_event_C_trajectory": 0.0,
                "mean_d": 0.0,
                "mean_w": 0.0,
                "sum_d_per_trajectory": 0.0,
                "sum_kl_delay_per_trajectory": 0.0,
                "sum_kl_floor_per_trajectory": 0.0,
                "phase_stats": {ph: dict(phase_zero) for ph in ("early", "mid", "late")},
            },
        }
        if kwargs.get("pcd_enable"):
            s_arr = np.repeat(np.arange(steps_i, dtype=np.int16), bsz)
            d_arr = np.tile(np.arange(bsz, dtype=np.int16), steps_i)
            out_d["pcd_step_trace"] = {
                "step_idx": s_arr,
                "draw_idx": d_arr,
                "w": np.zeros_like(s_arr, dtype=np.float32),
                "d": np.zeros_like(s_arr, dtype=np.float32),
            }
        return out_d

    monkeypatch.setattr(run_benchmark_mod, "generate_dream_batch", _mock_gen)
    monkeypatch.setattr(run_benchmark_mod, "generate_llada_batch", _mock_gen)

    arms = ("pcd", "pcd_floor", "pcd_delay", "pcd_sig_ler", "pcd_wide_simplex", "pcd_disabled")
    tasks = []
    for stage_name, arm in (
        ("dev_2x2", "pcd"),
        ("dev_2x2", "pcd_floor"),
        ("dev_2x2", "pcd_delay"),
        ("ablation_signal", "pcd_sig_ler"),
        ("ablation_theory", "pcd_wide_simplex"),
        ("dev_2x2", "pcd_disabled"),
    ):
        tasks.extend(
            build_pcd_tasks(
                root=ROOT,
                out_root=tmp_path,
                stage=stage_name,
                models=("dream", "llada"),
                datasets=("coverageqa",),
                arms=(arm,),
                seeds=(101,),
                k_draws=2,
                max_items=2,
                require_qctrl_calib=False,
                include_theory=True,
            )
        )
    assert len(tasks) == 12

    for t in tasks:
        cmd_args = t["cmd"][3:]  # strip [python, -u, .../scripts/run_benchmark.py]
        monkeypatch.setattr(sys, "argv", ["scripts/run_benchmark.py", *cmd_args])
        run_benchmark_mod.main()
        st = inspect_pcd_task_state(t)
        assert st["complete"] is True and st["state"] == "complete", f"{t['label']} failed: {st}"

    # Verify idempotent resume does not wipe outputs or re-launch completed tasks
    def _forbid_subproc(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Completed task should be skipped on resume without re-running subprocess")

    monkeypatch.setattr(subprocess, "run", _forbid_subproc)
    execute_pcd_tasks(tasks, root=ROOT)


def test_overnight_pcd_worker_execution_and_error_abort(tmp_path: Path) -> None:
    """Exercise scripts/overnight_pcd.sh _worker in a sandbox repo for success + fail-fast ABORTED_ERROR."""
    sandbox = tmp_path / "repo"
    for rel in (
        "scripts", "src", "tests", "configs", "docs/v3.4.3_sw_vcd_acl2027",
    ):
        (sandbox / rel).mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "scripts" / "overnight_pcd.sh", sandbox / "scripts" / "overnight_pcd.sh")
    (sandbox / "configs" / "split_manifest.json").write_text("{}", encoding="utf-8")
    (sandbox / "src" / "pcd_sampler.py").write_text("# stub\n", encoding="utf-8")
    (sandbox / "src" / "pcd_replay.py").write_text("# stub\n", encoding="utf-8")
    (sandbox / "docs" / "v3.4.3_sw_vcd_acl2027" / "check_pcd_audit.py").write_text("print('audit ok')\n", encoding="utf-8")
    (sandbox / "tests" / "test_pcd_sampler.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (sandbox / "tests" / "test_pcd_pipeline.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (sandbox / "scripts" / "analyze_pcd.py").write_text(
        "import argparse; p=argparse.ArgumentParser(); p.add_argument('--results-root'); p.parse_known_args(); print('analyzed')\n",
        encoding="utf-8",
    )
    runner_py = sandbox / "scripts" / "run_pcd_b200.py"
    runner_py.write_text(
        "import argparse, json, os; from pathlib import Path\n"
        "p=argparse.ArgumentParser(); p.add_argument('--stage'); p.add_argument('--out-root'); a,_=p.parse_known_args()\n"
        "if a.out_root:\n"
        "    oroot = Path(a.out_root); oroot.mkdir(parents=True, exist_ok=True)\n"
        "    (oroot/f'{a.stage}.ok').write_text('ok')\n"
        "    if a.stage == 'f0':\n"
        "        (oroot/'f0_replay').mkdir(parents=True, exist_ok=True)\n"
        "        (oroot/'f0_replay'/'dream_coverageqa_probe_pool.json').write_text('{}')\n"
        "    if a.stage == 'dev_main':\n"
        "        cd = oroot/'rollout'/'cell1'; cd.mkdir(parents=True, exist_ok=True)\n"
        "        (cd/'config_manifest.json').write_text('{}')\n"
        "        (cd/'item_metrics').mkdir(parents=True, exist_ok=True)\n"
        "        import numpy as _np; _np.savez(cd/'item_metrics'/'covqa_000_pcd_trace.npz', step_idx=_np.zeros((2,), dtype=_np.int16), draw_idx=_np.arange(2, dtype=_np.int16))\n"
        "if os.environ.get('FAIL_STAGE') == a.stage: raise SystemExit(42)\n",
        encoding="utf-8",
    )

    base_ok = tmp_path / "run_ok"
    env_ok = dict(os.environ, REPO_DIR=str(sandbox), PCD_BASE_DIR=str(base_ok), PCD_PYTHON=sys.executable)
    p_ok = subprocess.run(
        ["bash", str(sandbox / "scripts" / "overnight_pcd.sh"), "_worker"],
        cwd=str(sandbox), env=env_ok, capture_output=True, text=True,
    )
    assert p_ok.returncode == 0, p_ok.stderr
    assert json.loads((base_ok / "state.json").read_text())["phase"] == "COMPLETED_DEV_ONLY"
    bundle_p = base_ok / "pcd_dev_results_bundle.tar.gz"
    assert bundle_p.exists()
    import tarfile
    with tarfile.open(bundle_p, "r:gz") as tf:
        names = set(tf.getnames())
        assert "dev/f0_replay/dream_coverageqa_probe_pool.json" in names
        assert "dev/rollout/cell1/config_manifest.json" in names
        assert "dev/rollout/cell1/item_metrics/covqa_000_pcd_trace.npz" in names
        st_in_tar = json.loads(tf.extractfile("state.json").read().decode("utf-8"))
        assert st_in_tar["phase"] == "COMPLETED_DEV_ONLY"
    assert "Starting R1 -> R6 pipeline" in (base_ok / "status.log").read_text()

    base_fail = tmp_path / "run_fail"
    env_fail = dict(env_ok, PCD_BASE_DIR=str(base_fail), FAIL_STAGE="f0")
    p_fail = subprocess.run(
        ["bash", str(sandbox / "scripts" / "overnight_pcd.sh"), "_worker"],
        cwd=str(sandbox), env=env_fail, capture_output=True, text=True,
    )
    assert p_fail.returncode != 0
    assert json.loads((base_fail / "state.json").read_text())["phase"] == "ABORTED_ERROR"
    assert "[PCD_ABORT]" in (base_fail / "status.log").read_text()


def test_f0_4slot_calibration_exact_recovery() -> None:
    """F0 4-slot calibration recovers (tau'=0.15, lam'=18.0, matching_pass=True)."""
    cfg = PCDConfig(tau=0.15, tau_ref=0.15, lam=18.0, eta=0.0, beta=0.0)
    vocab = 8
    tbl = build_binary_role_table(vocab, stop_token_ids=[0], mask_token_id=2)
    stop_probs = [0.5, 0.1, 0.4, 0.0]
    sp = torch.zeros((1, 4, vocab), dtype=torch.float64)
    for idx, ps in enumerate(stop_probs):
        sp[0, idx, 0] = ps
        sp[0, idx, 3] = 1.0 - ps
    mp = sp.max(dim=-1).values
    out = select_pcd_positions_batch(
        max_prob=mp, sample_probs=sp, gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
        gen_mask=torch.ones((1, 4), dtype=torch.bool), role_table=tbl,
        k_per_row=2, step_idx=0, total_steps=6, config=cfg,
    )
    m = out["metrics"]
    rec = {
        "prompt_id": "p0",
        "ref_policy": "det",
        "step_idx": 0,
        "phase": "early",
        "k_eff": 2,
        "m_vec": mp[0].detach().double().cpu(),
        "r_vec": out["r"][0].detach().double().cpu(),
        "e_vec": out["e"][0].detach().double().cpu(),
        "ell_vec": out["ell"][0].detach().double().cpu(),
        "a_vec": out["ell"][0].detach().double().cpu(),
        "v2_kl_vs_cp": float(m["kl_vs_cp"][0].item()),
        "v2_exp_rbar": float(m["exp_rbar_Q"][0].item()),
        "v2_exp_rexact": float(m["exp_D_Q"][0].item()),
    }
    cal = calibrate_pcd_qctrl([rec], tau_ref=cfg.tau_ref, config=cfg)
    assert cal["matching_pass"] is True
    assert abs(cal["tau_prime"] - 0.15) < 1e-4
    assert abs(cal["lam_prime"] - 18.0) < 1e-3


def test_v_probe_unbiased_null_coupled_zero_delta_and_single_prompt() -> None:
    tok = _DummyTokenizer()
    tbl = build_binary_role_table(32, stop_token_ids=[0, 1], mask_token_id=2)
    cfg = PCDConfig(history_len=4, min_history=2)

    pool_valid = {
        "early:low": [
            {
                "prompt_id": "p0", "ref_policy": "det", "step_idx": 1, "total_steps": 4,
                "phase": "early", "k_eff": 2, "canvas_gen_ids": [2] * 6,
                "lead_L": 0, "right_R": 1, "id_a": 10, "id_b": 11,
                "p_a": 0.5, "p_b": 0.5, "c_ab": 0.25, "w": 0.05, "w_shuffled": 0.0,
                "ler": 0.0, "gini_L": 0.5, "r_volatility": 0.0, "e_R": 0.0, "ell_L": 1.0,
                "n_hist": 2, "gamma": 0.2, "e_fit_norm": 0.0, "eps_n": 0.02,
                "delta_hat_norm": 0.5, "delta_hat_sparse": {12: 0.5, 13: -0.5},
                "has_delta_hat": True, "skip_reason": "ok", "bucket": "early:low",
            }
        ]
    }
    m_coupled = _DummyDiffusionModel(vocab_size=32, coupled_lr=True)
    res_c = run_pcd_v_probe(
        model=m_coupled, tokenizer=tok, prompts_by_id={"p0": "q"}, probe_pool=pool_valid,
        arch="llada", role_table=tbl, max_states=1, j0_companions=3, config=cfg,
    )
    assert res_c["records"][0]["v_tilde_ab"] > 0.1
    sc_1p = score_pcd_v_probe(res_c)
    assert sc_1p["n_states"] == 1
    assert sc_1p["out_of_sample_valid"] is False
    assert (sc_1p.get("a3_calibration") or {}).get("calib_q90_a3_ratio") is None

    # Legitimate delta_hat == 0 still computes l_hat == 0 and a3_ratio when has_delta_hat=True
    pool_zero = {
        "early:low": [
            {
                **pool_valid["early:low"][0],
                "delta_hat_norm": 0.0, "delta_hat_sparse": {}, "has_delta_hat": True,
                "n_hist": 5, "gamma": 0.25, "c_ab": 0.25,
            }
        ]
    }
    res_z = run_pcd_v_probe(
        model=m_coupled, tokenizer=tok, prompts_by_id={"p0": "q"}, probe_pool=pool_zero,
        arch="llada", role_table=tbl, max_states=1, j0_companions=3, config=cfg,
    )
    assert res_z["records"][0]["l_hat"] is not None
    assert res_z["records"][0]["a3_ratio"] is not None and res_z["records"][0]["a3_ratio"] > 0.0
    m_null = _DummyDiffusionModel(vocab_size=32, coupled_lr=False)
    res_zn = run_pcd_v_probe(
        model=m_null, tokenizer=tok, prompts_by_id={"p0": "q"}, probe_pool=pool_zero,
        arch="llada", role_table=tbl, max_states=1, j0_companions=3, config=cfg,
    )
    assert abs(res_zn["records"][0]["l_hat"]) < 1e-9

    res_n = run_pcd_v_probe(
        model=m_null, tokenizer=tok, prompts_by_id={"p0": "q"}, probe_pool=pool_valid,
        arch="llada", role_table=tbl, max_states=1, j0_companions=3, config=cfg,
    )
    assert abs(res_n["records"][0]["v_tilde_ab"]) < 1e-9


def test_f2_512_pairs_coupling_floor_candidate_vs_risk_and_2group() -> None:
    """Verify F2 512-pair coupling fidelity, floor_only C retention, candidate_vs_risk_only, and 2-group case."""
    tok = _DummyTokenizer()
    model = _ForkCoupled512Model(vocab_size=32)
    tbl = build_binary_role_table(32, stop_token_ids=[0, 1], mask_token_id=2)
    cfg = PCDConfig(
        history_len=8, min_history=5, eta=0.0, beta=4.0,
        signal_mode="history_contrast",
    )
    prompts = [f"q{i}" for i in range(64)]
    pids = [f"p{i}" for i in range(64)]

    # 1. Policy mode (512 pairs: 64 prompts x 8 draws)
    f2_pol = run_pcd_forks(
        model=model, tokenizer=tok, prompts=prompts, prompt_ids=pids,
        arch="llada", role_table=tbl, max_new_tokens=12, steps=6,
        seed=303, k_draws=8, config=cfg, fork_mode="policy",
    )
    assert f2_pol["negative_control"]["n_pairs"] == 512
    assert f2_pol["negative_control"]["all_exact_match"] is True
    forks = f2_pol["forks"]
    c_in_a = sum(1 for r in forks if (r["lead_L"] in r["arm_a"]["slots"] and r["right_R"] in r["arm_a"]["slots"]))
    c_in_b = sum(1 for r in forks if (r["lead_L"] in r["arm_b"]["slots"] and r["right_R"] in r["arm_b"]["slots"]))
    switched = sum(1 for r in forks if r["arm_a"]["slots"] != r["arm_b"]["slots"])
    mean_d = float(np.mean([r["d"] for r in forks]))
    # Candidate keeps substantial C mass (vs 0 before coupling bugfix) and switch rate ~ d
    assert c_in_a > 20 and c_in_b > c_in_a
    assert abs((switched / 512.0) - mean_d) < 0.04

    # 2. candidate_vs_risk_only (Q_cand vs P_0)
    f2_cr = run_pcd_forks(
        model=model, tokenizer=tok, prompts=prompts[:8], prompt_ids=pids[:8],
        arch="llada", role_table=tbl, max_new_tokens=12, steps=6,
        seed=303, k_draws=4, config=cfg, fork_mode="candidate_vs_risk_only",
    )
    assert f2_cr["negative_control"]["has_pairs"] is True
    assert f2_cr["negative_control"]["all_exact_match"] is True

    # 3. floor_only retains C when R is open (128 pairs: 16 prompts x 8 draws)
    cfg_fl = PCDConfig(history_len=4, min_history=2, eta=0.9, floor_start_step=0, beta=0.0)
    f2_fl = run_pcd_forks(
        model=_DummyDiffusionModel(vocab_size=32, coupled_lr=True),
        tokenizer=tok, prompts=prompts[:16], prompt_ids=pids[:16],
        arch="llada", role_table=tbl, max_new_tokens=6, steps=3,
        seed=303, k_draws=8, config=cfg_fl, fork_mode="floor_only",
    )
    assert f2_fl["negative_control"]["all_exact_match"] is True
    c_fl_a = sum(1 for r in f2_fl["forks"] if (r["lead_L"] in r["arm_a"]["slots"] and r["right_R"] in r["arm_a"]["slots"]))
    assert c_fl_a > 5  # C preserved in A = C U F

    # 4. 0-pair fork fails negative_control safely
    zero_fork = {
        "protocol": "pcd_f2_policy", "fork_mode": "policy", "seed": 303, "k_draws": 2,
        "n_prompts_total": 1, "n_eligible_prompts": 0, "ineligible_prompts": [{"prompt_id": "p0"}],
        "negative_control": {"n_pairs": 0, "has_pairs": False, "all_exact_match": False},
        "forks": [],
    }
    z_sc = score_pcd_forks(zero_fork, {"p0": {"id": "p0", "answers": [["tok10"]]}})
    assert z_sc["negative_control"]["has_pairs"] is False
    assert z_sc["negative_control"]["all_exact_match"] is False


def test_orchestrator_cell_counts_and_cli_guards(tmp_path: Path) -> None:
    parser = build_parser()
    ns = parser.parse_args(["--model", "m", "--arch", "llada", "--alg", "strict_tpp", "--pcd-enable", "--out-dir", str(tmp_path)])
    assert ns.pcd_enable is True

    tasks_main = build_pcd_tasks(root=ROOT, out_root=tmp_path, stage="dev_main", require_qctrl_calib=False)
    assert len(tasks_main) == 116
    tasks_abl = build_pcd_tasks(root=ROOT, out_root=tmp_path, stage="dev_ablation", require_qctrl_calib=False)
    assert len(tasks_abl) == 48

    with pytest.raises(PermissionError):
        validate_rcd_v2_dev_split("test_unseen")
    with pytest.raises(PermissionError):
        validate_rcd_v2_dev_split("val_unseen")


def test_analyze_pcd_dev_real_pvalues_completeness_and_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify BGE tuple unpacking, fail-closed completeness/provenance, A3 in C2, p-values, and leakage."""
    inc = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True)
    assert inc["status"] == "INCOMPLETE"
    assert inc["rollout_complete"] is False and inc["mechanism_complete"] is False

    tasks_main = build_pcd_tasks(root=ROOT, out_root=tmp_path, stage="dev_main", require_qctrl_calib=False)
    cov_items = load_dev_split_items(ROOT, "coverageqa", "pilot")
    inf_items = load_dev_split_items(ROOT, "infinity_chat100", "pilot")
    sh_items = load_dev_split_items(ROOT, "short_suite", "short_suite")

    distinct_open = [
        f"Substantive independent analytical explanation number {j} discussing topic diversity without repetition."
        for j in range(8)
    ]
    same_open = [distinct_open[0]] * 8

    ckpt_fp_by_fam: dict[str, str] = {}
    for t in tasks_main:
        od = Path(t["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        ds = t["dataset"]
        arm = t["arm"]
        is_cand = arm == "pcd"
        if ds == "coverageqa":
            preds = []
            for it in cov_items:
                ans = it["answers"]
                a0 = ans[0][0] if ans and ans[0] else "yes"
                a1 = ans[1][0] if len(ans) >= 2 and ans[1] else a0
                draws = [a0, a1] * 4 if is_cand else [a0] * 8
                preds.append({
                    "id": str(it["id"]), "dataset": "coverageqa", "predictions": draws,
                    "nfe_chunks": [int(t["steps"])],
                })
        elif ds == "infinity_chat100":
            preds = [
                {
                    "id": str(it["id"]), "dataset": "infinity_chat100",
                    "predictions": (distinct_open if is_cand else same_open),
                    "nfe_chunks": [int(t["steps"])],
                }
                for it in inf_items
            ]
        else:
            preds = [
                {
                    "id": str(it["id"]), "dataset": "coverageqa", "predictions": ["Concise reply."] * 8,
                    "nfe_chunks": [int(t["steps"])],
                }
                for it in sh_items
            ]
        (od / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")
        exp = t["expected_cfg"]
        exec_man = dict(exp["execution_manifest"])
        ckpt_fp_by_fam[t["family"]] = str(exec_man["checkpoint_fingerprint"])
        (od / "config_manifest.json").write_text(json.dumps({
            "config_hash": exp["config_hash"],
            "config_payload": exp["config_payload"],
            "execution_manifest": exec_man,
            "expected_ids": t["expected_ids"],
        }), encoding="utf-8")
        (od / "run_meta.json").write_text(json.dumps({
            "config_hash": exp["config_hash"],
            "execution_manifest": exec_man,
            "split": t["split"],
            "precision": exp["config_payload"]["precision"],
            "seed": int(t["seed"]),
            "k": int(t["k_draws"]),
        }), encoding="utf-8")
        if exp.get("pcd_enable"):
            ph_ok = {
                "n_rows": 100, "floor_active": 10, "delay_eligible": 20, "delay_active": 10, "event_C_active": 10,
                "sum_w": 1.0, "sum_d": 0.5, "sum_kl_floor": 0.1, "sum_kl_delay": 0.2, "sum_kl_vs_p0": 0.3,
                "sum_kl_vs_cp": 0.3, "sum_exp_rbar_Q": 0.05, "sum_exp_D_P0": 0.08, "sum_exp_D_P": 0.08, "sum_exp_D_Q": 0.04,
            }
            (od / "stage2_telemetry.json").write_text(json.dumps({
                "telemetry_type": "pcd",
                "pcd_version": PCD_VERSION,
                "pcd_config_hash": exp["pcd_config_hash"],
                "pcd_nonfinite_steps": 0,
                "n_trajectories": len(preds) * int(t["k_draws"]),
                "row_step_count": len(preds) * int(t["k_draws"]) * int(t["steps"]),
                "p_E_delay_trajectory": 0.4,
                "p_E_floor_trajectory": 0.2,
                "p_E_event_C_trajectory": 0.1,
                "mean_d": 0.05,
                "mean_w": 0.12,
                "sum_d_per_trajectory": 0.5,
                "sum_kl_delay_per_trajectory": 0.1,
                "sum_kl_floor_per_trajectory": 0.05,
                "phase_stats": {ph: dict(ph_ok) for ph in ("early", "mid", "late")},
            }), encoding="utf-8")
            im_dir = od / "item_metrics"
            im_dir.mkdir(parents=True, exist_ok=True)
            k_int = int(t["k_draws"])
            s_int = int(t["steps"])
            s_arr = np.repeat(np.arange(s_int, dtype=np.int16), k_int)
            d_arr = np.tile(np.arange(k_int, dtype=np.int16), s_int)
            z_wd = np.zeros_like(s_arr, dtype=np.float32)
            for p in preds:
                np.savez(im_dir / f"{p['id']}_pcd_trace.npz", step_idx=s_arr, draw_idx=d_arr, w=z_wd, d=z_wd)
        elif exp.get("require_s2_sidecar") or arm in ("a2_cp15_risk18", "b1_pl15", "b2_m3_rac318", "rcd05", "tlc10", "q_ctrl_pcd"):
            (od / "stage2_telemetry.json").write_text(json.dumps({"telemetry_type": "ok", "n_steps": 100}), encoding="utf-8")

    # Empty F0 + missing V_probe/F2 stays INCOMPLETE
    f0_dir = tmp_path / "f0_replay"
    f0_dir.mkdir(parents=True, exist_ok=True)
    (f0_dir / "q_ctrl_pcd_calibration.json").write_text(json.dumps({"per_cell": {}}), encoding="utf-8")
    partial = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True)
    assert partial["status"] == "INCOMPLETE" and partial["mechanism_complete"] is False

    # Populate valid F0 (all 30 source IDs + residuals), V_probe (exact score_pcd_v_probe summary), and F2 (30-prompt, k=8, s303)
    pcd_hash = PCDConfig().config_hash()
    cov_id_list = [str(it["id"]) for it in cov_items]
    inf_id_list = [str(it["id"]) for it in inf_items]
    cal_cells = {}
    vp_sum = {}
    vp_dir = tmp_path / "v_probe"
    vp_dir.mkdir(parents=True, exist_ok=True)
    for fam in ("dream", "llada"):
        ckpt_fp_exp = ckpt_fp_by_fam[fam]
        for ds, ds_ids_all in (("coverageqa", cov_id_list), ("infinity_chat100", inf_id_list)):
            k = f"{fam}_{ds}"
            cal_cells[k] = {
                "model": fam, "dataset": ds, "split": "pilot",
                "tau_prime": 0.15, "lam_prime": 18.0, "n_states": 50,
                "target_kl": 0.15, "achieved_kl": 0.1501,
                "target_rbar": 0.05, "achieved_rbar": 0.0500,
                "matching_pass": True, "pcd_config_hash": pcd_hash,
                "precision": "bf16", "seed": 101,
                "checkpoint_fingerprint": ckpt_fp_exp, "is_smoke": False,
                "source_prompt_ids": ds_ids_all,
            }
            (f0_dir / f"{k}_probe_pool.json").write_text(json.dumps({"early:low": [{"prompt_id": ds_ids_all[0]}]}), encoding="utf-8")
            vp_recs = [
                {
                    "prompt_id": ds_ids_all[idx_r % 2], "ref_policy": "det", "step_idx": idx_r,
                    "phase": "early", "w": 0.01 + 0.05 * idx_r, "w_shuffled": 0.01,
                    "ler": 0.2, "c_ab": 0.2, "gini_L": 0.1, "r_volatility": 0.01,
                    "v_tilde_ab": 0.02 + 0.08 * idx_r, "l_hat": 0.01,
                    "a3_ratio": 0.015, "a3_full_ratio": 0.015, "delta": 0.02,
                }
                for idx_r in range(10)
            ]
            raw_vp_obj = {"pcd_version": PCD_VERSION, "pcd_config_hash": pcd_hash, "n_states": 10, "records": vp_recs}
            vp_sum[k] = score_pcd_v_probe(raw_vp_obj, seed=42)
            (vp_dir / f"{k}_v_probe.json").write_text(
                json.dumps({
                    "model": fam, "dataset": ds, "split": "pilot", "precision": "bf16", "seed": 303,
                    "checkpoint_fingerprint": ckpt_fp_exp,
                    "pcd_config_hash": pcd_hash,
                    "score": vp_sum[k],
                    "raw": raw_vp_obj,
                }),
                encoding="utf-8",
            )
    (f0_dir / "q_ctrl_pcd_calibration.json").write_text(
        json.dumps({"pcd_version": PCD_VERSION, "pcd_config_hash": pcd_hash, "is_smoke": False, "per_cell": cal_cells}), encoding="utf-8"
    )
    (vp_dir / "v_probe_summary.json").write_text(json.dumps(vp_sum), encoding="utf-8")

    f2_dir = tmp_path / "f2_forks"
    f2_dir.mkdir(parents=True, exist_ok=True)
    multi_cov = [it for it in cov_items if len(it["answers"]) >= 2]
    inelig_cov = [{"prompt_id": str(it["id"]), "skip_trace": []} for it in cov_items if len(it["answers"]) < 2]
    for fam in ("dream", "llada"):
        ckpt_fp_exp = ckpt_fp_by_fam[fam]
        for fmode in ("candidate_vs_risk_only", "policy", "forced_cf", "floor_only"):
            forks = []
            for it in multi_cov:
                a0 = it["answers"][0][0]
                a1 = it["answers"][1][0]
                pid = str(it["id"])
                for d_idx in range(8):
                    pred_a = a1 if d_idx % 2 == 1 else a0
                    forks.append({
                        "prompt_id": pid, "draw": d_idx, "step": 2, "fork_step": 2,
                        "lead_L": 0, "right_R": 1, "w": 0.2, "d": 0.05, "companion_dist": 2,
                        "arm_a": {"slots": [0, 2], "lead_slot": 0, "gen_ids": [10, 11], "text": pred_a, "raw_text": pred_a},
                        "arm_b": {"slots": [0, 1], "lead_slot": 0, "gen_ids": [10, 12], "text": a0, "raw_text": a0},
                        "reference": {"slots": [0, 1], "lead_slot": 0, "gen_ids": [10, 12], "text": a0, "raw_text": a0},
                        "neg_ctrl_slots": [0, 1], "neg_ctrl_lead_slot": 0, "neg_ctrl_gen_ids": [10, 12],
                        "neg_ctrl_raw_text": a0, "neg_ctrl_text": a0, "neg_ctrl_exact": True,
                    })
            fobj = {
                "protocol": f"pcd_f2_{fmode}", "model": fam, "dataset": "coverageqa",
                "fork_mode": fmode, "seed": 303, "k_draws": 8,
                "pcd_version": PCD_VERSION, "pcd_config_hash": pcd_hash,
                "precision": "bf16", "checkpoint_fingerprint": ckpt_fp_exp, "is_smoke": False,
                "split": "pilot", "n_prompts_total": len(cov_items),
                "n_eligible_prompts": len(multi_cov), "ineligible_prompts": inelig_cov,
                "negative_control": {"n_pairs": len(forks), "has_pairs": True, "all_exact_match": True},
                "forks": forks,
            }
            (f2_dir / f"{fam}_covqa_pcd_{fmode}_s303_forks.json").write_text(json.dumps(fobj), encoding="utf-8")

    # require_ablations=True flags INCOMPLETE until ablations exist
    need_abl = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True, require_ablations=True)
    assert need_abl["status"] == "INCOMPLETE" and need_abl["ablation_complete"] is False

    # Mock embedder completes cleanly AND isolates production verdicts (P0-04)
    comp_mock = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=False)
    assert comp_mock["status"] == "COMPLETE", f"missing_cells={comp_mock['missing_cells']} missing_mechanism={comp_mock['missing_mechanism']}"
    assert comp_mock["production_verdict_allowed"] is False
    assert comp_mock["family_b"]["strong_b_claim_pass"] is False
    assert comp_mock["family_b"]["diagnostic_strong_b_claim_pass"] is True
    for fam in ("dream", "llada"):
        assert comp_mock["family_a"]["by_model"][fam]["inf_p_svp_vs_m3_raw"] < 0.001
        assert comp_mock["family_a"]["by_model"][fam]["svp_vs_m3_p_holm"] < 0.002
    for row in comp_mock["family_b_holm"]:
        assert row["p_raw"] < 0.001 and row["p_holm"] < 0.01

    md = render_pcd_markdown_report(comp_mock)
    assert "| dream | `pcd` |" in md and "| dream | `pcd` | — |" not in md
    assert "calib_q90=0.0150" in md  # P2-01 fixed field lookup

    # P0-01: Test real _load_bge_embedder_offline_first (encode, mdl) tuple unpacking -> production_verdict_allowed=True
    from scripts import analyze_pcd as analyze_pcd_mod
    def _fake_bge_loader(_root: Path, device: str = "cpu"):
        def _enc(texts: list[str]) -> np.ndarray:
            arr = np.zeros((len(texts), 16), dtype=np.float32)
            for idx_t, txt in enumerate(texts):
                h_i = sum((k + 1) * ord(ch) for k, ch in enumerate(txt)) % 16
                arr[idx_t, h_i] = 1.0
            return arr
        return _enc, _DummyDiffusionModel()

    monkeypatch.setattr(analyze_pcd_mod, "_load_bge_embedder_offline_first", _fake_bge_loader)
    comp_real = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=False, allow_incomplete=False)
    assert comp_real["embedder_mode"] == "bge_m3"
    assert comp_real["production_verdict_allowed"] is True
    assert comp_real["family_b"]["strong_b_claim_pass"] is True
    assert comp_real["table_c"]["c_point_all_pass"] is True

    # P0-04: Corrupted F2 (k_draws=2, checkpoint mismatch, precision nf4), F0 seed=999, V-probe score tamper
    f2_p = f2_dir / "dream_covqa_pcd_candidate_vs_risk_only_s303_forks.json"
    orig_f2_text = f2_p.read_text(encoding="utf-8")
    for field_k, bad_val in (("k_draws", 2), ("checkpoint_fingerprint", "wrong_ckpt"), ("precision", "nf4")):
        bad_f2 = json.loads(orig_f2_text)
        bad_f2[field_k] = bad_val
        f2_p.write_text(json.dumps(bad_f2), encoding="utf-8")
        bad_res = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=False, allow_incomplete=True)
        assert bad_res["status"] == "INCOMPLETE" and bad_res["family_b"]["strong_b_claim_pass"] is False, f"Failed guard for {field_k}"
    f2_p.write_text(orig_f2_text, encoding="utf-8")

    cal_p = f0_dir / "q_ctrl_pcd_calibration.json"
    orig_cal_text = cal_p.read_text(encoding="utf-8")
    bad_cal = json.loads(orig_cal_text)
    bad_cal["per_cell"]["dream_coverageqa"]["seed"] = 999
    cal_p.write_text(json.dumps(bad_cal), encoding="utf-8")
    bad_cal_res = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=False, allow_incomplete=True)
    assert bad_cal_res["status"] == "INCOMPLETE" and bad_cal_res["family_b"]["strong_b_claim_pass"] is False
    cal_p.write_text(orig_cal_text, encoding="utf-8")

    vp_p = vp_dir / "dream_coverageqa_v_probe.json"
    orig_vp_text = vp_p.read_text(encoding="utf-8")
    bad_vp = json.loads(orig_vp_text)
    bad_vp["score"]["n_states"] = 999
    vp_p.write_text(json.dumps(bad_vp), encoding="utf-8")
    bad_vp_res = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=False, allow_incomplete=True)
    assert bad_vp_res["status"] == "INCOMPLETE" and bad_vp_res["family_b"]["strong_b_claim_pass"] is False

    # R5-P0-01: Tampering raw a3_ratio=0.125 while keeping saved score/summary MUST fail recompute check
    bad_vp_raw = json.loads(orig_vp_text)
    for rr in bad_vp_raw["raw"]["records"]:
        rr["a3_ratio"] = 0.125
    vp_p.write_text(json.dumps(bad_vp_raw), encoding="utf-8")
    bad_recomp_res = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=False, allow_incomplete=True)
    assert bad_recomp_res["status"] == "INCOMPLETE" and bad_recomp_res["family_b"]["strong_b_claim_pass"] is False
    assert any("recomputed_score_mismatch" in x for x in bad_recomp_res["missing_mechanism"])
    vp_p.write_text(orig_vp_text, encoding="utf-8")

    # P0-05: Dropping last 2 draws of dream/llada pcd covqa -> Recall beats baselines (+), A3 NI fails (-0.25) -> C must FAIL!
    # Also test P1-07: truncated cell on allow_incomplete=True doesn't crash!
    for t in tasks_main:
        if t["dataset"] == "coverageqa" and t["arm"] == "pcd":
            od = Path(t["out_dir"])
            lines = []
            for it in cov_items:
                ans = it["answers"]
                a0 = ans[0][0]
                a1 = ans[1][0] if len(ans) >= 2 and ans[1] else a0
                draws = [a0, a1] * 3 + ["__WRONG__", "__WRONG__"]
                lines.append(json.dumps({
                    "id": str(it["id"]), "dataset": "coverageqa", "predictions": draws,
                    "nfe_chunks": [int(t["steps"])],
                }))
            (od / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    a3_fail_res = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=False, allow_incomplete=False)
    assert a3_fail_res["table_c"]["c2_a3_accuracy_all_pass"] is False
    assert a3_fail_res["table_c"]["c_point_all_pass"] is False
    assert a3_fail_res["table_c"]["c_18test_holm_all_pass"] is False
    assert a3_fail_res["non_regression_alerts"]  # -0.25 acc drop flagged!

    # Truncated cell with allow_incomplete=True skips gracefully instead of raising KeyError (P1-07)
    first_cov_det = next(t for t in tasks_main if t["dataset"] == "coverageqa" and t["arm"] == "b0_det")
    (Path(first_cov_det["out_dir"]) / "predictions.jsonl").write_text(
        json.dumps({"id": str(cov_items[0]["id"]), "dataset": "coverageqa", "predictions": ["yes"] * 8}) + "\n",
        encoding="utf-8",
    )
    trunc_res = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True)
    assert trunc_res["status"] == "INCOMPLETE"

    # Cross-dataset ID injected into covqa f0 probe_pool triggers zero-leakage failure (P0-04)
    cov_id0, inf_id0 = cov_id_list[0], inf_id_list[0]
    (f0_dir / "dream_coverageqa_probe_pool.json").write_text(json.dumps({"early:low": [{"prompt_id": inf_id0}]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Zero-leakage audit FAILED"):
        analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True)

    # Sealed prompt ID injected triggers zero-leakage failure
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    sealed_id = str(manifest["splits"]["coverageqa"]["test_unseen"][0])
    (f0_dir / "dream_coverageqa_probe_pool.json").write_text(json.dumps({"early:low": [{"prompt_id": sealed_id}]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Zero-leakage audit FAILED"):
        analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True)


def test_p0_reuse_orphan_prefix_fingerprint_and_p103_event_law(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover P0-02 (reuse/archive), P0-03 (orphan/cross-arm prefix), P0-06 (0-pair F2), P1-03 (event P), P1-08 (fingerprint)."""
    # 1. P1-08: 8-byte mid-file edit at 3 MiB in equal-size 6 MiB weight shard changes full-SHA256 fingerprint
    ckpt_dir = tmp_path / "local_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text('{"model_type": "llada"}', encoding="utf-8")
    shard = ckpt_dir / "model.safetensors"
    buf = bytearray(b"A" * (6 * 1024 * 1024))
    shard.write_bytes(buf)
    fp1 = compute_checkpoint_fingerprint(str(ckpt_dir))
    mid_off = 3 * 1024 * 1024
    buf[mid_off : mid_off + 8] = b"MID_DIFF"
    shard.write_bytes(buf)
    st_sh = shard.stat()
    os.utime(shard, ns=(st_sh.st_atime_ns, st_sh.st_mtime_ns + 1000))
    fp2 = compute_checkpoint_fingerprint(str(ckpt_dir))
    assert fp1 != fp2

    # 2. P0-02: reuse rejects empty predictions.jsonl AND rejects self-overlap without deleting src
    task = build_pcd_tasks(
        root=ROOT, out_root=tmp_path / "out_a", stage="dev_controls_base",
        models=("dream",), datasets=("coverageqa",), arms=("b0_det",), seeds=(101,),
        k_draws=2, max_items=1, require_qctrl_calib=False,
    )[0]
    dst = Path(task["out_dir"])
    src_empty = tmp_path / "reuse_a" / "rollout" / dst.name
    src_empty.mkdir(parents=True, exist_ok=True)
    exp = task["expected_cfg"]
    (src_empty / "config_manifest.json").write_text(json.dumps({
        "config_hash": exp["config_hash"], "execution_manifest": {"execution_hash": exp["execution_hash"]},
    }), encoding="utf-8")
    (src_empty / "run_meta.json").write_text(json.dumps({
        "config_hash": exp["config_hash"], "execution_manifest": {"execution_hash": exp["execution_hash"]},
        "precision": exp["config_payload"]["precision"], "k": 2,
    }), encoding="utf-8")
    (src_empty / "predictions.jsonl").write_text("", encoding="utf-8")
    assert _try_reuse_baseline_cell(task, tmp_path / "reuse_a") is False
    # Self-reuse does not delete existing files
    assert _try_reuse_baseline_cell({**task, "out_dir": str(src_empty)}, tmp_path / "reuse_a") is False
    assert (src_empty / "run_meta.json").exists()

    # P0-02 + P1-07: corrupt existing dir is archived OUTSIDE results_root so audit_rcd_v2_zero_leakage stays clean
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "predictions.jsonl").write_text("CORRUPT_LINE\n", encoding="utf-8")
    (dst / "config_manifest.json").write_text("{}", encoding="utf-8")
    (dst / "run_meta.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("subproc fail")))
    with pytest.raises(RuntimeError, match="subproc fail"):
        execute_pcd_tasks([task], root=ROOT)
    archived = list((tmp_path / ".out_a_archived_corrupt").glob(f"{dst.name}.archived_*"))
    assert len(archived) == 1 and (archived[0] / "predictions.jsonl").exists()
    assert audit_rcd_v2_zero_leakage(ROOT, tmp_path / "out_a")["clean_zero_leakage"] is True

    # 3. P0-03: orphan predictions.jsonl without config_manifest raises ValueError; cross-arm prefix merge raises ValueError
    monkeypatch.setattr(run_benchmark_mod, "load_model_and_tokenizer", lambda *a, **kw: (_DummyDiffusionModel(), _DummyTokenizer()))
    monkeypatch.setattr(run_benchmark_mod, "unload_model", lambda m: None)
    orphan_dir = tmp_path / "orphan"
    orphan_dir.mkdir()
    (orphan_dir / "predictions.jsonl").write_text('{"id": "covqa_000", "dataset": "coverageqa", "predictions": ["a","b"]}\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "scripts/run_benchmark.py", "--model", "m", "--arch", "llada", "--alg", "strict_tpp",
        "--pcd-enable", "--datasets", "coverageqa", "--split", "pilot", "--k", "2", "--max-items", "1",
        "--steps", "4", "--out-dir", str(orphan_dir),
    ])
    with pytest.raises(ValueError, match="orphan.*predictions"):
        run_benchmark_mod.main()

    pref_dir = tmp_path / "prefix_risk"
    pref_dir.mkdir()
    (pref_dir / "predictions.jsonl").write_text('{"id": "covqa_000", "dataset": "coverageqa", "predictions": ["a","b","c","d"]}\n', encoding="utf-8")
    (pref_dir / "config_manifest.json").write_text(json.dumps({
        "config_hash": "wrong", "config_payload": {"pcd_enable": False, "k": 4},
        "execution_manifest": {"execution_hash": "wrong"},
    }), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "scripts/run_benchmark.py", "--model", "m", "--arch", "llada", "--alg", "strict_tpp",
        "--pcd-enable", "--datasets", "coverageqa", "--split", "pilot", "--k", "8", "--max-items", "1",
        "--steps", "4", "--start-chunk", "1", "--merge-prefix-dir", str(pref_dir),
        "--out-dir", str(tmp_path / "merged_out"),
    ])
    with pytest.raises(ValueError, match="Prefix config_payload mismatch"):
        run_benchmark_mod.main()

    # 4. P1-03: _merge_stage2_telemetry retains p_E_event_C_trajectory + offline replay p_ref samples under P (~1/6)
    merged_s2 = _merge_stage2_telemetry([{
        "telemetry_type": "pcd", "pcd_config_hash": "h", "n_trajectories": 2, "row_step_count": 4,
        "p_E_event_C_trajectory": 0.5, "phase_stats": {"early": {"n_rows": 4, "event_C_active": 1, "sum_exp_rbar_Q": 0.55}},
    }])
    assert merged_s2["p_E_event_C_trajectory"] == 0.5
    assert merged_s2["phase_stats"]["early"]["event_C_active"] == 1
    assert merged_s2["phase_stats"]["early"]["sum_exp_rbar_Q"] == 0.55

    # Synthetic 4-tie / 2-step P-law event check: under P, P(C) = 1/6 (vs Q's ~0.0777)
    tok = _DummyTokenizer()
    tbl = build_binary_role_table(16, stop_token_ids=[0, 1], mask_token_id=2)
    class _FourTie2StepModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(mask_token_id=2, vocab_size=16)
        def forward(self, input_ids: torch.Tensor, **kw: Any) -> Any:
            lg = torch.full((input_ids.shape[0], input_ids.shape[1], 16), -9.0, dtype=torch.float32)
            lg[:, :, 10] = 0.0
            lg[:, :, 11] = 0.0
            return SimpleNamespace(logits=lg)

    rep_p = offline_pcd_replay_cache(
        model=_FourTie2StepModel(), tokenizer=tok,
        prompts=[f"q{i}" for i in range(96)], prompt_ids=[f"p{i}" for i in range(96)],
        arch="llada", role_table=tbl, max_new_tokens=4, steps=2, seed=101,
        config=PCDConfig(history_len=4, min_history=2, eta=0.0, beta=4.0, signal_mode="const", const_signal_value=0.25),
        ref_policies=("p_ref",),
    )
    assert abs(rep_p["summary"]["p_E_event_C"] - (1.0 / 6.0)) < 0.08

    # 5. P0-06: _run_f2_stage preserves 0-pair F2 output without raising negative-control error
    from src import model_loader as model_loader_mod
    monkeypatch.setattr(model_loader_mod, "load_model_and_tokenizer", lambda *a, **kw: (_DummyDiffusionModel(), _DummyTokenizer()))
    monkeypatch.setattr(model_loader_mod, "unload_model", lambda m: None)
    f2_out_root = tmp_path / "f2_zero_run"
    f2_zero_res = _run_f2_stage(
        root=ROOT, out_root=f2_out_root, models=("llada",), seed=303, k_draws=2, max_items=2,
        protocol_path=None, models_dir=tmp_path, fork_modes=("policy",), precision="nf4",
    )
    assert f2_zero_res["llada_policy"]["negative_control"]["has_pairs"] is False
    assert (f2_out_root / "f2_forks" / "llada_covqa_pcd_policy_s303_forks.json").exists()


def test_r3_p003_empty_manifest_and_validator_strictness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify R3 P0-03 & P1-07 strict manifest/telemetry/trace/sidecar validation."""
    monkeypatch.setattr(run_benchmark_mod, "load_model_and_tokenizer", lambda *a, **kw: (_DummyDiffusionModel(), _DummyTokenizer()))
    monkeypatch.setattr(run_benchmark_mod, "unload_model", lambda m: None)

    empty_man_dir = tmp_path / "empty_man"
    empty_man_dir.mkdir()
    (empty_man_dir / "config_manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "scripts/run_benchmark.py", "--model", "m", "--arch", "llada", "--alg", "strict_tpp",
        "--pcd-enable", "--datasets", "coverageqa", "--split", "pilot", "--k", "2", "--max-items", "1",
        "--steps", "4", "--out-dir", str(empty_man_dir),
    ])
    with pytest.raises(ValueError, match="empty manifest"):
        run_benchmark_mod.main()

    # Check inspect_pcd_task_state rejects stale pcd_version="0.1", missing trace, bad nfe_chunks, NaN phase_stats, and missing baseline sidecar
    task = build_pcd_tasks(
        root=ROOT, out_root=tmp_path / "vcheck", stage="dev_2x2",
        models=("llada",), datasets=("coverageqa",), arms=("pcd",), seeds=(101,),
        k_draws=2, max_items=1, require_qctrl_calib=False,
    )[0]
    od = Path(task["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    exp = task["expected_cfg"]
    rid = task["expected_ids"][0]
    (od / "config_manifest.json").write_text(json.dumps({
        "config_hash": exp["config_hash"],
        "config_payload": exp["config_payload"],
        "execution_manifest": dict(exp["execution_manifest"]),
        "expected_ids": task["expected_ids"],
    }), encoding="utf-8")
    (od / "run_meta.json").write_text(json.dumps({
        "config_hash": exp["config_hash"],
        "execution_manifest": dict(exp["execution_manifest"]),
        "precision": exp["config_payload"]["precision"],
        "seed": int(task["seed"]),
        "k": 2,
    }), encoding="utf-8")
    (od / "predictions.jsonl").write_text(json.dumps({
        "id": rid, "dataset": "coverageqa", "predictions": ["a", "b"], "nfe_chunks": [int(task["steps"])],
    }) + "\n", encoding="utf-8")
    ph_zero = {
        "sum_w": 0.0, "sum_d": 0.0, "sum_kl_floor": 0.0, "sum_kl_delay": 0.0, "sum_kl_vs_p0": 0.0,
        "sum_kl_vs_cp": 0.0, "sum_exp_rbar_Q": 0.0, "sum_exp_D_P0": 0.0, "sum_exp_D_P": 0.0, "sum_exp_D_Q": 0.0,
    }
    valid_s2 = {
        "telemetry_type": "pcd", "pcd_version": PCD_VERSION, "pcd_config_hash": exp["pcd_config_hash"],
        "n_trajectories": 2, "row_step_count": 2 * int(task["steps"]), "pcd_nonfinite_steps": 0,
        "p_E_delay_trajectory": 0.0, "p_E_floor_trajectory": 0.0, "p_E_event_C_trajectory": 0.0,
        "mean_d": 0.0, "mean_w": 0.0, "sum_d_per_trajectory": 0.0,
        "sum_kl_delay_per_trajectory": 0.0, "sum_kl_floor_per_trajectory": 0.0,
        "phase_stats": {ph: dict(ph_zero) for ph in ("early", "mid", "late")},
    }
    (od / "stage2_telemetry.json").write_text(json.dumps(valid_s2), encoding="utf-8")
    assert inspect_pcd_task_state(task)["reason"] == f"missing_trace_{rid}"

    (od / "item_metrics").mkdir(parents=True, exist_ok=True)
    # 0-byte trace, missing w/d, step=0 only, out-of-range step=999, partial draws ALL fail; full (step, draw) passes
    tr_p = od / "item_metrics" / f"{rid}_pcd_trace.npz"
    tr_p.write_bytes(b"")
    assert inspect_pcd_task_state(task)["reason"] == f"empty_trace_file_{rid}"
    np.savez(tr_p, step_idx=np.zeros((2,), dtype=np.int16), draw_idx=np.arange(2, dtype=np.int16))
    assert inspect_pcd_task_state(task)["reason"] == f"missing_trace_key_w_{rid}"
    np.savez(
        tr_p,
        step_idx=np.zeros((2,), dtype=np.int16),
        draw_idx=np.arange(2, dtype=np.int16),
        w=np.zeros((2,), dtype=np.float32),
        d=np.zeros((2,), dtype=np.float32),
    )
    assert inspect_pcd_task_state(task)["reason"] == f"incomplete_or_duplicate_trace_steps_{rid}"
    n_st_t = int(task["steps"])
    s_arr_t = np.repeat(np.arange(n_st_t, dtype=np.int16), 2)
    d_arr_t = np.tile(np.arange(2, dtype=np.int16), n_st_t)
    bad_s_t = np.full_like(s_arr_t, 999)
    np.savez(tr_p, step_idx=bad_s_t, draw_idx=d_arr_t, w=np.zeros_like(s_arr_t, dtype=np.float32), d=np.zeros_like(s_arr_t, dtype=np.float32))
    assert inspect_pcd_task_state(task)["reason"] == f"out_of_range_trace_step_{rid}"
    np.savez(tr_p, step_idx=s_arr_t, draw_idx=d_arr_t, w=np.zeros_like(s_arr_t, dtype=np.float32), d=np.zeros_like(s_arr_t, dtype=np.float32))
    assert inspect_pcd_task_state(task)["complete"] is True

    # R4 P0-03: tampering checkpoint_fingerprint while keeping execution_hash unchanged MUST be rejected
    orig_meta_text = (od / "run_meta.json").read_text(encoding="utf-8")
    tamper_meta = json.loads(orig_meta_text)
    tamper_meta["execution_manifest"]["checkpoint_fingerprint"] = "tampered_fp"
    (od / "run_meta.json").write_text(json.dumps(tamper_meta), encoding="utf-8")
    assert inspect_pcd_task_state(task)["reason"] == "meta_execution_hash_self_mismatch"
    (od / "run_meta.json").write_text(orig_meta_text, encoding="utf-8")

    # R4 P0-03: config_payload.pcd_version="0.1" + deleted run_meta.json must fail in run_benchmark.py:main
    orig_man_text = (od / "config_manifest.json").read_text(encoding="utf-8")
    tamper_man = json.loads(orig_man_text)
    tamper_man["config_payload"]["pcd_version"] = "0.1"
    (od / "config_manifest.json").write_text(json.dumps(tamper_man), encoding="utf-8")
    (od / "run_meta.json").unlink()
    monkeypatch.setattr(sys, "argv", ["scripts/run_benchmark.py", *task["cmd"][3:]])
    with pytest.raises(ValueError, match="tampered_or_missing"):
        run_benchmark_mod.main()
    (od / "config_manifest.json").write_text(orig_man_text, encoding="utf-8")
    (od / "run_meta.json").write_text(orig_meta_text, encoding="utf-8")

    stale_s2 = dict(valid_s2, pcd_version="0.1")
    (od / "stage2_telemetry.json").write_text(json.dumps(stale_s2), encoding="utf-8")
    assert inspect_pcd_task_state(task)["reason"] == "pcd_version_mismatch"

    low_cnt_s2 = dict(valid_s2, row_step_count=2)
    (od / "stage2_telemetry.json").write_text(json.dumps(low_cnt_s2), encoding="utf-8")
    assert inspect_pcd_task_state(task)["reason"] == "pcd_telemetry_count_mismatch"

    (od / "stage2_telemetry.json").write_text(json.dumps(valid_s2), encoding="utf-8")
    (od / "predictions.jsonl").write_text(json.dumps({
        "id": rid, "dataset": "coverageqa", "predictions": ["a", "b"], "nfe_chunks": [1],
    }) + "\n", encoding="utf-8")
    assert inspect_pcd_task_state(task)["reason"] == "nfe_chunks_mismatch"

    base_task = build_pcd_tasks(
        root=ROOT, out_root=tmp_path / "bcheck", stage="dev_controls_base",
        models=("llada",), datasets=("coverageqa",), arms=("b2_m3_rac318",), seeds=(101,),
        k_draws=2, max_items=1, require_qctrl_calib=False,
    )[0]
    bod = Path(base_task["out_dir"])
    bod.mkdir(parents=True, exist_ok=True)
    bexp = base_task["expected_cfg"]
    brid = base_task["expected_ids"][0]
    (bod / "config_manifest.json").write_text(json.dumps({
        "config_hash": bexp["config_hash"], "config_payload": bexp["config_payload"],
        "execution_manifest": dict(bexp["execution_manifest"]), "expected_ids": base_task["expected_ids"],
    }), encoding="utf-8")
    (bod / "run_meta.json").write_text(json.dumps({
        "config_hash": bexp["config_hash"], "execution_manifest": dict(bexp["execution_manifest"]),
        "precision": bexp["config_payload"]["precision"], "seed": int(base_task["seed"]), "k": 2,
    }), encoding="utf-8")
    (bod / "predictions.jsonl").write_text(json.dumps({
        "id": brid, "dataset": "coverageqa", "predictions": ["a", "b"], "nfe_chunks": [int(base_task["steps"])],
    }) + "\n", encoding="utf-8")
    assert inspect_pcd_task_state(base_task)["reason"] == "missing_stage2_telemetry"
    (bod / "stage2_telemetry.json").write_text("{}", encoding="utf-8")
    assert inspect_pcd_task_state(base_task)["reason"] == "invalid_baseline_sidecar"


def test_r3_p102_wide_simplex_1024_pairs_and_p105_imbalanced_cluster_bootstrap() -> None:
    """Verify R3 P1-02 exact wide_simplex F2 coupling across 1024 draws & P1-05 state-weighted cluster CI."""
    # 1. P1-02: 1024-pair F2 fork test under solver_mode="wide_simplex"
    tok = _DummyTokenizer()
    tbl = build_binary_role_table(16, stop_token_ids=[0, 1], mask_token_id=2)

    class _WideSimplexToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(mask_token_id=2, vocab_size=16)

        def forward(self, input_ids: torch.Tensor, **kw: Any) -> Any:
            bsz, seqlen = input_ids.shape
            lg = torch.full((bsz, seqlen, 16), -30.0, dtype=torch.float32)
            p_len = 4
            # Slot logits over positions 0..3: C={0,1} has lower STOP risk than F={0,2}, triggering wide_simplex
            pos_logits = [
                {10: math.log(0.60), 11: math.log(0.40)},
                {10: math.log(0.58), 11: math.log(0.42)},
                {0: math.log(0.25), 10: math.log(0.45), 11: math.log(0.30)},
                {10: math.log(0.50), 11: math.log(0.50)},
            ]
            for j, spec in enumerate(pos_logits):
                if p_len + j < seqlen:
                    for tid, val in spec.items():
                        lg[:, p_len + j, tid] = float(val)
            return SimpleNamespace(logits=lg)

    mdl = _WideSimplexToyModel()
    cfg_ws = PCDConfig(
        eta=0.0, beta=4.0, floor_start_step=0, min_history=1,
        signal_mode="const", const_signal_value=0.25, solver_mode="wide_simplex",
    )
    with torch.no_grad():
        st_lg = mdl(torch.full((1, 8), 2, dtype=torch.long)).logits[:, 4:, :]
        sp_step0 = torch.softmax(st_lg, dim=-1)
        mp_step0 = sp_step0.max(dim=-1).values
        probe0 = select_pcd_positions_batch(
            max_prob=mp_step0, sample_probs=sp_step0,
            gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
            gen_mask=torch.ones((1, 4), dtype=torch.bool),
            role_table=tbl, k_per_row=2, step_idx=0, total_steps=2,
            config=cfg_ws, return_distributions=True,
        )
    sol0 = probe0["row_details"][0]["sol"]
    exp_u = {"C": float(sol0["prob_C"]), "F": float(sol0["prob_F"]), "Ac": float(sol0["prob_Ac"])}
    exp_p = {
        "C": float(sol0["p_0"] * sol0["rho"]),
        "F": float(sol0["p_0"] * (1.0 - sol0["rho"])),
        "Ac": float(1.0 - sol0["p_0"]),
    }

    cfg_ws_fl = PCDConfig(
        eta=0.8, beta=4.0, floor_start_step=0, min_history=1,
        signal_mode="const", const_signal_value=0.25, solver_mode="wide_simplex",
    )
    with torch.no_grad():
        probe0_fl = select_pcd_positions_batch(
            max_prob=mp_step0, sample_probs=sp_step0,
            gen_tokens=torch.full((1, 4), 2, dtype=torch.long),
            gen_mask=torch.ones((1, 4), dtype=torch.bool),
            role_table=tbl, k_per_row=2, step_idx=0, total_steps=2,
            config=cfg_ws_fl, return_distributions=True,
        )
    sol_fl = probe0_fl["row_details"][0]["sol"]
    exp_p0_fl = {"C": float(sol_fl["p_0"] * sol_fl["rho"]), "F": float(sol_fl["p_0"] * (1.0 - sol_fl["rho"])), "Ac": float(1.0 - sol_fl["p_0"])}
    exp_p_fl = {"C": float(sol_fl["p"] * sol_fl["rho"]), "F": float(sol_fl["p"] * (1.0 - sol_fl["rho"])), "Ac": float(1.0 - sol_fl["p"])}

    for fm_ws, cfg_fm, exp_b_grp, exp_a_grp in (
        ("candidate_vs_risk_only", cfg_ws, exp_p, exp_u),
        ("policy", cfg_ws, exp_p, exp_u),
        ("floor_only", cfg_ws_fl, exp_p0_fl, exp_p_fl),
        ("forced_cf", cfg_ws, {"C": 1.0, "F": 0.0, "Ac": 0.0}, {"C": 0.0, "F": 1.0, "Ac": 0.0}),
    ):
        n_draws_ws = 1024 if fm_ws == "candidate_vs_risk_only" else 256
        f2_ws = run_pcd_forks(
            model=mdl, tokenizer=tok, prompts=["wide_simplex_q"], prompt_ids=["ws_0"],
            arch="llada", role_table=tbl, fork_mode=fm_ws,
            max_new_tokens=4, steps=2, k_draws=n_draws_ws, seed=303, config=cfg_fm,
            temperature=1.0, rank_temperature=1.0,
        )
        assert f2_ws["negative_control"]["has_pairs"] is True
        assert f2_ws["negative_control"]["all_exact_match"] is True, f"wide_simplex {fm_ws} neg_ctrl failed"
        assert len(f2_ws["forks"]) == n_draws_ws
        assert all("substitute_conf" in r and "companion_role" in r for r in f2_ws["forks"])

        def _grp(slots: list[int], l_idx: int, r_idx: int) -> str:
            s_set = set(int(x) for x in slots)
            if l_idx in s_set and r_idx in s_set:
                return "C"
            if l_idx in s_set:
                return "F"
            return "Ac"

        cnt_a = {"C": 0, "F": 0, "Ac": 0}
        cnt_b = {"C": 0, "F": 0, "Ac": 0}
        for row in f2_ws["forks"]:
            assert row["neg_ctrl_exact"] is True
            l_i, r_i = int(row["lead_L"]), int(row["right_R"])
            cnt_a[_grp(row["arm_a"]["slots"], l_i, r_i)] += 1
            cnt_b[_grp(row["arm_b"]["slots"], l_i, r_i)] += 1
        tol_ws = 0.04 if n_draws_ws == 1024 else 0.07
        for gr in ("C", "F", "Ac"):
            assert abs(cnt_a[gr] / n_draws_ws - exp_a_grp[gr]) < tol_ws, f"{fm_ws} arm_a {gr} mismatch: {cnt_a[gr]/n_draws_ws:.4f} vs {exp_a_grp[gr]:.4f}"
            assert abs(cnt_b[gr] / n_draws_ws - exp_b_grp[gr]) < tol_ws, f"{fm_ws} arm_b {gr} mismatch: {cnt_b[gr]/n_draws_ws:.4f} vs {exp_b_grp[gr]:.4f}"

    # 2. P1-05: Imbalanced prompt state counts -> CI95 mean must match state-weighted estimand (> 0.5), NOT prompt mean (~0.2)
    recs_imb: list[dict[str, Any]] = []
    for h_idx in range(6):
        for _ in range(20):
            recs_imb.append({
                "prompt_id": f"hi_{h_idx:02d}", "phase": "mid", "w": 0.15, "w_shuffled": 0.01,
                "ler": 0.3, "c_ab": 0.2, "gini_L": 0.2, "r_volatility": 0.02,
                "v_tilde_ab": 0.25, "l_hat": 0.5, "a3_ratio": 0.5, "a3_full_ratio": 0.5, "delta": 0.02,
            })
    for l_idx in range(24):
        recs_imb.append({
            "prompt_id": f"lo_{l_idx:02d}", "phase": "early", "w": 0.02, "w_shuffled": 0.01,
            "ler": 0.1, "c_ab": 0.1, "gini_L": 0.1, "r_volatility": 0.01,
            "v_tilde_ab": 0.01, "l_hat": 0.01, "a3_ratio": 0.0, "a3_full_ratio": 0.0, "delta": 0.02,
        })
    sc_imb = score_pcd_v_probe({"records": recs_imb}, seed=7)
    a3_blk = sc_imb["a3_calibration"]
    ci_v = a3_blk["eval_violation_ci95_at_delta"]
    assert float(ci_v["mean"]) > 0.5
    assert abs(float(ci_v["mean"]) - float(a3_blk["eval_violation_rate_at_delta"])) < 1e-12
    lo_v, hi_v = float(ci_v["ci95"][0]), float(ci_v["ci95"][1])
    assert 0.0 <= lo_v <= float(ci_v["mean"]) <= hi_v <= 1.0


def test_r5_p004_provenance_qctrl_split_preflight_and_truncated_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify R4->R5 fixes: F0 smoke/precision guard, stale-hash diagnostic (P2-08), 29-item split lock, V-probe recompute, truncated JSONL, preflight VRAM."""
    from scripts import run_pcd_b200 as run_pcd_mod

    # 1. P0-04B + P2-08: smoke / wrong-precision F0 rejected on build_pcd_tasks(require_qctrl_calib=True),
    #    while analyze_pcd_dev(..., allow_incomplete=True) does NOT crash on stale calibration hash.
    f0_dir = tmp_path / "f0_replay"
    f0_dir.mkdir(parents=True, exist_ok=True)
    pcd_hash = PCDConfig().config_hash()
    cal_p = f0_dir / "q_ctrl_pcd_calibration.json"
    no_mdl_dir = tmp_path / "no_models"
    no_mdl_dir.mkdir(parents=True, exist_ok=True)
    base_cal_ent = {
        "model": "dream", "dataset": "coverageqa", "split": "pilot", "seed": 101,
        "tau_prime": 0.15, "lam_prime": 18.0, "matching_pass": True,
        "pcd_config_hash": pcd_hash, "precision": "bf16", "is_smoke": True,
        "checkpoint_fingerprint": "hf:Dream-org/Dream-v0-Instruct-7B@default",
        "source_prompt_ids": [f"covqa_{i:03d}" for i in range(30)],
    }
    cal_p.write_text(json.dumps({
        "pcd_version": PCD_VERSION, "pcd_config_hash": pcd_hash, "is_smoke": False,
        "per_cell": {"dream_coverageqa": dict(base_cal_ent, is_smoke=True)},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="smoke"):
        build_pcd_tasks(
            root=ROOT, out_root=tmp_path, stage="dev_qctrl", models=("dream",),
            datasets=("coverageqa",), seeds=(101,), require_qctrl_calib=True, precision="bf16", models_dir=no_mdl_dir,
        )
    cal_p.write_text(json.dumps({
        "pcd_version": PCD_VERSION, "pcd_config_hash": pcd_hash, "is_smoke": False,
        "per_cell": {"dream_coverageqa": dict(base_cal_ent, is_smoke=False)},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="precision mismatch"):
        build_pcd_tasks(
            root=ROOT, out_root=tmp_path, stage="dev_qctrl", models=("dream",),
            datasets=("coverageqa",), seeds=(101,), require_qctrl_calib=True, precision="nf4", models_dir=no_mdl_dir,
        )

    # R5-P1-04: --merge-prefix-dir rejects tampered checkpoint_fingerprint even when config_payload(-k) & execution_hash match
    monkeypatch.setattr(run_benchmark_mod, "load_model_and_tokenizer", lambda *a, **kw: (_DummyDiffusionModel(), _DummyTokenizer()))
    monkeypatch.setattr(run_benchmark_mod, "unload_model", lambda m: None)
    pref_tamper_t = build_pcd_tasks(
        root=ROOT, out_root=tmp_path / "ptamp", stage="dev_2x2",
        models=("llada",), datasets=("coverageqa",), arms=("pcd",), seeds=(101,),
        k_draws=2, max_items=1, require_qctrl_calib=False,
    )[0]
    pt_dir = tmp_path / "ptamp" / "prefix_k2"
    pt_dir.mkdir(parents=True, exist_ok=True)
    pt_exp = pref_tamper_t["expected_cfg"]
    pt_exec = dict(pt_exp["execution_manifest"], checkpoint_fingerprint="tampered_ckpt")
    (pt_dir / "predictions.jsonl").write_text(
        json.dumps({"id": pref_tamper_t["expected_ids"][0], "dataset": "coverageqa", "predictions": ["a", "b"]}) + "\n",
        encoding="utf-8",
    )
    (pt_dir / "config_manifest.json").write_text(json.dumps({
        "config_hash": pt_exp["config_hash"], "config_payload": pt_exp["config_payload"],
        "execution_manifest": pt_exec, "expected_ids": pref_tamper_t["expected_ids"],
    }), encoding="utf-8")
    k4_task = build_pcd_tasks(
        root=ROOT, out_root=tmp_path / "ptamp_out", stage="dev_2x2",
        models=("llada",), datasets=("coverageqa",), arms=("pcd",), seeds=(101,),
        k_draws=4, max_items=1, require_qctrl_calib=False,
    )[0]
    monkeypatch.setattr(sys, "argv", [
        "scripts/run_benchmark.py", *k4_task["cmd"][3:], "--start-chunk", "1", "--merge-prefix-dir", str(pt_dir),
    ])
    with pytest.raises(ValueError, match="Prefix manifest integrity"):
        run_benchmark_mod.main()

    # Stale hash in F0 does not raise inside analyze_pcd_dev(..., allow_incomplete=True) (P2-08)
    cal_p.write_text(json.dumps({
        "pcd_version": PCD_VERSION, "pcd_config_hash": "stale_hash", "per_cell": {
            "dream_coverageqa": {"tau_prime": 0.15, "lam_prime": 18.0, "pcd_config_hash": "stale_hash"}
        },
    }), encoding="utf-8")
    stale_res = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True)
    assert stale_res["status"] == "INCOMPLETE" and any("hash_mismatch" in x for x in stale_res["missing_mechanism"])

    # 2. P1-07: Truncated predictions.jsonl on allow_incomplete=True does not crash _audit_pcd_zero_leakage
    roll_c = tmp_path / "rollout" / "dream_covqa_b0_det_s101"
    roll_c.mkdir(parents=True, exist_ok=True)
    (roll_c / "predictions.jsonl").write_text('{"id": "covqa_000", "dataset": "coverageqa"\n', encoding="utf-8")
    trunc_ok = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True)
    assert trunc_ok["status"] == "INCOMPLETE"
    assert str(roll_c / "predictions.jsonl") in trunc_ok["zero_leakage"]["pcd_truncated_jsonl_files"]

    # 3. P0-04D: Dropped item from loader (29 instead of 30) triggers dev_split_mismatch
    orig_loader = analyze_pcd_mod.load_dev_split_items
    monkeypatch.setattr(
        analyze_pcd_mod,
        "load_dev_split_items",
        lambda r, ds, sp: orig_loader(r, ds, sp)[:-1] if ds == "coverageqa" and sp == "pilot" else orig_loader(r, ds, sp),
    )
    split_bad = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True)
    assert any(x.startswith("coverageqa_dev_split_mismatch") for x in split_bad["missing_mechanism"])
    monkeypatch.setattr(analyze_pcd_mod, "load_dev_split_items", orig_loader)

    # 4. P2-07: preflight fails below 20 GiB VRAM unless allow_low_vram=True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Mock-8GB")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: SimpleNamespace(total_memory=8 * (1024 ** 3), major=8, minor=0))
    monkeypatch.setattr(run_pcd_mod, "_run_synthetic_pcd_check", lambda dev: {"w": 0.2, "d": 0.1, "delay_active": True})
    with pytest.raises(RuntimeError, match="20.0 GiB"):
        run_pcd_mod.run_preflight(root=ROOT, protocol_path=None, models_dir=tmp_path, allow_low_vram=False)
    low_ok = run_pcd_mod.run_preflight(root=ROOT, protocol_path=None, models_dir=tmp_path, allow_low_vram=True)
    assert low_ok["bf16_ready"] is False and "free_vram_gb" in low_ok and "disk_free_gb" in low_ok

    # 5. R5-P1-05 (short_suite IDs allowed during truncated JSONL + partial crash classified corrupt_partial_crash)
    #    + R5-P1-06 (F0 missing 'model' rejected) + R5-P2-01 (short_suite batch_size_open) + R5-P2-03 (e_R saturation)
    sh_id0 = str(load_dev_split_items(ROOT, "short_suite", "short_suite")[0]["id"])
    sh_id1 = str(load_dev_split_items(ROOT, "short_suite", "short_suite")[1]["id"])
    sh_roll = tmp_path / "rollout" / "dream_short24_b0_det_s101"
    sh_roll.mkdir(parents=True, exist_ok=True)
    (sh_roll / "predictions.jsonl").write_text(
        json.dumps({"id": sh_id0, "dataset": "coverageqa"}) + "\n" + json.dumps({"id": sh_id1})[:12] + "\n",
        encoding="utf-8",
    )
    sh_trunc = analyze_pcd_dev(root=ROOT, results_root=tmp_path, use_mock_embedder=True, allow_incomplete=True)
    assert sh_trunc["zero_leakage"]["clean_zero_leakage"] is True
    assert sh_id0 not in sh_trunc["zero_leakage"]["unexpected_ids_found"]

    # Partial crash without run_meta.json classifies as corrupt_partial_crash (not missing)
    crash_t = build_pcd_tasks(
        root=ROOT, out_root=tmp_path / "crash_check", stage="dev_2x2",
        models=("llada",), datasets=("coverageqa",), arms=("pcd",), seeds=(101,),
        k_draws=2, max_items=1, require_qctrl_calib=False,
    )[0]
    cod = Path(crash_t["out_dir"])
    cod.mkdir(parents=True, exist_ok=True)
    (cod / "predictions.jsonl").write_text('{"id": "covqa_000"\n', encoding="utf-8")
    assert inspect_pcd_task_state(crash_t)["state"] == "corrupt_partial_crash"

    # R5-P1-06: Missing 'model' field in F0 entry must fail require_qctrl_calib=True
    cal_miss = tmp_path / "f0_miss"
    (cal_miss / "f0_replay").mkdir(parents=True, exist_ok=True)
    (cal_miss / "f0_replay" / "q_ctrl_pcd_calibration.json").write_text(json.dumps({
        "pcd_version": PCD_VERSION, "pcd_config_hash": pcd_hash, "is_smoke": False,
        "per_cell": {"dream_coverageqa": {"tau_prime": 0.15, "lam_prime": 18.0, "matching_pass": True}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'model'"):
        build_pcd_tasks(
            root=ROOT, out_root=cal_miss, stage="dev_qctrl", models=("dream",),
            datasets=("coverageqa",), seeds=(101,), require_qctrl_calib=True, precision="bf16",
        )

    # R5-P2-01: short_suite uses batch_size_open (not batch_size_qa) when checking nfe_chunks count
    sh_task = build_pcd_tasks(
        root=ROOT, out_root=tmp_path / "bsz_chk", stage="dev_short",
        models=("dream",), arms=("b0_det",), seeds=(101,), k_draws=8, max_items=1,
        batch_size_qa=4, batch_size_open=8, require_qctrl_calib=False,
    )[0]
    sod = Path(sh_task["out_dir"])
    sod.mkdir(parents=True, exist_ok=True)
    sexp = sh_task["expected_cfg"]
    (sod / "config_manifest.json").write_text(json.dumps({
        "config_hash": sexp["config_hash"], "config_payload": sexp["config_payload"],
        "execution_manifest": dict(sexp["execution_manifest"]), "expected_ids": sh_task["expected_ids"],
    }), encoding="utf-8")
    (sod / "run_meta.json").write_text(json.dumps({
        "config_hash": sexp["config_hash"], "execution_manifest": dict(sexp["execution_manifest"]),
        "precision": sexp["config_payload"]["precision"], "seed": 101, "k": 8,
    }), encoding="utf-8")
    (sod / "predictions.jsonl").write_text(json.dumps({
        "id": sh_task["expected_ids"][0], "dataset": "coverageqa", "predictions": ["ok"] * 8, "nfe_chunks": [int(sh_task["steps"])],
    }) + "\n", encoding="utf-8")
    assert inspect_pcd_task_state(sh_task)["complete"] is True

    # R5-P2-03: STOP saturation uses e_R directly, NOT c_ab proxy
    sc_er = score_pcd_v_probe({
        "records": [
            {
                "prompt_id": "p0", "ref_policy": "det", "phase": "early",
                "w": 0.0, "w_shuffled": 0.0, "ler": 0.0, "c_ab": 0.05, "e_R": 0.0,
                "gini_L": 0.1, "r_volatility": 0.0, "v_tilde_ab": 0.0, "l_hat": 0.0,
                "a3_ratio": 0.0, "a3_full_ratio": 0.0, "delta": 0.02,
            },
            {
                "prompt_id": "p1", "ref_policy": "det", "phase": "early",
                "w": 0.0, "w_shuffled": 0.0, "ler": 0.0, "c_ab": 0.25, "e_R": 0.8,
                "gini_L": 0.1, "r_volatility": 0.0, "v_tilde_ab": 0.0, "l_hat": 0.0,
                "a3_ratio": 0.0, "a3_full_ratio": 0.0, "delta": 0.02,
            },
        ]
    }, seed=42)
    sat_keys = set((sc_er.get("by_stop_saturation_eval") or {}).keys())
    assert sat_keys <= {"e_R_lt_0.5_unsaturated", "e_R_ge_0.5_saturated"} and len(sat_keys) == 1

