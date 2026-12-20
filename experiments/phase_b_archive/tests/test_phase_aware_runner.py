"""Phase B decoder wiring: benchmark CLI and Modal R4 suites."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

pytest.importorskip("scipy")

import run_benchmark as bench
from test_phase_aware_sampler import MASK, STOP, _FloodLLaDA, _Tok

from src.phase_aware_sampler import parse_pa_config

ITEM = {"id": "covqa_toy", "dataset": "coverageqa", "question": "Name a thing.", "pilot_split": True}


def _run_main(monkeypatch, tmp_path, *extra):
    monkeypatch.setattr(bench, "select_items", lambda datasets, split: [ITEM])
    monkeypatch.setattr(bench, "load_model_and_tokenizer", lambda *a, **k: (_FloodLLaDA(), _Tok()))
    monkeypatch.setattr(
        bench, "resolve_model_spec", lambda *a, **k: {"mask_token_id": MASK, "stop_token_ids": [STOP]}
    )
    argv = [
        "run_benchmark.py", "--protocol", str(ROOT / "configs" / "r6_protocol.yaml"),
        "--model", "toy-llada", "--arch", "llada", "--k", "2", "--max-new-tokens", "32",
        "--out-dir", str(tmp_path), *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()


def test_benchmark_runs_phase_aware_and_records_its_config(monkeypatch, tmp_path):
    _run_main(monkeypatch, tmp_path, "--alg", "phase_aware", "--pa-config", '{"tau_max": 0.8}')
    meta = json.loads((tmp_path / "run_meta.json").read_text())
    assert meta["alg"] == "phase_aware"
    assert meta["pa_config"]["tau_max"] == 0.8
    assert meta["pa_config"]["eos_gate"] == "defer"
    assert len((tmp_path / "predictions.jsonl").read_text().splitlines()) == 1


def test_benchmark_rejects_pa_config_for_other_algorithms(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, tmp_path, "--alg", "entropy", "--pa-config", '{"tau_max": 0.8}')
    assert not (tmp_path / "predictions.jsonl").exists()


@pytest.mark.parametrize("family", ["dream", "llada"])
def test_r4_suite_compares_ablations_and_baselines_on_one_question_set(family):
    pytest.importorskip("modal")
    import modal_phase_a_bf16 as modal_runner

    tasks = modal_runner.select_suite_tasks(f"phase_b_r4_{family}")
    assert {(t.split, t.datasets) for t in tasks} == {("fm4_30", "coverageqa,infinity_chat100")}
    names = {t.name for t in tasks}
    for variant in ("full", "no_gate", "no_noise", "constant_noise", "theta08", "late_margin"):
        assert f"pa_{family}_{variant}" in names
    assert any(t.arch == "ar" for t in tasks), "AR twin must run on the same questions"
    for task in tasks:
        cmd = task.to_cmd(Path("/tmp/out"))
        if task.alg == "phase_aware":
            parse_pa_config(cmd[cmd.index("--pa-config") + 1])
        else:
            assert "--pa-config" not in cmd
    if family == "llada":
        assert any(t.alg == "explicit_ltr" for t in tasks)


def test_modal_suite_task_names_stay_unique():
    pytest.importorskip("modal")
    import modal_phase_a_bf16 as modal_runner

    names = [t.name for suite, tasks in modal_runner.SUITES.items() if suite != "smoke" for t in tasks]
    assert len(names) == len(set(names))
