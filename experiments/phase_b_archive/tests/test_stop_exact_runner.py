"""stop-exact wiring: benchmark CLI and the six-arm Modal suites."""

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
from test_stop_exact import MASK, STOPS, _LLaDA, _Tok

ITEM = {"id": "covqa_toy", "dataset": "coverageqa", "question": "Name a thing.", "pilot_split": True}
ARMS = {
    # arm: (alg, stop_exact, temperature, top_p)
    "entropy_default": ("entropy", False, None, None),
    "entropy_t1": ("entropy", False, 1.0, 1.0),
    "entropy_stopexact": ("entropy", True, None, None),
    "lcr_stopexact": ("maskgit_plus", True, None, None),
    "ltr_default": ("explicit_ltr", False, None, None),
    "ltr_stopexact": ("explicit_ltr", True, None, None),
}


def _run_main(monkeypatch, tmp_path, *extra, arch="llada"):
    monkeypatch.setattr(bench, "select_items", lambda datasets, split: [ITEM])
    monkeypatch.setattr(bench, "load_model_and_tokenizer", lambda *a, **k: (_LLaDA(), _Tok()))
    monkeypatch.setattr(
        bench, "resolve_model_spec", lambda *a, **k: {"mask_token_id": MASK, "stop_token_ids": list(STOPS)}
    )
    argv = [
        "run_benchmark.py", "--protocol", str(ROOT / "configs" / "r6_protocol.yaml"),
        "--model", "toy", "--arch", arch, "--k", "2", "--max-new-tokens", "32",
        "--out-dir", str(tmp_path), *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    return json.loads((tmp_path / "run_meta.json").read_text())


def test_benchmark_records_stop_exact_and_top_p(monkeypatch, tmp_path):
    meta = _run_main(monkeypatch, tmp_path, "--alg", "entropy", "--stop-exact", "--top-p", "0.9")
    assert (meta["stop_exact"], meta["top_p"]) == (True, 0.9)


def test_benchmark_defaults_stay_on_the_protocol(monkeypatch, tmp_path):
    meta = _run_main(monkeypatch, tmp_path, "--alg", "entropy")
    assert (meta["stop_exact"], meta["top_p"]) == (False, 0.95)


@pytest.mark.parametrize(
    "arch, extra",
    [
        ("ar", ["--stop-exact"]),
        ("dream", ["--alg", "semi_ar_b32", "--stop-exact"]),
        ("llada", ["--alg", "phase_aware", "--stop-exact"]),
        ("llada", ["--stop-exact", "--temperature", "0"]),
    ],
)
def test_benchmark_rejects_stop_exact_where_it_cannot_apply(monkeypatch, tmp_path, arch, extra):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, tmp_path, *extra, arch=arch)
    assert not (tmp_path / "predictions.jsonl").exists()


@pytest.mark.parametrize("family", ["dream", "llada"])
def test_stop_exact_suite_has_the_six_arms_on_one_question_set(family):
    pytest.importorskip("modal")
    import modal_phase_a_bf16 as modal_runner

    tasks = modal_runner.select_suite_tasks(f"stop_exact_{family}")
    assert [t.name for t in tasks] == [f"se_{family}_{arm}" for arm in ARMS]
    for task, (alg, stop_exact, temperature, top_p) in zip(tasks, ARMS.values()):
        assert (task.arch, task.datasets, task.split, task.k, task.steps) == (
            family, "infinity_chat100", "pilot", 8, 0,
        )
        assert task.open_prompt_mode == "chat_template"
        assert (task.alg, task.stop_exact, task.temperature, task.top_p) == (alg, stop_exact, temperature, top_p)
        args = bench.build_parser().parse_args(task.to_cmd(Path("/tmp/out"))[3:])
        assert (args.alg, args.stop_exact, args.temperature, args.top_p) == (alg, stop_exact, temperature, top_p)
