"""Pre-committed P1-P3 scoring of the stop-exact experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("scipy")

import analyze_stop_exact as analysis

STOP, WORD, LENGTH, K, QUESTIONS = 14, 3, 64, 4, 8
# Active length of every sample per arm; below 16 counts as truncated.
SUPPORTS = {
    "entropy_default": 4,
    "entropy_t1": 40,
    "entropy_stopexact": 40,
    "lcr_stopexact": 4,
    "ltr_default": 50,
    "ltr_stopexact": 44,
}


def _write_arm(root: Path, family: str, arm: str, length: int, questions=QUESTIONS):
    run = root / f"se_{family}_{arm}"
    (run / "trajectories").mkdir(parents=True)
    (run / "run_meta.json").write_text(json.dumps({"stop_token_ids": [STOP]}))
    rows = []
    for q in range(questions):
        qid = f"infchat_{q:03d}"
        gen = np.full((K, LENGTH), WORD)
        gen[:, length:] = STOP
        np.savez(run / "trajectories" / f"{qid}.npz", gen_ids=gen, unmask_steps=np.ones_like(gen))
        rows.append(json.dumps({"id": qid, "dataset": "infinity_chat100", "predictions": ["x"] * K}))
    (run / "predictions.jsonl").write_text("\n".join(rows) + "\n")


def _write_family(root: Path, family: str, **overrides):
    for arm, length in {**SUPPORTS, **overrides}.items():
        _write_arm(root, family, arm, length)


def test_all_predictions_hold(tmp_path):
    _write_family(tmp_path, "dream")
    _write_family(tmp_path, "llada")
    report = analysis.analyze(tmp_path, n_perm=2000)
    dream = report["families"]["dream"]
    assert dream["arms"]["entropy_default"] == {"trunc_rate": 1.0, "active_len": 4.0}
    assert dream["P1"]["trunc_drop"] == pytest.approx(1.0)
    assert dream["P1"]["p_value"] < 0.05
    assert (dream["P2"]["gap_default"], dream["P2"]["gap_stopexact"]) == (46.0, 4.0)
    assert dream["P3"]["lcr_excess_trunc"] == pytest.approx(1.0)
    assert [dream[p]["pass"] for p in ("P1", "P2", "P3")] == [True, True, True]
    assert report["verdict"] == "supported"


def test_p1_failing_on_one_model_rejects_the_mechanism(tmp_path):
    _write_family(tmp_path, "dream")
    _write_family(tmp_path, "llada", entropy_stopexact=4)
    report = analysis.analyze(tmp_path, n_perm=200)
    assert report["families"]["llada"]["P1"]["pass"] is False
    assert report["verdict"] == "rejected"


def test_one_passing_model_is_not_enough_to_support_it(tmp_path):
    _write_family(tmp_path, "dream")
    assert analysis.analyze(tmp_path, n_perm=200)["verdict"] == "incomplete"


def test_p2_is_undefined_when_the_orders_never_differed(tmp_path):
    _write_family(tmp_path, "dream", entropy_default=50)
    assert analysis.analyze(tmp_path, n_perm=200)["families"]["dream"]["P2"]["pass"] is None


def test_missing_arm_or_different_questions_are_errors(tmp_path):
    for arm, length in SUPPORTS.items():
        if arm != "lcr_stopexact":
            _write_arm(tmp_path, "dream", arm, length)
    with pytest.raises(ValueError, match="lcr_stopexact"):
        analysis.analyze(tmp_path, n_perm=200)
    _write_arm(tmp_path, "dream", "lcr_stopexact", 4, questions=QUESTIONS - 1)
    with pytest.raises(ValueError, match="same questions"):
        analysis.analyze(tmp_path, n_perm=200)
