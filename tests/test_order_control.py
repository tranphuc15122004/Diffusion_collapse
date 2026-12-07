"""Regression checks for the order-only CoverageQA contrast."""

import pytest


def test_paired_orders_have_only_one_configuration_difference(tmp_path):
    from scripts.run_order_control import MODELS, build_arms

    for family in MODELS:
        control, candidate = build_arms(tmp_path, family, "val_unseen")
        differences = {key for key in control.metadata if control.metadata[key] != candidate.metadata[key]}
        assert differences == {"alg_temp"}
        assert control.metadata["taps_sigma"] == candidate.metadata["taps_sigma"] == 0.0
        assert control.metadata["preserve_stop_commitments"] is True
        assert "--preserve-stop-commitments" in candidate.command
        permitted_indices = {control.command.index(flag) + 1 for flag in ("--alg-temp", "--out-dir")}
        assert {i for i, pair in enumerate(zip(control.command, candidate.command)) if pair[0] != pair[1]} == permitted_indices


def test_standard_recall_and_equal_hit_contrast_on_known_predictions(tmp_path):
    import json

    from scripts.run_order_control import compare_predictions

    ref = {
        "q": {"answers": [["France"], ["Germany"], ["Italy"], ["Spain"]], "category": "country"},
    }
    control, candidate = tmp_path / "c10.jsonl", tmp_path / "order.jsonl"
    for path, guesses in ((control, ["France", "France", ""]), (candidate, ["France", "Germany", "wrong"])):
        path.write_text(json.dumps({"id": "q", "dataset": "coverageqa", "predictions": guesses}) + "\n")

    result = compare_predictions(control, candidate, ref, k=3)
    assert result["delta"]["coverage_recall"]["mean"] == pytest.approx(0.25)
    assert result["delta"]["per_draw_accuracy"]["mean"] == 0
    assert result["delta"]["empty_rate"]["mean"] == pytest.approx(-1 / 3)
    rarefaction = result["equal_hit_rarefaction"]
    assert rarefaction["n_nonzero_hit_questions"] == 1
    assert rarefaction["mean_prompt_diff_a_minus_b"]["mean"] == 1.0
    assert result["coverage_recall_p"] >= 1.0 / 10001.0


def test_order_temp_fallback_and_first_eos_step_stats(tmp_path):
    import numpy as np

    from scripts.run_order_control import build_arms, compute_first_eos_step_stats

    ctrl, cand = build_arms(tmp_path, "llada", "val_unseen", order_temp=0.50)
    assert ctrl.metadata["alg_temp"] == 0.0
    assert cand.metadata["alg_temp"] == 0.50
    assert cand.directory.name == "c10_nonstop_order_t050"

    orders = np.array([[[1, 2, 5, 6], [2, 1, 7, 8]]], dtype=np.int16)
    gen_ids = np.array([[[10, 11, 126081, 126081], [126081, 12, 13, 126081]]], dtype=np.int32)
    eos = compute_first_eos_step_stats(orders, gen_ids, (126081, 126348))
    assert eos["first_eos_step_mean"] == pytest.approx(3.5)
    assert eos["pos0_eos_rate"] == pytest.approx(0.5)
    assert eos["n_prompts_with_eos"] == 1
