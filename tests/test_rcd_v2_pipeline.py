"""Unit and integration tests for RCD v2 F0 replay, Q_ctrl matching, F2 forks, B200 orchestrator, analyzer, and overnight launcher."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import scripts.run_benchmark as run_benchmark_mod
from scripts.analyze_rcd_v2 import analyze_rcd_v2_dev
from scripts.run_rcd_v2_b200 import (
    DEV_ABLATION_ALL_ARMS,
    DEV_MAIN_ALL_ARMS,
    V2_ARM_SPECS,
    _run_synthetic_activation_check,
    build_expected_benchmark_config,
    build_rcd_v2_tasks,
    inspect_v2_task_state,
    load_dev_split_items,
    validate_f0_complete,
    validate_f2_complete,
    validate_rcd_v2_dev_split,
    validate_v2_task_complete,
)
from src.llada_sampler import compute_rank_distribution_probs
from src.rcd_sampler import build_binary_role_table
from src.rcd_v2_replay import (
    RCDv2ReplayAccumulator,
    calibrate_rcd_v2_qctrl,
    offline_replay_cache,
    run_rcd_v2_forks,
    score_rcd_v2_forks,
)
from src.rcd_v2_sampler import RCDv2Config, select_rcd_v2_positions_batch


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 7

    def __init__(self, on_call=None):
        self.on_call = on_call

    def __call__(self, texts, return_tensors="pt", padding=True):
        if self.on_call is not None:
            self.on_call(texts)
        ids = [[1, 2, 3] for _ in texts]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        id_list = [int(x) for x in ids]
        # Deterministically map first non-stop token mod 4 to 4 distinct CoverageQA city groups
        toks = [x for x in id_list if x not in (0, 6, 7)]
        if not toks:
            return ""
        cities = ["Paris", "Lyon", "Nice", "Bordeaux"]
        return cities[toks[0] % len(cities)]


class _ForkMockModel(torch.nn.Module):
    """Minimal mock diffusion model producing high LEX competition for eligible prompts and zero competition for ineligible."""

    def __init__(self, vocab_size: int = 8, mask_id: int = 6, stop_id: int = 7) -> None:
        super().__init__()
        self._p = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(vocab_size=vocab_size, mask_token_id=mask_id)
        self.vocab_size = vocab_size
        self.mask_id = mask_id
        self.stop_id = stop_id
        self._prompt_mode = "eligible_step0"

    @property
    def device(self) -> torch.device:
        return self._p.device

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        bsz, seq_len = input_ids.shape
        gen_len = seq_len - 3
        lg = torch.full((bsz, seq_len, self.vocab_size), -20.0, dtype=torch.float32, device=input_ids.device)
        # Position 0 in generation: always confident token 0 ("The")
        lg[:, 3, 0] = 8.0
        # Position 1 in generation: 4 competing city tokens (0..3) when eligible, or single peak when ineligible
        if gen_len >= 2:
            if self._prompt_mode == "eligible_step0":
                lg[:, 4, 0:4] = 2.0
            elif self._prompt_mode == "ineligible":
                lg[:, 4, 0] = 8.0
        # Remaining content positions: mild lexical spread so continuations remain deterministic under RNG
        for p in range(2, gen_len):
            pos_abs = 3 + p
            if p == gen_len - 1:
                lg[:, pos_abs, self.stop_id] = 8.0
            elif self._prompt_mode == "ineligible":
                lg[:, pos_abs, 0] = 8.0
            else:
                lg[:, pos_abs, 0] = 2.5
                lg[:, pos_abs, 1] = 1.5
        return SimpleNamespace(logits=lg)


def test_f0_replay_chronological_flags_vfree_p_prefix_and_offline_cache(tmp_path: Path) -> None:
    rt = build_binary_role_table(vocab_size=8, stop_token_ids=(7,), mask_token_id=6, device="cpu")
    cfg = RCDv2Config()
    acc = RCDv2ReplayAccumulator(rt, config=cfg, max_calib_states=2, store_state_cache=True, seed=101)

    # Step 0: eligible "The" + 4 competing cities -> activates once!
    lg0 = torch.full((1, 4, 8), -30.0, dtype=torch.float32)
    lg0[0, 0, 0] = 8.0
    lg0[0, 1, 0:4] = 2.0
    lg0[0, 2, 0] = 6.0
    lg0[0, 2, 1] = 4.0
    lg0[0, 3, 7] = 8.0
    gt = torch.full((1, 4), 6, dtype=torch.long)
    gm = torch.ones((1, 4), dtype=torch.bool)

    sp0, rp0 = compute_rank_distribution_probs(lg0, temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False)
    ref0 = select_rcd_v2_positions_batch(
        max_prob=rp0.max(dim=-1).values,
        sample_probs=sp0,
        gen_tokens=gt,
        gen_mask=gm,
        role_table=rt,
        k_per_row=1,
        step_idx=0,
        total_steps=32,
        used_intervention=[False],
        config=cfg,
    )

    acc.record_step(
        logits_gen=lg0, gen_tokens=gt, gen_mask=gm, k_per_row=1,
        ref_policy="strict_det", prompt_id="covqa_001", draw_idx=0, step_idx=0, total_steps=32,
    )
    # Step 1 on same trajectory: has strong signal again, so unconditional V_free is high, but max-once blocks activation!
    gm1 = torch.tensor([[False, True, True, True]], dtype=torch.bool)
    gt1 = torch.tensor([[0, 6, 6, 6]], dtype=torch.long)
    lg1 = lg0.clone()
    lg1[0, 2, 0:4] = 2.0
    sp1, rp1 = compute_rank_distribution_probs(lg1, temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False)
    ref1_uncond = select_rcd_v2_positions_batch(
        max_prob=rp1.max(dim=-1).values,
        sample_probs=sp1,
        gen_tokens=gt1,
        gen_mask=gm1,
        role_table=rt,
        k_per_row=1,
        step_idx=1,
        total_steps=32,
        used_intervention=[False],
        config=cfg,
    )
    acc.record_step(
        logits_gen=lg1, gen_tokens=gt1, gen_mask=gm1, k_per_row=1,
        ref_policy="strict_det", prompt_id="covqa_001", draw_idx=0, step_idx=1, total_steps=32,
    )

    # Record unsorted prompt IDs and a forced step (k_per_row=4 on 4 masked tokens) to verify P1.2 online/offline parity
    gm_forced = torch.ones((1, 4), dtype=torch.bool)
    acc.record_step(
        logits_gen=lg0, gen_tokens=gt, gen_mask=gm_forced, k_per_row=4,
        ref_policy="strict_det", prompt_id="covqa_002", draw_idx=0, step_idx=0, total_steps=32,
    )

    # Also record a separate cp15_risk18 (P) prefix trajectory: one activates, one never activates -> TV average includes 0.0
    acc.record_step(
        logits_gen=lg0, gen_tokens=gt, gen_mask=gm, k_per_row=1,
        ref_policy="cp15_risk18", prompt_id="covqa_001", draw_idx=0, step_idx=0, total_steps=32,
    )
    lg_flat = torch.full((1, 4, 8), -30.0, dtype=torch.float32)
    lg_flat[0, :, 0] = 8.0
    acc.record_step(
        logits_gen=lg_flat, gen_tokens=gt, gen_mask=gm, k_per_row=1,
        ref_policy="cp15_risk18", prompt_id="covqa_002", draw_idx=0, step_idx=0, total_steps=32,
    )

    # Verify unconditional V_free matches direct selector (catches double mu_g bug!)
    v_free_recorded = acc._buckets["det_pl15"]["v_free_all_in_window"]
    assert abs(v_free_recorded[0] - float(ref0["metrics"]["V_free"][0].item())) < 1e-10
    assert abs(v_free_recorded[1] - float(ref1_uncond["metrics"]["V_free"][0].item())) < 1e-10

    summ = acc.summary(run_calib=True)
    # P prefix excluded from calibration strata!
    assert summ["calib_provenance"]["ref_policies"] == ["strict_det", "strict_pl15"]
    assert summ["calib_provenance"]["ref_policy_counts"] == {"strict_det": 2}
    # Step 0 activated, step 1 did NOT activate due to max-once built BEFORE stratification
    calib_recs = acc.select_stratified_calibration_records()
    assert [(r["step_idx"], r["used_prev"], r["activated"]) for r in calib_recs] == [(0, False, True), (1, True, False)]

    # Theorem 4 TV on P prefix averages activated TV and 0.0 for non-activated trajectory
    expected_tv0 = float(ref0["metrics"]["tv_vs_p"][0].item())
    assert abs(summ["p_prefix_theorem4"]["mean_first_act_tv_all_traj"] - 0.5 * expected_tv0) < 1e-5
    assert abs(summ["p_prefix_theorem4"]["traj_activation_rate"] - 0.5) < 1e-6

    # Verify Q_ctrl calibration converges cleanly (including per-phase rexact P2.3) & fails on unreachable targets
    assert summ["q_ctrl_calibration"]["matching_pass"] is True
    assert "residual_rexact" in summ["q_ctrl_calibration"]["by_phase"]["early"]
    bad_recs = [dict(r, v2_kl_vs_cp=50.0, v2_exp_rbar=0.0) for r in calib_recs]
    bad_calib = calibrate_rcd_v2_qctrl(bad_recs, tau_ref=0.15, config=cfg)
    assert bad_calib["matching_pass"] is False

    # Save & offline replay .pt cache -> matches FULL online summary (forced rows, phases, skip_reasons, retained_state_ids)
    cache_p = tmp_path / "f0_cache.pt"
    acc.save_state_cache(cache_p, meta={"test": True})
    loaded_cache = torch.load(cache_p, map_location="cpu", weights_only=False)
    assert any(bool(s.get("is_forced")) for s in loaded_cache["states"])
    assert all("committed_roles" in s for s in loaded_cache["states"])

    off = offline_replay_cache(cache_p, cfg, max_calib_states=2, run_calib=True)
    assert off["n_row_steps_det_pl15"] == summ["n_row_steps_det_pl15"]
    assert off["n_row_steps_p_prefix"] == summ["n_row_steps_p_prefix"]
    assert off["det_pl15_diagnostics"]["n_active_steps"] == summ["det_pl15_diagnostics"]["n_active_steps"]
    assert off["det_pl15_diagnostics"]["skip_reasons"] == summ["det_pl15_diagnostics"]["skip_reasons"]
    assert off["det_pl15_diagnostics"]["by_phase"] == summ["det_pl15_diagnostics"]["by_phase"]
    assert off["calib_provenance"]["retained_state_ids"] == summ["calib_provenance"]["retained_state_ids"]
    assert abs(off["det_pl15_diagnostics"]["mean_first_act_tv_all_traj"] - summ["det_pl15_diagnostics"]["mean_first_act_tv_all_traj"]) < 1e-6
    off_g2 = offline_replay_cache(cache_p, RCDv2Config(score_mode="g2"))
    assert off_g2["rcd_v2_config"]["score_mode"] == "g2"


def test_f2_forks_first_eligible_no_substitute_and_negative_control() -> None:
    rt = build_binary_role_table(vocab_size=8, stop_token_ids=(7,), mask_token_id=6, device="cpu")
    mdl = _ForkMockModel(vocab_size=8, mask_id=6, stop_id=7)

    def _set_mode(texts):
        mdl._prompt_mode = "ineligible" if "INELIGIBLE" in texts[0] else "eligible_step0"

    tok = _FakeTokenizer(on_call=_set_mode)

    res = run_rcd_v2_forks(
        model=mdl,
        tokenizer=tok,
        prompts=["ELIGIBLE Q", "INELIGIBLE Q"],
        prompt_ids=["q1", "q2"],
        arch="llada",
        role_table=rt,
        max_new_tokens=6,
        steps=4,
        seed=303,
        k_draws=4,
        config=RCDv2Config(),
    )
    assert res["n_prompts_total"] == 2
    assert res["n_eligible_prompts"] == 1
    assert res["n_ineligible_prompts"] == 1
    assert [x["prompt_id"] for x in res["ineligible_prompts"]] == ["q2"]
    assert res["negative_control"]["all_exact_match"] is True
    assert res["negative_control"]["slot_match_rate"] == 1.0
    assert res["negative_control"]["text_match_rate"] == 1.0

    items_by_id = {
        "q1": {"id": "q1", "answers": [["Paris"], ["Lyon"], ["Nice"], ["Bordeaux"]]},
        "q2": {"id": "q2", "answers": [["Paris"], ["Lyon"]]},
    }
    scored = score_rcd_v2_forks(res, items_by_id)
    assert scored["n_eligible_prompts"] == 1
    assert scored["eligibility_rate"] == 0.5
    assert scored["negative_control"]["all_exact_match"] is True
    assert scored["incomplete_draw_prompts"] == []

    # P0.2: Multiline CoverageQA continuation follows rollout strip_generation_text ("Question:" follow-up stripped!)
    ml_res = {
        "k_draws": 1,
        "n_prompts_total": 1,
        "negative_control": {"n_pairs": 1, "all_exact_match": True},
        "forks": [{
            "prompt_id": "q1",
            "step": 0,
            "draw": 0,
            "arm_a": {"lead_slot": 1, "slots": [1], "raw_text": "London\nQuestion: Is Paris in France?", "text": "London\nQuestion: Is Paris in France?"},
            "arm_b": {"lead_slot": 0, "slots": [0], "raw_text": "Lyon", "text": "Lyon"},
            "reference": {"lead_slot": 0, "slots": [0], "raw_text": "Lyon", "text": "Lyon"},
            "neg_ctrl_raw_text": "Lyon",
            "neg_ctrl_text": "Lyon",
        }],
    }
    ml_scored = score_rcd_v2_forks(ml_res, items_by_id)
    assert ml_res["forks"][0]["arm_a"]["text"] == "London"
    assert ml_res["forks"][0]["arm_a"]["valid_outcome"] is False
    assert ml_scored["accuracy"]["mean_arm_a"] == 0.0
    assert ml_scored["accuracy"]["mean_arm_b"] == 1.0


def test_b200_runner_matrix_counts_split_guard_and_hash_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Exact task counts
    main_tasks = build_rcd_v2_tasks(
        root=ROOT, out_root=tmp_path, stage="dev_main", require_qctrl_calib=False,
    )
    ab_tasks = build_rcd_v2_tasks(
        root=ROOT, out_root=tmp_path, stage="dev_ablation", require_qctrl_calib=False,
    )
    assert len(main_tasks) == 88
    assert len(ab_tasks) == 48
    short_arms = {t["arm"] for t in main_tasks if t["dataset"] == "short_suite"}
    assert short_arms == {"rcd_v2", "a2_cp15_risk18", "b0_det", "b2_m3_rac318"}

    # 2. Sealed split guard
    for bad in ("val_unseen", "test_unseen", "short_test", "full"):
        with pytest.raises(PermissionError):
            validate_rcd_v2_dev_split(bad)

    # 3. Refuse smoke q_ctrl calibration for production dev_qctrl
    f0_dir = tmp_path / "f0_replay"
    f0_dir.mkdir(parents=True, exist_ok=True)
    smoke_calib = {
        "split": "pilot",
        "is_smoke": True,
        "rcd_v2_config_hash": RCDv2Config().config_hash(),
        "by_model_task": {"dream/coverageqa": {"tau_prime": 0.16, "lam_prime": 17.0, "matching_pass": True}},
    }
    (f0_dir / "q_ctrl_v2_calibration.json").write_text(json.dumps(smoke_calib), encoding="utf-8")
    with pytest.raises(ValueError, match="non-production"):
        build_rcd_v2_tasks(
            root=ROOT, out_root=tmp_path, stage="dev_qctrl", models=("dream",), datasets=("coverageqa",), seeds=(101,),
            require_qctrl_calib=True,
        )

    # 4. Verify 100% config_hash parity between build_expected_benchmark_config and scripts/run_benchmark.py!
    # Also test validate_v2_task_complete pass & failure modes.
    calib_prod = {
        "split": "pilot",
        "is_smoke": False,
        "rcd_v2_config_hash": RCDv2Config().config_hash(),
        "by_model_task": {
            "dream/coverageqa": {"tau_prime": 0.16, "lam_prime": 17.5, "matching_pass": True},
            "dream/infinity_chat100": {"tau_prime": 0.16, "lam_prime": 17.5, "matching_pass": True},
            "llada/coverageqa": {"tau_prime": 0.14, "lam_prime": 18.5, "matching_pass": True},
            "llada/infinity_chat100": {"tau_prime": 0.14, "lam_prime": 18.5, "matching_pass": True},
        },
    }
    (f0_dir / "q_ctrl_v2_calibration.json").write_text(json.dumps(calib_prod), encoding="utf-8")

    # Monkeypatch load_model_and_tokenizer to avoid loading 7B weights, and verify all 16 arm hashes match run_benchmark!
    def _dummy_load(model_arg, proto, **kw):
        return _ForkMockModel(), _FakeTokenizer()

    def _dummy_gen(*args, **kwargs):
        bsz = len(args[2]) if len(args) > 2 else len(kwargs["prompts"])
        max_new = kwargs["max_new_tokens"]
        return {
            "sequences": torch.zeros((bsz, 3 + max_new), dtype=torch.long),
            "gen_ids": torch.ones((bsz, max_new), dtype=torch.long),
            "texts": ["Paris"] * bsz,
            "prompt_len": 3,
            "step_mask_entropy": torch.zeros((bsz, 4)),
            "unmask_steps": torch.zeros((bsz, max_new), dtype=torch.long),
            "unmask_probs": torch.ones((bsz, max_new)),
            "nfe": kwargs["steps"],
            "candidate_acceptance_summary": {
                "n_displacement_steps": 1, "local_displacement_dt": 0.0,
                "local_displacement_dt_content": 0.0, "local_displacement_dt_stop": 0.0,
                "n_content_cond_steps": 0, "sel_stop_budget_share": 0.0,
                "det_stop_budget_share": 0.0, "by_phase": {}, "bins": [],
            },
            "stage2_telemetry": {
                "telemetry_type": "rcd_v2" if kwargs.get("rcd_v2_enable") else ("rcd" if kwargs.get("rcd_enable") else "rac"),
                "rcd_v2_version": "0.1",
                "rcd_v2_config_hash": kwargs["rcd_v2_config"].config_hash() if kwargs.get("rcd_v2_config") else None,
                "rcd_v2_n_trajectories": bsz,
                "n_steps": 1,
                "rcd_v2_uncertified_steps": 0,
                "by_phase": {},
            },
        }

    monkeypatch.setattr(run_benchmark_mod, "load_model_and_tokenizer", _dummy_load)
    monkeypatch.setattr(run_benchmark_mod, "unload_model", lambda m: None)
    monkeypatch.setattr(run_benchmark_mod, "generate_dream_batch", _dummy_gen)
    monkeypatch.setattr(run_benchmark_mod, "generate_llada_batch", _dummy_gen)

    check_tasks = (
        build_rcd_v2_tasks(
            root=ROOT, out_root=tmp_path, stage="dev_main", models=("dream",), datasets=("coverageqa",), seeds=(101,),
            max_items=1, require_qctrl_calib=True,
        )
        + build_rcd_v2_tasks(
            root=ROOT, out_root=tmp_path, stage="dev_ablation", models=("dream",), datasets=("coverageqa",), seeds=(101,),
            max_items=1, require_qctrl_calib=True,
        )
    )
    assert len(check_tasks) == 15  # all 9 main + 6 ablation arms
    for t in check_tasks:
        argv = list(t["cmd"][2:])
        monkeypatch.setattr(sys, "argv", argv)
        run_benchmark_mod.main()
        od = Path(t["out_dir"])
        cman = json.loads((od / "config_manifest.json").read_text(encoding="utf-8"))
        assert cman["config_hash"] == t["expected_cfg"]["config_hash"], f"Hash mismatch for {t['arm']}"
        ok, reason = validate_v2_task_complete(od, t["expected_ids"], expected_cfg=t["expected_cfg"], k_draws=8)
        assert ok, f"Validator failed on clean arm {t['arm']}: {reason}"

    # 5. Negative checks on validate_v2_task_complete
    sample_t = next(t for t in check_tasks if t["arm"] == "rcd_v2")
    od_s = Path(sample_t["out_dir"])

    # (a) uncertified_steps > 0 rejected
    s2 = json.loads((od_s / "stage2_telemetry.json").read_text(encoding="utf-8"))
    s2["rcd_v2_uncertified_steps"] = 1
    (od_s / "stage2_telemetry.json").write_text(json.dumps(s2), encoding="utf-8")
    st_unc = inspect_v2_task_state(od_s, sample_t["expected_ids"], expected_cfg=sample_t["expected_cfg"], k_draws=8)
    assert st_unc["state"] == "corrupt_mismatch"
    assert "uncertified" in st_unc["reason"]
    s2["rcd_v2_uncertified_steps"] = 0
    (od_s / "stage2_telemetry.json").write_text(json.dumps(s2), encoding="utf-8")

    # (b) 7/8 draws rejected
    pred_rec = json.loads((od_s / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    bad_rec = dict(pred_rec, predictions=pred_rec["predictions"][:7])
    (od_s / "predictions.jsonl").write_text(json.dumps(bad_rec) + "\n", encoding="utf-8")
    st_7 = inspect_v2_task_state(od_s, sample_t["expected_ids"], expected_cfg=sample_t["expected_cfg"], k_draws=8)
    assert st_7["state"] == "corrupt_mismatch"

    # (c) P1.8: --max-items=2 resume after 1 completed item only produces total 2 items, not 3!
    max1_tasks = build_rcd_v2_tasks(
        root=ROOT, out_root=tmp_path / "max2", stage="dev_core", models=("dream",), datasets=("coverageqa",),
        arms=("rcd_v2",), seeds=(101,), max_items=1, require_qctrl_calib=False,
    )
    max2_tasks = build_rcd_v2_tasks(
        root=ROOT, out_root=tmp_path / "max2", stage="dev_core", models=("dream",), datasets=("coverageqa",),
        arms=("rcd_v2",), seeds=(101,), max_items=2, require_qctrl_calib=False,
    )
    od_m2 = Path(max2_tasks[0]["out_dir"])
    monkeypatch.setattr(sys, "argv", list(max1_tasks[0]["cmd"][2:]))
    run_benchmark_mod.main()
    assert len((od_m2 / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    monkeypatch.setattr(sys, "argv", list(max2_tasks[0]["cmd"][2:]))
    run_benchmark_mod.main()
    ok_m2, reason_m2 = validate_v2_task_complete(
        od_m2, max2_tasks[0]["expected_ids"], expected_cfg=max2_tasks[0]["expected_cfg"], k_draws=8
    )
    assert ok_m2, reason_m2
    assert len((od_m2 / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 2

    # (d) P1.9: --rcd-v2-enable rejects non-DEV split inside run_benchmark directly
    monkeypatch.setattr(
        sys, "argv",
        ["run_benchmark.py", "--model", "GSAI-ML/LLaDA-8B-Instruct", "--arch", "llada",
         "--datasets", "coverageqa", "--split", "val_unseen", "--alg", "strict_tpp",
         "--rcd-v2-enable", "--out-dir", str(tmp_path / "blocked")],
    )
    with pytest.raises(PermissionError):
        run_benchmark_mod.main()


def _write_synthetic_dev_tree(
    root: Path,
    dev_root: Path,
    *,
    uncert_cell: bool = False,
    missing_one: bool = False,
    qctrl_pass: bool = True,
    zero_f2_eligible: bool = False,
    f2_fork_acc_fail: bool = False,
) -> None:
    from scripts.run_benchmark import compute_file_sha256

    v2_hash = RCDv2Config().config_hash()
    f0_dir = dev_root / "f0_replay"
    f2_dir = dev_root / "f2_forks"
    f0_dir.mkdir(parents=True, exist_ok=True)
    f2_dir.mkdir(parents=True, exist_ok=True)

    cov_items = load_dev_split_items(root, "coverageqa", "pilot")
    inf_items = load_dev_split_items(root, "infinity_chat100", "pilot")
    sh_items = load_dev_split_items(root, "short_suite", "short_suite")
    src_pids_by_ds = {
        "coverageqa": [str(it["id"]) for it in cov_items],
        "infinity_chat100": [str(it["id"]) for it in inf_items],
    }

    calib = {
        "rcd_v2_version": "0.1",
        "rcd_v2_config_hash": v2_hash,
        "split": "pilot",
        "seed": 101,
        "k_draws": 2,
        "is_smoke": False,
        "uncertified_steps": 0,
        "role_table_hashes": {"dream": "rhash_dream", "llada": "rhash_llada"},
        "all_model_task_matching_pass": qctrl_pass,
        "by_model_task": {
            f"{m}/{d}": {
                "tau_prime": 0.155,
                "lam_prime": 18.0,
                "n_states": 40,
                "target_kl": 0.02,
                "achieved_kl": 0.02 if qctrl_pass else 0.05,
                "residual_kl": 0.0 if qctrl_pass else 0.03,
                "kl_pass": qctrl_pass,
                "target_rbar": 0.05,
                "achieved_rbar": 0.05,
                "residual_rbar": 0.0,
                "rbar_pass": True,
                "residual_rexact": 0.0,
                "matching_pass": qctrl_pass,
            }
            for m in ("dream", "llada")
            for d in ("coverageqa", "infinity_chat100")
        },
    }
    (f0_dir / "q_ctrl_v2_calibration.json").write_text(json.dumps(calib), encoding="utf-8")

    manifest_entries: dict[str, dict] = {}
    for m in ("dream", "llada"):
        rhash = f"rhash_{m}"
        for ds, dt in (("coverageqa", "covqa"), ("infinity_chat100", "infchat")):
            cp = f0_dir / f"{m}_{dt}_s101_v2_cache.pt"
            src_pids = sorted(src_pids_by_ds[ds])
            fake_states = [{"prompt_id": pid, "step_idx": 0} for pid in src_pids[:2]]
            torch.save(
                {
                    "rcd_v2_version": "0.1",
                    "config_hash": v2_hash,
                    "role_table_hash": rhash,
                    "source_prompt_ids": src_pids,
                    "n_states": len(fake_states),
                    "states": fake_states,
                },
                cp,
            )
            csha = compute_file_sha256(cp)
            manifest_entries[f"{m}/{ds}"] = {
                "cache_file": cp.name,
                "cache_sha256": csha,
                "n_states": len(fake_states),
                "config_hash": v2_hash,
                "role_table_hash": rhash,
                "source_prompt_ids": src_pids,
            }
            (f0_dir / f"{m}_{dt}_s101_v2_replay.json").write_text(
                json.dumps({
                    "rcd_v2_config_hash": v2_hash,
                    "role_table_hash": rhash,
                    "split": "pilot",
                    "seed": 101,
                    "k_draws": 2,
                    "is_smoke": False,
                    "source_prompt_ids": src_pids,
                    "cache_file": cp.name,
                    "cache_sha256": csha,
                    "cache_n_states": len(fake_states),
                    "n_row_steps_det_pl15": 120,
                    "n_row_steps_p_prefix": 60,
                    "uncertified_steps": 0,
                    "calib_provenance": {
                        "ref_policies": ["strict_det", "strict_pl15"],
                        "ref_policy_counts": {"strict_det": 20, "strict_pl15": 20},
                    },
                    "det_pl15_diagnostics": {
                        "n_row_steps": 120,
                        "traj_activation_rate": 0.4,
                        "mean_first_act_step": 1.5,
                        "active_means": {},
                        "active_binding_rates": {},
                        "by_phase": {ph: {"n_steps": 40, "n_active": 4} for ph in ("early", "mid", "late")},
                    },
                    "p_prefix_theorem4": {
                        "n_row_steps": 60,
                        "n_trajectories": 60,
                        "traj_activation_rate": 0.35,
                        "mean_first_act_tv_all_traj": 0.04,
                    },
                }),
                encoding="utf-8",
            )
    (f0_dir / "f0_cache_manifest.json").write_text(
        json.dumps({"rcd_v2_config_hash": v2_hash, "split": "pilot", "seed": 101, "k_draws": 2, "entries": manifest_entries}),
        encoding="utf-8",
    )

    for m in ("dream", "llada"):
        forks = []
        inelig = []
        if zero_f2_eligible:
            inelig = [{"prompt_id": str(it["id"]), "steps_checked": 8, "max_V_free_in_window": 0.001, "max_V_lower_in_window": 0.0, "skip_reasons": ["wg_bound_below_gamma"] * 8} for it in cov_items]
        else:
            for idx_p, it in enumerate(cov_items):
                a0 = it["answers"][0][0]
                a1 = it["answers"][1][0] if len(it["answers"]) > 1 else a0
                for d in range(8):
                    txt_b = a0
                    if f2_fork_acc_fail:
                        txt_a = "INCORRECT_GIBBERISH"
                    else:
                        txt_a = a1 if (idx_p + d) % 2 == 0 else a0
                    forks.append({
                        "prompt_id": str(it["id"]),
                        "prefix_mode": "strict_det",
                        "step": 0,
                        "draw": d,
                        "arm_a": {"lead_slot": 1, "slots": [1], "raw_text": txt_a, "text": txt_a, "gen_ids": [1]},
                        "arm_b": {"lead_slot": 0, "slots": [0], "raw_text": txt_b, "text": txt_b, "gen_ids": [0]},
                        "reference": {"lead_slot": 0, "slots": [0], "raw_text": a0, "text": a0, "gen_ids": [0]},
                        "neg_ctrl_raw_text": txt_b,
                        "neg_ctrl_text": txt_b,
                    })
        (f2_dir / f"{m}_covqa_v2_s303_forks.json").write_text(
            json.dumps({
                "rcd_v2_config_hash": v2_hash,
                "split": "pilot",
                "is_smoke": False,
                "prefix_mode": "strict_det",
                "steps": 32,
                "max_new_tokens": 64,
                "seed": 303,
                "k_draws": 8,
                "source_prompt_ids": src_pids_by_ds["coverageqa"],
                "n_prompts_total": len(cov_items),
                "n_eligible_prompts": len(cov_items) - len(inelig),
                "n_ineligible_prompts": len(inelig),
                "uncertified_probe_steps": 0,
                "uncertified_arm_a_steps": 0,
                "negative_control": {"n_pairs": len(forks), "all_exact_match": True},
                "ineligible_prompts": inelig,
                "forks": forks,
            }),
            encoding="utf-8",
        )

    all_tasks = build_rcd_v2_tasks(root=root, out_root=dev_root, stage="dev_main", require_qctrl_calib=True) + build_rcd_v2_tasks(
        root=root, out_root=dev_root, stage="dev_ablation", require_qctrl_calib=True
    )
    item_maps = {
        "coverageqa": {str(r["id"]): r for r in cov_items},
        "infinity_chat100": {str(r["id"]): r for r in inf_items},
        "short_suite": {str(r["id"]): r for r in sh_items},
    }

    for idx_t, t in enumerate(all_tasks):
        if missing_one and idx_t == 0:
            continue
        od = Path(t["out_dir"])
        od.mkdir(parents=True, exist_ok=True)
        cfg = t["expected_cfg"]
        (od / "config_manifest.json").write_text(
            json.dumps({"config_hash": cfg["config_hash"], "execution_manifest": cfg["execution_manifest"]}),
            encoding="utf-8",
        )
        rm = {
            "config_hash": cfg["config_hash"],
            "execution_manifest": cfg["execution_manifest"],
            "total_items": len(t["expected_ids"]),
            "model": cfg["model"],
            "arch": cfg["arch"],
            "precision": cfg["precision"],
            "split": cfg["split"],
            "k": 8,
            "seed": cfg["seed"],
            "steps": cfg["steps"],
            "max_new_tokens": cfg["max_new_tokens"],
            "rcd_v2_enable": cfg["rcd_v2_enable"],
            "rcd_v2_config": cfg["rcd_v2_config"],
            "mean_nfe": float(cfg["steps"]),
            "run_sec": 10.0,
            "peak_vram_gb": 16.0,
        }
        (od / "run_meta.json").write_text(json.dumps(rm), encoding="utf-8")
        (od / "acceptance_summary.json").write_text(json.dumps({"n_steps": 10, "n_displacement_steps": 1}), encoding="utf-8")
        if cfg["require_s2_sidecar"]:
            is_bad_unc = uncert_cell and t["arm"] == "rcd_v2" and t["family"] == "dream" and t["dataset"] == "coverageqa" and t["seed"] == 101
            s2 = {
                "telemetry_type": "rcd_v2" if cfg["rcd_v2_enable"] else ("rcd" if cfg["rcd_enable"] else "rac"),
                "rcd_v2_config_hash": cfg["rcd_v2_config_hash"],
                "rcd_v2_n_trajectories": len(t["expected_ids"]) * 8,
                "n_steps": 10,
                "rcd_v2_uncertified_steps": 1 if is_bad_unc else 0,
                "rcd_v2_traj_activation_rate": 0.4,
                "rcd_v2_mean_first_act_step": 1.2,
                "rcd_v2_mean_kl_vs_cp": 0.02,
                "rcd_v2_mean_exp_rbar": 0.05,
                "rcd_mean_kl_vs_cp": 0.019 if t["arm"] == "q_ctrl_v2" else 0.0,
                "expected_r": 0.05,
                "policy_kl_vs_q0": 0.0 if t["arm"] == "q_ctrl_v2" else 0.02,
                "by_phase": {
                    ph: {
                        "n_steps": 10,
                        "expected_r": 0.05,
                        "policy_kl_vs_q0": 0.0 if t["arm"] == "q_ctrl_v2" else 0.02,
                        "rcd_mean_kl_vs_cp": 0.019 if t["arm"] == "q_ctrl_v2" else 0.0,
                        "rcd_v2_mean_kl_vs_cp": 0.02,
                    }
                    for ph in ("early", "mid", "late")
                },
            }
            (od / "stage2_telemetry.json").write_text(json.dumps(s2), encoding="utf-8")

        lines = []
        for qi, qid in enumerate(t["expected_ids"]):
            if t["dataset"] == "coverageqa":
                ans = item_maps["coverageqa"][qid]["answers"]
                a0 = ans[0][0]
                a1 = ans[1][0] if len(ans) > 1 else a0
                preds = ([a0, a1] * 4) if t["arm"] == "rcd_v2" else [a0] * 8
            elif t["dataset"] == "infinity_chat100":
                if qi == 0:
                    preds = ["Bad"] * 7 + [f"Valid unique response topic alpha {t['arm']} {t['seed']}"]
                elif t["arm"] == "rcd_v2":
                    preds = [f"Diverse detailed explanation variant {i} about concept {qi} with unique words {i*17}" for i in range(8)]
                else:
                    preds = [f"Standard response about concept {qi} repeated structure {i%2}" for i in range(8)]
            else:
                preds = ["Yes."] * 8
            lines.append(json.dumps({"id": qid, "dataset": t["dataset"], "predictions": preds}))
        (od / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_analyzer_complete_uncertified_missing_leakage_and_qctrl_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.analyze_rcd_v2 as analyze_mod

    dev_ok = tmp_path / "ok"
    _write_synthetic_dev_tree(ROOT, dev_ok, uncert_cell=False, missing_one=False, qctrl_pass=True)

    # 1. Production COMPLETED path (with BGE embedder mocked as deterministic hash embedder)
    monkeypatch.setattr(analyze_mod, "_load_bge_embedder_offline_first", lambda _r, _dev: (analyze_mod._make_hash_mock_embedder(), None))
    res_ok = analyze_mod.analyze_rcd_v2_dev(root=ROOT, results_root=dev_ok, embedder_mode="bge")
    assert res_ok["process_status"] == "COMPLETED"
    assert res_ok["production_verdict_allowed"] is True
    assert res_ok["completeness"]["main_valid"] == 88
    assert res_ok["completeness"]["ablation_valid"] == 48
    assert res_ok["completeness"]["required_endpoints_complete"] is True
    assert res_ok["decisions"]["A"]["family_a_n_tests"] == 2
    assert res_ok["decisions"]["B"]["family_b_n_tests"] == 10
    assert len(res_ok["decisions"]["C"]["family_c_18_tests"]) == 18
    assert res_ok["decisions"]["B"]["role_specificity_matching_eligible"] is True
    # P1.3: Q_ctrl rollout KL must read rcd_mean_kl_vs_cp (0.019), NOT policy_kl_vs_q0 (0.0)!
    assert abs(res_ok["f0_summary"]["rollout_qctrl_matching"]["dream/coverageqa"]["qctrl_mean_kl_vs_cp"] - 0.019) < 1e-6
    c_inf = res_ok["contrasts_v2_minus_ref"]["infchat"]["dream"]["b2_m3_rac318"]
    assert c_inf["n_prompt_seeds_excluded"] > 0
    assert c_inf["svp_decomp_identity_err"] < 1e-10
    assert res_ok["ablations"]["interactions_2x2"]["dream"]["covqa_equal_hit_m4"]["n"] == 30

    # 2. P1.5: hash_mock / subset filters mark DIAGNOSTIC_ONLY & suppress production verdicts
    res_diag = analyze_mod.analyze_rcd_v2_dev(root=ROOT, results_root=dev_ok, embedder_mode="hash_mock")
    assert res_diag["process_status"] == "DIAGNOSTIC_ONLY"
    assert res_diag["production_verdict_allowed"] is False
    assert res_diag["exit_code_strict"] == 4

    # 3. Q_ctrl mismatch gates role_specificity_matching_eligible
    dev_qc = tmp_path / "qc_fail"
    _write_synthetic_dev_tree(ROOT, dev_qc, qctrl_pass=False)
    res_qc = analyze_mod.analyze_rcd_v2_dev(root=ROOT, results_root=dev_qc, embedder_mode="bge")
    assert res_qc["process_status"] == "COMPLETED"
    assert res_qc["decisions"]["B"]["role_specificity_matching_eligible"] is False
    assert res_qc["decisions"]["B"]["identification_limitation_note"] is not None

    # 4. P1.6: F2 fork NI accuracy failure does NOT fail rollout b1_ni_accuracy_all_pass
    dev_f2_ni = tmp_path / "f2_ni"
    _write_synthetic_dev_tree(ROOT, dev_f2_ni, f2_fork_acc_fail=True)
    res_f2_ni = analyze_mod.analyze_rcd_v2_dev(root=ROOT, results_root=dev_f2_ni, embedder_mode="bge")
    assert res_f2_ni["decisions"]["B"]["b1_ni_accuracy_all_pass"] is True
    assert res_f2_ni["decisions"]["B"]["b1_fork_ni_diagnostic_all_pass"] is False

    # 5. P0.4 + P2.6: Zero eligible F2 prompts -> INCOMPLETE + exit 3 + strict JSON (no literal NaN)
    dev_zero_f2 = tmp_path / "zero_f2"
    _write_synthetic_dev_tree(ROOT, dev_zero_f2, zero_f2_eligible=True)
    proc_z = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_rcd_v2.py"), "--results-root", str(dev_zero_f2), "--models", "dream", "--embedder-mode", "hash_mock"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_z.returncode == 3
    raw_z_json = (dev_zero_f2 / "rcd_v2_dev_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_z_json
    parsed_z = json.loads(raw_z_json)
    assert parsed_z["completeness"]["required_endpoints_complete"] is False

    # 6. P2.5: --archive-mode passes when .pt removed if f0_cache_manifest.json is intact
    dev_arch = tmp_path / "arch"
    _write_synthetic_dev_tree(ROOT, dev_arch)
    for pt_f in (dev_arch / "f0_replay").glob("*.pt"):
        pt_f.unlink()
    assert validate_f0_complete(dev_arch, root=ROOT, expected_config_hash=RCDv2Config().config_hash())[0] is False
    assert validate_f0_complete(dev_arch, root=ROOT, expected_config_hash=RCDv2Config().config_hash(), archive_mode=True)[0] is True

    # 7. Missing cell -> INCOMPLETE + non-zero CLI exit
    dev_miss = tmp_path / "missing"
    _write_synthetic_dev_tree(ROOT, dev_miss, missing_one=True)
    proc_m = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_rcd_v2.py"), "--results-root", str(dev_miss), "--embedder-mode", "hash_mock"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_m.returncode != 0
    assert json.loads((dev_miss / "rcd_v2_dev_summary.json").read_text())["completeness"]["main_valid"] == 87

    # 8. Uncertified step -> non-zero CLI exit 3 EVEN with --allow-incomplete!
    dev_unc = tmp_path / "uncert"
    _write_synthetic_dev_tree(ROOT, dev_unc, uncert_cell=True)
    proc_u = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_rcd_v2.py"), "--results-root", str(dev_unc), "--embedder-mode", "hash_mock", "--allow-incomplete"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_u.returncode == 3

    # 9. P1.9 Leakage detection: val_unseen ID in F2 ineligible_prompts / F0 source_prompt_ids / predictions -> exit 2
    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    val_id = manifest["splits"]["coverageqa"]["val_unseen"][0]
    fk_p_ok = dev_ok / "f2_forks" / "dream_covqa_v2_s303_forks.json"
    fk_obj_ok = json.loads(fk_p_ok.read_text(encoding="utf-8"))
    fk_obj_ok["ineligible_prompts"].append({"prompt_id": val_id})
    fk_p_ok.write_text(json.dumps(fk_obj_ok), encoding="utf-8")
    proc_l = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_rcd_v2.py"), "--results-root", str(dev_ok), "--embedder-mode", "hash_mock", "--allow-incomplete"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_l.returncode == 2


def test_overnight_launcher_lock_detach_resume_incomplete_and_package(tmp_path: Path) -> None:
    # Build tiny mock audit/runner/analyzer scripts that record calls & exercise real bash launcher lock/detach/retry/resume
    mock_bin = tmp_path / "mocks"
    mock_bin.mkdir()
    calls_log = tmp_path / "calls.txt"
    fail_flag = tmp_path / "fail_controls_once"
    fail_smoke = tmp_path / "fail_smoke"
    incomp_flag = tmp_path / "force_incomplete"

    (mock_bin / "audit.py").write_text(
        f"from pathlib import Path\nPath({str(calls_log)!r}).open('a').write('audit\\n')\nprint('audit ok')\n",
        encoding="utf-8",
    )
    (mock_bin / "runner.py").write_text(
        f"""import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--stage', required=True)
p.add_argument('--out-root', type=Path, default=None)
p.add_argument('--models', default='')
p.add_argument('--skip-if-valid', action='store_true')
args, _ = p.parse_known_args()
Path({str(calls_log)!r}).open('a').write(f'runner:{{args.stage}}:{{args.models}}\\n')
import time; time.sleep(0.15)
if args.stage == 'smoke_check' and Path({str(fail_smoke)!r}).exists():
    raise SystemExit(1)
if args.stage == 'dev_controls_base' and Path({str(fail_flag)!r}).exists():
    raise SystemExit(1)
if args.stage == 'smoke_check' and args.out_root:
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / 'smoke_summary.json').write_text('{{"is_smoke": true}}')
if args.out_root and args.stage not in ('preflight', 'smoke_check'):
    (args.out_root / 'rollout' / 'cell1' / 'trajectories').mkdir(parents=True, exist_ok=True)
    (args.out_root / 'rollout' / 'cell1' / 'trajectories' / 'heavy.npz').write_bytes(b'NO')
    (args.out_root / 'rollout' / 'cell1' / 'run_meta.json').write_text('{{"ok": true}}')
    (args.out_root / 'rollout' / 'cell1' / 'predictions.jsonl').write_text('{{"id":"1"}}\\n')
print('done', args.stage)
""",
        encoding="utf-8",
    )
    (mock_bin / "analyzer.py").write_text(
        f"""import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('--results-root', type=Path, required=True)
p.add_argument('--allow-incomplete', action='store_true')
args, _ = p.parse_known_args()
Path({str(calls_log)!r}).open('a').write(f'analyze:allow={{args.allow_incomplete}}\\n')
args.results_root.mkdir(parents=True, exist_ok=True)
(args.results_root / 'RCD_V2_DEV_REPORT.md').write_text('# mock report\\n')
(args.results_root / 'rcd_v2_dev_summary.json').write_text('{{"process_status":"COMPLETED"}}')
if (not args.allow_incomplete) and Path({str(incomp_flag)!r}).exists():
    raise SystemExit(3)
""",
        encoding="utf-8",
    )

    launcher = ROOT / "scripts" / "overnight_rcd_v2.sh"
    base_env = dict(os.environ)
    base_env.update({
        "RCD_V2_PYTHON": sys.executable,
        "RCD_V2_AUDIT_PY": str(mock_bin / "audit.py"),
        "RCD_V2_RUNNER_PY": str(mock_bin / "runner.py"),
        "RCD_V2_ANALYZER_PY": str(mock_bin / "analyzer.py"),
        "RCD_V2_RETRY_SLEEP": "0",
        "RCD_V2_MIN_KB": "1024",
        "RCD_V2_SKIP_ABLATIONS": "1",
    })

    # Case 1: smoke failure stops BEFORE F0 or rollout!
    base1 = tmp_path / "run_smoke_fail"
    env1 = dict(base_env, RCD_V2_BASE_DIR=str(base1))
    fail_smoke.touch()
    p1 = subprocess.run(["bash", str(launcher)], cwd=str(ROOT), env=env1, capture_output=True, text=True)
    assert p1.returncode == 0
    assert "[RCD_V2_OVERNIGHT_STARTED]" in p1.stdout
    for _ in range(100):
        st = json.loads((base1 / "state.json").read_text())
        if st["phase"] in ("ABORTED_SMOKE", "FAILED_OR_INCOMPLETE", "DEV_COMPLETED"):
            break
        time.sleep(0.05)
    assert json.loads((base1 / "state.json").read_text())["phase"] == "ABORTED_SMOKE"
    assert "runner:f0:" not in calls_log.read_text()
    fail_smoke.unlink()

    # Case 2: fail mid-run -> live lock check -> retry -> FAILED_OR_INCOMPLETE -> clear failure & resume -> DEV_COMPLETED + compact bundle
    calls_log.unlink()
    base2 = tmp_path / "run_full"
    env2 = dict(base_env, RCD_V2_BASE_DIR=str(base2))
    fail_flag.touch()
    incomp_flag.touch()
    p2 = subprocess.run(["bash", str(launcher)], cwd=str(ROOT), env=env2, capture_output=True, text=True)
    assert p2.returncode == 0
    assert "[RCD_V2_OVERNIGHT_STARTED]" in p2.stdout

    # While active, second launch MUST fail lock contention & status reports LOCK HELD
    p_dup = subprocess.run(["bash", str(launcher)], cwd=str(ROOT), env=env2, capture_output=True, text=True)
    assert p_dup.returncode == 1
    assert "Already running" in p_dup.stderr
    p_stat = subprocess.run(["bash", str(launcher), "status"], cwd=str(ROOT), env=env2, capture_output=True, text=True)
    assert p_stat.returncode == 0

    for _ in range(200):
        st = json.loads((base2 / "state.json").read_text())
        if st["phase"] in ("FAILED_OR_INCOMPLETE", "DEV_COMPLETED"):
            break
        time.sleep(0.05)
    st2 = json.loads((base2 / "state.json").read_text())
    assert st2["phase"] == "FAILED_OR_INCOMPLETE"
    assert "dev_controls_base" in st2["failed_jobs"]
    assert "dev_core" in st2["completed_jobs"]  # continued independent jobs!
    assert "dev_qctrl" in st2["completed_jobs"]
    assert "analyze_final" in st2["failed_jobs"]  # non-zero INCOMPLETE detected

    for _ in range(40):
        st_chk = subprocess.run(["bash", str(launcher), "status"], cwd=str(ROOT), env=env2, capture_output=True, text=True)
        if "LOCK_STATE: STOPPED (unlocked)" in st_chk.stdout:
            break
        time.sleep(0.05)

    # Resume cleanly
    fail_flag.unlink()
    incomp_flag.unlink()
    p3 = subprocess.run(["bash", str(launcher)], cwd=str(ROOT), env=env2, capture_output=True, text=True)
    assert p3.returncode == 0
    for _ in range(200):
        st = json.loads((base2 / "state.json").read_text())
        if st["phase"] in ("FAILED_OR_INCOMPLETE", "DEV_COMPLETED"):
            break
        time.sleep(0.05)
    assert json.loads((base2 / "state.json").read_text())["phase"] == "DEV_COMPLETED"

    # Bundle exists, includes report/meta/predictions & final archived state, excludes heavy .npz
    bundle = base2 / "rcd_v2_dev_results_bundle.tar.gz"
    assert bundle.exists()
    with tarfile.open(bundle, "r:gz") as tf:
        names = tf.getnames()
        sf = tf.extractfile("state.json")
        assert sf is not None
        archived_state = json.loads(sf.read().decode("utf-8"))
    assert archived_state["phase"] == "DEV_COMPLETED"
    assert "dev/RCD_V2_DEV_REPORT.md" in names
    assert "dev/rollout/cell1/run_meta.json" in names
    assert not any(n.endswith(".npz") for n in names)


def test_preflight_f0_f2_validators_and_disabled_hash_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.run_rcd_v2_b200 import run_preflight, validate_f0_complete, validate_f2_complete

    # 1. CPU preflight checks split manifest, short24, and synthetic smoke check (T6 / P0.1)
    pf = run_preflight(ROOT, None, tmp_path / "no_models", main_python=sys.executable, allow_cpu_preflight=True, run_math_audit=False)
    assert pf["dev_counts"] == {"coverageqa": 30, "infinity_chat100": 30, "short_suite": 24}
    syn = _run_synthetic_activation_check("cpu")
    assert syn["row0_activated"] and syn["row1_blocked_by_used"] and syn["row2_zero_score_inactive"]

    # 2. F0 / F2 strict validators accept complete artifacts and reject mutations (T5 / P0.3)
    dev_d = tmp_path / "dev"
    _write_synthetic_dev_tree(ROOT, dev_d)
    assert validate_f0_complete(dev_d, root=ROOT, expected_config_hash=RCDv2Config().config_hash())[0] is True
    assert validate_f2_complete(dev_d, root=ROOT, expected_config_hash=RCDv2Config().config_hash())[0] is True

    # Mutate F0 cache bytes -> rejected by SHA-256 / torch.load check
    pt_p = dev_d / "f0_replay" / "dream_covqa_s101_v2_cache.pt"
    orig_pt_bytes = pt_p.read_bytes()
    pt_p.write_bytes(b"corrupted")
    assert validate_f0_complete(dev_d, root=ROOT, expected_config_hash=RCDv2Config().config_hash())[0] is False
    pt_p.write_bytes(orig_pt_bytes)
    assert validate_f0_complete(dev_d, root=ROOT, expected_config_hash=RCDv2Config().config_hash())[0] is True

    cal_p = dev_d / "f0_replay" / "q_ctrl_v2_calibration.json"
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    cal["is_smoke"] = True
    cal_p.write_text(json.dumps(cal), encoding="utf-8")
    assert validate_f0_complete(dev_d, root=ROOT, expected_config_hash=RCDv2Config().config_hash())[0] is False

    # F2 mutations: prefix_mode, missing draw 7, neg_ctrl
    fk_p = dev_d / "f2_forks" / "dream_covqa_v2_s303_forks.json"
    fk = json.loads(fk_p.read_text(encoding="utf-8"))
    fk_bad_pref = json.loads(json.dumps(fk))
    fk_bad_pref["prefix_mode"] = "p"
    fk_p.write_text(json.dumps(fk_bad_pref), encoding="utf-8")
    assert validate_f2_complete(dev_d, root=ROOT, models=("dream",), expected_config_hash=RCDv2Config().config_hash())[0] is False

    fk_bad_draw = json.loads(json.dumps(fk))
    fk_bad_draw["forks"] = [r for r in fk_bad_draw["forks"] if not (r["prompt_id"] == fk_bad_draw["forks"][0]["prompt_id"] and r["draw"] == 7)]
    fk_bad_draw["negative_control"]["n_pairs"] = len(fk_bad_draw["forks"])
    fk_p.write_text(json.dumps(fk_bad_draw), encoding="utf-8")
    assert validate_f2_complete(dev_d, root=ROOT, models=("dream",), expected_config_hash=RCDv2Config().config_hash())[0] is False

    fk["negative_control"]["all_exact_match"] = False
    fk_p.write_text(json.dumps(fk), encoding="utf-8")
    assert validate_f2_complete(dev_d, root=ROOT, models=("dream",), expected_config_hash=RCDv2Config().config_hash())[0] is False

    # 3. rcd_v2_disabled hash parity through run_benchmark
    def _dummy_load(model_arg, proto, **kw):
        return _ForkMockModel(), _FakeTokenizer()

    def _dummy_gen(*args, **kwargs):
        bsz = len(args[2]) if len(args) > 2 else len(kwargs["prompts"])
        max_new = kwargs["max_new_tokens"]
        return {
            "sequences": torch.zeros((bsz, 3 + max_new), dtype=torch.long),
            "gen_ids": torch.ones((bsz, max_new), dtype=torch.long),
            "texts": ["Paris"] * bsz,
            "prompt_len": 3,
            "step_mask_entropy": torch.zeros((bsz, 4)),
            "unmask_steps": torch.zeros((bsz, max_new), dtype=torch.long),
            "unmask_probs": torch.ones((bsz, max_new)),
            "nfe": kwargs["steps"],
            "candidate_acceptance_summary": {
                "n_displacement_steps": 1, "local_displacement_dt": 0.0,
                "local_displacement_dt_content": 0.0, "local_displacement_dt_stop": 0.0,
                "n_content_cond_steps": 0, "sel_stop_budget_share": 0.0,
                "det_stop_budget_share": 0.0, "by_phase": {}, "bins": [],
            },
            "stage2_telemetry": {
                "telemetry_type": "rcd_v2",
                "rcd_v2_version": "0.1",
                "rcd_v2_config_hash": kwargs["rcd_v2_config"].config_hash(),
                "rcd_v2_n_trajectories": bsz,
                "n_steps": 1,
                "rcd_v2_uncertified_steps": 0,
                "by_phase": {},
            },
        }

    monkeypatch.setattr(run_benchmark_mod, "load_model_and_tokenizer", _dummy_load)
    monkeypatch.setattr(run_benchmark_mod, "unload_model", lambda m: None)
    monkeypatch.setattr(run_benchmark_mod, "generate_dream_batch", _dummy_gen)

    dis_tasks = build_rcd_v2_tasks(
        root=ROOT, out_root=tmp_path / "dis", stage="dev_core", models=("dream",), datasets=("coverageqa",),
        arms=("rcd_v2_disabled",), seeds=(101,), max_items=1, require_qctrl_calib=False,
    )
    assert len(dis_tasks) == 1
    monkeypatch.setattr(sys, "argv", list(dis_tasks[0]["cmd"][2:]))
    run_benchmark_mod.main()
    ok, reason = validate_v2_task_complete(
        Path(dis_tasks[0]["out_dir"]), dis_tasks[0]["expected_ids"], expected_cfg=dis_tasks[0]["expected_cfg"], k_draws=8
    )
    assert ok, reason
