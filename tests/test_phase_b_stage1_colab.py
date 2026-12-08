"""Unit tests for Stage 1 Colab runner contracts (Card 1 Matched-Temp + Card 2 Order Control)."""

from __future__ import annotations

from pathlib import Path


def test_stage1_tasks_never_touch_test_unseen() -> None:
    from scripts.run_phase_b_stage1_colab import build_stage_tasks

    root = Path("/content/diffusion_collapse")
    for stage in (
        "smoke",
        "card1_ar_t06",
        "card1_dllm_t10",
        "card1_dllm_base_t10",
        "card2_full_canvas",
        "card2_block_diff",
        "card2_llada_fallback_t050",
        "probe_step1_entropy",
        "probe_llada_order_t10",
        "probe_block_open_val",
    ):
        tasks = build_stage_tasks(root, stage)
        assert tasks, f"Stage {stage} must not be empty"
        for label, cmd, _, tf_ver in tasks:
            joined = " ".join(cmd)
            assert "test_unseen" not in joined, f"{stage}/{label} must never touch test_unseen"
            assert tf_ver in ("4.52.4", "4.57.6")


def test_card1_matched_temperature_contracts() -> None:
    from scripts.run_phase_b_stage1_colab import build_stage_tasks

    root = Path("/content/diffusion_collapse")
    ar_tasks = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "card1_ar_t06")}
    assert len(ar_tasks) == 8
    for label, (cmd, tf_ver) in ar_tasks.items():
        assert tf_ver == "4.57.6"
        assert cmd[cmd.index("--temperature") + 1] == "0.6", f"{label} must run at T=0.6"
        assert cmd[cmd.index("--arch") + 1] == "ar"

    dllm_tasks = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "card1_dllm_t10")}
    assert len(dllm_tasks) == 10
    assert "val_dream_base_c00_thalf_t10" in dllm_tasks
    assert "val_llada_base_c00_thalf_t10" in dllm_tasks
    for label, (cmd, tf_ver) in dllm_tasks.items():
        assert tf_ver == "4.57.6"
        assert cmd[cmd.index("--temperature") + 1] == "1.0", f"{label} must run at T=1.0"
        assert cmd[cmd.index("--steps-ratio") + 1] == "0.5"
        assert cmd[cmd.index("--alg") + 1] == "maskgit_plus"
        if "_c10_" in label:
            assert cmd[cmd.index("--eoser-min-gamma") + 1] == "0.4"
        else:
            assert "--eoser-min-gamma" not in cmd

    base_tasks = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "card1_dllm_base_t10")}
    assert len(base_tasks) == 2
    for label, (cmd, _) in base_tasks.items():
        assert cmd[cmd.index("--open-prompt-mode") + 1] == "unified_fewshot"

    fb_tasks = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "card2_llada_fallback_t050")}
    assert len(fb_tasks) == 1
    fb_cmd = fb_tasks["order_control_llada_t050"][0]
    assert fb_cmd[fb_cmd.index("--order-temp") + 1] == "0.50"
    assert "phase_b_order_control_t050" in " ".join(fb_cmd)


def test_card2_sdar_and_llada2_transformers_version_pinning() -> None:
    from scripts.run_phase_b_stage1_colab import build_stage_tasks

    root = Path("/content/diffusion_collapse")
    block_tasks = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "card2_block_diff")}
    assert block_tasks["order_control_llada2"][1] == "4.57.6"
    assert block_tasks["order_control_sdar"][1] == "4.52.4"
    assert block_tasks["order_control_eval_all4"][1] == "4.57.6"
    assert "--evaluate-only" in block_tasks["order_control_eval_all4"][0]


def test_wave2_probe_stage_contracts() -> None:
    from scripts.run_phase_b_stage1_colab import build_stage_tasks

    root = Path("/content/diffusion_collapse")
    m0 = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "probe_step1_entropy")}
    assert m0["probe_step1_entropy_457"][1] == "4.57.6"
    assert m0["probe_step1_entropy_sdar"][1] == "4.52.4"

    t10 = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "probe_llada_order_t10")}
    assert t10["order_control_llada_t10"][0][t10["order_control_llada_t10"][0].index("--token-temp") + 1] == "1.0"
    assert "--evaluate-only" in t10["order_control_llada_t10_eval"][0]

    bo = {label: (cmd, tf_ver) for label, cmd, _, tf_ver in build_stage_tasks(root, "probe_block_open_val")}
    assert len(bo) == 16
    assert bo["bo_inf_sdar_ctrl"][1] == "4.52.4"
    assert bo["bo_inf_llada2_ctrl"][1] == "4.57.6"
    assert bo["bo_inf_llada2_order"][0][bo["bo_inf_llada2_order"][0].index("--alg-temp") + 1] == "0.2"
