"""Contract tests for the 3-account Modal BF16 runner."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import modal_phase_a_bf16 as mod


def test_suite_names_and_uniqueness() -> None:
    all_names: list[str] = []
    for suite_name in ("acc1_dream_qwen", "acc2_llada_llama", "acc3_fm3_popqa_full"):
        tasks = mod.select_suite_tasks(suite_name)
        assert len(tasks) > 0
        names = [t.name for t in tasks]
        assert len(names) == len(set(names))
        all_names.extend(names)
    assert len(all_names) == len(set(all_names))


def test_required_phase_a_contrasts_covered() -> None:
    all_tasks = {
        t.name: t
        for s in ("acc1_dream_qwen", "acc2_llada_llama", "acc3_fm3_popqa_full")
        for t in mod.select_suite_tasks(s)
    }
    required = {
        "dream_base_entropy",
        "dream_inst_entropy",
        "qwen_base_ar",
        "qwen_inst_ar",
        "llada_base_entropy",
        "llada_inst_entropy",
        "llada_inst_semi_ar",
        "llama_base_ar",
        "llama_inst_ar",
        "dream_inst_popqa_full_s64",
        "dream_inst_popqa_full_s16",
        "llada_inst_popqa_full_s64",
        "llada_inst_popqa_full_s16",
        "probe3_dream_entropy_algtemp10",
        "probe3_llada_entropy_algtemp10",
        "probe4_llada_semi_ar_popqa_s16",
    }
    assert required.issubset(set(all_tasks))
    assert all_tasks["probe3_dream_entropy_algtemp10"].isolate_errors is True


def test_command_builder_and_filter() -> None:
    filtered = mod.select_suite_tasks("acc1_dream_qwen", "dream_base_entropy,qwen_inst_ar_t10")
    assert [t.name for t in filtered] == ["dream_base_entropy", "qwen_inst_ar_t10"]
    cmd = filtered[1].to_cmd(Path("/mnt/dc-cache/results/phase_a_bf16/qwen_inst_ar_t10"))
    assert "--precision" in cmd
    assert cmd[cmd.index("--precision") + 1] == "bf16"
    assert "--temperature" in cmd
    assert cmd[cmd.index("--temperature") + 1] == "1.0"

    with pytest.raises(ValueError):
        mod.select_suite_tasks("acc1_dream_qwen", "nonexistent_task")
