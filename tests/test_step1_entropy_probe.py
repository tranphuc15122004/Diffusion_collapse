"""Unit tests for Gate M0 unified Step-1 entropy probe (bits, no <eos> dilution)."""

from __future__ import annotations

import pytest
import torch

from scripts.probe_step1_entropy import summarize_step1_logits_entropy


def test_step1_entropy_uniform_and_mask_exclusion() -> None:
    # V=17 with token 16 as mask_token_id -> 16 valid tokens -> log2(16) = 4.0 bits
    logits = torch.zeros((2, 8, 17), dtype=torch.float32)
    logits[:, :, 16] = 50.0  # should be masked to -inf before softmax

    res = summarize_step1_logits_entropy(
        logits,
        mask_token_id=16,
        stop_token_ids=(15,),
        temperatures=(0.6, 1.0),
        top_p=0.95,
    )
    assert res["raw"]["pos0_bits"] == pytest.approx(4.0, abs=1e-4)
    assert res["raw"]["pos0_3_bits"] == pytest.approx(4.0, abs=1e-4)
    assert res["raw"]["non_eos_slots_bits"] == pytest.approx(4.0, abs=1e-4)
    assert res["raw"]["canvas_all_bits"] == pytest.approx(4.0, abs=1e-4)
    assert res["raw"]["pos0_eos_prob"] == pytest.approx(1.0 / 16.0, abs=1e-4)


def test_step1_entropy_eos_dilution_separation() -> None:
    # Canvas L=64: pos 0..1 uniform over 16 non-mask tokens (4.0 bits, non-stop argmax);
    # pos 2..63 strongly peaked on stop token 15 (0.0 bits).
    logits = torch.zeros((1, 64, 17), dtype=torch.float32)
    logits[:, 0:2, 0] = 1e-4  # break tie away from stop token 15 so argmax=0
    logits[:, 2:, 15] = 40.0

    res = summarize_step1_logits_entropy(
        logits,
        mask_token_id=16,
        stop_token_ids=(15,),
        temperatures=(0.6, 1.0),
        top_p=0.95,
    )
    raw = res["raw"]
    assert raw["canvas_all_bits"] == pytest.approx(2.0 * 4.0 / 64.0, abs=1e-3)
    assert raw["pos0_bits"] == pytest.approx(4.0, abs=1e-3)
    assert raw["pos0_3_bits"] == pytest.approx(2.0, abs=1e-3)
    assert raw["non_eos_slots_bits"] == pytest.approx(4.0, abs=1e-3)
    assert raw["frac_eos_argmax"] == pytest.approx(62.0 / 64.0, abs=1e-5)
    assert raw["n_non_eos_slots"] == pytest.approx(2.0, abs=1e-5)


def test_run_probe_for_model_signatures_all_archs(monkeypatch) -> None:
    import types
    import scripts.probe_step1_entropy as probe_mod

    class _DummyTok:
        pad_token_id = 0

        def __call__(self, prompts, return_tensors="pt", padding=True):
            ids = torch.tensor([[1, 2, 3]] * len(prompts), dtype=torch.long)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

    class _DummyModel:
        device = torch.device("cpu")
        config = types.SimpleNamespace(mask_token_id=16)

        def __call__(self, x, *args, **kwargs):
            bsz, seq_len = x.shape
            return types.SimpleNamespace(logits=torch.zeros((bsz, seq_len, 17), dtype=torch.float32))

    monkeypatch.setattr(probe_mod, "load_model_and_tokenizer", lambda *a, **kw: (_DummyModel(), _DummyTok()))
    monkeypatch.setattr(probe_mod, "unload_model", lambda m: None)
    proto = {"models": {}}
    for key, spec in probe_mod.DEFAULT_SPECS.items():
        res = probe_mod.run_probe_for_model(key, spec, ["p1", "p2"], proto)
        assert res["raw"]["pos0_bits"] == pytest.approx(4.0, abs=1e-3)
