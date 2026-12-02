"""TDD tests for Phase A.5+ WS-2 samplers: TPP, EGI, DAEDAL, schedules, and iso-NFE."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.daedal_sampler import generate_daedal_batch
from src.llada_sampler import (
    compute_normalized_selection_entropy,
    compute_step_alg_temp,
    generate_llada_batch,
)
from src.model_loader import generate_dream_batch


class _MockTok:
    def __init__(self, pad_id: int = 62) -> None:
        self.pad_token_id = pad_id

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = torch.tensor([[10, 11, 12, 13]] * len(prompts), dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(f"t{int(t)}" for t in token_ids)


class _CountingLLaDAModel:
    """Synthetic LLaDA model counting forward passes and exposing controllable logits."""

    def __init__(self, custom_gen_logits: torch.Tensor | None = None, vocab: int = 64, mask_id: int = 63) -> None:
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=mask_id, vocab_size=vocab)
        self.vocab = vocab
        self.mask_id = mask_id
        self.custom_gen_logits = custom_gen_logits
        self.calls = 0

    def __call__(self, input_ids, attention_mask=None, use_cache: bool = False):
        self.calls += 1
        bsz, seqlen = input_ids.shape
        if self.custom_gen_logits is not None:
            logits = torch.zeros((bsz, seqlen, self.vocab), dtype=torch.float32)
            gen_len = seqlen - 4
            logits[:, 4:, :] = self.custom_gen_logits[:, :gen_len, :]
        else:
            logits = torch.full((bsz, seqlen, self.vocab), -1.0, dtype=torch.float32)
            for j in range(seqlen):
                logits[:, j, (j * 3 + self.calls) % 30] = 2.5
        logits[..., self.mask_id] = -1e4
        return SimpleNamespace(logits=logits)


class _CountingDreamModel:
    """Synthetic Dream model (with 1-token shifted logits) counting forward passes."""

    def __init__(self, custom_gen_logits: torch.Tensor | None = None, vocab: int = 64, mask_id: int = 63) -> None:
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=mask_id, vocab_size=vocab)
        self.vocab = vocab
        self.mask_id = mask_id
        self.custom_gen_logits = custom_gen_logits
        self.calls = 0

    def __call__(self, input_ids, attention_mask=None, tok_idx=None):
        self.calls += 1
        bsz, seqlen = input_ids.shape
        # Remember Dream shifts logits right by 1 (`logits[:, :-1]` aligns to positions `1..`).
        raw = torch.full((bsz, seqlen, self.vocab), -1.0, dtype=torch.float32)
        if self.custom_gen_logits is not None:
            gen_len = seqlen - 4
            raw[:, 3 : 3 + gen_len, :] = self.custom_gen_logits[:, :gen_len, :]
        else:
            for j in range(seqlen):
                raw[:, j, (j * 5 + self.calls) % 30] = 2.5
        raw[..., self.mask_id] = -1e4
        return SimpleNamespace(logits=raw)


def test_alg_temp_schedules_and_symmetry() -> None:
    T = 16
    base = 1.0
    h2l = [compute_step_alg_temp(base, "high_to_low", s, T) for s in range(T)]
    l2h = [compute_step_alg_temp(base, "low_to_high", s, T) for s in range(T)]
    const = [compute_step_alg_temp(0.5, "constant", s, T) for s in range(T)]
    first = [compute_step_alg_temp(base, "first_step", s, T) for s in range(T)]

    assert h2l[0] == pytest.approx(1.0) and h2l[-1] == pytest.approx(0.0)
    assert l2h[0] == pytest.approx(0.0) and l2h[-1] == pytest.approx(1.0)
    assert h2l == pytest.approx(list(reversed(l2h)))
    assert float(np.mean(h2l)) == pytest.approx(0.5 * base, abs=1e-9)
    assert float(np.mean(l2h)) == pytest.approx(0.5 * base, abs=1e-9)
    assert float(np.mean(const)) == pytest.approx(0.5, abs=1e-9)
    assert first[0] == pytest.approx(1.0) and all(v == 0.0 for v in first[1:])


def test_normalized_selection_entropy_bounds() -> None:
    scores = torch.tensor([1.0, 2.0, 0.5, 3.0], dtype=torch.float32)
    mask = torch.tensor([True, True, True, True])
    assert compute_normalized_selection_entropy(scores, mask, cur_alg_temp=0.0, is_origin=False) == 0.0
    assert compute_normalized_selection_entropy(scores, mask, cur_alg_temp=0.0, is_origin=True) == 1.0
    h_sto = compute_normalized_selection_entropy(scores, mask, cur_alg_temp=1.0, is_origin=False)
    assert 0.0 < h_sto < 1.0
    assert compute_normalized_selection_entropy(scores, torch.tensor([True, False, False, False]), 1.0) == 0.0


def test_tpp_is_select_then_sample_and_egi_starts_high_entropy() -> None:
    # Pos 0: sharp unimodal distribution (max_prob high, entropy very low)
    # Pos 2: flat uniform over first 10 tokens (max_prob low, entropy highest)
    # Pos 1 & 3: medium entropy
    gen_logits = torch.full((1, 4, 64), -20.0, dtype=torch.float32)
    gen_logits[0, 0, 5] = 8.0
    gen_logits[0, 0, 6] = -2.0
    gen_logits[0, 1, 7] = 2.0
    gen_logits[0, 1, 8] = 1.0
    gen_logits[0, 2, :10] = 0.0  # highest entropy at pos 2!
    gen_logits[0, 3, 9] = 3.0
    gen_logits[0, 3, 10] = 1.0

    # TPP at step 1 picks pos 0 (highest max_prob), completely independent of sampled x0
    m_tpp = _CountingLLaDAModel(custom_gen_logits=gen_logits)
    out_tpp = generate_llada_batch(
        m_tpp, _MockTok(), ["hi"], max_new_tokens=4, steps=4, alg="tpp",
        temperature=0.6, top_p=0.95, alg_temp=0.0, seed=7, mask_token_id=63,
    )
    assert m_tpp.calls == 4
    assert int(out_tpp["unmask_steps"][0, 0].item()) == 1

    # EGI at step 1 picks pos 2 (highest entropy), then step 2 transitions to TPP (pos 0)!
    m_egi = _CountingLLaDAModel(custom_gen_logits=gen_logits)
    out_egi = generate_llada_batch(
        m_egi, _MockTok(), ["hi"], max_new_tokens=4, steps=4, alg="egi",
        temperature=0.6, top_p=0.95, alg_temp=0.0, seed=7, mask_token_id=63,
    )
    assert m_egi.calls == 4
    assert int(out_egi["unmask_steps"][0, 2].item()) == 1
    assert int(out_egi["unmask_steps"][0, 0].item()) == 2

    # Same verification on Dream custom loop! (eps=0.0 transfers 1 token/step at steps=4, max_new=4)
    d_tpp = _CountingDreamModel(custom_gen_logits=gen_logits)
    out_d_tpp = generate_dream_batch(
        d_tpp, _MockTok(), ["hi"], max_new_tokens=4, steps=4, alg="tpp",
        temperature=0.6, top_p=0.95, alg_temp=0.0, eps=0.0, seed=7,
    )
    assert d_tpp.calls == 4
    assert int(out_d_tpp["unmask_steps"][0, 0].item()) == 1

    # Also test default Dream eps=1e-3 where step 1 can transfer 0 tokens: EGI initializes on first active step!
    d_egi = _CountingDreamModel(custom_gen_logits=gen_logits)
    out_d_egi = generate_dream_batch(
        d_egi, _MockTok(), ["hi"], max_new_tokens=4, steps=4, alg="egi",
        temperature=0.6, top_p=0.95, alg_temp=0.0, eps=1e-3, seed=7,
    )
    assert d_egi.calls == 4
    first_active_step = int(out_d_egi["unmask_steps"][0].min().item())
    assert int(out_d_egi["unmask_steps"][0, 2].item()) == first_active_step
    assert int(out_d_egi["unmask_steps"][0, 0].item()) == first_active_step + 1


@pytest.mark.parametrize("sched", ["constant", "high_to_low", "low_to_high", "first_step"])
def test_llada_and_dream_schedules_parallel_iso_nfe(sched: str) -> None:
    steps = 4  # L = 8, T = L/2 parallel iso-NFE!
    lm = _CountingLLaDAModel()
    out_l = generate_llada_batch(
        lm, _MockTok(), ["a", "b"], max_new_tokens=8, steps=steps,
        alg="entropy", temperature=0.6, top_p=0.95, alg_temp=1.0, alg_temp_schedule=sched,
        seed=42, mask_token_id=63,
    )
    assert lm.calls == steps
    assert out_l["step_sel_entropy"].shape == (2, steps)
    assert torch.all(torch.isfinite(out_l["step_sel_entropy"]))
    assert torch.all((out_l["unmask_steps"] >= 1) & (out_l["unmask_steps"] <= steps))

    dm = _CountingDreamModel()
    out_d = generate_dream_batch(
        dm, _MockTok(), ["a", "b"], max_new_tokens=8, steps=steps,
        alg="entropy", temperature=0.6, top_p=0.95, alg_temp=1.0, alg_temp_schedule=sched,
        seed=42, log_sel_entropy=True,
    )
    assert dm.calls == steps
    assert out_d["step_sel_entropy"].shape == (2, steps)
    assert torch.all(torch.isfinite(out_d["step_sel_entropy"]))
    assert torch.all((out_d["unmask_steps"] >= 1) & (out_d["unmask_steps"] <= steps))


def test_daedal_llada_and_dream_dynamic_length() -> None:
    class _ExpandingDummyModel:
        def __init__(self, shift: bool) -> None:
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(mask_token_id=63, vocab_size=64)
            self.shift = shift
            self.calls = 0

        def __call__(self, input_ids, attention_mask=None, use_cache: bool = False, tok_idx=None):
            self.calls += 1
            bsz, seqlen = input_ids.shape
            logits = torch.full((bsz, seqlen, 64), -3.0, dtype=torch.float32)
            # Call 1 (Stage-1 first probe): low EOS conf -> triggers Stage-1 expansion;
            # Call >= 2: strong EOS on tail, uncertain/content tokens early -> tests expansion & finish.
            if self.calls == 1:
                logits[..., 10] = 2.0
            else:
                logits[..., 10] = 5.0
                if self.calls == 3:
                    # Force one low-confidence slot to exercise iterative mask insertion
                    logits[:, 4, :] = -1.0
                    logits[:, 4, 10] = 0.0
                if seqlen >= 12:
                    logits[:, -4:, 61] = 6.0  # high EOS at tail
            logits[..., 63] = -1e4
            return SimpleNamespace(logits=logits)

    for arch, shift in [("llada", False), ("dream", True)]:
        m = _ExpandingDummyModel(shift=shift)
        out = generate_daedal_batch(
            model=m,
            tokenizer=_MockTok(pad_id=62),
            prompts=["p1", "p2"],
            arch=arch,
            max_new_tokens=24,
            temperature=0.6,
            block_length=8,
            initial_gen_length=8,
            eos_check_tokens=4,
            expansion_factor=4,
            mask_token_id=63,
            stop_token_ids=(61,),
            seed=42,
        )
        assert out["gen_ids"].shape == (2, 24)
        assert out["sequences"].shape == (2, 28)
        assert out["unmask_steps"].shape == (2, 24)
        assert out["nfe"] == m.calls and out["nfe"] >= 3
        assert torch.all(out["gen_ids"] != 63)
