"""Unit tests for native LFstart2 (leftmost-only delayed RCD floor) and HNR head repulsion."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.rcd_sampler import (
    apply_hnr_head_repulsion,
    build_binary_role_table,
    select_rcd_positions_batch,
)


class _DummyTok:
    def __init__(self, vocab_size: int = 32, eos_id: int = 2, mask_id: int = 31, pad_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_id
        self.mask_token_id = mask_id
        self.pad_token_id = pad_id

    def __call__(self, prompts, return_tensors="pt", padding=True):
        rows = [[1, 3, 4] for _ in prompts]
        attn = [[1, 1, 1] for _ in prompts]
        return {
            "input_ids": torch.tensor(rows, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(f"t{int(i)}" for i in ids if int(i) not in (self.eos_token_id, self.mask_token_id))


class _MockModel(nn.Module):
    def __init__(self, vocab_size: int = 32, eos_id: int = 2, mask_id: int = 31, is_dream: bool = False) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.is_dream = is_dream
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.embed = nn.Embedding(vocab_size, 8)
        self.config = SimpleNamespace(vocab_size=vocab_size, eos_token_id=eos_id, mask_token_id=mask_id)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, x: torch.Tensor, attention_mask=None, tok_idx=None, use_cache=False):
        bsz, seqlen = x.shape
        logits = torch.full((bsz, seqlen, self.vocab_size), -10.0)
        # Distinct competing head tokens in the nucleus (5..12) so HNR spreads heads across draws
        logits[:, :, 5:13] = 2.0
        logits[:, :, 5] = 2.2
        logits[:, :, 14] = 3.0
        if self.is_dream:
            logits = torch.cat([logits[:, 1:], logits[:, -1:]], dim=1)
        return SimpleNamespace(logits=logits)


def test_select_rcd_leftmost_only_zeros_non_leftmost_opportunity() -> None:
    role_table = build_binary_role_table(vocab_size=16, stop_token_ids=(2,), mask_token_id=15)
    bsz, seq_len = 2, 6
    gen_tokens = torch.full((bsz, seq_len), 15, dtype=torch.long)
    # Place a committed stop token at index 4 so boundary_pos == 4 (masked prefix = {0,1,2,3})
    gen_tokens[:, 4] = 2
    gen_mask = gen_tokens == 15
    sample_probs = torch.zeros((bsz, seq_len, 16), dtype=torch.float32)
    sample_probs[:, :, 5] = 1.0  # pure lexical mass everywhere
    max_prob = torch.tensor(
        [
            [0.20, 0.25, 0.90, 0.95, 0.30, 0.40],
            [0.10, 0.30, 0.85, 0.80, 0.50, 0.60],
        ],
        dtype=torch.float32,
    )
    out_std = select_rcd_positions_batch(
        max_prob=max_prob,
        sample_probs=sample_probs,
        gen_tokens=gen_tokens,
        gen_mask=gen_mask,
        role_table=role_table,
        k_per_row=2,
        tau=0.15,
        lam=18.0,
        eta=0.5,
        floor_mode="squared",
        leftmost_only=False,
        generator=torch.Generator().manual_seed(7),
    )
    out_left = select_rcd_positions_batch(
        max_prob=max_prob,
        sample_probs=sample_probs,
        gen_tokens=gen_tokens,
        gen_mask=gen_mask,
        role_table=role_table,
        k_per_row=2,
        tau=0.15,
        lam=18.0,
        eta=0.5,
        floor_mode="squared",
        leftmost_only=True,
        generator=torch.Generator().manual_seed(7),
    )
    # With leftmost_only=True, only pos 0 satisfies the lexical floor (a[:, 1:] == 0),
    # so pos0_prob jumps far above standard RCD (which satisfies the floor via high-prob pos 2/3).
    assert float(out_std["metrics"]["pos0_prob"][0].item()) < 0.05
    assert float(out_left["metrics"]["pos0_prob"][0].item()) > float(out_std["metrics"]["pos0_prob"][0].item()) + 0.3
    assert float(out_left["metrics"]["pos0_prob"][0].item()) >= 0.5 - 1e-4


def test_apply_hnr_head_repulsion_stays_in_nucleus_diversifies_and_keeps_tail() -> None:
    bsz, seq_len, vocab = 6, 4, 16
    mask_id = 15
    q0 = torch.zeros((vocab,), dtype=torch.float32)
    q0[3:9] = 1.0 / 6.0  # nucleus strictly tokens {3,4,5,6,7,8}
    sample_probs = torch.zeros((bsz, seq_len, vocab), dtype=torch.float32)
    sample_probs[:, 0, :] = q0
    sample_probs[:, 1:, 10] = 1.0
    raw_probs = sample_probs.clone()
    rank_probs = sample_probs.clone()
    x0 = torch.full((bsz, seq_len), 10, dtype=torch.long)
    x0[:, 0] = 3  # start collapsed at token 3
    x0[1, 0] = 4  # matches pre-committed draw 1 head
    idx = x0.unsqueeze(-1)
    cand_stats = {
        "x0": x0,
        "raw_probs": raw_probs,
        "sample_probs": sample_probs,
        "rank_probs": rank_probs,
        "chosen_raw_probs": raw_probs.gather(-1, idx).squeeze(-1),
        "chosen_sample_probs": sample_probs.gather(-1, idx).squeeze(-1),
        "chosen_rank_probs": rank_probs.gather(-1, idx).squeeze(-1),
        "max_prob": torch.tensor([[0.9, 0.5, 0.4, 0.3]] * bsz, dtype=torch.float32),
    }
    gen_tokens = torch.full((bsz, seq_len), mask_id, dtype=torch.long)
    # Pre-commit draw 0's head to token 3, draw 1's head to token 4
    gen_tokens[0, 0] = 3
    gen_tokens[1, 0] = 4
    gen_mask = gen_tokens == mask_id

    out = apply_hnr_head_repulsion(
        cand_stats,
        gen_tokens,
        gen_mask,
        mask_token_id=mask_id,
        gamma=64.0 / 7.0,
        temp=0.6,
        predict=True,
        per_step=2,
        generator=torch.Generator().manual_seed(42),
    )
    # Unmasked positions unchanged
    assert int(out["x0"][0, 0].item()) == 3
    assert int(out["x0"][1, 0].item()) == 4
    # Newly sampled heads stay strictly in nucleus {3..8} and avoid already-held tokens {3,4}
    picked = [int(out["x0"][k, 0].item()) for k in range(2, bsz)]
    assert all(3 <= t <= 8 for t in picked)
    assert len(set(picked)) == 4
    assert 3 not in picked and 4 not in picked
    # Tail positions >= 1 untouched
    assert torch.equal(out["x0"][:, 1:], x0[:, 1:])
    assert torch.equal(out["chosen_sample_probs"][:, 1:], cand_stats["chosen_sample_probs"][:, 1:])


@pytest.mark.parametrize("is_dream", [False, True])
def test_lf_hnr_runs_and_defaults_are_bit_identical(is_dream: bool) -> None:
    tok = _DummyTok(vocab_size=32, eos_id=2, mask_id=31)
    role_table = build_binary_role_table(vocab_size=32, stop_token_ids=(2,), mask_token_id=31)
    kw = dict(
        max_new_tokens=8,
        steps=4,
        alg="strict_tpp",
        temperature=0.6,
        top_p=0.95,
        seed=123,
        stop_token_ids=(2,),
        rcd_enable=True,
        rcd_tau=0.15,
        rcd_lam=18.0,
        rcd_eta=0.05,
        rcd_floor_mode="squared",
        rcd_role_table=role_table,
        exclude_mask_logit=True,
    )
    if is_dream:
        m1, m2, m3 = _MockModel(is_dream=True), _MockModel(is_dream=True), _MockModel(is_dream=True)
        r_base = generate_dream_batch(m1, tok, ["p"] * 4, **kw)
        r_def = generate_dream_batch(m2, tok, ["p"] * 4, rcd_leftmost_only=False, rcd_floor_start_step=0, hnr_enable=False, **kw)
        r_hnr = generate_dream_batch(m3, tok, ["p"] * 4, rcd_leftmost_only=True, rcd_floor_start_step=2, hnr_enable=True, **kw)
    else:
        m1, m2, m3 = _MockModel(is_dream=False), _MockModel(is_dream=False), _MockModel(is_dream=False)
        r_base = generate_llada_batch(m1, tok, ["p"] * 4, mask_token_id=31, **kw)
        r_def = generate_llada_batch(m2, tok, ["p"] * 4, mask_token_id=31, rcd_leftmost_only=False, rcd_floor_start_step=0, hnr_enable=False, **kw)
        r_hnr = generate_llada_batch(m3, tok, ["p"] * 4, mask_token_id=31, rcd_leftmost_only=True, rcd_floor_start_step=2, hnr_enable=True, **kw)

    assert torch.equal(r_base["gen_ids"], r_def["gen_ids"])
    assert torch.equal(r_base["unmask_steps"], r_def["unmask_steps"])
    assert r_hnr["gen_ids"].shape == (4, 8)
    assert not bool((r_hnr["gen_ids"] == 31).any())
