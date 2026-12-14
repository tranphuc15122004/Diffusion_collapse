"""Unit tests for Phase B0 closure extensions (E3 veto/onset, E5/E8 chunk-reuse & rarefaction, E6 V2 Tier-1)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.analyze_b0_closure import (
    compute_k_scaling_and_4chunk_stability,
    compute_prompt_matched_rarefaction_pair,
    compute_rarefied_distinct_groups,
)
from scripts.audit_covqa_e6_v2 import (
    ADVERSARIAL_SANITY_CASES,
    compute_infchat_surface_diagnostics,
    match_covqa_tier1_all_modes,
)
from scripts.diag_dream_taps_onset import compute_pos0_stop_stats
from scripts.run_benchmark import compute_item_seed
from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.ws5_samplers import apply_pos0_stop_veto


class _SimpleTok:
    def __init__(self, pad_id: int = 62) -> None:
        self.pad_token_id = pad_id

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = torch.tensor([[10, 11, 12, 13]] * len(prompts), dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(f"t{int(t)}" for t in token_ids)


class _Pos0StopBiasModel(nn.Module):
    """Tiny model that strongly favors stop token `2` at generation position 0."""

    def __init__(self, is_dream: bool, stop_id: int = 2, vocab: int = 64, mask_id: int = 63) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.is_dream = is_dream
        self.stop_id = stop_id
        self.vocab = vocab
        self.embed = nn.Embedding(vocab, 8)
        self.config = SimpleNamespace(mask_token_id=mask_id, vocab_size=vocab)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, input_ids, attention_mask=None, tok_idx=None, use_cache: bool = False):
        bsz, seqlen = input_ids.shape
        logits = torch.zeros((bsz, seqlen, self.vocab), dtype=torch.float32)
        logits[..., 5] = 2.0  # normal lexical preference
        logits[..., self.config.mask_token_id] = -1e4
        # Force pos 0 (index 4 in full sequence) to strongly prefer stop_id=2
        if self.is_dream:
            # Dream shifts right by 1, so gen pos 0 reads raw index 3
            logits[:, 3, self.stop_id] = 10.0
            logits[:, 4:, self.stop_id] = 1.0
        else:
            logits[:, 4, self.stop_id] = 10.0
            logits[:, 5:, self.stop_id] = 1.0
        return SimpleNamespace(logits=logits)


def test_apply_pos0_stop_veto_only_masks_pos0_when_masked() -> None:
    logits = torch.zeros((2, 4, 10), dtype=torch.float32)
    logits[:, :, 2] = 5.0
    gen_mask = torch.tensor([[True, True, True, True], [False, True, True, True]])
    out = apply_pos0_stop_veto(logits, gen_mask, stop_token_ids=(2,))
    assert float(out[0, 0, 2]) <= -1e8  # row 0 pos 0 masked -> vetoed
    assert float(out[0, 1, 2]) == 5.0   # row 0 pos 1 untouched
    assert float(out[1, 0, 2]) == 5.0   # row 1 pos 0 already unmasked -> untouched
    assert float(logits[0, 0, 2]) == 5.0  # input tensor not mutated in place


def test_forbid_stop_at_pos0_prevents_empty_on_dream_and_llada() -> None:
    tok = _SimpleTok()
    for is_dream in (True, False):
        mdl = _Pos0StopBiasModel(is_dream=is_dream, stop_id=2)
        if is_dream:
            out_off = generate_dream_batch(
                mdl, tok, ["p", "p"], max_new_tokens=8, steps=4, alg="maskgit_plus",
                temperature=0.0, top_p=1.0, seed=42, stop_token_ids=(2,),
                log_sel_entropy=True, forbid_stop_at_pos0=False,
            )
            out_on = generate_dream_batch(
                mdl, tok, ["p", "p"], max_new_tokens=8, steps=4, alg="maskgit_plus",
                temperature=0.0, top_p=1.0, seed=42, stop_token_ids=(2,),
                log_sel_entropy=True, forbid_stop_at_pos0=True,
            )
        else:
            out_off = generate_llada_batch(
                mdl, tok, ["p", "p"], max_new_tokens=8, steps=4, alg="maskgit_plus",
                temperature=0.0, top_p=1.0, seed=42, mask_token_id=63,
                stop_token_ids=(2,), forbid_stop_at_pos0=False,
            )
            out_on = generate_llada_batch(
                mdl, tok, ["p", "p"], max_new_tokens=8, steps=4, alg="maskgit_plus",
                temperature=0.0, top_p=1.0, seed=42, mask_token_id=63,
                stop_token_ids=(2,), forbid_stop_at_pos0=True,
            )
        assert torch.all(out_off["gen_ids"][:, 0] == 2)
        assert torch.all(out_on["gen_ids"][:, 0] == 5)


def test_compute_pos0_stop_stats_exact_margin_and_rank() -> None:
    logits = torch.zeros((2, 4, 10), dtype=torch.float32)
    # Row 0: stop token 2 beats non-stop 5 by +4 -> margin = -4, top1_is_stop=1
    logits[0, 0, 2] = 6.0
    logits[0, 0, 5] = 2.0
    # Row 1: non-stop 5 beats stop token 2 by +3 -> margin = +3, top1_is_stop=0
    logits[1, 0, 5] = 5.0
    logits[1, 0, 2] = 2.0
    gen_mask = torch.ones((2, 4), dtype=torch.bool)
    st = compute_pos0_stop_stats(logits, gen_mask, stop_token_ids=(2,), temperature=0.0)
    assert np.isclose(st["logit_margin_pos0"][0], -4.0, atol=1e-4)
    assert np.isclose(st["logit_margin_pos0"][1], 3.0, atol=1e-4)
    assert st["top1_is_stop"].tolist() == [1, 0]
    assert st["pos0_rank"][0] == 1


def test_seed_override_and_chunk_exchangeability() -> None:
    s42_c0 = compute_item_seed(42, "covqa_012", 0)
    s42_c1 = compute_item_seed(42, "covqa_012", 1)
    s43_c0 = compute_item_seed(43, "covqa_012", 0)
    assert len({s42_c0, s42_c1, s43_c0}) == 3
    assert s42_c1 == s42_c0 + 1


def test_rarefaction_and_k_scaling_exactness() -> None:
    # 2 questions, 16 draws each: q1 hits groups [0,1,2,3] repeated; q2 hits group 0 always
    q_data = {
        "q1": {"matched": [0, 1, 2, 3] * 4, "valid_hits": [0, 1, 2, 3] * 4, "n_draws": 16, "n_empty": 0, "n_groups_gt": 10},
        "q2": {"matched": [0] * 16, "valid_hits": [0] * 16, "n_draws": 16, "n_empty": 0, "n_groups_gt": 10},
    }
    full = compute_rarefied_distinct_groups(q_data, target_hits=32, n_mc=50, seed=42)
    assert full["mean_groups"] == 5.0  # 4 groups in q1 + 1 group in q2
    sub = compute_rarefied_distinct_groups(q_data, target_hits=8, n_mc=200, seed=42)
    assert 1.0 <= sub["mean_groups"] <= 5.0

    # Prompt-matched rarefaction: A has 4 groups, B has 1 group at identical hit counts -> A > B
    q_b = {
        "q1": {"matched": [0] * 16, "valid_hits": [0] * 16, "n_draws": 16, "n_empty": 0, "n_groups_gt": 10},
        "q2": {"matched": [0] * 16, "valid_hits": [0] * 16, "n_draws": 16, "n_empty": 0, "n_groups_gt": 10},
    }
    pair = compute_prompt_matched_rarefaction_pair(q_data, q_b, n_mc=100, seed=42)
    assert pair["sum_expected_groups_a"] > pair["sum_expected_groups_b"]
    assert pair["n_common"] == 2
    assert pair["n_informative"] == 2
    assert pair["m_q_distribution"]["ge_2"] == 2

    ks = compute_k_scaling_and_4chunk_stability(q_data, ks=(8, 16), chunk_size=8, n_perm_avg=50)
    assert len(ks["chunk_blocks_k8"]) == 2
    assert ks["k_scaling"]["K16"]["prefix_distinct_groups"] == 5


def test_e6_v2_tier1_matchers_and_adversarial_cases() -> None:
    groups = [["United States", "USA"], ["Brazil"], ["José García"]]
    # Acronym with dots -> relaxed matches, strict exact does not
    r_dot = match_covqa_tier1_all_modes("U.S.A.", groups)
    assert r_dot["relaxed_canonical"] == 0
    # Unicode diacritic folding -> strict exact matches
    r_uni = match_covqa_tier1_all_modes("Jose Garcia", groups)
    assert r_uni["strict_exact_nfkd"] == 2
    # Multi-group hedging detected
    r_multi = match_covqa_tier1_all_modes("USA and Brazil", groups)
    assert r_multi["multi_group_hit"] is True
    assert r_multi["strict_exact_nfkd"] is None
    assert r_multi["default_covqa"] == 0
    # Adversarial gate has >= 12 balanced cases
    assert len(ADVERSARIAL_SANITY_CASES) == 12
    # Auxiliary InfChat diagnostics
    aux = compute_infchat_surface_diagnostics([
        "First complete sentence explains the idea clearly. Second sentence gives a concrete example with details.",
        "Another distinct proposal covers an alternative path. It also includes clear reasoning and steps.",
    ])
    assert aux["multi_clause_complete_rate"] == 1.0
    assert aux["within_set_lex_jaccard_dissim"] > 0.5
