"""TDD tests for Phase A.5 Stage 0 numerical validity, LEM standardization, Corpus GeoPPL, DiD stats, and resume seeds."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_llada_unmask_probs_match_raw_softmax_zero_drift():
    """LLaDA unmask_probs must record p_raw (T=1.0, no top_p) so static-model LEM drift == 0."""
    from src.llada_sampler import generate_llada_batch
    from src.metrics.trajectory import compute_leave_entity_masked_prob

    class _StaticLLaDAModel:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(mask_token_id=63, vocab_size=64)
            self._logits = torch.linspace(-2.0, 2.0, 64, dtype=torch.float32)
            self._logits[63] = -1e4

        def __call__(self, input_ids, attention_mask=None, use_cache: bool = False):
            bsz, seqlen = input_ids.shape
            logits = self._logits.view(1, 1, 64).expand(bsz, seqlen, 64).clone()
            return SimpleNamespace(logits=logits)

    class _Tok:
        pad_token_id = 0

        def __call__(self, prompts, return_tensors="pt", padding=True):
            ids = torch.tensor([[10, 11, 12, 13]] * len(prompts), dtype=torch.long)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, token_ids, skip_special_tokens=False):
            return " ".join(f"t{int(t)}" for t in token_ids)

    model = _StaticLLaDAModel()
    out = generate_llada_batch(
        model=model,
        tokenizer=_Tok(),
        prompts=["p1"],
        max_new_tokens=8,
        steps=4,
        alg="entropy",
        temperature=0.6,
        top_p=0.95,
        seed=42,
        mask_token_id=63,
    )
    p_unmask = float(out["unmask_probs"][0, :4].mean().item())
    p_lem = compute_leave_entity_masked_prob(
        model,
        out["sequences"][:1],
        entity_span=(4, 8),
        mask_token_id=63,
        shift_logits=False,
        attention_mask_mode="none",
    )
    assert math.isclose(p_lem - p_unmask, 0.0, abs_tol=1e-5)


def test_llada_explicit_ltr_mode():
    from src.llada_sampler import generate_llada_batch
    from src.metrics.trajectory import compute_unmask_order_metrics

    class _MockLLaDA:
        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(mask_token_id=63, vocab_size=64)

        def __call__(self, input_ids, attention_mask=None, use_cache: bool = False):
            torch.manual_seed(99)
            logits = torch.randn((input_ids.shape[0], input_ids.shape[1], 64), dtype=torch.float32)
            logits[..., 63] = -1e4
            return SimpleNamespace(logits=logits)

    class _Tok:
        pad_token_id = 0

        def __call__(self, prompts, return_tensors="pt", padding=True):
            ids = torch.tensor([[10, 11, 12, 13]] * len(prompts), dtype=torch.long)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, token_ids, skip_special_tokens=False):
            return " ".join(f"t{int(t)}" for t in token_ids)

    out = generate_llada_batch(
        model=_MockLLaDA(),
        tokenizer=_Tok(),
        prompts=["p1", "p2"],
        max_new_tokens=16,
        steps=4,
        alg="explicit_ltr",
        temperature=0.6,
        top_p=0.95,
        seed=42,
        mask_token_id=63,
    )
    ustep = out["unmask_steps"].numpy()
    order = compute_unmask_order_metrics(ustep)
    assert np.all(np.diff(ustep, axis=1) >= 0)
    assert order["rho_ltr"] > 0.95
    assert math.isclose(order["h_order_bits"], 0.0, abs_tol=1e-6)


def test_extract_entity_token_span_skips_boilerplate_and_trailing_turns():
    from src.metrics.trajectory import extract_entity_token_span

    class _WordTok:
        def __init__(self) -> None:
            self.vocab = {
                1: "Answer",
                2: ":",
                3: " ",
                4: "Qasr",
                5: "-e",
                6: " Shirin",
                7: "\n",
                8: "Question",
                9: ":",
                10: " Ignore",
            }

        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.vocab.get(int(i), "") for i in ids)

    tok = _WordTok()
    gen_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    start, end = extract_entity_token_span(gen_ids, active_len=len(gen_ids), tokenizer=tok, dataset="popqa_stratified")
    assert (start, end) == (3, 6)
    assert tok.decode(gen_ids[start:end]).strip() == "Qasr-e Shirin"


def test_resume_seed_invariance():
    from scripts.run_benchmark import compute_item_seed

    s_full = compute_item_seed(42, "popqa_tail_042", chunk_idx=0)
    s_same = compute_item_seed(42, "popqa_tail_042", chunk_idx=0)
    s_other = compute_item_seed(42, "popqa_tail_043", chunk_idx=0)
    assert s_full == s_same
    assert s_full != s_other


def test_corpus_geomean_ppl_eliminates_jensen_outlier_bias():
    from src.metrics.fluency import summarize_corpus_ppl_from_nlls

    q_nlls = [2.0, 2.0, 2.0, 2.0, 10.0]
    res = summarize_corpus_ppl_from_nlls(q_nlls, n_boot=200, seed=42)
    expected = math.exp(3.6)
    legacy_arith = float(np.mean([math.exp(x) for x in q_nlls]))
    assert math.isclose(res["mean"], expected, rel_tol=1e-6)
    assert res["mean"] < legacy_arith * 0.05
    assert res["ci_low"] <= res["mean"] <= res["ci_high"]


def test_paired_did_and_unpaired_diff_permutation_tests():
    from src.metrics.stats import paired_did_permutation_test, unpaired_diff_permutation_test

    n = 30
    base_a = [0.50] * n
    var_a = [0.49] * n
    base_b = [0.50] * n
    var_b = [0.20 + (i % 3) * 0.01 for i in range(n)]
    did = paired_did_permutation_test(base_a, var_a, base_b, var_b, n_perm=1000, seed=42)
    assert did["p_value"] < 0.01
    assert did["did_mean"] < -0.25

    same_did = paired_did_permutation_test(base_a, var_a, base_b, var_a, n_perm=1000, seed=42)
    assert same_did["p_value"] >= 0.99

    head_deltas = [-0.02 + (i % 2) * 0.01 for i in range(40)]
    tail_deltas = [-0.25 + (i % 2) * 0.01 for i in range(40)]
    ud = unpaired_diff_permutation_test(head_deltas, tail_deltas, n_perm=1000, seed=42)
    assert ud["p_value"] < 0.01
    assert ud["diff_mean"] < -0.20
