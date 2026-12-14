"""Unit tests for Gate B1 semantics (pre-top-p rank temp, strict_tpp, acceptance logger, local d_t)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.block_order_sampler import generate_block_order_batch
from src.llada_sampler import (
    compute_rank_distribution_probs,
    generate_llada_batch,
)
from src.model_loader import generate_dream_batch


class _DummyTok:
    def __init__(self, pad_id: int = 14) -> None:
        self.pad_token_id = pad_id

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = torch.tensor([[1, 2, 3]] * len(prompts), dtype=torch.long)
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(t)) for t in ids)


class _DummyDiffModel(nn.Module):
    def __init__(self, is_dream: bool = False, vocab: int = 16, mask_id: int = 15, stop_id: int = 13) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.is_dream = is_dream
        self.vocab = vocab
        self.stop_id = stop_id
        self.embed = nn.Embedding(vocab, 8)
        self.config = SimpleNamespace(mask_token_id=mask_id, vocab_size=vocab)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, input_ids, attention_mask=None, tok_idx=None, position_ids=None, use_cache: bool = False):
        bsz, seqlen = input_ids.shape
        logits = torch.zeros((bsz, seqlen, self.vocab), dtype=torch.float32)
        # Distinct position-dependent peaks so ranking is non-trivial across positions
        for p in range(seqlen):
            logits[:, p, 4] = 3.0 - 0.1 * (p % 5)
            logits[:, p, 5] = 1.5
            logits[:, p, self.stop_id] = 0.5
        logits[..., self.config.mask_token_id] = -1e4
        return SimpleNamespace(logits=logits)


def test_pre_top_p_rank_temperature_avoids_zero_support() -> None:
    logits = torch.tensor([[[2.0, 1.5, 1.0, -5.0]]])
    s_probs, r_post = compute_rank_distribution_probs(
        logits, temperature=1.0, top_p=0.90, rank_temperature=0.4, rank_apply_top_p=True
    )
    _, r_pre = compute_rank_distribution_probs(
        logits, temperature=1.0, top_p=0.90, rank_temperature=0.4, rank_apply_top_p=False
    )
    assert float(s_probs[0, 0, 2]) > 0.10
    assert float(r_post[0, 0, 2]) < 1e-6  # truncated away by top-p at T_rank=0.4
    assert float(r_pre[0, 0, 2]) > 0.05   # pre-top-p keeps non-zero support


def test_strict_tpp_unmask_order_independent_of_token_sampling(monkeypatch) -> None:
    tok = _DummyTok()
    for is_dream in (False, True):
        mdl = _DummyDiffModel(is_dream=is_dream)
        call_fn = generate_dream_batch if is_dream else generate_llada_batch

        out_a = call_fn(
            mdl, tok, ["p"], max_new_tokens=6, steps=3, alg="strict_tpp",
            temperature=1.0, top_p=0.95, alg_temp=0.5, seed=42,
            stop_token_ids=(13,), rank_temperature=0.6, rank_apply_top_p=False,
            log_candidate_acceptance=True,
        )

        # Force Categorical.sample to draw completely different tokens while keeping same seed for position_rng
        orig_sample = torch.distributions.Categorical.sample

        def _shifted_sample(self, sample_shape=torch.Size()):
            draws = orig_sample(self, sample_shape)
            return (draws + 1) % 10

        monkeypatch.setattr(torch.distributions.Categorical, "sample", _shifted_sample)
        out_b = call_fn(
            mdl, tok, ["p"], max_new_tokens=6, steps=3, alg="strict_tpp",
            temperature=1.0, top_p=0.95, alg_temp=0.5, seed=42,
            stop_token_ids=(13,), rank_temperature=0.6, rank_apply_top_p=False,
            log_candidate_acceptance=True,
        )
        monkeypatch.undo()

        assert torch.equal(out_a["unmask_steps"], out_b["unmask_steps"])
        assert out_a["candidate_acceptance_summary"]["local_displacement_dt"] > 0.0


def test_block_order_strict_tpp_and_acceptance_tracker() -> None:
    tok = _DummyTok()
    mdl = _DummyDiffModel(is_dream=False)
    out_det = generate_block_order_batch(
        mdl, tok, ["p", "p"], arch="sdar", max_new_tokens=8, steps=4, block_length=4,
        temperature=0.6, top_p=0.95, alg_temp=0.0, seed=42, mask_token_id=15,
        stop_token_ids=(13,), alg="strict_tpp", preserve_stop_commitments=False,
        log_candidate_acceptance=True,
    )
    acc = out_det["candidate_acceptance_summary"]
    assert acc["local_displacement_dt"] == pytest.approx(0.0)
    tot_sampled = sum(b["n_sampled"] for b in acc["bins"])
    tot_selected = sum(b["n_selected"] for b in acc["bins"])
    assert tot_sampled > tot_selected > 0


def test_cli_rejects_strict_tpp_with_candidate_dependent_flags() -> None:
    root = Path(__file__).resolve().parent.parent
    cmd = [
        sys.executable, str(root / "scripts/run_benchmark.py"),
        "--model", "GSAI-ML/LLaDA-8B-Instruct", "--arch", "llada",
        "--alg", "strict_tpp", "--eoser-min-gamma", "0.4", "--out-dir", "/tmp/unused_b1_test",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "strict_tpp" in proc.stderr


def test_short_test_30_schema_and_disjointness() -> None:
    import json
    from scripts.run_benchmark import select_items
    from src.data_utils import load_frozen_dataset

    items = select_items(["short_test"], "short_test")
    assert len(items) == 30
    cats = {}
    for it in items:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    assert cats == {
        "one_line_title": 6,
        "one_sentence": 6,
        "single_entity": 6,
        "numeric_qa": 6,
        "three_item_list": 6,
    }

    short_val = [json.loads(ln) for ln in (Path(__file__).resolve().parent.parent / "data/short_answer_suite.jsonl").read_text().splitlines() if ln.strip()]
    existing_ids = {r["id"] for r in short_val}
    existing_queries = {r["query"].strip().lower() for r in short_val}
    for ds in ("coverageqa", "infinity_chat100", "popqa_stratified"):
        for r in load_frozen_dataset(ds, pilot_only=False):
            existing_ids.add(r["id"])
            existing_queries.add(str(r.get("query", r.get("question", ""))).strip().lower())

    test_ids = {r["id"] for r in items}
    test_queries = {r["query"].strip().lower() for r in items}
    assert len(test_ids) == 30
    assert test_ids.isdisjoint(existing_ids)
    assert test_queries.isdisjoint(existing_queries)
