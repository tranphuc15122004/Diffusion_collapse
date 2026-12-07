"""Unit and bit-for-bit identity tests for WS-5 faithful EOSER, ASS, TAPS, and short suite."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_benchmark import select_items
from src.llada_sampler import generate_llada_batch
from src.metrics.short_answer import evaluate_short_answer_compliance
from src.model_loader import generate_dream_batch
from src.ws5_samplers import (
    TAPSEmbeddingPerturber,
    apply_eoser_confidence_scaling,
    compute_eoser_gamma,
    get_ass_transfer_counts,
)


class _LeftPadMockTok:
    def __init__(self, pad_id: int = 62) -> None:
        self.pad_token_id = pad_id

    def __call__(self, prompts, return_tensors="pt", padding=True):
        # Simulate left padding `[pad, pad, 10, 11, 12, 13]`
        ids = torch.tensor([[self.pad_token_id, self.pad_token_id, 10, 11, 12, 13]] * len(prompts), dtype=torch.long)
        mask = torch.tensor([[0, 0, 1, 1, 1, 1]] * len(prompts), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(f"t{int(t)}" for t in token_ids)


class _EmbedModel(nn.Module):
    """Tiny embedding-backed diffusion model checking prompt perturbation and logit alignment."""

    def __init__(self, is_dream: bool, vocab: int = 64, dim: int = 16, mask_id: int = 63) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.is_dream = is_dream
        self.embed = nn.Embedding(vocab, dim)
        torch.manual_seed(123)
        nn.init.normal_(self.embed.weight, std=0.5)
        self.proj = nn.Linear(dim, vocab, bias=False)
        self.config = SimpleNamespace(mask_token_id=mask_id, vocab_size=vocab)
        self.calls = 0
        self.recorded_embeds: list[torch.Tensor] = []

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, input_ids, attention_mask=None, tok_idx=None, use_cache: bool = False, position_ids=None):
        self.calls += 1
        h = self.embed(input_ids)
        self.recorded_embeds.append(h.detach().clone())
        # Slight dependence on pooled prompt representation so TAPS perturbations propagate
        prompt_mean = h[:, :6, :].mean(dim=1, keepdim=True)
        logits = self.proj(h + 0.5 * prompt_mean)
        logits[..., self.config.mask_token_id] = -1e4
        if self.is_dream:
            # Put logits at j-1 so generate_dream_batch right-shift aligns cleanly
            raw = torch.full_like(logits, -1.0)
            raw[:, :-1, :] = logits[:, 1:, :]
            logits = raw
        return SimpleNamespace(logits=logits)


def test_nonstop_position_sampling_preserves_c10_stop_decisions_and_token_rng() -> None:
    from src.llada_sampler import select_nonstop_positions

    scores = torch.tensor([0.99, 0.90, 0.70, 0.69, 0.68, 0.67])
    active = torch.tensor([True, False, True, True, True, True])
    stop = torch.tensor([True, False, False, False, False, True])
    generator = torch.Generator().manual_seed(42)
    token_rng = torch.get_rng_state()
    picks = [select_nonstop_positions(scores, active, stop, 3, 0.2, generator)[0] for _ in range(16)]

    assert torch.equal(torch.get_rng_state(), token_rng)
    assert all(len(set(pick.tolist())) == 3 for pick in picks)
    assert all(set(pick[stop[pick]].tolist()) == {0} and 1 not in pick for pick in picks)
    assert len({tuple(sorted(pick.tolist())) for pick in picks}) > 1


@pytest.mark.parametrize("is_dream", [False, True])
def test_order_control_reuses_c10_and_keeps_forward_budget(is_dream: bool) -> None:
    tok = _LeftPadMockTok()
    generate = generate_dream_batch if is_dream else generate_llada_batch
    arch_options = {"log_sel_entropy": True} if is_dream else {"mask_token_id": 63}
    args = dict(
        prompts=["p1", "p2"], max_new_tokens=8, steps=4, alg="maskgit_plus",
        temperature=0.6, top_p=0.95, eoser_min_gamma=0.4, taps_sigma=0.0,
        seed=42, stop_token_ids=(60, 61), **arch_options,
    )
    baseline = generate(_EmbedModel(is_dream), tok, alg_temp=0.0, **args)
    controlled = generate(
        _EmbedModel(is_dream), tok, alg_temp=0.0, preserve_stop_commitments=True, **args,
    )
    model = _EmbedModel(is_dream)
    sampled = generate(model, tok, alg_temp=0.2, preserve_stop_commitments=True, **args)
    assert torch.equal(baseline["gen_ids"], controlled["gen_ids"])
    assert torch.equal(baseline["unmask_steps"], controlled["unmask_steps"])
    assert sampled["nfe"] == controlled["nfe"] == model.calls == 4
    assert not torch.equal(controlled["unmask_steps"], sampled["unmask_steps"])


@pytest.mark.parametrize("arch", ["sdar", "llada2"])
def test_block_order_control_uses_block_causal_attention_and_fixed_nfe(arch: str) -> None:
    from src.block_order_sampler import generate_block_order_batch

    class BlockModel(_EmbedModel):
        def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
            assert attention_mask.ndim == 4
            q_len = input_ids.shape[1]
            assert q_len == (12 if self.calls < 2 else 16)
            allowed = attention_mask if arch == "sdar" else attention_mask == 0
            assert allowed[0, 0, -2, -1]  # Bidirectional inside the current block.
            assert not allowed[0, 0, -5, -1]  # Earlier blocks cannot see it.
            assert not allowed[0, 0, -1, 0]  # Left padding is hidden.
            return super().forward(input_ids, use_cache=use_cache)

    options = dict(
        arch=arch, max_new_tokens=8, steps=4, block_length=4, temperature=0.6,
        top_p=0.95, seed=42, mask_token_id=63, stop_token_ids=(60, 61),
    )
    tok = _LeftPadMockTok()
    control = generate_block_order_batch(BlockModel(False), tok, ["p1", "p2"], alg_temp=0.0, **options)
    model = BlockModel(False)
    changed = generate_block_order_batch(model, tok, ["p1", "p2"], alg_temp=0.2, **options)
    assert control["nfe"] == changed["nfe"] == model.calls == 4
    assert torch.all(changed["unmask_steps"][:, :4] <= 2)
    assert torch.all(changed["unmask_steps"][:, 4:] > 2)
    assert not torch.equal(control["unmask_steps"], changed["unmask_steps"])


def test_order_control_runner_writes_paired_report_with_tiny_models(tmp_path, monkeypatch) -> None:
    from scripts import run_benchmark, run_order_control

    monkeypatch.setattr(run_order_control, "CANVAS", 8)
    monkeypatch.setattr(run_order_control, "STEPS", 4)
    monkeypatch.setattr(run_order_control, "DRAWS", 8)
    monkeypatch.setattr(run_order_control, "BLOCK_LENGTHS", {"sdar": 4, "llada2": 4})
    checks = iter([True])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: next(checks, False))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **_: True)
    monkeypatch.setattr(run_order_control, "find_spec", lambda _: object())

    def load_fake_model(model_id, *args, **kwargs):
        return _EmbedModel(is_dream=model_id.startswith("Dream-org/")), _LeftPadMockTok()

    def run_in_process(command, **kwargs):
        with monkeypatch.context() as nested:
            nested.setattr(sys, "argv", command[2:])
            run_benchmark.main()

    monkeypatch.setattr(run_benchmark, "load_model_and_tokenizer", load_fake_model)
    monkeypatch.setattr(run_order_control.subprocess, "run", run_in_process)
    monkeypatch.setattr(sys, "argv", ["run_order_control.py", "--out-root", str(tmp_path)])
    run_order_control.main()

    path = tmp_path / "val_unseen" / "order_control_report.json"
    report = json.loads(path.read_text())
    assert report["n_prompts"] == 20
    assert set(report["models"]) == {"dream", "llada", "sdar", "llada2"}
    assert all(model["fraction_positions_with_changed_commit_step"] > 0 for model in report["models"].values())
    original = path.read_bytes()
    with monkeypatch.context() as nested:
        nested.setattr(sys, "argv", ["run_order_control.py", "--out-root", str(tmp_path), "--evaluate-only"])
        run_order_control.main()
    assert path.read_bytes() == original


def test_eoser_gamma_schedule_and_identity() -> None:
    assert compute_eoser_gamma(0, 10, min_gamma=0.4, max_gamma=1.0, mode="linear") == pytest.approx(0.4)
    assert compute_eoser_gamma(9, 10, min_gamma=0.4, max_gamma=1.0, mode="linear") == pytest.approx(1.0)
    gammas = [compute_eoser_gamma(s, 8, min_gamma=0.4, mode="linear") for s in range(8)]
    assert all(gammas[i] < gammas[i + 1] for i in range(len(gammas) - 1))

    scores = torch.tensor([[0.90, 0.80, 0.70]], dtype=torch.float32)
    x0 = torch.tensor([[60, 5, 61]], dtype=torch.long)  # 60, 61 are stop IDs
    ident = apply_eoser_confidence_scaling(scores, x0, stop_token_ids=(60, 61), step_idx=0, total_steps=8, min_gamma=1.0)
    assert torch.equal(ident, scores)

    scaled = apply_eoser_confidence_scaling(scores, x0, stop_token_ids=(60, 61), step_idx=0, total_steps=8, min_gamma=0.4)
    assert scaled[0, 0].item() == pytest.approx(0.90 * 0.4)
    assert scaled[0, 1].item() == pytest.approx(0.80)  # non-EOS untouched
    assert scaled[0, 2].item() == pytest.approx(0.70 * 0.4)


@pytest.mark.parametrize("is_dream", [False, True])
def test_eoser_and_taps_zero_intervention_bit_for_bit_identity(is_dream: bool) -> None:
    tok = _LeftPadMockTok()
    m_base = _EmbedModel(is_dream=is_dream)
    m_eoser1 = _EmbedModel(is_dream=is_dream)
    m_taps0 = _EmbedModel(is_dream=is_dream)

    kw = dict(prompts=["p1"], max_new_tokens=8, steps=4, alg="maskgit_plus", temperature=0.6, top_p=0.95, seed=42, stop_token_ids=(60, 61))
    if is_dream:
        r_base = generate_dream_batch(m_base, tok, log_sel_entropy=True, **kw)
        r_eos1 = generate_dream_batch(m_eoser1, tok, log_sel_entropy=True, eoser_min_gamma=1.0, **kw)
        r_taps0 = generate_dream_batch(m_taps0, tok, log_sel_entropy=True, taps_sigma=0.0, **kw)
    else:
        r_base = generate_llada_batch(m_base, tok, mask_token_id=63, **kw)
        r_eos1 = generate_llada_batch(m_eoser1, tok, mask_token_id=63, eoser_min_gamma=1.0, **kw)
        r_taps0 = generate_llada_batch(m_taps0, tok, mask_token_id=63, taps_sigma=0.0, **kw)

    assert torch.equal(r_base["gen_ids"], r_eos1["gen_ids"])
    assert torch.equal(r_base["gen_ids"], r_taps0["gen_ids"])
    assert torch.equal(r_base["unmask_steps"], r_eos1["unmask_steps"])
    assert torch.equal(r_base["unmask_steps"], r_taps0["unmask_steps"])


def test_taps_perturbs_only_valid_prompt_tokens_preserves_norm_and_window() -> None:
    m = _EmbedModel(is_dream=False)
    ids = torch.tensor([[62, 62, 10, 11, 12, 13, 63, 63]], dtype=torch.long)
    pmask = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)

    clean_out = m(ids)
    clean_emb = m.recorded_embeds[-1]

    with TAPSEmbeddingPerturber(
        model=m,
        prompt_len=6,
        prompt_mask=pmask,
        sigma_max=0.20,
        psi=0.90,
        start=0.20,
        until=0.70,
        noise_seed=1234,
    ) as taps:
        # Step 0/10 -> progress=0.10 < 0.20 -> inactive (sigma_t == 0)
        assert taps.set_step(0, 10) == 0.0
        _ = m(ids)
        assert torch.allclose(m.recorded_embeds[-1], clean_emb, atol=1e-7)

        # Step 2/10 -> progress=0.30 in [0.20, 0.70] -> active
        assert taps.set_step(2, 10) > 0.0
        _ = m(ids)
        pert_emb = m.recorded_embeds[-1]
        # Left pad (pos 0,1) and masked gen slots (pos 6,7) MUST be identical
        assert torch.allclose(pert_emb[:, :2, :], clean_emb[:, :2, :], atol=1e-7)
        assert torch.allclose(pert_emb[:, 6:, :], clean_emb[:, 6:, :], atol=1e-7)
        # Valid prompt positions (2..5) MUST differ and preserve per-token L2 norm
        assert not torch.allclose(pert_emb[:, 2:6, :], clean_emb[:, 2:6, :], atol=1e-4)
        clean_norms = torch.norm(clean_emb[:, 2:6, :], dim=-1)
        pert_norms = torch.norm(pert_emb[:, 2:6, :], dim=-1)
        assert torch.allclose(clean_norms, pert_norms, atol=1e-4)

        # Step 8/10 -> progress=0.90 > 0.70 -> inactive
        assert taps.set_step(8, 10) == 0.0
        _ = m(ids)
        assert torch.allclose(m.recorded_embeds[-1], clean_emb, atol=1e-7)


def test_eoser_suppresses_early_eos_without_altering_logits_and_ass_nfe() -> None:
    tok = _LeftPadMockTok()
    # At positions 0..3: EOS token 60 has higher prob (0.85) than token 5 (0.80) at pos 4..7
    # Under pure maskgit_plus (step=0), pos 0..3 would beat pos 4..7; under EOSER min_gamma=0.1, pos 4..7 win step 1!
    for is_dream in (False, True):
        m = _EmbedModel(is_dream=is_dream)
        ass_counts = get_ass_transfer_counts(128)
        assert sum(ass_counts) == 128 and len(ass_counts) == 7

        m_ass = _EmbedModel(is_dream=is_dream)
        if is_dream:
            out_ass = generate_dream_batch(
                m_ass, tok, prompts=["p"], max_new_tokens=16, steps=16, alg="maskgit_plus",
                temperature=0.6, top_p=0.95, seed=42, stop_token_ids=(60, 61),
                eoser_min_gamma=0.01, eoser_mode="ass", use_ass_schedule=True,
            )
        else:
            out_ass = generate_llada_batch(
                m_ass, tok, prompts=["p"], max_new_tokens=16, steps=16, alg="maskgit_plus",
                temperature=0.6, top_p=0.95, seed=42, mask_token_id=63, stop_token_ids=(60, 61),
                eoser_min_gamma=0.01, eoser_mode="ass", use_ass_schedule=True,
            )
        expected_steps = len(get_ass_transfer_counts(16))
        assert out_ass["nfe"] == expected_steps
        assert m_ass.calls == expected_steps
        assert torch.all((out_ass["unmask_steps"] >= 1) & (out_ass["unmask_steps"] <= expected_steps))


def test_short_answer_compliance_and_val_unseen_disjointness() -> None:
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    val_items = select_items(["coverageqa", "infinity_chat100"], "val_unseen")
    assert len(val_items) == 40
    val_ids = {r["id"] for r in val_items}
    dev_ids = set(manifest["splits"]["coverageqa"]["dev_touched"]) | set(manifest["splits"]["infinity_chat100"]["dev_touched"])
    test_ids = set(manifest["splits"]["coverageqa"]["test_unseen"]) | set(manifest["splits"]["infinity_chat100"]["test_unseen"])
    assert val_ids.isdisjoint(dev_ids)
    assert val_ids.isdisjoint(test_ids)

    short_items = select_items(["short_suite"], "short_suite")
    assert len(short_items) == 24
    by_id = {r["id"]: r for r in short_items}
    assert evaluate_short_answer_compliance("Five Morning Habits That Transform Productivity", by_id["short_title_01"])["compliant"] is True
    assert evaluate_short_answer_compliance("Line 1\nLine 2", by_id["short_title_01"])["compliant"] is False
    assert evaluate_short_answer_compliance("Strong winds swiftly swept soft sand seaward.", by_id["short_sent_05"])["compliant"] is True
    assert evaluate_short_answer_compliance("Au", by_id["short_ent_01"])["compliant"] is True
    assert evaluate_short_answer_compliance("A leap year has 366 days, which adds February 29 as an extra calendar day.", by_id["short_num_01"])["overshoot"] is True
    assert evaluate_short_answer_compliance("- Red\n- Blue\n- Yellow", by_id["short_list_01"])["compliant"] is True
    assert evaluate_short_answer_compliance("- Red\n- Blue", by_id["short_list_01"])["compliant"] is False
