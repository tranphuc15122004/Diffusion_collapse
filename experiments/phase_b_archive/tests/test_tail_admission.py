"""Tail admission: which tokens outside the content head may be sampled (torch only)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.tail_admission import TailAdmission, TailState
from src.trajectory_logger import DreamTrajectoryLogger

VOCAB, MASK = 16, 15
STOPS = (13, 14)


def _logits(probs: dict[int, float]) -> torch.Tensor:
    p = torch.full((VOCAB,), 1e-9)
    for token, prob in probs.items():
        p[token] = prob
    return (p / p.sum()).log().reshape(1, 1, VOCAB)


BLANK = torch.tensor([[True]])


def _tail_dist(mode: str, k: int, before: dict[int, float], now: dict[int, float]) -> torch.Tensor:
    state = TailState(TailAdmission(mode=mode, k=k, alpha=0.1))
    state.probs(_logits(before), BLANK, STOPS)
    return state.probs(_logits(now), BLANK, STOPS)[0, 0]


# Token 0 is the head; tokens 1-3 sit below 0.1 x the head, at ranks 2-4.
NOW = {0: 0.80, 1: 0.05, 2: 0.04, 3: 0.03}


def test_the_first_step_admits_only_the_head():
    state = TailState(TailAdmission(mode="persist", k=3, alpha=0.1))
    out = state.probs(_logits(NOW), BLANK, STOPS)[0, 0]
    assert out[0] > 0.99 and out[1:4].sum() < 1e-6


def test_a_tail_token_is_admitted_only_if_it_was_in_the_top_k_at_both_steps():
    before = {0: 0.80, 1: 0.05, 2: 1e-6, 3: 0.03, 4: 0.04}  # before: top 3 = tokens 0, 1, 4; token 2 is far below
    out = _tail_dist("persist", 3, before, NOW)
    assert out[1] > 0          # top-3 now (1, 2, 0) and top-3 before (0, 1, 4)
    assert out[2] == 0         # top-3 now but not before: appeared too recently
    assert out[3] == 0         # not in the top 3 now


def test_top_k_alone_does_not_look_at_history():
    before = {0: 0.80, 1: 0.05, 2: 1e-6, 3: 0.03, 4: 0.04}
    persistent = _tail_dist("persist", 3, before, NOW)
    current_only = _tail_dist("topk", 3, before, NOW)
    assert persistent[2] == 0 and current_only[2] > 0
    assert current_only[1] > 0 and current_only[3] == 0


def test_stop_tokens_keep_the_model_probability_in_every_mode():
    now = {**NOW, 14: 0.2}
    for mode in ("persist", "topk", "random"):
        out = _tail_dist(mode, 3, now, now)
        raw = F.softmax(_logits(now), dim=-1)[0, 0]
        assert out[14] == pytest.approx(raw[14].item(), rel=1e-5)
        assert out.sum() == pytest.approx(1.0, abs=1e-5)


def test_random_thinning_keeps_the_admitted_tail_mass_of_the_history_rule_on_average():
    torch.manual_seed(0)
    n = 4000
    before = _logits({0: 0.80, 1: 0.05, 2: 1e-6, 3: 0.03, 4: 0.04}).expand(n, 1, VOCAB).clone()
    now = _logits(NOW).expand(n, 1, VOCAB).clone()
    mask = torch.ones(n, 1, dtype=torch.bool)

    def tail_mass(mode: str) -> float:
        state = TailState(TailAdmission(mode=mode, k=3, alpha=0.1))
        state.probs(before, mask, STOPS)
        out = state.probs(now, mask, STOPS)
        return float(out[..., 1:].sum(-1).mean())

    # the random rule thins the whole tail to the same *share* of mass the history rule keeps
    reference = TailState(TailAdmission(mode="persist", k=3, alpha=0.1))
    reference.probs(before, mask, STOPS)
    ref_out = reference.probs(now, mask, STOPS)
    persist_tail = float(ref_out[..., 1:13].sum(-1).mean())
    random_tail = tail_mass("random")
    assert persist_tail > 0
    assert random_tail == pytest.approx(persist_tail, abs=0.03)


def test_the_head_is_never_removed():
    out = _tail_dist("random", 2, NOW, NOW)
    assert out[0] > 0.5


def test_invalid_settings_are_rejected():
    for bad in (dict(mode="nope"), dict(k=0), dict(alpha=0.0)):
        with pytest.raises(ValueError):
            TailAdmission(**{"mode": "persist", "k": 3, "alpha": 0.1, **bad})


# --- samplers ----------------------------------------------------------------


class _Tok:
    pad_token_id = 0

    def __call__(self, prompts, return_tensors="pt", padding=True):
        n = len(prompts)
        return {"input_ids": torch.ones(n, 2, dtype=torch.long), "attention_mask": torch.ones(n, 2, dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


class _Model:
    device = torch.device("cpu")
    config = SimpleNamespace(mask_token_id=MASK)

    def __call__(self, x, attention_mask=None, use_cache=False, **kwargs):
        logits = _logits({0: 0.80, 1: 0.05, 2: 0.04, 3: 0.03})
        return SimpleNamespace(logits=logits.expand(x.shape[0], x.shape[1], VOCAB).clone())


def _run(mode: str, n: int = 64):
    return generate_llada_batch(
        _Model(), _Tok(), ["q"] * n, max_new_tokens=12, steps=12, alg="explicit_ltr", temperature=1.0, top_p=1.0,
        mask_token_id=MASK, stop_token_ids=STOPS, tail=TailAdmission(mode=mode, k=4, alpha=0.1),
    )["gen_ids"]


def test_llada_sampler_uses_the_tail_only_after_a_previous_step_exists():
    ids = _run("persist")
    assert set(ids[:, 0].tolist()) == {0}                     # step 1: head only
    assert (ids[:, 1:] != 0).float().mean() > 0.05            # later steps admit the persistent tail


def test_llada_sampler_rejects_combining_tail_with_other_interventions():
    with pytest.raises(ValueError):
        generate_llada_batch(
            _Model(), _Tok(), ["q"], max_new_tokens=4, steps=4, alg="entropy", temperature=1.0, top_p=1.0,
            mask_token_id=MASK, stop_token_ids=STOPS, stop_exact=True, tail=TailAdmission(mode="persist"),
        )


def test_dream_logger_hands_downstream_the_admitted_distribution():
    logger = DreamTrajectoryLogger(prompt_len=1, total_steps=4, mask_token_id=MASK, stop_token_ids=STOPS,
                                   tail=TailAdmission(mode="persist", k=4, alpha=0.1))
    base = _logits(NOW).expand(1, 3, VOCAB).clone()
    logger.logits_hook(0, torch.tensor([[1, MASK, MASK]]), base.clone())
    out = logger.logits_hook(1, torch.tensor([[1, 0, MASK]]), base.clone())
    probs = out.softmax(-1)[0, 2]
    assert probs[1] > 0 and torch.isfinite(out[:, 1:]).any()
    assert torch.allclose(out[:, :1], base[:, :1])


def test_dream_sampling_is_not_tempered_twice():
    seen = {}

    class _Dream:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=MASK)

        def diffusion_generate(self, input_ids, **kwargs):
            seen.update(temperature=kwargs["temperature"], top_p=kwargs["top_p"])
            return SimpleNamespace(sequences=F.pad(input_ids, (0, kwargs["max_new_tokens"]), value=0))

    generate_dream_batch(_Dream(), _Tok(), ["q"], max_new_tokens=4, steps=4, alg="entropy", temperature=0.6,
                         top_p=0.95, stop_token_ids=STOPS, tail=TailAdmission(mode="persist"))
    assert seen == {"temperature": 1.0, "top_p": 1.0}


def test_llada_phase_aware_accepts_tail_and_draws_only_admitted_tokens():
    from src.phase_aware_sampler import PhaseAwareConfig

    ids = generate_llada_batch(
        _Model(), _Tok(), ["q"] * 64, max_new_tokens=12, steps=6, alg="phase_aware", temperature=1.0, top_p=1.0,
        mask_token_id=MASK, stop_token_ids=STOPS, tail=TailAdmission(mode="topk", k=4, alpha=0.1),
        pa_config=PhaseAwareConfig(),
    )["gen_ids"]
    assert set(ids.flatten().tolist()) <= {0, 1, 2, 3}        # top-4 of the toy distribution; stops have p ~ 1e-9
    assert (ids != 0).float().mean() > 0.05                    # the tail beyond the head is really sampled


def test_llada_phase_aware_still_rejects_prior_contrast():
    from src.phase_aware_sampler import PhaseAwareConfig
    from src.prior_contrast import PriorContrast

    with pytest.raises(ValueError):
        generate_llada_batch(
            _Model(), _Tok(), ["q"], max_new_tokens=4, steps=4, alg="phase_aware", temperature=1.0, top_p=1.0,
            mask_token_id=MASK, stop_token_ids=STOPS, contrast=PriorContrast(lam=0.5), pa_config=PhaseAwareConfig(),
        )


def _probs(cfg: TailAdmission, p: dict[int, float]) -> torch.Tensor:
    state = TailState(cfg)
    return state.probs(_logits(p), BLANK, STOPS)[0, 0]


def test_stop_exemption_keeps_a_small_raw_stop_probability_and_the_ablation_drops_it():
    # token 14 is a stop with p = 0.003, far below the top-2 (tokens 0 and 1)
    p = {0: 0.70, 1: 0.25, 2: 0.04, 3: 0.007, 14: 0.003}
    kept = _probs(TailAdmission(mode="topk", k=2, alpha=0.1), p)
    dropped = _probs(TailAdmission(mode="topk", k=2, alpha=0.1, exempt_stop=False), p)
    assert kept[14] == pytest.approx(0.003, rel=1e-3)
    assert dropped[14] == 0 and dropped.sum() == pytest.approx(1.0, abs=1e-5)


def test_without_the_head_only_the_top_k_is_admitted():
    p = {0: 0.50, 1: 0.30, 2: 0.16, 3: 0.04}
    with_head = _probs(TailAdmission(mode="topk", k=1, alpha=0.1), p)       # head: 0, 1, 2 (>= 0.05); token 3 is below
    no_head = _probs(TailAdmission(mode="topk", k=1, alpha=0.1, use_head=False), p)
    assert with_head[1] > 0 and with_head[2] > 0 and with_head[3] == 0
    assert no_head[0] > 0.99 and no_head[1:4].sum() < 1e-6


def test_ablation_switches_are_topk_only():
    for kwargs in (dict(exempt_stop=False), dict(use_head=False)):
        with pytest.raises(ValueError):
            TailAdmission(mode="persist", **kwargs)
