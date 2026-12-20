"""CPSC: contrast content tokens against the blank-canvas prior; the stop decision stays raw (torch only)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.prior_contrast import (
    ContrastState,
    PriorContrast,
    prior_contrast_probs,
    static_log_prior,
)
from src.trajectory_logger import DreamTrajectoryLogger

VOCAB, MASK = 16, 15
STOPS = (13, 14)


def _probs(values: dict[int, float]) -> torch.Tensor:
    p = torch.full((VOCAB,), 1e-9)
    for token, prob in values.items():
        p[token] = prob
    return p / p.sum()


def _one(p: torch.Tensor) -> torch.Tensor:
    return p.log().reshape(1, 1, VOCAB)


# --- the distribution --------------------------------------------------------


def test_stop_tokens_keep_their_raw_probability_for_any_strength():
    logits = torch.randn(2, 3, VOCAB)
    prior = F.log_softmax(torch.randn(2, 3, VOCAB), dim=-1)
    raw = F.softmax(logits, dim=-1)
    for lam in (0.0, 0.3, 2.0):
        out = prior_contrast_probs(logits, STOPS, prior, lam, alpha=0.1)
        assert torch.allclose(out[..., list(STOPS)], raw[..., list(STOPS)])
        assert torch.allclose(out.sum(-1), torch.ones(2, 3))


def test_zero_strength_is_the_content_head_of_the_model_distribution():
    p = _probs({0: 0.5, 1: 0.2, 2: 0.04, 14: 0.2})
    out = prior_contrast_probs(_one(p), STOPS, torch.zeros(1, 1, VOCAB), 0.0, alpha=0.1)[0, 0]
    # token 2 is below 0.1 x the best content token, so it leaves the head; the rest keep their ratio
    assert out[2] == 0
    assert out[0] / out[1] == pytest.approx(2.5, rel=1e-4)
    assert out[14] == pytest.approx(p[14].item(), rel=1e-4)


def test_strength_moves_mass_away_from_tokens_the_blank_canvas_expected():
    p = _probs({0: 0.4, 1: 0.4})
    prior = _probs({0: 0.8, 1: 0.1}).log().reshape(1, 1, VOCAB)
    out = prior_contrast_probs(_one(p), STOPS, prior, 0.5, alpha=0.1)[0, 0]
    # equal current probability, 8x more expected a priori -> divided by 8 ** 0.5
    assert out[1] / out[0] == pytest.approx(8.0 ** 0.5, rel=1e-4)


def test_an_unlikely_token_is_not_promoted_from_outside_the_head():
    p = _probs({0: 0.9, 1: 1e-4})
    prior = _probs({0: 0.9, 1: 1e-8}).log().reshape(1, 1, VOCAB)
    out = prior_contrast_probs(_one(p), STOPS, prior, 3.0, alpha=0.1)[0, 0]
    assert out[1] == 0


def test_infinitely_unlikely_prior_stays_finite():
    p = _probs({0: 0.6, 1: 0.3})
    prior = torch.full((1, 1, VOCAB), float("-inf"))
    for lam in (0.0, 0.5):
        out = prior_contrast_probs(_one(p), STOPS, prior, lam, alpha=0.1)
        assert torch.isfinite(out).all()
        assert out.sum() == pytest.approx(1.0)


# --- the state that remembers the blank canvas -------------------------------


def test_the_first_call_must_see_a_blank_canvas():
    state = ContrastState(PriorContrast(lam=0.5))
    with pytest.raises(ValueError):
        state.probs(torch.randn(1, 4, VOCAB), torch.tensor([[True, True, False, True]]), STOPS)


def test_nothing_is_subtracted_while_the_canvas_is_blank_and_the_first_prior_is_kept():
    first = _one(_probs({0: 0.8, 1: 0.1})).expand(1, 2, VOCAB).clone()
    later = _one(_probs({0: 0.4, 1: 0.4})).expand(1, 2, VOCAB).clone()
    state = ContrastState(PriorContrast(lam=0.5))
    blank = torch.tensor([[True, True]])
    at_start = state.probs(first, blank, STOPS)
    assert torch.allclose(at_start, prior_contrast_probs(first, STOPS, F.log_softmax(first, -1), 0.0, alpha=0.1))
    after = state.probs(later, torch.tensor([[False, True]]), STOPS)
    assert torch.allclose(after, prior_contrast_probs(later, STOPS, F.log_softmax(first, -1), 0.5, alpha=0.1))


def test_a_static_prior_replaces_the_canvas_prior():
    static = _probs({0: 0.01, 1: 0.8}).log()
    state = ContrastState(PriorContrast(lam=0.5, static_log_prior=static))
    logits = _one(_probs({0: 0.4, 1: 0.4}))
    state.probs(logits.expand(1, 2, VOCAB).clone(), torch.tensor([[True, True]]), STOPS)
    out = state.probs(logits.expand(1, 2, VOCAB).clone(), torch.tensor([[False, True]]), STOPS)[0, 1]
    assert out[0] > out[1]


def test_subtracting_the_current_prediction_is_pure_temperature_inside_the_head():
    first = _one(_probs({0: 0.8, 1: 0.1})).expand(1, 2, VOCAB).clone()
    later = _one(_probs({0: 0.6, 1: 0.15})).expand(1, 2, VOCAB).clone()
    state = ContrastState(PriorContrast(lam=0.5, self_prior=True))
    state.probs(first, torch.tensor([[True, True]]), STOPS)
    out = state.probs(later, torch.tensor([[False, True]]), STOPS)[0, 1]
    # lam = 0.5 means temperature 1 / (1 - 0.5) = 2: a 4:1 ratio becomes 2:1
    assert out[0] / out[1] == pytest.approx(2.0, rel=1e-4)


def test_static_log_prior_leaves_the_asked_question_out(tmp_path):
    path = tmp_path / "freq.npz"
    np.savez(path, ids=np.array(["a", "b"]), question=np.array([0, 0, 1]), token=np.array([3, 4, 4]),
             count=np.array([90, 10, 30]))
    for_a = static_log_prior(path, "a", VOCAB)
    # only question b's counts remain: token 4 seen 30 times, token 3 never
    assert for_a[4].exp() == pytest.approx(31 / (30 + VOCAB), rel=1e-5)
    assert for_a[3].exp() == pytest.approx(1 / (30 + VOCAB), rel=1e-5)
    with pytest.raises(KeyError):
        static_log_prior(path, "missing", VOCAB)


# --- samplers ----------------------------------------------------------------


class _Tok:
    pad_token_id = 0

    def __call__(self, prompts, return_tensors="pt", padding=True):
        n = len(prompts)
        return {"input_ids": torch.ones(n, 2, dtype=torch.long), "attention_mask": torch.ones(n, 2, dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


class _Model:
    """Blank canvas: token 0 is strongly expected. Once anything is revealed, tokens 0 and 1 are tied."""

    device = torch.device("cpu")
    config = SimpleNamespace(mask_token_id=MASK)

    def __call__(self, x, attention_mask=None, use_cache=False, **kwargs):
        generated = x[:, 2:]
        blank = bool((generated == MASK).all())
        p = _probs({0: 0.8, 1: 0.1} if blank else {0: 0.45, 1: 0.45})
        return SimpleNamespace(logits=p.log().expand(x.shape[0], x.shape[1], VOCAB).clone())


def _run(lam: float, n: int = 64, length: int = 16):
    return generate_llada_batch(
        _Model(), _Tok(), ["q"] * n, max_new_tokens=length, steps=length, alg="explicit_ltr", temperature=1.0,
        top_p=1.0, mask_token_id=MASK, stop_token_ids=STOPS, contrast=PriorContrast(lam=lam),
    )


def test_llada_sampler_applies_the_contrast_only_after_the_first_commit():
    plain = _run(0.0)["gen_ids"]
    strong = _run(2.0)["gen_ids"]
    # position 0 is drawn on the blank canvas: identical rule for both
    assert (plain[:, 0] == 0).float().mean() > 0.75
    assert (strong[:, 0] == 0).float().mean() > 0.75
    # later positions: token 0 was expected 8x more than token 1, strength 2 removes almost all of it
    assert (plain[:, 1:] == 0).float().mean() == pytest.approx(0.5, abs=0.07)
    assert (strong[:, 1:] == 0).float().mean() < 0.05


def test_llada_sampler_rejects_combining_contrast_with_stop_exact():
    with pytest.raises(ValueError):
        generate_llada_batch(
            _Model(), _Tok(), ["q"], max_new_tokens=4, steps=4, alg="entropy", temperature=1.0, top_p=1.0,
            mask_token_id=MASK, stop_token_ids=STOPS, stop_exact=True, contrast=PriorContrast(lam=0.3),
        )


def test_dream_logger_hands_downstream_the_contrasted_distribution():
    logger = DreamTrajectoryLogger(prompt_len=1, total_steps=4, mask_token_id=MASK, stop_token_ids=STOPS,
                                   contrast=PriorContrast(lam=2.0))
    blank = torch.tensor([[1, MASK, MASK]])
    first = _one(_probs({0: 0.8, 1: 0.1})).expand(1, 3, VOCAB).clone()
    logger.logits_hook(0, blank, first)
    later = _one(_probs({0: 0.45, 1: 0.45})).expand(1, 3, VOCAB).clone()
    out = logger.logits_hook(1, torch.tensor([[1, 0, MASK]]), later.clone())
    probs = out.softmax(-1)[0, 2]
    assert probs[1] / probs[0] == pytest.approx(64.0, rel=1e-3)
    # the prompt part of the logits is untouched
    assert torch.allclose(out[:, :1], later[:, :1])


def test_dream_sampling_is_not_tempered_twice():
    seen = {}

    class _Dream:
        device = torch.device("cpu")
        config = SimpleNamespace(mask_token_id=MASK)

        def diffusion_generate(self, input_ids, **kwargs):
            seen.update(temperature=kwargs["temperature"], top_p=kwargs["top_p"])
            x = F.pad(input_ids, (0, kwargs["max_new_tokens"]), value=0)
            return SimpleNamespace(sequences=x)

    generate_dream_batch(_Dream(), _Tok(), ["q"], max_new_tokens=4, steps=4, alg="entropy", temperature=0.6,
                         top_p=0.95, stop_token_ids=STOPS, contrast=PriorContrast(lam=0.3))
    assert seen == {"temperature": 1.0, "top_p": 1.0}
