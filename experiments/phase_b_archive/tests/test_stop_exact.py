"""stop-exact sampling: stop decided at raw probability, temperature/top-p only inside content (torch only)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.llada_sampler import _top_p_logits, generate_llada_batch, stop_exact_probs
from src.model_loader import generate_dream_batch
from src.phase_aware_sampler import PhaseAwareConfig
from src.trajectory_logger import DreamTrajectoryLogger

VOCAB, MASK = 16, 15
STOPS = (13, 14)
CONTENT = list(range(10))


def _logits(shape=(2, 3), seed=0) -> torch.Tensor:
    torch.manual_seed(seed)
    out = torch.randn((*shape, VOCAB)) * 2
    out[..., MASK] = -1e4
    return out


# --- the distribution --------------------------------------------------------


@pytest.mark.parametrize("temperature", [0.2, 0.6, 1.5])
def test_stop_tokens_keep_their_raw_probability_at_any_temperature(temperature):
    logits = _logits()
    probs = stop_exact_probs(logits, STOPS, temperature=temperature, top_p=0.95)
    raw = F.softmax(logits, dim=-1)
    for stop in STOPS:
        assert torch.allclose(probs[..., stop], raw[..., stop])
    assert torch.allclose(probs.sum(-1), torch.ones(2, 3))


def test_content_is_tempered_and_truncated_among_content_tokens_only():
    logits = _logits()
    probs = stop_exact_probs(logits, STOPS, temperature=0.6, top_p=0.9)
    content = logits.clone()
    content[..., list(STOPS)] = float("-inf")
    expected = F.softmax(_top_p_logits(content / 0.6, 0.9), dim=-1)
    stop_mass = probs[..., list(STOPS)].sum(-1, keepdim=True)
    got = probs.clone()
    got[..., list(STOPS)] = 0.0
    assert torch.allclose(got, expected * (1 - stop_mass), atol=1e-6)


def test_temperature_one_without_top_p_is_the_model_distribution():
    logits = _logits()
    probs = stop_exact_probs(logits, STOPS, temperature=1.0, top_p=1.0)
    assert torch.allclose(probs, F.softmax(logits, dim=-1), atol=1e-6)


def test_a_position_that_is_certainly_a_stop_stays_finite():
    logits = torch.full((1, 1, VOCAB), -1e4)
    logits[..., 14] = 50.0
    probs = stop_exact_probs(logits, STOPS, temperature=0.6, top_p=0.95)
    assert torch.isfinite(probs).all()
    assert probs[0, 0, 14] == pytest.approx(1.0)


def test_stop_exact_needs_a_positive_temperature():
    with pytest.raises(ValueError):
        stop_exact_probs(_logits(), STOPS, temperature=0.0, top_p=0.95)


# --- samplers: stop holds 0.7 of the mass, content is spread over ten tokens ------------------


def _flat_logits(shape) -> torch.Tensor:
    probs = torch.full((VOCAB,), 1e-12)
    probs[STOPS[1]] = 0.7
    probs[CONTENT] = 0.03
    return probs.log().expand(*shape, VOCAB).clone()


class _Tok:
    pad_token_id = 0

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = torch.tensor([[10, 11]] * len(prompts))
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(str(int(t)) for t in token_ids)


class _LLaDA:
    device = torch.device("cpu")
    config = SimpleNamespace(mask_token_id=MASK)

    def __call__(self, input_ids, attention_mask=None, use_cache=False):
        return SimpleNamespace(logits=_flat_logits(input_ids.shape))


class _Dream:
    """Dream stand-in: custom loops call it directly; `diffusion_generate` samples like upstream."""

    device = torch.device("cpu")
    config = SimpleNamespace(mask_token_id=MASK)

    def __init__(self):
        self.sampling = None

    def __call__(self, x, attention_mask=None, tok_idx=None):
        return SimpleNamespace(logits=_flat_logits(x.shape))

    def diffusion_generate(self, input_ids, attention_mask=None, max_new_tokens=0, steps=1, temperature=1.0,
                           top_p=None, generation_logits_hook_func=None, generation_tokens_hook_func=None, **_):
        self.sampling = (temperature, top_p)
        plen = input_ids.shape[1]
        x = torch.cat([input_ids, torch.full((len(input_ids), max_new_tokens), MASK)], dim=1)
        x = generation_tokens_hook_func(None, x, None)
        logits = generation_logits_hook_func(0, x, _flat_logits(x.shape))
        scaled = logits[:, plen:] / temperature
        if top_p is not None and top_p < 1:
            scaled = _top_p_logits(scaled, top_p)
        x[:, plen:] = torch.distributions.Categorical(probs=F.softmax(scaled, dim=-1)).sample()
        x = generation_tokens_hook_func(0, x, logits)
        return SimpleNamespace(sequences=x)


def _stop_share(out) -> float:
    return float(torch.isin(out["gen_ids"], torch.tensor(STOPS)).float().mean())


def _llada(alg="entropy", **kw):
    return generate_llada_batch(
        _LLaDA(), _Tok(), ["p"] * 8, max_new_tokens=256, steps=1, alg=alg,
        temperature=0.6, top_p=0.95, seed=0, mask_token_id=MASK, stop_token_ids=STOPS, **kw,
    )


def _dream(alg="entropy", model=None, **kw):
    return generate_dream_batch(
        model or _Dream(), _Tok(), ["p"] * 8, max_new_tokens=256, steps=1, alg=alg,
        temperature=0.6, top_p=0.95, seed=0, stop_token_ids=STOPS, **kw,
    )


@pytest.mark.parametrize("alg", ["entropy", "maskgit_plus", "topk_margin", "explicit_ltr"])
def test_llada_draws_stops_at_the_model_rate_only_with_stop_exact(alg):
    assert _stop_share(_llada(alg)) > 0.95  # temperature 0.6 inflates a 0.7 stop probability
    assert _stop_share(_llada(alg, stop_exact=True)) == pytest.approx(0.7, abs=0.04)


def test_llada_still_records_raw_probabilities():
    out = _llada(stop_exact=True)
    stops = torch.isin(out["gen_ids"], torch.tensor(STOPS))
    assert torch.allclose(out["unmask_probs"][stops], torch.tensor(0.7), atol=1e-5)
    assert torch.allclose(out["unmask_probs"][~stops], torch.tensor(0.03), atol=1e-5)


@pytest.mark.parametrize("alg", ["entropy", "explicit_ltr"])
def test_dream_draws_stops_at_the_model_rate_only_with_stop_exact(alg):
    assert _stop_share(_dream(alg)) > 0.95
    assert _stop_share(_dream(alg, stop_exact=True)) == pytest.approx(0.7, abs=0.04)


def test_dream_upstream_sampler_is_not_tempered_a_second_time():
    model = _Dream()
    out = _dream(model=model, stop_exact=True)
    assert model.sampling == (1.0, 1.0)
    stops = torch.isin(out["gen_ids"], torch.tensor(STOPS))
    assert torch.allclose(out["unmask_probs"][stops], torch.tensor(0.7), atol=1e-5)


def test_dream_logger_rewrites_generated_positions_only():
    logger = DreamTrajectoryLogger(
        prompt_len=2, total_steps=2, mask_token_id=MASK, stop_token_ids=STOPS, stop_exact=(0.6, 0.95)
    )
    logits = _logits((1, 6))
    x = torch.tensor([[1, 2, MASK, MASK, MASK, MASK]])
    out = logger.logits_hook(0, x, logits.clone())
    assert torch.equal(out[:, :2], logits[:, :2])
    expected = stop_exact_probs(logits[:, 2:], STOPS, temperature=0.6, top_p=0.95)
    assert torch.allclose(F.softmax(out[:, 2:], dim=-1), expected, atol=1e-6)


@pytest.mark.parametrize("runner", [_llada, _dream])
def test_stop_exact_does_not_combine_with_phase_aware(runner):
    with pytest.raises(ValueError):
        runner("phase_aware", stop_exact=True, pa_config=PhaseAwareConfig())
