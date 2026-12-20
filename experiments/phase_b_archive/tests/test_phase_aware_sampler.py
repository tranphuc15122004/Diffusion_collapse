"""Phase B decoder: prefix-aware EOS deferral + phase-annealed position noise (CPU, torch only)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llada_sampler import generate_llada_batch
from src.model_loader import generate_dream_batch
from src.phase_aware_sampler import PhaseAwareConfig, parse_pa_config, phase_aware_step, tau_alg_at

VOCAB, MASK, STOP, CONTENT, OTHER = 16, 15, 14, 3, 4
QUIET = PhaseAwareConfig(tau_max=0.0)


def _logits(rows: list[dict[int, float]]) -> torch.Tensor:
    """Build [1, L, V] logits from one {token_id: logit} dict per position."""
    out = torch.full((1, len(rows), VOCAB), -30.0)
    for j, row in enumerate(rows):
        for tok, val in row.items():
            out[0, j, tok] = val
    return out


def _step(logits, x_gen, n_transfer, step=0, total=10, cfg=QUIET, temperature=0.0):
    return phase_aware_step(
        logits,
        x_gen,
        mask_token_id=MASK,
        stop_token_ids=(STOP,),
        step=step,
        total_steps=total,
        n_transfer=[n_transfer] * x_gen.shape[0],
        temperature=temperature,
        top_p=1.0,
        cfg=cfg,
    )


# --- schedule and config -----------------------------------------------------


def test_linear_noise_starts_at_tau_max_and_reaches_zero_at_anneal_end():
    cfg = PhaseAwareConfig(tau_max=1.2, anneal_end_frac=0.5, schedule="linear")
    taus = [tau_alg_at(i, 20, cfg) for i in range(20)]
    assert taus[0] == pytest.approx(1.2)
    assert taus[5] == pytest.approx(0.6)
    assert taus[10:] == [0.0] * 10
    assert all(a >= b for a, b in zip(taus, taus[1:]))


def test_cosine_and_constant_noise_schedules():
    cosine = PhaseAwareConfig(tau_max=1.0, anneal_end_frac=1.0, schedule="cosine")
    assert tau_alg_at(0, 10, cosine) == pytest.approx(1.0)
    assert tau_alg_at(5, 10, cosine) == pytest.approx(0.5)
    constant = PhaseAwareConfig(tau_max=0.7, schedule="constant")
    assert [tau_alg_at(i, 10, constant) for i in (0, 9)] == [0.7, 0.7]


def test_parse_pa_config_reads_overrides_and_rejects_mistakes():
    cfg = parse_pa_config('{"tau_max": 0.8, "eos_gate": "off"}')
    assert (cfg.tau_max, cfg.eos_gate, cfg.base_alg) == (0.8, "off", "entropy")
    assert parse_pa_config(None) == PhaseAwareConfig()
    for bad in ('{"tau": 1}', '{"eos_gate": "hard"}', '{"schedule": "step"}', '{"eos_defer_threshold": 1.5}'):
        with pytest.raises(ValueError):
            parse_pa_config(bad)


# --- one selection step ------------------------------------------------------


def test_stop_leaning_position_beyond_frontier_is_deferred():
    logits = _logits([{CONTENT: 2.0, OTHER: 1.0}, {CONTENT: 2.0, OTHER: 1.0}, {STOP: 20.0}])
    res = _step(logits, torch.full((1, 3), MASK), n_transfer=3)
    assert res.newly[0].tolist() == [True, True, False]
    assert res.tokens[0, 2].item() == MASK


def test_stop_commits_once_its_prefix_is_complete():
    logits = _logits([{CONTENT: 9.0}, {CONTENT: 9.0}, {STOP: 20.0}])
    x_gen = torch.tensor([[CONTENT, CONTENT, MASK]])
    res = _step(logits, x_gen, n_transfer=1)
    assert res.tokens[0, 2].item() == STOP


def test_first_position_never_commits_a_stop_token():
    logits = _logits([{STOP: 5.0, CONTENT: 1.0}])
    res = _step(logits, torch.full((1, 1), MASK), n_transfer=1)
    assert res.tokens[0, 0].item() == CONTENT


def test_commit_beyond_frontier_never_draws_a_stop_token():
    # Stop holds ~40% of the mass everywhere: below the 0.5 threshold, so positions stay eligible.
    row = {STOP: 0.0, CONTENT: -0.4, OTHER: -0.4}
    logits = _logits([row] * 6).repeat(64, 1, 1)
    torch.manual_seed(0)
    res = _step(logits, torch.full((64, 6), MASK), n_transfer=6, temperature=1.0)
    assert res.newly[:, 1:].any()
    assert not (res.tokens[:, 1:][res.newly[:, 1:]] == STOP).any()


def test_threshold_one_survives_positions_whose_nucleus_is_only_stop_tokens():
    # Two stop ids carry all the mass; their float32 sum often rounds to just under 1.
    torch.manual_seed(3)
    logits = torch.full((1, 256, VOCAB), -1e9)
    logits[..., STOP] = torch.randn(256)
    logits[..., OTHER] = torch.randn(256)
    res = phase_aware_step(
        logits, torch.full((1, 256), MASK), mask_token_id=MASK, stop_token_ids=(OTHER, STOP),
        step=0, total_steps=10, n_transfer=[256], temperature=1.0, top_p=1.0,
        cfg=PhaseAwareConfig(tau_max=0.0, eos_defer_threshold=1.0, min_active_tokens=0),
    )
    assert res.newly[0].nonzero().flatten().tolist() == [0]  # only the frontier may take a stop


def test_step_leaves_the_callers_logits_untouched():
    logits = _logits([{STOP: 5.0, CONTENT: 1.0}] * 3)
    before = logits.clone()
    _step(logits, torch.full((1, 3), MASK), n_transfer=3, temperature=1.0)
    assert torch.equal(logits, before)


def test_final_step_commits_every_remaining_position():
    logits = _logits([{CONTENT: 9.0}, {STOP: 20.0}, {STOP: 20.0}])
    res = _step(logits, torch.full((1, 3), MASK), n_transfer=1, step=9, total=10)
    assert res.newly.all()
    assert res.tokens[0].tolist() == [CONTENT, STOP, STOP]


def test_budget_limits_commits_per_step():
    logits = _logits([{CONTENT: 9.0}] * 5)
    res = _step(logits, torch.full((1, 5), MASK), n_transfer=2)
    assert int(res.newly.sum()) == 2


def test_position_noise_varies_order_only_while_tau_is_positive():
    logits = _logits([{CONTENT: 2.0, OTHER: 1.5}] * 8)

    def first_picks(cfg):
        picks = set()
        for seed in range(20):
            torch.manual_seed(seed)
            res = _step(logits, torch.full((1, 8), MASK), n_transfer=1, cfg=cfg)
            picks.add(int(res.newly[0].nonzero()[0]))
        return picks

    assert len(first_picks(PhaseAwareConfig(tau_max=1.0))) > 3
    assert len(first_picks(QUIET)) == 1


def test_late_phase_switches_the_position_score():
    # Position 0: two-way tie (low entropy, zero margin). Position 1: clear winner, flat tail.
    tie = {CONTENT: 10.0, OTHER: 10.0}
    peaked = {tok: 0.0 for tok in range(14)}
    peaked[CONTENT] = 3.0
    logits = _logits([tie, peaked])
    cfg = PhaseAwareConfig(tau_max=0.0, late_alg="topk_margin", switch_frac=0.5)
    early = _step(logits, torch.full((1, 2), MASK), n_transfer=1, step=0, cfg=cfg, temperature=1.0)
    late = _step(logits, torch.full((1, 2), MASK), n_transfer=1, step=5, cfg=cfg, temperature=1.0)
    assert early.newly[0].tolist() == [True, False]
    assert late.newly[0].tolist() == [False, True]


# --- end to end with a context-dependent EOS-flood model ----------------------


def _flood_logits(x_gen: torch.Tensor, answer_len: int = 12) -> torch.Tensor:
    """Premature-EOS toy: positions 2+ are sure of EOS until their prefix exists (later = surer)."""
    bsz, length = x_gen.shape
    out = torch.full((bsz, length, VOCAB), -30.0)
    for b in range(bsz):
        prefix_done = True
        for j in range(length):
            if prefix_done:
                out[b, j, CONTENT if j < answer_len else STOP] = 8.0
                out[b, j, OTHER] = 0.0
            elif j < 2:
                out[b, j, CONTENT], out[b, j, OTHER] = 4.0, 0.0
            else:
                out[b, j, STOP], out[b, j, OTHER] = 10.0 + 0.1 * j, 0.0
            prefix_done = prefix_done and bool(x_gen[b, j] != MASK)
    return out


class _Tok:
    pad_token_id = 0

    def __call__(self, prompts, return_tensors="pt", padding=True):
        ids = torch.tensor([[10, 11]] * len(prompts))
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(str(int(t)) for t in token_ids)


class _FloodLLaDA:
    def __init__(self):
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=MASK)
        self.calls = 0

    def __call__(self, input_ids, attention_mask=None, use_cache=False):
        self.calls += 1
        logits = torch.zeros((*input_ids.shape, VOCAB))
        logits[:, 2:] = _flood_logits(input_ids[:, 2:])
        return SimpleNamespace(logits=logits)


class _FloodDream:
    """Dream-style forward: logits at index i predict position i+1 (the sampler must shift)."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=MASK)
        self.calls = 0

    def __call__(self, x, attention_mask=None, tok_idx=None):
        self.calls += 1
        target = torch.zeros((*x.shape, VOCAB))
        target[:, 2:] = _flood_logits(x[:, 2:])
        return SimpleNamespace(logits=torch.cat([target[:, 1:], target[:, -1:]], dim=1))


def _first_stop(row: torch.Tensor) -> int:
    hits = (row == STOP).nonzero()
    return int(hits[0]) if len(hits) else len(row)


def _run_llada(alg, steps=32, **kw):
    model = _FloodLLaDA()
    out = generate_llada_batch(
        model, _Tok(), ["p", "p"], max_new_tokens=32, steps=steps, alg=alg,
        temperature=0.6, top_p=0.95, seed=1, mask_token_id=MASK, stop_token_ids=(STOP,), **kw,
    )
    return model, out


def _run_dream(alg, steps=32, **kw):
    model = _FloodDream()
    out = generate_dream_batch(
        model, _Tok(), ["p", "p"], max_new_tokens=32, steps=steps, alg=alg,
        temperature=0.6, top_p=0.95, seed=1, stop_token_ids=(STOP,), **kw,
    )
    return model, out


def test_baseline_entropy_is_truncated_by_the_flood():
    _, out = _run_llada("entropy")
    assert [_first_stop(r) for r in out["gen_ids"]] == [2, 2]


@pytest.mark.parametrize("steps", [32, 8])
def test_llada_phase_aware_reaches_the_natural_length(steps):
    model, out = _run_llada("phase_aware", steps=steps, pa_config=PhaseAwareConfig())
    assert model.calls == steps
    assert (out["gen_ids"] != MASK).all()
    assert ((out["unmask_steps"] >= 1) & (out["unmask_steps"] <= steps)).all()
    if steps == 32:
        assert [_first_stop(r) for r in out["gen_ids"]] == [12, 12]


def test_dream_phase_aware_reaches_the_natural_length_at_iso_nfe():
    model, out = _run_dream("phase_aware", pa_config=PhaseAwareConfig())
    assert model.calls == 32
    assert (out["gen_ids"] != MASK).all()
    assert ((out["unmask_steps"] >= 1) & (out["unmask_steps"] <= 32)).all()
    assert [_first_stop(r) for r in out["gen_ids"]] == [12, 12]


def test_gate_off_without_noise_reproduces_the_entropy_baseline():
    _, base = _run_llada("entropy", steps=8)
    _, ours = _run_llada("phase_aware", steps=8, pa_config=PhaseAwareConfig(eos_gate="off", tau_max=0.0))
    assert torch.equal(base["gen_ids"], ours["gen_ids"])
    assert torch.equal(base["unmask_steps"], ours["unmask_steps"])
    assert torch.allclose(base["unmask_probs"], ours["unmask_probs"])


@pytest.mark.parametrize("runner", [_run_llada, _run_dream])
@pytest.mark.parametrize("conflict", [{"alg_temp": 1.0}, {"eos_suppress_frac": 0.35}])
def test_phase_aware_rejects_knobs_it_would_silently_override(runner, conflict):
    with pytest.raises(ValueError):
        runner("phase_aware", pa_config=PhaseAwareConfig(), **conflict)
