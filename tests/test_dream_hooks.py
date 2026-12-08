"""R1 synthetic DreamModel test verifying shifted logits, online hooks, left-padding, and leave-entity masking."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics.trajectory import compute_leave_entity_masked_prob, compute_unmask_order_metrics
from src.trajectory_logger import DreamTrajectoryLogger

DREAM_REPO = "Dream-org/Dream-v0-Instruct-7B"


@pytest.fixture(scope="module")
def tiny_dream():
    DreamConfig = get_class_from_dynamic_module("configuration_dream.DreamConfig", DREAM_REPO)
    DreamModel = get_class_from_dynamic_module("modeling_dream.DreamModel", DREAM_REPO)

    cfg = DreamConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        mask_token_id=255,
        bos_token_id=253,
        eos_token_id=254,
        pad_token_id=254,
        _attn_implementation="sdpa",
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = DreamModel(cfg).to(device=device, dtype=dtype).eval()
    return model, cfg, device


@pytest.mark.parametrize("alg", ["entropy", "maskgit_plus", "topk_margin", "origin"])
def test_dream_online_hooks_and_left_padding(tiny_dream, alg: str):
    model, cfg, device = tiny_dream
    torch.manual_seed(42)

    # Simulate left-padded batch of 2 prompts of different lengths (pad=254 on left)
    input_ids = torch.tensor(
        [
            [254, 254, 10, 11, 12, 13],
            [20, 21, 22, 23, 24, 25],
        ],
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
        device=device,
    )

    steps = 8
    max_new = 12
    logger = DreamTrajectoryLogger(
        prompt_len=input_ids.shape[1],
        total_steps=steps,
        mask_token_id=cfg.mask_token_id,
    )

    out = model.diffusion_generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new,
        steps=steps,
        temperature=1.0,
        top_p=0.95,
        alg=alg,
        alg_temp=0.0,
        return_dict_in_generate=True,
        output_history=False,
        generation_logits_hook_func=logger.logits_hook,
        generation_tokens_hook_func=logger.tokens_hook,
    )

    summary = logger.summary()
    ent = summary["step_mask_entropy"]
    ustep = summary["unmask_steps"]
    uprob = summary["unmask_probs"]

    assert out.sequences.shape == (2, 6 + max_new)
    assert ent.shape == (2, steps)
    assert torch.all(torch.isfinite(ent)) and torch.all(ent >= 0.0)
    assert ustep.shape == (2, max_new)
    assert torch.all((ustep >= 1) & (ustep <= steps))
    assert uprob.shape == (2, max_new)
    assert torch.all(torch.isfinite(uprob)) and torch.all((uprob > 0.0) & (uprob <= 1.0))
    # No remaining [MASK] tokens at end of diffusion
    assert torch.all(out.sequences[:, 6:] != cfg.mask_token_id)

    order = compute_unmask_order_metrics(ustep.numpy())
    assert -1.0 <= order["rho_ltr"] <= 1.0

    # Verify leave-entity-masked Delta C_wrong helper runs and returns valid prob
    p_final = compute_leave_entity_masked_prob(
        model,
        out.sequences[:1],
        entity_span=(8, 11),
        mask_token_id=cfg.mask_token_id,
        shift_logits=True,
    )
    assert 0.0 < p_final <= 1.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dream_entropy_numerical_validity_all_dtypes(dtype: torch.dtype):
    """Checklist #1 & #2: logits_hook output prevents 1e-10 underflow NaNs in fp16/bf16/fp32."""
    sample_tokens = get_class_from_dynamic_module("generation_utils.sample_tokens", DREAM_REPO)
    torch.manual_seed(0)
    x = torch.tensor([[10, 11, 255, 255, 255, 255]], dtype=torch.long)
    logits = torch.randn((1, 6, 256), dtype=dtype)
    logger = DreamTrajectoryLogger(prompt_len=2, total_steps=4, mask_token_id=255)
    hooked = logger.logits_hook(0, x, logits)
    conf, x0 = sample_tokens(
        hooked[0, 2:],
        temperature=0.6,
        top_p=0.95,
        neg_entropy=True,
    )
    assert hooked.dtype == torch.float32
    assert torch.all(torch.isfinite(conf)), f"Non-finite entropy confidence for dtype={dtype}: {conf}"
    assert x0.shape == (4,)


def test_dream_entropy_distribution_sensitive_and_alg_temp(tiny_dream):
    """Checklist #3 & #4: position ranking depends on logits (not LTR index) and works with alg_temp > 0."""
    model, cfg, device = tiny_dream
    torch.manual_seed(7)
    input_ids = torch.tensor([[10, 11, 12, 13]], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)

    # Run with alg_temp=1.0 on entropy (previously crashed in fp16 via torch.multinomial)
    logger = DreamTrajectoryLogger(prompt_len=4, total_steps=6, mask_token_id=cfg.mask_token_id)
    out = model.diffusion_generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=12,
        steps=6,
        temperature=0.6,
        top_p=0.95,
        alg="entropy",
        alg_temp=1.0,
        return_dict_in_generate=True,
        output_history=False,
        generation_logits_hook_func=logger.logits_hook,
        generation_tokens_hook_func=logger.tokens_hook,
    )
    summary = logger.summary()
    ustep = summary["unmask_steps"]
    assert torch.all(torch.isfinite(summary["step_mask_entropy"]))
    assert torch.all(torch.isfinite(summary["unmask_probs"]))
    assert torch.all((ustep >= 1) & (ustep <= 6))
    assert torch.all(out.sequences[:, 4:] != cfg.mask_token_id)

    # Confirm position ranking actually inspects entropy values (not blind LTR index)
    peaky_idx = 7
    sample_tokens = get_class_from_dynamic_module("generation_utils.sample_tokens", DREAM_REPO)
    syn_logits = torch.zeros((1, 10, 64), dtype=torch.float16)
    syn_logits[0, peaky_idx, 5] = 10.0  # lowest entropy at position 7 (not 0)
    syn_logger = DreamTrajectoryLogger(prompt_len=2, total_steps=4, mask_token_id=63)
    syn_x = torch.tensor([[1, 2] + [63] * 8], dtype=torch.long)
    hooked = syn_logger.logits_hook(0, syn_x, syn_logits)
    conf, _ = sample_tokens(hooked[0, 2:], temperature=0.6, top_p=0.95, neg_entropy=True)
    # Position peaky_idx - 2 = 5 in generated slice must have highest negative entropy
    assert int(torch.argmax(conf).item()) == peaky_idx - 2


def test_dream_explicit_ltr_mode(tiny_dream):
    from src.model_loader import generate_dream_batch

    model, cfg, _ = tiny_dream

    class _Tok:
        pad_token_id = cfg.pad_token_id

        def __call__(self, prompts, return_tensors="pt", padding=True):
            ids = torch.tensor([[10, 11, 12, 13]] * len(prompts), dtype=torch.long)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

        def decode(self, token_ids, skip_special_tokens=False):
            return " ".join(str(int(t)) for t in token_ids)

    out = generate_dream_batch(
        model=model,
        tokenizer=_Tok(),
        prompts=["hello", "world"],
        max_new_tokens=12,
        steps=6,
        alg="explicit_ltr",
        temperature=0.6,
        top_p=0.95,
        seed=42,
    )
    ustep = out["unmask_steps"].numpy()
    order = compute_unmask_order_metrics(ustep)
    assert np.all(np.diff(ustep, axis=1) >= 0)
    assert order["rho_ltr"] > 0.95
    assert math.isclose(order["h_order_bits"], 0.0, abs_tol=1e-6)
    assert torch.all((out["unmask_steps"] >= 1) & (out["unmask_steps"] <= 6))


def test_dream_logger_records_entropy_in_bits():
    """DreamTrajectoryLogger.logits_hook must record Shannon entropy in bits (log2), not nats."""
    logger = DreamTrajectoryLogger(prompt_len=2, total_steps=4, mask_token_id=7)
    x = torch.tensor([[1, 2, 7, 7, 7]], dtype=torch.long)
    # Uniform logits over V=8 tokens -> H = log2(8) = 3.0 bits (NOT ln(8) ~= 2.079 nats)
    logits = torch.zeros((1, 5, 8), dtype=torch.float32)
    logger.logits_hook(0, x, logits)
    assert len(logger.step_mask_entropy) == 1
    assert float(logger.step_mask_entropy[0].item()) == pytest.approx(3.0, abs=1e-5)
