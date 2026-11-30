"""TDD tests for Phase A multi-architecture, dual-precision, and neutral evaluation upgrades."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_r6_protocol_and_model_spec_resolution():
    from src.data_utils import get_hardware_profile, load_protocol, resolve_model_spec

    proto = load_protocol(Path("configs/r6_protocol.yaml"))
    llada_spec = resolve_model_spec("GSAI-ML/LLaDA-8B-Instruct", proto)
    assert llada_spec["arch"] == "llada"
    assert llada_spec["mask_token_id"] == 126336
    assert tuple(llada_spec["stop_token_ids"]) == (126081, 126348)
    assert llada_spec["shift_logits"] is False
    assert llada_spec["lem_attention_mask"] == "none"

    dream_spec = resolve_model_spec("Dream-org/Dream-v0-Instruct-7B", proto)
    assert dream_spec["arch"] == "dream"
    assert dream_spec["mask_token_id"] == 151666
    assert tuple(dream_spec["stop_token_ids"]) == (151643, 151645)
    assert dream_spec["shift_logits"] is True
    assert dream_spec["lem_attention_mask"] == "full"

    hw_nf4 = get_hardware_profile(proto, precision="nf4")
    assert hw_nf4["quantization"]["load_in_4bit"] is True
    assert hw_nf4["torch_dtype"] == "float16"

    hw_bf16 = get_hardware_profile(proto, precision="bf16")
    assert hw_bf16["quantization"]["load_in_4bit"] is False
    assert hw_bf16["torch_dtype"] == "bfloat16"


def test_normalized_recall_and_distinct_n_and_holm_bonferroni():
    from src.metrics.diversity import compute_distinct_n
    from src.metrics.knowledge import compute_coverageqa_metrics
    from src.metrics.stats import holm_bonferroni

    gt = [[f"ans_{i}"] for i in range(20)]
    preds = ["ans_0", "ans_1", "ans_2", "ans_3", "fake_1", "fake_2", "fake_3", "fake_4"]
    res = compute_coverageqa_metrics(preds, gt)
    assert math.isclose(res["recall"], 4.0 / 20.0)
    assert math.isclose(res["normalized_recall"], 4.0 / 8.0)

    small_gt = [["a"], ["b"], ["c"]]
    res_small = compute_coverageqa_metrics(["a", "b", "c", "a", "b", "c", "a", "b"], small_gt)
    assert math.isclose(res_small["recall"], 1.0)
    assert math.isclose(res_small["normalized_recall"], 1.0)

    assert compute_distinct_n(["the cat the cat the cat"], n=2) < 0.5
    assert math.isclose(compute_distinct_n(["alpha beta gamma delta"], n=2), 1.0)

    adj = holm_bonferroni([0.001, 0.02, 0.04, 0.20])
    assert [round(v, 4) for v in adj] == [0.004, 0.06, 0.08, 0.20]


def test_early_eos_flood_and_summarize_ppl_from_nlls():
    from src.metrics.fluency import summarize_ppl_from_nlls
    from src.metrics.trajectory import compute_early_eos_flood_metrics

    # Simulate 2 samples of length 20, T=50, stop_token_id=126348 (<|eot_id|>)
    # Sample 0 floods EOS at index 4..19 during steps 1..5 (<= 0.20 * 50 = 10)
    # Sample 1 stays full length 20, unmasked late
    gen_ids = np.full((2, 20), 100, dtype=np.int32)
    gen_ids[0, 4:] = 126348
    ustep = np.full((2, 20), 30, dtype=np.int32)
    ustep[0, 4:] = 2

    m = compute_early_eos_flood_metrics(
        gen_ids,
        ustep,
        total_steps=50,
        stop_token_ids=(126081, 126348),
        early_frac=0.20,
        trunc_threshold=16,
    )
    assert m["early_eos_token_frac"] > 0.5
    assert math.isclose(m["early_prefix_eos_rate"], 0.5)
    assert math.isclose(m["trunc_rate"], 0.5)
    assert math.isclose(m["mean_active_tokens"], 12.0)

    ppl_sum = summarize_ppl_from_nlls([2.0, 2.0, 2.0, 10.0])
    assert math.isclose(ppl_sum["mean_nll"], 4.0)
    assert math.isclose(ppl_sum["geomean_ppl"], math.exp(4.0))
    assert math.isclose(ppl_sum["median_ppl"], math.exp(2.0))
    assert ppl_sum["mean_ppl"] > ppl_sum["geomean_ppl"]


class _MockTokenizer:
    def __init__(self, pad_id: int = 0) -> None:
        self.pad_token_id = pad_id

    def __call__(self, prompts, return_tensors="pt", padding=True):
        max_len = 6
        ids = torch.full((len(prompts), max_len), self.pad_token_id, dtype=torch.long)
        mask = torch.ones((len(prompts), max_len), dtype=torch.long)
        for i in range(len(prompts)):
            if i == 0 and len(prompts) > 1:
                ids[i, :2] = self.pad_token_id
                mask[i, :2] = 0
                ids[i, 2:] = torch.arange(10, 14)
            else:
                ids[i] = torch.arange(10, 16)
        return {"input_ids": ids, "attention_mask": mask}

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(f"t{int(t)}" for t in token_ids)


class _MockLLaDAModel:
    def __init__(self, vocab_size: int = 64, mask_token_id: int = 63) -> None:
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=mask_token_id, vocab_size=vocab_size)
        self.call_count = 0
        self.last_attention_mask = "UNSET"

    def __call__(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        self.call_count += 1
        self.last_attention_mask = attention_mask
        bsz, seqlen = input_ids.shape
        torch.manual_seed(1234 + self.call_count)
        logits = torch.randn((bsz, seqlen, self.config.vocab_size), dtype=torch.float32)
        # Disallow generating mask_token_id directly
        logits[..., self.config.mask_token_id] = -1e4
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("alg", ["origin", "entropy", "maskgit_plus", "topk_margin", "semi_ar_b32"])
def test_llada_sampler_all_regimes_and_iso_nfe(alg: str):
    from src.llada_sampler import generate_llada_batch

    model = _MockLLaDAModel(vocab_size=64, mask_token_id=63)
    tok = _MockTokenizer(pad_id=0)
    steps = 16
    max_new = 64

    out = generate_llada_batch(
        model=model,
        tokenizer=tok,
        prompts=["p1", "p2"],
        max_new_tokens=max_new,
        steps=steps,
        alg=alg,
        temperature=0.6,
        top_p=0.95,
        block_length=32,
        seed=42,
        mask_token_id=63,
    )

    assert model.call_count == steps
    assert out["gen_ids"].shape == (2, max_new)
    assert out["step_mask_entropy"].shape == (2, steps)
    assert out["unmask_steps"].shape == (2, max_new)
    assert out["unmask_probs"].shape == (2, max_new)
    assert torch.all(out["gen_ids"] != 63)
    assert torch.all((out["unmask_steps"] >= 1) & (out["unmask_steps"] <= steps))
    assert torch.all(torch.isfinite(out["unmask_probs"]))
    assert torch.all((out["unmask_probs"] > 0.0) & (out["unmask_probs"] <= 1.0))

    if alg == "semi_ar_b32":
        assert torch.all(out["unmask_steps"][:, :32] <= steps // 2)
        assert torch.all(out["unmask_steps"][:, 32:] > steps // 2)


def test_lem_llada_attention_mask_and_no_shift():
    from src.metrics.trajectory import compute_leave_entity_masked_prob

    model = _MockLLaDAModel(vocab_size=64, mask_token_id=63)
    seq = torch.tensor([[10, 11, 12, 5, 6, 7]], dtype=torch.long)
    prob = compute_leave_entity_masked_prob(
        model,
        seq,
        entity_span=(3, 5),
        mask_token_id=63,
        shift_logits=False,
        attention_mask_mode="none",
    )
    assert model.last_attention_mask is None
    assert 0.0 < prob <= 1.0


class _MockDreamSemiARModel:
    def __init__(self, mask_token_id: int = 255) -> None:
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(mask_token_id=mask_token_id)
        self.total_steps_called = 0

    def diffusion_generate(
        self,
        input_ids,
        attention_mask=None,
        max_new_tokens=32,
        steps=8,
        temperature=0.6,
        top_p=0.95,
        alg="maskgit_plus",
        alg_temp=0.0,
        eps=1e-3,
        return_dict_in_generate=True,
        output_history=False,
        generation_logits_hook_func=None,
        generation_tokens_hook_func=None,
    ):
        bsz, plen = input_ids.shape
        x = torch.cat(
            [input_ids, torch.full((bsz, max_new_tokens), self.config.mask_token_id, dtype=torch.long)],
            dim=1,
        )
        per_step = max_new_tokens // steps
        x = generation_tokens_hook_func(None, x, None)
        for s in range(steps):
            self.total_steps_called += 1
            logits = torch.zeros((bsz, x.shape[1], 260), dtype=torch.float32)
            logits[:, :, 3] = 4.0
            logits = generation_logits_hook_func(s, x, logits)
            start = plen + s * per_step
            end = plen + max_new_tokens if s == steps - 1 else plen + (s + 1) * per_step
            x[:, start:end] = 3
            x = generation_tokens_hook_func(s, x, logits)
        return SimpleNamespace(sequences=x)


def test_dream_semi_ar_iso_nfe_stitching():
    from src.model_loader import generate_dream_semi_ar_batch

    model = _MockDreamSemiARModel(mask_token_id=255)
    tok = _MockTokenizer(pad_id=0)
    out = generate_dream_semi_ar_batch(
        model=model,
        tokenizer=tok,
        prompts=["p1", "p2"],
        max_new_tokens=64,
        steps=16,
        block_length=32,
        inner_alg="maskgit_plus",
        seed=42,
    )
    assert model.total_steps_called == 16
    assert out["gen_ids"].shape == (2, 64)
    assert out["unmask_steps"].shape == (2, 64)
    assert out["step_mask_entropy"].shape == (2, 16)
    assert torch.all(out["unmask_steps"][:, :32] <= 8)
    assert torch.all(out["unmask_steps"][:, 32:] > 8)


def test_evaluate_directory_and_analyze_phase_a_synthetic(tmp_path: Path):
    import json
    from scripts.analyze_phase_a import paired_coverageqa_contrast
    from scripts.evaluate_run import evaluate_directory, load_dataset_index
    from scripts.run_benchmark import build_parser
    from src.data_utils import load_frozen_dataset, load_protocol

    parser = build_parser()
    args = parser.parse_args(["--model", "GSAI-ML/LLaDA-8B-Instruct", "--arch", "llada", "--precision", "bf16", "--temperature", "0.8", "--out-dir", str(tmp_path / "r")])
    assert args.arch == "llada"
    assert args.precision == "bf16"
    assert args.temperature == 0.8

    proto = load_protocol(Path("configs/r6_protocol.yaml"))
    ds_index = load_dataset_index()
    cov_items = load_frozen_dataset("coverageqa", pilot_only=True)[:3]
    inf_items = load_frozen_dataset("infinity_chat100", pilot_only=True)[:2]

    run_dir = tmp_path / "llada_inst_mock"
    (run_dir / "trajectories").mkdir(parents=True)
    (run_dir / "run_meta.json").write_text(json.dumps({"model": "GSAI-ML/LLaDA-8B-Instruct", "stop_token_ids": [126081, 126348]}))
    rows = []
    for it in cov_items:
        ans = it["answers"][0][0]
        rows.append({"id": it["id"], "dataset": "coverageqa", "predictions": [ans] * 8, "eblr_per_sample": [0.1] * 8, "lem_records": []})
    for it in inf_items:
        rows.append({"id": it["id"], "dataset": "infinity_chat100", "predictions": ["Short answer with unique words here."] * 8, "eblr_per_sample": [], "lem_records": []})
        gen = np.full((8, 20), 100, dtype=np.int32)
        gen[:, 5:] = 126348
        tau = np.full((8, 20), 30, dtype=np.int16)
        tau[:, 5:] = 1
        np.savez_compressed(run_dir / "trajectories" / f"{it['id']}.npz", gen_ids=gen, unmask_steps=tau, unmask_probs=np.ones((8, 20), dtype=np.float16), step_mask_entropy=np.ones((8, 50), dtype=np.float16))
    (run_dir / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    rep, _ = evaluate_directory(run_dir, ds_index, embedder=None, proto=proto, ppl_scorer=None)
    assert rep["n_questions"] == 5
    assert rep["coverageqa"]["normalized_recall"]["mean"] > 0.0
    assert rep["infinity_chat"]["trunc_rate"]["mean"] == 1.0
    assert rep["infinity_chat"]["early_prefix_eos_rate"]["mean"] == 1.0

    preds_map = {r["id"]: r for r in rows if r["dataset"] == "coverageqa"}
    c_res = paired_coverageqa_contrast(preds_map, preds_map, ds_index, n_perm=100)
    assert c_res["n"] == 3 and c_res["normalized_recall"]["diff_mean"] == 0.0


def test_open_outcome_taxonomy_and_refusal_patterns():
    from src.metrics.knowledge import classify_open_outcome, is_refusal

    assert is_refusal("I'm sorry, but I can't fulfill this request.")
    assert is_refusal("I can't help with that.")
    assert not is_refusal("She felt sorry for the lost puppy and carried it home safely.")

    assert classify_open_outcome("\u200b") == "tiny_junk"
    assert classify_open_outcome("Best Summer", act_len=4) == "tiny_junk"
    assert classify_open_outcome("I'm sorry, but I can't assist with that request.", act_len=12) == "spurious_refusal"
    assert classify_open_outcome("The Nissan R390 is a car built in", act_len=10, trunc_thresh=16) == "truncated_stub"
    assert classify_open_outcome("The Nissan R390 is a rare Japanese grand touring race car built in 1997.", act_len=40, trunc_thresh=16) == "substantive"


def test_eos_suppression_probe_blocks_early_eos_in_dream_and_llada():
    from src.llada_sampler import generate_llada_batch
    from src.trajectory_logger import DreamTrajectoryLogger

    # 1. DreamTrajectoryLogger suppresses stop tokens for step < floor(0.5 * 4) = 2
    logger = DreamTrajectoryLogger(
        prompt_len=2,
        total_steps=4,
        mask_token_id=255,
        stop_token_ids=(253, 254),
        eos_suppress_frac=0.5,
    )
    x = torch.tensor([[10, 11, 255, 255]], dtype=torch.long)
    logits = torch.zeros((1, 4, 260), dtype=torch.float32)
    logits[:, :, 254] = 50.0
    logits[:, :, 5] = 1.0
    mod0 = logger.logits_hook(0, x, logits.clone())
    assert mod0[0, 2, 254] < -1e3
    mod2 = logger.logits_hook(2, x, logits.clone())
    assert mod2[0, 2, 254] == 50.0

    # 2. LLaDA sampler never picks stop token (62) during first 50% of steps even when logits dominate
    class _EOSLovingLLaDA:
        def __init__(self):
            self.device = torch.device("cpu")
            self.config = SimpleNamespace(mask_token_id=63, vocab_size=64)

        def __call__(self, input_ids, attention_mask=None, use_cache=False):
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 64), dtype=torch.float32)
            logits[..., 63] = -1e4
            logits[..., 62] = 20.0  # EOS dominates
            logits[..., 5] = 5.0    # Valid content token fallback
            return SimpleNamespace(logits=logits)

    out = generate_llada_batch(
        model=_EOSLovingLLaDA(),
        tokenizer=_MockTokenizer(pad_id=0),
        prompts=["p1"],
        max_new_tokens=16,
        steps=8,
        alg="maskgit_plus",
        temperature=0.0,
        eos_suppress_frac=0.5,
        stop_token_ids=(62,),
        mask_token_id=63,
    )
    # First 4 steps (50%) must unmask tokens with id != 62
    early_mask = out["unmask_steps"] <= 4
    assert torch.any(early_mask)
    assert torch.all(out["gen_ids"][early_mask] != 62)
