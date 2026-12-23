"""CPU unit tests for vendored official baselines, adapters, EGI Algorithm 1, B200 orchestrator & analyzer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from scripts.analyze_official_baselines import analyze as analyze_official
from scripts.run_official_baselines_b200 import (
    DEFAULT_CONFIG_PATH,
    build_jobs,
    load_baselines_config,
)
from src.official_baselines import (
    ForwardCounterProxy,
    OFFICIAL_BASELINE_ALGS,
    generate_egi_paper_batch,
    generate_official_baseline_batch,
    get_official_baseline_provenance,
    load_third_party_manifest,
)

ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY = ROOT / "third_party"


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 32, eos_id: int = 2, mask_id: int = 31) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_id
        self.mask_token_id = mask_id

    def __call__(self, prompts, return_tensors="pt", padding=False, add_special_tokens=False):
        rows = [[1, 3, 4, 5] for _ in prompts]
        return {"input_ids": torch.tensor(rows, dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(f"tok{int(t)}" for t in token_ids if int(t) not in (self.eos_token_id, self.mask_token_id))


class _MockDiffusionModel(nn.Module):
    """Minimal mock supporting embeddings (for TAPS hooks), optional Dream `tok_idx`, and realistic logits."""

    def __init__(self, vocab_size: int = 32, hidden: int = 16, eos_id: int = 2, is_dream: bool = False) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.proj = nn.Linear(hidden, vocab_size)
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.is_dream = is_dream
        self.dtype = torch.float32
        self.device = torch.device("cpu")
        self.config = SimpleNamespace(vocab_size=vocab_size, eos_token_id=eos_id)
        # Initialize deterministic bias so generation converges cleanly (avoid stuck loops in SRD/DAEDAL)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.bias.fill_(-2.0)
            self.proj.bias[6] = 4.0
            self.proj.bias[7] = 3.2
            self.proj.bias[eos_id] = 3.5

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, x: torch.Tensor, attention_mask=None, tok_idx=None, use_cache=False):
        h = self.embed(x)
        logits = self.proj(h)
        if self.is_dream:
            # Dream shifts logits 1 token left relative to target positions so adapter right-shift restores alignment
            shifted = torch.cat([logits[:, 1:], logits[:, -1:]], dim=1)
            return SimpleNamespace(logits=shifted)
        return SimpleNamespace(logits=logits)


class _EntropyProbeModel(nn.Module):
    """Mock model where one exact masked position (target_pos) has strictly highest entropy."""

    def __init__(self, prompt_len: int, max_new: int, target_pos: int, vocab_size: int = 16, mask_id: int = 15) -> None:
        super().__init__()
        self.prompt_len = prompt_len
        self.max_new = max_new
        self.target_pos = target_pos
        self.vocab_size = vocab_size
        self.mask_id = mask_id
        self.embed = nn.Embedding(vocab_size, 8)
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(self, x: torch.Tensor, attention_mask=None, tok_idx=None):
        bsz, seqlen = x.shape
        logits = torch.full((bsz, seqlen, self.vocab_size), -10.0)
        # Most positions sharply peaked at token 6 (near-zero entropy)
        logits[:, :, 6] = 10.0
        # Target generation position is uniform over tokens 0..9 (strictly maximum entropy!)
        pos_idx = self.prompt_len + self.target_pos
        logits[:, pos_idx, :10] = 0.0
        return SimpleNamespace(logits=logits)


def test_third_party_manifest_integrity():
    manifest = load_third_party_manifest()
    repos = manifest["repos"]
    expected = {
        "2-temps-dLLM",
        "Suppress-Release-Decoding",
        "DAEDAL",
        "TAPS",
        "EOSER-ASS-RL",
    }
    assert set(repos.keys()) == expected
    for name, info in repos.items():
        assert len(info["commit_sha"]) == 40
        ep = THIRD_PARTY / name / info["entrypoint"]
        assert ep.exists(), f"Missing {ep}"
        actual_sha = hashlib.sha256(ep.read_bytes()).hexdigest()
        assert actual_sha == info["entrypoint_sha256"], f"Modified upstream file: {ep}"
        assert not (THIRD_PARTY / name / ".git").exists()

    for alg in OFFICIAL_BASELINE_ALGS:
        prov = get_official_baseline_provenance(alg)
        assert prov["alg"] == alg
        if alg == "egi_paper":
            assert prov["source_type"] == "paper_faithful_no_official_repo"
            assert prov["arxiv_id"] == "2609.34509"
        else:
            assert prov["source_type"] == "vendored_official_repo"
            assert len(prov["commit_sha"]) == 40


def test_forward_counter_proxy_dream_shift_and_count():
    inner = _MockDiffusionModel(vocab_size=32, is_dream=True)
    # Put distinctive logits at position 5 in shifted Dream space
    with torch.no_grad():
        inner.embed.weight.zero_()
        inner.embed.weight[9] = 1.0
        inner.proj.weight.zero_()
        inner.proj.bias.zero_()
        inner.proj.weight[12] = 10.0

    proxy = ForwardCounterProxy(inner, shift_logits=True, dream_attention=True)
    x = torch.tensor([[1, 2, 9, 4, 5]], dtype=torch.long)
    out = proxy(x, attention_mask=torch.ones_like(x))
    assert proxy.nfe == 1
    assert out.logits.shape == (1, 5, 32)
    # Position 2 had token 9, mock shifted left -> index 1, proxy shifted right -> restored at index 2!
    assert float(out.logits[0, 2, 12].item()) > float(out.logits[0, 3, 12].item())


@pytest.mark.parametrize("arch", ["llada", "dream"])
@pytest.mark.parametrize("alg", OFFICIAL_BASELINE_ALGS)
def test_all_official_baselines_run_on_mock_models(arch: str, alg: str):
    tok = _DummyTokenizer(vocab_size=32, eos_id=2, mask_id=31)
    model = _MockDiffusionModel(vocab_size=32, eos_id=2, is_dream=(arch == "dream"))
    bsz = 2
    max_new = 8
    steps = 4
    out = generate_official_baseline_batch(
        model=model,
        tokenizer=tok,
        prompts=["hello"] * bsz,
        alg=alg,
        arch=arch,
        max_new_tokens=max_new,
        steps=steps,
        temperature=0.6,
        top_p=0.95,
        rank_temperature=0.6,
        block_length=4,
        tlc_tpos=1.0,
        official_thres=0.9,
        taps_sigma=0.15,
        taps_psi=1.0,
        taps_start=0.05,
        taps_until=0.95,
        eoser_min_gamma=0.4,
        egi_init_temp=0.9,
        egi_entropy_temp=1.0,
        mask_token_id=31,
        stop_token_ids=(2,),
        seed=101,
    )
    assert out["gen_ids"].shape == (bsz, max_new)
    assert out["sequences"].shape == (bsz, 4 + max_new)
    assert len(out["texts"]) == bsz
    assert out["unmask_steps"].shape == (bsz, max_new)
    assert out["unmask_probs"].shape == (bsz, max_new)
    assert out["nfe"] > 0
    assert out["official_baseline_meta"]["alg"] == alg
    if alg == "official_srd":
        # SRD is deterministic and replicated across identical prompt draws
        assert torch.equal(out["gen_ids"][0], out["gen_ids"][1])
        assert out["official_baseline_meta"]["deterministic_replicated"] is True


def test_official_taps_dream_embedding_scale_normalization():
    tok = _DummyTokenizer(vocab_size=32, eos_id=2, mask_id=31)

    dream_model = _MockDiffusionModel(vocab_size=32, eos_id=2, is_dream=True)
    with torch.no_grad():
        cur_std = float(dream_model.embed.weight.detach().float().std().item())
        dream_model.embed.weight.mul_(0.01143 / cur_std)

    dream_out = generate_official_baseline_batch(
        model=dream_model,
        tokenizer=tok,
        prompts=["hello"],
        alg="official_taps",
        arch="dream",
        max_new_tokens=8,
        steps=4,
        temperature=0.6,
        block_length=4,
        taps_sigma=0.15,
        taps_psi=1.0,
        taps_start=0.05,
        taps_until=0.95,
        mask_token_id=31,
        stop_token_ids=(2,),
        seed=101,
    )
    dream_meta = dream_out["official_baseline_meta"]
    assert dream_meta["cond_embed_noise_std_raw"] == pytest.approx(0.15)
    assert dream_meta["taps_emb_scale_factor"] == pytest.approx(0.01143 / 0.12331, rel=0.05)
    assert dream_meta["cond_embed_noise_std"] == pytest.approx(0.15 * dream_meta["taps_emb_scale_factor"], rel=1e-5)

    llada_model = _MockDiffusionModel(vocab_size=32, eos_id=2, is_dream=False)
    llada_out = generate_official_baseline_batch(
        model=llada_model,
        tokenizer=tok,
        prompts=["hello"],
        alg="official_taps",
        arch="llada",
        max_new_tokens=8,
        steps=4,
        temperature=0.6,
        block_length=4,
        taps_sigma=0.15,
        taps_psi=1.0,
        taps_start=0.05,
        taps_until=0.95,
        mask_token_id=31,
        stop_token_ids=(2,),
        seed=101,
    )
    llada_meta = llada_out["official_baseline_meta"]
    assert llada_meta["taps_emb_scale_factor"] == 1.0
    assert llada_meta["cond_embed_noise_std"] == pytest.approx(0.15)


def test_egi_paper_commits_exact_single_max_entropy_position_step1():
    tok = _DummyTokenizer(vocab_size=16, eos_id=2, mask_id=15)
    target_pos = 5
    model = _EntropyProbeModel(prompt_len=4, max_new=8, target_pos=target_pos, vocab_size=16, mask_id=15)
    out = generate_egi_paper_batch(
        model=model,
        tokenizer=tok,
        prompts=["p", "p"],
        arch="llada",
        max_new_tokens=8,
        steps=4,
        temperature=0.6,
        top_p=0.95,
        egi_init_temp=0.9,
        egi_entropy_temp=1.0,
        seed=42,
        mask_token_id=15,
        stop_token_ids=(2,),
    )
    assert out["egi_step1_positions"] == [target_pos, target_pos]
    for b in range(2):
        step1_mask = out["unmask_steps"][b] == 1
        assert int(step1_mask.sum().item()) == 1
        assert bool(step1_mask[target_pos].item()) is True


def test_b200_yaml_config_phase_c_policy_and_presets():
    cfg = load_baselines_config(DEFAULT_CONFIG_PATH)

    # Every arm referenced in every preset must exist; Phase C allowed strictly for non-proposed arms
    for aname, aspec in cfg["arms"].items():
        if aspec["category"] in ("official_baseline", "reference"):
            assert aspec["phase_c_allowed"] is True, f"{aname} should be allowed on phase_c"
        elif aspec["category"] == "proposed":
            assert aspec["phase_c_allowed"] is False, f"Proposed {aname} must stay locked on phase_c"
        else:
            pytest.fail(f"Unexpected arm category {aspec['category']} for {aname}")

    assert cfg["arms"]["official_taps"]["flags"] == [
        "--alg", "official_taps",
        "--taps-sigma", "0.15",
        "--taps-psi", "1.0",
        "--taps-start", "0.05",
        "--taps-until", "0.95",
        "--block-length", "32",
    ]

    for pname, pspec in cfg["presets"].items():
        for aname in pspec["arms"]:
            assert aname in cfg["arms"], f"Preset {pname} references unknown arm {aname}"
        if "phase_c" in pspec["splits"]:
            for aname in pspec["arms"]:
                assert cfg["arms"][aname]["phase_c_allowed"] is True, (
                    f"Phase C preset {pname} includes locked proposed arm {aname}"
                )

    common = dict(
        root=ROOT,
        cfg=cfg,
        models=["dream", "llada"],
        datasets_filter=None,
        models_dir=ROOT / "nonexistent_models",
        protocol_path=ROOT / "configs" / "r6_protocol.yaml",
        out_root=ROOT / "tmp_out",
        k=8,
        temperature=0.6,
        top_p=0.95,
        rank_temperature=0.6,
        batch_size_qa=8,
        batch_size_open=8,
        max_items=None,
        python_exe="python3",
    )

    # 1. External official baselines & neutral references run on phase_c with NO unlock flag
    pc_jobs = build_jobs(
        splits=["phase_c"],
        allow_proposed_on_phase_c=False,
        arms=["official_tlc", "official_srd", "egi_paper", "b0_det"],
        seeds_override=[404, 505],
        **common,
    )
    assert len(pc_jobs) == 2 * 3 * 4 * 2

    # 2. Proposed methods (m3_rac318, rcd05, rcd_v2) are blocked on phase_c by default
    for prop in ("m3_rac318", "rcd05", "rcd_v2"):
        with pytest.raises(PermissionError):
            build_jobs(
                splits=["phase_c"],
                allow_proposed_on_phase_c=False,
                arms=[prop],
                seeds_override=[404],
                **common,
            )

    # 3. Proposed methods succeed on dev without any unlock flag, and on phase_c only with explicit unlock
    dev_prop = build_jobs(
        splits=["dev"],
        allow_proposed_on_phase_c=False,
        arms=["m3_rac318", "rcd05", "rcd_v2"],
        seeds_override=[101, 202],
        **common,
    )
    assert len(dev_prop) == 2 * 3 * 3 * 2

    unlocked = build_jobs(
        splits=["phase_c"],
        allow_proposed_on_phase_c=True,
        arms=["m3_rac318"],
        seeds_override=[404],
        **common,
    )
    assert len(unlocked) == 2 * 3 * 1 * 1

    # 4. Multi-split presets isolate outputs into dev/rollout, val/rollout, phase_c/rollout
    all_sp_jobs = build_jobs(
        splits=["dev", "val", "phase_c"],
        allow_proposed_on_phase_c=False,
        arms=["official_tlc", "official_srd"],
        seeds_override=None,
        **common,
    )
    run_dirs = [j["run_dir"] for j in all_sp_jobs]
    assert any("/dev/rollout/" in d for d in run_dirs)
    assert any("/val/rollout/" in d for d in run_dirs)
    assert any("/phase_c/rollout/" in d for d in run_dirs)
    assert len(all_sp_jobs) == 3 * (2 * 3 * 2 * 2)


def test_analyzer_no_bge_on_synthetic_results(tmp_path: Path):
    # Pick 2 real DEV covqa & 2 short_suite items so real evaluators run cleanly
    cov_lines = [json.loads(ln) for ln in (ROOT / "data" / "frozen" / "coverageqa.jsonl").read_text().splitlines() if ln.strip()][:2]
    sh_lines = [json.loads(ln) for ln in (ROOT / "data" / "short_answer_suite.jsonl").read_text().splitlines() if ln.strip()][:2]

    for arm in ["m3_rac318", "official_tlc"]:
        for ds_short, ds_full, recs in [
            ("covqa", "coverageqa", [{"id": c["id"], "dataset": "coverageqa", "predictions": ["wrong answer"] * 8} for c in cov_lines]),
            ("infchat", "infinity_chat100", [{"id": "infchat_001", "dataset": "infinity_chat100", "predictions": ["This is a substantive response with enough words to pass checks."] * 8}]),
            ("short24", "short_suite", [{"id": s["id"], "dataset": "short_suite", "predictions": ["Paris"] * 8} for s in sh_lines]),
        ]:
            d = tmp_path / "rollout" / f"dream_{ds_short}_{arm}_s101"
            d.mkdir(parents=True)
            (d / "run_meta.json").write_text(json.dumps({
                "mean_nfe": 32.0,
                "peak_vram_gb": 18.5,
                "run_sec": 12.0,
                "official_baseline_provenance": get_official_baseline_provenance("official_tlc") if arm == "official_tlc" else None,
            }))
            (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    summary = analyze_official(tmp_path, split_mode="dev", k=8, no_bge=True, device="cpu")
    assert "dream" in summary["models"]
    assert "official_tlc" in summary["models"]["dream"]
    assert "official_tlc" in summary["contrasts_m3_minus_arm"]["dream"]
    assert (tmp_path / "OFFICIAL_BASELINES_REPORT.md").exists()
    assert (tmp_path / "official_baselines_summary.json").exists()


def test_analyzer_uses_bge_encode_callable(tmp_path: Path, monkeypatch):
    import numpy as np
    import scripts.analyze_official_baselines as mod

    called = {"n": 0}

    def _fake_encode(texts: list[str]) -> np.ndarray:
        called["n"] += len(texts)
        arr = np.zeros((len(texts), 4), dtype=np.float32)
        for i in range(len(texts)):
            arr[i, i % 4] = 1.0
        return arr

    monkeypatch.setattr(mod, "_load_bge_embedder_offline_first", lambda root, device="cuda": (_fake_encode, object()))

    d = tmp_path / "rollout" / "dream_infchat_official_tlc_s101"
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text(json.dumps({"mean_nfe": 64.0, "peak_vram_gb": 18.0, "run_sec": 10.0}))
    (d / "predictions.jsonl").write_text(json.dumps({
        "id": "infchat_001",
        "dataset": "infinity_chat100",
        "predictions": [f"Substantive distinct answer option number {i} with enough detail." for i in range(8)],
    }) + "\n")

    summary = analyze_official(tmp_path, split_mode="dev", k=8, no_bge=False, device="cpu")
    assert called["n"] > 0
    assert "official_tlc" in summary["models"]["dream"]
