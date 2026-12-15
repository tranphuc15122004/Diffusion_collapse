"""Unit & integration tests for Phase C B200 readiness (Block-EGI, SDAR RMSNorm fallback, B200 runner, Phase C analyzer)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.analyze_phase_c import run_analysis
from scripts.run_phase_c_b200 import MODELS, build_phase_c_tasks, is_task_complete
from src.block_order_sampler import generate_block_order_batch
from src.model_loader import _pytorch_rms_norm_fn, ensure_sdar_flash_attn_fallback


class _MockTok:
    pad_token_id = 0

    def __call__(self, prompts: list[str], return_tensors: str = "pt", padding: bool = True) -> dict[str, torch.Tensor]:
        b = len(prompts)
        return {
            "input_ids": torch.ones((b, 4), dtype=torch.long),
            "attention_mask": torch.ones((b, 4), dtype=torch.long),
        }

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{i}" for i in ids)

    def convert_ids_to_tokens(self, tid: int) -> str:
        return f"tok{tid}"


class _MockBlockModel:
    """Produces position-varying entropy vs confidence so EGI step 1 vs step >1 behavior is testable."""

    device = torch.device("cpu")
    config = SimpleNamespace(mask_token_id=10)

    def __call__(self, x: torch.Tensor, **kwargs: object) -> SimpleNamespace:
        b, l = x.shape
        logits = torch.zeros((b, l, 12), dtype=torch.float32)
        gen_start = 4
        for j in range(l - gen_start):
            pos = gen_start + j
            if j % 4 in (2, 3):
                # High entropy (nearly uniform over tokens 2..9)
                logits[:, pos, 2:10] = 2.0 + 0.01 * j
                logits[:, pos, 11] = -2.0
            else:
                # High confidence on token 3 (low entropy)
                logits[:, pos, 3] = 6.0
                logits[:, pos, 11] = -2.0
        return SimpleNamespace(logits=logits)


def test_block_order_egi_step1_entropy_and_step2_tpp_and_all_5_arms() -> None:
    tok, mod = _MockTok(), _MockBlockModel()
    for arch in ("sdar", "llada2"):
        out_egi = generate_block_order_batch(
            mod,
            tok,
            ["p1"],
            arch=arch,
            max_new_tokens=8,
            steps=4,
            block_length=4,
            temperature=0.6,
            top_p=0.95,
            alg_temp=0.0,
            seed=42,
            mask_token_id=10,
            stop_token_ids=(11,),
            alg="egi",
            rank_temperature=0.6,
            rank_apply_top_p=False,
            log_candidate_acceptance=True,
        )
        assert out_egi["nfe"] == 4
        assert out_egi["gen_ids"].shape == (1, 8)
        assert "stage2_telemetry" in out_egi
        # In block 0 (pos 0..3), pos 2 & 3 are high-entropy; EGI MUST pick them on step 1!
        steps_row = out_egi["unmask_steps"][0].tolist()
        assert steps_row[2] == 1 and steps_row[3] == 1
        assert steps_row[0] == 2 and steps_row[1] == 2
        # In block 1 (pos 4..7, nfe 3 & 4 > 1), EGI reverts to TPP max_prob -> picks confident pos 4 & 5 first!
        assert steps_row[4] == 3 and steps_row[5] == 3
        assert steps_row[6] == 4 and steps_row[7] == 4

        # Verify all 5 fixed-NFE arms execute cleanly on mock block model
        for arm_kwargs in (
            {"alg": "strict_tpp", "alg_temp": 0.0, "rac_enable": False},
            {"alg": "strict_tpp", "alg_temp": 0.0, "rac_enable": True, "rac_prior": "pl15", "rac_alpha": 0.0, "rac_gamma": 0.0},
            {"alg": "tlc", "alg_temp": 0.0, "tlc_tpos": 1.0, "rac_enable": False},
            {"alg": "egi", "alg_temp": 0.0, "rac_enable": False},
            {"alg": "strict_tpp", "alg_temp": 0.0, "rac_enable": True, "rac_prior": "pl15", "rac_alpha": 3.0, "rac_gamma": 18.0},
        ):
            out = generate_block_order_batch(
                mod,
                tok,
                ["p1", "p2"],
                arch=arch,
                max_new_tokens=8,
                steps=4,
                block_length=4,
                temperature=0.6,
                top_p=0.95,
                seed=42,
                mask_token_id=10,
                stop_token_ids=(11,),
                rank_temperature=0.6,
                rank_apply_top_p=False,
                log_candidate_acceptance=True,
                **arm_kwargs,
            )
            assert out["nfe"] == 4
            assert out["gen_ids"].shape == (2, 8)
            assert "candidate_acceptance_summary" in out


def test_sdar_flash_attn_fallback_import_and_numerical_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, bias: torch.Tensor | None = None, zero_centered: bool = False) -> torch.Tensor:
        xf = x.float()
        wf = (w.float() + 1.0) if zero_centered else w.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * wf
        if bias is not None:
            y = y + bias.float()
        return y.to(x.dtype)

    torch.manual_seed(7)
    x = torch.randn((2, 6, 32), dtype=torch.float32)
    res = torch.randn((2, 6, 32), dtype=torch.float32)
    w = torch.randn((32,), dtype=torch.float32)
    b = torch.randn((32,), dtype=torch.float32)

    # 1. Standard fp32
    y_fb = _pytorch_rms_norm_fn(x, w, eps=1e-6)
    y_ref = _ref_rmsnorm(x, w, eps=1e-6)
    assert torch.allclose(y_fb, y_ref, atol=1e-5, rtol=1e-5)

    # 2. Residual + prenorm=True + bias + zero_centered_weight + out_dtype
    y_p, res_p = _pytorch_rms_norm_fn(
        x, w, bias=b, residual=res, eps=1e-5, prenorm=True,
        residual_in_fp32=True, zero_centered_weight=True, out_dtype=torch.bfloat16,
    )
    ref_sum = x.float() + res.float()
    ref_out = _ref_rmsnorm(ref_sum, w, eps=1e-5, bias=b, zero_centered=True).to(torch.bfloat16)
    assert y_p.dtype == torch.bfloat16
    assert res_p.dtype == torch.float32
    assert torch.allclose(res_p, ref_sum, atol=1e-5)
    assert torch.allclose(y_p.float(), ref_out.float(), atol=1e-2, rtol=1e-2)

    # 3. Module stub registration & spec verification when native flash_attn is blocked
    saved_mods = {k: v for k, v in sys.modules.items() if k == "flash_attn" or k.startswith("flash_attn.")}
    try:
        for k in ("flash_attn", "flash_attn.ops", "flash_attn.ops.triton", "flash_attn.ops.triton.layer_norm"):
            monkeypatch.setitem(sys.modules, k, None)  # Force ImportError as when flash_attn is absent
        used_fb = ensure_sdar_flash_attn_fallback()
        assert used_fb is True
        assert importlib.util.find_spec("flash_attn") is not None
        from flash_attn.ops.triton.layer_norm import rms_norm_fn  # type: ignore[import-not-found]
        assert torch.allclose(rms_norm_fn(x, w, eps=1e-6), y_ref, atol=1e-5)
    finally:
        for k in list(sys.modules.keys()):
            if k == "flash_attn" or k.startswith("flash_attn."):
                if k in saved_mods:
                    sys.modules[k] = saved_mods[k]
                else:
                    sys.modules.pop(k, None)


def test_phase_c_b200_task_matrix_and_resume(tmp_path: Path) -> None:
    tasks_full = build_phase_c_tasks(
        root=ROOT,
        out_root=tmp_path / "full",
        tier="full",
        main_python="/opt/main_py",
        sdar_python="/opt/sdar_py",
    )
    assert len(tasks_full) == 204

    tasks_core = build_phase_c_tasks(
        root=ROOT,
        out_root=tmp_path / "core",
        tier="core",
        main_python="/opt/main_py",
        sdar_python="/opt/sdar_py",
    )
    assert len(tasks_core) == 136

    # Check frozen M3 flags, pinned revisions, and venv routing
    sdar_m3 = [t for t in tasks_full if t["family"] == "sdar" and t["arm"] == "m3_rac318"]
    assert len(sdar_m3) == 9  # 3 datasets x 3 seeds
    for t in sdar_m3:
        cmd = t["cmd"]
        assert cmd[0] == "/opt/sdar_py"
        assert MODELS["sdar"][1] in cmd
        assert "--block-length" in cmd and "32" in cmd
        assert "--rac-alpha" in cmd and cmd[cmd.index("--rac-alpha") + 1] == "3.0"
        assert "--rac-gamma" in cmd and cmd[cmd.index("--rac-gamma") + 1] == "18.0"
        assert "--rac-interaction-mode" in cmd and cmd[cmd.index("--rac-interaction-mode") + 1] == "joint"

    dream_m3 = [t for t in tasks_full if t["family"] == "dream" and t["arm"] == "m3_rac318"]
    assert len(dream_m3) == 9
    assert dream_m3[0]["cmd"][0] == "/opt/main_py"
    assert MODELS["dream"][1] in dream_m3[0]["cmd"]

    # Partial vs complete resume check
    d = tmp_path / "partial_run"
    d.mkdir()
    (d / "run_meta.json").write_text("{}", encoding="utf-8")
    (d / "predictions.jsonl").write_text('{"id":"q1"}\n{"id":"q2"}\n', encoding="utf-8")
    assert is_task_complete(d, 50) is False
    assert is_task_complete(d, 2) is True


def test_analyze_phase_c_end_to_end_on_mock_data(tmp_path: Path) -> None:
    # Strictly synthetic mock data in tmp_path — ZERO access to real test_unseen / short_test_30
    res_dir = tmp_path / "phase_c_mock"
    res_dir.mkdir()

    inf_qids = [f"inf_{i}" for i in range(4)]
    cov_qids = [f"cov_{i}" for i in range(4)]
    short_qids = [f"short_{i}" for i in range(4)]

    covqa_meta = {
        q: {"id": q, "answers": [["paris", "city of light"], ["london"], ["tokyo"]], "category": "city"}
        for q in cov_qids
    }
    short_meta = {
        q: {"id": q, "expected_max_words": 15}
        for q in short_qids
    }

    def _mock_bge(texts: list[str]) -> np.ndarray:
        vecs = []
        for idx, txt in enumerate(texts):
            v = np.zeros((8,), dtype=np.float32)
            # Hash text tokens to produce deterministic unit-norm semantic embeddings
            for tok in txt.lower().split():
                v[sum(ord(c) for c in tok) % 8] += 1.0
            v[idx % 8] += 0.25
            n = np.linalg.norm(v)
            vecs.append(v / (n if n > 0 else 1.0))
        return np.asarray(vecs, dtype=np.float32)

    arms_all = ("b0_det", "pair_pl15", "tlc10", "egi", "m3_rac318", "daedal")
    vocab_phrases = [
        "Paris offers iconic museums, historic riverside architecture, and culinary neighborhoods across every district for visitors.",
        "London features classical theater halls, expansive royal parks, financial hubs, and vibrant local street markets.",
        "Tokyo blends centuries-old wooden shrines with dense transit lines, neon alleyways, and quiet residential gardens.",
        "Vienna showcases grand concert halls, imperial palace courtyards, traditional coffee houses, and scholarly museums.",
        "Prague highlights medieval stone bridges, gothic church spires, cobblestone alleys, and peaceful hilltop gardens.",
        "Kyoto preserves quiet bamboo groves, artisan tea workshops, mossy temples, and seasonal mountain trails.",
        "Lisbon combines steep tiled streets, coastal Atlantic tramways, historic fortresses, and sunlit river viewpoints.",
        "Seoul connects modern research campuses, mountain hiking trails, street food alleys, and ancient stone palaces.",
    ]

    for fam in ("dream", "llada", "llada2", "sdar"):
        for sd in (101, 202):
            for arm in arms_all:
                if arm == "daedal" and fam not in ("dream", "llada"):
                    continue
                # InfChat
                inf_d = res_dir / f"pc_{fam}_infchat_{arm}_s{sd}"
                inf_d.mkdir()
                nfe_inf = 78.0 if arm == "daedal" else 64.0
                (inf_d / "run_meta.json").write_text(json.dumps({
                    "mean_nfe": nfe_inf,
                    "stop_token_ids": [11],
                    "stage2_telemetry_summary": {
                        "expected_u": 0.08 if "m3" in arm else 0.0,
                        "expected_r": 0.0005 if "m3" in arm else 0.0,
                        "policy_kl_vs_q0": 0.045 if "m3" in arm else 0.0,
                        "committed_content_occluded_tokens": 0 if "m3" in arm else (20 if arm == "b0_det" else 2),
                    },
                }), encoding="utf-8")
                with open(inf_d / "predictions.jsonl", "w", encoding="utf-8") as f:
                    for q_i, q in enumerate(inf_qids):
                        if arm == "b0_det":
                            preds = [vocab_phrases[0]] * 6 + ["", ""]
                        elif arm == "m3_rac318":
                            preds = [vocab_phrases[(k_i + q_i + sd) % 8] for k_i in range(8)]
                        else:
                            preds = [vocab_phrases[(k_i % 4)] for k_i in range(7)] + [""]
                        f.write(json.dumps({"id": q, "dataset": "infinity_chat100", "predictions": preds, "nfe_chunks": [int(nfe_inf)]}) + "\n")

                # CovQA
                cov_d = res_dir / f"pc_{fam}_covqa_{arm}_s{sd}"
                cov_d.mkdir()
                nfe_cov = 20.0 if arm == "daedal" else 32.0
                (cov_d / "run_meta.json").write_text(json.dumps({"mean_nfe": nfe_cov}), encoding="utf-8")
                with open(cov_d / "predictions.jsonl", "w", encoding="utf-8") as f:
                    for q in cov_qids:
                        if arm == "egi":
                            preds = ["Paris", "wrong", "wrong", "London", "wrong", "wrong", "wrong", "wrong"]
                        elif arm == "b0_det":
                            preds = ["Paris"] * 7 + ["wrong"]
                        elif arm == "m3_rac318":
                            preds = ["Paris", "London", "Tokyo", "Paris", "London", "Tokyo", "Paris", "wrong"]
                        else:
                            preds = ["Paris", "London", "Paris", "Paris", "wrong", "London", "Paris", "wrong"]
                        f.write(json.dumps({"id": q, "dataset": "coverageqa", "predictions": preds, "nfe_chunks": [int(nfe_cov)]}) + "\n")

                # Short32
                sh_d = res_dir / f"pc_{fam}_short32_{arm}_s{sd}"
                sh_d.mkdir()
                (sh_d / "run_meta.json").write_text(json.dumps({"mean_nfe": 32.0}), encoding="utf-8")
                with open(sh_d / "predictions.jsonl", "w", encoding="utf-8") as f:
                    for q in short_qids:
                        preds = ["Short precise answer."] * 8
                        f.write(json.dumps({"id": q, "dataset": "short_test", "predictions": preds, "nfe_chunks": [32]}) + "\n")

    payload, md = run_analysis(
        results_dir=res_dir,
        split_mode="test",
        encode_bge=_mock_bge,
        inf_qids=inf_qids,
        cov_qids=cov_qids,
        short_qids=short_qids,
        covqa_meta=covqa_meta,
        short_meta=short_meta,
        stop_ids_by_model={m: (11,) for m in ("dream", "llada", "llada2", "sdar")},
    )

    assert payload["n_runs_discovered"] == 132
    assert len(payload["infchat_means"]) == 4
    assert len(payload["covqa_means"]) == 4
    assert len(payload["short32_means"]) == 4
    for fam in ("dream", "llada", "llada2", "sdar"):
        assert "m3_vs_b0_det" in payload["infchat_contrasts"][fam]
        assert "m3_vs_tlc10" in payload["infchat_contrasts"][fam]
        assert "m3_vs_egi" in payload["infchat_contrasts"][fam]
        assert "k16" in payload["infchat_k_scaling"][fam]["m3_rac318"]
        assert payload["pareto_check"][fam]["m3_on_frontier"] is True
        assert payload["short32_means"][fam]["m3_rac318"]["pass_all_085"] is True
    assert "SDAR-8B-Chat-b32" in md and "LLaDA2.0-mini" in md
