"""Unit tests for OpenFirst supplement package (Groups A, B, C) and adapters enforce_top_p."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from experiments.reach_dev.pool.supplement_3090 import (
    audit_group_a,
    blind_judge_prep,
    datasets,
    plan_3090,
    report_supplement,
    supplement_arms,
)
from src.metrics.knowledge import match_coverageqa_group, normalize_text
from src.official_baselines import adapters


def test_enforce_top_p_filters_outside_nucleus() -> None:
    logits = torch.tensor([[10.0, 9.0, 1.0, -5.0, -5.0, -5.0]])
    filtered = adapters._nucleus_filter_logits(logits, temperature=0.6, top_p=0.90)
    # Token 0 dominates heavily at T=0.6 -> only token 0 survives top_p=0.90
    assert torch.isfinite(filtered[0, 0])
    assert torch.all(filtered[0, 2:] == -torch.inf)
    # Disabled / top_p=1.0 leaves logits untouched
    assert torch.equal(adapters._nucleus_filter_logits(logits, 0.6, 1.0), logits)
    assert torch.equal(adapters._nucleus_filter_logits(logits, 0.0, 0.5), logits)


def test_enforce_top_p_guard_restores_module_attr() -> None:
    def orig(logits: torch.Tensor, temp: float) -> torch.Tensor:
        return logits.exp()

    mod = SimpleNamespace(add_gumbel_noise=orig)
    logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
    with adapters._enforce_top_p_guard(mod, top_p=0.95, enabled=True):
        out = mod.add_gumbel_noise(logits, 0.6)
        assert out[0, 0].item() > 0
        assert torch.all(out[0, 1:] == -torch.inf)
    assert mod.add_gumbel_noise is orig


def test_shared_prefix_40_schema_and_self_match() -> None:
    rows = datasets.load_dataset("shared_prefix")
    assert len(rows) == 40
    sp = [r for r in rows if r["split"] == "shared_prefix"]
    mw = [r for r in rows if r["split"] == "multi_word"]
    assert len(sp) == 20 and len(mw) == 20
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert r["dataset"] == "coverageqa"
        assert r["num_answer_groups"] == len(r["answers"])
        for g_idx, grp in enumerate(r["answers"]):
            for alias in grp:
                matched = match_coverageqa_group(alias, r["answers"], r.get("category"))
                assert matched == g_idx, f"{r['id']}: alias '{alias}' matched {matched} instead of {g_idx}"
    # Every shared_prefix question shares a common first word across all groups (sp_02 allows north/south).
    for r in sp:
        if r["id"] == "sp_02":
            assert {normalize_text(g[0]).split()[0] for g in r["answers"]} == {"north", "south"}
        else:
            first_words = {normalize_text(g[0]).split()[0] for g in r["answers"]}
            assert len(first_words) == 1, f"{r['id']} has multiple first words: {first_words}"


def test_datasets_exact_match_run_night_newq2rest() -> None:
    from experiments.reach_dev.pool.lfcode import run_night

    a = [r["id"] for r in datasets.load_dataset("newq2rest")]
    b = [r["id"] for r in run_night.load("newq2rest")]
    assert a == b and len(a) == 63
    assert len(datasets.load_dataset("short_test")) == 30
    assert len(datasets.load_dataset("covtest")) == 95
    assert len(datasets.load_dataset("inftest")) == 50


def test_audit_group_a_merged_synthetic(tmp_path: Path) -> None:
    cov = datasets.load_dataset("covtest")
    q0, q1 = cov[0], cov[1]
    a0, a1 = q0["answers"][0][0], q0["answers"][1][0]
    b0 = q1["answers"][0][0]
    rows = [
        {
            "model": "llada",
            "data": "covtest",
            "arm": "openfirst",
            "seed": 404,
            "id": q0["id"],
            "texts": [a0, a0, a1, a1, a0, a1, "wrong", "wrong"],
            "groups": [0, 0, 1, 1, 0, 1, None, None],
            "gold_count": len(q0["answers"]),
            "kind": "closed",
            "cost": {"calls": 38, "sequences": 252, "tokens": 12000},
            "options": {"tokens": [1, 2, 3], "p": [0.5, 0.3, 0.2], "odds": [2.0, 1.5, -1.0], "w": [0.5, 0.4, 0.1], "said": [a0, a1, "wrong"]},
        },
        {
            "model": "llada",
            "data": "covtest",
            "arm": "openfirst",
            "seed": 505,
            "id": q0["id"],
            "texts": [a0, a1, a0, a1, a0, a1, a0, "wrong"],
            "groups": [0, 1, 0, 1, 0, 1, 0, None],
            "gold_count": len(q0["answers"]),
            "kind": "closed",
            "cost": {"calls": 38, "sequences": 252, "tokens": 12000},
            "options": {"tokens": [1, 2, 3], "p": [0.5, 0.3, 0.2], "odds": [2.0, 1.5, -1.0], "w": [0.5, 0.4, 0.1], "said": [a0, a1, "wrong"]},
        },
        {
            "model": "llada",
            "data": "covtest",
            "arm": "det_post",
            "seed": 404,
            "id": q0["id"],
            "texts": [a0] * 8,
            "groups": [0] * 8,
            "gold_count": len(q0["answers"]),
            "cost": {"calls": 32, "sequences": 256, "tokens": 13000},
        },
        {
            "model": "llada",
            "data": "covtest",
            "arm": "det_post",
            "seed": 505,
            "id": q0["id"],
            "texts": [a1] * 8,
            "groups": [1] * 8,
            "gold_count": len(q0["answers"]),
            "cost": {"calls": 32, "sequences": 256, "tokens": 13000},
        },
        {
            "model": "llada",
            "data": "covtest",
            "arm": "lead",
            "seed": 404,
            "id": q0["id"],
            "texts": [a0] * 8,
            "groups": [0] * 8,
            "gold_count": len(q0["answers"]),
        },
        {
            "model": "llada",
            "data": "covtest",
            "arm": "hot1",
            "seed": 404,
            "id": q0["id"],
            "texts": [a0] * 8,
            "groups": [0] * 8,
            "gold_count": len(q0["answers"]),
        },
        {
            "model": "llada",
            "data": "covtest",
            "arm": "openfirst",
            "seed": 404,
            "id": q1["id"],
            "texts": [b0] * 8,
            "groups": [0] * 8,
            "gold_count": len(q1["answers"]),
            "kind": "decided",
            "options": {"tokens": [], "p": [], "odds": [], "w": [], "said": []},
        },
    ]
    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    with gzip.open(merged_dir / "cells_slim.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    out_dir = tmp_path / "out"
    audit_group_a.main(["merged_audit", "--merged", str(merged_dir), "--out", str(out_dir)])
    data = json.loads((out_dir / "group_a_merged_audit.json").read_text())
    assert data["a1_table_only"]["llada"]["n_questions"] == 2
    assert data["a1_table_only"]["llada"]["n_decided"] == 1
    assert "det_post" in data["a2_equal_hit_audit"]["llada"]
    assert "llada_covtest_openfirst" in data["a3_cost_tokens"]
    assert (out_dir / "group_a_merged_audit.md").exists()


def test_blind_judge_prepare_and_score_roundtrip(tmp_path: Path) -> None:
    inftest = datasets.load_dataset("inftest")[:6]
    rows = []
    for m in ("llada", "dream"):
        for arm in blind_judge_prep.ARMS:
            for item in inftest:
                rows.append({
                    "model": m,
                    "data": "inftest",
                    "arm": arm,
                    "seed": 404,
                    "id": item["id"],
                    "texts": [f"{arm} response for {item['id']}"] * 8,
                })
    merged = tmp_path / "merged"
    merged.mkdir()
    with gzip.open(merged / "cells_slim.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    prep_out = tmp_path / "blind"
    blind_judge_prep.main(["prepare", "--merged", str(merged), "--out", str(prep_out), "--n-human", "12"])
    key = json.loads((prep_out / "blind_key.json").read_text())
    assert len(key["items"]) == 2 * 5 * 6
    assert len(key["human_pairs"]) == 12

    j1, j2 = tmp_path / "judge1.jsonl", tmp_path / "judge2.jsonl"
    with open(j1, "w") as f1, open(j2, "w") as f2:
        for bid, meta in key["items"].items():
            sc = 5 if meta["arm"] == "openfirst" else 3
            f1.write(json.dumps({"blind_id": bid, "score": sc}) + "\n")
            f2.write(json.dumps({"blind_id": bid, "score": max(1, sc - (1 if meta["arm"] == "egi_paper" else 0))}) + "\n")

    hcsv = tmp_path / "human_done.csv"
    with open(prep_out / "human_blind_pairs.csv") as fin, open(hcsv, "w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for i, r in enumerate(reader):
            r["winner"] = "A" if i % 2 == 0 else "B"
            writer.writerow(r)

    blind_judge_prep.main([
        "score",
        "--key", str(prep_out / "blind_key.json"),
        "--llm-ratings", str(j1), str(j2),
        "--human-csv", str(hcsv),
        "--out", str(prep_out),
    ])
    rep = json.loads((prep_out / "blind_judge_report.json").read_text())
    assert rep["llm_judges"]["judge1"]["means"]["pooled_openfirst"] == pytest.approx(5.0)
    assert rep["llm_agreement"]["judge1_vs_judge2"]["qwk"] == pytest.approx(2.0 / 3.0, abs=1e-4)


class _MockTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None):
        ids = [1, 3, 4]
        return {"input_ids": ids}

    def apply_chat_template(self, turns, tokenize: bool = False, add_generation_prompt: bool = True):
        return " ".join(t["content"] for t in turns)

    def decode(self, ids, skip_special_tokens: bool = True):
        vocab = {5: "Yes", 6: "No", 7: "Paris", 8: "London", 9: "Berlin", 2: ""}
        return " ".join(vocab.get(int(i), f"t{i}") for i in ids if int(i) != 2).strip()


class _MockCausalModel(torch.nn.Module):
    def __init__(self, vocab: int = 20):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.vocab = vocab
        self.generation_config = SimpleNamespace(eos_token_id=2)

    def forward(self, input_ids: torch.Tensor, **kwargs):
        bsz, seq = input_ids.shape
        lg = torch.zeros(bsz, seq, self.vocab)
        lg[..., 7] = 3.0
        lg[..., 8] = 2.8
        lg[..., 9] = 2.6
        lg[..., 5] = 2.0  # Yes
        lg[..., 6] = 0.5  # No
        return SimpleNamespace(logits=lg)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **kwargs):
        bsz = input_ids.shape[0]
        extra = torch.full((bsz, max_new_tokens), 2, dtype=torch.long)
        return torch.cat([input_ids, extra], dim=1)


def test_ar_openfirst_mock_and_report(tmp_path: Path) -> None:
    kit = SimpleNamespace(name="qwen", model=_MockCausalModel(), tok=_MockTokenizer(), proto={}, mode="chat_template", seen={}, table=None)
    item = {"id": "mock_q", "dataset": "coverageqa", "question": "Name a European capital.", "answers": [["Paris"], ["London"], ["Berlin"]], "split": "test_unseen"}
    with patch("src.data_utils.format_prompt", return_value="Name a European capital."), patch("src.data_utils.strip_generation_text", side_effect=lambda x, d: x):
        row = supplement_arms.generate(kit, item, 404, "ar_openfirst", "covtest")
    assert len(row["texts"]) == 8
    assert row["kind"] == "closed"
    assert row["cost"]["calls"] > 0 and row["cost"]["sequences"] > 0
    assert row["groups"] is not None

    out_dir = tmp_path / "rep"
    out_dir.mkdir()
    with open(out_dir / "cells.jsonl", "w") as f:
        f.write(json.dumps(row) + "\n")
    summary = report_supplement.build_report(out_dir)
    assert "qwen_covtest" in summary["closed"]
    assert (out_dir / "REPORT_SUPPLEMENT.md").exists()


def test_configurable_table_force_kind() -> None:
    class _MockDiffModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")

        def forward(self, input_ids: torch.Tensor, **kwargs):
            bsz, seq = input_ids.shape
            lg = torch.zeros(bsz, seq, 32)
            lg[..., 7] = 3.0
            lg[..., 8] = 2.8
            lg[..., 9] = 2.6
            lg[..., 5] = 2.0
            lg[..., 6] = 0.5
            return SimpleNamespace(logits=lg)

    tok = _MockTokenizer()
    with patch("experiments.reach_dev.pool.supplement_3090.supplement_arms.Look.wrap", side_effect=lambda m: m), \
         patch.object(supplement_arms.opening, "MASK", 31), \
         patch.object(supplement_arms.opening, "STOPS", (2,)):
        t_open = supplement_arms.ConfigurableTable(_MockDiffModel(), tok, "Q?", [1, 3], 32, force_kind="open")
        t_closed = supplement_arms.ConfigurableTable(_MockDiffModel(), tok, "Q?", [1, 3], 32, force_kind="closed", most=2)
    assert t_open.kind == "open" and t_open.odds is None
    assert t_closed.kind == "closed" and len(t_closed.tokens) == 2 and t_closed.odds is not None


def test_plan_3090_stages_expand() -> None:
    for st in ("smoke", "B1", "B2a", "B2b", "B2c", "B3", "B4", "C1", "C3", "C2a_abl", "C2b", "ref_local", "ref_hot"):
        cells, _ = plan_3090.expand_stage(st, skip_missing=True)
        assert len(cells) > 0, f"Stage {st} expanded to 0 cells"


def test_noveltybench_open_60_schema_and_no_overlap() -> None:
    rows = datasets.load_dataset("newopen")
    assert len(rows) == 60
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert all(i.startswith("nbwc_") for i in ids)
    inf_set = {r["query"].lower().strip() for r in datasets.load_dataset("inftest") + datasets.load_dataset("infdev")}
    for r in rows:
        q = r["query"]
        assert r["dataset"] == "infinity_chat"
        assert r["split"] == "unopened"
        assert "\n" not in q and q.isascii() and len(q.split()) >= 6
        assert q.lower().strip() not in inf_set


def test_run_llm_judge_parse_and_resume_roundtrip(tmp_path: Path) -> None:
    from experiments.reach_dev.pool.supplement_3090 import run_llm_judge

    assert run_llm_judge.parse_score_json('```json\n{"score": 4, "reason": "good"}\n```') == (4, "good")
    assert run_llm_judge.parse_score_json('Score: 5/5 - clear and concise')[0] == 5

    tasks_p = tmp_path / "tasks.jsonl"
    out_p = tmp_path / "ratings.jsonl"
    tasks_p.write_text("\n".join(json.dumps({"blind_id": f"b_{i:04d}", "judge_prompt": f"rate {i}"}) for i in range(3)) + "\n")
    out_p.write_text(json.dumps({"blind_id": "b_0000", "score": 5, "reason": "preexisting"}) + "\n")

    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"score": 3, "reason": "ok"}'}}]}).encode()

    with patch("urllib.request.urlopen", return_value=_FakeResp()) as mock_open:
        stats = run_llm_judge.run_judge(tasks_p, out_p, "openai", "gpt-test", api_key="sk-fake", workers=1)
    assert stats["already_done"] == 1 and stats["written"] == 2 and stats["failed"] == 0
    assert mock_open.call_count == 2
    saved = [json.loads(l) for l in out_p.read_text().splitlines() if l.strip()]
    assert {r["blind_id"]: r["score"] for r in saved} == {"b_0000": 5, "b_0001": 3, "b_0002": 3}


def test_run_llm_judge_codex_cli_mock(tmp_path: Path) -> None:
    from experiments.reach_dev.pool.supplement_3090 import run_llm_judge

    tasks_p = tmp_path / "tasks.jsonl"
    out_p = tmp_path / "codex_ratings.jsonl"
    tasks_p.write_text(json.dumps({"blind_id": "b_0000", "judge_prompt": "rate this"}) + "\n")

    def _fake_run(cmd, **kw):
        out_file = Path(cmd[cmd.index("-o") + 1])
        out_file.write_text('{"score": 4, "reason": "clear"}', encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with patch("experiments.reach_dev.pool.supplement_3090.run_llm_judge.subprocess.run", side_effect=_fake_run) as mock_run:
        stats = run_llm_judge.run_judge(tasks_p, out_p, "codex_cli", "gpt-6-luna", workers=1)
    assert stats["written"] == 1 and stats["failed"] == 0
    assert mock_run.call_count == 1
    cmd_used = mock_run.call_args[0][0]
    assert "codex" in cmd_used and "gpt-6-luna" in cmd_used and "--ephemeral" in cmd_used
    saved = json.loads(out_p.read_text().strip())
    assert saved["score"] == 4 and saved["provider"] == "codex_cli" and saved["model"] == "gpt-6-luna"

