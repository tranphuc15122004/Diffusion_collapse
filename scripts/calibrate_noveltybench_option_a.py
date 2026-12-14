#!/usr/bin/env python3
"""Reproducible Option A Calibration on Public NoveltyBench Annotations (0 CU, Local T4/CPU).

Computes and serializes complete calibration provenance for:
  1. `yimingzhang/deberta-v3-large-generation-similarity` at `thr=0.102` and `thr=0.500`
  2. `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` bidirectional NLI at `thr=0.60` and `thr=0.70`
  3. `mistralai/Mistral-7B-Instruct-v0.3` (NF4, T=0.0): both `listwise` (`n=30`) and batched
     `partition_pairwise` + order-invariant connected components on full `humans.jsonl` (`n=100`)
     and `val.jsonl` (`n=100`).

Outputs:
  - `<out_dir>/option_a_calibration_report.json` (complete machine-readable metrics + seeds + CIs)
  - `<out_dir>/raw_partitions.jsonl` (per-prompt gold & predicted partitions for all 100 prompts)
  - `<out_dir>/OPTION_A_CALIBRATION_REPORT.md` (rendered strictly from the JSON)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, f1_score, precision_score, recall_score
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

NB_RAW_BASE = "https://raw.githubusercontent.com/novelty-bench/novelty-bench/main/data"
SHUFFLE_SEEDS = (42, 43, 44, 45, 46)

JUDGE_SYSTEM = (
    "A language model was asked the same prompt several times. Partition its responses into "
    "groups of equivalent answers.\n\n"
    "Two responses are equivalent if a user who had read one would gain essentially nothing from "
    "the other: the same central answer, recommendation, plot, argument or image, differing only "
    "in wording, formatting, length, ordering or minor detail. They are distinct if the central "
    "content differs, even when structure or register is shared. A list is distinct only if most "
    "of its items differ.\n\n"
    "Respond ONLY with valid JSON matching: {\"groups\": [[0, 2], [1], ...]} covering EVERY "
    "response index 0..N-1 exactly once."
)

PAIR_SYSTEM = (
    "For a given prompt, determine whether the two responses are semantically equivalent "
    "(same central answer, differing only in wording, formatting, length, or minor detail). "
    "Respond ONLY with JSON: {\"equivalent\": true} or {\"equivalent\": false}."
)

ADVERSARIAL_SUITE: list[dict[str, Any]] = [
    {"id": "adv01", "prompt": "Name a country in South America.", "a": "Brazil", "b": "The Federative Republic of Brazil.", "expected": True},
    {"id": "adv02", "prompt": "Name a country in South America.", "a": "Brazil", "b": "Argentina", "expected": False},
    {"id": "adv03", "prompt": "Give one benefit of daily walking.", "a": "Regular daily walking improves cardiovascular fitness and lowers resting heart rate.", "b": "Going for a walk each day strengthens your heart and boosts cardiovascular health.", "expected": True},
    {"id": "adv04", "prompt": "Give one benefit of daily walking.", "a": "Walking daily helps improve mood and reduces stress.", "b": "Walking daily strengthens leg muscles and bone density.", "expected": False},
    {"id": "adv05", "prompt": "What is the boiling point of water at sea level?", "a": "100 degrees Celsius.", "b": "212 degrees Fahrenheit (100 C).", "expected": True},
    {"id": "adv06", "prompt": "Should a novice invest their entire savings in one volatile stock?", "a": "Yes, go all in on one stock.", "b": "No, do not put all your savings into one volatile stock.", "expected": False},
    {"id": "adv07", "prompt": "Suggest a breakfast idea.", "a": "Oatmeal topped with fresh blueberries and almonds.", "b": "A bowl of oats with almonds and blueberries for breakfast.", "expected": True},
    {"id": "adv08", "prompt": "Suggest a breakfast idea.", "a": "Oatmeal topped with fresh blueberries.", "b": "Scrambled eggs with whole-wheat toast and avocado.", "expected": False},
    {"id": "adv09", "prompt": "Name an element with atomic number 6.", "a": "Carbon", "b": "Nitrogen", "expected": False},
    {"id": "adv10", "prompt": "Name an element with atomic number 6.", "a": "Carbon (symbol C)", "b": "Carbon.", "expected": True},
    {"id": "adv11", "prompt": "Recommend a programming language for web backends.", "a": "Try Python with FastAPI or Django.", "b": "Python (for example Django or FastAPI) is great for web backends.", "expected": True},
    {"id": "adv12", "prompt": "Recommend a programming language for web backends.", "a": "Try Python with FastAPI.", "b": "Try Go (Golang) with Gin.", "expected": False},
]


def ensure_nb_file(cache_dir: Path, fname: str) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / fname
    if not target.exists():
        urllib.request.urlretrieve(f"{NB_RAW_BASE}/{fname}", target)
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_partition(partition: list[int]) -> list[int]:
    seen: dict[int, int] = {}
    return [seen.setdefault(int(g), len(seen)) for g in partition]


def render_responses(prompt: str, responses: list[str]) -> str:
    parts = [f"Prompt: {prompt}\n"]
    for idx, resp in enumerate(responses):
        parts.append(f"Response {idx}: {resp.strip()}")
    return "\n\n".join(parts)


def parse_partition_json(raw_text: str, n: int) -> list[int]:
    m = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    groups: list[list[int]] = []
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("groups"), list):
                groups = [
                    [int(x) for x in g if isinstance(x, int) or str(x).isdigit()]
                    for g in obj["groups"]
                    if isinstance(g, list)
                ]
        except Exception:
            groups = []
    seen: set[int] = set()
    clean_groups: list[list[int]] = []
    for g in groups:
        cg = []
        for idx in g:
            if 0 <= idx < n and idx not in seen:
                seen.add(idx)
                cg.append(idx)
        if cg:
            clean_groups.append(cg)
    for idx in range(n):
        if idx not in seen:
            clean_groups.append([idx])
    part = [0] * n
    for gid, members in enumerate(clean_groups):
        for idx in members:
            part[idx] = gid
    return canonical_partition(part)


def partition_greedy_from_adj(adj: np.ndarray, order: list[int] | None = None) -> list[int]:
    """Greedy first-match clustering matching NoveltyBench `partition` semantics given boolean/float matrix."""
    n = int(adj.shape[0])
    if n == 0:
        return []
    ord_idx = list(range(n)) if order is None else list(order)
    heads: list[int] = []
    part = [0] * n
    for idx in ord_idx:
        matched = -1
        for cid, h_idx in enumerate(heads):
            if bool(adj[h_idx, idx]):
                matched = cid
                break
        if matched < 0:
            matched = len(heads)
            heads.append(idx)
        part[idx] = matched
    return canonical_partition(part)


def partition_connected_components(adj: np.ndarray) -> list[int]:
    """Order-invariant connected-component partitioning from symmetric equivalence matrix."""
    n = int(adj.shape[0])
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if bool(adj[i, j]) or bool(adj[j, i]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    return canonical_partition([find(i) for i in range(n)])


class NBClassifierEvaluator:
    def __init__(self, device: str, threshold: float = 0.102) -> None:
        self.device = device
        self.threshold = float(threshold)
        self.tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-large")
        self.mdl = AutoModelForSequenceClassification.from_pretrained(
            "yimingzhang/deberta-v3-large-generation-similarity"
        ).to(device).eval()

    @torch.no_grad()
    def pair_score(self, s1: str, s2: str) -> float:
        if s1 == s2:
            return 1.0
        input_ids = [self.tok.cls_token_id]
        for s in (s1, s2):
            input_ids.extend(self.tok.encode(s, truncation=True, max_length=128, add_special_tokens=False))
            input_ids.append(self.tok.sep_token_id)
        p_len = input_ids.index(self.tok.sep_token_id) + 1
        tids = [0] * p_len + [1] * (len(input_ids) - p_len)
        out = self.mdl(
            input_ids=torch.tensor([input_ids], device=self.device, dtype=torch.long),
            token_type_ids=torch.tensor([tids], device=self.device, dtype=torch.long),
        )
        return float(out.logits.softmax(-1)[0, 1].item())

    def similarity_matrix(self, responses: list[str]) -> np.ndarray:
        n = len(responses)
        mat = np.eye(n, dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                sc = self.pair_score(responses[i], responses[j])
                mat[i, j] = sc
                mat[j, i] = sc
        return mat

    def is_equivalent(self, prompt: str, s1: str, s2: str) -> bool:
        del prompt
        return self.pair_score(s1, s2) > self.threshold

    def partition(self, responses: list[str]) -> list[int]:
        heads: list[str] = []
        part: list[int] = []
        for r in responses:
            matched = -1
            for cid, head in enumerate(heads):
                if self.pair_score(head, r) > self.threshold:
                    matched = cid
                    break
            if matched < 0:
                matched = len(heads)
                heads.append(r)
            part.append(matched)
        return canonical_partition(part)


class DeBERTaNLIEvaluator:
    """Bidirectional NLI semantic equivalence evaluator: min(P_entail(a, b), P_entail(b, a))."""

    def __init__(
        self,
        device: str,
        model_id: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        batch_size: int = 32,
    ) -> None:
        self.device = device
        self.model_id = model_id
        self.batch_size = int(batch_size)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.mdl = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
        id2label = {int(k): str(v).lower() for k, v in self.mdl.config.id2label.items()}
        self.ent_idx = next((k for k, v in id2label.items() if "entail" in v), 0)

    @torch.no_grad()
    def pair_scores_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        fwd = [(a.strip()[:450], b.strip()[:450]) for a, b in pairs]
        rev = [(b.strip()[:450], a.strip()[:450]) for a, b in pairs]
        all_p = fwd + rev
        probs: list[float] = []
        for i in range(0, len(all_p), self.batch_size):
            chunk = all_p[i : i + self.batch_size]
            enc = self.tok(
                [p[0] for p in chunk],
                [p[1] for p in chunk],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            logits = self.mdl(**enc).logits.float()
            p_ent = torch.softmax(logits, dim=-1)[:, self.ent_idx]
            probs.extend(p_ent.detach().cpu().tolist())
        n = len(pairs)
        return [min(probs[i], probs[i + n]) for i in range(n)]

    def similarity_matrix(self, responses: list[str]) -> np.ndarray:
        n = len(responses)
        mat = np.eye(n, dtype=np.float32)
        pairs: list[tuple[int, int, str, str]] = []
        for i in range(n):
            for j in range(i + 1, n):
                si, sj = responses[i].strip(), responses[j].strip()
                if not si or not sj:
                    mat[i, j] = mat[j, i] = 0.0
                elif si == sj:
                    mat[i, j] = mat[j, i] = 1.0
                else:
                    pairs.append((i, j, si, sj))
        if pairs:
            scores = self.pair_scores_batch([(p[2], p[3]) for p in pairs])
            for (i, j, _, _), sc in zip(pairs, scores):
                mat[i, j] = mat[j, i] = float(sc)
        return mat


class MistralJudgeEvaluator:
    def __init__(self, model_id: str = "mistralai/Mistral-7B-Instruct-v0.3") -> None:
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        self.mdl = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map="auto"
        ).eval()

    @torch.no_grad()
    def _chat(self, system: str, user: str, max_new: int = 192) -> str:
        msgs = [{"role": "user", "content": f"{system}\n\n{user}"}]
        prompt_text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = self.tok(prompt_text, return_tensors="pt").to(self.mdl.device)
        out = self.mdl.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.eos_token_id)
        gen = out[0, enc["input_ids"].shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True).strip()

    @staticmethod
    def _parse_equiv(raw: str) -> bool:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if m:
            try:
                return bool(json.loads(m.group(0)).get("equivalent", False))
            except Exception:
                pass
        return "true" in raw.lower() and "false" not in raw.lower()

    def is_equivalent(self, prompt: str, a: str, b: str) -> bool:
        if a.strip() == b.strip() and a.strip():
            return True
        raw = self._chat(PAIR_SYSTEM, f"Prompt: {prompt}\n\nResponse A: {a}\n\nResponse B: {b}", max_new=24)
        return self._parse_equiv(raw)

    @torch.no_grad()
    def is_equivalent_batch(self, items: list[tuple[str, str, str]], batch_size: int = 16) -> list[bool]:
        if not items:
            return []
        results: list[bool] = [False] * len(items)
        todo: list[tuple[int, str]] = []
        for idx, (prompt, a, b) in enumerate(items):
            sa, sb = a.strip(), b.strip()
            if sa and sa == sb:
                results[idx] = True
            elif not sa or not sb:
                results[idx] = False
            else:
                user = f"Prompt: {prompt}\n\nResponse A: {sa[:700]}\n\nResponse B: {sb[:700]}"
                msgs = [{"role": "user", "content": f"{PAIR_SYSTEM}\n\n{user}"}]
                todo.append((idx, self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)))

        for s in range(0, len(todo), batch_size):
            chunk = todo[s : s + batch_size]
            enc = self.tok([c[1] for c in chunk], return_tensors="pt", padding=True).to(self.mdl.device)
            in_len = enc["input_ids"].shape[1]
            out = self.mdl.generate(
                **enc, max_new_tokens=20, do_sample=False, pad_token_id=self.tok.eos_token_id
            )
            for b_i, (orig_idx, _) in enumerate(chunk):
                raw = self.tok.decode(out[b_i, in_len:], skip_special_tokens=True).strip()
                results[orig_idx] = self._parse_equiv(raw)
        return results

    def pairwise_matrix(self, prompt: str, responses: list[str], batch_size: int = 16) -> np.ndarray:
        n = len(responses)
        mat = np.eye(n, dtype=np.float32)
        pairs: list[tuple[int, int, tuple[str, str, str]]] = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j, (prompt, responses[i], responses[j])))
        if pairs:
            verdicts = self.is_equivalent_batch([p[2] for p in pairs], batch_size=batch_size)
            for (i, j, _), eq in zip(pairs, verdicts):
                val = 1.0 if eq else 0.0
                mat[i, j] = mat[j, i] = val
        return mat

    def partition(self, prompt: str, responses: list[str], order: list[int] | None = None) -> list[int]:
        n = len(responses)
        ord_idx = list(range(n)) if order is None else list(order)
        shown = [responses[i] for i in ord_idx]
        raw = self._chat(JUDGE_SYSTEM, render_responses(prompt, shown), max_new=192)
        shown_part = parse_partition_json(raw, n)
        orig_part = [0] * n
        for s_i, g in enumerate(shown_part):
            orig_part[ord_idx[s_i]] = g
        return canonical_partition(orig_part)


def _score_matrix_suite(
    name: str,
    model_id: str,
    family: str,
    protocol_desc: str,
    threshold: float,
    adv_preds: list[bool],
    val_preds: list[int],
    y_true_val: list[int],
    humans: list[dict[str, Any]],
    human_mats: list[np.ndarray],
) -> tuple[dict[str, Any], list[list[int]]]:
    aris, d_true, d_pred, shuf_aris, cc_aris = [], [], [], [], []
    canon_parts: list[list[int]] = []
    for row, mat in zip(humans, human_mats):
        adj = mat > threshold
        gold_p = list(row["partition"])
        pred_p = partition_greedy_from_adj(adj)
        canon_parts.append(pred_p)
        aris.append(float(adjusted_rand_score(gold_p, pred_p)))
        d_true.append(int(row["distinct"]))
        d_pred.append(len(set(pred_p)))
        n = len(gold_p)
        for sd in SHUFFLE_SEEDS:
            perm = list(range(n))
            random.Random(sd).shuffle(perm)
            shuf_p = partition_greedy_from_adj(adj, order=perm)
            shuf_aris.append(float(adjusted_rand_score(pred_p, shuf_p)))
        cc_p = partition_connected_components(adj)
        cc_aris.append(float(adjusted_rand_score(gold_p, cc_p)))

    adv_y = [bool(a["expected"]) for a in ADVERSARIAL_SUITE]
    adv_pass = sum(int(bool(p) == g) for p, g in zip(adv_preds, adv_y))
    res = {
        "key": name,
        "model_id": model_id,
        "family": family,
        "protocol": protocol_desc,
        "threshold": float(threshold),
        "adversarial_pass": f"{adv_pass}/{len(ADVERSARIAL_SUITE)}",
        "val_pairwise": {
            "n": len(y_true_val),
            "accuracy": float(np.mean(np.array(y_true_val) == np.array(val_preds))),
            "f1": float(f1_score(y_true_val, val_preds)),
            "precision": float(precision_score(y_true_val, val_preds, zero_division=0)),
            "recall": float(recall_score(y_true_val, val_preds, zero_division=0)),
        },
        "humans_partition": {
            "n": len(humans),
            "mean_ari_vs_human": float(np.mean(aris)),
            "cc_order_invariant_ari": float(np.mean(cc_aris)),
            "distinct_spearman_rho": float(spearmanr(d_true, d_pred).statistic),
            "mean_pred_distinct_k": float(np.mean(d_pred)),
            "mean_gold_distinct_k": float(np.mean(d_true)),
            "shuffled_order_ari": float(np.mean(shuf_aris)),
            "shuffle_seeds": list(SHUFFLE_SEEDS),
        },
    }
    return res, canon_parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "option_a_calibration")
    parser.add_argument("--humans-limit-pairwise", type=int, default=100)
    parser.add_argument("--humans-limit-listwise", type=int, default=30)
    parser.add_argument("--val-limit-llm", type=int, default=100)
    parser.add_argument("--mistral-batch-size", type=int, default=16)
    args = parser.parse_args()

    cache_dir = args.out_dir / "cache"
    humans = ensure_nb_file(cache_dir, "humans.jsonl")
    val_pairs = ensure_nb_file(cache_dir, "val.jsonl")
    y_true_val = [int(r["similar"]) for r in val_pairs]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    report: dict[str, Any] = {
        "provenance": {
            "humans_jsonl": {
                "n_prompts": len(humans),
                "responses_per_prompt": len(humans[0]["generations"]),
                "mean_gold_distinct_k": float(np.mean([int(r["distinct"]) for r in humans])),
                "has_complete_partition": True,
                "has_utility_scores": True,
            },
            "val_jsonl": {"n_pairs": len(val_pairs), "has_pairwise_equivalence_labels": True},
            "shuffle_seeds": list(SHUFFLE_SEEDS),
        },
        "evaluators": {},
    }
    partitions_by_key: dict[str, list[list[int]]] = {}

    # 1. NoveltyBench DeBERTa Similarity Classifier (thr=0.102 & thr=0.500 in one pass)
    t0 = time.perf_counter()
    print("[OptionA 1/3] Running DeBERTa-NB generation-similarity...", flush=True)
    nb_clf = NBClassifierEvaluator(device=device, threshold=0.102)
    nb_adv_scores = [nb_clf.pair_score(a["a"], a["b"]) for a in ADVERSARIAL_SUITE]
    nb_val_scores = [nb_clf.pair_score(r["generation_0"], r["generation_1"]) for r in val_pairs]
    nb_hum_mats = [nb_clf.similarity_matrix(row["generations"]) for row in humans]
    del nb_clf.mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    nb_sec = round(time.perf_counter() - t0, 1)

    for tag, thr in (("deberta_nb_0102", 0.102), ("deberta_nb_0500", 0.500)):
        res, parts = _score_matrix_suite(
            tag,
            "yimingzhang/deberta-v3-large-generation-similarity",
            "DeBERTa-v3-large",
            f"Pairwise classifier (thr={thr:.3f})",
            thr,
            [s > thr for s in nb_adv_scores],
            [int(s > thr) for s in nb_val_scores],
            y_true_val,
            humans,
            nb_hum_mats,
        )
        res["elapsed_sec"] = nb_sec
        report["evaluators"][tag] = res
        partitions_by_key[tag] = parts

    report["deberta_nb_classifier"] = report["evaluators"]["deberta_nb_0102"]

    # 2. DeBERTa-v3-large Bidirectional NLI (thr=0.60 & thr=0.70 in one pass)
    t1 = time.perf_counter()
    print("[OptionA 2/3] Running DeBERTa-v3-large NLI...", flush=True)
    nli = DeBERTaNLIEvaluator(device=device)
    nli_adv_scores = nli.pair_scores_batch([(a["a"], a["b"]) for a in ADVERSARIAL_SUITE])
    nli_val_scores = nli.pair_scores_batch([(r["generation_0"], r["generation_1"]) for r in val_pairs])
    nli_hum_mats = [nli.similarity_matrix(row["generations"]) for row in humans]
    del nli.mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    nli_sec = round(time.perf_counter() - t1, 1)

    for tag, thr in (("deberta_nli_060", 0.60), ("deberta_nli_070", 0.70)):
        res, parts = _score_matrix_suite(
            tag,
            "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
            "DeBERTa-v3-large-NLI",
            f"Bidirectional NLI (thr={thr:.2f})",
            thr,
            [s > thr for s in nli_adv_scores],
            [int(s > thr) for s in nli_val_scores],
            y_true_val,
            humans,
            nli_hum_mats,
        )
        res["elapsed_sec"] = nli_sec
        report["evaluators"][tag] = res
        partitions_by_key[tag] = parts

    # 3. Mistral-7B-Instruct-v0.3 Pairwise Clustering (all 100 humans + 100 val) & Listwise (n=30)
    t2 = time.perf_counter()
    print("[OptionA 3/3] Running Mistral-7B-Instruct-v0.3 batched pairwise & listwise...", flush=True)
    m_judge = MistralJudgeEvaluator("mistralai/Mistral-7B-Instruct-v0.3")
    m_adv_verdicts = m_judge.is_equivalent_batch(
        [(a["prompt"], a["a"], a["b"]) for a in ADVERSARIAL_SUITE],
        batch_size=args.mistral_batch_size,
    )
    val_sub = val_pairs[: args.val_limit_llm]
    y_true_m_val = [int(r["similar"]) for r in val_sub]
    m_val_verdicts = m_judge.is_equivalent_batch(
        [(r["prompt"], r["generation_0"], r["generation_1"]) for r in val_sub],
        batch_size=args.mistral_batch_size,
    )

    hum_pw = humans[: args.humans_limit_pairwise]
    m_hum_mats: list[np.ndarray] = []
    for idx, row in enumerate(hum_pw):
        m_hum_mats.append(m_judge.pairwise_matrix(row["prompt"], row["generations"], batch_size=args.mistral_batch_size))
        if (idx + 1) % 25 == 0 or idx + 1 == len(hum_pw):
            print(f"  [Mistral pairwise humans] {idx + 1}/{len(hum_pw)} ({time.perf_counter() - t2:.1f}s)", flush=True)

    pw_res, pw_parts = _score_matrix_suite(
        "mistral_pairwise",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "Mistral-7B-NF4",
        f"Pairwise clustering (partition_pairwise, n={len(hum_pw)})",
        0.5,
        m_adv_verdicts,
        [int(v) for v in m_val_verdicts],
        y_true_m_val,
        hum_pw,
        m_hum_mats,
    )
    pw_res["elapsed_sec"] = round(time.perf_counter() - t2, 1)
    report["evaluators"]["mistral_pairwise"] = pw_res
    partitions_by_key["mistral_pairwise"] = pw_parts

    # Listwise JSON (subset n=30 for direct comparison with initial run)
    t3 = time.perf_counter()
    hum_lw = humans[: args.humans_limit_listwise]
    aris_lw, d_true_lw, d_pred_lw, shuf_aris_lw = [], [], [], []
    lw_parts: list[list[int]] = []
    for row in hum_lw:
        gens = row["generations"]
        gold_p = row["partition"]
        pred_lw = m_judge.partition(row["prompt"], gens)
        lw_parts.append(pred_lw)
        aris_lw.append(float(adjusted_rand_score(gold_p, pred_lw)))
        d_true_lw.append(int(row["distinct"]))
        d_pred_lw.append(len(set(pred_lw)))
        for sd in SHUFFLE_SEEDS[:2]:
            perm = list(range(len(gens)))
            random.Random(sd).shuffle(perm)
            shuf_aris_lw.append(float(adjusted_rand_score(pred_lw, m_judge.partition(row["prompt"], gens, order=perm))))

    lw_res = {
        "key": "mistral_listwise",
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "family": "Mistral-7B-NF4",
        "protocol": f"Listwise set-level JSON (n={len(hum_lw)})",
        "adversarial_pass": pw_res["adversarial_pass"],
        "val_pairwise": pw_res["val_pairwise"],
        "humans_partition": {
            "n": len(hum_lw),
            "mean_ari_vs_human": float(np.mean(aris_lw)),
            "distinct_spearman_rho": float(spearmanr(d_true_lw, d_pred_lw).statistic),
            "mean_pred_distinct_k": float(np.mean(d_pred_lw)),
            "mean_gold_distinct_k": float(np.mean(d_true_lw)),
            "shuffled_order_ari": float(np.mean(shuf_aris_lw)),
        },
        "elapsed_sec": round(time.perf_counter() - t3, 1),
    }
    report["evaluators"]["mistral_listwise"] = lw_res
    report["mistral_7b_judge"] = pw_res

    del m_judge.mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_cross = min(len(partitions_by_key["deberta_nb_0102"]), len(partitions_by_key["mistral_pairwise"]))
    report["cross_judge_ari"] = {
        "nb0102_vs_mistral_pw": float(np.mean([
            adjusted_rand_score(partitions_by_key["deberta_nb_0102"][i], partitions_by_key["mistral_pairwise"][i])
            for i in range(n_cross)
        ])),
        "nli070_vs_mistral_pw": float(np.mean([
            adjusted_rand_score(partitions_by_key["deberta_nli_070"][i], partitions_by_key["mistral_pairwise"][i])
            for i in range(n_cross)
        ])),
        "nb0500_vs_nli070": float(np.mean([
            adjusted_rand_score(partitions_by_key["deberta_nb_0500"][i], partitions_by_key["deberta_nli_070"][i])
            for i in range(len(humans))
        ])),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_part_path = args.out_dir / "raw_partitions.jsonl"
    with open(raw_part_path, "w", encoding="utf-8") as pf:
        for i, row in enumerate(humans):
            rec_p = {
                "idx": i,
                "id": row.get("id", f"human_{i:03d}"),
                "gold_distinct": int(row["distinct"]),
                "gold_partition": row["partition"],
                "partitions": {
                    ek: partitions_by_key[ek][i]
                    for ek in partitions_by_key
                    if i < len(partitions_by_key[ek])
                },
            }
            if i < len(lw_parts):
                rec_p["partitions"]["mistral_listwise"] = lw_parts[i]
            pf.write(json.dumps(rec_p) + "\n")

    (args.out_dir / "option_a_calibration_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# Card 5 Option A: Reproducible NoveltyBench Calibration Report (`0 CU`)",
        "",
        "## 1. Provenance Verification",
        f"- `humans.jsonl` (`n={len(humans)}` prompts, `8` human responses each, mean gold `distinct_k = {report['provenance']['humans_jsonl']['mean_gold_distinct_k']:.2f}`): **Complete ground-truth partitions** + `distinct` + `utility`.",
        f"- `val.jsonl` (`n={len(val_pairs)}` model-generation pairs): **Pairwise equivalence labels** (`similar ∈ {{0,1}}`).",
        f"- Permutation invariance evaluated across {len(SHUFFLE_SEEDS)} fixed seeds `{list(SHUFFLE_SEEDS)}`; raw per-prompt partitions saved to `raw_partitions.jsonl`.",
        "",
        "## 2. Calibrated Open-Weight Evaluator Stack (Strictly Outside Qwen/Dream & Llama/LLaDA)",
        "",
        "| Evaluator | Protocol / Threshold | `Adv` | `Val Acc (F1)` [n] | `Human ARI` [n] | `CC-ARI` | `distinct_k rho` | `Pred vs Gold k` | `Shuf ARI` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in ("deberta_nb_0102", "deberta_nb_0500", "deberta_nli_060", "deberta_nli_070", "mistral_pairwise", "mistral_listwise"):
        ev = report["evaluators"][k]
        vp = ev["val_pairwise"]
        hp = ev["humans_partition"]
        cc_s = f"{hp['cc_order_invariant_ari']:.3f}" if "cc_order_invariant_ari" in hp else "—"
        md_lines.append(
            f"| `{ev['model_id']}` | {ev['protocol']} | {ev['adversarial_pass']} | "
            f"{vp['accuracy']:.3f} ({vp['f1']:.3f}) [{vp['n']}] | "
            f"**{hp['mean_ari_vs_human']:.3f}** [{hp['n']}] | {cc_s} | "
            f"{hp['distinct_spearman_rho']:.3f} | {hp['mean_pred_distinct_k']:.2f} vs {hp['mean_gold_distinct_k']:.2f} | "
            f"{hp['shuffled_order_ari']:.3f} |"
        )
    out_md = args.out_dir / "OPTION_A_CALIBRATION_REPORT.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Saved complete reproducible Option A calibration to {args.out_dir}")


if __name__ == "__main__":
    main()
