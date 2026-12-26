"""Arms and model loaders for OpenFirst supplement experiments (Groups B & C).

Does NOT modify any SHA-256 locked file in `experiments/reach_dev/pool/lfcode/`.
Supports:
  - B1: `daedal_topp`, `tct_topp`, `tlc_topp`, `eoser_topp`, `taps_topp` (`enforce_top_p=True`)
  - B3: `prior16` (same canvas 46 & top-16 support as beta0, T=1), `release1` (step 1 only, then LFstart2)
  - C1: `ar_openfirst` (autoregressive OpenFirst on Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct)
  - C3: `of_always_check`, `of_always_open`, `of_shown8`, `of_shown16`, `of_most8`
  - C2b: `llada2_det`, `llada2_ord20`, `llada2_openfirst` (Tier-3 block-diffusion b=32, 3090+A4000)
  - Passthrough to existing arms in `b200_arms.py` / `run_first.py` with `keep_full_probs=True` safety.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import math
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from src import llada_sampler as llada, model_loader as ml
from src.official_baselines import adapters
from experiments.reach_dev.pool.lfcode import b200_arms, first, opening, openfirst, run_first, run_open
from experiments.reach_dev.pool.lfcode.budget import Look
from experiments.reach_dev.pool.m3lf import policy, run
from experiments.reach_dev.pool.supplement_3090.datasets import SIZE

CHAT, PLAIN = "chat_template", "unified_fewshot"

MODELS: dict[str, tuple[str, str | None, str]] = {
    **b200_arms.MODELS,
    "llada2_mini": ("inclusionAI/LLaDA2.0-mini", None, CHAT),
}

LLADA2_MASK = 156895
LLADA2_STOP = 156892
LLADA2_BLOCK = 32

TOPP_OFFICIAL: dict[str, dict[str, Any]] = {
    "daedal_topp": dict(alg="official_daedal", block_length=32),
    "tct_topp": dict(alg="official_tct", official_thres=0.9, tlc_tpos=0.1, block_length=32),
    "tlc_topp": dict(alg="official_tlc", tlc_tpos=1.0, block_length=32),
    "eoser_topp": dict(alg="official_eoser", eoser_min_gamma=0.4, block_length=32),
    "taps_topp": dict(alg="official_taps", taps_sigma=0.15, taps_psi=1.0, taps_start=0.05, taps_until=0.95, block_length=32),
}

CONTROL_ARMS = ("prior16", "release1")
SENSITIVITY_ARMS: dict[str, dict[str, Any]] = {
    "of_always_check": dict(force_kind="closed"),
    "of_always_open": dict(force_kind="open"),
    "of_shown8": dict(shown=8),
    "of_shown16": dict(shown=16),
    "of_most8": dict(most=8),
}
LLADA2_ARMS = ("llada2_det", "llada2_ord20", "llada2_openfirst")


def _det_seed(item: dict[str, Any], seed: int) -> int:
    offset = int.from_bytes(hashlib.sha256(item["id"].encode()).digest()[:4], "big") % 100000
    return 42 + (seed - 42) * 10000000 + 100 * offset


def _sync_sizes() -> None:
    run.SIZE.update(SIZE)


def _patch_keep_full_probs() -> contextlib.AbstractContextManager[Any]:
    """Ensure `sample_candidates_and_rank_stats` returns full probs on HEAD `src/` for Det controls."""
    def _wrap(orig: Any) -> Any:
        def _fn(logits: torch.Tensor, **kw: Any) -> dict[str, torch.Tensor]:
            kw = dict(kw)
            kw.setdefault("keep_full_probs", True)
            return orig(logits, **kw)
        return _fn

    stack = contextlib.ExitStack()
    stack.enter_context(patch.object(llada, "sample_candidates_and_rank_stats", _wrap(llada.sample_candidates_and_rank_stats)))
    stack.enter_context(patch.object(ml, "sample_candidates_and_rank_stats", _wrap(ml.sample_candidates_and_rank_stats)))
    return stack


class ReleaseAfterFirst(openfirst.OpenFirst):
    """Identical step 1 to OpenFirst, then releases ordering to plain LFstart2 from step 2 onward."""

    def order(self, solve: Any) -> Any:
        protected = super().order(solve)

        def choose(**kw: Any) -> Any:
            return protected(**kw) if self.step == 1 else solve(**kw)

        return choose


class ConfigurableTable(openfirst.Table):
    """OpenFirst Table allowing clean sensitivity overrides without touching locked `openfirst.py`."""

    def __init__(
        self,
        model: Any,
        tok: Any,
        question: str,
        prompt: list[int],
        n: int,
        *,
        heat: float = openfirst.HEAT,
        power: float = openfirst.POWER,
        check: bool = True,
        bare: float = openfirst.HEAT,
        force_kind: str | None = None,
        most: int = openfirst.MOST,
        shown: int = openfirst.SHOWN,
        open_k: int = openfirst.OPEN,
    ) -> None:
        from experiments.reach_dev.pool.m3plus.verdict import TAIL

        self.net, self.tok, self.dev, self.prompt, self.rows = Look.wrap(model), tok, model.device, list(prompt), 0
        self.q = question.replace(TAIL, "").strip().rstrip(".") + "."
        z = self.run([self.prompt + [opening.MASK] * n])[0, len(prompt)].float()
        z[opening.MASK] = -torch.inf
        p, o = z.softmax(-1).topk(min(512, z.numel()))
        keep = [
            (t, w)
            for t, w, before in zip(o.tolist(), p.tolist(), (p.cumsum(0) - p).tolist())
            if before < 0.95 and w > 0 and t not in opening.STOPS
        ][:most]
        self.tokens, self.p, self.answers, self.odds, self.kind = [t for t, _ in keep], [w for _, w in keep], [], None, "closed"
        if len(keep) < 2:
            self.tokens, self.kind = [], "decided"
            return

        if check:
            with patch.object(openfirst, "SHOWN", shown):
                first_k = min(open_k, len(self.tokens))
                self.answers = self.finish(self.tokens[:first_k])
                if force_kind == "open":
                    is_open = True
                elif force_kind == "closed":
                    is_open = False
                else:
                    is_open = 2 * sum(len(a) < shown for a in self.answers) < len(self.answers)
                if is_open:
                    self.tokens, self.p, self.kind, heat = self.tokens[:first_k], self.p[:first_k], "open", bare
                    self.answers = self.answers[:first_k]
                else:
                    if len(self.tokens) > first_k:
                        self.answers += self.finish(self.tokens[first_k:])
                    self.odds = self.judge([self.tok.decode(a).strip().rstrip(".") or "-" for a in self.answers])

        w = torch.tensor(self.p, dtype=torch.float64).log() / heat + power * torch.tensor(self.odds or [0.0] * len(self.p), dtype=torch.float64)
        self.w = w.softmax(0)


def _setup_llada2(path: str, multi_gpu: bool) -> SimpleNamespace:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.data_utils import load_protocol

    proto = load_protocol("configs/r6_protocol.yaml")
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    load_kw: dict[str, Any] = dict(torch_dtype=torch.bfloat16, trust_remote_code=True)
    if multi_gpu and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        max_mem: dict[Any, str] = {}
        for i in range(torch.cuda.device_count()):
            total_gib = int(torch.cuda.get_device_properties(i).total_memory / (1024**3))
            max_mem[i] = f"{max(4, total_gib - 2)}GiB"
        load_kw.update(device_map="auto", max_memory=max_mem)
    else:
        load_kw["device_map"] = {"": 0 if torch.cuda.is_available() else "cpu"}
    model = AutoModelForCausalLM.from_pretrained(path, **load_kw).eval()
    return SimpleNamespace(name="llada2_mini", model=model, tok=tok, proto=proto, mode=CHAT, seen={}, table=None)


def setup(name: str, path: str, multi_gpu: bool = False) -> SimpleNamespace:
    """Load one model with BF16 and lean RTX 3090 chunking."""
    if name == "llada2_mini":
        return _setup_llada2(path, multi_gpu=multi_gpu)
    kit = b200_arms.setup(name, path)
    _sync_sizes()
    return kit


def _make_top_p_official(kit: SimpleNamespace, item: dict[str, Any], seed: int, arm: str, data: str) -> dict[str, Any]:
    from src.data_utils import format_prompt, strip_generation_text

    n, steps = SIZE[data]
    arch = "dream" if kit.name.startswith("dream") else "llada"
    kw = dict(TOPP_OFFICIAL[arm])
    prompt_str = format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok)
    with contextlib.redirect_stdout(io.StringIO()):
        out = adapters.generate_official_baseline_batch(
            kit.model,
            kit.tok,
            [prompt_str] * 8,
            arch=arch,
            max_new_tokens=n,
            steps=steps,
            temperature=0.6,
            top_p=0.95,
            enforce_top_p=True,
            rank_temperature=0.6,
            exclude_mask_logit=True,
            mask_token_id=run.MASK,
            stop_token_ids=run.STOPS,
            seed=_det_seed(item, seed),
            **kw,
        )
    return dict(nfe=out["nfe"], texts=[strip_generation_text(x, item["dataset"]) for x in out["texts"]], ids=out["gen_ids"].tolist(), enforce_top_p=True)


def _run_openfirst_variant(
    kit: SimpleNamespace,
    item: dict[str, Any],
    seed: int,
    arm: str,
    data: str,
    table_obj: Any,
    cls: type = openfirst.OpenFirst,
) -> dict[str, Any]:
    n, steps = SIZE[data]
    less = math.ceil(table_obj.rows / 8)
    g = torch.Generator(device=kit.model.device).manual_seed(
        int.from_bytes(hashlib.sha256(f"{item['id']}|{seed}|codes".encode()).digest()[:7], "big")
    )
    s = cls(kit.seen, g, table_obj)
    with patch.object(policy, "lfstart2", lambda: s), patch.dict(run.SIZE, {data: (max(2, n - 2 * less), max(1, steps - less))}):
        row = run_open.plain(kit.model, kit.tok, kit.proto, kit.table, kit.seen, item, seed, "lfstart2", data, kit.mode)
    if table_obj.tokens and any(o[0] != min(o) or x[0] != l[0][1] for o, x, l in zip(row["order"], row["ids"], s.log)):
        raise RuntimeError("First token written does not match step-1 OpenFirst table draw")
    return dict(
        row,
        arm=arm,
        opening=s.log,
        look_rows=table_obj.rows,
        saved_rows=8 * less,
        kind=table_obj.kind,
        options=dict(
            tokens=table_obj.tokens,
            p=[round(x, 5) for x in table_obj.p],
            odds=[round(x, 3) for x in (table_obj.odds or [])],
            w=[round(float(x), 5) for x in table_obj.w] if table_obj.tokens else [],
            said=[kit.tok.decode(a) for a in table_obj.answers],
        ),
    )


def _sample_top_p(logits: torch.Tensor, temperature: float, top_p: float, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits.float() / max(float(temperature), 1e-6), dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum_before = sorted_p.cumsum(dim=-1) - sorted_p
    keep = cum_before < float(top_p)
    keep[..., 0] = True
    filtered_sorted = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
    filtered_sorted = filtered_sorted / filtered_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    filtered = torch.zeros_like(probs).scatter(-1, sorted_idx, filtered_sorted)
    drawn = torch.multinomial(filtered, num_samples=1, generator=generator).squeeze(-1)
    return drawn, filtered


def _yes_no_ids(tok: Any) -> tuple[list[int], list[int]]:
    def _enc(s: str) -> list[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    yes_ids = sorted({t[0] for w in ("Yes", " Yes", "yes", " yes") for t in [_enc(w)] if len(t) == 1})
    no_ids = sorted({t[0] for w in ("No", " No", "no", " no") for t in [_enc(w)] if len(t) == 1})
    return yes_ids, no_ids


@torch.no_grad()
def ar_openfirst(kit: SimpleNamespace, item: dict[str, Any], seed: int, data: str) -> dict[str, Any]:
    """Faithful autoregressive port of OpenFirst (Group C1) measuring real sequential NFE/latency."""
    from src.data_utils import format_prompt, strip_generation_text
    from experiments.reach_dev.pool.m3plus.verdict import TAIL

    model, tok = kit.model, kit.tok
    dev = next(model.parameters()).device
    max_new, _ = SIZE[data]
    prompt_str = format_prompt(item, kit.proto, mode=kit.mode, tokenizer=tok)
    prompt_ids = tok(prompt_str, add_special_tokens=kit.mode == PLAIN)["input_ids"]
    x_prompt = torch.tensor([prompt_ids], dtype=torch.long, device=dev)

    stops_raw = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    stop_set = {tok.eos_token_id}
    if isinstance(stops_raw, list):
        stop_set.update(stops_raw)
    elif stops_raw is not None:
        stop_set.add(int(stops_raw))
    stop_set.discard(None)
    stop_list = sorted(stop_set)

    # 1. Look: single prompt forward
    z0 = model(input_ids=x_prompt, use_cache=False).logits[0, -1].float()
    p0 = z0.softmax(-1)
    top_p_vals, top_idx = p0.topk(min(512, p0.numel()))
    keep = [
        (t, w)
        for t, w, before in zip(top_idx.tolist(), top_p_vals.tolist(), (top_p_vals.cumsum(0) - top_p_vals).tolist())
        if before < 0.95 and w > 0 and t not in stop_set
    ][: openfirst.MOST]
    tokens, ps = [t for t, _ in keep], [w for _, w in keep]
    kind = "closed"
    answers: list[list[int]] = []
    odds: list[float] | None = None
    look_rows = 1

    def _greedy_complete_batch(cands: list[int]) -> list[list[int]]:
        nonlocal look_rows
        out_ans: list[list[int]] = []
        for b in range(0, len(cands), 8):
            chunk = cands[b : b + 8]
            look_rows += len(chunk)
            inp = torch.tensor([prompt_ids + [t] for t in chunk], dtype=torch.long, device=dev)
            gen = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=openfirst.LENGTH - 1,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=stop_list if stop_list else None,
            )
            for row_t in gen[:, len(prompt_ids) :].tolist():
                cut = next((i for i, t in enumerate(row_t) if t in stop_set), openfirst.LENGTH)
                out_ans.append(row_t[: min(cut, openfirst.SHOWN)])
        return out_ans

    if len(keep) < 2:
        tokens, ps, kind = [], [], "decided"
        w_vec = None
    else:
        answers = _greedy_complete_batch(tokens[: openfirst.OPEN])
        if 2 * sum(len(a) < openfirst.SHOWN for a in answers) < len(answers):
            tokens, ps, kind = tokens[: openfirst.OPEN], ps[: openfirst.OPEN], "open"
            heat = openfirst.HEAT
        else:
            if len(tokens) > openfirst.OPEN:
                answers += _greedy_complete_batch(tokens[openfirst.OPEN :])
            heat = openfirst.HEAT
            yes_ids, no_ids = _yes_no_ids(tok)
            q_clean = (item.get("question") or item["query"]).replace(TAIL, "").strip().rstrip(".") + "."
            say = [tok.decode(a, skip_special_tokens=True).strip().rstrip(".") or "-" for a in answers]

            def _chat_ids(turns: list[tuple[str, str]]) -> list[int]:
                txt = tok.apply_chat_template([{"role": r, "content": c} for r, c in turns], tokenize=False, add_generation_prompt=True)
                return tok(txt, add_special_tokens=False)["input_ids"]

            def _lean(logits_1d: torch.Tensor) -> list[float]:
                f = logits_1d.float()
                if not yes_ids or not no_ids:
                    return [0.0] * (f.shape[0] if f.ndim == 2 else 1)
                val = f[..., yes_ids].logsumexp(-1) - f[..., no_ids].logsumexp(-1)
                return [val.item()] if val.ndim == 0 else val.tolist()

            cut = lambda v: max(-openfirst.CAP, min(openfirst.CAP, v))
            total = [0.0] * len(say)
            for turns in openfirst.ASK:
                rows_ids = [_chat_ids([(r, c.replace("{q}", q_clean).replace("{a}", a)) for r, c in turns]) for a in say]
                for i, r_ids in enumerate(rows_ids):
                    look_rows += 1
                    lg = model(input_ids=torch.tensor([r_ids], dtype=torch.long, device=dev), use_cache=False).logits[0, -1]
                    total[i] += cut(_lean(lg)[0])

            # Sequential LIST check (forward & reverse) using teacher-forced prefix to expose AR's sequential cost.
            names = list(dict.fromkeys(say))
            both: dict[str, float] = {}
            for part in (names, names[::-1]):
                base_ids = _chat_ids([("user", openfirst.LIST.replace("{q}", q_clean).replace("{a}", "\n".join(f"{k + 1}. {t}" for k, t in enumerate(part))))])
                cur = list(base_ids)
                for k, label in enumerate(part):
                    cur += tok(("\n" if k else "") + f"{k + 1}.", add_special_tokens=False)["input_ids"]
                    look_rows += 1
                    lg = model(input_ids=torch.tensor([cur], dtype=torch.long, device=dev), use_cache=False).logits[0, -1]
                    v = _lean(lg)[0]
                    both[label] = both.get(label, 0.0) + v / 2.0
                    ans_tok = (yes_ids[0] if v >= 0 else no_ids[0]) if (yes_ids and no_ids) else int(lg.argmax().item())
                    cur.append(ans_tok)
            odds = [(v + cut(both[t])) / 3.0 for v, t in zip(total, say)]

        w_t = torch.tensor(ps, dtype=torch.float64).log() / heat + openfirst.POWER * torch.tensor(odds or [0.0] * len(ps), dtype=torch.float64)
        w_vec = w_t.softmax(0)

    # 2. Sample 8 independent drafts preserving EOS draw from usual AR law (T=0.6, top_p=0.95)
    g = torch.Generator(device=dev).manual_seed(_det_seed(item, seed))
    torch.manual_seed(_det_seed(item, seed))
    ref_first, _ = _sample_top_p(z0.unsqueeze(0).expand(8, -1), temperature=0.6, top_p=0.95, generator=g)
    if w_vec is not None:
        u = torch.rand(8, generator=g, device=dev, dtype=torch.float64)
        cand_t = torch.tensor(tokens, dtype=torch.long, device=dev)
        pick_i = torch.searchsorted(w_vec.to(dev).cumsum(0), u, right=True).clamp_max(len(tokens) - 1)
        is_stop = torch.isin(ref_first, torch.tensor(stop_list, dtype=torch.long, device=dev)) if stop_list else torch.zeros_like(ref_first, dtype=torch.bool)
        first_toks = torch.where(is_stop, ref_first, cand_t[pick_i])
    else:
        first_toks = ref_first

    drafts_ids: list[list[int]] = []
    alive_idx = [i for i, t in enumerate(first_toks.tolist()) if t not in stop_set]
    results_map: dict[int, list[int]] = {i: [int(first_toks[i].item())] for i in range(8)}
    if alive_idx and max_new > 1:
        inp = torch.tensor([prompt_ids + [int(first_toks[i].item())] for i in alive_idx], dtype=torch.long, device=dev)
        gen = model.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=max_new - 1,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=0,
            repetition_penalty=1.0,
            pad_token_id=tok.pad_token_id,
            eos_token_id=stop_list if stop_list else None,
        )
        for pos, i in enumerate(alive_idx):
            seq = gen[pos, len(prompt_ids) :].tolist()
            cut = next((k for k, t in enumerate(seq) if t in stop_set), len(seq))
            results_map[i] = seq[:cut]

    for i in range(8):
        drafts_ids.append(results_map[i])
    texts = [strip_generation_text(tok.decode(r, skip_special_tokens=True), item["dataset"]) for r in drafts_ids]
    return dict(
        texts=texts,
        ids=drafts_ids,
        look_rows=look_rows,
        saved_rows=0,
        kind=kind,
        options=dict(
            tokens=tokens,
            p=[round(x, 5) for x in ps],
            odds=[round(x, 3) for x in (odds or [])],
            w=[round(float(x), 5) for x in w_vec] if w_vec is not None else [],
            said=[tok.decode(a, skip_special_tokens=True) for a in answers],
        ),
    )


def _llada2_attn_and_pos(prompt_len: int, total_gen: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    tot = prompt_len + total_gen
    blk = torch.arange(tot, device=device) // LLADA2_BLOCK
    allowed = (blk[:, None] >= blk[None, :]).unsqueeze(0).unsqueeze(0)
    attn = allowed.to(dtype).log()
    pos = torch.arange(tot, device=device).unsqueeze(0)
    return attn, pos


@torch.no_grad()
def _llada2_forward(model: Any, seqs: list[list[int]]) -> torch.Tensor:
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    x = torch.tensor(seqs, dtype=torch.long, device=dev)
    bsz, tot = x.shape
    blk = torch.arange(tot, device=dev) // LLADA2_BLOCK
    allowed = (blk[:, None] >= blk[None, :]).unsqueeze(0).unsqueeze(0).expand(bsz, 1, tot, tot)
    attn = allowed.to(dtype).log()
    pos = torch.arange(tot, device=dev).unsqueeze(0).expand(bsz, tot)
    return model(input_ids=x, attention_mask=attn, position_ids=pos, use_cache=False).logits


@torch.no_grad()
def llada2_openfirst(kit: SimpleNamespace, item: dict[str, Any], seed: int, data: str) -> dict[str, Any]:
    """Tier-3 Block-Diffusion OpenFirst on LLaDA2.0-mini (b=32, first block table + left-to-right lead 16)."""
    from src.data_utils import format_prompt, strip_generation_text
    from experiments.reach_dev.pool.m3plus.verdict import TAIL

    model, tok = kit.model, kit.tok
    dev = next(model.parameters()).device
    max_new, steps = SIZE[data]
    prompt_str = format_prompt(item, kit.proto, mode=kit.mode, tokenizer=tok)
    prompt_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    pad = (-len(prompt_ids)) % LLADA2_BLOCK
    padded_prompt = [tok.pad_token_id] * pad + prompt_ids
    plen = len(padded_prompt)

    # 1. Look at block 1 empty canvas
    z0 = _llada2_forward(model, [padded_prompt + [LLADA2_MASK] * LLADA2_BLOCK])[0, plen].float()
    z0[LLADA2_MASK] = -torch.inf
    p0_vals, p0_idx = z0.softmax(-1).topk(min(512, z0.numel()))
    keep = [
        (t, w)
        for t, w, before in zip(p0_idx.tolist(), p0_vals.tolist(), (p0_vals.cumsum(0) - p0_vals).tolist())
        if before < 0.95 and w > 0 and t != LLADA2_STOP
    ][: openfirst.MOST]
    tokens, ps = [t for t, _ in keep], [w for _, w in keep]
    kind, answers, odds, look_rows = "closed", [], None, 1

    def _finish_b1(cands: list[int]) -> list[list[int]]:
        nonlocal look_rows
        rows = [[t] + [LLADA2_MASK] * (openfirst.LENGTH - 1) for t in cands]
        for j in (1, 2):
            for b in range(0, len(rows), 4):
                chunk = rows[b : b + 4]
                look_rows += len(chunk)
                lg = _llada2_forward(model, [padded_prompt + r + [LLADA2_MASK] * (LLADA2_BLOCK - openfirst.LENGTH) for r in chunk])[:, plen : plen + openfirst.LENGTH].float()
                lg[..., LLADA2_MASK] = -torch.inf
                for r, best in zip(chunk, lg.argmax(-1).tolist()):
                    if j == 2:
                        r[:] = [v if t == LLADA2_MASK else t for t, v in zip(r, best)]
                    elif r[0] != LLADA2_STOP:
                        r[1] = best[1]
        return [r[: next((i for i, t in enumerate(r) if t == LLADA2_STOP), openfirst.LENGTH)][: openfirst.SHOWN] for r in rows]

    if len(keep) < 2:
        tokens, ps, kind, w_vec = [], [], "decided", None
    else:
        answers = _finish_b1(tokens[: openfirst.OPEN])
        if 2 * sum(len(a) < openfirst.SHOWN for a in answers) < len(answers):
            tokens, ps, kind = tokens[: openfirst.OPEN], ps[: openfirst.OPEN], "open"
        else:
            if len(tokens) > openfirst.OPEN:
                answers += _finish_b1(tokens[openfirst.OPEN :])
            yes_ids, no_ids = _yes_no_ids(tok)
            q_clean = (item.get("question") or item["query"]).replace(TAIL, "").strip().rstrip(".") + "."
            say = [tok.decode(a, skip_special_tokens=True).strip().rstrip(".") or "-" for a in answers]
            enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
            chat = lambda turns: enc(tok.apply_chat_template([{"role": r, "content": c} for r, c in turns], tokenize=False, add_generation_prompt=True))
            lean = lambda z: (z[..., yes_ids].float().logsumexp(-1) - z[..., no_ids].float().logsumexp(-1)).tolist()
            cut = lambda v: max(-openfirst.CAP, min(openfirst.CAP, v))
            total = [0.0] * len(say)
            for turns in openfirst.ASK:
                for i, a in enumerate(say):
                    r_ids = chat([(r, c.replace("{q}", q_clean).replace("{a}", a)) for r, c in turns]) + [LLADA2_MASK, LLADA2_STOP]
                    look_rows += 1
                    total[i] += cut(lean(_llada2_forward(model, [r_ids])[0, -2]))
            names = list(dict.fromkeys(say))
            both: dict[str, float] = {}
            for part in (names, names[::-1]):
                row_ids = chat([("user", openfirst.LIST.replace("{q}", q_clean).replace("{a}", "\n".join(f"{k + 1}. {t}" for k, t in enumerate(part))))])
                at: list[int] = []
                for k in range(len(part)):
                    row_ids += enc(("\n" if k else "") + f"{k + 1}.")
                    at.append(len(row_ids))
                    row_ids += [LLADA2_MASK]
                look_rows += 1
                lg = _llada2_forward(model, [row_ids + [LLADA2_STOP]])[0, at]
                for t, v in zip(part, lean(lg)):
                    both[t] = both.get(t, 0.0) + v / 2.0
            odds = [(v + cut(both[t])) / 3.0 for v, t in zip(total, say)]
        w_t = torch.tensor(ps, dtype=torch.float64).log() / openfirst.HEAT + openfirst.POWER * torch.tensor(odds or [0.0] * len(ps), dtype=torch.float64)
        w_vec = w_t.softmax(0)

    # 2. Block-diffusion decode (8 drafts) with OpenFirst step-1 override & lead=16 in block 1
    bsz = 8
    n_blocks = max_new // LLADA2_BLOCK
    steps_per_block = steps // n_blocks
    per_step, extra = divmod(LLADA2_BLOCK, steps_per_block)
    x = torch.tensor([padded_prompt + [LLADA2_MASK] * max_new] * bsz, dtype=torch.long, device=dev)
    g = torch.Generator(device=dev).manual_seed(_det_seed(item, seed))

    global_step = 0
    for offset in range(0, max_new, LLADA2_BLOCK):
        start, end = plen + offset, plen + offset + LLADA2_BLOCK
        for step in range(steps_per_block):
            global_step += 1
            block = x[:, start:end]
            masked = block == LLADA2_MASK
            if not masked.any():
                break
            lg = _llada2_forward(model, x[:, :end].tolist())[:, start:end].float()
            lg[..., LLADA2_MASK] = -torch.inf
            drawn, probs = _sample_top_p(lg.reshape(-1, lg.shape[-1]), temperature=0.6, top_p=0.95, generator=g)
            x0 = drawn.view(bsz, LLADA2_BLOCK)
            max_p = probs.max(dim=-1).values.view(bsz, LLADA2_BLOCK)
            if offset == 0 and step == 0 and w_vec is not None:
                u = torch.rand(bsz, generator=g, device=dev, dtype=torch.float64)
                cand_t = torch.tensor(tokens, dtype=torch.long, device=dev)
                pick_i = torch.searchsorted(w_vec.to(dev).cumsum(0), u, right=True).clamp_max(len(tokens) - 1)
                is_stop = x0[:, 0] == LLADA2_STOP
                x0[:, 0] = torch.where(is_stop, x0[:, 0], cand_t[pick_i])

            k = per_step + int(step < extra)
            scores = max_p.masked_fill(~masked, -torch.inf)
            if offset == 0:
                for b in range(bsz):
                    free = [i for i, m in enumerate(masked[b].tolist()) if m]
                    if free and free[0] < 16 and not any(t == LLADA2_STOP for t in block[b, : free[0]].tolist()):
                        scores[b, free[0]] += 100.0
                        for j in free[1:]:
                            if j < 16:
                                scores[b, j] -= 50.0
            sel = scores.topk(min(k, int(masked.sum(1).max().item())), dim=-1).indices
            for b in range(bsz):
                row_sel = [idx for idx in sel[b].tolist() if masked[b, idx]]
                for idx in row_sel:
                    block[b, idx] = x0[b, idx]

    gen_ids = x[:, plen:].cpu().tolist()
    texts = []
    for row_ids in gen_ids:
        cut = next((i for i, t in enumerate(row_ids) if t == LLADA2_STOP), len(row_ids))
        texts.append(strip_generation_text(tok.decode(row_ids[:cut], skip_special_tokens=True), item["dataset"]))
    return dict(
        texts=texts,
        ids=gen_ids,
        look_rows=look_rows,
        saved_rows=0,
        kind=kind,
        options=dict(
            tokens=tokens,
            p=[round(x, 5) for x in ps],
            odds=[round(x, 3) for x in (odds or [])],
            w=[round(float(x), 5) for x in w_vec] if w_vec is not None else [],
            said=[tok.decode(a, skip_special_tokens=True) for a in answers],
        ),
    )


def _llada2_block_baseline(kit: SimpleNamespace, item: dict[str, Any], seed: int, arm: str, data: str) -> dict[str, Any]:
    from src.block_order_sampler import generate_block_order_batch
    from src.data_utils import format_prompt, strip_generation_text

    n, steps = SIZE[data]
    prompt_str = format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok)
    alg_temp = 0.20 if arm == "llada2_ord20" else 0.0
    out = generate_block_order_batch(
        kit.model,
        kit.tok,
        [prompt_str] * 8,
        arch="llada2",
        max_new_tokens=n,
        steps=steps,
        block_length=LLADA2_BLOCK,
        temperature=0.6,
        top_p=0.95,
        alg_temp=alg_temp,
        seed=_det_seed(item, seed),
        mask_token_id=LLADA2_MASK,
        stop_token_ids=(LLADA2_STOP,),
        alg="maskgit_plus",
    )
    return dict(
        nfe=out["nfe"],
        texts=[strip_generation_text(t, item["dataset"]) for t in out["texts"]],
        ids=out["gen_ids"].tolist(),
    )


def generate(kit: SimpleNamespace, item: dict[str, Any], seed: int, arm: str, data: str) -> dict[str, Any]:
    """Generate 8 drafts for one `(model, data, arm, seed, item)` cell with full cost accounting."""
    from src.metrics.knowledge import match_coverageqa_group
    from src.data_utils import format_prompt

    cost = dict(calls=0, sequences=0, tokens=0)

    def tally(_m: Any, args: tuple[Any, ...], kw: dict[str, Any]) -> None:
        x = args[0] if args else kw.get("input_ids")
        if isinstance(x, torch.Tensor):
            cost["calls"] += 1
            cost["sequences"] += int(x.shape[0])
            cost["tokens"] += int(x.numel())

    with contextlib.ExitStack() as ctx:
        ctx.callback(kit.model.register_forward_pre_hook(tally, with_kwargs=True).remove)
        if arm in ("opendet",) or arm.startswith("when"):
            ctx.enter_context(_patch_keep_full_probs())
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.monotonic()

        if arm in TOPP_OFFICIAL:
            row = _make_top_p_official(kit, item, seed, arm, data)
        elif arm == "prior16":
            n, _ = SIZE[data]
            prompt_ids = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=kit.mode == PLAIN)["input_ids"]
            with torch.inference_mode():
                tbl = openfirst.Table(kit.model, kit.tok, item.get("question") or item["query"], prompt_ids, n, heat=1.0, power=0.0, bare=1.0, check=True)
            row = _run_openfirst_variant(kit, item, seed, arm, data, tbl, cls=openfirst.OpenFirst)
        elif arm == "release1":
            n, _ = SIZE[data]
            prompt_ids = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=kit.mode == PLAIN)["input_ids"]
            with torch.inference_mode():
                tbl = openfirst.Table(kit.model, kit.tok, item.get("question") or item["query"], prompt_ids, n)
            row = _run_openfirst_variant(kit, item, seed, arm, data, tbl, cls=ReleaseAfterFirst)
        elif arm in SENSITIVITY_ARMS:
            n, _ = SIZE[data]
            prompt_ids = kit.tok(format_prompt(item, kit.proto, mode=kit.mode, tokenizer=kit.tok), add_special_tokens=kit.mode == PLAIN)["input_ids"]
            with torch.inference_mode():
                tbl = ConfigurableTable(kit.model, kit.tok, item.get("question") or item["query"], prompt_ids, n, **SENSITIVITY_ARMS[arm])
            row = _run_openfirst_variant(kit, item, seed, arm, data, tbl, cls=openfirst.OpenFirst)
        elif arm == "ar_openfirst":
            row = ar_openfirst(kit, item, seed, data)
        elif arm == "llada2_openfirst":
            row = llada2_openfirst(kit, item, seed, data)
        elif arm in ("llada2_det", "llada2_ord20"):
            row = _llada2_block_baseline(kit, item, seed, arm, data)
        else:
            row = b200_arms.generate(kit, item, seed, arm, data)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = time.monotonic() - start

    if len(row["texts"]) != 8:
        raise RuntimeError(f"Expected 8 drafts, got {len(row['texts'])} for {kit.name}/{data}/{arm}")

    row = dict(
        row,
        id=item["id"],
        seed=seed,
        arm=arm,
        data=data,
        model=kit.name,
        prompt_mode=kit.mode,
        split=item.get("split", data),
        seconds=round(seconds, 3),
        cost=cost,
    )
    if "answers" in item:
        row.update(
            gold_count=len(item["answers"]),
            groups=[match_coverageqa_group(x, item["answers"], item.get("category")) if x else None for x in row["texts"]],
        )
    return row
