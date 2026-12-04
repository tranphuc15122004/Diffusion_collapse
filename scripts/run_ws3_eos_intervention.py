"""WS-3 (Upgraded BF16+FP32): Bidirectional 3-Branch Same-Position Causal EOS Intervention."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import format_prompt, load_frozen_dataset, load_protocol, resolve_model_spec, strip_generation_text
from src.llada_sampler import _top_p_logits, get_num_transfer_tokens
from src.metrics.h1_h2 import per_sample_fourgram_repeat
from src.metrics.knowledge import (
    classify_open_outcome_symmetric,
    is_short_output,
    match_coverageqa_group,
    punctuation_cutoff_flag,
)
from src.metrics.stats import bootstrap_ci
from src.model_loader import load_model_and_tokenizer, unload_model

DEFAULT_WS3_IDS = ("infchat_032", "infchat_035", "infchat_001", "infchat_017", "infchat_031")
DIST_BINS = (("1-4", 1, 4), ("5-16", 5, 16), ("17-64", 17, 64), (">64", 65, 10000))


def _forward_gen_logits(model: Any, x: torch.Tensor, arch: str, prompt_len: int) -> torch.Tensor:
    if arch == "dream":
        out_m = model(x, attention_mask="full", tok_idx=None)
        logits = out_m.logits
        shifted = torch.cat([logits[:, :1], logits[:, :-1]], dim=1).float()
        return shifted[:, prompt_len:, :]
    out_m = model(x, attention_mask=None, use_cache=False)
    return out_m.logits[:, prompt_len:, :].float()


def _select_lexical_non_eos_token(
    gen_logits_row: torch.Tensor,
    tokenizer: Any,
    excluded_ids: set[int],
    top_search: int = 64,
) -> tuple[int, str]:
    """Choose highest-logit non-EOS token containing at least one alphanumeric character."""
    logits = gen_logits_row.clone()
    for tid in excluded_ids:
        if 0 <= tid < logits.shape[-1]:
            logits[tid] = -1e9
    top_vals, top_idxs = torch.topk(logits, k=min(top_search, logits.shape[-1]))
    fallback_id = int(top_idxs[0].item())
    for tid_t in top_idxs:
        tid = int(tid_t.item())
        s = tokenizer.decode([tid])
        if any(ch.isalnum() for ch in s):
            return tid, s
    return fallback_id, tokenizer.decode([fallback_id])


def _sample_one_step(
    gen_logits_f: torch.Tensor,
    gen_mask: torch.Tensor,
    n_transfer: int,
    temperature: float,
    top_p: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scaled = gen_logits_f / temperature if temperature > 0.0 else gen_logits_f
    if temperature > 0.0 and top_p < 1.0:
        scaled = _top_p_logits(scaled, top_p)
    sample_probs = F.softmax(scaled, dim=-1)
    x0 = torch.distributions.Categorical(probs=sample_probs).sample() if temperature > 0.0 else torch.argmax(sample_probs, dim=-1)
    raw_probs = F.softmax(gen_logits_f, dim=-1)
    neg_ent = torch.special.xlogy(sample_probs, sample_probs).sum(dim=-1)
    masked_scores = neg_ent.masked_fill(~gen_mask, float("-inf"))
    k_tok = min(n_transfer, int(gen_mask.sum().item()))
    sel = torch.topk(masked_scores, k=k_tok, dim=-1).indices if k_tok > 0 else torch.empty((1, 0), dtype=torch.long, device=gen_logits_f.device)
    return raw_probs, sample_probs, x0, sel


@torch.no_grad()
def _continue_entropy_policy(
    model: Any,
    arch: str,
    x_init: torch.Tensor,
    prompt_len: int,
    start_step: int,
    total_steps: int,
    timesteps: torch.Tensor | None,
    llada_transfers: torch.Tensor | None,
    mask_token_id: int,
    stop_ids: tuple[int, ...],
    tokenizer: Any,
    temperature: float,
    top_p: float,
    seed: int,
    dataset: str = "infinity_chat100",
    item_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    x = x_init.clone()
    for i in range(start_step, total_steps):
        gen_mask = x[:, prompt_len:] == mask_token_id
        n_rem = int(gen_mask.sum().item())
        if n_rem == 0:
            break
        gen_logits = _forward_gen_logits(model, x, arch=arch, prompt_len=prompt_len)
        if arch == "dream":
            assert timesteps is not None
            t = timesteps[i]
            s = timesteps[i + 1]
            n_transfer = int(n_rem * (1.0 - float((s / t).item()))) if i < total_steps - 1 else n_rem
        else:
            assert llada_transfers is not None
            n_transfer = int(llada_transfers[0, i].item())
        if n_transfer <= 0:
            continue
        _, _, x0, sel = _sample_one_step(gen_logits, gen_mask, n_transfer, temperature, top_p)
        if sel.shape[1] > 0:
            x[0, prompt_len + sel[0]] = x0[0, sel[0]]

    gen_ids = x[0, prompt_len:].detach().cpu().tolist()
    act_len = len(gen_ids)
    stop_set = set(stop_ids)
    for idx, tid in enumerate(gen_ids):
        if tid in stop_set:
            act_len = idx
            break
    raw_txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
    clean_txt = strip_generation_text(raw_txt, dataset)
    sym_out = classify_open_outcome_symmetric(clean_txt)
    pflag = punctuation_cutoff_flag(clean_txt)
    out = {
        "act_len": int(act_len),
        "short_actlen_lt16": bool(act_len < 16),
        "short_lt12w": bool(is_short_output(clean_txt, min_words=12)),
        "sym_substantive": bool(sym_out == "substantive"),
        "sym_outcome": sym_out,
        "punct_cutoff_prose": bool(pflag["flagged"] and pflag["format"] == "prose"),
        "rep4": float(per_sample_fourgram_repeat(clean_txt, n=4)),
        "preview": clean_txt[:140],
        "clean_text": clean_txt,
    }
    if dataset == "coverageqa" and item_meta is not None:
        g_idx = match_coverageqa_group(
            clean_txt,
            item_meta["answers"],
            category=item_meta.get("category"),
        )
        out["covqa_hit"] = bool(g_idx is not None)
        out["covqa_group"] = int(g_idx) if g_idx is not None else None
        out["covqa_empty"] = bool(len(clean_txt.strip()) == 0)
    return out


def _agg_direction_bins(
    per_prompt_bins: dict[str, list[float]],
    n_boot: int = 2000,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for bname, _, _ in DIST_BINS:
        vals = [v for v in per_prompt_bins[bname] if np.isfinite(v)]
        if vals:
            ci = bootstrap_ci(vals, n_boot=n_boot, seed=42)
            out[bname] = {
                "n_prompts": len(vals),
                "mean": float(ci["mean"]),
                "ci_low": float(ci["ci_low"]),
                "ci_high": float(ci["ci_high"]),
            }
        else:
            out[bname] = {"n_prompts": 0, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    return out


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="WS-3 bidirectional 3-branch causal EOS intervention.")
    parser.add_argument("--arch", choices=["dream", "llada"], default="dream")
    parser.add_argument("--dataset", choices=["infinity_chat100", "coverageqa"], default="infinity_chat100")
    parser.add_argument("--precision", choices=["nf4", "bf16"], default="bf16")
    parser.add_argument("--split", choices=["legacy5", "val_unseen"], default="val_unseen")
    parser.add_argument("--max-prompts", type=int, default=15)
    parser.add_argument("--max-fork-step", type=int, default=40)
    parser.add_argument("--k-cont", type=int, default=4)
    parser.add_argument("--scan-incidence", action="store_true", help="Also scan all 40 val_unseen prompts (seed=42) for early-EOS incidence")
    parser.add_argument("--out-dir", default="results/phase_a5_ws5/ws3_bf16")
    args = parser.parse_args()

    proto = load_protocol("configs/r6_protocol.yaml")
    spec_key = "dream_instruct" if args.arch == "dream" else "llada_instruct"
    model_id = proto["models"][spec_key]["id"]
    spec = resolve_model_spec(model_id, proto)
    stop_ids = tuple(int(x) for x in spec["stop_token_ids"])
    stop_set = set(stop_ids)
    temperature = float(proto["decoding"]["temperature"])
    top_p = float(proto["decoding"]["top_p"])
    eps = float(proto["decoding"]["eps"])
    max_new = int(proto["datasets"][args.dataset]["max_new_tokens"])
    steps = max_new
    eff_max_fork_step = min(int(args.max_fork_step), max(1, steps - 1))
    prompt_mode = "chat_template" if args.dataset == "infinity_chat100" else "unified_fewshot"

    ds_map = {r["id"]: r for r in load_frozen_dataset(args.dataset)}
    if args.split == "legacy5" and args.dataset == "infinity_chat100":
        qids = list(DEFAULT_WS3_IDS)
    else:
        manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
        qids = sorted(manifest["splits"][args.dataset]["val_unseen"])[: args.max_prompts]
    items = [ds_map[qid] for qid in qids]

    model, tok = load_model_and_tokenizer(model_id, proto, is_diffusion=True, precision=args.precision)
    mask_id = int(getattr(model.config, "mask_token_id", spec["mask_token_id"]))
    timesteps = torch.linspace(1.0, eps, steps + 1, device=model.device) if args.arch == "dream" else None

    per_prompt_records: list[dict[str, Any]] = []
    prompt_prefix_ab: list[float] = []
    prompt_prefix_ac: list[float] = []
    prompt_suffix_ab: list[float] = []
    prompt_suffix_ac: list[float] = []
    prefix_bins_ab: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
    prefix_bins_ac: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
    suffix_bins_ab: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
    suffix_bins_ac: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
    cont_a_all: list[dict[str, Any]] = []
    cont_c_all: list[dict[str, Any]] = []

    try:
        for item in items:
            qid = item["id"]
            prompt = format_prompt(item, proto, mode=prompt_mode, tokenizer=tok)
            enc = tok([prompt], return_tensors="pt", padding=False)
            input_ids = enc["input_ids"].to(model.device)
            prompt_len = input_ids.shape[1]

            # Pre-registered deterministic state selection: seed=42 first (43/44 fallback only if needed)
            found: dict[str, Any] | None = None
            llada_transfers = (
                get_num_transfer_tokens(torch.ones((1, max_new), dtype=torch.bool, device=model.device), steps)
                if args.arch == "llada"
                else None
            )
            for seed in (42, 43, 44):
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                x = F.pad(input_ids, (0, max_new), value=mask_id)
                for i in range(eff_max_fork_step):
                    gen_mask = x[:, prompt_len:] == mask_id
                    n_rem = int(gen_mask.sum().item())
                    if n_rem == 0:
                        break
                    gen_logits = _forward_gen_logits(model, x, arch=args.arch, prompt_len=prompt_len)
                    if args.arch == "dream":
                        assert timesteps is not None
                        n_transfer = int(n_rem * (1.0 - float((timesteps[i + 1] / timesteps[i]).item()))) if i < steps - 1 else n_rem
                    else:
                        assert llada_transfers is not None
                        n_transfer = int(llada_transfers[0, i].item())
                    if n_transfer <= 0:
                        continue
                    raw_probs, _, x0, sel = _sample_one_step(gen_logits, gen_mask, n_transfer, temperature, top_p)
                    if sel.shape[1] == 0:
                        continue
                    i_star = int(sel[0, 0].item())
                    top1_tok = int(torch.argmax(gen_logits[0, i_star]).item())
                    samp_tok = int(x0[0, i_star].item())
                    if i_star > 0 and (top1_tok in stop_set or samp_tok in stop_set):
                        eos_scores = {sid: float(raw_probs[0, i_star, sid].item()) for sid in stop_ids}
                        top_eos_id = max(eos_scores, key=eos_scores.get)
                        excluded = stop_set | {mask_id}
                        top_content_id, content_str = _select_lexical_non_eos_token(gen_logits[0, i_star], tok, excluded)
                        found = {
                            "seed": seed,
                            "step_idx": i,
                            "i_star": i_star,
                            "eos_id": top_eos_id,
                            "content_id": top_content_id,
                            "content_tok_str": content_str,
                            "x_t": x.clone(),
                            "gen_mask": gen_mask[0].clone(),
                        }
                        break
                    x[0, prompt_len + sel[0]] = x0[0, sel[0]]
                if found is not None:
                    break

            if found is None:
                print(f"[ws3-{args.arch}] No EOS fork <= step {args.max_fork_step} for {qid}")
                per_prompt_records.append({"id": qid, "fork_found": False})
                continue

            i_star = found["i_star"]
            step_idx = found["step_idx"]
            x_b = found["x_t"].clone()
            x_a = found["x_t"].clone()
            x_a[0, prompt_len + i_star] = found["eos_id"]
            x_c = found["x_t"].clone()
            x_c[0, prompt_len + i_star] = found["content_id"]

            batch_x = torch.cat([x_a, x_b, x_c], dim=0)
            b_logits = _forward_gen_logits(model, batch_x, arch=args.arch, prompt_len=prompt_len)
            b_probs = F.softmax(b_logits, dim=-1)
            p_eos_all = sum(b_probs[:, :, sid] for sid in stop_ids if sid < b_probs.shape[-1])

            gmask = found["gen_mask"]
            pref_pos = [j for j in range(i_star) if bool(gmask[j].item())]
            suff_pos = [j for j in range(i_star + 1, max_new) if bool(gmask[j].item())]

            p_ab, p_ac, s_ab, s_ac = [], [], [], []
            pb_ab_local: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
            pb_ac_local: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
            sb_ab_local: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}
            sb_ac_local: dict[str, list[float]] = {b[0]: [] for b in DIST_BINS}

            for j in pref_pos:
                dab = float((p_eos_all[0, j] - p_eos_all[1, j]).item())
                dac = float((p_eos_all[0, j] - p_eos_all[2, j]).item())
                p_ab.append(dab)
                p_ac.append(dac)
                dist = i_star - j
                for bname, lo, hi in DIST_BINS:
                    if lo <= dist <= hi:
                        pb_ab_local[bname].append(dab)
                        pb_ac_local[bname].append(dac)
                        break

            for j in suff_pos:
                dab = float((p_eos_all[0, j] - p_eos_all[1, j]).item())
                dac = float((p_eos_all[0, j] - p_eos_all[2, j]).item())
                s_ab.append(dab)
                s_ac.append(dac)
                dist = j - i_star
                for bname, lo, hi in DIST_BINS:
                    if lo <= dist <= hi:
                        sb_ab_local[bname].append(dab)
                        sb_ac_local[bname].append(dac)
                        break

            if p_ab:
                prompt_prefix_ab.append(float(np.mean(p_ab)))
                prompt_prefix_ac.append(float(np.mean(p_ac)))
            if s_ab:
                prompt_suffix_ab.append(float(np.mean(s_ab)))
                prompt_suffix_ac.append(float(np.mean(s_ac)))
            for bname, _, _ in DIST_BINS:
                if pb_ab_local[bname]:
                    prefix_bins_ab[bname].append(float(np.mean(pb_ab_local[bname])))
                    prefix_bins_ac[bname].append(float(np.mean(pb_ac_local[bname])))
                if sb_ab_local[bname]:
                    suffix_bins_ab[bname].append(float(np.mean(sb_ab_local[bname])))
                    suffix_bins_ac[bname].append(float(np.mean(sb_ac_local[bname])))

            res_a_k = [
                _continue_entropy_policy(
                    model, args.arch, x_a, prompt_len, step_idx + 1, steps, timesteps, llada_transfers,
                    mask_id, stop_ids, tok, temperature, top_p, seed=1000 + ks,
                    dataset=args.dataset, item_meta=item,
                )
                for ks in range(args.k_cont)
            ]
            res_c_k = [
                _continue_entropy_policy(
                    model, args.arch, x_c, prompt_len, step_idx + 1, steps, timesteps, llada_transfers,
                    mask_id, stop_ids, tok, temperature, top_p, seed=1000 + ks,
                    dataset=args.dataset, item_meta=item,
                )
                for ks in range(args.k_cont)
            ]
            cont_a_all.extend(res_a_k)
            cont_c_all.extend(res_c_k)

            rec = {
                "id": qid,
                "fork_found": True,
                "discovery_seed": found["seed"],
                "fork_step_1idx": step_idx + 1,
                "i_star": i_star,
                "content_token": found["content_tok_str"],
                "n_prefix_masked": len(pref_pos),
                "n_suffix_masked": len(suff_pos),
                "prefix_A_minus_B": float(np.mean(p_ab)) if p_ab else float("nan"),
                "prefix_A_minus_C": float(np.mean(p_ac)) if p_ac else float("nan"),
                "suffix_A_minus_B": float(np.mean(s_ab)) if s_ab else float("nan"),
                "suffix_A_minus_C": float(np.mean(s_ac)) if s_ac else float("nan"),
                "cont_A_commit_eos": {
                    "mean_act_len": float(np.mean([r["act_len"] for r in res_a_k])),
                    "short_lt12w": float(np.mean([r["short_lt12w"] for r in res_a_k])),
                    "sym_substantive": float(np.mean([r["sym_substantive"] for r in res_a_k])),
                    "punct_cutoff_prose": float(np.mean([r["punct_cutoff_prose"] for r in res_a_k])),
                    "mean_rep4": float(np.mean([r["rep4"] for r in res_a_k])),
                    "samples": res_a_k,
                },
                "cont_C_commit_content": {
                    "mean_act_len": float(np.mean([r["act_len"] for r in res_c_k])),
                    "short_lt12w": float(np.mean([r["short_lt12w"] for r in res_c_k])),
                    "sym_substantive": float(np.mean([r["sym_substantive"] for r in res_c_k])),
                    "punct_cutoff_prose": float(np.mean([r["punct_cutoff_prose"] for r in res_c_k])),
                    "mean_rep4": float(np.mean([r["rep4"] for r in res_c_k])),
                    "samples": res_c_k,
                },
            }
            per_prompt_records.append(rec)
            print(
                f"[ws3-{args.arch}-{args.dataset}] {qid} step={step_idx+1} i*={i_star} tok={found['content_tok_str']!r} | "
                f"pref(A-C)={rec['prefix_A_minus_C']:+.4f} suff(A-C)={rec['suffix_A_minus_C']:+.4f} | "
                f"ActLen {rec['cont_A_commit_eos']['mean_act_len']:.1f}->{rec['cont_C_commit_content']['mean_act_len']:.1f}"
            )

        incidence_report: dict[str, Any] = {}
        if args.scan_incidence:
            manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
            for ds_inc in ("infinity_chat100", "coverageqa"):
                inc_map = {r["id"]: r for r in load_frozen_dataset(ds_inc)}
                inc_qids = sorted(manifest["splits"][ds_inc]["val_unseen"])
                inc_max_new = int(proto["datasets"][ds_inc]["max_new_tokens"])
                inc_steps = inc_max_new
                inc_max_fork = min(int(args.max_fork_step), max(1, inc_steps - 1))
                inc_pmode = "chat_template" if ds_inc == "infinity_chat100" else "unified_fewshot"
                inc_ts = torch.linspace(1.0, eps, inc_steps + 1, device=model.device) if args.arch == "dream" else None
                inc_lt = (
                    get_num_transfer_tokens(torch.ones((1, inc_max_new), dtype=torch.bool, device=model.device), inc_steps)
                    if args.arch == "llada"
                    else None
                )
                n_hit_seed42 = 0
                n_hit_any3 = 0
                first_steps: list[int] = []
                for qid_inc in inc_qids:
                    p_str = format_prompt(inc_map[qid_inc], proto, mode=inc_pmode, tokenizer=tok)
                    enc_i = tok([p_str], return_tensors="pt", padding=False)
                    in_i = enc_i["input_ids"].to(model.device)
                    plen_i = in_i.shape[1]
                    hit_any = False
                    for s_inc in (42, 43, 44):
                        torch.manual_seed(s_inc)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(s_inc)
                        xi = F.pad(in_i, (0, inc_max_new), value=mask_id)
                        hit_this = False
                        for st_i in range(inc_max_fork):
                            gm = xi[:, plen_i:] == mask_id
                            nr = int(gm.sum().item())
                            if nr == 0:
                                break
                            gl = _forward_gen_logits(model, xi, arch=args.arch, prompt_len=plen_i)
                            if args.arch == "dream":
                                assert inc_ts is not None
                                nt = int(nr * (1.0 - float((inc_ts[st_i + 1] / inc_ts[st_i]).item()))) if st_i < inc_steps - 1 else nr
                            else:
                                assert inc_lt is not None
                                nt = int(inc_lt[0, st_i].item())
                            if nt <= 0:
                                continue
                            _, _, x0_i, sel_i = _sample_one_step(gl, gm, nt, temperature, top_p)
                            if sel_i.shape[1] == 0:
                                continue
                            istar_i = int(sel_i[0, 0].item())
                            t1 = int(torch.argmax(gl[0, istar_i]).item())
                            sp = int(x0_i[0, istar_i].item())
                            if istar_i > 0 and (t1 in stop_set or sp in stop_set):
                                hit_this = True
                                if s_inc == 42:
                                    n_hit_seed42 += 1
                                    first_steps.append(st_i + 1)
                                break
                            xi[0, plen_i + sel_i[0]] = x0_i[0, sel_i[0]]
                        if hit_this:
                            hit_any = True
                            break
                    if hit_any:
                        n_hit_any3 += 1
                incidence_report[ds_inc] = {
                    "n_prompts": len(inc_qids),
                    "early_eos_seed42_count": n_hit_seed42,
                    "early_eos_seed42_rate": float(n_hit_seed42 / max(1, len(inc_qids))),
                    "early_eos_any3seeds_count": n_hit_any3,
                    "early_eos_any3seeds_rate": float(n_hit_any3 / max(1, len(inc_qids))),
                    "median_first_step_seed42": float(np.median(first_steps)) if first_steps else None,
                }
                print(
                    f"[ws3-incidence-{args.arch}] {ds_inc}: seed42={n_hit_seed42}/{len(inc_qids)}, "
                    f"any3={n_hit_any3}/{len(inc_qids)}",
                    flush=True,
                )
    finally:
        unload_model(model)

    def _agg_cont_branch(branch_samples: list[dict[str, Any]], branch_key: str) -> dict[str, Any]:
        d: dict[str, Any] = {
            "n": len(branch_samples),
            "mean_act_len": float(np.mean([r["act_len"] for r in branch_samples])) if branch_samples else float("nan"),
            "short_lt12w": float(np.mean([r["short_lt12w"] for r in branch_samples])) if branch_samples else float("nan"),
            "sym_substantive": float(np.mean([r["sym_substantive"] for r in branch_samples])) if branch_samples else float("nan"),
            "punct_cutoff_prose": float(np.mean([r["punct_cutoff_prose"] for r in branch_samples])) if branch_samples else float("nan"),
            "mean_rep4": float(np.mean([r["rep4"] for r in branch_samples])) if branch_samples else float("nan"),
        }
        if args.dataset == "coverageqa" and branch_samples:
            d["covqa_hit_rate"] = float(np.mean([r.get("covqa_hit", False) for r in branch_samples]))
            d["covqa_empty_rate"] = float(np.mean([r.get("covqa_empty", False) for r in branch_samples]))
            tot_groups = 0
            for pr in per_prompt_records:
                if not pr.get("fork_found"):
                    continue
                gs = {s["covqa_group"] for s in pr[branch_key]["samples"] if s.get("covqa_group") is not None}
                tot_groups += len(gs)
            d["covqa_total_distinct_groups"] = int(tot_groups)
        return d

    summary = {
        "arch": args.arch,
        "dataset": args.dataset,
        "model": model_id,
        "precision": args.precision,
        "split": args.split,
        "n_attempted": len(items),
        "n_forked_prompts": sum(1 for r in per_prompt_records if r.get("fork_found")),
        "incidence_val_unseen": incidence_report,
        "per_prompt": per_prompt_records,
        "prompt_level_step1": {
            "prefix_A_minus_B": bootstrap_ci(prompt_prefix_ab, n_boot=2000, seed=42) if prompt_prefix_ab else {},
            "prefix_A_minus_C": bootstrap_ci(prompt_prefix_ac, n_boot=2000, seed=42) if prompt_prefix_ac else {},
            "suffix_A_minus_B": bootstrap_ci(prompt_suffix_ab, n_boot=2000, seed=42) if prompt_suffix_ab else {},
            "suffix_A_minus_C": bootstrap_ci(prompt_suffix_ac, n_boot=2000, seed=42) if prompt_suffix_ac else {},
            "prefix_bins_A_minus_B": _agg_direction_bins(prefix_bins_ab),
            "prefix_bins_A_minus_C": _agg_direction_bins(prefix_bins_ac),
            "suffix_bins_A_minus_B": _agg_direction_bins(suffix_bins_ab),
            "suffix_bins_A_minus_C": _agg_direction_bins(suffix_bins_ac),
        },
        "aggregate_continuation": {
            "A_commit_eos": _agg_cont_branch(cont_a_all, "cont_A_commit_eos"),
            "C_commit_content": _agg_cont_branch(cont_c_all, "cont_C_commit_content"),
        },
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_tag = "" if args.dataset == "infinity_chat100" else f"_{args.dataset}"
    json_path = out_dir / f"ws3_{args.arch}_{args.precision}{ds_tag}.json"
    md_path = out_dir / f"WS3_{args.arch.upper()}_{args.precision.upper()}{ds_tag.upper()}.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        f"# WS-3 Bidirectional Causal EOS Intervention (`{model_id}`, `{args.precision.upper()}`, `{args.split}`)",
        "",
        f"- Forked prompts: `{summary['n_forked_prompts']} / {summary['n_attempted']}`",
        "",
        "## 1. Prompt-Level Distance Bins (`Mean [95% CI]`)",
        "",
        "| Direction & Bin | `n_prompts` | `ΔP_EOS (A - B)` | `ΔP_EOS (A - C)` |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for dir_lbl, b_ab, b_ac in (
        ("Prefix `j < i*`", summary["prompt_level_step1"]["prefix_bins_A_minus_B"], summary["prompt_level_step1"]["prefix_bins_A_minus_C"]),
        ("Suffix `j > i*`", summary["prompt_level_step1"]["suffix_bins_A_minus_B"], summary["prompt_level_step1"]["suffix_bins_A_minus_C"]),
    ):
        for bname, _, _ in DIST_BINS:
            da, dc = b_ab[bname], b_ac[bname]
            sa = f"{da['mean']:+.4f} [{da['ci_low']:+.4f}, {da['ci_high']:+.4f}]" if da["n_prompts"] > 0 else "—"
            sc = f"{dc['mean']:+.4f} [{dc['ci_low']:+.4f}, {dc['ci_high']:+.4f}]" if dc["n_prompts"] > 0 else "—"
            md_lines.append(f"| {dir_lbl} `{bname}` | {da['n_prompts']} | {sa} | {sc} |")
    md_lines.extend([
        "",
        "## 2. Per-Prompt Fork & Rollouts (`A` vs `C`)",
        "",
        "| Prompt | Seed | Step | `i*` | Content `C` | `Pref(A-C)` | `Suff(A-C)` | `ActLen A->C` | `Short<12w A->C` | `SymSub A->C` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in per_prompt_records:
        if not r.get("fork_found"):
            md_lines.append(f"| `{r['id']}` | — | — | — | — | — | — | — | — | — |")
            continue
        ca, cc = r["cont_A_commit_eos"], r["cont_C_commit_content"]
        md_lines.append(
            f"| `{r['id']}` | {r['discovery_seed']} | {r['fork_step_1idx']} | {r['i_star']} | `{r['content_token']}` | "
            f"{r['prefix_A_minus_C']:+.4f} | {r['suffix_A_minus_C']:+.4f} | "
            f"{ca['mean_act_len']:.1f}->{cc['mean_act_len']:.1f} | {ca['short_lt12w']:.2f}->{cc['short_lt12w']:.2f} | "
            f"{ca['sym_substantive']:.2f}->{cc['sym_substantive']:.2f} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[ws3-{args.arch}] Saved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
