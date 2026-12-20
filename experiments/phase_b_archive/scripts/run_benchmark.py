"""Resumable benchmark runner for full-canvas, block diffusion, and AR models on frozen datasets.

Saves:
  - <out_dir>/run_meta.json         (args, model, hardware precision, timing, peak VRAM)
  - <out_dir>/predictions.jsonl     (one JSON record per completed question, flushed atomically)
  - <out_dir>/trajectories/<id>.npz (compressed gen_ids, unmask_steps, unmask_probs, step_mask_entropy for dLLMs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib.metadata import version
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_utils import (
    format_prompt,
    get_hardware_profile,
    load_frozen_dataset,
    load_protocol,
    resolve_model_spec,
    strip_generation_text,
)
from src.daedal_sampler import generate_daedal_batch
from src.block_order_sampler import BLOCK_ARCHS, generate_block_order_batch
from src.llada_sampler import generate_llada_batch
from src.metrics.knowledge import match_popqa
from src.metrics.trajectory import (
    compute_eblr,
    compute_leave_entity_masked_prob,
    extract_entity_token_span,
    mask_tau_active_pre_eos,
)
from src.model_loader import (
    generate_ar_batch,
    generate_dream_batch,
    generate_dream_semi_ar_batch,
    load_model_and_tokenizer,
    unload_model,
)
from src.phase_aware_sampler import parse_pa_config
from src.prior_contrast import PriorContrast, static_log_prior
from src.tail_admission import MODES as TAIL_MODES, TailAdmission


def select_items(datasets: list[str], split: str) -> list[dict]:
    items: list[dict] = []
    if split == "smoke10":
        cov = load_frozen_dataset("coverageqa", pilot_only=True)[:4]
        pop = load_frozen_dataset("popqa_stratified", pilot_only=True)
        pop_head = [r for r in pop if r["stratum"] == "head"][:2]
        pop_tail = [r for r in pop if r["stratum"] == "tail"][:2]
        inf = load_frozen_dataset("infinity_chat100", pilot_only=True)[:2]
        pool = {"coverageqa": cov, "popqa_stratified": pop_head + pop_tail, "infinity_chat100": inf}
        for ds in datasets:
            items.extend(pool[ds])
        return items

    if split == "fm4_30":
        cov = load_frozen_dataset("coverageqa", pilot_only=True)[:10]
        pop_tail = [r for r in load_frozen_dataset("popqa_stratified", pilot_only=True) if r["stratum"] == "tail"][:10]
        inf = load_frozen_dataset("infinity_chat100", pilot_only=True)[:10]
        pool = {"coverageqa": cov, "popqa_stratified": pop_tail, "infinity_chat100": inf}
        for ds in datasets:
            items.extend(pool[ds])
        return items

    if split in ("val_unseen", "test_unseen"):
        manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
        splits = manifest["splits"]
        for ds in datasets:
            if ds in splits:
                keep = set(splits[ds][split])
                items.extend(r for r in load_frozen_dataset(ds, pilot_only=False) if r["id"] in keep)
        return items

    if split == "short_suite":
        short_path = ROOT / "data" / "short_answer_suite.jsonl"
        for line in short_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        return items

    if split == "heldout":  # every frozen question that is not in the pilot (confirmatory data)
        for ds in datasets:
            pilot_ids = {r["id"] for r in load_frozen_dataset(ds, pilot_only=True)}
            items.extend(r for r in load_frozen_dataset(ds, pilot_only=False) if r["id"] not in pilot_ids)
        return items

    pilot_only = split == "pilot"
    for ds in datasets:
        items.extend(load_frozen_dataset(ds, pilot_only=pilot_only))
    return items


def load_completed_ids(pred_path: Path) -> set[str]:
    done: set[str] = set()
    if not pred_path.exists():
        return done
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            done.add(rec["id"])
    return done


def compute_item_seed(base_seed: int, item_id: str, chunk_idx: int) -> int:
    """Deterministic per-item, per-chunk seed invariant to resume order.

    Preserves exact legacy seeds for `base_seed == 42`, while separating alternative
    `base_seed` values by 10_000_000 so `--seed 43` never collides with `seed=42, chunk_idx=1`.
    """
    digest = hashlib.sha256(item_id.encode("utf-8")).digest()
    item_offset = int.from_bytes(digest[:4], "big") % 100_000
    seed_block = (int(base_seed) - 42) * 10_000_000 if int(base_seed) != 42 else 0
    return int(42 + seed_block + item_offset * 100 + chunk_idx)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", default="configs/r6_protocol.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", help="Hugging Face revision shared by weights, model code, and tokenizer")
    parser.add_argument("--arch", choices=("dream", "llada", *BLOCK_ARCHS, "ar"), required=True)
    parser.add_argument("--datasets", default="coverageqa,popqa_stratified,infinity_chat100")
    parser.add_argument("--split", choices=["smoke10", "fm4_30", "val_unseen", "test_unseen", "short_suite", "pilot", "heldout", "full"], default="pilot")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--steps", type=int, default=0, help="Denoising steps; 0 = auto match dataset max_new_tokens")
    parser.add_argument("--steps-ratio", type=float, default=None, help="Optional fraction of max_new_tokens when --steps == 0")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override dataset max_new_tokens (e.g. L sensitivity probe)")
    parser.add_argument("--alg", default="entropy")
    parser.add_argument("--block-length", type=int, default=None, help="Block length for Semi-AR decoding (default 32)")
    parser.add_argument("--temperature", type=float, default=None, help="Override decoding temperature")
    parser.add_argument("--alg-temp", type=float, default=None, help="Override position-selection Gumbel temperature")
    parser.add_argument(
        "--preserve-stop-commitments", action="store_true",
        help="Keep deterministic top-k stop decisions and sample the remaining non-stop positions with a separate RNG",
    )
    parser.add_argument(
        "--alg-temp-schedule",
        choices=["constant", "high_to_low", "low_to_high", "first_step"],
        default="constant",
        help="Position-selection noise schedule across denoising steps",
    )
    parser.add_argument("--eos-suppress-frac", type=float, default=0.0, help="Fraction of early steps [0..1] suppressing EOS logits")
    parser.add_argument("--eoser-min-gamma", type=float, default=1.0, help="EOSER minimum confidence scaling gamma (<1 enables EOSER)")
    parser.add_argument("--eoser-mode", choices=["linear", "ass"], default="linear", help="EOSER restoration schedule")
    parser.add_argument("--taps-sigma", type=float, default=0.0, help="TAPS peak Gaussian perturbation sigma (>0 enables TAPS)")
    parser.add_argument("--taps-psi", type=float, default=0.90, help="TAPS clean-mix weight psi")
    parser.add_argument("--taps-start", type=float, default=0.10, help="TAPS window start fraction")
    parser.add_argument("--taps-until", type=float, default=0.70, help="TAPS window end fraction")
    parser.add_argument("--use-ass-schedule", action="store_true", help="Use Ascending Step-Size (ASS) power-of-2 schedule")
    parser.add_argument("--forbid-stop-at-pos0", action="store_true", help="Mask stop tokens at generation pos 0 while masked (E3 causal veto)")
    parser.add_argument("--seed", type=int, default=None, help="Override base RNG seed from protocol yaml")
    parser.add_argument("--start-chunk", type=int, default=0, help="Skip generating chunks < start_chunk (reused from --merge-prefix-dir)")
    parser.add_argument("--merge-prefix-dir", default=None, help="Existing run directory supplying chunks [0..start_chunk-1] for K-scaling")
    parser.add_argument("--log-sel-entropy", action="store_true", help="Use unified custom Dream loop to log normalized selection entropy")
    parser.add_argument("--precision", choices=["nf4", "bf16"], default=None, help="Quantization/dtype profile")
    parser.add_argument("--prompt-mode", choices=["unified_fewshot", "chat_template"], default="unified_fewshot")
    parser.add_argument("--open-prompt-mode", choices=["unified_fewshot", "chat_template"], default=None)
    parser.add_argument("--batch-size-qa", type=int, default=None)
    parser.add_argument("--batch-size-open", type=int, default=None)
    parser.add_argument("--run-lem", action="store_true", help="Run leave-entity-masked pass on PopQA outputs (dLLM only)")
    parser.add_argument("--max-items", type=int, default=None, help="Optional cap on newly processed items (for smoke/resume tests)")
    parser.add_argument(
        "--pa-config", default=None, help="JSON overrides for --alg phase_aware (see src/phase_aware_sampler.py)"
    )
    parser.add_argument("--top-p", type=float, default=None, help="Override decoding top_p (1.0 disables it)")
    parser.add_argument(
        "--stop-exact", action="store_true",
        help="Draw the stop decision at T=1; temperature/top_p apply to content tokens only (dLLM only)",
    )
    parser.add_argument(
        "--prior-contrast", type=float, default=None,
        help="CPSC strength: subtract this times the blank-canvas log-prob from content tokens (0 = head filter only)",
    )
    parser.add_argument("--head-alpha", type=float, default=0.1, help="Content head threshold for --prior-contrast")
    parser.add_argument(
        "--contrast-freq", default=None,
        help="Control: replace the blank-canvas prior by leave-one-question-out token frequencies from this .npz",
    )
    parser.add_argument(
        "--contrast-self", action="store_true",
        help="Control: subtract the current prediction (temperature 1/(1-strength) inside the head)",
    )
    parser.add_argument(
        "--tail-admission", choices=TAIL_MODES, default=None,
        help="Which tokens below the content head may be sampled: persist (top-k at two steps), topk, random",
    )
    parser.add_argument("--tail-k", type=int, default=20, help="k of --tail-admission")
    parser.add_argument("--tail-no-stop-exempt", action="store_true",
                        help="Ablation (topk only): let stop tokens pass through the filter like any other token")
    parser.add_argument("--tail-no-head", action="store_true",
                        help="Ablation (topk only): admit the top-k alone, without the head threshold")
    parser.add_argument("--out-dir", required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.preserve_stop_commitments and (args.arch == "ar" or args.alg != "maskgit_plus"):
        parser.error("--preserve-stop-commitments requires a diffusion model and --alg maskgit_plus")
    is_block = args.arch in BLOCK_ARCHS
    if is_block and not (
        args.block_length and args.preserve_stop_commitments and args.alg_temp_schedule == "constant"
        and args.eoser_min_gamma == 1.0 and args.taps_sigma == args.eos_suppress_frac == 0.0
        and not (args.run_lem or args.use_ass_schedule or args.forbid_stop_at_pos0)
    ):
        parser.error("Block order decoding requires fixed blocks with unchanged stop rules and TAPS off")
    pa_config = None
    if args.alg == "phase_aware":
        if args.arch == "ar":
            parser.error("--alg phase_aware needs a diffusion model (--arch dream or llada)")
        pa_config = parse_pa_config(args.pa_config)
    elif args.pa_config:
        parser.error("--pa-config only applies to --alg phase_aware")
    if args.stop_exact:
        if args.arch == "ar":
            parser.error("--stop-exact needs a diffusion model (--arch dream or llada)")
        if args.alg == "phase_aware" or (args.arch == "dream" and args.alg == "semi_ar_b32"):
            parser.error(f"--stop-exact is not available for --arch {args.arch} --alg {args.alg}")
        if args.temperature is not None and args.temperature <= 0.0:
            parser.error("--stop-exact needs --temperature > 0")

    if args.prior_contrast is not None:
        if args.arch == "ar":
            parser.error("--prior-contrast needs a diffusion model (--arch dream or llada)")
        if args.alg == "phase_aware":
            parser.error("--prior-contrast is not available for --alg phase_aware")
        if args.alg not in ("entropy", "explicit_ltr", "maskgit_plus", "topk_margin"):
            parser.error(f"--prior-contrast is not available for --alg {args.alg}")
        if args.stop_exact or args.eos_suppress_frac > 0.0 or (args.alg_temp or 0.0) > 0.0:
            parser.error("--prior-contrast replaces --stop-exact, --eos-suppress-frac and --alg-temp")
        if args.temperature != 1.0 or args.top_p != 1.0:
            parser.error("--prior-contrast needs explicit --temperature 1.0 --top-p 1.0")
        if args.prior_contrast < 0.0 or not 0.0 < args.head_alpha <= 1.0:
            parser.error("--prior-contrast must be >= 0 and --head-alpha in (0, 1]")
        if args.contrast_self and (args.contrast_freq or args.prior_contrast >= 1.0):
            parser.error("--contrast-self needs --prior-contrast < 1 and excludes --contrast-freq")
    elif args.contrast_freq or args.contrast_self:
        parser.error("--contrast-freq and --contrast-self only apply with --prior-contrast")
    if (args.alg == "phase_aware" or args.stop_exact or args.prior_contrast is not None or args.tail_admission is not None) and (
        args.arch in BLOCK_ARCHS or args.eoser_min_gamma < 1.0 or args.taps_sigma > 0.0
        or args.use_ass_schedule or args.preserve_stop_commitments
    ):
        parser.error("Phase B decoders need --arch dream or llada without EOSER, TAPS, ASS or --preserve-stop-commitments")
    if args.tail_admission is not None:
        if args.arch == "ar":
            parser.error("--tail-admission needs a diffusion model (--arch dream or llada)")
        if args.prior_contrast is not None:
            parser.error("--tail-admission and --prior-contrast are exclusive")
        if args.alg not in ("entropy", "explicit_ltr", "maskgit_plus", "topk_margin", "phase_aware"):
            parser.error(f"--tail-admission is not available for --alg {args.alg}")
        if args.stop_exact or args.eos_suppress_frac > 0.0 or (args.alg_temp or 0.0) > 0.0:
            parser.error("--tail-admission replaces --stop-exact, --eos-suppress-frac and --alg-temp")
        if args.temperature != 1.0 or args.top_p != 1.0:
            parser.error("--tail-admission needs explicit --temperature 1.0 --top-p 1.0")
        if args.tail_k < 1 or not 0.0 < args.head_alpha <= 1.0:
            parser.error("--tail-k must be >= 1 and --head-alpha in (0, 1]")
        if (args.tail_no_stop_exempt or args.tail_no_head) and args.tail_admission != "topk":
            parser.error("--tail-no-stop-exempt and --tail-no-head only apply to --tail-admission topk")
    elif args.tail_no_stop_exempt or args.tail_no_head:
        parser.error("--tail-no-stop-exempt and --tail-no-head need --tail-admission topk")

    proto = load_protocol(args.protocol)
    hw = get_hardware_profile(proto, precision=args.precision)
    model_spec = resolve_model_spec(args.model, proto)

    batch_size_qa = args.batch_size_qa if args.batch_size_qa is not None else int(hw.get("batch_size_qa", 8))
    batch_size_open = args.batch_size_open if args.batch_size_open is not None else int(hw.get("batch_size_open", 4))
    temp = float(args.temperature) if args.temperature is not None else float(proto["decoding"]["temperature"])
    precision_used = str(hw.get("precision", args.precision or "nf4"))

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    all_items = select_items(datasets, args.split)

    out_dir = Path(args.out_dir)
    traj_dir = out_dir / "trajectories"
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    completed_ids = load_completed_ids(pred_path)
    pending = [it for it in all_items if it["id"] not in completed_ids]
    if args.max_items is not None:
        pending = pending[: args.max_items]

    print(
        f"[run_benchmark] model={args.model} arch={args.arch} prec={precision_used} alg={args.alg} "
        f"steps={args.steps} temp={temp} K={args.k} total={len(all_items)} "
        f"already_done={len(completed_ids)} pending={len(pending)}"
    )

    if not pending:
        print("Nothing pending — already complete.")
        return

    is_diff = args.arch != "ar"
    top_p = float(args.top_p) if args.top_p is not None else float(proto["decoding"]["top_p"])
    eps = float(proto["decoding"]["eps"])
    alg_temp = float(args.alg_temp) if args.alg_temp is not None else float(proto["decoding"]["alg_temp"])
    eos_suppress_frac = float(args.eos_suppress_frac)
    semi_ar_blk = args.block_length or int(proto["decoding"].get("semi_ar_block_length", 32))
    semi_ar_inner = str(proto["decoding"].get("semi_ar_inner_alg", "maskgit_plus"))

    bp_tokens = proto["metrics"]["eblr_boilerplate_tokens"]
    early_frac = float(proto["metrics"]["early_phase_frac"])
    base_seed = int(args.seed) if args.seed is not None else int(proto["seed"])
    stop_ids = tuple(int(x) for x in model_spec.get("stop_token_ids", (151643, 151645)))

    prefix_preds_map: dict[str, dict[str, Any]] = {}
    prefix_dir = Path(args.merge_prefix_dir) if args.merge_prefix_dir else None
    if args.start_chunk > 0:
        if prefix_dir is None or not (prefix_dir / "predictions.jsonl").exists():
            raise FileNotFoundError(
                f"--start-chunk={args.start_chunk} requires valid --merge-prefix-dir with predictions.jsonl"
            )
        with open(prefix_dir / "predictions.jsonl", "r", encoding="utf-8") as pf:
            for line in pf:
                line = line.strip()
                if not line:
                    continue
                rec_p = json.loads(line)
                prefix_preds_map[rec_p["id"]] = rec_p
    shift_logits = bool(model_spec.get("shift_logits", args.arch == "dream"))
    lem_attn = str(model_spec.get("lem_attention_mask", "full" if args.arch == "dream" else "none"))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(
        args.model, proto, is_diffusion=is_diff, precision=args.precision, revision=args.revision,
        block_diffusion=is_block,
    )
    load_sec = time.perf_counter() - t_load0

    mask_tok_id = int(
        getattr(model.config, "mask_token_id", None)
        or model_spec.get("mask_token_id")
        or 126336
    )

    t_run0 = time.perf_counter()
    processed_now = 0
    nfe_records: list[int] = []

    with open(pred_path, "a", encoding="utf-8") as fout:
        for idx, item in enumerate(pending):
            ds_name = item["dataset"]
            default_max_new = int(proto["datasets"].get(ds_name, {}).get("max_new_tokens", 128))
            max_new = int(args.max_new_tokens) if args.max_new_tokens is not None else default_max_new
            if args.steps > 0:
                cur_steps = args.steps
            elif args.steps_ratio is not None:
                cur_steps = max(1, int(round(max_new * float(args.steps_ratio))))
            else:
                cur_steps = max_new
            bsz = batch_size_open if ds_name in ("infinity_chat100", "short_suite") else batch_size_qa
            pmode = (args.open_prompt_mode or args.prompt_mode) if ds_name in ("infinity_chat100", "short_suite") else args.prompt_mode
            prompt = format_prompt(item, proto, mode=pmode, tokenizer=tok)

            raw_texts: list[str] = []
            clean_texts: list[str] = []
            gen_ids_chunks: list[np.ndarray] = []
            ustep_chunks: list[np.ndarray] = []
            uprob_chunks: list[np.ndarray] = []
            ent_chunks: list[np.ndarray] = []
            sel_ent_chunks: list[np.ndarray] = []
            lem_records: list[dict[str, Any]] = []

            contrast = None
            if args.prior_contrast is not None:
                static = None
                if args.contrast_freq:
                    static = static_log_prior(args.contrast_freq, item["id"], int(model.config.vocab_size))
                contrast = PriorContrast(
                    lam=args.prior_contrast, alpha=args.head_alpha, static_log_prior=static,
                    self_prior=args.contrast_self,
                )

            tail = (
                TailAdmission(mode=args.tail_admission, k=args.tail_k, alpha=args.head_alpha,
                              exempt_stop=not args.tail_no_stop_exempt, use_head=not args.tail_no_head)
                if args.tail_admission is not None else None
            )

            chunk_idx = int(args.start_chunk)
            if chunk_idx > 0:
                if item["id"] not in prefix_preds_map:
                    raise KeyError(f"Item {item['id']} missing from --merge-prefix-dir {prefix_dir}")
                p_rec = prefix_preds_map[item["id"]]
                expected_pref = chunk_idx * bsz
                pref_preds = list(p_rec["predictions"])
                if len(pref_preds) != expected_pref:
                    raise ValueError(
                        f"Prefix predictions for {item['id']} have len={len(pref_preds)}, expected {expected_pref} "
                        f"(start_chunk={chunk_idx}, bsz={bsz})"
                    )
                clean_texts.extend(pref_preds)
                raw_texts.extend(pref_preds)
                lem_records.extend(list(p_rec.get("lem_records", [])))
                if is_diff and prefix_dir is not None:
                    p_npz_path = prefix_dir / "trajectories" / f"{item['id']}.npz"
                    if p_npz_path.exists():
                        with np.load(p_npz_path) as p_npz:
                            gen_ids_chunks.append(p_npz["gen_ids"].astype(np.int64))
                            ustep_chunks.append(p_npz["unmask_steps"].astype(np.int32))
                            uprob_chunks.append(p_npz["unmask_probs"].astype(np.float32))
                            ent_chunks.append(p_npz["step_mask_entropy"].astype(np.float32))
                            if "step_sel_entropy" in p_npz:
                                sel_ent_chunks.append(p_npz["step_sel_entropy"].astype(np.float32))
            rem = args.k - len(clean_texts)
            if rem < 0:
                raise ValueError(f"Prefix already has {len(clean_texts)} draws > k={args.k}")
            while rem > 0:
                cur_n = min(bsz, rem)
                seed = compute_item_seed(base_seed, item["id"], chunk_idx)
                prompts_batch = [prompt] * cur_n
                if is_block:
                    out = generate_block_order_batch(
                        model, tok, prompts_batch, arch=args.arch, max_new_tokens=max_new, steps=cur_steps,
                        block_length=args.block_length, temperature=temp, top_p=top_p, alg_temp=alg_temp,
                        seed=seed, mask_token_id=mask_tok_id, stop_token_ids=stop_ids,
                    )
                elif is_diff and args.alg == "daedal":
                    out = generate_daedal_batch(
                        model=model,
                        tokenizer=tok,
                        prompts=prompts_batch,
                        arch=args.arch,
                        max_new_tokens=max_new,
                        temperature=temp,
                        block_length=args.block_length or 32,
                        mask_token_id=mask_tok_id,
                        stop_token_ids=stop_ids,
                        seed=seed,
                    )
                elif args.arch == "dream":
                    if args.alg == "semi_ar_b32":
                        out = generate_dream_semi_ar_batch(
                            model,
                            tok,
                            prompts_batch,
                            max_new_tokens=max_new,
                            steps=cur_steps,
                            block_length=semi_ar_blk,
                            inner_alg=semi_ar_inner,
                            temperature=temp,
                            top_p=top_p,
                            alg_temp=alg_temp,
                            eps=eps,
                            seed=seed,
                            stop_token_ids=stop_ids,
                            eos_suppress_frac=eos_suppress_frac,
                        )  # generate_dream_semi_ar_batch does not log selection entropy (upstream passed it by mistake)
                    else:
                        out = generate_dream_batch(
                            model,
                            tok,
                            prompts_batch,
                            max_new_tokens=max_new,
                            steps=cur_steps,
                            alg=args.alg,
                            temperature=temp,
                            top_p=top_p,
                            alg_temp=alg_temp,
                            alg_temp_schedule=args.alg_temp_schedule,
                            eps=eps,
                            seed=seed,
                            stop_token_ids=stop_ids,
                            eos_suppress_frac=eos_suppress_frac,
                            log_sel_entropy=args.log_sel_entropy,
                            eoser_min_gamma=args.eoser_min_gamma,
                            eoser_mode=args.eoser_mode,
                            taps_sigma=args.taps_sigma,
                            taps_psi=args.taps_psi,
                            taps_start=args.taps_start,
                            taps_until=args.taps_until,
                            use_ass_schedule=args.use_ass_schedule,
                            forbid_stop_at_pos0=args.forbid_stop_at_pos0,
                            preserve_stop_commitments=args.preserve_stop_commitments,
                            pa_config=pa_config,
                            stop_exact=args.stop_exact,
                            contrast=contrast,
                            tail=tail,
                        )
                elif args.arch == "llada":
                    out = generate_llada_batch(
                        model,
                        tok,
                        prompts_batch,
                        max_new_tokens=max_new,
                        steps=cur_steps,
                        alg=args.alg,
                        temperature=temp,
                        top_p=top_p,
                        block_length=args.block_length or (semi_ar_blk if args.alg == "semi_ar_b32" else None),
                        alg_temp=alg_temp,
                        alg_temp_schedule=args.alg_temp_schedule,
                        seed=seed,
                        mask_token_id=mask_tok_id,
                        stop_token_ids=stop_ids,
                        eos_suppress_frac=eos_suppress_frac,
                        eoser_min_gamma=args.eoser_min_gamma,
                        eoser_mode=args.eoser_mode,
                        taps_sigma=args.taps_sigma,
                        taps_psi=args.taps_psi,
                        taps_start=args.taps_start,
                        taps_until=args.taps_until,
                        use_ass_schedule=args.use_ass_schedule,
                        forbid_stop_at_pos0=args.forbid_stop_at_pos0,
                        preserve_stop_commitments=args.preserve_stop_commitments,
                        pa_config=pa_config,
                        stop_exact=args.stop_exact,
                        contrast=contrast,
                        tail=tail,
                    )
                else:
                    out = generate_ar_batch(
                        model,
                        tok,
                        prompts_batch,
                        max_new_tokens=max_new,
                        temperature=temp,
                        top_p=top_p,
                        seed=seed,
                    )

                if is_diff:
                    nfe_records.append(int(out.get("nfe", cur_steps)))
                    gen_np = out["gen_ids"].numpy()
                    ustep_np = out["unmask_steps"].numpy()
                    uprob_np = out["unmask_probs"].numpy()
                    ent_np = out["step_mask_entropy"].numpy()
                    gen_ids_chunks.append(gen_np)
                    ustep_chunks.append(ustep_np)
                    uprob_chunks.append(uprob_np)
                    ent_chunks.append(ent_np)
                    if "step_sel_entropy" in out:
                        sel_ent_chunks.append(out["step_sel_entropy"].numpy())

                    if args.run_lem and ds_name == "popqa_stratified":
                        p_len = out["prompt_len"]
                        _, act_lens = mask_tau_active_pre_eos(gen_np, ustep_np, stop_token_ids=stop_ids)
                        for s_i in range(cur_n):
                            alen = int(act_lens[s_i])
                            c_txt = strip_generation_text(out["texts"][s_i], ds_name)
                            is_corr = match_popqa(c_txt, item["possible_answers"])
                            if alen > 0:
                                span_start, span_end = extract_entity_token_span(
                                    gen_np[s_i], alen, tok, dataset=ds_name
                                )
                                if span_end > span_start:
                                    p_unmask = float(uprob_np[s_i, span_start:span_end].mean())
                                    p_lem = compute_leave_entity_masked_prob(
                                        model,
                                        out["sequences"][s_i : s_i + 1].to(model.device),
                                        entity_span=(p_len + span_start, p_len + span_end),
                                        mask_token_id=mask_tok_id,
                                        shift_logits=shift_logits,
                                        attention_mask_mode=lem_attn,
                                    )
                                    min_tau = int(ustep_np[s_i, span_start:span_end].min())
                                    lem_records.append({
                                        "is_correct": is_corr,
                                        "early_unmask": min_tau <= max(1, int(0.25 * cur_steps)),
                                        "span_start": span_start,
                                        "span_end": span_end,
                                        "p_unmask": p_unmask,
                                        "p_lem_final": p_lem,
                                        "delta_c": p_lem - p_unmask,
                                    })

                for raw_t in out["texts"]:
                    raw_texts.append(raw_t)
                    clean_texts.append(strip_generation_text(raw_t, ds_name))

                rem -= cur_n
                chunk_idx += 1

            eblr_scores: list[float] = []
            if is_diff:
                gen_all = np.concatenate(gen_ids_chunks, axis=0)
                ustep_all = np.concatenate(ustep_chunks, axis=0)
                uprob_all = np.concatenate(uprob_chunks, axis=0)
                # Pad step_mask_entropy along step axis if chunks differ (e.g., DAEDAL dynamic NFE)
                max_t = max((c.shape[1] for c in ent_chunks), default=0)
                ent_padded = [
                    np.pad(c, ((0, 0), (0, max_t - c.shape[1])), mode="edge") if (c.shape[1] > 0 and c.shape[1] < max_t)
                    else (np.zeros((c.shape[0], max_t), dtype=c.dtype) if c.shape[1] < max_t else c)
                    for c in ent_chunks
                ]
                ent_all = np.concatenate(ent_padded, axis=0)
                eff_steps = int(ent_all.shape[1]) if ent_all.ndim == 2 and ent_all.shape[1] > 0 else cur_steps
                for r_i in range(args.k):
                    eblr_scores.append(
                        compute_eblr(
                            gen_all[r_i].tolist(),
                            ustep_all[r_i].tolist(),
                            tok,
                            bp_tokens,
                            total_steps=eff_steps,
                            early_frac=early_frac,
                            eos_ids=stop_ids,
                        )
                    )
                npz_kwargs: dict[str, Any] = {
                    "gen_ids": gen_all.astype(np.int32),
                    "unmask_steps": ustep_all.astype(np.int16),
                    "unmask_probs": uprob_all.astype(np.float16),
                    "step_mask_entropy": ent_all.astype(np.float16),
                }
                if sel_ent_chunks and all(c.shape[1] == sel_ent_chunks[0].shape[1] for c in sel_ent_chunks):
                    npz_kwargs["step_sel_entropy"] = np.concatenate(sel_ent_chunks, axis=0).astype(np.float16)
                np.savez_compressed(traj_dir / f"{item['id']}.npz", **npz_kwargs)

            rec_out = {
                "id": item["id"],
                "dataset": ds_name,
                "predictions": clean_texts,
                "eblr_per_sample": eblr_scores,
                "lem_records": lem_records,
            }
            fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            fout.flush()
            processed_now += 1
            if processed_now % 2 == 0 or processed_now == len(pending):
                elapsed = time.perf_counter() - t_run0
                print(f"  [{processed_now}/{len(pending)}] {item['id']} ({elapsed:.1f}s elapsed)")

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    total_wall = time.perf_counter() - t_run0
    unload_model(model)

    meta_path = out_dir / "run_meta.json"
    meta = {
        "model": args.model,
        "revision": args.revision,
        "arch": args.arch,
        "precision": precision_used,
        "alg": args.alg if is_diff else "ar",
        "steps": args.steps if is_diff else None,
        "steps_ratio": args.steps_ratio if is_diff else None,
        "max_new_tokens": args.max_new_tokens,
        "temperature": temp,
        "top_p": top_p,
        "alg_temp": alg_temp if is_diff else None,
        "preserve_stop_commitments": bool(args.preserve_stop_commitments) if is_diff else None,
        "alg_temp_schedule": args.alg_temp_schedule if is_diff else None,
        "eos_suppress_frac": eos_suppress_frac if is_diff else None,
        "eoser_min_gamma": float(args.eoser_min_gamma) if is_diff else None,
        "eoser_mode": args.eoser_mode if is_diff else None,
        "taps_sigma": float(args.taps_sigma) if is_diff else None,
        "taps_psi": float(args.taps_psi) if is_diff else None,
        "taps_window": [float(args.taps_start), float(args.taps_until)] if is_diff else None,
        "use_ass_schedule": bool(args.use_ass_schedule) if is_diff else None,
        "forbid_stop_at_pos0": bool(args.forbid_stop_at_pos0) if is_diff else None,
        "seed": base_seed,
        "start_chunk": int(args.start_chunk),
        "merge_prefix_dir": args.merge_prefix_dir,
        "mean_nfe": round(float(np.mean(nfe_records)), 2) if nfe_records else None,
        "pa_config": asdict(pa_config) if pa_config else None,
        "top_p": top_p,
        "stop_exact": bool(args.stop_exact),
        "prior_contrast": args.prior_contrast,
        "head_alpha": args.head_alpha if (args.prior_contrast is not None or args.tail_admission is not None) else None,
        "contrast_freq": args.contrast_freq,
        "contrast_self": bool(args.contrast_self),
        "tail_admission": args.tail_admission,
        "tail_k": args.tail_k if args.tail_admission is not None else None,
        "tail_exempt_stop": (not args.tail_no_stop_exempt) if args.tail_admission is not None else None,
        "tail_use_head": (not args.tail_no_head) if args.tail_admission is not None else None,
        "block_length": semi_ar_blk if args.alg == "semi_ar_b32" else args.block_length,
        "prompt_mode": args.prompt_mode,
        "batch_size_qa": batch_size_qa,
        "open_prompt_mode": args.open_prompt_mode or args.prompt_mode,
        "stop_token_ids": list(stop_ids),
        "shift_logits": shift_logits if is_diff else False,
        "split": args.split,
        "k": args.k,
        "runtime": {
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        },
        "processed_in_last_invocation": processed_now,
        "load_sec": round(load_sec, 2),
        "run_sec": round(total_wall, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {out_dir} | peak_vram={peak_vram_gb:.2f} GB | wall={total_wall:.1f}s")


if __name__ == "__main__":
    main()
