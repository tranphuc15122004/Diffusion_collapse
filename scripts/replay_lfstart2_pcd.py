"""Score four-group PCD on fixed LFstart2 histories. No token or position sampling.

Run on the remote GPU from the project root, e.g.
python scripts/replay_lfstart2_pcd.py --out results/pcd4_101 --seeds 101
Inputs are the original LF19 cells, not a cache of generated texts.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
from collections import Counter, defaultdict
from statistics import fmean

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_utils import format_prompt, load_frozen_dataset, load_protocol
from src.llada_sampler import compute_rank_distribution_probs
from src.pcd_sampler import PCDConfig, PCDHistoryBuffer, select_pcd_positions_batch
from src.rcd_sampler import build_role_lookup_table

REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
FOLDERS = {101: "refine", 202: "refine", 404: "replicate", 505: "replicate",
           606: "fresh", 707: "fresh"}
MASK, STOPS = 126336, {126081, 126348}
DRAWS, LENGTH, STEPS = 8, 64, 32
DEFAULT_ARCHIVE = ROOT / "experiments/reach_dev/colab_runs/leftruns/lf19"


def validate_cell(cell, seed, item_id):
    offset = int.from_bytes(hashlib.sha256(item_id.encode()).digest()[:4], "big") % 100000
    expected = dict(id=item_id, seed=seed, arm="LFstart2", revision=REVISION,
                    nfe=STEPS, spec={"start": 2},
                    item_seed=42 + (seed - 42) * 10000000 + 100 * offset)
    for key, value in expected.items():
        if cell.get(key) != value:
            raise ValueError(f"{seed}/{item_id}: unexpected {key}={cell.get(key)!r}")
    for key in ("order", "ids"):
        arr = np.asarray(cell[key])
        if arr.shape != (DRAWS, LENGTH) or arr.dtype.kind not in "iu":
            raise ValueError(f"{seed}/{item_id}: invalid {key}")
    if not np.all(np.sort(cell["order"], axis=1) == np.repeat(np.arange(1, STEPS + 1), 2)):
        raise ValueError(f"{seed}/{item_id}: expected exactly two writes per 1-based step")
    ids = np.asarray(cell["ids"])
    trace = np.asarray(cell["lf_trace"], dtype=float)
    if (np.any(ids == MASK) or np.any(ids < 0) or len(cell["groups"]) != DRAWS
            or trace.shape != (STEPS, 6) or not np.isfinite(trace).all()):
        raise ValueError(f"{seed}/{item_id}: incomplete archive")


def load_cells(archive, seeds, limit):
    ids = set(json.loads((ROOT / "configs/split_manifest.json").read_text())
              ["splits"]["coverageqa"]["dev_touched"])
    items = {x["id"]: x for x in load_frozen_dataset("coverageqa", allowed_ids=ids)}
    if len(ids) != 30 or set(items) != ids:
        raise ValueError("Incomplete CoverageQA DEV")
    cells = []
    for seed in seeds:
        seen = set()
        for j in range(limit):
            path = archive / FOLDERS[seed] / "cells" / f"{seed}_{j:02d}_LFstart2.json"
            cell = json.loads(path.read_text())
            pid = cell["id"]
            if pid not in items or pid in seen:
                raise ValueError(f"{path}: unexpected or duplicate id {pid}")
            validate_cell(cell, seed, pid)
            seen.add(pid)
            cells.append((cell, items[pid]))
    return cells


def observed_group(order, left, right, step):
    """Use the archived action only AFTER scoring the current history."""
    if left < 0 or right < 0:
        return None
    return f"{int(order[left] == step + 1)}{int(order[right] == step + 1)}"


def step_records(out, cell, t, cfg):
    metrics = {k: v.tolist() for k, v in out["metrics"].items()}
    boundaries = out["boundary_pos"].tolist()
    for r, details in enumerate(out["row_details"]):
        m = {key: values[r] for key, values in metrics.items() if key != "selected_C"}
        if m["nonfinite_flag"] or details is None:
            raise ArithmeticError(f"PCD numerical failure at {cell['id']}/{t}/{r}")
        if m["exp_D_Q"] > m["exp_D_P"] + 1e-10:
            raise ArithmeticError("Delay increased expected STOP exposure")
        is_pair = details["mode"] == "4group"
        sol = details.get("sol", {})
        left, right = m["lead_L"], m["right_R"]
        order = cell["order"][r]
        group = observed_group(order, left, right, t)
        row = dict(seed=cell["seed"], id=cell["id"], draw=r, step=t, M=len(details["mask_pos"]),
                   B=boundaries[r], group=group, hit=cell["groups"][r] is not None,
                   R_is_stop=cell["ids"][r][right] in STOPS if group in ("01", "11") else None,
                   signal_reason=details.get("signal_reason", out["skip_reasons"][r]),
                   **m)
        if not is_pair:
            for key in ("rho", "rho0", "z_star", "z0", "D01", "D00", "d_C", "d_F"):
                row[key] = None
        if not m["n_hist"]:
            for key in ("rank_z", "gamma", "gamma_per_sqrt_n", "eps_n"):
                row[key] = None
        if not m["radius"]:
            row["radius"] = row["e_fit_norm"] = row["delta_hat_norm"] = None
        for i in (0, 1):
            # Structural counts match the earlier order-only audit, including
            # histories where regression fails or there are fewer than two LEX ids.
            row[f"opportunity{i}"] = (is_pair and t + 1 >= cfg.min_history
                                      and (i == 1 or row["M"] >= 6))
            row[f"reason{i}"] = sol.get(f"reason{i}", out["skip_reasons"][r])
        # Conditional probability of a first difference in the maximal coupling
        # given the actual reference action. It is NOT an accuracy prediction.
        row["switch_prob"] = 0.0
        if group in ("01", "11"):
            i = int(group[0])
            source = sol["p"] * sol["rho"] if i else sol["one_minus_p"] * sol["rho0"]
            if source <= 0.0:
                raise ArithmeticError("Observed LFstart2 source has no support")
            row["switch_prob"] = min(1.0, m[f"d{i}"] / source)
        yield row


def fidelity_row(cell, t, rows, missing):
    # LF trace stores selection of absolute position 0, not the leftmost MASK.
    pos0 = [float(masked) if t == STEPS - 1 else (x["p"] if masked else 0.0)
            for x, masked in zip(rows, missing)]
    binding, kl, tv, _, _, p0 = cell["lf_trace"][t]
    return dict(seed=cell["seed"], id=cell["id"], step=t,
                binding_diff=sum(x["floor_active"] for x in rows) - binding,
                kl_abs_error=abs(fmean(x["kl_floor"] for x in rows) - kl),
                tv_abs_error=abs(fmean(x["tv_floor"] for x in rows) - tv),
                pos0_abs_error=abs(fmean(pos0) - p0))


@torch.inference_mode()
def replay_cell(model, tokenizer, proto, table, cfg, cell, item):
    prompt = format_prompt(item, proto, mode="unified_fewshot", tokenizer=tokenizer)
    enc = tokenizer([prompt] * DRAWS, return_tensors="pt", padding=True)
    if not enc["attention_mask"].all():
        raise ValueError("Identical copies of the LF prompt should have no padding")
    dev = model.device
    ids = torch.tensor(cell["ids"], device=dev)
    if ids.max().item() >= model.config.vocab_size:
        raise ValueError("Archived token outside vocabulary")
    order = torch.tensor(cell["order"], device=dev)
    x = torch.cat((enc["input_ids"].to(dev), torch.full_like(ids, MASK)), dim=1)
    canvas = x[:, -LENGTH:]
    history = PCDHistoryBuffer(DRAWS, max_len=cfg.history_len, dtype=cfg.history_dtype)
    records, checks = [], []
    for t in range(STEPS):
        masks = canvas.eq(MASK)
        # Same unshifted LLaDA forward, FP32 rank before nucleus and sample after nucleus.
        logits = model(x, attention_mask=None, use_cache=False).logits[:, -LENGTH:, :].float()
        logits[:, :, MASK] = -torch.inf
        sample, rank = compute_rank_distribution_probs(
            logits, temperature=0.6, top_p=0.95, rank_temperature=0.6, rank_apply_top_p=False)
        out = select_pcd_positions_batch(
            max_prob=rank.max(dim=-1).values, sample_probs=sample, gen_tokens=canvas,
            gen_mask=masks, role_table=table, k_per_row=2, step_idx=t, total_steps=STEPS,
            history_buffer=history, config=cfg, return_distributions=True, score_only=True)
        rows = list(step_records(out, cell, t, cfg))
        write = order.eq(t + 1)
        # Compare only the two tokens actually committed per draw. A BF16
        # reconstruction can change the nucleus even with identical prefixes.
        support = sample.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        audit = fidelity_row(cell, t, rows, masks[:, 0].tolist())
        audit["written_outside_nucleus"] = int(((support == 0) & write).sum().item())
        checks.append(audit)
        records.extend(rows)
        canvas[write] = ids[write]
        del logits, sample, rank, out
    if not torch.equal(canvas, ids):
        raise RuntimeError("Replay did not reconstruct the archived canvas")
    return records, checks


def ratio(num, den):
    return num / den if den else None


def summarize(rows, seed, branch, scope):
    # One row per branch opportunity. A history can contribute to BOTH branches.
    i = branch
    pop = [x for x in rows if x[f"opportunity{i}"]
           and (scope == "histories" or x["group"] == f"{i}1")]
    attempts = [x for x in pop if x[f"attempt{i}"]]
    blocked = sum(x[f"stop_blocked{i}"] for x in attempts)
    ambiguous = sum(x[f"ambiguous{i}"] for x in attempts)
    proposed = sum(x[f"proposed_d{i}"] for x in pop)
    moved = sum(x[f"d{i}"] for x in pop)
    w = [x["w"] for x in pop]
    return dict(seed=seed, branch=f"{i}1->{i}0", scope=scope, n=len(pop),
                draws=len({(x["seed"], x["id"], x["draw"]) for x in pop}),
                w_positive=sum(v > 0 for v in w), w_positive_rate=ratio(sum(v > 0 for v in w), len(pop)),
                w_mean=fmean(w) if w else None,
                w_p95=float(np.percentile(w, 95)) if w else None,
                attempts=len(attempts), stop_blocked=blocked, ambiguous=ambiguous,
                stop_block_rate=ratio(blocked, len(attempts)),
                guard_reject_rate=ratio(blocked + ambiguous, len(attempts)),
                active=sum(x[f"d{i}"] > 0 for x in pop),
                d_mean=ratio(moved, len(pop)), d_sum=moved, proposed_sum=proposed,
                d_p95=float(np.percentile([x[f"d{i}"] for x in pop], 95)) if pop else None,
                rejected_mass_rate=ratio(proposed - moved, proposed),
                observed_R_stop_rate=(ratio(sum(x["R_is_stop"] for x in pop), len(pop))
                                      if scope == "observed_sources" else None),
                signal_reasons=json.dumps(Counter(x["signal_reason"] for x in pop), sort_keys=True))


def draw_records(rows):
    by_draw = defaultdict(list)
    for x in rows:
        by_draw[x["seed"], x["id"], x["draw"]].append(x)
    for (seed, pid, draw), path in by_draw.items():
        survival = math.prod(1 - x["switch_prob"] for x in path)
        yield dict(seed=seed, id=pid, draw=draw, hit=path[0]["hit"],
                   sum_d0=sum(x["d0"] for x in path), sum_d1=sum(x["d1"] for x in path),
                   switch_prob=1 - survival)


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE, help="LF19 root")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--seeds", type=int, nargs="+", choices=sorted(FOLDERS), default=[101])
    parser.add_argument("--limit", type=int, choices=range(1, 31), default=30, help="Cells per seed")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    if args.out.exists():
        parser.error("Choose a new output directory")
    cells = load_cells(args.archive, args.seeds, args.limit)
    proto = load_protocol(ROOT / "configs/r6_protocol.yaml")
    spec = proto["models"]["llada_instruct"]
    if (spec["mask_token_id"] != MASK or set(spec["stop_token_ids"]) != STOPS
            or spec["shift_logits"] or spec["id"] != "GSAI-ML/LLaDA-8B-Instruct"):
        raise ValueError("LLaDA protocol differs from the LFstart2 archive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Replay requires a remote CUDA BF16 runtime")
    from src.model_loader import load_model_and_tokenizer
    cfg = PCDConfig(solver_mode="four_group")
    model, tok = load_model_and_tokenizer(spec["id"], proto, True, precision="bf16", revision=REVISION)
    table = build_role_lookup_table(tok, model.config.vocab_size, spec["stop_token_ids"],
                                    mask_token_id=MASK, device=model.device)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(archive=str(args.archive), seeds=args.seeds, cells_per_seed=args.limit,
                model=spec["id"], revision=REVISION, gpu=torch.cuda.get_device_name(0),
                torch=torch.__version__, precision="bf16", config=cfg.to_dict(),
                archive_versions=dict(Counter(c.get("ver", "unknown") for c, _ in cells)))
    (args.out / "metadata.json").write_text(json.dumps(meta, indent=2))
    rows, checks = [], []
    for cell, item in cells:
        records, audit = replay_cell(model, tok, proto, table, cfg, cell, item)
        dest = args.out / f"{cell['seed']}_{cell['id']}.jsonl.gz"
        with gzip.open(dest, "wt", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        rows.extend(records)
        checks.extend(audit)
        print(dest.name, "max pos0 error", max(x["pos0_abs_error"] for x in audit), flush=True)
    write_csv(args.out / "fidelity.csv", checks)
    write_csv(args.out / "draws.csv", list(draw_records(rows)))
    summary = []
    for seed in [*args.seeds, "pooled"]:
        subset = rows if seed == "pooled" else [x for x in rows if x["seed"] == seed]
        for scope in ("histories", "observed_sources"):
            for i in (0, 1):
                summary.append(summarize(subset, seed, i, scope))
    write_csv(args.out / "summary.csv", summary)
    print("LF fidelity", {key: max(abs(x[key]) for x in checks)
                          for key in ("binding_diff", "kl_abs_error", "tv_abs_error", "pos0_abs_error")})
    print("Written tokens outside reconstructed nucleus:",
          sum(x["written_outside_nucleus"] for x in checks))
    print(json.dumps(summary[-4:], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
