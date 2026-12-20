#!/usr/bin/env python3
"""Score the Phase B confirmation experiment against the rules in docs/current/PHASE_B_CONFIRM.md.

    python scripts/analyze_phase_b_confirm.py --stage heldout --embedder <BGE-M3 path or id> [--device mps]
    python scripts/analyze_phase_b_confirm.py --stage pilot   --embedder <...>

Primary endpoint: triangle area (docs/current/PHASE_B_THEME_COUNCIL.md section 12) per model, paired bootstrap over
questions. Q1: `topk` beats every baseline (95% CI lower bound > 0, both models). Q2: each partner mechanism layered on
`topk` beats `topk` (98.3% CI lower bound > 0, both models). Everything else is descriptive.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics.diversity import BGEEmbedder, compute_fourgram_repeat_frac, vendi_score
from src.metrics.h1_h2 import classify_sample_validity, compute_valid_pair_diversity
from src.metrics.trajectory import mask_tau_active_pre_eos

FAMILIES = ("dream", "llada")
K3 = np.sqrt(3) / 4
N_BOOT, SEED = 5000, 0
BASELINES = ("default", "on_on", "ltr_t1head", "semi_ar", "pa_default")
VARIANTS = ("topk_gate", "topk_noise", "topk_gate_noise")
ARMS = ("default", "raw_t1", "topk", *VARIANTS, "pa_default", "on_on", "ltr_t1head", "semi_ar")
MAX_FOREIGN, TRUNC_LEN, EARLY_POS = 0.01, 16, 32


def arm_dir(stage: str, family: str, arm: str) -> Path:
    r = ROOT / "results"
    if stage == "heldout":
        return r / "phase_b_confirm" / f"pbc_{family}_{arm}"
    reused = {  # pilot arms already run in the T=L/2 round
        "default": "entropy_default", "raw_t1": "entropy_t1", "topk": "entropy_topk",
        "on_on": "entropy_on_on", "ltr_t1head": "ltr_t1head",
    }
    if arm in reused:
        return r / "phase_b_half" / f"half_{family}_{reused[arm]}"
    return r / "phase_b_confirm_pilot" / f"pbp_{family}_{arm}"


def ref_dir(stage: str, family: str) -> Path:
    r = ROOT / "results"
    return r / "phase_b_confirm" / f"pbc_{family}_ref_ltr_L" if stage == "heldout" else r / "phase_b_stop_exact" / f"se_{family}_ltr_default"


def is_foreign(text: str) -> bool:
    return any(0x4E00 <= ord(c) <= 0x9FFF or 0xAC00 <= ord(c) <= 0xD7A3 or 0x0400 <= ord(c) <= 0x04FF for c in text)


def read_arm(run: Path, embedder) -> dict[str, dict]:
    stop = json.loads((run / "run_meta.json").read_text())["stop_token_ids"]
    with open(run / "predictions.jsonl", encoding="utf-8") as handle:  # not splitlines(): answers may hold U+2028
        rows = [json.loads(line) for line in handle if line.strip()]
    out = {}
    for row in rows:
        traj = np.load(run / "trajectories" / f"{row['id']}.npz")
        _, lengths = mask_tau_active_pre_eos(traj["gen_ids"], traj["unmask_steps"], stop_token_ids=stop)
        preds = row["predictions"]
        verdict = classify_sample_validity(preds, lengths.tolist())
        emb = embedder.encode(preds, batch_size=8, max_length=256)
        pair = compute_valid_pair_diversity(emb, verdict["clean_valid_mask"])
        cd = pair["conditional_dissimilarity"]
        ahead = []  # an EARLY stop (first stop token before position 32) committed while a position before it was masked
        # (trailing padding committed early is normal for confidence orders, so only stops that end a short answer count)
        for ids, steps in zip(traj["gen_ids"], traj["unmask_steps"]):
            first = next((j for j, t in enumerate(ids.tolist()) if t in stop), None)
            ahead.append(bool(first is not None and 0 < first < EARLY_POS and (steps[:first] > steps[first]).any()))
        clean = [i for i, ok in enumerate(verdict["clean_valid_mask"]) if ok]
        out[row["id"]] = {
            "trunc": float(np.mean(lengths < TRUNC_LEN)), "rep": float(compute_fourgram_repeat_frac(preds)),
            "cd": float(cd) if np.isfinite(cd) else 0.0, "vp": float(pair["valid_pair_diversity"]),
            "clean": float(np.mean(verdict["clean_valid_mask"])), "foreign": float(np.mean([is_foreign(p) for p in preds])),
            "sat": float(np.mean(lengths >= 120)), "med": float(np.median(lengths)), "len": float(np.mean(lengths)),
            "ahead": float(np.mean(ahead)), "_emb": emb[clean] if clean else emb[:0],
        }
    return out


def area_from(trunc: np.ndarray, rep: np.ndarray, cd: np.ndarray) -> np.ndarray:
    """Vectorised over the last axis of means; inputs are per-resample means."""
    s1 = 1.0 - trunc
    s2 = 1.0 - np.minimum(1.0, rep / 0.10)
    s3 = np.minimum(1.0, cd / 0.21)
    return K3 * (s1 * s2 + s2 * s3 + s3 * s1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("heldout", "pilot"), required=True)
    parser.add_argument("--embedder", default="BAAI/bge-m3")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    embedder = BGEEmbedder(args.embedder, device=args.device)
    rng = np.random.default_rng(SEED)
    verdict: dict = {"stage": args.stage, "families": {}}

    for family in FAMILIES:
        data = {a: read_arm(arm_dir(args.stage, family, a), embedder) for a in ARMS}
        ref = read_arm(ref_dir(args.stage, family), embedder)
        questions = sorted(set(ref).intersection(*[set(v) for v in data.values()]))
        short = [q for q in questions if ref[q]["med"] < TRUNC_LEN]
        keep = [q for q in questions if q not in short]
        print(f"\n== {family} [{args.stage}]: {len(questions)} questions, {len(short)} naturally short dropped, {len(keep)} kept")
        idx = rng.integers(0, len(keep), size=(N_BOOT, len(keep)))  # one resample shared by every arm (paired)
        col = {a: {m: np.array([data[a][q][m] for q in keep]) for m in ("trunc", "rep", "cd", "vp", "clean", "foreign", "len", "ahead")}
               for a in ARMS}
        point = {a: float(area_from(col[a]["trunc"].mean(), col[a]["rep"].mean(), col[a]["cd"].mean())) for a in ARMS}
        boot = {a: area_from(col[a]["trunc"][idx].mean(1), col[a]["rep"][idx].mean(1), col[a]["cd"][idx].mean(1)) for a in ARMS}
        sat_short = {a: float(np.mean([data[a][q]["sat"] for q in short])) if short else float("nan") for a in ARMS}

        print(f"  {'arm':16s} {'trunc':>6s} {'rep4':>6s} {'cdiss':>6s} {'AREA':>6s} {'95% CI':>15s} | {'foreign':>7s} {'sat/short':>9s} "
              f"{'VP':>6s} {'clean':>6s} {'len':>6s} {'eosEarly':>8s}")
        rows = {}
        for a in ARMS:
            lo, hi = np.percentile(boot[a], [2.5, 97.5])
            c = col[a]
            rows[a] = dict(area=point[a], ci=[float(lo), float(hi)], trunc=float(c["trunc"].mean()), rep4=float(c["rep"].mean()),
                           cdiss=float(c["cd"].mean()), foreign=float(c["foreign"].mean()), sat_short=sat_short[a],
                           valid_pair=float(c["vp"].mean()), clean_valid=float(c["clean"].mean()), length=float(c["len"].mean()),
                           eos_ahead=float(c["ahead"].mean()))
            print(f"  {a:16s} {c['trunc'].mean():6.3f} {c['rep'].mean():6.3f} {c['cd'].mean():6.3f} {point[a]:6.3f} "
                  f"[{lo:5.3f},{hi:5.3f}] | {c['foreign'].mean():7.3f} {sat_short[a]:9.3f} {c['vp'].mean():6.3f} "
                  f"{c['clean'].mean():6.3f} {c['len'].mean():6.1f} {c['ahead'].mean():8.3f}")

        def diff(a: str, b: str, level: float) -> dict:
            d = boot[a] - boot[b]
            lo, hi = np.percentile(d, [50 * (1 - level), 100 - 50 * (1 - level)])
            return dict(diff=point[a] - point[b], ci=[float(lo), float(hi)], level=level)

        q1 = {b: diff("topk", b, 0.95) for b in BASELINES}
        q2 = {v: diff(v, "topk", 1 - 0.05 / len(VARIANTS)) for v in VARIANTS}
        print("  Q1 area(topk) - baseline (95% CI):")
        for b, r in q1.items():
            print(f"    - {b:12s} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] {'ok' if r['ci'][0] > 0 else 'NOT shown'}")
        print("  Q2 area(variant) - area(topk) (98.3% CI):")
        for v, r in q2.items():
            guard = rows[v]["foreign"] <= MAX_FOREIGN
            print(f"    - {v:16s} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] "
                  f"{'adds area' if r['ci'][0] > 0 and guard else 'does not add'}{'' if guard else ' (foreign-script guard fails)'}")
        # matched-size Vendi among clean answers, topk minus other arm (descriptive)
        print("  VS_0.5 on clean answers, topk minus arm (matched m >= 4, descriptive):")
        vend = {}
        for b in ARMS:
            if b == "topk":
                continue
            diffs = []
            for q in keep:
                ea, eb = data["topk"][q]["_emb"], data[b][q]["_emb"]
                m = min(len(ea), len(eb))
                if m >= 4:
                    diffs.append(vendi_score(ea[:m], q=0.5) - vendi_score(eb[:m], q=0.5))
            vend[b] = dict(n=len(diffs), mean=float(np.mean(diffs)) if diffs else None)
            print(f"    - {b:16s} n={len(diffs):3d} " + (f"{np.mean(diffs):+.3f}" if diffs else "no matched question"))
        verdict["families"][family] = dict(questions=len(questions), short=len(short), kept=len(keep), arms=rows, q1=q1, q2=q2, vendi=vend)

    f = verdict["families"]
    verdict["Q1"] = all(f[m]["q1"][b]["ci"][0] > 0 for m in FAMILIES for b in BASELINES) and all(
        f[m]["arms"]["topk"]["foreign"] <= MAX_FOREIGN for m in FAMILIES)
    verdict["Q2"] = {v: all(f[m]["q2"][v]["ci"][0] > 0 and f[m]["arms"][v]["foreign"] <= MAX_FOREIGN for m in FAMILIES) for v in VARIANTS}
    print(f"\nQ1 (topk beats every baseline on both models): {'YES' if verdict['Q1'] else 'NO'}")
    for v, ok in verdict["Q2"].items():
        print(f"Q2 {v}: {'adds area on both models' if ok else 'not shown to add area'}")
    out = ROOT / "results" / ("phase_b_confirm" if args.stage == "heldout" else "phase_b_confirm_pilot") / "confirm_verdict.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
