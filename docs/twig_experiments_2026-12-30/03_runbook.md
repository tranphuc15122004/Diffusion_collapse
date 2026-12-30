# 03 · Execution and independent verification

[Study design](README.md) · [Implementation](01_implementation.md) · [Analysis](02_analysis.md) · [Protocol](protocol.json)

## Preflight available now

Run the following from the repository root using Python 3.10+ and the standard library. This verifies the planned grid and checks which archived inputs are tracked. It does not download models or score any test predictions.

```bash
git rev-parse HEAD
sha256sum docs/twig_experiments_2026-12-30/protocol.json
python3 - <<'PY'
import gzip, json, subprocess
from collections import Counter
from itertools import product
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_text())

p = read("docs/twig_experiments_2026-12-30/protocol.json")
ids = read("configs/split_manifest.json")["splits"]["coverageqa"]["test_unseen"]
gold = {r["id"]: r for r in map(json.loads, open("data/frozen/coverageqa.jsonl"))}
assert len(set(ids)) == len(ids) == p["datasets"]["covtest"]["questions"]
assert Counter(gold[i]["category"] for i in ids) == p["sensitivity"]["topic_counts"]
total = 0
for block in p["datasets"].values():
    n = len(p["models"]) * block["questions"] * len(set(block["seeds"]))
    assert n == block["batches_per_generator"]
    total += n
assert total == 2934 and total * p["K"] == 23472
pool = Path("experiments/reach_dev/pool")
archive = pool / "lfcode/night/b200/gop/cells_slim.jsonl.gz"
replay = pool / "scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz"
subprocess.run(["git", "ls-files", "--error-unmatch", archive, replay], check=True)
assert replay.is_file()
b = p["benchmark"]
batches = len(p["models"]) * len(b["arms"]) * (b["warmups"] + b["count"] * b["repetitions"])
assert batches == b["expected_batches"] == 392
expected = set(product(p["models"], ids, p["datasets"]["covtest"]["seeds"],
                       ["lead", "egi_paper", "det_post"]))
extra = p["archived_checks"]
aux = set(product(p["models"], ids, p["datasets"]["covtest"]["seeds"], extra["covtest_full_seeds"]))
for arm, seeds in extra["covtest_two_seeds"].items():
    aux.update(product(p["models"], ids, seeds, [arm]))
fail = json.loads((pool / "lfcode/night/b200/goc/failed.json").read_text())
failed = {k for k in fail if k.startswith("dream|covtest|")
          and k.split("|")[2] in extra["dream_failed_batches"]}
assert Counter(k.split("|")[2] for k in failed) == extra["dream_failed_batches"]
seen = set()
with gzip.open(archive, "rt") as f:
    for row in map(json.loads, f):
        key = tuple(row[k] for k in ("model", "id", "seed", "arm"))
        raw_key = "|".join(str(row[k]) for k in ("model", "data", "arm", "seed", "id"))
        assert raw_key not in failed
        if row["data"] == "covtest" and (key in expected or key in aux):
            assert key not in seen and len(row["texts"]) == p["K"]
            seen.add(key)
assert seen == expected | aux and len(expected) == 2850 and len(aux) == 4180
print(total, "new batches,", total * p["K"], "new drafts,", batches, "timing batches")
print(len(expected), "reference pools,", len(aux), "auxiliary pools,", len(failed), "failed batches")
PY
```

Expect **2,934 new batches, 23,472 new drafts, 392 timing batches, 2,850 reference pools, 4,180 auxiliary pools and 15 failed batches**. This checks the tracked snapshot. Confirm prompt hashes, model revisions, scoring and seed provenance before reuse.

With NumPy installed, run the [existing audit](../../experiments/reach_dev/acl2027_revision/check_replay.py) from the repository root.

```bash
python3 -m experiments.reach_dev.acl2027_revision.check_replay
```

It checks the 380 replay records and prints same-seed comparisons and the shared-count interaction. Expect 190 batches per model and 108/97 eligible LLaDA/Dream batches in `common_four`. The [additional analyses](02_analysis.md#reconstruction-details) remain implementation tasks.

## Prepare the host and inputs

- Record the code revision, protocol digest, GPU type, driver, package versions and model paths. Use the repository’s [server environment record](../../server_requirements.txt) and [model revisions](../../experiments/reach_dev/pool/lfcode/b200_plan.py) as references. Both frozen checkpoints must run BF16. Check disk capacity for model weights, restored packages and atomic outputs before inference.
- Locate the [unified package](../../experiments/reach_dev/pool/next/unified/B200.md) and [Prefix control package](../../experiments/reach_dev/pool/next/control/B200.md) on the original run host. The old launch scripts run historical campaigns. Use their documentation to locate inputs and results. Follow [recovery rules](01_implementation.md#input-inventory) for missing artifacts.
- Prepare `$HOME/twig-sources.json` locally using the schema below. Replace example paths with local absolute paths. Use null for unavailable sources and record the fallback in the inventory. Treat gold and stored answer IDs as evaluator-only. Keep credentials, paths specific to the host, weights, raw drafts and generated results out of Git.

```json
{
  "models": {"llada": "/models/llada", "dream": "/models/dream"},
  "unified_inputs": "/runs/b200_twig9",
  "unified_results": "/runs/b200_twig9/ket_qua_twig/ket_qua_twig.tar.gz",
  "prefix_results": "/runs/b200_doi_chung/ket_qua_doi_chung/ket_qua_doi_chung.tar.gz",
  "qampari_raw": null,
  "supplemental_results": []
}
```

## Reuse the B200 workers

Build the follow-up under `experiments/reach_dev/acl2027_revision/controls/` using the existing short-answer execution path. Keep scoring and host-specific source maps outside worker inputs. The historical control package launches different experiments. Do not start its old `run_all.sh` for this study.

| Existing component | Adaptation |
|---|---|
| [Plan](../../experiments/reach_dev/pool/next/control/plan.py) and [worker](../../experiments/reach_dev/pool/next/control/b200_work.py) | Keep the worker protocol. Plan distinct generation and verification blocks with unambiguous arm IDs, e.g. `check_egi_paper`. Pass `[data, arm, seed, id]` to a worker for one model. Resolve each check from its verified text pool. Use development prompts for smoke tests. |
| [Scheduler](../../experiments/reach_dev/pool/next/control/run.py) and [B200 engine](../../experiments/reach_dev/pool/lfcode/b200.py) | Reuse `b200.Run`, its resume logic and `watch`. Set `b200.HERE` to the new package so it launches the correct `b200_work`. Use only the two pinned checkpoints. Omit the long-answer similarity model and scoring pass. |
| [Bundle](../../experiments/reach_dev/pool/next/control/bundle.py) and [MPS launcher](../../experiments/reach_dev/pool/next/orders/bundle.py#L19) | Reuse packaging and launch conventions. Build a fresh allowlist of code, protocol and sanitized inputs for each stage. The old builder requires the historical TWIG tarball and filters out CoverageQA. Replace those assumptions. Include development prompts separately. Verify checksums and exclude raw labels, stored hits, gold, source maps and host paths. |
| [Packer](../../experiments/reach_dev/pool/next/control/pack.py) | Keep native `cells.jsonl`, logs, failed keys and stage-specific status. Validate duplicate keys before the packer reduces them to a set. Normalize `data` to `set` and export the [handoff files](01_implementation.md#data-contract-between-tasks) once per verified stage. |

**Worker settings.** For generation and verification, use allocated cards only. The two-card example below requests up to seven workers per B200. Cap concurrency by measured peak memory, available CPU cores and free GPU memory. Validate a single worker first. Reuse the launcher’s MPS startup and cleanup logic in the new wrapper. Setting `MPS=1` alone does not start the daemon. If unavailable or memory is tight, resume with `WORKERS=1 MPS=0`. Never stop another job’s MPS daemon. Use one isolated worker with MPS off for timing.

## Task 5 — Run, time and audit the full comparison [INTEGRATION]

1. **Test recovery.** Use two synthetic questions, two seeds and a fake generator and checker. Interrupt after a completed cell. Verify that resume gives identical scores, rejects a changed manifest and runs only missing keys. Reject conflicting duplicates, partial records, missing checkpoints, invalid shapes and nonfinite scores. Preserve the last good checkpoint.
2. **Log progress.** Save complete rows and report stage start, every 50 batches and stage end. Record counts, elapsed seconds, throughput, retries, rows, calls, memory and failures. The watchdog default is 900 seconds. Verify reassigned keys before packing. Stop if required keys remain missing. Isolate failures and preserve unsuccessful attempts.
3. **L0 checks.** Run CPU tests. Inspect the actual worker package for answer leakage, split overlap, incorrect temperature overrides and stale bindings. Ensure both model-specific adapters enter the two-draft chunk path.
4. **L1 development smoke.** On both checkpoints run the first two clock prompts, seed 909, targeting about five minutes after loading. Test native Prefix, 0.6 passthrough, global warming, [first-12 warming](01_implementation.md#development-diagnostic-and-tests), neutral and checked resampling, and TWIG. Use synthetic labels for scorer plumbing if clock prompts lack gold. Verify exact passthrough, eight outputs, settings, finite probabilities, counters, resume and evaluation after restore. Resolve any invariant failure before launching test inference.
5. **Benchmark four arms.** Use [24 clock prompts](../../experiments/reach_dev/pool/next/final/data.py), seed 909, on each model. For TWIG, original Prefix, warm Prefix and checked warm Prefix, run one excluded warmup **per model and arm**, then two measured repetitions per prompt. Total = 2 × 4 × (1 + 24 × 2) = **392 batches**, including eight warmups. Interleave arms deterministically. Synchronize CUDA, use equivalent hardware and time prompt handling through delivery. For checked warm Prefix include generating proposals, checking, and actually selecting eight answers. Charge all search and continuation work for TWIG. Record checker-only time separately. Report median, p90, calls, rows by stage and peak memory. Keep historical timings separate.
6. **Forecast cost.** Nominal warm generation uses 2,934 × 8 × 32 = 751,104 sequence rows. Budget up to 23,472 verification rows per source, 70,416 across three sources before deduplication. Exclude smoke, timing and comparator replications from that count. Estimate wall time per model and stage using observed throughput under the chosen worker settings. Sum active card-hours separately. Update the forecast after the first progress report without inspecting test metrics.
7. **Run the complete grid.** Validate all planned keys before scoring a block. Score all verified blocks, record missing ones and compare restored versus in-memory results. Produce a cost curve with measured eight-proposal results and separately marked estimates for four and sixteen proposals. For warm Prefix, charge nominally 32 × M generation rows plus up to M checking rows. Use arm-specific counters for other policies. Actual saved eight-draft jobs still cost their full amount. Report that the four-proposal estimate assumes proportional generation cost. No wall-time extrapolation from those derived pools. Identify cheaper alternatives on each metric and avoid a compute-matched claim where budgets do not overlap.
8. **Close the study.** Save the configuration digest, tests, actual smoke metrics, timing, full run counts, deviations, failures and two primary decisions to `run_report.md`. Record each completed component with its tests in a separate implementation commit when using version control. Exclude raw prompts, model files and generated outputs from code commits.

## Commands after implementation

The following commands specify the interfaces to implement. Only the preflight and replay audit above run today. Run from the repository root and inspect each stage before continuing. Use one ID for verified resumes and a new ID for a changed protocol. Use the local source map only for offline inventory. Supply workers with sanitized inputs and locally resolved checkpoint paths.

```bash
set -e
python3 -m pytest experiments/reach_dev/acl2027_revision/tests -q
offline=experiments.reach_dev.acl2027_revision.analysis
runner=experiments.reach_dev.acl2027_revision.controls.run
plan=docs/twig_experiments_2026-12-30/protocol.json
args=(--plan "$plan" --run-id review01)
python3 -m "$offline" inventory "${args[@]}" --sources "$HOME/twig-sources.json"
GPUS=0 WORKERS=1 MPS=0 python3 -m "$runner" smoke "${args[@]}" --dev-count 2
GPUS=0 WORKERS=1 MPS=0 python3 -m "$runner" benchmark "${args[@]}"
GPUS=0,1 WORKERS=7 MPS=1 STUCK=900 python3 -m "$runner" generate "${args[@]}" --resume
GPUS=0,1 WORKERS=7 MPS=1 STUCK=900 python3 -m "$runner" verify "${args[@]}" --resume
python3 -m "$offline" evaluate "${args[@]}" --full --restore
```

By default `generate` runs only warm Prefix on verified inputs. If inventory flags an essential comparator for replication, implement `generate --replicate MODEL,SET,ARM` with the same plan, run ID and resume flags. Use this option once per missing block after the development checks and budget estimate. Write each replication separately and validate it before joining. Never replace an archived result silently.

## Acceptance and handoff

| Output | Decision it supports |
|---|---|
| `main.csv`, `paired.csv` | Show warm Prefix beside original Prefix, TWIG and the strongest alternatives. Include both primary decisions and model-specific uncertainty. |
| `first_hits.csv`, `eligibility.csv` | Quantify how often a user gets a second answer and how often matched coverage can detect repetition. |
| `verifier.csv`, `finished.csv` | Separate resampling, verification and the contribution of ranking on fixed finished candidates. |
| `timing_pairs.csv`, `replay.csv` | Decide whether timing evidence extends beyond the opening, with limits for missing or inconclusive analyses. |
| `selection16.csv`, `search_pools.csv` | Assess selection without replacement and record candidate counts with their costs. |
| `replay_stops.csv`, `openings.csv`, `failures.csv` | Document donor suffixes, archived opening controls and the zero-credit failure sensitivity. |
| `robustness.csv` | Show all topic, seed and scoring sensitivity results, including missing blocks. |
| `cost.csv`, `manifest.json`, `run_report.md` | Document costs, provenance and which comparisons can be reproduced. |

**Stopping rule.** Completion means a reproducible answer to the available contrasts, regardless of direction. A null or unfavorable result changes the paper’s claim. It does not trigger a new hyperparameter sweep. Revisit a fresh timing study only if a broader causal claim remains essential after this round.

**Independent review.** In a fresh process, the second author reruns the restore command using the same manifest and compares per-question metrics and pooled intervals with the recorded run. Verify that 97.5% intervals use quantiles 0.0125 and 0.9875. Check at least one nontrivial matched-count example by hand. Record the reviewer, digest, discrepancies and final disposition of each comparison in `run_report.md`. Archive the complete run separately from the code commit.
