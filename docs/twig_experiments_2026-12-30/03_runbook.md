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
expected = set(product(p["models"], ids, p["datasets"]["covtest"]["seeds"],
                       ["lead", "egi_paper", "det_post"]))
seen = set()
with gzip.open(archive, "rt") as f:
    for row in map(json.loads, f):
        key = tuple(row[k] for k in ("model", "id", "seed", "arm"))
        if row["data"] == "covtest" and key in expected:
            assert key not in seen and len(row["texts"]) == p["K"]
            seen.add(key)
assert seen == expected and len(seen) == 2850
print(total, "new batches,", total * p["K"], "new drafts,", len(seen), "archived pools")
PY
```

Expect **2,934 new batches, 23,472 new drafts and 2,850 archived pools**. This is an inventory check. Verify prompt hashes, scoring and seed provenance before actual reuse.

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

## Task 5 — Run, time and audit the full comparison [INTEGRATION]

**Role** — Assemble `inputs.py`, `prefix.py`, `verify.py`, `metrics.py`, `diagnostics.py`, `robustness.py` and `report.py` into `controls/run.py`. Test whether TWIG retains either primary advantage over warm Prefix and measure the cost of delivering eight answers.

1. Start with `tests/test_run.py`. Use two synthetic questions, two seeds and a fake generator and checker. Force an interruption, then resume from saved outputs. Require unique keys, identical final estimates and a rejected restore when the config digest changes. Fail on a partial row, invalid dimensions, missing checkpoint, missing checker score or nonfinite value. Run the test before and after wiring the stages.
2. Save atomic per-batch results and a checkpoint manifest. Separate model jobs from offline scoring. Log stage start, every 50 batches and stage end with counts, elapsed time, throughput, retries, model rows and peak memory. Set a stall warning based on development timings, record failed keys and exit with an incomplete status if progress cannot resume. Resume only verified keys under the same protocol, input and code hashes. Never discard hard questions or silently switch precision.
3. **L0** — Review the assembled paths for gold leakage, split overlap, unintended overrides, broken masks, incorrect RNG, hooks surviving an exception, and counters that exclude verification. Run the complete CPU tests.
4. **L1** — Use two labeled development prompts outside both evaluation sets on each checkpoint, targeting about five minutes of inference after loading. Exercise native Prefix, 0.6 passthrough, warm Prefix, verification, neutral and checked laws, TWIG and both evaluator entry points. Check 8 drafts per arm, exact passthrough, finite probabilities, correct effective settings, successful resume and consistent costs. Record measured values. No minimum accuracy on two examples. Stop and diagnose a failed check before test inference.
5. **Time the alternatives.** In `controls/benchmark.py` use the [24 clock prompts](../../experiments/reach_dev/pool/next/final/data.py), seed 909, two warmups per arm and three measured repetitions per prompt. Interleave arms in deterministic shuffled order. Use one worker per GPU, no competing jobs or MPS, synchronized timing, fixed precision, same device class and common inclusion of prompt handling through delivery. Time TWIG, A13 sampled paths, Prefix at both temperatures and EGI, including versions with the new check for each Prefix and EGI. Charge each request separately, including search, verification, resampling and continuation. Report median and p90 seconds, forward calls, sequence rows by stage, peak memory and hardware. Separate these development timings from test-set row counts.
6. **Estimate the full budget.** Warm Prefix costs nominally 2,934 × 8 × 32 = **751,104 model sequence rows**. Checking adds up to 23,472 rows per complete proposal source, or 70,416 for all three before deduplication. This excludes smoke tests, development timing and any missing comparator replications. Record a GPU-hour forecast by summing planned batch counts times mean measured seconds for each model and stage, then dividing by 3,600. Distinguish actual incremental checking time on stored candidates from the standalone cost of generating and checking them.
7. **Run the complete grid.** Validate all planned keys before scoring a block. Score all verified blocks, record missing ones and compare restored versus in-memory results. Produce a cost curve with measured eight-proposal results and separately marked estimates for four and sixteen proposals. For warm Prefix, charge nominally 32 × M generation rows plus up to M checking rows. Use arm-specific counters for other policies. Actual saved eight-draft jobs still cost their full amount. Report that the four-proposal estimate assumes proportional generation cost. No wall-time extrapolation from those derived pools. Identify cheaper alternatives on each metric and avoid a compute-matched claim where budgets do not overlap.
8. **Close the study.** Save the configuration digest, tests, actual smoke metrics, timing, full run counts, deviations, failures and two primary decisions to `run_report.md`. Record each completed component with its tests in a separate implementation commit when using version control. Exclude raw prompts, model files and generated outputs from code commits.

## Commands after implementation

These commands define the CLI to build in task 5. Run each stage only after checking the preceding result. Use a fresh run ID for a protocol change. Keep the same ID for a verified resume. The inventory stage reads a local source map supplied via `--sources` and writes the manifest. Later stages load the corresponding run directory and receive only the inputs needed for that stage.

```bash
python3 -m pytest experiments/reach_dev/acl2027_revision/tests -q
runner=experiments.reach_dev.acl2027_revision.controls.run
plan=docs/twig_experiments_2026-12-30/protocol.json
python3 -m "$runner" inventory --plan "$plan" --run-id review01 --sources "$HOME/twig-sources.json"
python3 -m "$runner" smoke --plan "$plan" --run-id review01 --dev-count 2
python3 -m "$runner" benchmark --plan "$plan" --run-id review01
python3 -m "$runner" generate --plan "$plan" --run-id review01 --resume
python3 -m "$runner" verify --plan "$plan" --run-id review01 --resume
python3 -m "$runner" evaluate --plan "$plan" --run-id review01 --full --restore
```

By default `generate` runs only warm Prefix on verified inputs. If inventory flags an essential comparator for replication, implement `generate --replicate MODEL,SET,ARM` with the same plan, run ID and resume flags. Use this option once per missing block after the development checks and budget estimate. Write each replication separately and validate it before joining. Never replace an archived result silently.

## Acceptance and handoff

| Output | Decision it supports |
|---|---|
| `main.csv`, `paired.csv` | Show warm Prefix beside original Prefix, TWIG and the strongest alternatives. Include both primary decisions and model-specific uncertainty. |
| `first_hits.csv`, `eligibility.csv` | Quantify how often a user gets a second answer and how often matched coverage can detect repetition. |
| `verifier.csv`, `finished.csv` | Separate resampling, verification and the contribution of ranking on fixed finished candidates. |
| `timing_pairs.csv`, `replay.csv` | Decide whether timing evidence extends beyond the opening, with limits for missing or inconclusive analyses. |
| `robustness.csv` | Show all topic, seed and scoring sensitivity results, including missing blocks. |
| `cost.csv`, `manifest.json`, `run_report.md` | Document costs, provenance and which comparisons can be reproduced. |

**Stopping rule.** Completion means a reproducible answer to the available contrasts, regardless of direction. A null or unfavorable result changes the paper’s claim. It does not trigger a new hyperparameter sweep. Revisit a fresh timing study only if a broader causal claim remains essential after this round.


**Independent review.** In a fresh process, the second author reruns the restore command using the same manifest and compares per-question metrics and pooled intervals with the recorded run. Verify that 97.5% intervals use quantiles 0.0125 and 0.9875. Check at least one nontrivial matched-count example by hand. Record the reviewer, digest, discrepancies and final disposition of each comparison in `run_report.md`. Archive the complete run separately from the code commit.
