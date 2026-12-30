# TWIG evidence checks and prospective timing study — Implementation plan

> **Execution scope for Claude or another coding assistant.** For subsequent implementation in the SPML workflow use `spml:ml-subagent-dev` task by task. This plan covers inference and analysis. No training is needed.

**Goal** — Determine which gains concern repetition, what checking finished answers adds and whether early commitment helps especially at the position where later answers diverge.

**Experiment directory** — `experiments/reach_dev/acl2027_revision/` (R). N denotes `experiments/reach_dev/pool/next/`. Other paths start at the repository root. Keep all archived runs immutable.

**Hypothesis** — When answers share an opening, moving position b earlier should help matched coverage more on those questions than moving the same position on their token-1 partners.

**Validation scope** — Deterministic CPU checks for metrics and manifests, followed by development smoke tests for any new inference and full scoring on the frozen design. The archived CoverageQA replay check is complete. Subtasks 2–7 are proposed.

**Evaluation design** — Score existing runs after full manifest validation. In any new inference job, check completeness and report progress and elapsed time every 50 batches. Save resumable records and evaluate after full collection with one scorer for both in-memory and archived data. Never select a variant or stop a study using interim test scores.

**Architecture** — Keep data preparation, generation and scoring separate. Freeze IDs, matching, cutoffs and exposures before decoding. The scorer alone needs answer sets. TWIG receives no diagnostic reference position. Record checksum, scorer version, matching convention, model revision, seeds and counts with every reported number.

## Shared scaffold

- **Available.** R/`check_replay.py`, R/`replay_summary.json`, `experiments/reach_dev/pool/scout_run/ket_qua_1card_2026-12-29/ket_qua_1card.tar.gz`, `data/frozen/coverageqa.jsonl`, `configs/split_manifest.json` and `src/metrics/knowledge.py`. N/`recheck.py` already defines the four-way interaction. The new check adds eligibility counts, token checks and label verification.
- **Required for the remaining archived analyses.** Locate `b200_twig9/ket_qua_twig/ket_qua_twig.tar.gz` or the equivalent final export. Retrieve `cells.jsonl`, `status.json`, `summary.json`, `package.sha256`, `timing.jsonl` and the matching package inputs `gold.json`, `questions.jsonl` and `stored.jsonl.gz`. Gold is intentionally excluded from the archive. The complete historical report also uses `stored_long.json` and `long_sims.jsonl`. This checkout contains the code and protocol, but I could not locate the final unified export and scorer inputs.
- **Check before launching jobs.** N/`rate/plan.py` specifies QAMPARI seed 1010 for EOSER, TAPS and TCT. Look for completed rows in `ket_qua_cham`. N/`blank/plan.py` covers SRD. Keep the manuscript's seed counts until records reconcile.
- **If only aggregates exist.** Recover protocol outcomes where possible. Mark paired estimates, leaf analyses and new intervals unavailable. Do not substitute older SCOUT or development runs for unified TWIG. Store local results in R/`outputs/` outside the submission. Share anonymous aggregates and scorer code as permitted.

### Statistical conventions

- D is the distinct accepted group count and n the number of correct drafts out of eight. Preserve group index 0. A null match means incorrect. Repeat CoverageQA with strict whole-alias matching if raw strings exist.
- For each pair of batches use m = min(nA,nB). R/`check_replay.py::rarefy` takes correct group IDs. N/`final/score.py::unlike` takes their multiplicities. Expected coverage equals the mean over all size-m subsets of correct drafts. The difference is zero if m < 2. Keep those observations in the full mean and report the fraction with m ≥ 2.
- For ordinary decoder comparisons average matched scores across all seed pairs within question, following Appendix D. Use identical seeds and passage order for interventions. Average seeds before questions. For pooled estimates average the two models within question or pair. Never count drafts or seeds as independent questions.
- Use 10,000 paired question or pair bootstrap resamples, 20,000 for replay, RNG seed 0, percentile 95% intervals. Label new analyses retrospective except a prospectively frozen study on unused prompts. State which secondary intervals are unadjusted. If claiming a family of wins, define it in advance and apply Holm correction. Inference is conditional on the tested models and seeds.

## Subtask 1 — Verify the archived replay · completed

Run from the repository root with Python and NumPy.

```bash
python3 -m experiments.reach_dev.acl2027_revision.check_replay
```

**Checks.** All 380 records matched the intended grid. The script verifies 12,160 group assignments from texts, equality of visible/hidden openings and equality of hidden suffix tokens. I separately compared the rarefaction function to exhaustive subset enumeration in 3,663 configurations.

**Contrast.** For each question, model and seed, take one minimum correct count across all four replays. Apply weights (+1, −1, −1, +1) in order early visible, late visible, early hidden, late hidden. This estimates how visibility changes the benefit of drawing early. Pairwise effects in the draft use their own minima.

**Verified results.** LLaDA +0.09492 [0.03404, 0.16335] and Dream +0.09274 [0.03276, 0.15583]. Eligibility is 108/190 and 97/190. Raw-count interactions are +0.253 and +0.311. Accuracy interactions are +0.46 [−5.20, 6.25] and +6.78 [2.30, 11.25] percentage points. The two controlled costs can interact. Avoid summing them or attributing a percentage of the full TWIG gain to each. Use Figure 2c and one appendix paragraph.

## Subtask 2 — Reconcile the locked evaluation · first priority

Use N/`unified/PREREG.md`, `unified/score.py::Data`, `final/score.py::Gold`, `final/data.py`, `rift/dataset.py` and the matching inputs. Proposed files are R/`audit_inputs.py`, R/`tests/test_inputs.py` and outputs `manifest.json` and `criteria.csv`.

1. Verify one record per model, set, method, question and seed after expanding nested TWIG drafts. The outer seed 0 identifies a shared tree. Inspect duplicate, missing, reused, truncated or failed rows before loading dictionaries.
2. Reproduce Table 2 to displayed precision. Check 496 IDs on `q`, 95 on `covtest`, two members per pair on `pairs`, and eight drafts per batch. Test duplicate IDs, missing seeds, alias group 0 and shuffled drafts. Verify tokens and scores on a deterministic sample.
3. Describe the earlier evaluation of predecessor versions and the development-based choice of the current variant. Preserve QAMPARI as primary and CoverageQA as secondary. Rebuild the 496 using the exclusion of previously used IDs and normalized questions in N/`rift/dataset.py`. Verify the four exclusions against the unfiltered 500 and supply reason codes. Cross-check the PopQA seed count. N/`unified/plan.py` lists two TWIG seeds, while Appendix D lists one.
4. Reconcile each criterion against `det_post`, `egi_paper`, `egi_check`, `openfirst` (SCOUT in this scorer), and report long-response criteria. Identify predecessor versions and describe the altered initialization and budget of EGI+check. Record the LLaDA accuracy miss even though its confidence interval spans zero. Include each result or explicit missing-data status in a compact appendix note.
5. Match the executed code to N/`branch.py`, `open/leaves.py::grow`, `table` and `unified/arms.py`. If unchanged, the nucleus is capped at 64 candidates, the batch size is min(16, remaining reads, open branches), and the clip is ±6.9. Use exp(6.9) in the finished/unfinished odds identity. The lower bound of 0.95 per step can fail if the retained tokens have less mass. Limit Proposition 1 to paths using the same cached distributions, conditioning, filtering and continuation. The actual TWIG law reweights raw mass and uses a different continuation.

## Subtask 3 — Match the timing interaction on 201 pairs · archived data

Add R/`pair_timing.py` and R/`tests/test_pair_timing.py`. Use the six arms in N/`final/plan.py::TIMES` and retain seeds explicitly. The raw contrast is in N/`final/score.py::times`. Join by `gold["pairs"][id]["pair"]`. Its `late` flag identifies a shared prefix regardless of the intervention.

1. Expect 402 questions × 2 models × 2 seeds × 6 arms = 9,648 records. Check seeds 1201 and 1301, b on both members, identical pre-b tokens across the b arms, and the same target token under early and hidden. Investigate any mismatch before interpreting the contrast.
2. Let L(group, position) be early-minus-late coverage. Compute [L(shared,b) − L(partner,b)] + [L(partner,1) − L(shared,1)] on raw D, accuracy, and matched D. Keep the two members together through all bootstrap resamples. Report each term, by model and pooled. Repeat with a common minimum across t1_early, t1_late, b_early and b_late within question. Report the eligible counts.
3. Test zero effect, a change only in the shared b arm, swapped pair members reversing the sign, and correctness changes with only one identity. Recover the raw +0.22 to rounding before interpreting any matched result.
4. Export `pair_timing.csv` and update Table A3. The b intervention also forces the preceding prefix. Emphasize the same-position comparison between partners. If the interval spans zero, leave the timing generalization open. The position sweep and CoverageQA replay remain separable findings.


## Subtask 4 — Separate first successes from additional answers · archived data

**Implementation.** Add R/`coverage_parts.py` and R/`tests/test_coverage_parts.py`. Read the scored `drafts` by model, question, arm and seed. Include TWIG, Det, EGI, TLC, EGI+check and the predecessor. Extend to the other methods once completeness is verified.

```python
def coverage_parts(hits):
    if len(hits) != 8:
        raise ValueError("Expected eight drafts")
    d = len({g for g in hits if g is not None})
    return dict(distinct=d, any_hit=int(d > 0), additional=max(d - 1, 0),
                zero=int(d == 0), one=int(d == 1), multiple=int(d > 1))
```

- Check [null] × 8, [0] × 8, two correct aliases scored as the same group, and [0,1,2] plus five misses. Assert D = any_hit + additional and zero + one + multiple = 1 per batch, and for the corresponding means.
- Aggregate per the shared conventions. Report paired changes for any hit, additional groups and multiple groups. The last quantity is a probability, while additional groups is a mean count. Do not present either as an accuracy-controlled effect. Show matching separately.
- Compare the main 496 to the same IDs with passages. Passage-conditioned results test answer selection with evidence supplied. Keep them separate from closed-book retrieval. On CoverageQA repeat for strict whole-alias matches and for all non-country prompts where possible. Give the number available under each scoring rule.
- Provide an **EIGHT vs FORTY** check. Per question, average five TWIG batches of eight, subtract the distinct count in the union of the five Det batches, then bootstrap questions. Do not count aliases twice. Verify +0.33 and +0.83 to rounding. Show the same K=40 comparison against EGI (3.24 vs 3.06 and 3.78 vs 3.65 in EGI's favor). These are output-count comparisons.
- Export `coverage_parts.csv` and `draft_curve.csv`. If only first hits improve on QAMPARI, state that directly. If additional groups also improve, quantify the increment. Preserve the matched estimate against EGI even if it remains close to zero.

## Subtask 5 — Compare two laws on exactly the same finished leaves · archived data

**Implementation.** Add R/`leaf_control.py` and R/`tests/test_leaf_control.py`. Read `finished` from the current `twig` row in N/`unified/arms.py::twig`. Each entry is text, rounded log probability and the model's check score. Empty trees are ineligible for this conditional analysis and retain their real fallback in end-to-end comparisons.

```python
from collections import defaultdict
import numpy as np

def finished_metrics(finished, match, use_check):
    if not finished:
        return None
    x = np.array([p + (np.clip(s, -6.9, 6.9) if use_check else 0.)
                  for text, p, s in finished], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite score")
    w = np.exp(x - x.max())
    groups = defaultdict(float)
    for (text, _, _), weight in zip(finished, w / w.sum()):
        g = match(text)
        if g is not None:
            groups[g] += weight
    return 100 * sum(groups.values()), sum(1 - (1-min(1., p))**8 for p in groups.values())
```

- Bind `match` to the frozen dataset and question scorer. Include wrong answers in normalization. Never use the reference to select leaves. Normalize at leaf level, then sum their weights over accepted aliases. Keep the same text normalization in both laws.
- Compare the two finite distributions' expected metrics on the same finished support. Use the same question bootstrap. Mark results approximate to stored precision because the log probabilities were rounded. A separate full-law comparison would mix in unfinished continuations. Report the share of mass on finished answers from `ended` for context.
- Check that a constant check score leaves both laws identical, a single correct group of total mass 0.5 yields 50% and 255/256 expected answers, duplicate spellings merge after matching, and all-wrong leaves yield zeros. Validate the empty-tree count against Appendix A.1. Pass the question-specific result differences, with missing counts, to `leaf_control.csv`.
- **Interpretation.** An accuracy improvement alongside lower coverage is a trade-off. A flat QAMPARI result favors an explanation based on filtering unfinished leaves. A benefit among completed candidates supports a ranking effect only for the evaluated distribution. A probability of Yes divided by a probability of No is a model score, not calibrated correctness.

## Subtask 6 — One prospective replication if the data permit

**Implementation.** Proposed R/`fresh_pairs.py`, `run_timing.py`, `tests/test_fresh_pairs.py`. Reuse N/`final/arms.py::timed` and the matching, passage and tokenization conventions of `experiments/reach_dev/pool/scout_run/order.py`, `scout_run/passages.py` and the original pair builder. Keep the prior pair IDs out of the new set. New QAMPARI raw files and the model environment are required.

1. Freeze the eligible IDs, answer-overlap exclusions, matches without replacement, ordering, passage truncation, seeds (proposed 2303 and 2411 after verifying they are unused), model revisions, score, analysis and stop rule before generating test outputs. Use a deterministic assignment maximizing pair count within the constraints on page 7. Confirm b from the reference tokens for each model and transfer that position to its partner. Reserve the reference position for the diagnostic. TWIG runs independently of b.
2. Inspect paired variability from subtask 3. For a planning target of 0.05 answers of 95% interval half-width, a rough size is ceil((1.96 × old pair SD / 0.05)²). State the chosen target and achievable precision before the run. Cap at 200 pairs unless a different budget is agreed before decoding. If eligibility yields too few or the prior usage history is incomplete, label this exploratory or use the fallback. Increasing seeds cannot create new questions.
3. Use b_early and b_late with all other schedule details held constant. Verify pre-b IDs, position and timing in the logs. Score all eligible prompts, keeping misses and empty answers. Compute the primary interaction L(shared,b) − L(partner,b), report its components, point estimates by model and pooled paired interval. At 200 pairs expect 3,200 eight-draft batches. The complete four-arm extension is 6,400. Freeze which variant will be run before seeing outcomes.
4. **Fallback for limited time.** Use the same 95 CoverageQA prompts and two original forced-timing seeds after checking their IDs. Compare ranking positions before vs after nucleus truncation with token sampling fixed at T=0.6, top-p 0.95. Force first vs last under both rules. Verify the fixed position, pre/post score vectors and identical sampling code on a development prompt. Record tied maxima. Compare early-minus-late matched effects and their paired difference. Add 760 batches if the original post-truncation arms are reusable, 1,520 otherwise. This tests sensitivity of forced timing to ranking choices. If a claim concerns spontaneous delay, also collect unforced schedules or limit the claim to forced schedules.
5. If computational efficiency is a headline, measure matched operating points on identical prompts and hardware, randomized run order, fixed warm-up and batching, and include search, checks and continuation. Report median and tail latency plus sequence and token evaluations. Otherwise keep the existing costs and avoid translating eight versus forty into a speedup.

**Claim rules.** A positive pooled interval with concordant model directions supports the scoped prediction. Mixed signs require model-specific discussion. If the interval spans zero, report uncertainty. If reversed, describe the failure and narrow the mechanism claim. Do not search subgroups for a replacement primary result.

## Subtask 7 — Compile the evidence into the paper [INTEGRATION]

**Inputs.** All available verified outputs above, the locked protocols and `overleaf_paper/Diffusion_collapse.pdf`. Work from the active inputs of `overleaf_paper/main.tex` only. The similarly named older sections and standalone table files do not all feed this PDF.

- [ ] Map each number to a source, split, run ID, metric, denominator, interval, and whether it was specified before results. Separate diagnostic reference access from deployment. Record all planned or attempted controls with outcomes and failure reasons.
- [ ] Edit `sections/3_tracing.tex` first. Relocate the ranking diagnostic to `sections/4_method.tex`. Then streamline `sections/5_experiments.tex` and `sections/appendix.tex`. Replace the three equal claims in `sections/1_introduction.tex`, tighten `sections/2_related_work.tex` and write the conclusion in `sections/6_conclusion.tex`. The active abstract lives inside `main.tex`.
- [ ] Make the first two figures self-contained at final print scale. Keep all three data conditions distinct in captions (closed book, with passages and training pairs). Use visible symbols as well as color, and retain the selected-example disclosure.
- [ ] Test deterministic fixtures, then a paired two-question dry run with both checkpoints if launching inference. Compare the saved and in-memory scorer, verify resumed runs give unique keys and confirm no gold reaches the decoder. Stop on invalid shapes, missing checkpoints, failed restores, nonfinite scores or a changed split. Record failed samples separately. Full scoring requires a validated manifest.
- [ ] Recompile in the paper's normal LaTeX environment. Check references, page count through the conclusion, figures and the anonymous package. Verify the actual instructions and seeds, exact candidate limit, clipping and fallback rule against the shipped code. Check all supplementary paths on a clean machine.
- [ ] Ask an uninvolved reader to state the mechanism, name the tested intervention, identify the primary dataset, distinguish output count from compute and give a setting where TWIG loses. If one answer requires finding an appendix table, move one sentence into the main text.

**Stop rule.** Complete the rewrite with the evidence actually available. If the final archives remain unavailable, distinguish manuscript-reported comparisons from verified replay results and leave unsupported mechanistic extensions out. A clean empirical paper can stand without a new theorem or additional benchmark suite.
