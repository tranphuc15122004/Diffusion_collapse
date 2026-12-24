# Extending LFstart2 (written before the run, 2026-12-23)

**Why.** LFstart2 keeps the partner's three locks (token law, independent draws, no extra forward) but only ties M3 and TLC. 412 order-only settings were already tried on these questions, so its schedule is not tuned again.
What is left is how the first token is drawn once the order has given it a chance. Two parts worked separately on few-shot runs: spreading the eight draws (HeadStrat, +.15 groups at equal accuracy) and the
self-verdict (q^0.5 x P(yes), +.29 groups on M3). Replay on LFstart2 logs (`offline/lf2_combo.py`, seeds 1414/1515): host 65.9 / 1.55 groups; strat 65.9 / 1.61; verdict 65.5 / 1.77; **both 65.5 / 1.91**.
The replay uses the same 50 questions that suggested the parts. Neither part has been run with the chat prompt, where the verdict signal is weaker (AUC .645 against .74).

**Arms** (LLaDA-8B-Instruct BF16, chat prompt, 50 dev/val questions, 8 draws, new seeds 9393 and 9494, 800 cells, Modal A100). All `lf_*` arms use LFstart2's order unchanged.

| Arm | First-token law | Draws | Locks kept |
|---|---|---|---|
| lfstart2 | q | independent | all three |
| lf_strat | q | stratified | token law, no extra forward |
| lf_v | q^0.5 x P(yes) | independent | independent draws |
| **lf_vs (primary)** | q^0.5 x P(yes) | stratified | none of the three |
| lf_ss | q^0.5, no verdict | stratified | control for the verdict |
| m3, det, tlc_off32 (authors' TLC code) | | | references |

**Criteria** (paired by question, seeds averaged, bootstrap 95% CI)
- L1: lf_vs - lfstart2: groups CI > 0 and accuracy point estimate >= -1.
- L2: lf_vs - lf_ss: accuracy CI > 0 and groups point estimate >= -0.05 (the verdict does the work, not the flattening).
- L3: lf_vs - tlc_off32: Recall@8 CI > 0 and accuracy point estimate >= 0.
- L4: lf_vs - m3: groups CI > 0 and accuracy point estimate >= -1.
- S1: lf_strat - lfstart2: groups CI > 0 (accuracy is equal in expectation by construction).
Descriptive: lfstart2 - m3, lfstart2 - det, equal-hit for every pair, dev and val apart, verdict rows and time.

**Decision.** L1 and L2 met: lf_vs is the extended method; next step is new questions and Dream. L2 fails: the verdict is dropped here; lf_strat stays if S1 holds. L1 and S1 both fail: LFstart2 stays as it is.
No constant is changed after this run. test_unseen is not used. Scores are read only when all 800 cells are done.

**Prediction.** L1 and L4 met; S1 unsure (small effect, two seeds); L2 unsure (weaker signal in chat); L3 met on recall, accuracy side unsure.
ef7c77a2e05ef47ea7a43123828fcd84531d4b912b39cc912f03b6c5778967d7  experiments/reach_dev/pool/lf2plus/head.py
96aedd8d50e228e7fbffce67a1fa93594ea36c156efd189719a789ddb848bc16  experiments/reach_dev/pool/lf2plus/run_lf2.py
3b759b34a1f5d33ef2f8b7ba5331d619109ede1f8cf90f221f9f3ff5cabb4e13  experiments/reach_dev/pool/lf2plus/lf2_job.py
5e397c1b6435affcd03075d85e54e7e66b8a917872c11d9e1a755bb70f91470c  experiments/reach_dev/pool/m3plus/verdict.py
635b8d65a42a58c99b30fc074b49c487689a00c8643a51b6710813ecd1f4e3fc  experiments/reach_dev/pool/lf2plus/analyze.py

## Result, chat prompt (2026-12-23, 800/800 cells, no errors, read after all were done)
| Arm | Acc | Recall@8 | Groups |
|---|---|---|---|
| **lf_vs** | 62.00 | **10.49** | **1.94** |
| lf_ss, no verdict | 60.50 | 10.40 | 1.94 |
| lf_strat | 62.38 | 9.20 | 1.64 |
| lf_v | 60.12 | 9.25 | 1.63 |
| lfstart2 | 60.88 | 8.71 | 1.54 |
| m3 | 60.88 | 7.61 | 1.31 |
| tlc_off32 | 61.12 | 7.72 | 1.23 |
| det | 57.50 | 6.11 | 1.03 |

- **L1 met:** lf_vs - lfstart2: groups +.40 [.24, .56], accuracy +1.12 [-1.00, 3.25].
- **L2 NOT met, narrowly:** lf_vs - lf_ss: accuracy +1.50 [-0.12, 3.25], groups .00. In chat the gain comes from flattening plus stratifying; the verdict is not shown to help.
- **L3 met:** - tlc_off32: recall +2.77 [1.83, 3.74], accuracy +.88 [-2.62, 4.38]. **L4 met:** - m3: groups +.63 [.41, .86], accuracy +1.12 [-1.62, 3.88].
- **S1 NOT met, narrowly:** lf_strat - lfstart2: groups +.10 [-.01, .21]. Its accuracy gain +1.50 [.12, 2.88] is chance: stratifying cannot change expected accuracy. A CI just above 0 at this size is therefore weak evidence.
- A3 holds in chat: lf_vs - det accuracy +4.50 [.38, 9.38].
- lfstart2 - m3 (descriptive): recall +1.10 [.10, 2.09], groups +.23 [.08, .40], accuracy .00 [-2.38, 2.50].
By the locked rule the verdict is dropped for the chat prompt unless new evidence comes; lf_vs is not yet "the extended method" (needs L1 and L2 in both prompts).
Against the partner's baselines (`vs_official.py`, 30 DEV questions, descriptive): recall above DAEDAL, EOSER, SRD, TCT, TLC with CI > 0 at no lower accuracy; EGI: accuracy +6.04 [1.25, 11.25], recall -.67 [-2.05, .59].
