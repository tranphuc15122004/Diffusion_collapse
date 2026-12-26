# Internal results: what drives diversity vs accuracy in LLaDA sampling (CoverageQA DEV/val), and how much to trust LF065

> Paths written as `code` without a link (`colab_runs/leftruns`, `headstrat/cells`) hold per-question results. They stay on our machine and are not in this repository.

Scope: LLaDA-8B-Instruct BF16, rev 08b83a6, 32 steps, 64 tokens, 2 positions/step, T=0.6, top-p 0.95, K=8 draws/question. Unless noted: 30 DEV questions ("dev_touched"), seed-mean within question then mean over questions, paired bootstrap 5,000 over questions. Acc and Recall in %, deltas in percentage points (pp), ΔEH in groups/question. "L" = lower 95% CI bound of ΔAcc vs Det (A3 needs L ≥ −3). No test_unseen data was read. Numbers marked "(computed here)" were computed by me with python3 from the cited CSV/JSON files; everything else is quoted from project reports. Paths are relative to this note's folder.

## Q1. Acc–Recall–EH frontier across all arms, and shrinkage from 2-seed to 4/6-seed estimates

### Takeaway
On the only fair comparison set (13 arms with all six DEV seeds), the Pareto set on (Acc, Recall, ΔEH vs EGI) is {GuardFloor, LFstart2, LFstart1, LFrise, leftFloor, Det}. No arm beats EGI on equal-hit and TLC10 on recall with a meaningful margin, and every leftFloor-type arm fails A3. Results from two seeds shrink a lot. Seven LF arms were screened on 101/202 and re-run on 404/505. Their mean ΔRecall vs TLC10 fell from +2.01 to −0.22 pp and their mean ΔEH vs EGI from +0.053 to −0.182. The recall ranking reversed (Spearman −0.56, n=7).

### Cited Findings
- The table has 412 arms and 20,191 cells on 30 DEV questions. 286 arms ran on seed 404 only, 35 on 101/202 only, 72 on 404/505/606, 6 on four seeds and 13 on all six. The table has no CIs and no multiplicity correction: "the top row is not evidence of being best". — [ALL_RUNS.md](../../ALL_RUNS.md); counts recomputed from [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv) (computed here)
- Six-seed set (n=13, 180 cells each). Pareto on (Acc, Recall): GuardFloor 70.42/8.370, LFstart1 69.44/9.069, LFstart2 69.38/9.435, leftFloor 70.07/9.020, Det 70.76/5.592. Adding ΔEH vs EGI also puts LFrise on the frontier (68.82/8.959/−0.037). Only GuardFloor has both ΔR vs TLC10 > 0 (+0.040) and ΔEH vs EGI > 0 (+0.037). Across these 13 arms corr(Acc, Recall) = 0.14, corr(Recall, ΔEH_EGI) = 0.72 and corr(Acc, ΔEH_EGI) = −0.33. — [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv) (computed here)
- Six-seed baselines: Det 70.76/5.592, TLC10 66.39/8.330, RCD-05 69.03/8.007, M3 67.99/7.922, RCD v2 68.33/7.574, PL15 68.12/7.500, EGI 53.89/7.433, risk-only 68.26/7.052. — [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv)
- 101/202 set (35 arms): the Pareto set on all three axes is {LF065 70.00/10.203/+0.109, LFstrong 70.83/9.371/+0.068, LFwarm 70.42/9.648/+0.012}. Five arms have ΔR_TLC > 0 and ΔEH_EGI > 0 on point estimates: LF065, LF085, LFbranch, LFstrong, LFwarm. The SD of recall between arms is 0.85 pp. — (computed here) [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv)
- 404-only screen (286 arms): 86/286 have ΔR_TLC > 0 and ΔEH_EGI > 0 on point estimates. Between-arm SD is 0.69 pp for recall, 0.106 for ΔEH_EGI and 1.65 pp for ΔAcc_Det. Recall–Acc correlation is only 0.23. The acc/recall Pareto set is {S24both, S24wait, force22, force28, force29}. — (computed here) [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv)
- Single-seed noise floor. The 23 "forceN" arms (clock404, N = 8…30, seed 404) are near-identical policies that differ only by a step index. Recall jumps between adjacent N, e.g. force19 7.17 vs force20 9.68. SD across N is 0.77 pp for recall, 1.86 pp for Acc and 0.091 for ΔEH_EGI. The mean |difference| between adjacent N is 0.75 pp recall and 0.106 EH. — (computed here) [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv)
- Shrinkage of seven LF arms, screen 101/202 → replication 404/505 (Recall; ΔEH vs EGI):
  - LFready 10.559 → 7.511; +0.060 → −0.218
  - LFearly 10.486 → 7.511; +0.057 → −0.218
  - LFstart1 10.280 → 8.296; +0.028 → −0.163
  - LFstart2 10.213 → 8.835; +0.025 → −0.168
  - LFsettle 9.994 → 7.912; +0.093 → −0.163
  - LFrise 9.854 → 7.523; +0.155 → −0.130
  - leftFloor 9.845 → 8.786; −0.046 → −0.218
  - Over the same seed change, the baselines moved much less: TLC10 8.163 → 8.274, RCD-05 8.440 → 8.275, EGI 6.879 → 7.701, Det 5.362 → 5.927.
  - Spearman rank correlation, screen vs replication: recall −0.56, ΔEH 0.70, Acc 0.36.
  - Mean ΔR vs TLC10 went from +2.013 to −0.221 pp. Mean ΔEH vs EGI went from +0.053 to −0.182.
  — `paper/summary.csv` (computed here)
- Six-seed final numbers for these arms: LFstart2 recall 10.213 on 101/202, 8.835 on 404/505, 9.258 on 606/707, 9.435 over six seeds. ΔEH vs EGI per seed pair: +0.025, −0.168, −0.145. Only one of six seeds had ΔEH vs EGI > 0. — [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md); [older_methods.md](../../lf_research/older_methods.md)
- Same pattern on seed 404 → other seeds. All 22 CA-EDC arms passed all three criteria on 404, but only GuardFloor passed on 404/505/606 pooled. Mean ΔEH dropped by 0.392 from 404 to the other two seeds: −0.226 from the candidate itself and −0.167 from EGI changing. The rank correlation of ΔEH between 404 and the other two seeds was −0.073. — [correctness_aware_coverage.md](../../lf_research/correctness_aware_coverage.md); [best_methods.md](../../lf_research/best_methods.md)
- GuardFloor over six seeds: Acc 70.42, Recall 8.370, L −4.167 (fails A3). ΔEH vs EGI +0.037 [−0.090, 0.168]. ΔR vs TLC10 +0.040 [−1.194, 1.163]. Without the selection seed 404, these become −0.016, −0.232 and L −4.750. — [best_methods.md](../../lf_research/best_methods.md)
- The strongest durable effect is against Det. GuardFloor gains +2.778 pp recall [1.612, 4.051] and +0.566 EH [0.312, 0.841]. LFstart2 gains +3.843 pp recall [1.940, 6.260] and +0.457 EH [0.259, 0.669], with ΔAcc CI [−5.97, +3.20]. — [best_methods.md](../../lf_research/best_methods.md); [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md)
- HeadStrat run (Modal L4; 50 questions = 30 DEV + 20 val_unseen; new seeds 808/909/1212/1313):
  - Acc/Recall: lf_strat 64.44/8.71, lf_iid (= LFstart2) 64.31/7.96, Det 68.62/6.51, TLC10 62.25/8.43, EGI 50.50/7.30.
  - lf_strat − TLC10: recall +0.28 [−0.48, +1.29]. lf_strat − EGI: ΔEH −0.07 [−0.21, +0.05]. lf_strat − Det: Acc −4.19 [−9.13, +0.44].
  - So LFstart2 is a tie with TLC10 on fresh seeds, not a win.
  — [headstrat/RESULTS.md](../../headstrat/RESULTS.md); [headstrat/final4.txt](../../headstrat/final4.txt)

### Inferences
- With one seed, between-arm spread (SD 0.69–0.77 pp recall, ~0.1 EH) is about the same size as noise between near-identical arms. A 404-only ranking therefore carries almost no information about which arm is better. With two seeds the spread is somewhat larger (0.85 pp), but the 101/202 → 404/505 replication shows the ranking does not transfer (recall rho −0.56).
- A useful rule of thumb for a 2-seed winner from a pool of ~35 arms: expect ΔR vs TLC10 to shrink by ~2 pp and ΔEH vs EGI by ~0.2–0.25 on new seeds. Part of this is winner's curse. Part is that 101/202 happen to be seeds where EGI is weak (EGI recall 6.88 there vs ~7.7 elsewhere) and TLC10 is slightly weak (8.16 vs 8.27–8.55).
- On the frontier, recall and ΔEH vs EGI move together (corr 0.6–0.84 in every seed set). Accuracy is nearly independent of recall across arms (corr −0.18 to 0.23, except 0.61 on 101/202). The binding constraint is A3, which no recall-raising arm passes.

### Gaps
- Per-seed results for the 404-only arms are not in the summary table. Shrinkage from 1 seed to 3 seeds can only be quantified for the CA-EDC family, via the report.
- No CIs are stored in all_arms_dev_touched.csv. Pareto membership here is by point estimates only.

## Q2. LF family: how eta, start, before/after, second, end and staging move Acc, Recall and EH

### Takeaway
On the 101/202 screen, recall depends mostly on when position 0 is opened, through η and start. Earlier opening monotonically raises ΔEH vs EGI (−0.026 EH per step later, R² 0.60) and slowly lowers accuracy. Recall peaks at an intermediate opening step, around 15–17. The other knobs either hurt (second-position weight, weak η, early cutoff) or change almost nothing (confidence fallback). On more seeds only the start effect partly survives: start ≥ 1 held up, while every start-0 arm regressed below TLC10 on recall.

### Cited Findings
- Policy semantics:
  - Defaults are start=4 and η=0.05. Before `start` the floor weight is `before` (default 0, meaning no floor). From `end` on it is `after` (default 0). The floor is squared on the leftmost mask L, giving P(L) ≥ η·a.
  - `second` weights position 2. `second_stage` with `tail` switches η at the given step. `fallback` resets weights when the confidence at L is below the threshold.
  - The prior is the RCD-05 / CP15+Risk18 prior.
  - Arm configs: LF065 = {start 0, eta 0.065}, LF085 = {start 0, eta 0.085}, LFearly = {start 0}, LFrise = {start 0, eta 0.05, second_stage 4, tail 0.085}, LFsettle = the reverse of LFrise, LFshort = {start 0, end 12}, LFready = {start 0, fallback 0.2}.
  — [leftloop/policy.py](../../leftloop/policy.py), [refine.json](../../leftloop/refine.json), [explore.json](../../leftloop/explore.json)
- Round 1–2 results on 101/202 vs RCD-05 (Acc / Recall / ΔEH_RCD05 / total KL in nats):
  - leftFloor 72.08 / 9.845 / +0.028 / 1.01
  - LFearly 70.42 / 10.487 / +0.174 / 1.30
  - LFwarm 70.42 / 9.648 / +0.100 / 1.14
  - LFstrong (η 0.085 from t=4) 70.83 / 9.371 / +0.110 / 1.81
  - LFweak (η 0.03) 70.21 / 8.563 / −0.101 / 0.51
  - LFtwo (second 0.65) 70.83 / 8.585 / −0.086 / 0.80
  - LFpulse (η 0.11, t=4…11) 69.17 / 9.305 / −0.039
  - LFstart1 71.04 / 10.280 / +0.112
  - LFstart2 71.25 / 10.213 / +0.114 / 1.15
  - LF065 70.00 / 10.203 / +0.196 / 1.76
  - LF085 68.75 / 9.580 / +0.149 / 2.19
  - LFrise 69.58 / 9.854 / +0.252 / 2.00
  - LFsettle 71.04 / 9.994 / +0.186 / 1.61
  - LFshort (off from t=12) 68.96 / 9.131 / +0.059 / 0.95
  — `explore/summary.csv`, `refine/summary.csv`
- η at start 0 (101/202): η 0.05 → 0.065 → 0.085 gives Acc 70.42 → 70.00 → 68.75, recall 10.49 → 10.20 → 9.58 and ΔEH_EGI +0.057 → +0.109 → +0.074. η at start 4: η 0.03 → 0.05 → 0.085 gives recall 8.56 → 9.85 → 9.37 and Acc 70.21 → 72.08 → 70.83. η is therefore non-monotone, with a recall optimum near 0.05–0.065. — `paper/summary.csv`
- Start at η=0.05, screen (101/202): start 0/1/2/4 gives recall 10.49/10.28/10.21/9.85 and Acc 70.42/71.04/71.25/72.08, a clean recall-for-accuracy trade. The same arms on six seeds (start 0 only on four seeds): start 1 9.069/69.44, start 2 9.435/69.38, start 4 9.020/70.07, start 0 (4 seeds) 8.999/70.62. The monotone pattern disappears. — `paper/summary.csv`, [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv)
- Replication (404/505) ΔR vs TLC10: start-0 arms LFready −0.763, LFearly −0.763, LFsettle −0.362, LFrise −0.751. Start ≥ 1 arms: LFstart1 +0.022, LFstart2 +0.561, leftFloor (start 4) +0.512. — (computed here) `paper/summary.csv`
- The report reads this as follows: "locking the floor at step 0 may lose correct groups on some trajectories". The two recall leaders from rounds 1–2 (LFready, LFearly) fell below RCD-05 on new seeds. — [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md)
- The confidence fallback is almost a no-op. Adding the 0.20 gate to LFearly changed 3/2/1/1 texts out of 240 per seed (101/202/404/505) and 1/0/0/1 group labels. LFready ≈ LFearly on 404/505 (identical 7.511 recall). — [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md)
- Staging and dose. The same total floor dose can be spent early (LFsettle) or late (LFrise). Strong-early gives +1.46 pp Acc over strong-late but lower ΔEH. LFrise has the highest ΔEH but KL 2.00 vs 1.61 nats, so dose is confounded with timing. Over six seeds LFrise ΔEH vs EGI is −0.037 (best of the LF arms) at Acc 68.82. — [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md)
- Strong-floor variants on seed 404 (one seed each):
  - Raising η to 0.14 from t=2 (T2high) moved the position-0 opening from t≈15.5 to 7.6 and lost acc, recall and EH (68.75 / 7.966 / −0.152, L −8.75).
  - AriseFront (η 0.14 in t 0–3, then 0.085) gave recall 9.642 vs AriseMid 7.437 at equal accuracy.
  - F24 (η 0.24 early) gave ΔEH +0.059 but L −7.92.
  - F14protect gave L −2.92 (passes A3), but the floor only bound 1.71/32 steps, position 0 opened at t≈27.05, and recall fell to 7.384 (below TLC10).
  - With covqa_015 removed, all five arms that beat EGI on EH flip sign.
  — [LF_TARGETS_2026-12-19.md](../../LF_TARGETS_2026-12-19.md)
- Second-position weight: LFtwo (fixed 0.65) and LFweak both give negative ΔEH. LFbranch (adaptive second) is better in many-answer questions, but its η also changed, so the effect cannot be isolated. — [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md)
- Opening step of position 0, read from the `order` field of the stored cells (mean over 240 draws per seed, 101/202):
  - LFweak 21.6, LFtwo 20.3, LFcomp 19.3, LFshort 18.5
  - LFstart2 17.8, LFwarm 17.8, LFstart1 17.2
  - LFready 16.6, LFearly 16.6, LFpulse 15.9, LFbranch 15.4, LFstrong 15.1
  - LFsettle 14.9, **LF065 14.8**, LFrise 13.3, LF085 11.9
  - On 606/707: Det 31.7, risk-only 25.9, RCD-05 20.0, leftFloor 18.6, LFstart2 17.2, LFrise 13.0.
  — (computed here) cells in `lf19/explore, refine, replicate, fresh`
- Fits over the 16 LF arms on 101/202 with x = opening step of position 0 (computed here):
  - ΔEH_EGI: linear slope −0.026 per step, R² 0.60.
  - Recall: quadratic R² 0.36, vertex ≈ 15.4.
  - Acc: linear +0.094 pp per step later, R² 0.10.
  — (computed here)

### Inferences
- In practice the only knob that matters is the effective opening step of position 0. η, start and staging are different ways of setting it. Earlier opening buys EH vs EGI but costs accuracy. Below ~13–14 steps (LF085, LFrise, T2high) the accuracy cost grows and recall stops improving.
- LF065 sits at 14.8, earlier than LFstart2 (17.8) and LFearly (16.6). It should be expected to behave more like LFsettle/LFearly (start-0 arms that regressed) than like LFstart2.
- Additional knobs (second-position weight, confidence gates, fallbacks, protection thresholds) changed few texts or acted mainly by moving the opening step. When an arm's opening step drifts outside ~15–20, its gains do not hold on other seeds.

### Gaps
- No LF arm was run with a matched-KL or timing-only control on several seeds. Dose and timing are therefore confounded in every LF comparison.
- The opening step for the 404-only target arms was not recomputed here, apart from the values quoted in LF_TARGETS.

## Q3. What the reports conclude: GuardFloor, PCD, HeadStrat, risk-constrained and validation

### Takeaway
Every family converged on the same outcome. Each beats Det on recall and EH robustly, but none clears A3, and none beats EGI on equal-hit and TLC10 on recall by more than noise. The one clean positive result is head-token stratification. It is law-preserving and adds +0.75 pp recall and +0.15 EH over iid LFstart2 on 4 new seeds × 50 questions, and its effect also shrank from the first two seeds to the next two.

### Cited Findings
- GuardFloor: the expected-coverage update with correctness protection uses 3 fixed levels (6/12/20, weights 2/6/4) and other constants (B=0.98, m=6, γ=0.5, …). Seed 404 alone: 72.50/9.51/+0.30, called a "lucky draw"; the expected value is 71.82/8.94/+0.13. Three seeds pass all three criteria. Six seeds fail A3 (L −4.17). Across 1,440 draws vs Det, 65 draws were rescued, 70 lost a hit, and 360 stayed correct but changed group. — [SUMMARY_2026-12-20.md](../../SUMMARY_2026-12-20.md), [best_methods.md](../../lf_research/best_methods.md), [correctness_aware_coverage.md](../../lf_research/correctness_aware_coverage.md)
- Risk-constrained EDC adds ~nothing. Against a fixed cost with matched intervention frequency, SafePeak gains +0.108 pp Acc, +0.005 pp recall and −0.001 EH. Turning off the budget changed timing in 1/240 draws. — [best_methods.md](../../lf_research/best_methods.md)
- PCD (partner v0.3, 11→10):
  - Changeability ceiling: on LFstart2 trajectories only 44 draws are changeable. Even rescuing all 15 wrong ones gives L −5.0, so this rule cannot reach A3. The four-group v0.2 has 834 changeable draws (249 wrong).
  - Seed 101 generation: four-group and partner produced identical 240 token sequences.
  - NonStop/Wait: +0.389 pp recall vs partner, but −0.0619 EH vs partner. They lost hits by truncating names (e.g. "Serena Williams" → "Serena", "Sheldon Glashow" → "Sheldon Glash") even when P(STOP at R) was 0 at decision time.
  — [Khả thi PCD trên LFstart2.md](../../reports/Khả%20thi%20PCD%20trên%20LFstart2.md), [PCD 4 nhóm trên LLaDA seed 101.md](../../reports/PCD%204%20nhóm%20trên%20LLaDA%20seed%20101.md), [PCD-NonStop - rui ro nhieu buoc va trung token.md](../../reports/PCD-NonStop%20-%20rui%20ro%20nhieu%20buoc%20va%20trung%20token.md)
- PCD-NonStop variants, seed 101, L4:
  - safe/collision/joint/bound/boost barely change schedules. The score passes the STOP check at ~1% of its mass (joint mean 0.195 → 0.0019).
  - Only "frontier" got ΔEH vs EGI > 0: +0.0151 [−0.187, +0.247]. Dropping any one of covqa_015, 033 or 049 flips the sign. L is −6.67.
  - Frontier's floor was lower than 0.05 in 5,647/5,659 floor steps and delayed position 0 by 2.30 steps on average. Its "gain" therefore comes from a weaker, later floor, the opposite direction to LF065.
  — [HeadStrat va sau bien the PCD-NonStop.md](../../reports/HeadStrat%20va%20sau%20bien%20the%20PCD-NonStop.md)
- Environment noise: the same NonStop config and seed on L4 vs A30 differed in 99/240 token sequences, 97 texts and 72 group labels. This environment variation can exceed between-method differences. — [HeadStrat va sau bien the PCD-NonStop.md](../../reports/HeadStrat%20va%20sau%20bien%20the%20PCD-NonStop.md)
- HeadStrat (LFstart2 + one stratified uniform for column 0):
  - 4 seeds × 50 questions, strat − iid: recall +0.745 [+0.264, +1.329] (20 up / 6 down), ΔEH +0.145 [+0.068, +0.234], Acc +0.125 [−1.438, +1.562]. Distinct heads +0.195. Opening step unchanged (16.8).
  - The effect shrank from 808/909 (+1.147 recall) to 1212/1313 (+0.34 [−0.35, +1.07]).
  - Against EGI the DEV per-seed ΔEH was +0.094, +0.124, −0.213, −0.144; on val −0.067, −0.106, −0.152, −0.199.
  - Val looks harder than DEV: on val, strat − Det Acc is −7.66 [−16.72, −0.78] and strat − TLC10 recall is −0.44.
  — [headstrat/RESULTS.md](../../headstrat/RESULTS.md), [final4.txt](../../headstrat/final4.txt), [HeadStrat report](../../reports/HeadStrat%20va%20sau%20bien%20the%20PCD-NonStop.md)
- Stratification theory: per-draw law is preserved (accuracy is unchanged in expectation), and P(at least one of 8 draws ∈ A) ≥ 1 − (1 − p)^8. Stratifying every (step, position) loses the guarantee (K=2 counterexample: 0.50 vs 0.75). The guarantee does not cover equal-hit or A3. — [SUMMARY_2026-12-20.md](../../SUMMARY_2026-12-20.md), [HeadStrat report](../../reports/HeadStrat%20va%20sau%20bien%20the%20PCD-NonStop.md)
- Partial held-out validation (8 val questions, seed 404, stopped): fork7strat 48.4/4.37 vs Det 59.4/8.80, TLC10 39.1/4.27, strat-only 64.1/5.01. Ruled inconclusive but unfavourable. — [SUMMARY_2026-12-20.md](../../SUMMARY_2026-12-20.md), [all_arms_val_unseen.csv](../../results_tables/all_arms_val_unseen.csv)
- Planned next: a plug-in test of head stratification on EGI and TLC10 (P1/P2), and the LF065 + strat test on the same 4 seeds × 50 questions on A30. — [PREREG_PLUGIN.md](../../headstrat/PREREG_PLUGIN.md), [PREREG_LF065.md](../../headstrat/PREREG_LF065.md)

### Inferences
- Gains from changing the token law or the schedule (LF, GuardFloor, PCD) repeatedly look good on screening seeds and regress. The law-preserving component (stratification) is the only one with a CI that excludes 0 on fresh seeds, and it is small (~0.75 pp, ~0.15 EH). Improving the method most plausibly means stacking law-preserving coupling on a base schedule that is itself robust, not searching more schedule constants.
- PCD-type output fixes are limited by name-completion risk and by tiny effective intervention mass. The changeability ceiling (L −5.0) shows output-side fixes cannot rescue A3 for an LFstart2 base.

### Gaps
- The HeadStrat plug-in on EGI/TLC10 and the LF065 + strat results are not available locally. Whether stratification gains are larger when position 0 opens earlier (EGI ~9) is untested.
- No matched-KL control (Q_ctrl) or same-history fork experiment exists for any candidate, so B1 cannot be evaluated.

## Q4. Mechanism explanations that the numbers support

### Takeaway
The best-supported mechanism is that diversity comes from the head token, and the head token is diverse only if position 0 is opened while the model is still uncertain. Det opens it at step ~31.7, so it has ~1.9 distinct heads per question. Opening it at ~15–20 steps (LF, RCD-05, TLC10) gives ~2.8–3.1. Opening at ~9 (EGI) gives ~3.3 but costs ~15 pp accuracy. Most of the lost hits come from changing the head token itself, not from tail errors. In a replay test, opening by timing alone reproduces most of the effect of content-based opening rules.

### Cited Findings
- Opening step of position 0 and distinct heads per question on new seeds (50 questions × 4 seeds): Det 31.7 / 1.91, TLC10 19.7 / 2.99, LFstart2 16.8 / 2.65 (iid) and 2.85 (strat), EGI 9.2 / 3.26. Stratification has no effect on Det because the opening is too late (~32). — [headstrat/RESULTS.md](../../headstrat/RESULTS.md), [final4.txt](../../headstrat/final4.txt)
- From the stored LF cells (computed here): Det has 1.73–1.83 distinct heads per question on 606/707. LF arms have 2.5–3.3. There is no strong relation between distinct heads and recall across LF arms: LF085 has 3.03–3.10 heads but recall 9.58, LFready 2.93–3.30 heads and recall 10.56. — cells in `lf19` (computed here)
- Versus Det, LFstart2 reduces the share of (question, seed) pairs with ≥2 hits all in one group from 41.67% to 22.78%. The share with ≥2 correct groups rises from 31.67% to 56.11%. P(two hits in different groups | ≥2 hits each) rises 17.56 pp [10.22, 25.32]. — [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md)
- Replay on seed 404 (one forced opening of L with hazard F/7):
  - Opening by content gives recall 8.612 and ΔEH vs EGI +0.084. A timing-matched control gives 8.529 and +0.072.
  - Content selection adds +0.083 pp recall [−0.208, +0.466] and loses 0.343 pp Acc.
  - Of 16.40 expected lost hits, only 0.30 kept Det's correct head token. Even fixing every eligible tail gives L −7.19.
  — [Phan bien HeadStrat va PCD-NonStop.md](../../reports/Phan%20bien%20HeadStrat%20va%20PCD-NonStop.md)
- Group decomposition of gains:
  - LFstart2 vs TLC10, +1.105 pp recall: +0.337 from the equal-hit part and +0.769 from residual hit count.
  - LFstart2 vs EGI, +2.002 pp: −0.284 equal-hit and +2.286 residual.
  - In the 21 questions with >15 gold groups, LFstart2 is +10.62 pp Acc vs EGI but loses 0.163 EH ("more correct draws, concentrated on familiar groups").
  — [LEFTFLOOR_LOOP_2026-12-19.md](../../LEFTFLOOR_LOOP_2026-12-19.md)
- Question concentration:
  - Dropping covqa_134 and covqa_015 reduces LF065's recall gain vs RCD-05 on 101/202 from +1.763 to +0.401 pp (77% from two questions).
  - For LFstart2 the same drop gives +1.773 → +0.411. For LFready it makes ΔAcc negative.
  - covqa_015 alone flips ΔEH vs EGI for all five 404 arms that beat EGI.
  — `refine/summary.csv` (column dRecall_without_two_pp), [LF_TARGETS_2026-12-19.md](../../LF_TARGETS_2026-12-19.md)
- Strong floors force early commits. T2high (η 0.14) moved position-0 writing to t≈7.6 and lost on all three metrics. F14protect (opening ≈27) passes A3 but loses the recall gain. Wrong answers under early opening are often "syntactically valid proper names not in a correct group". — [LF_TARGETS_2026-12-19.md](../../LF_TARGETS_2026-12-19.md)
- Baseline seed sensitivity: from 101/202 to 606/707, Det Acc 70.42 → 71.67, TLC10 recall 8.163 → 8.552, and Det-vs-EGI ΔEH −0.418 → −0.508. Single-seed comparisons move with both arm and baseline. — [older_methods.md](../../lf_research/older_methods.md)

### Inferences
- Opening timing is necessary but not sufficient. Distinct heads beyond ~3 per question do not convert into more correct groups, because the extra heads are often wrong names or repeats of common groups. The lever for EH is to diversify among correct heads: coupling draws (stratification) or redistributing mass within plausible heads, rather than opening even earlier.
- The accuracy cost is paid at the head token. Any A3-safe variant must protect head-token accuracy, e.g. open early only when head-token mass is spread over several high-probability candidates. Tail-repair ideas (PCD) cannot recover A3.

### Gaps
- No experiment varies the opening step while holding total KL fixed across several seeds, so the shape of the inverted U is not established on new seeds.
- The mapping from head-token diversity to correct-group diversity (e.g. P(correct | head token)) has not been measured per question.

## Q5. Selection-bias risks for LF065 (selected on 101/202 DEV: Acc 70.0, Recall 10.20, ΔR_TLC +2.04, ΔEH_EGI +0.109, ΔAcc_Det −0.42)

### Takeaway
Expect strong regression. LF065 is the best of ~35 arms on two seeds that are favourable to beating EGI. Its closest relatives (start-0 arms) all regressed below TLC10 on recall and to ΔEH_EGI ≈ −0.13…−0.22 on new seeds. It already failed A3 on its own selection seeds (L −5.83). Most of its recall gain comes from two questions. A realistic prior for lf065_iid on the 808–1313 × 50-question test is roughly a tie with or below TLC10 on recall and ΔEH vs EGI ≈ −0.1 to −0.2. Adding stratification (+0.75 recall, +0.15 EH) would bring it to about parity, not a clear win.

### Cited Findings
- LF065 was never run beyond 101/202. It was not among the six arms locked for 404/505 replication. Its lower bound on 101/202 is L = −5.83, so it already fails A3 there despite the −0.42 point estimate. It is positive vs EGI and TLC10 on each of 101 and 202 separately. — [older_methods.md](../../lf_research/older_methods.md), [replicate.json](../../leftloop/replicate.json)
- The selection rule: "the only arm beating all three bars on 101/202" in all_arms_dev_touched.csv. 35 arms have exactly the 101/202 seed set, and 11/45 non-control arms beat both EGI and TLC10 on 101/202, none passing A3. — [PREREG_LF065.md](../../headstrat/PREREG_LF065.md), [older_methods.md](../../lf_research/older_methods.md), [all_arms_dev_touched.csv](../../results_tables/all_arms_dev_touched.csv)
- 101/202 is an easy pair for the EH bar: EGI recall 6.879 vs 7.701–7.718 on 404/505 and 606/707. Average ΔEH_EGI of the 7 replicated LF arms fell from +0.053 to −0.182. The start-0 relatives fell as follows: LFearly +0.057 → −0.218, LFready +0.060 → −0.218, LFsettle +0.093 → −0.163, LFrise +0.155 → −0.130 (404/505) and −0.135 (606/707). — `paper/summary.csv` (computed here)
- Start-0 relatives on 404/505, ΔR vs TLC10: −0.763, −0.763, −0.362, −0.751. Start ≥ 1 arms stayed ≥ 0. — (computed here) `paper/summary.csv`
- Higher dose and earlier opening than LFstart2: KL 1.76 vs 1.15 nats, position 0 opens at 14.8 vs 17.8. LF085 (KL 2.19, opening 11.9) already lost 1.25 pp Acc vs RCD-05 on the screen. — `refine/summary.csv`; cells (computed here)
- Concentration: 77% of LF065's recall gain vs RCD-05 comes from covqa_134 and covqa_015 (+1.763 → +0.401 pp without them). Its large-question ΔEH (EH_large) is +0.150. — `refine/summary.csv`
- The new evaluation adds 20 val_unseen questions. There, LFstart2 + strat was −7.66 pp Acc vs Det and −0.13 EH vs EGI, much worse than on DEV (−1.88, −0.035). — [final4.txt](../../headstrat/final4.txt)
- The LF065 run uses an A30 (GPU2), while the LFstart2/HeadStrat reference run used Modal L4. Same-config cross-environment runs differ in ~40% of token sequences. Only the within-job comparisons (lf065_strat vs lf065_iid, det, tlc10, egi on the same A30 job) are valid. — [PREREG_LF065.md](../../headstrat/PREREG_LF065.md), [HeadStrat report](../../reports/HeadStrat%20va%20sau%20bien%20the%20PCD-NonStop.md)
- On the same 4 seeds × 50 questions, the LFstart2 base had lf_iid − TLC10 recall −0.468 [−1.337, +0.599] and lf_iid − EGI ΔEH −0.190 [−0.347, −0.041]. Strat − Det Acc lower bound was −9.13. — [final4.txt](../../headstrat/final4.txt)

### Inferences
- Rough expectations for the preregistered hypotheses, from the replication shrinkage of the start-0 relatives and the HeadStrat effect sizes (a judgement, not a forecast model):
  - B1 (recall − TLC10, lower CI > 0): unlikely. Point estimate ≈ −0.5 to +0.7.
  - B2 (ΔEH − EGI, lower CI > 0): unlikely. Point estimate ≈ −0.15 to +0.05.
  - B3 (A3): very unlikely. LFstart2 had L −9.1 on these seeds and LF065 uses a stronger floor.
  - B4 (strat ≥ iid): likely, by the law-preservation theorem plus the observed +0.75.
- If LF065 + strat does beat LFstart2 + strat, the comparison is cross-environment (A30 vs L4) and still on 30 touched DEV questions. Only the val_unseen subset and the within-job deltas should be cited.
- Hypotheses not supported by the evidence: "start 0 is better", "η 0.065 is an optimum". Both rest on one seed pair whose ranking reversed on replication.

### Gaps
- No LF065 results exist on 404–707 or 808–1313 locally, so these expectations cannot be checked yet. Prompt-level 101/202 cells exist under lf19/refine/cells and could support a leave-question-out bootstrap of LF065's selection margin (not done here).
- No formal winner's-curse correction (e.g. empirical-Bayes shrinkage across the 35 arms) has been computed. The shrinkage estimates above use only 7 replicated arms.
