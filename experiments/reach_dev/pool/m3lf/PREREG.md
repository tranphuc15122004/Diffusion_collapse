# M3 with LFstart2's floor: one order rule for short answers and open-ended text (written 2026-12-23 21:05, before any scored run)

**Question.** LFstart2 is our best order-only rule on short answers, M3 is the partner's incumbent and is strong on open-ended text. Can they be one method, and does the result fit the story (`04_PHASE_II_RESEARCH_LOCK.md`)?
Both already share the stop-risk penalty. They differ in the add-on: M3 rewards uncertain content, LFstart2 guarantees the leftmost open position a minimum chance of being written.

**Known before this run**
- 115 new questions, few-shot: LFstart2 - M3 accuracy +2.28 [.76, 3.97], Recall@8 +1.38 [.19, 2.62].
- Open-ended text, partner's LLaDA runs (mean of 30 dev and 20 val prompts): SVP Risk18 .145, M3 .153, RCD-05 .152, TLC10 .164, EGI .166, Det .125. LFstart2 was never run there, nor on the short-answer suite.
- The floor was added to M3 once (`m3plus`, 50 old questions): it tied LFstart2 (accuracy -.25, groups -.03) and did not beat M3. So on short answers a tie with LFstart2 is the most to expect.
- Replay on the new questions: writing the first token at step 0 with the unchanged token law gives 92.1 / 2.16 groups, below LFstart2 (93.9 / 2.29). That variant is dropped.
- In all 2,640 stored LFstart2 draws the first stop is written at the first step, so "from step 2" can be replaced by a condition on the canvas.

**Rule `m3_lf` (primary).** q0 = M3's law over pairs of positions. L = leftmost open position before the first stop, c = probability that its token is not a stop.
- When: a stop token is already on the canvas. Action: raise P(L is written) to .05 c, by the closest law to q0 in KL. Return: q = q0 if no stop is written, if q0 already reaches .05 c, or if the model wants to stop at L (c near 0).
- Closed form: with p = q0(L), r = max(p, .05 c): pairs with L are scaled by r / p, the others by (1 - r) / (1 - p). Cost KL(r || p), total variation r - p <= .05 per step.
- Lower bound on opportunity: after n active steps with c >= c0, P(L still open) <= (1 - .05 c0)^n.
- Kept: token law, eight independent draws, full support, no extra forward pass, no labels. Constants are inherited (.15, 3, 18 from M3; .05 from LFstart2), none is tuned here.

**Rule `tlc_lf` (exploratory).** Same penalty and floor on TLC's prior (a position is written in proportion to its confidence) instead of M3's prior and bonus, because TLC10 is the strongest order-only rule on open-ended text.

**Data** (LLaDA-8B-Instruct, BF16, 8 draws)
- S, short answers: 115 new questions, few-shot and chat prompts, seeds 1 and 2, 64 tokens, 32 steps. m3, lfstart2, det, tlc_off32, egi_paper are the cells of PREREG_FJS (few-shot scores known; chat scores not read yet).
- O, open-ended: 30 dev prompts, chat prompt, seeds 101 and 202, 128 tokens, 64 steps: m3, m3_lf, lfstart2, tlc10, tlc_lf in one job (A100). Partner's seven official baselines: their dev texts, same prompts and seeds (B200). Then the 20 val prompts as a replication.
- C, compliance: 24 short-answer prompts, chat prompt, seeds 101 and 202: m3, m3_lf, lfstart2, tlc_lf.
test_unseen of every set stays closed.

**Criteria** (paired by question or prompt, bootstrap 95% CI)
- K1, keeps LFstart2's part: m3_lf - m3 on S, both prompts pooled: Recall@8 CI > 0 and accuracy point estimate >= -1.
- K2, not worse than LFstart2: m3_lf - lfstart2 on S, pooled: accuracy lower bound >= -3 and Recall@8 point estimate >= -.5.
- K3, keeps M3's part: on O, SVP m3_lf - m3: lower bound >= -.015 (a tenth of M3's SVP) and point estimate >= -.005; and m3_lf - lfstart2 point estimate > 0.
- K4: compliance >= .85 and Rep4 < .02 on C and O.
**Decision.** All four: m3_lf replaces both rules as the order-only method of the story. K1 fails: the floor adds nothing to M3 on new questions, they do not combine. K3 fails: the floor costs diversity in open-ended text, they do not combine.
- T1 (tlc_lf): SVP - tlc10 >= 0 on O, and on S accuracy - lfstart2 >= -1 and Recall@8 - lfstart2 >= -.5 (point estimates). Both: worth its own confirmation run.
Reported without a rule: the partner's gates A1, A2 (SVP > M3, permutation test), A3, C1, C2.

**Predictions.** K1, K2, K4 met. K3 met, because the floor asks for about 3 of 128 writes. A2 not met. tlc_lf: SVP close to TLC10, accuracy 1 to 2 points below LFstart2.
7d8d9f146a38c21f594afe1703e6aef4c2395f8b73d7b6109c14caadf296006d  policy.py
a994cbbce1057895423510dfeeb59f4018f8927eac8e78881c5b8d32e266f917  run.py
bdac3bb9e7b98d2770bd649931db5185462ebf7e7fa45c09a3f5e5224570e7b7  job.py

---
# Results (appended; nothing above was changed after the runs started)

## O, open-ended, 30 dev prompts x seeds 101, 202 (300/300 cells, A100, read 2026-12-23 21:21): K3 MET
The scorer reproduces the partner's dev table for all seven official baselines to four decimals (SVP, distinct clusters, valid pairs, distance, repetition).

| Arm | SVP | Distinct valid | P(both valid) | Distance | Rep4 | Words |
|---|---|---|---|---|---|---|
| **m3_lf** | **.1685** | 3.40 | .861 | .215 | .0053 | 35.5 |
| egi_paper (partner) | .1646 | 3.42 | .829 | .211 | .0120 | 43.2 |
| tlc10 | .1637 | 3.60 | .851 | .197 | .0044 | 40.8 |
| tlc_lf | .1624 | 3.60 | .855 | .205 | .0052 | 40.0 |
| lfstart2 | .1590 | 3.40 | .801 | .207 | .0035 | 33.0 |
| m3 | .1566 | 3.33 | .814 | .202 | .0048 | 35.1 |
| official TLC / EOSER / TCT / DAEDAL / TAPS / SRD (partner) | .1501 / .0982 / .0949 / .0884 / .0201 / 0 | 3.00 / 2.33 / 1.82 / 1.78 / .73 / .90 | | | | |

- m3_lf - m3: SVP +.0120 [-.0007, .0271], permutation p .108. K3 asked for a lower bound >= -.015 and a point estimate >= -.005: met. The partner's A2 (p < .05) is not met.
- m3_lf - lfstart2: +.0095 [-.0111, .0299], point estimate > 0: met.
- m3_lf - egi_paper +.0039 [-.0174, .0251]; - official TLC +.0184 [-.0025, .0377]; - tlc10 +.0048 [-.0102, .0204]: first by point estimate (C1), not separated from the best three.
- tlc_lf - tlc10: -.0014 [-.0132, .0121]: the open-ended half of T1 (>= 0) fails.
- Repetition is below .02 everywhere (K4, open-ended half).
- Prediction check: I expected K3 through a tie; the point estimate is a gain. 30 prompts, two seeds: read it together with the 20 val prompts.

## S, first half: 115 new questions, few-shot, seeds 1 and 2 (460/460 cells, A30, read 2026-12-23 22:22). K1 and K2 are decided on both prompts pooled, so this is not yet a verdict.
On the A30 the runner reproduces stored M3 and LFstart2 cells exactly (two questions, 8/8 texts and orders each; the same holds on the A100, chat prompt).

| Arm | Acc | Recall@8 | Groups |
|---|---|---|---|
| lfstart2 | **93.86** | 20.70 | 2.29 |
| **m3_lf** | 92.61 | 20.68 | 2.27 |
| m3 | 91.58 | 19.32 | 2.12 |
| tlc_off32 | 91.14 | 19.83 | 2.17 |
| tlc_lf | 90.38 | **21.30** | 2.33 |
| det | 88.32 | 15.45 | 1.65 |
| egi_paper | 87.34 | 21.98 | 2.43 |

- m3_lf - m3: accuracy +1.03 [-.05, 2.23], recall +1.36 [.54, 2.17], groups +.15 [.05, .25], equal-hit +.12 [.03, .22].
- m3_lf - lfstart2: accuracy -1.25 [-2.77, .16], recall -.03 [-1.13, 1.07].
- tlc_lf - lfstart2: accuracy -3.48 [-5.43, -1.68]. T1 asked for >= -1: tlc_lf is out (its open-ended half failed as well).
- Mechanism: first token written at step 16.7 (M3 23.8, LFstart2 17.1); a stop within two cells of it in 35% of draws (M3 57%, LFstart2 38%).

## Deviation (server)
After the few-shot half, another program took 7 GB of GPU0 for about two minutes while my process was between stages; three stages of that card stopped with out-of-memory errors before writing any cell. All remaining stages were restarted in one process per card (`run_many.py`), same runner, same arms, chat half first. No score of a remaining stage had been read.

## Dropped (2026-12-23, about 22:32)
The user decided not to combine LFstart2 with M3. The chat half of S was stopped at 210 of 460 cells and never scored, so K1 and K2 have no verdict; the short suite, InfiniteChats val and Dream were never run for m3_lf. Nothing here should be quoted as a confirmed result of the combination.
Correction to section O: the scorer matches the partner's table on SVP, distinct clusters, valid pairs and repetition for all seven baselines, but not on distance for two of them (official TLC .1797 against .1788, TAPS .2285 against .2152).
