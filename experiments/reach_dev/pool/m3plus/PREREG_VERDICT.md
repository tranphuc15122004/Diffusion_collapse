# M3 with a self-verdict on the first token (written before the run, 2026-12-23)

**Why.** (1) The order-only repairs of M3 moved the first token away from the stops but gained nothing (PREREG_M3PLUS.md, result). (2) LLaDA's Yes/No judgement of its own candidate first tokens
has within-question AUC .74 [.68, .80] on non-modal candidates, against .50 for their probability (../verify). (3) Replay on stored runs: q^0.5 x P(yes) keeps accuracy and adds .23 groups on LFstart2.
Points 2 and 3 used the same 50 questions as this run, so this run tests the live decoder, not new questions.

**Method.** Order: M3. When a draw's first token is sampled, its own law q (T 0.6, top-p 0.95) is replaced by q^0.5 x P(yes), normalised. Draws stay independent; other positions keep their law.
Cost: one short row per new candidate token (question + token + 3 masks), counted in `verdict_rows`. No labels, no training. Exponents .5 and 1 are fixed.

**Arms** (LLaDA, few-shot, 50 dev/val questions, new seeds 2323 and 2424): m3; m3_v (M3 + verdict); m3b_v (two-sided M3 with floor + verdict, **primary**); m3b_s (same order, q^0.5, no verdict: control);
lf_hnr (coupled draws, reference); tlc10.

**Criteria** (paired by question, bootstrap CI)
- V1: m3b_v - m3: groups CI > 0 and accuracy point estimate >= -1.
- V2: m3b_v - m3b_s: accuracy CI > 0 with groups point estimate >= -0.05 (the verdict itself does the work).
- V3: m3b_v - tlc10: both point estimates >= 0 and at least one CI > 0.
All three: go to new questions (not test_unseen), chat prompt and Dream. V2 fails: the verdict is dropped as a method.
5e397c1b6435affcd03075d85e54e7e66b8a917872c11d9e1a755bb70f91470c  experiments/reach_dev/pool/m3plus/
f1488ba6147c1fff6c8cd99f6cf4eed0095f1259b4a6fce938f6bb698d82254b  experiments/reach_dev/pool/m3plus/
6789cb9efebbfc1bc78f6f5cc754208a6d4c423b03a2baf3b07f80d798afadf1  experiments/reach_dev/pool/m3plus/
9cbe77b593177c1d03163bbffe013bc54453d38ce0446bee2b2ab97f30c4fb68  experiments/reach_dev/pool/m3plus/

## Result (2026-12-23, 600 cells, no errors, read after all were done)
| Arm | Acc | Recall@8 | Groups | Acc - m3 | Recall - m3 | Groups - m3 | Equal-hit - m3 |
|---|---|---|---|---|---|---|---|
| m3 | 65.2 | 8.59 | 1.57 | | | | |
| m3_v | 65.0 | 9.46 | 1.70 | -.25 [-1.50, 1.12] | +.87 [.23, 1.66] | +.13 [.02, .24] | +.12 [.01, .23] |
| m3b_s, no verdict | 62.2 | 9.25 | 1.84 | -3.00 [-5.75, -.25] | +.66 [-1.10, 2.07] | +.27 [.08, .47] | +.31 [.14, .48] |
| **m3b_v (primary)** | 64.2 | 9.64 | 1.86 | -1.00 [-3.75, 1.75] | +1.05 [-.87, 2.78] | +.29 [.11, .47] | +.29 [.12, .46] |
| lf_hnr, coupled draws | 62.4 | 12.37 | 2.31 | -2.88 [-5.88, .25] | +3.78 [2.24, 5.54] | +.74 [.48, 1.00] | +.72 [.48, .98] |
| tlc10 | 62.9 | 8.88 | 1.67 | -2.38 [-6.75, 1.38] | +.29 [-1.58, 1.94] | +.10 [-.04, .25] | +.08 [-.04, .19] |

- **V1 met, at the limit:** groups +.29 [.11, .48]; accuracy exactly -1.00 against a floor of -1.
- **V2 met:** m3b_v - m3b_s: accuracy +2.00 [.75, 3.38], groups +.02 [-.05, .10]. The extra groups come from q^0.5; the verdict pays back two of the three accuracy points this costs.
- **V3 borderline, not counted as met:** m3b_v - tlc10: accuracy +1.38 [-2.6, 5.3], groups +.19 with a lower bound of .00 (10,000 resamples) or .01 (100,000).
- Verdict of the first token against the final grade (draws of m3b_v): below .3: 10% correct, .3-.5: 44%, .5-.85: 64%, above .85: 96%.
- Cost: median 8, mean 10.5 extra short rows per question, against 256 full rows; no measurable extra time.
- HNR still covers more: m3b_v - lf_hnr groups -.45 [-.69, -.22], accuracy +1.88 [-1.12, 4.75]. The advantage of m3b_v is independent draws, not coverage.
- m3_v looks best at equal accuracy, but it was not the primary arm and has no control without the verdict.
Same 50 questions that suggested the method, LLaDA and few-shot only: this confirms the live decoder does what the replay said, not that the gain holds on new questions.
