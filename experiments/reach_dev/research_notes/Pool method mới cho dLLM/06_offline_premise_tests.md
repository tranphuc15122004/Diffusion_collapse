# Offline premise tests on existing logs (2026-12-23)

Exploratory, CPU only. 50 CoverageQA questions (30 dev_touched + 20 val_unseen), LLaDA few-shot, head logs seeds 1414/1515. test_unseen not read.
Scripts: `experiments/reach_dev/pool/offline/`. Bootstrap by question. Many signals were tried, so single small p-values are not evidence.

## 1. The replay is a valid free screen for any method that only changes how the head token is picked
| Method | Real run (Acc / groups) | Replay |
|---|---|---|
| HNR | 62.50 / 2.30 | 61.6 / 2.28 |
| HNR with relative gate 0.1 | 64.00 / 1.87 | 64.0 / 1.94 |
| HNR on Det, change in Acc | -2.00 | -1.9 |
Different seeds, same 50 questions, so this is a consistency check, not out-of-sample validation.

## 2. No signal read from the head distribution separates correct from wrong NON-MODAL heads
18 signals (probability at step 0 / at commit under 5 schedules, minimum and mean over schedules, spread across draws, stability over steps, growth,
schedule contrasts, PMI against other questions). Question-mean AUC 0.45-0.61, every 95% CI contains 0.5 (23 questions with both kinds).
Consequence: a method that only re-reads these logits should slide along the known frontier. New information is needed (a second look, another context).

## 3. How good must a verifier be? (simulated score, independent errors, on top of a prior from probability)
| Within-question AUC | Groups at host accuracy (host 65.8 / 1.56; HNR 61.5 / 2.28) |
|---:|---:|
| 0.50 | 1.47 |
| 0.60 | 1.68 |
| 0.65 | 1.83 |
| 0.70 | 2.05 |
| 0.75 | 2.17 |
| 0.80 | 2.20 |
| 0.90 | 2.32 |
Go line for every verification method: within-question AUC >= 0.70 on head tokens, on top of probability.

## 4. "Spread only where the model knows" is wrong
Even with the label "the modal head is correct", HNR restricted to those 35 questions: Acc -5.4 [-7.6, -3.3], groups +0.62. Repulsion costs accuracy exactly where
the mode is right and gains accuracy where it is wrong. Question-level knowledge gates cannot fix the trade-off; a token-level signal can.
Oracle gate on the true per-question change: Acc +1.1 / groups +0.43 (31 questions), so question-level headroom exists only if the change itself is predictable.
Step-0 mass on the nucleus heads predicts whether the MODE is correct (rho 0.52 dev, 0.64 val). Useful as a confidence signal, not as a spreading gate:
gating on it (Acc 61.9 / 2.02) is worse than a random gate at the same rate (63.8 / 1.92) on accuracy.

## 5. Within-step chain (draws committing at the same step see each other), replay
| Host | Host Acc / groups | Chain | Change in Acc | Change in groups |
|---|---|---|---|---|
| Det | 68.2 / 1.20 | 66.3 / 1.62 | -1.9 [-4.6, +0.7] | +0.42 [+0.27, +0.58] |
| prefix17 | 65.5 / 1.56 | 59.7 / 2.44 | -5.8 [-9.7, -1.7] | +0.88 [+0.64, +1.14] |
| TLC10 | 64.0 / 1.69 | 60.7 / 2.32 | -3.3 [-5.7, -1.1] | +0.62 [+0.45, +0.82] |
| EGI | 51.9 / 1.61 | 51.4 / 2.50 | -0.6 [-3.3, +2.2] | +0.89 [+0.65, +1.13] |
| LFstart2 | 66.1 / 1.56 | 61.6 / 2.28 | -4.5 [-7.1, -1.6] | +0.72 [+0.54, +0.91] |
Self-Repulsion already commits paths in sequence within a step, so the chain itself is not new.

## 6. Plain gates stay on the frontier
Relative 0.03-0.2 and absolute 0.01-0.1 gates: 0.09-0.21 groups per lost accuracy point.
