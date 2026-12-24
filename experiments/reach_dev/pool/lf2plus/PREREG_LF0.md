# LFstart2 with the first token opened at step 0 (written 2026-12-23 before the run and before reading any score of PREREG_LF2.md or PREREG_LF2_FEWSHOT.md)

**Idea.** A stop token near the first position halves its entropy, and the first 8 steps of Det write only stops. LFstart2 opens the first token at step ~17 on average, after stops are already there. Opening it at step 0 avoids the squeeze completely.
Earlier attempts to open early lost accuracy and nothing paid for it (fork7strat, held-out run, unfavourable). The self-verdict is a signal that can pay. At step 0 the canvas is empty, so all eight draws share one law p; a stratified
draw then reaches every token v with probability min(1, 8 p(v)), the largest value any coupling with these marginals allows.

**Method `lf0_vs` (primary).** Step 0: first token drawn from q^0.5 x P(yes | question, first token), stratified over the eight draws. Afterwards LFstart2 as it is. Same constants as lf_vs.
Controls: `lf0` (step 0, q, independent), `lf0_ss` (step 0, q^0.5, stratified, no verdict).

**Replay** (`offline/lf2_early.py`, few-shot, same 50 questions, assumes accuracy depends on the first token only): LFstart2 65.9 / 1.55 groups; lf_vs 65.5 / 1.91; lf0 62.4 / 1.59; lf0_ss 61.4 / 2.34; **lf0_vs 64.0 / 2.37**.
Step 0 was chosen for the reason above, not as the best of the replayed steps (steps 1 and 2 lose less accuracy and gain fewer groups).

**Runs.** LLaDA, 50 dev/val questions. Chat: seeds 9393 and 9494 on Modal A100, compared with lfstart2, lf_vs, m3, det, tlc_off32 of the same seeds and GPU type. Few-shot: seeds 9595 and 9696 on the A30 server, same references plus egi_paper. 300 cells each.

**Criteria** (by question, bootstrap 95% CI), judged for each prompt
- E1: lf0_vs - lfstart2: Recall@8 CI > 0 and accuracy point estimate >= -2.
- E2: lf0_vs - lf0_ss: accuracy CI > 0 and groups point estimate >= -0.10 (the verdict pays for the early opening).
- E3: lf0_vs - tlc_off32: Recall@8 CI > 0 and accuracy point estimate >= -2.
- E4: lf0_vs - lf_vs: groups CI > 0 and accuracy point estimate >= -2 (opening early adds something).
- E5: lf0_vs - egi_paper: accuracy CI > 0 and Recall@8 point estimate >= 0 (chat: EGI from the A30, descriptive).
**Decision.** E1 and E2 in both prompts: lf0_vs becomes the main candidate, to be tested on new questions and Dream. E2 fails: early opening is dropped again. No constant changes after the run; test_unseen not used.
**Prediction.** E1, E3, E4 met on recall; E2 met few-shot, unsure in chat; the accuracy sides are the risk, because the replay does not model what happens after an early commit.
**Known neighbours.** Branching on first tokens of an autoregressive model (chain-of-thought decoding), EGI (early, hot first steps), our HNR (coupled draws). Breaks three locks of the partner's protocol, like lf_vs.
47b4897d76bdaca55dfae91e3d65843489e58f39f2f0eafb81d981a5306275c9  experiments/reach_dev/pool/lf2plus/run_lf0.py
dfbcf0ecb1ee29ebbb4e7977d579ce9720c697fae757f92a6cee3738b885a1db  experiments/reach_dev/pool/lf2plus/lf0_job.py
ef7c77a2e05ef47ea7a43123828fcd84531d4b912b39cc912f03b6c5778967d7  experiments/reach_dev/pool/lf2plus/head.py
96aedd8d50e228e7fbffce67a1fa93594ea36c156efd189719a789ddb848bc16  experiments/reach_dev/pool/lf2plus/run_lf2.py

Before any scored run: the assertion in run_lf0.py compared with step 0, but steps are numbered from 1; only that check changed. New hash:
d871530013314141b821c714b8ccdf3887c8324f0b4916f5cd4823a9e9db11b9  experiments/reach_dev/pool/lf2plus/run_lf0.py
5b65c18151218103e768a905817c87de0ddbd7bc003c7041454d2fcec235f1bb  analyze_lf0.py

## Result, chat prompt (2026-12-23, 300/300 cells, no errors; compared with the 800 cells of PREREG_LF2.md, same seeds)
| Arm | Acc | Recall@8 | Groups |
|---|---|---|---|
| **lf0_vs** | 61.00 | **11.63** | 2.13 |
| lf0_ss, no verdict | 59.12 | 11.91 | **2.20** |
| lf0 | 62.00 | 8.78 | 1.55 |
| lf_vs | 62.00 | 10.49 | 1.94 |
| lfstart2 | 60.88 | 8.71 | 1.54 |

- **E1 met:** - lfstart2: recall +2.91 [1.32, 4.72], accuracy +.12 [-4.00, 4.38].
- **E2 met:** - lf0_ss: accuracy +1.88 [.12, 3.75], groups -.07 [-.16, .02]. Lower bound close to 0.
- **E3 met:** - tlc_off32: recall +3.90 [2.56, 5.33], accuracy -.12 [-4.62, 5.00].
- **E4 met:** - lf_vs: groups +.19 [.02, .37], accuracy -1.00 [-5.00, 3.12].
- - m3: recall +4.02 [2.23, 6.06], accuracy +.12 [-5.00, 5.88]. - det: accuracy +3.50 [-2.62, 10.50] (A3 holds), recall +5.52 [3.53, 7.78].
- Opening at step 0 alone does nothing (lf0 - lfstart2: groups +.01, accuracy +1.12): the gain needs the flatter, stratified draw.

## Result, few-shot prompt (2026-12-23, 300/300 cells on the A30, no errors; compared with the 900 cells of PREREG_LF2_FEWSHOT.md, same seeds)
| Arm | Acc | Recall@8 | Groups |
|---|---|---|---|
| **lf0_vs** | 65.50 | **11.93** | **2.40** |
| lf0_ss, no verdict | 62.88 | 11.56 | 2.35 |
| lf0 | 64.12 | 8.95 | 1.81 |
| lf_vs | 64.25 | 9.95 | 1.96 |
| lfstart2 | 65.50 | 8.07 | 1.53 |
| egi_paper | 55.38 | 9.79 | 1.99 |
| tlc_off32 | 64.88 | 8.03 | 1.43 |
| m3 | 66.25 | 7.87 | 1.42 |
| det | **67.88** | 7.04 | 1.20 |

- **E1 met:** - lfstart2: recall +3.86 [2.50, 5.32], accuracy .00 [-3.75, 3.75]. **E2 met:** - lf0_ss: accuracy +2.62 [1.00, 4.75], groups +.05.
- **E3 met:** - tlc_off32: recall +3.90 [2.14, 5.74], accuracy +.62. **E4 met:** - lf_vs: groups +.44 [.22, .66], accuracy +1.25.
- **E5 met in both prompts:** - egi_paper: few-shot accuracy +10.12 [5.25, 15.38], recall +2.14 [.83, 3.67]; chat accuracy +7.62 [3.62, 12.00], recall +1.97 [.36, 3.86] (chat EGI ran on the A30, the other chat arms on an A100).
- A3 against det fails with this prompt: accuracy -2.38 [-7.88, 3.12] (holds in chat).
**By the locked rule (E1 and E2 in both prompts) lf0_vs is the main candidate.** Same 50 old questions, LLaDA only: still needs new questions (it is an arm of PREREG_FJS.md).
