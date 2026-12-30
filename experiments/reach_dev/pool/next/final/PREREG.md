# Final run of p x odds: fixed before any result, 30 December 2026

The authors chose p x odds as the main method on 30 December 2026, from development questions of QAMPARI only. This run applies it once to every evaluation set of the paper. Whatever comes out is reported. Nothing is changed or chosen afterwards.

## The method, as locked

1. Grow the tree of complete answers from the left: 112 rows, nucleus .95 (`orders/core.py`, rule `left`). Merge spellings with `branch.key`.
2. Check every answer once: the log odds of Yes to "Check every condition ..." (`conditions~`).
3. Draw eight answers independently, q in proportion to p x P(Yes) / P(No). No decoding follows.
4. If the tree holds no finished answer, SCOUT writes the drafts.

The tree does not depend on a seed. Accuracy, the number of different right answers and recall at 8 are therefore exact expectations over eight independent draws. Drawn drafts for the seeds of the baselines are scored as well, as a check.

## What was opened before

| Set | Questions | History |
|---|---:|---|
| QAMPARI test, unused part (`q`) | 496 | no model has read them. Development questions were filtered against the answers of the whole QAMPARI test part |
| the same with published passages (`qp`), one for each of five accepted answers (three questions have only 3 or 4) | 496 | no model has read them |
| CoverageQA test | 95 | used by earlier versions of our method; 46 share many answers with a CoverageQA development question |
| QAMPARI simple, shared opening | 500, 86 | used once by SCOUT |
| QAMPARI train pairs with passages | 402 | used once by SCOUT; passages come from the released proofs |
| PopQA; CoverageQA in a sentence | 200; 95 | used by SCOUT |
| Infinity-Chat test | 50 | only to see that the tree finds no finished answer there |

`q` is the primary evaluation. It is the only set that no earlier version has touched.

## Questions and fixed criteria

Intervals: paired bootstrap over questions, 10,000 samples, 95%, both main models averaged for each question. "Each model" means the sign of the mean. Seeds are averaged first.

1. Primary, `q`: more different right answers than Det, EGI, EGI + check and SCOUT. Interval above zero, and positive for each model.
2. Primary, `q`: mean accuracy not below Det for each model.
3. `q`: more different right answers than Det at the same number of right drafts, interval above zero. The same number against EGI is reported. On development questions it was zero, so we do not claim that the method repeats less than EGI.
4. CoverageQA: the comparisons of 1 to 3 again. This is a secondary result, since the set was opened before.
5. Order, `q`: the left tree gives more different right answers than the tree in the usual order of a diffusion model (`sure`), same rows, interval above zero.
6. When, 201 pairs: each token below is written as early as possible, or drawn early but shown to the model only in the last step, or drawn and written in the last step.
   - `first`: token 1. `b`: the token at which the accepted answers of the later question of the pair part. Before `b` is written, everything in front of it is written from the left, in the same way in the three arms, so that they differ in nothing but the time of `b`.
   - Late is worse than early at `b` on questions that part at `b`, interval above zero (different right answers).
   - The loss from a late `b` is larger on questions that part at `b` than on their partners, which part at token 1; the loss from a late token 1 is larger on the partners. Test: the sum of the two differences, interval above zero.

Reported without a criterion: matched coverage everywhere; `simple`, `shared`, passages, PopQA, sentences; p alone, odds alone, SCOUT's constants, fewer rows, nucleus .90 and .99; one token per read (`step`); sampled answers with the same rows and the same check; listed answers with the same check; direct draws from SCOUT's own answers; Base models; autoregressive models; SDAR and LLaDA2.0-mini; seconds of one worker alone on a card; CoverageQA with and without the 46 similar questions and with and without country questions.

Three baselines (TCT, EOSER, TAPS) run with one seed on `q`, all others with two.

## Reference answers

They are in `gold.json`. Only `score.py` opens this file, after the last cell is finished. The programs that hold a model read `questions.jsonl`, which has no answers. Two things there come from the released answers and are used for diagnosis only: the position `b` of the 201 pairs, and the passages.

Missing optional models (Base, autoregressive, block diffusion) do not stop the run. They are then missing from the tables.
