# Unified TWIG: fixed before this run, 30 December 2026

The authors required one method for short and long requests, without a step that tells them apart, and locked this version on 30 December 2026. It replaces the version of `b200_cuoi`. Whatever comes out is reported.

## The method, as locked

1. Grow the tree of answers from the left on the decoder's own canvas (64 cells, 128 for Infinity-Chat): 112 rows, nucleus .95, at most 12 tokens a branch.
2. Check every finished answer once: the log odds of Yes, cut at 6.9 on both sides. An unfinished branch has nothing to check and stands at -6.9.
3. Draw eight branches independently, q in proportion to p x P(Yes) / P(No).
4. A drawn finished answer is the draft. Behind an unfinished branch the usual decoder writes on.

Two changes save reads and do not change the law: the output layer runs only on the cells that the tree uses, and a row is not read in a step that cannot change its text. Rounding can differ when fewer rows are read together.

Added on 30 December 2026, before any result of this version was seen by the authors; the law, the seeds and the criteria stay as they are. (a) The decoder does not start when all eight drawn branches are finished answers, and it is left as soon as all eight drafts have their last word. On made-up models the drafts are the same word by word. (b) The .95 nucleus is found without sorting the whole vocabulary; only rounding at its edge can differ. (c) These savings are part of TWIG only. The answers of the other methods are not written again. Seconds: every method, TWIG and the others, is timed in one session with one worker on a card (24 short and 10 long development requests, one seed; EGI + check on short ones only), the others with the code that produced their results. The seconds therefore compare our program with theirs as published; the rows that the model reads are reported next to them, because they do not depend on the program.

Added later on 30 December 2026, again before any result of this version was seen. (d) The sampler computes its numbers for empty cells only; written cells cannot change. The random numbers are drawn for all cells in the old order, so every token stays the same (tested bit by bit on the processor; the program tests its card before it starts and keeps the old sampler if one draw differs). For TWIG only. (e) Drafts with the same canvas are read once. Every method has the same canvas and the same number of steps: 64 cells and 32 steps for short requests, 128 cells and 64 steps for Infinity-Chat. The reads of the tree and of the check come on top of the decoder of TWIG and are counted in the total.

When (d) and (e) were added, the run of the version before was finished (47,408 of 47,408 cells). All of its cells for the other methods are used again; only TWIG runs anew.

Added on 30 December 2026, a third time, before any result of this version was seen by the authors: no number of the version before is used anywhere, so what was measured with it runs again with this one. The law, the seeds and the criteria stay.

- Controls of the tree, both main models, CoverageQA and the 496 questions; everything else is as in TWIG, also what happens behind an unfinished branch. `no_tree`: the leaves are samples from the left (temperature 1, same nucleus) with the same 112 rows, and a leaf weighs as often as it was sampled. `tree_sure`: the surest cell is written first, the usual order of a diffusion model. `tree_step`: one token for each read. `tree_n90`, `tree_n99`: nucleus .90 and .99.
- Other models: SDAR, Qwen and Llama on both sets, LLaDA2.0-mini on CoverageQA. Behind an unfinished branch their own decoder writes on: plain sampling at temperature .6 and top-p .95 for Qwen and Llama, blocks of 32 cells with two cells a step for SDAR and LLaDA2.0-mini. These block models read the tree on their first block of 32 cells, and an autoregressive model reads the next token only.

Added on 30 December 2026 after the self-test on the server, which writes one question for each arm; nothing was scored. If the tree holds no leaf at all, because the model ends the text before its first word, nothing is fixed and the usual decoder writes the whole draft. This happens often with `tree_sure` (the version before: 58 of 95 CoverageQA questions on LLaDA). It applies to every arm.

## What was known when it was locked

- The version before was run on the same test sets, and its partial results were known to the authors: on CoverageQA it had fewer different right answers than SCOUT (-.188), and on the 496 QAMPARI questions its accuracy was below Det for LLaDA (-.94). The change was made for long requests. It was chosen on development questions, not on these results. All test sets have therefore been opened before by an earlier version, also the 496 questions.
- Development, short, LLaDA, 236 questions: accuracy 7.03 against 5.55 for SCOUT and 7.52 for the version before; different right answers .225 against .174 and .214.
- Development, long: incomplete at the time of the lock (LLaDA 10 prompts, Dream 8). SVP was close to SCOUT and above EGI, with wide intervals; usable pairs on LLaDA were .05 below SCOUT. Dream had not been run on short questions.
- Dropped on development questions: four other checks, a smaller tree, a shorter canvas (16 and 32 cells).

## Fixed criteria

Intervals: paired bootstrap over questions, 10,000 samples, 95%, both main models averaged for each question. Seeds are averaged first. Every method is scored from the drafts it wrote, with the seeds of the other methods.

1. 496 QAMPARI questions: more different right answers than Det, EGI, EGI + check and SCOUT; interval above zero and positive for each model.
2. The same set: mean accuracy not below Det for each model.
3. The same set: more different right answers than Det at the same number of right drafts, interval above zero.
4. CoverageQA: 1 to 3 again, secondary.
5. Infinity-Chat, 50 prompts: SVP above EGI for each model; mean SVP not below SCOUT; usable pairs not more than .03 below SCOUT.

The rest is reported without a criterion: all other sets, `only_p`, `only_odds`, 32 and 64 rows, the other ways to grow the tree, other models, seconds.
