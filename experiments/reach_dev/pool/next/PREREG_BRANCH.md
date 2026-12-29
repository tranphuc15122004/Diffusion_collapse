# SCOUT at every branch point: how the new version is chosen and when it is accepted
Written 29/12/2026, 18:45, before any output of a model on these questions was seen. It replaces PREREG_CHECK_not_run.md, which was never run.

## What the method has to use from the analysis
1. Where: the token at which the answers part decides the answer. The method must find these tokens itself, from the prompt alone, at whatever place they stand.
2. When: that token is drawn from the first distribution and written first, visible to the rest.
3. Which: the model judges complete answers better than its first logits do.
4. How often (new): because the branch decides the answer, the coverage of K independent drafts is D_K(q) = sum_a r_a [1 - (1 - q_a)^K]. The chance q_a of every branch is chosen to make D_K large. SCOUT uses exp(z/T + beta s) instead.

## Data, and what keeps it clean
- Development: QAMPARI development split, 626 questions left by dev_set.py. Dropped: questions used before, questions that share more than a tenth of either answer list or half of the wording with a CoverageQA or QAMPARI test question. Half A (301) to choose, half B (325) to confirm.
- The CoverageQA development questions are not used: 44 of 50 share a quarter of an answer list with a test question. A first look at law 4 on them (29/12, 18:34) gave the idea; every constant is chosen again on half A.
- The 120 generated questions are not used. Reference answers never go to the GPU machine. Half B is not scored before the version is fixed. No test result is read to choose anything.

## Choice on half A
Candidate lists: SCOUT's 16 openings, 32 openings, the tree with at most 64 rows (16 or 32 answers). Judgement r: SCOUT's three questions, the side-by-side list in 2, 4 or 8 reading orders, each alone or averaged. Law: SCOUT's; coverage law with K' in 2..8 and a value lam of repeated answers in 0..2. Score: expected accuracy and expected number of different right answers of eight drafts, computed from the list.
Take the simplest version whose expected accuracy is not below SCOUT's on either model and whose number of answers is within 0.03 of the best such version. Budget at most 256 rows a question, as SCOUT.

## Acceptance on half B, real drafts, one seed, both models, once
Accept if on BOTH models the new version gives more different right answers than SCOUT with the paired 95% interval above zero, and its mean accuracy is not below SCOUT's. Otherwise SCOUT stays and this is reported as tried.
Only after acceptance: one run on the CoverageQA evaluation questions and Infinity-Chat with the five seeds of the paper, whatever the result. The paper then says that both sets had been opened before for earlier versions.

## Amendment 1, 29/12/2026, 19:00, before any output of a model on these questions exists (no machine had been given yet; gpu/ask-next.log)
Made more exact:
- More ways to judge are measured: the list in 1, 2, 4, 8 and 16 reading orders; two other wordings of the list (EVERY, SOME); the list read a second time with the first marks in view (joint); the answer as a reply to "Name something." (prior) and to the question (given); the question read back from the answer (reverse). Prompts are in branch.py.
- The chance of being right r is one of: (a) sigma(a s + b), a and b from one logistic regression for both models, five folds, so that no question is scored by a regression that saw it; (b) the same with the log probability of the search as a second input; (c) exp(beta s), for which the coverage law becomes q_a = max(0, 1 - exp(-gamma (s_a - s*))), s* set so that the chances add up to one. Law (c) has one constant.
- Grids: K' in 3, 4, 6, 8; lam in 0, .1, .2, .4, .8, 1.5, 3; gamma in .1, .15, .2, .3, .5, .8, 1.2; SCOUT's own law with its own constants (T 4, beta 2.5) on every list and judgement.
- "Number of answers" in the rule is the mean of the two models. "Simplest" is decided in this order: fewer different questions to the model, fewer rows, fewer constants, K' = 8 before other values.
To be told with the result:
- At about 18:50 a filter of mine missed a paragraph of the partner's METHOD_VI.md. I saw that a coverage allocation with r = sigma(s), replayed by the partner on the tables of the 95 CoverageQA TEST questions, gives +.043/+.149 answers at -1.07/-.39 points of accuracy. The idea of the coverage law, the lists, the judgements and the rule above were fixed at 18:45, before that. No constant here is taken from those numbers.
- The locked SCOUT was looked at again on its stored test drafts for the reviews (recheck.py). That is not used for any choice here.

## Amendment 2, 29/12/2026, 19:05, still before any output (request 121 for a machine, none given)
- SCOUT's tentative answers are often garbled when names are long, while its real drafts are not. So SCOUT also makes real drafts on half A (seed 1402, job s1). The accuracy that the new version has to reach on half A is the larger of the two: SCOUT's real drafts, or its list.
- Which questions get the tree. G1: those that SCOUT's own test calls short. G2: every question for which the tree finishes at least two answers in its rows; SCOUT's test is then not needed. G2 is taken only if none of the 30 open-ended Infinity-Chat development prompts gets two finished answers and if, on half A, it gives more answers than G1 at an accuracy not below SCOUT's real drafts on both models. Otherwise G1.
- When the tree finishes fewer than two answers, the locked SCOUT is used.

## Amendment 3, 29/12/2026, 19:27, still before any output (no machine has been given on this evening; gpu/ask-next.log)
The user asked for a light test on an L4 first; the larger runs follow on the B200 when the light test is good.
- One job does everything for a question in a single pass (c1, c2): the real drafts of SCOUT (seed 1402), the tree, and the judgements. Only these judgements are measured: the two single questions (conditions, dialog) and the list in up to 16 reading orders, on SCOUT's 16 openings and on the tree with 16 or 32 answers. The list of 32 openings and the other wordings (EVERY, SOME, joint, prior, given, reverse) are left out.
- Half A is put in the order of the sha256 of the question id. The choice is made once, on the first 150.
- The rule of the choice was too tight: it takes the version with the most answers among those that only just reach SCOUT's accuracy, and such a version misses the acceptance rule of half B half of the time by chance. New: the expected accuracy has to be at least two points above SCOUT's on both models (SCOUT: the larger of its real drafts and its list, as in amendment 2). If no version reaches that, the bar goes back to SCOUT's accuracy itself, and this is said. The rest of the rule is unchanged.
- Light check (job d1): the chosen version and SCOUT make real drafts on the next 100 questions of half A, which took no part in the choice (seed 1403, once). The version goes to the B200 if on both models it gives more different right answers than SCOUT and its mean accuracy is not more than two points below SCOUT's (the noise of 100 questions). Otherwise it is reported as tried and SCOUT stays.
- Half B stays closed until the B200 run. Its rule is unchanged.

## Amendment 4 (29/12/2026 19:44, before any output of a real model)

1. Colab has had no machine since 18:43 (A100, L4 and G4 asked in turn). If it stays so, the same light job can run on the B200 instead: package `b200/b200_nhe.tar.gz`, the same 150 questions of half A, seed 1402, and the tree on the 30 open-ended development prompts. The choice is made as in amendment 3, once.
2. In that case the light check on 100 further questions is left out: the next run is on the same machine, and half B answers the same question with 325 questions.
3. The run on the B200 after the choice (package `b200_day_du`) has, in this order:
   - half B, the locked SCOUT and the new version, five seeds (1401, 1501, 1601, 1701, 1801) instead of one. Values are averaged over the seeds for every question. The rule of acceptance is unchanged: on BOTH models the paired 95% interval of the difference in different right answers lies above zero AND mean accuracy is not below SCOUT's.
   - the new version, once, on the 95 CoverageQA and 50 Infinity-Chat test questions with the five seeds of the paper, and on the 95 questions behind "One example is" with their two seeds (505, 606), where the answers part behind token 1.
4. The rows of the last two parts come back in the same file. They are scored only if half B is passed. If it is not passed, they stay unread and are deleted.
5. Where the new version hands a request to the locked SCOUT, no drafts are written again: with the same seed they are SCOUT's.

Why: one trip to the B200 instead of two, and five seeds are what the paper reports. Nothing here depends on a result.

## Amendment 5 (29/12/2026 20:33, before any output of a real model: no machine has been given, the package of 19:45 has not come back)

The user asked for a light combination of SCOUT and the tree in which accuracy and recall at 8 both rise and the drafts are faster (20:05, 20:06), without any leak of labels (20:08), and with the branch point at its centre (20:28).

1. The light version, fixed now (`method.LIGHT`): SCOUT's own test of 17 rows; for short answers the tree with 64 rows and its 16 likeliest complete answers; SCOUT's three checks; SCOUT's formula q ~ p^(1/4) e^(2.5 s) with SCOUT's constants. Each draft draws one complete answer, alone. Behind the last branch point nothing is decoded. 115 rows instead of 256. No constant is fitted on any answer. When every answer is one token long this is SCOUT itself (verify.py, on the locked code). `method.FAST` is the same with the list alone as the check, in eight reading orders: 89 rows.
2. Two spellings are one answer when they differ in capitals, outer quotes, a final period or a leading article. The scorer's rule, used until now, dropped the answer "A" and merged "Vitamin A" with "Vitamin".
3. Choice, once, on all 301 questions of half A when the run is on the B200, on the first 150 when it is on Colab. Measures: expected accuracy and expected recall at 8 of eight independent drafts. SCOUT counts with its real drafts or its own table, whichever is higher, for each measure. Candidates: SCOUT's formula on the tree with 33, 64 or 128 rows (16 answers) or 64 rows (32 answers), seven ways to check, 28 versions. All four differences (two measures, two models) have to be above zero. The strength of a version is its weakest difference in standard errors. Within half a standard error of the strongest, the version with the fewest rows is taken. Another law (one-constant bar; calibrated coverage law) is taken only if it is stronger by more than one standard error. If no version raises both measures on both models, SCOUT stays. This replaces the choice of amendment 3 (two points of accuracy, then most answers).
4. Confirmation on half B, once, for that one version (`score.py confirm` refuses a second one): on both models the paired 95% intervals of recall at 8 and of the number of different right answers lie above zero, and mean accuracy is higher than SCOUT's. The paper says "raises accuracy" only where that interval excludes zero as well. The median time of eight drafts, measured after SCOUT's in the same worker, has to be below SCOUT's.
5. SCOUT has one seed (1401) on half B instead of five, and the new version its exact expectation. Reason: the spread between questions is about 30 points of accuracy, the spread between eight drafts of one question at most 18; five seeds instead of one would narrow the interval by about a tenth and cost an hour.
6. One trip (`b200/b200_gop.tar.gz`, replaces `b200_nhe`): half A, the open-ended prompts, half B, then block D. The machine does not know the version. Test questions are not in this package; they run after half B is passed, in a package of their own.
7. Controls, fixed now and reported whatever they say: without the tree (SCOUT's sixteen openings, same check and formula); without the check; the favourite alone; even shares among the answers marked Yes; the eight best answers once (not independent, for reference); drafts decoded behind the last branch point against drafts written straight (block D, 150 questions); the gain on questions in which some answers part behind token 1 against questions in which all part at token 1; different right answers at equal numbers of right drafts.
8. (added 20:39, still before any output) The light check on Colab, job d1 of amendment 3, real drafts on 100 questions of half A that took no part in the choice, now asks for the same things as the user: mean accuracy and mean recall at 8 above SCOUT's and a lower median time, on both models (`confirm.py`). It decides only whether the version goes on to the B200. Half B is opened by `b200/score.py` and by nothing else.

Why: with 56 versions and a judge that knows nothing, one version passed the choice by chance on made-up data. The choice alone therefore proves nothing; half B does.

## Amendment 6 (29/12/2026 21:14, before any output of a real model: no machine was ever given on Colab, and no package has come back)

Found while the method was read again at the user's request, with made-up models only. The package of 20:40 (`b200_gop`) holds the four defects below; if it was run, its output will not be read.

1. The chances of token 1 come from the row that SCOUT itself reads first, the decoder's own empty canvas of 64 masks. Before, the tree read them on 16 masks, so the two versions could start from different chances.
2. Where one token is certain at the first cell, SCOUT decides nothing and makes no test. Its answers may still part behind that token (Google Docs, Google Meet). The same test is now made on that one token (2 rows), and the tree answers when the text is short. Before, all these questions went back to SCOUT.
3. A cell is a branch point only when everything on its left stands written. A cell behind tokens of the same pass is read again with them in view (one row). Before, a model that hesitates because it cannot see the word before could open a branch where there is nothing to choose.
4. Rows are numbered one by one, so that a stored deep tree, cut at n rows, is the tree that n rows grow. Before, the number was that of the round, and most stored lists cut at 33 rows held answers that the method would not have found yet.
5. Choice and confirmation use the field `short` (the test of point 2) instead of SCOUT's kind.
6. Only the formula q ~ p^alpha e^(beta s) with SCOUT's constants (alpha 1/4, beta 2.5) can be chosen. The two other laws (one-constant bar, calibrated coverage law) are printed beside it and cannot win. This takes out the last sentence but one of point 3 of amendment 5. Reason: one formula for the whole paper, the maximum of alpha E[log p] + beta E[s] + H; without the check it is the power distribution of Fang et al. (COLM 2026, proposition 3), with one answer behind every opening it is SCOUT. `math_check.py` checks this with numbers.
7. Controls added: the tree without the check at p^(1/4), which is the published power distribution; even shares among all openings; the eight likeliest answers once, as in leaf enumeration; the gain on questions with a certain first token.
8. The user runs the B200 directly (21:10), so the light check on Colab of point 8 of amendment 5 is dropped. The package is `b200/b200_gop2.tar.gz`, sha256 9b9b111fc605951e.

Unchanged: the halves (A 301 questions, B 325), the 28 versions, both measures on both models, the weakest difference in standard errors, half a standard error, the fewest rows, one confirmation on half B, the seeds.

## Amendment 7 (29/12/2026 21:28, before any output of a real model: the package `b200_gop2` was sent at 21:15 and nothing has come back)

The user asked for more speed (21:20). Only the way to the same table changes; the formula, its constants and the drawing of the drafts stay.

1. The tree starts from the rows that SCOUT's own test has read (up to 16) and does not read them again. The limits therefore count new rows: 16, 48 and 112 instead of 33, 64 and 128 in all.
2. The search stops when its list is final. An answer behind an open branch is at most as likely as the branch, so once the last answer of the list is at least as likely as every open branch, no further row can change the list. On 40 made-up questions the list then held the sixteen likeliest answers of a full enumeration every time (`verify.py`).
3. A check with one row for each answer is read in one call instead of one call for each length: shorter rows are filled up with the end-of-text token behind the mark. The earlier form stays among the candidates. That makes eight ways to check instead of seven, and 32 versions instead of 28. `LIGHT` and `FAST` are at most 99 and 73 rows; SCOUT is 256.
4. Among the versions within half a standard error of the strongest, the one with the fewest calls of the model is taken (before: the fewest rows). The numbers of rows and calls are the means that the stored search shows, not the limits.
5. The time condition of point 4 of amendment 5 is read from `light` or `fast`, whichever needs at least as many calls as the version taken. If the version needs more calls than both, its own time in the test package decides.
6. The package is `b200/b200_gop3.tar.gz`, sha256 b3d5f6175d21e0f6. If `b200_gop2` has been run instead, its output is read with the code of amendment 6 (kept in `b200/gop2_code`) and by the rules of amendment 6; half A and half B are then used up, `b200_gop3` is not run, and the faster code is timed in the test package. Whichever file comes back first is the one that counts.

Unchanged: the halves (A 301 questions, B 325), both measures on both models above zero, the weakest difference in standard errors, half a standard error, one confirmation on half B, the seeds, the controls.

## Note after the fact (written in the night of 29/12/2026, after the output of `b200_gop3` had been read; it changes no rule)

1. `b200_gop3` came back at 22:35. Half A was scored and the version chosen, half B was opened at 22:36 and scored once, both by another session of the user with `choose.py` and `b200/score.py` as they stand here (`b200/analysis_gop3/`). Version taken: 112 rows, 16 answers, `conditions~+list:4`, gate G1 (X16). Half B: accepted by point 4 of amendment 5. At equal numbers of right drafts the gain in different right answers is +0.008 [-0.009, +0.025] and +0.018 [-0.001, +0.043], so "more diverse at equal accuracy" is not shown.
2. Point 2 of amendment 7 says that a final list cannot change any more. This is exact for strings of tokens. Two spellings of one answer are merged afterwards and their chances added, so a spelling that is still unread can in principle lift an answer that stands just outside the list. The list is therefore final up to such merges. Found by reading the code after the output had been opened; nothing was changed.
3. The time of X16 itself has not been measured yet (point 5 of amendment 7); it is measured in `b200_branch_test`.
4. `next/rift/` (trial name RIFT, 29/12 about 23:20) and its package `b200_rift` come from another session. They are not part of this plan. Mode `full` would open 496 QAMPARI test questions that nobody has used and both test sets of the paper.
5. A follow-up on half A and half B with rules of its own, written before any output: `next/twoway/PREREG.md` (reading the branch point in four orders, and checking an answer by filling the question back in). It is a second look at half B and says so.
