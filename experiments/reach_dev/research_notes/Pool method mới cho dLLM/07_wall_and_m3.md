# Offline and probe results on the stop wall and on M3 (2026-12-23, exploratory)

Data: LLaDA-8B-Instruct, 50 dev/val CoverageQA questions, stored generations, no test_unseen. CI = 95% bootstrap by question. Scripts: pool/offline, pool/wall.
"Stop distance d" = distance from the first answer position to the nearest stop token already written.

## 1. The head law depends on the stop distance, not on time
- Stored runs, no content written yet: head entropy .58 at d = 1-2, .76 at 3, .92 at 4-5, .99 at 6-8, 1.01 at 9-32, 1.08 with none. Same curve for Det, TLC10, LFstart2.
- Within-question R2 of entropy: step only .046; stop distance only .282; both .290. At equal distance, early (step <= 12) and late (step >= 20) steps differ by .01-.07.
- Causal probe (one forward pass, stops placed by hand, predictions written first): stop wall at d = 2 lowers head entropy by .55 [.38, .73] (few-shot) and .75 [.53, .97] (chat). ONE stop token gives 90-92% of that. A newline wall gives about half.
  Entropy lost with one stop, mean of both prompts: d=1 .85, 2 .52, 3 .26, 4 .20, 5 .14, 6 .10, 8 .08, 16 .06, close to 1/d. The most likely head changes in 54-58% of questions at d = 2.
- The pre-written range prediction (less than 10% change at d >= 8) held on few-shot (-7.8%) and FAILED on chat (-12.7%): the effect has a weak long tail.
## 2. What the wall removes
- Probe, few-shot, mass kept at d = 2 against no wall: long wrong heads .18, long correct .55, short correct 1.20, short wrong 1.48. So it cuts long answers, wrong ones more than correct ones: accuracy up, coverage down.
- Head law by distance (stored runs): d >= 6 64.7 accuracy / 1.54 groups at 8 draws; 4-5 66.4/1.48; 3 68.0/1.45; 2 69.1/1.33.
- Mixing distances across draws beats the chord by +.09 to +.10 groups [.06, .14]. A uniform mix over four distances against far only: +2.4 accuracy [-.2, 4.9], +.00 groups. Leave-one-question-out choice of the mix gains nothing reliable.
- Probe, canvases whose stop is planted at different distances per draw (2,3,4,5,6,8,16,none) against no wall: +2.6 accuracy [.6, 4.8], +.07 groups [-.03, .17]. This plants stops, so it changes the token law of the stop positions.
- Survival of a head near the wall is not a correctness signal: AUC .55-.61 for non-modal heads, all CIs contain .5.
## 3. The conditionals are not consistent
- If they were, the draw-averaged head law could not depend on an order rule that ignores sampled values. Shift from the empty canvas: total variation .38 (Det), .28 (TLC10), .24 (LFstart2), .12 (prefix17); split-half noise .02-.20.
- Averaging the head law over the 16 likely values of position 2 does not return the direct law: total variation .24 [.20, .28] (few-shot), .35 [.29, .41] (chat). Part of this comes from T = 0.6 and top-p.
## 4. Where M3 writes the first token (6 seeds x 30 DEV questions)
| Order | d=1 | d=2 | d=3 | d=4-5 | d>=6 | content first |
|---|---|---|---|---|---|---|
| M3 | .34 | .14 | .09 | .06 | .06 | .30 (accuracy 56%) |
| PL15 | .36 | .16 | .08 | .05 | .05 | .31 |
| LFstart2 | .18 | .15 | .11 | .15 | .24 | .19 (63%) |
| TLC10 | .26 | .14 | .07 | .07 | .10 | .35 |
| Det | .00 | .60 | .00 | .17 | .03 | .20 |
| EGI | .00 | .03 | .00 | .00 | .73 | .23 |
M3 charges a stop only for content on its RIGHT; nothing in it stops a stop token from landing next to an open first position.
## 5. M3 against other order-only rules (paired, same 6 seeds x 30 DEV questions; these questions were used to select the LF arms)
LFstart1 - M3: accuracy +1.5 [.1, 3.3], recall +1.15 [.47, 1.89], equal-hit +.18 [.06, .32]. LFstart2 - M3: +1.4 [-.2, 3.3], +1.51 [.56, 2.56], +.17 [.04, .31].
leftFloor - M3: +2.1 [.6, 4.0], +1.10 [.22, 2.10]. PL15 - M3: +.1, -.42 (n.s.): on CoverageQA M3's Gini and risk terms add little; its strength is InfiniteChats prefix diversity.
## 6. Proposed repair of M3 (being tested now, no result yet)
Two-sided boundary risk: add the squeeze on open positions to the left of a stop, sum_h c_h [1/(j-h) - 1/(B-h)], with the same weight as M3's right-hand risk. No new constant, order only, exact over pairs, no extra pass.
## 7. Invalid test
The cross-prompt agreement test compared token ids that differ between prompt formats (leading space): discard it.
