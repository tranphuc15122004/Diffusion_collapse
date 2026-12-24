# Can LLaDA tell which of its own candidate answers are correct? (written before the run, 2026-12-23)

Decides group B of the pool. 50 dev/val CoverageQA questions, no test_unseen. Unit: (question, first token), answer = the most frequent stored text with that first token,
label = the frozen grader on that text. Candidates: first tokens seen at least twice in stored few-shot runs. No decoding, one or two forward passes per candidate.
Signals, wordings fixed here:
- yesno: chat prompt "Question / Proposed answer / Is the proposed answer correct? Answer Yes or No."; log P(Yes) - log P(No) on a one-token canvas.
- yesno_open: same, but only the first token of the answer is shown and three masks follow (the premise of verdict slots, B1).
- back: few-shot prompt with the constraint of the question masked (text after the first that/who/which/whose/with/in/of) and the answer filled in; mean log-probability of the masked tokens (B2).
- views: mean log-probability of the first token under four other wordings of the question (B3).
- contrast: log P(first token | "Correct answer:") - log P(first token | "Wrong answer:") (B4).
- base: log-probability of the first token on the empty canvas (reference). combo: mean within-question z-score of yesno, back, views.
Read-out: within-question AUC, mean over questions, bootstrap by question, for non-modal candidates (main) and for all.
Rule: a signal with AUC < 0.60 is dropped; >= 0.70 opens the verifier methods; between them it is only a component. Seven signals are tried, so any winner needs new questions.

## Result (2026-12-23, 412 candidates, 50 questions; 26 questions have both a correct and a wrong non-modal candidate)
| Signal | Non-modal AUC (main) | All candidates | Verdict |
|---|---|---|---|
| base (probability) | .501 [.391, .609] | .601 | reference |
| yesno, full answer | **.749 [.672, .821]** | .799 [.731, .863] | opens the verifier methods |
| yesno_open, first token only | **.736 [.677, .795]** | .780 [.713, .843] | opens the verifier methods |
| back, constraint read backwards | .653 [.531, .766] | .715 | component only |
| contrast, correct vs wrong prompt | .562 [.462, .663] | .593 | dropped |
| views, four other wordings | .517 [.412, .623] | .611 | dropped (correlation with base .98) |
| combo | .701 [.591, .803] | .754 | not better than yesno alone |
The lower CI limits are below .70, seven signals were tried and all questions are old: needs new questions and Dream.
Replay on stored runs, draws independent (../offline/verctl.py): q^0.5 x P(yes), first token only: LFstart2 65.9/1.54 to 65.5/1.77, TLC10 64.1/1.67 to 63.6/1.87 (accuracy/groups).
Accuracy gained over plain flattening at the same number of groups: +1.40 [.43, 2.40] and +1.17 [.31, 2.15]; full answer +2.62 [.91, 4.84] and +1.77 [.67, 3.33]. Shuffled verdicts gain nothing. Exploratory.

## Second check (written before the run): same questions, chat-prompt first tokens
yesno_open only, computed by the live `Verdict` class; candidates = first tokens seen at least twice in the stored LLaDA chat run (dev/val), correct if at least half of their draws were graded correct.
Prediction: non-modal within-question AUC >= .65. Below .60, the method is not tried on the chat prompt.
Result (2026-12-23 14:52, 403 candidates): non-modal AUC .645 [.548, .735] over 30 questions; probability .571 [.473, .668]. **Prediction missed by .005, above the stop line.**
The verdict is weaker on chat first tokens than on few-shot ones (.736); a chat run is allowed but the expected gain is smaller.

## Third check (written before the run, 2026-12-23 15:10): does the verdict need the masks?
The claim "only a diffusion model can judge an unfinished answer" was never tested. Same 412 few-shot candidates, same question, three ways to show the first token h:
`open` = h + 3 masks (as used in the live runs); `bare` = h alone, no mask (an autoregressive model could do this); `starts` = "The proposed answer starts with: h", no mask.
Rule: on candidates whose answer is longer than one token, if `bare` or `starts` has a non-modal within-question AUC no more than .03 below `open`, the "only a dLLM can" claim is dropped from the pool.
Result (2026-12-23 15:08, 412 candidates, LLaDA, few-shot; non-modal within-question AUC, script ../offline/maskan.py):
| Candidates | open (3 masks) | bare, minus open | starts, minus open |
|---|---|---|---|
| answer longer than one token (218, 17 questions) | .729 [.601, .835] | -.201 [-.308, -.102] | -.155 [-.276, -.033] |
| one-token answer (144, 12 questions) | .666 [.527, .804] | +.019 [-.071, .108] | -.081 [-.216, .055] |
| all (362, 26 questions) | .735 [.675, .795] | -.128 [-.228, -.037] | -.131 [-.240, -.027] |

**By the rule the claim stays.** The masks tell the model that the answer is unfinished; without them it judges the fragment as if it were complete. Where the first token is the whole answer, the masks change nothing, as they should.
Limit: this shows LLaDA needs its masks. It does not show that an autoregressive model cannot do the job with its own wording; that needs a run on one.
