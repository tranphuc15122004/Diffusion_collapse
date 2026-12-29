# Stronger self-check for the first token (written 29/12/2026, before any new score was computed)

Goal: more different right answers than SCOUT without losing accuracy. The rule of SCOUT stays (one table for the first token, eight independent drafts); only the check score s may gain one term: s' = s + c * t, then the weight beta is chosen again.

Data: the 50 CoverageQA development questions, the stored 16 candidates and their tentative answers of LLaDA and Dream Instruct. No test question is read. These development questions were used before to choose SCOUT's constants.

New terms t (four, fixed here): strict (is any condition violated, sign reversed), grade (the answer is graded as a teacher would), recall (the model first writes one fact about the answer, then judges with the fact in view), pmi (log probability of the answer's tokens after the question minus after "Name something.").

Read-out: expected accuracy and expected number of different right answers in eight independent drafts, computed from the list.

Adopt a term only if, on BOTH models, constants (c, beta) chosen on 25 questions give on the other 25 (mean over 200 random halves) at least +0.10 answers with accuracy not below SCOUT. Otherwise SCOUT stays. A pass is a development result only; a test run needs its own registration, and the paper must say the test sets had been opened before.
