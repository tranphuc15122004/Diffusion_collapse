# Locked 2026-12-20 before any generation on these questions
Method (fork7strat): at step index 7 open position 0 as the second commit if it is masked, not already selected and all
revealed tokens are stop tokens; the head token uses one stratified uniform per draw. Step 7 was chosen on DEV only.
Data: CoverageQA val_unseen + test_unseen (115), order = sha256(id); seed 404, then 505. Arms: det, fork7strat, tlc10,
egi, fork7, strat. A time limit may cut the run; analysis uses questions with all of det/fork7strat/tlc10/egi.
Hypotheses (paired by question, bootstrap 95% CI): H1 Recall@8 > Det; H2 Recall@8 > TLC10; H3 equal-hit groups > EGI;
H4 accuracy - Det: lower bound >= -3 points. All four are reported whatever the outcome.
Ablation: fork7 - det (step), strat - det (coupling), fork7strat - fork7.
Replaces the DEV/head-first plan in PREREG.md, under which no cell was generated.
Amendment 2026-12-20, before any scored cell: test_unseen is sealed in this repo and stays sealed unless the owner approves.
First run: val_unseen (20) only, seeds 404,505,606,101,202,707 as time allows; seeds are averaged within question.
