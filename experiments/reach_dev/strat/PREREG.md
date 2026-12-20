# Stratified token noise: locked before any generation (2026-12-20)
Method: u[draw,pos] = (perm[pos][draw] + V[draw,pos])/8 (permuted stratification) with inverse-CDF sampling, fresh per step. No tuned constant.
Arms: iid, strat (strict Det order); head, headstrat (position 0 revealed at step 0); TLC10, EGI on val.
Data: CoverageQA dev_touched (30) then val_unseen (20); test_unseen untouched. Seeds 404, then 505 if time.
Primary: distinct correct groups/question and Recall@8, strat - iid and headstrat - iid, paired by question.
Guard: accuracy difference; strat vs iid has equal expectation per draw by construction.
Amendment 2026-12-20, before any generation: replaced the shifted lattice by permuted stratification, because only the latter guarantees coverage >= iid for arbitrary token sets.
Amendment 2 (2026-12-20, before any generation): stratifying every (step, position) does not carry the bound to the
final answer (K=2 counterexample: 0.50 vs 0.75 iid). Now only the answer-head uniform of each draw is stratified;
this supersedes the Method line above. Secondary report: achieved gain against the ceiling min(1, 8*p_group).
