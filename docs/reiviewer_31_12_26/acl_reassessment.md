# Too Late to Branch — ACL 2027 mock review

Private working draft for the authors, 30 December 2026. I assessed the [25-page manuscript](../../overleaf_paper/main.pdf) and then checked the available research records separately. I have seen a previous draft and given revision advice. I did not read the other reviews in this folder. The scores reflect my assessment of this submission, without assuming any future changes.

## Assessment

**Overall 4/5, conference level.** Soundness 3.5, excitement 4, reproducibility 3, confidence 4. On the [ARR scale](https://aclrollingreview.org/reviewform), 4.5 signals borderline award consideration. The central intervention earns my 4. The remaining uncertainty concerns how far that intervention explains the performance of the proposed decoder.

The result I would tell another researcher is that a model can become **more likely to produce a correct answer while becoming less likely to produce different correct answers**. Holding the writing schedule fixed lets the authors ask separately when the opening is chosen and when the remaining positions can use it. The second question makes this a particularly useful empirical paper.

## Comments to the authors

### Contribution and novelty

[Ni et al.](https://proceedings.mlr.press/v306/ni26e.html) already identify delayed uncertain choices as a possible source of collapse. [Jeon et al.](https://arxiv.org/abs/2609.34509) show how selecting positions using sampled-token probabilities can suppress rare draws. [Che et al.](https://arxiv.org/abs/2610.24795) directly intervene on a designated choice. Against this background, the most original contribution here is the combination of a **moving answer choice** and a **fixed-schedule replay** measuring distinct correct answers. The results can coexist with prior findings about Pass@K. A decoder can find one solution reliably and still repeatedly miss the rest.

### What the evidence establishes

1. **Position, §3.2 and Figure 2a.** The required phrase is an intuitive sanity check. The 201 natural pairs provide stronger evidence. With passages, the matched advantage of broadening the appropriate position switches with the answer set, by 0.34 [0.24, 0.44] and 0.53 [0.42, 0.64] answers per pair. The paper appropriately reports the inconclusive comparison without passages. Keep both findings together.
2. **Timing, §3.3 and Figure 2b.** I recalculated the four replay conditions from 12,160 archived drafts. At matched correct counts, drawing early instead of late with the token visible gains 0.190 [0.081, 0.311] and 0.178 [0.052, 0.308]. Showing an early draw instead of hiding it gains 0.109 [0.047, 0.180] and 0.140 [0.069, 0.217]. These agree with the manuscript. The scope is the tested replay on CoverageQA.
3. **Practical impact, §5.2.** From the stored means, first hits account for 48% of the raw QAMPARI gain on LLaDA and 65% on Dream. The remaining gains are 0.048 and 0.073 answers beyond the first per batch. These are descriptive quantities. They differ from the matched-count estimate, which changes the number of correct draws being compared. The revision makes the distinction much clearer.
4. **What checking buys, §5.4 and A21.** Holding finished candidates fixed is an informative control. On CoverageQA the check buys 4.62 and 5.91 percentage points of expected accuracy at a cost of roughly 0.10 distinct answers. On QAMPARI, simply restricting likelihood sampling to finished leaves gives 0.257 and 0.327 answers, close to the full method's 0.238 and 0.332. This explains when the additional check is useful. On LLaDA QAMPARI the within-finished ranking effect on raw coverage is actually negative, −0.017 [−0.030, −0.005]. State that explicitly.

### Major concerns

**1. The timing contrast on natural pairs has a different interpretation from the broadening contrast.** In §3.3 and A3 the timing contrast is +0.219 [0.113, 0.325] raw answers per pair. Applying the same contrast to accuracy gives +5.97 percentage points using the stored means. A change in correct counts could contribute. The raw interaction also differs descriptively across models, +0.070 on LLaDA and +0.368 on Dream. There is no model-difference test here. Even on shared openings, delaying token 1 costs more in absolute terms than delaying the branch token, 0.24 versus 0.13. What changes is the relative penalty across question types.

Report the timing contrast after matching correct counts. Within each question and seed, use one minimum across the four early/late × token 1/branch conditions, retain ties below two, and report how many comparisons are informative. Average seeds and bootstrap the 201 intact question pairs. If the result is imprecise, describe this as a difference in total coverage and keep the matched claim specific to broadening and CoverageQA replay. Move the sentence on late-visible accuracy up to the replay paragraph so readers can identify its dataset.

**2. The decoder comparison needs a clearer account of what the tree adds.** Prefix at temperature 0.6 already recovers about half of the raw improvement over confidence order. The tree uses temperature 1. Table A13 helps here. Under the same read budget, checked independent samples at temperature 1 yield 0.161 and 0.256 answers against TWIG's 0.238 and 0.332. Bring that comparison into §5.4 with paired intervals. This gives readers a more informative comparison than attributing the entire remainder over Prefix to branching. If the authors want a separate claim about serial order, add a temperature-1 Prefix run with the same nucleus. The existing mechanism paper can stand without it.

**3. Matched coverage needs one sentence about its denominator.** At zero or one shared correct draw, every comparison ties. Thus the average depends on how often both methods succeed repeatedly. The QAMPARI gap over EGI of +0.002 [−0.004, 0.008] leaves the conditional difference on informative batches unresolved. Report the fraction with at least two correct draws on both sides, ideally alongside the already reported matched differences. Avoid interpreting a small average as equivalence.

### Presentation and technical details

- **Abstract.** Put one replay estimate before the QAMPARI means. For example, “With the writing schedule fixed, drawing the opening late reduced the number of distinct correct answers by 0.19 on LLaDA and 0.18 on Dream at equal counts of correct drafts.” The opening anecdote and the abstract would then lead to the same discovery.
- **§3.3, lines 299–302.** From the archived drafts the late-visible accuracy changes are +1.18 [−4.54, 6.78] and +3.68 [0.59, 6.91] percentage points. Round the first to 1.2. Describe the increase as a point estimate on LLaDA. Dream supplies the clearest evidence of a trade-off.
- **§4.** The qualification on Proposition 1 is sound. The proposition addresses a locally normalized reference law. The implemented sampler filters and reweights leaves. Its proof can stay in the appendix. More theory would add little. Identify the temperature of the tree when defining its probabilities.
- **§5.3 and A4.** The diagnostic branch in §3 is token-based. A4 uses words and the two estimates refer to different units. Clarify what is stripped from the required sentence and distinguish the reference word from the partner's own modal position. Only 29% and 32% of leaf pairs split at the later reference word. The increase relative to partners is informative even though most pairs still split at word one.
- **Pages 6–8.** Figure 2 is the most informative figure. Table 4 is the clearest summary of the trade-off. Page 8 displays three tables together. Move Table 3 to the appendix, retain its paired-question result in prose, and move the Infinity-Chat columns out of Table 2. The main paper can then give more space to the matched results and the finished-only control. The long-response analysis is candid about the usability filter and limited evidence on Dream.
- **Reproducibility.** Include the split IDs or the precise exclusion rule taking 500 QAMPARI composition and intersection questions to 496. Refresh the baseline seed manifest for the final tables. The archived unified summary and Table 2 give different QAMPARI values for TCT, TAPS and EOSER. The [follow-up run plan](../../experiments/reach_dev/pool/next/rate/plan.py) specifies an additional seed, a plausible explanation. I could not verify the merged rows from that plan alone.

## Author-only checks against the project records

These observations use files outside the PDF. They should inform the revision. A reviewer given only the manuscript would have no access to these records.

The [internal evaluation plan](../../experiments/reach_dev/pool/next/unified/PREREG.md) lists two additional comparators. The [stored report](../../experiments/reach_dev/pool/next/unified/results/KET_QUA.md) gives the following paired differences in raw distinct answers, averaged over the two models.

| TWIG minus comparator | QAMPARI, 496 questions | CoverageQA, 95 questions |
|---|---:|---:|
| EGI with a check | +0.088 [0.062, 0.116] | −0.052 [−0.158, 0.055] |
| SCOUT, the internal comparator | +0.047 [0.023, 0.072] | −0.145 [−0.247, −0.045] |

These controls strengthen the QAMPARI result and qualify the CoverageQA interpretation. On CoverageQA the accuracy difference over checked EGI is +2.08 [−0.34, 4.53] points, much less than +16.55 against ordinary EGI. Explain the different checks and budgets. Two rows in the existing appendix plus one main-text sentence would suffice. The internal plan also records earlier access to partial results from a predecessor on the evaluation sets. Explain the sequence of development decisions and what was frozen. The paper already reports the LLaDA accuracy drop. State that this missed the planned per-model mean accuracy target. These records do not establish that test results were used for tuning.

**Additional exploratory result.** Recalculating all four CoverageQA conditions at a common correct count, the advantage of drawing early is larger when the opening is visible. The interaction is +0.095 [0.034, 0.163] for LLaDA and +0.093 [0.033, 0.156] for Dream. The four-way minimum reaches two in 108/190 and 97/190 question–seed batches. This is a useful sensitivity analysis for the existing figure. The two replay effects should not be added together as independent components of TWIG's gain.

## Bottom line and verification limits

I would keep the paper empirical and lead with the interventions. A stronger version can be shorter. The first priorities are to restore the checked comparisons and clarify the paired timing result. I see little value in adding another broad benchmark sweep.

I used the [control summary](../../experiments/reach_dev/pool/next/control/results/summary.json), [unified summary](../../experiments/reach_dev/pool/next/unified/results/summary.json), and [replay audit](../../experiments/reach_dev/acl2027_revision/check_replay.py). Replay intervals use 20,000 paired question bootstraps after averaging two seeds. I did not regenerate model outputs, independently reconstruct the finished-leaf distributions, or verify every reference. This is an AI-assisted author-side assessment. The author remains responsible for interpreting the evidence. The review process used the peer-review checklist from Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026), [Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).
