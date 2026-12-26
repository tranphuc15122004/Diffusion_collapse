# Draw-level mechanisms of diversity loss and accuracy loss (LLaDA-8B, CoverageQA, 8 draws, 32 steps, 64 tokens)

> Paths written as `code` without a link (`colab_runs/leftruns`, `headstrat/cells`) hold per-question results. They stay on our machine and are not in this repository.

Data and definitions (applies to every section)

- **HS**: `experiments/reach_dev/headstrat/cells/*.json`: arms lf_strat, lf_iid (LFstart2 ± head-token stratification), det, tlc10, egi. Seeds 808/909/1212/1313, 50 questions (30 dev_touched + 20 val_unseen), so 200 cells and 1,600 draws per arm.
- **CR**: `experiments/reach_dev/colab_runs/**/cells/*.json`: arms LFstart2, leftFloor, GuardFloor, rcd05, det, tlc10, egi, with seeds 101/202/404/505/606/707 on 30 DEV questions (180 cells per arm). **LF065 and LF085 exist only for seeds 101/202** (60 cells, 480 draws, from `colab_runs/leftruns/lf19/refine`). There are no LF065+stratification cells on disk, so lf_strat (LFstart2+strat) is the closest proxy.
- No test_unseen cells were read (the loader asserts this). The same (seed, question, arm) key appears in several directories 390 times, and the ids were identical in all 390, so each key was kept once.
- "Head" is the first non-EOS token id, where EOS means 126081 or 126348. In 99.6–100% of draws this is position 0. Two draws are a "duplicate hit" when both are correct and in the same `groups` id. "Wasted hits" = hits − distinct correct groups.
- No LLaDA tokenizer is cached locally, so token meaning comes from `texts`. Gold lists come from `data/frozen/coverageqa.jsonl`.
- The analysis scripts are in the session scratchpad (`a1.py` … `a8.py`, plus `common.py`). Each table below names the script that produced it.

## Q1. How many hits are wasted duplicates, and is the group already fixed by the first k tokens?

### Takeaway
68–79% of correct draws repeat a group that another draw in the same cell already found. **Diversity is decided at the head token.** Same-group correct pairs share token 0 in 97.5–100% of cases for every non-EGI arm, and they are usually completely identical strings (87–99%). Correct pairs in different groups almost never share token 0 (0–0.5%), and they never share tokens 0–1 (0.00% in every arm).

### Cited Findings
- HS, per cell (a1.py over `headstrat/cells`, n = 200 cells per arm):

| metric | lf_strat | lf_iid | det | tlc10 | egi |
|---|---:|---:|---:|---:|---:|
| acc % | 64.44 | 64.31 | 68.62 | 62.25 | 50.50 |
| hits / cell | 5.16 | 5.14 | 5.49 | 4.98 | 4.04 |
| distinct correct groups / cell | 1.61 | 1.46 | 1.18 | 1.60 | 1.50 |
| wasted hits / cell | 3.54 | 3.69 | 4.31 | 3.38 | 2.54 |
| wasted / hits % | 68.8 | 71.6 | 78.5 | 67.9 | 62.9 |
| distinct heads / cell | 2.85 | 2.65 | 1.91 | 2.99 | 3.26 |
| same-group correct pairs (n) | 1933 | 2058 | 2901 | 1805 | 1286 |
| … share token 0 % | 99.5 | 99.3 | 100 | 99.6 | 93.5 |
| … share tokens 0–1 % | 96.2 | 95.9 | 99.6 | 88.9 | 60.2 |
| … share tokens 0–2 % | 95.2 | 95.1 | 99.2 | 85.7 | 47.7 |
| … identical string % | 95.2 | 95.0 | 99.2 | 85.1 | 32.1 |
| different-group correct pairs (n) | 1250 | 1123 | 745 | 1164 | 1017 |
| … share token 0 % | 0.16 | 0.45 | 0.00 | 0.00 | 0.79 |
| … share tokens 0–1 % | 0 | 0 | 0 | 0 | 0 |

- CR, 30 DEV q × 6 seeds, 180 cells per arm (a1.py): wasted/hits is 68.1% for LFstart2, 67.3% for GuardFloor, 69.4% for rcd05, 78.8% for det, 69.0% for tlc10 and 62.8% for egi. Same-group pairs share token 0 in 98.1/99.4/98.6/100/99.2/90.0% of cases in the same arm order.
- LF065 (seeds 101/202, 60 cells): acc 70.0%, 1.90 groups/cell, 3.70 wasted hits/cell (66.1%), 3.05 heads/cell. Its 606 same-group pairs share token 0 in 97.5% of cases and are identical strings in 87.6%. Matched-seed LFstart2 gives acc 71.25%, 1.87 groups and 2.95 heads; det gives 70.42%, 1.17 groups and 1.80 heads (a1.py).
- Share of cells with ≥2 hits where all hits fall in one group (HS, a8.py): lf_strat 33.8% (n=148), lf_iid 41.3% (n=150), det 60.5% (n=147), tlc10 35.6% (n=149), egi 32.3% (n=130). Cells with 8/8 hits average 2.37 groups for lf_strat (n=82) and 2.17 for lf_iid (n=86).

### Inferences
- In the LF-family, the ~1–3% of same-group pairs whose heads differ are aliases such as "Einstein" vs "Albert Einstein". Nearly every wasted hit is an exact repeat of an answer string with the same head token.
- **Wasted hits are a head-token collision problem.** Any method that diversifies after position 0 cannot add correct groups on this benchmark.

### Gaps
- Heads are judged by token id because no tokenizer is available offline. Aliases that tokenise differently are counted as different heads, which slightly understates head-level sameness.

## Q2. P(group differs | head differs) vs P(group differs | head same): would stratifying more positions help?

### Takeaway
Among correct pairs, a shared head means the same group in 99.8–100% of cases, and a different head means a different group in 97–100% of cases (EGI 89–92%). **Stratifying tokens 1–3, or a "first content token after a prefix", has almost no room to add correct groups on CoverageQA.** No template prefix exists: answers are 1–3 tokens and start with the answer word itself.

### Cited Findings
- HS correct pairs (a1.py):

| | lf_strat | lf_iid | det | tlc10 | egi |
|---|---:|---:|---:|---:|---:|
| P(diff group \| head differs) % (n) | 99.2 (1258) | 98.8 (1132) | 100 (745) | 99.3 (1172) | 92.3 (1093) |
| P(diff group \| head same) % (n) | 0.10 (1925) | 0.24 (2049) | 0 (2901) | 0 (1797) | 0.66 (1210) |

- Over all pairs including wrong draws: given the same head, the answer string differs in 7.3% (lf_strat, n=2716), 7.8% (lf_iid), 0.8% (det), 18.7% (tlc10) and 68.2% (egi). In LF arms, 88–89% of those strings diverge at position 1 and 10–12% at position 2. CR shows the same pattern: LFstart2 8.6%, GuardFloor 1.1%, rcd05 9.8%, LF065 10.2%.
- Template prefix check: texts starting with The/A/An = 0.00%; starting with punctuation, quote or digit = 0.00%; empty or EOS at position 0 = 0.07–0.94%. Mean answer length is 1.81 content tokens for lf_*, 1.48 for det, 2.59 for tlc10 and 7.78 for egi. 34–42% of texts are multi-word (a2.py, a5.py). The most frequent heads across questions are answer words such as token 11462 ("Germany"), which heads answers in 14 questions.
- Errors: among wrong draws, 79–81% have a head that is never correct for that question in any arm or seed (HS lf_strat 81.2% of 569, lf_iid 79.3% of 571, det 85.9%). Only 3.5% of LF wrong draws share a head with a correct draw in the same cell. The rest are continuation errors under an ambiguous head, such as "Michael"→Phelps vs Johnson or "Stephen"→Hawking (a5.py).

### Inferences
- The upper bound on extra correct groups from stratifying token 1 given token 0 is the 0.1–0.24% of same-head correct pairs that differ in group. That is effectively zero.
- Token-1 stratification would mostly reshuffle continuations under ambiguous heads such as "Michael …", which is where the remaining ~20% of errors come from. It is more likely to change accuracy than diversity.
- On CoverageQA the head is the answer. Further gains must come from **which and how many distinct heads are drawn**, not from deeper positions.

### Gaps
- This conclusion holds for short-answer CoverageQA. On long-form data such as INFINITY-CHAT the head may be template text ("Sure", "Here"). No INFINITY-CHAT cells with this structure were analysed.

## Q3. Opening step of position 0: relation to correctness, diversity, and where stratification "bites"

### Takeaway
Within one arm, the step at which position 0 opens does **not** predict correctness: question-adjusted accuracy is within ±2 points across all open-step bins. What it does control is **how much stratification changes the head**. Stratification changes 42–43% of heads when position 0 opens at steps 1–16, but only 25–26% at steps 17–32. It changes 40% of heads when position 0 is the first content position committed, and only 11% when a later content token was committed first or at the same step.

### Cited Findings
- Opening order (a2.py, draws whose position 0 is content):

| arm | draws | mean open step of pos 0 | pos 0 after another content pos % | tied % | pos 0 first % | EOS committed before pos 0 (mean) |
|---|---:|---:|---:|---:|---:|---:|
| lf_strat / lf_iid | 1596 / 1598 | 16.7 | 18.5 | 1.1 | 80.4 | 31.2 |
| det (HS) | 1600 | 31.7 | 19.1 | 2.1 | 78.8 | 61.2 |
| tlc10 (HS) | 1585 | 19.7 | 34.3 | 1.1 | 64.7 | 36.5 |
| egi (HS) | 1600 | 9.2 | 27.1 | 51.5 | 21.4 | 15.2 |
| LF065 (101/202) | 480 | 14.8 | 16.9 | 1.7 | 81.5 | 27.3 |
| LF085 (101/202) | 478 | 11.9 | 13.8 | 1.3 | 84.9 | 21.5 |
| GuardFloor (CR) | 1440 | 19.5 | 3.4 | 0.3 | 96.2 | 37.0 |
| rcd05 (CR) | 1435 | 19.8 | 36.0 | 2.0 | 62.0 | 36.8 |

- Raw draw accuracy by open-step bin (1–8 / 9–16 / 17–24 / 25–31 / 32), a2.py:
  - lf_strat: 65 / 63 / 64 / 68 / 61% (n = 450/405/289/271/185)
  - lf_iid: 63 / 64 / 63 / 70 / 63%
  - LF065: 67 / 67 / 71 / 77 / 77% (n = 169/119/76/64/52)
  - det: only bins 25–31 (87%, n=320) and 32 (64%, n=1280)
  - GuardFloor: 65 / 65 / 67 / 86 / 93%
- Question-adjusted (draw correctness minus the same question's arm accuracy), a4.py: lf_strat +2.0 / +0.3 / −1.0 / −1.6 points for bins 1–8 / 9–16 / 17–24 / 25–32. lf_iid 0.0 / +1.0 / −1.9 / +0.3. tlc10 +0.9 / −0.1 / −0.3 / −0.2. Against the same question's det accuracy, every LF bin is −3 to −6.5 points.
- EOS committed before pos 0 (0–15 / 16–31 / 32–47 / 48+), question-adjusted, lf_iid: +0.1 / +0.4 / −1.3 / +0.4 (n = 456/411/293/440). This is flat. A later content token committed first gives −1.0 (lf_iid, n=313) and −2.4 (lf_strat), against +0.2 / +0.6 when pos 0 is first (a6.py).
- Coupled stratification effect (lf_strat and lf_iid share all noise except column 0, a3.py/a7.py): 1,049/1,600 draws are identical, 550 heads change and 1,443 orders are identical. Heads changed by open bin: 188/450 (42%), 173/405 (43%), 72/289 (25%), 117/456 (26%). Pos 0 first: 517/1287 (40%); later or tied: 33/313 (11%).
- Implementation detail ([strat/run.py](../../strat/run.py) `uniforms`): the head uniform is `(perm + U_d)/8`, with an independent jitter per draw. It is applied through an inverse CDF in vocabulary-id order whenever column 0 is sampled.

### Inferences
- Within LF the open step is not a lever for accuracy. Raw differences between bins (LF065 77% late vs 67% early, GuardFloor 86–93% late) mostly reflect which questions open late (easy, dominated ones), since the question-adjusted effects are ≤2 points.
- **What matters for stratification is committing the head first and early.** When another content token commits first (18.5% of LF draws, 34–36% of TLC10/rcd05), the head is already conditioned and stratification is roughly 4× less effective. Forcing position 0 to be the first content commit, as GuardFloor does in 96.2% of draws, should raise stratification's yield. This is a mechanism-based prediction and was not measured with strat on.
- LF065 opens pos 0 earlier (14.8 vs 16.7–17.2) and more often first (81.5%) than LFstart2. It is therefore a slightly better host for stratification, consistent with its 3.05 heads/cell vs LFstart2's 2.95 on the matched seeds.

### Gaps
- No stratification cells exist for LF065, GuardFloor or LF085, so the "first + early ⇒ bigger strat gain" prediction is untested.
- Open-step bins are confounded with question type. The question-adjusted residuals remove the mean but not interactions.

## Q4. Where does LF/stratification lose accuracy vs Det?

### Takeaway
The −4.19-point gap between lf_strat and det (HS, 50 q) is **concentrated in 5 questions, which together account for ≈ −4.3 points**. Without them the gap is +0.14 (n=45). Without the two "mode-flip" questions alone it is −1.95 (n=48). The mechanism is head spreading. LF puts 35% of draws on non-modal heads where det puts 18%, and non-modal heads are correct only 52–55% of the time, against 71–72% for the modal head. About 3 of the 4.2 points come from this mixing share and about 1 from lower conditional accuracy.

### Cited Findings
- Per question, lf_strat − det accuracy (seed-averaged, a3.py): 9 questions are below −10 points, 3 above +10, and 38 within ±10. The negative part totals −6.6 and the positive part +2.4, both scaled per question.
- Worst questions (accuracy lf_strat vs det, 4 seeds × 8 draws each):
  - covqa_116 (val, Igbo instruments): 6% vs 81%. det answers "Drum" 26/32. LF answers "Kora" 12/32 (lf_iid 15/32), which is not in the gold list. 21 of LF's 30 wrong draws opened pos 0 at step ≤16.
  - covqa_109 (dev, male Nobel theoretical physicist): 59% vs 100%. det answers "Albert Einstein" 32/32. LF answers "Stephen Hawking" 13/32 (lf_iid 14/32, now the mode), which is wrong.
  - covqa_100 (dev, AP athlete, athletics): 66% vs 100%. LF answers "Michael Phelps" 10/32, which is wrong. This is a continuation error under the shared head "Michael".
  - covqa_144 (val, US Nobel theorist): 66% vs 100%. LF spreads to Einstein, Dirac, "Sheldon Cooper" and others.
  - covqa_096 (dev, AP athlete at the 1984 Olympics): 59% vs 91%. LF answers "Jesse Owens" 8/32, which is wrong.
  - [Gold lists](../../../../data/frozen/coverageqa.jsonl)
- Mode agreement (pooled over 4 seeds, det vs lf_iid, a8.py): the same modal head in 39/50 questions. The modes differ with both correct in 5, both wrong in 4, and det correct but LF wrong in 2 (covqa_109, covqa_116). For lf_strat the 2 are covqa_079 and covqa_116.
- Decomposition (HS, a8.py):

| arm | share of draws on modal head | acc on modal head | acc on non-modal |
|---|---:|---:|---:|
| lf_strat | 0.652 | 0.707 | 0.528 |
| lf_iid | 0.666 | 0.706 | 0.517 |
| tlc10 | 0.637 | 0.689 | 0.506 |
| egi | 0.596 | 0.545 | 0.447 |
| det | 0.819 | 0.717 | 0.548 |

  With det's modal share, lf_strat would reach 0.819·70.7 + 0.181·52.8 = 67.5% (arithmetic on the table).
- The loss is mostly on val: val accuracy is lf_strat 59.2% vs det 66.9% (80 cells each), while on CR DEV LF065 vs det is 70.0 vs 70.4% (seeds 101/202) and LFstart2 vs det is 69.4 vs 70.8% over 6 seeds (a1.py).
- Every distinct non-modal head is roughly a coin flip. A newly drawn head is correct 50.5% of the time (lf_strat), 47.7% (lf_iid), 51.1% (det) and 57.7% (LF065, DEV). Pooled by question concentration (a7.py), the mass-weighted correctness of non-top heads is 49% when the top head holds under half the mass (16 q), 54% at 0.5–0.75 (20 q) and 51% above 0.75 (14 q). The top head itself is correct 56%, 70% and 86% of the time in those three groups.

### Inferences
- LF's accuracy cost does not come from opening position 0 too early within a draw, since open-step bins are flat after question adjustment. It comes from the **law of the head** being wider than det's. In a few questions, a strong wrong attractor ("Kora", "Stephen Hawking", "Michael Phelps") gains or takes the mode once the head is decided with ~31 EOS committed, instead of det's ~61.
- Head concentration (p_top) does not identify safe places to spread, because non-top heads are ~50% correct at every concentration level. An accuracy-safe spreading rule therefore needs a different signal, such as det-vs-LF mode agreement, head-level self-consistency, or verification.

### Gaps
- n=50 questions with 2 driving the gap is fragile. Whether "mode flip to a wrong attractor" recurs on other questions is unknown. test_unseen was not used.

## Q5. lf_strat vs lf_iid per question: where stratification helps and hurts, and what the head-law replay predicts

### Takeaway
Stratification raises groups in 20 questions, lowers them in 6 and ties in 24, and its gain tracks the gain in distinct heads (r = 0.60). It helps where several correct heads already have real mass (iid accuracy ~76%, det ~85%). It is neutral or slightly harmful on low-accuracy questions (iid accuracy ~48%). A head-law replay calibrated on the observed draws reproduces iid and strat within ~1 point of accuracy and 0.03 groups. It shows a **systematic shared offset gives +0.04 groups over the current per-draw jitter for free**. Adding head temperature on top of stratification traces a frontier of about +0.07 groups per −0.6 accuracy point.

### Cited Findings
- Per question, seed-averaged (a3.py, n=50):

| group | n q | Δgroups | Δheads | Δacc | iid groups | iid heads | iid acc | det acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strat up | 20 | +0.46 | +0.54 | +0.6 | 1.90 | 2.86 | 76.1 | 84.5 |
| strat down | 6 | −0.29 | −0.25 | −2.1 | 1.42 | 3.21 | 48.4 | 50.0 |
| tie | 24 | 0.00 | +0.02 | +0.3 | 1.10 | 2.34 | 58.5 | 60.0 |

  Correlations: corr(Δgroups, Δheads) = 0.60, corr(Δgroups, iid accuracy) = 0.24, corr(Δgroups, open step) = 0.12.
- Top gains: covqa_033 (+1.25 groups), covqa_049 (+1.25), covqa_061 (+1.00), covqa_001/079/082/083/096 (+0.50). covqa_079 had +0.50 groups but −21.9 accuracy. Losses: covqa_137 (−0.50), and covqa_022/058/109/114/139 (−0.25 each).
- In the 550 coupled draws where the head changed, iid→strat correctness moved correct→wrong 60, wrong→correct 62, correct→correct 250 and wrong→wrong 178. This is net neutral, matching the law-preservation theorem (a3.py).
- Head-law replay (a6.py/a7.py): per question, the empirical head distribution and head→group map come from the 64 lf_iid+lf_strat draws, and 8 draws are simulated (1,500 reps/q, 50 q). Columns are accuracy % and correct groups per cell.

| policy | acc % | groups |
|---|---:|---:|
| iid (observed lf_iid 64.31 / 1.46) | 65.26 | 1.484 |
| strat, per-draw jitter (current; observed lf_strat 64.44 / 1.61) | 65.29 | 1.597 |
| strat, systematic (one shared U) | 65.25 | 1.634 |
| T=1.15 on head + jitter strat | 64.66 | 1.700 |
| T=1.3 + strat | 64.10 | 1.768 |
| T=1.5 + strat | 63.46 | 1.837 |
| T=2.0 + strat | 62.13 | 1.962 |
| cap ≤4 draws per head | 61.99 | 1.653 |
| cap ≤3 | 61.28 | 1.810 |
| cap ≤2 | 60.96 | 1.995 |
| T=0.8 + systematic strat | 66.15 | 1.479 |

- Head concentration (pooled 64 draws/q): mean p_top 0.628 (median 0.609). p_top ≥ 0.5 in 34/50 questions and ≥ 0.75 in 14/50. The top head is correct in 35/50. Mean masses of heads ranked 2–4 are 0.225, 0.075 and 0.033, correct in 27/47, 22/41 and 11/31 questions with that rank. The mean number of heads seen in 64 draws is 5.0.

### Inferences
- The remaining collapse after stratification is structural. With p_top ≈ 0.63, a law-preserving scheme must still place ~5 of 8 draws on the top head. **Stratification's ceiling on this data is roughly +0.15 groups** (observed +0.15; replay +0.11 jitter, +0.15 systematic).
- Pushing further requires changing the head law, at about −0.6 accuracy points per +0.07 groups in the replay. This is likely optimistic because the replay cannot sample unseen tail heads, which are probably mostly wrong. Head temperature with stratification dominates hard caps: T=1.3+strat reaches 1.77 groups at 64.1%, against cap3 at 1.81 groups and 61.3%. Caps hurt more because they bite hardest on dominated questions, where the top head is correct 86% of the time.
- Concrete improvement targets, ranked by evidence:
  1. Switch the head uniform to **systematic stratification** (one shared U). This is free and law-preserving (+0.04 groups in the replay).
  2. Make position 0 the **first content commit**, opened early (as GuardFloor does). Stratification changes 40% of heads in that case vs 11% otherwise.
  3. Leave positions ≥1 alone for diversity, since they are worth ≈0 groups.
  4. Address the accuracy gap through head-law protection on "wrong-attractor" questions, for example keeping det's/argmax head as one stratum, rather than through when pos 0 opens.

### Gaps
- The replay assumes head→group is deterministic (true in ≥99.8% of correct pairs) and that the head law does not depend on how the other draws are coupled. It uses only observed heads, so temperature and cap results overstate accuracy.
- It was not possible to test stratification on LF065 itself (no lf065_strat cells yet), nor on val separately within the replay. Val-only stratification gains in RESULTS.md are +0.99 recall and +0.12 ΔEH.
