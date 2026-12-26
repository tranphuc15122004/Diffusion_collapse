# Label-free correctness signals for choosing among candidate answers in masked diffusion LMs

**Reading marks.** [F] = main text read (appendices only where stated). [H] = search highlights or abstract only: a pointer, not a checked fact. "AUROC" is on each paper's own scale (0-1 or 0-100). PRR = prediction-rejection ratio (0 = random, 1 = oracle).

**Read [F]:** DiSE 2603.02760; BMC 2604.16565 (with App. B-D); LME/TI 2612.28946; TRE 2607.22661 (sections 1-4.3); UQ for LLDMs 2605.14570 (with App. B); CoDR 2610.08833 (to 4.6); Directional Verification 2610.00997; Knowing Is Not Choosing 2609.33142; Factual Access States 2610.27580 (to section 4); Chain-of-Verification 2309.11495 (sections 3.3-5). Everything else is [H].

**Internal constraint added while this was written.** We need within-question AUROC >= 0.70 on NON-MODAL first tokens, beyond plain probability. 18 signals read from the first-token distribution itself (probability, stability over steps, schedule contrast, PMI) all had intervals containing 0.5. So this note favours signals that need a second look or another context.

**Main messages**
1. Within-question numbers are far lower than the headline AUROCs. The best training-free one found is a Yes/No logit check: 0.680 (likelihood) -> 0.782 on one AR model. It is unmeasured on LLaDA/Dream.
2. That 0.782 includes pairs with the modal answer. On non-modal candidates only, expect less.
3. The strongest untested idea for a dLLM is OPEN verification by infilling: fix the candidate, mask a constraint of the question, see whether the model writes it back. One pass, no question generator.
4. A second wording of the question is cheap (one pass scores every head for all 8 draws). There is mechanistic evidence that in LLaDA/Dream a new wording is a different lookup of the same fact.

---

## 1. Masked diffusion LMs: which signals exist and how well do they work?

### Takeaway
Free single-run signals reach about 0.80-0.87 AUROC on short QA, but ACROSS questions. The only number close to within-question is DiSE at 0.54-0.64 for one extra pass. Remask-and-rebuild (BMC) is the best published sample selector, at 64 extra passes by default.

### Cited Findings

**Free, from one run (across questions)**

| Signal | What it is | Reported result | Mark |
|---|---|---|---|
| Late Mask Entropy | mean entropy of still-masked positions, last 5 steps | AUROC LLaDA TriviaQA 87.14 / 86.73 (128 / 64 steps), HotpotQA 86.11 / 88.26, CSQA 79.88 / 74.17; Dream TriviaQA 86.16 / 86.04; near chance on DiffusionGemma (59.21) [Source](https://arxiv.org/html/2612.28946) | F |
| TRE | time-weighted entropy of tokens being revealed | average 82.7 LLaDA, 81.1 Dream [Source](https://arxiv.org/abs/2607.22661) | F |
| CommitNLL | negative log-prob at commit | PRR LLaDA-1.5 mean 0.33, TriviaQA 0.43; Dream mean 0.38, TriviaQA 0.68 [Source](https://arxiv.org/html/2605.14570) | F |
| Trajectory dissimilarity | how far drafts differ from the final text (external similarity model) | PRR 0.20 LLaDA-1.5, 0.36 Dream [Source](https://arxiv.org/html/2605.14570) | F |
| Argmax flips / remasks / NFE | answer oscillation counts | PRR 0.17 / 0.19 / 0.21 LLaDA-1.5: weak [Source](https://arxiv.org/html/2605.14570) | F |

- Early commitment: at 1 commit per step only 16.7% of factual TriviaQA answers were not identifiable until the final stage, against 35.6% of hallucinated ones [Source](https://arxiv.org/html/2612.28946) [F].
- Commit TIME is not a correctness proxy: tokens committed at step 0 were 62.2% correct, steps 5-9 30.9%, step 10+ 49.3% [Source](https://arxiv.org/abs/2604.23235) [H].
- Answers can appear and be lost: LLaDA GSM8K-128 final 68.5 against 80.5 if any step was right [Source](https://arxiv.org/abs/2508.09138) [H]. Early convergence: up to 97% of GSM8K items decodable at half the steps, among samples whose final answer is correct [Source](https://arxiv.org/abs/2508.19982) [H].
- Inter-step KL (SWD) is a parallel-decoding safety signal, not presented as a factuality detector [Source](https://arxiv.org/abs/2604.17068) [H].

**One or two extra passes**
- **DiSE**: feed the finished text back UNMASKED and read each token's own log-prob. ROC-AUC over 5 answers per question: LLaDA-Instruct 0.637, against Monte Carlo pseudo-likelihood 0.532 (1 sample) and 0.573 (32 samples); Dream 0.544. Best-of-5 accuracy 52.24 -> 57.40. Including EOT tokens hurts [Source](https://arxiv.org/html/2603.02760) [F].
- **CoDR**: drift = p at commit minus p when re-masked under dense context; 2 passes cover all positions. Accuracy +0.85 to +1.44 LLaDA, +0.79 to +1.11 Dream. The authors say drift tracks contextual instability, not calibrated error probability [Source](https://arxiv.org/abs/2610.08833) [F].
- **PRISM**: the dLLM is its own YES/NO verifier through logits, 1 pass per hypothesis, inside a search: LLaDA-8B GSM8K 67.58 -> 85.30, MATH500 26.40 -> 42.80, at about 4x compute [Source](https://arxiv.org/abs/2602.01842) [H]. No AUROC seen.

**Many extra passes**
- **BMC**: re-mask 90% of the answer, rebuild in 16 steps, 4 times. AUROC LLaDA GSM8K / MATH / ARC / GPQA 0.893 / 0.820 / 0.777 / 0.678, against self-consistency 0.872 / 0.803 / 0.735 / 0.539 and confidence 0.753 / 0.713 / 0.550 / 0.482. No masking gives 0.598, full masking 0.712; one rebuild 0.784, four 0.889 [Source](https://arxiv.org/html/2604.16565v3) [F]. Its threshold and weights were tuned on data.
- BMC selection: LLaDA GSM8K 70.5 -> 79.5, but Dream only 72.0 -> 72.9; best-of-10 by plain confidence does almost nothing on LLaDA (71.1) [Source](https://arxiv.org/html/2604.16565v3) [F].
- OSCAR (8 chains, random reveal orders): 86.5 / 85.7 with an LLM judge, 76.4 on LLaDA under exact match [Source](https://arxiv.org/abs/2604.01624) [H].

**Other contexts, directions and orders**
- **Access depends on wording and direction (LLaDA, Dream).** In these models layer-0 attention writes the relation's WORDING into the visible entity, and early MLPs look the fact up on that fused state. So each wording and each direction is a different key to the same fact [Source](https://arxiv.org/html/2610.27580) [F].
- Same paper: editing a fact forward leaves reverse questions unchanged (LLaDA 22.35 -> 22.52, Dream 20.26 -> 20.13); installing the reverse direction too raises them to 63.24 and 83.57 with masked views [Source](https://arxiv.org/html/2610.27580) [F].
- dLLMs also show a reversal curse after fine-tuning: reverse accuracy 21.28 against 78.06 forward on Dream [Source](https://arxiv.org/html/2601.07347) [H]. But LLaDA is more balanced than AR models on poem completion (51.8 forward, 45.6 reversed; GPT-4o 82.7 and 34.3) [Source](https://proceedings.neurips.cc/paper_files/paper/2025/file/48b383b24230e0e6e649d9c98dae4d8c-Paper-Conference.pdf) [H].
- Conditionals of masked LMs disagree with each other, and combining them helps accuracy [Source](https://arxiv.org/abs/2301.00068) [H]. Joint probabilities computed in two orders differ significantly for most models tested [Source](https://aclanthology.org/2024.emnlp-main.866/) [H]; "local curl" formalises this for dLLMs [Source](https://arxiv.org/html/2605.09303v1) [H].
- TICD, layer contrast adapted to dLLMs: TruthfulQA MC1 LLaDA 31.6 -> 37.3, Dream 34.6 -> 36.4, no extra passes [Source](https://aclanthology.org/2026.findings-emnlp.1303/) [H].

### Inferences
- Signals only a masked model gives cheaply: (a) p(question span | answer) with no reverse model and no question generator; (b) p(head | tail); (c) entropy of the unwritten tail once a head is fixed; (d) answer-first layouts, with the mask before the question.
- The access-state result is the best mechanistic reason to expect a second context to carry new information in LLaDA/Dream. It was shown for knowledge editing and retrieval, not for judging answers.
- LME and TRE were measured with content committed late. Once the head is opened early, they must be re-measured from the head commit onwards.
- DiSE scored the last two PROMPT tokens for ARC. Those are probably template tokens, so it is weak precedent for (a).

### Gaps
- No paper found reports within-question AUROC among alternative first tokens of a short answer on a dLLM.
- No paper found uses question infilling as a candidate check in dLLM decoding.

---

## 2. Within-question numbers (what we actually need)

### Takeaway
Within a question, most training-free scores sit at 0.54-0.78 (one fell to 0.36) and trained probes at about 0.64-0.65 pooled, against 0.63-0.95 for the same probes across questions. Explicit Yes/No checking is the only cheap signal shown to beat likelihood within questions on several models.

### Cited Findings

| Signal | Model, data | Within-question | Same signal across questions | Mark |
|---|---|---|---|---|
| Mean log-likelihood | Gemma-2-2B-IT, Wikidata facts, 16 samples | 0.680 | - | F |
| **Yes/No logit, P(True)** | same | **0.782** (+0.102, CI 0.056-0.149) | - | F |
| P(True) minus likelihood | Llama-3.1-8B +0.119; Qwen3-8B +0.078; Qwen3.6-27B +0.180; Gemma-2-27B +0.030 (n.s.); Qwen3.5-2B +0.008 (n.s.) | gains only | - | F |
| Likelihood when greedy is wrong | Gemma-2-2B-IT, reference matching | 0.607 | - | H |
| Trained hidden-state probe | Qwen3-14B, pooled over 4 QA sets | 0.650 | 0.705-0.948 | H |
| Answer frequency | same | 0.637 | - | H |
| Verbalised confidence | same | 0.596 (Ministral-3-8B: 0.544) | 0.627-0.825 | H |
| Trained probe, by dataset | Qwen3-14B TriviaQA / EntityQ / NQ / SimpleQA | 0.743 / 0.700 / 0.587 / 0.561 | 0.948 / 0.913 / 0.826 / 0.705 | H |
| Self-certainty | closed-book PubMedQA | 0.36 (misleading) | - | H |
| DiSE (pooled over 5 answers per question, so partly across) | LLaDA-Instruct / Dream | 0.637 / 0.544 | - | F |

Sources: likelihood and P(True) rows [Source](https://arxiv.org/html/2609.33142); probe, frequency and verbalised rows [Source](https://arxiv.org/html/2609.33290); self-certainty [Source](https://arxiv.org/html/2608.17124); DiSE [Source](https://arxiv.org/html/2603.02760).

- In 2609.33142 the P(True) advantage is largest for relations with strong common-answer priors, disappears when the question entity is masked, and shrinks at low sampling temperature (selection gain 4.34 -> 1.68 points from T = 1 to T = 0.3). Relation-prior PMI did WORSE than plain likelihood [Source](https://arxiv.org/html/2609.33142) [F].
- Better ranking did not always mean better selection: +0.13 to +0.17 AUROC over chat-template likelihood gave only +2.2 to +2.9 accuracy points in two 27B models [Source](https://arxiv.org/html/2609.33142) [F].
- **List verification on our kind of question.** For "Who are some [profession]s born in [city]?", only about 17% of listed names were right, but about 70% of the individual verification questions about those names were answered correctly [Source](https://arxiv.org/html/2309.11495) [F].
- Same paper: checking raised precision 0.17 -> 0.36 while wrong items fell 2.95 -> 0.68 and right items 0.59 -> 0.38. OPEN questions beat yes/no questions (precision 0.22 against 0.19), and the check works better when it cannot see the original answer list. Models tend to agree with a yes/no question whether it is right or wrong [Source](https://arxiv.org/html/2309.11495) [F].

### Inferences
- Read as one operating point, those counts imply an AUROC of at least 0.71 (Wikidata, two-step) and 0.89 (Wiki-category, two-step). My calculation; it pools questions and assumes the kept list is a subset of the original.
- Published within-question values include pairs with the modal answer, which are easier. If likelihood is at 0.50 on our non-modal pairs, a +0.10 gain means about 0.60, not 0.78.
- **Combining looks may be necessary.** Three conditionally independent signals at 0.62 each combine to about 0.70 (binormal, my calculation). So diversity of evidence matters more than one perfect score.

### Gaps
- No within-question P(True) value for LLaDA or Dream found.
- No paper found reports within-question AUROC with the modal answer excluded.

---

## 3. Language models in general: other signals

### Takeaway
The best evidence for picking among candidates of a multi-answer relation is DIRECTIONAL: score the question entity given the candidate.

### Cited Findings
- **Directional verification** (parent -> children, AR teachers): predicting the known parent from the candidate labels at 90.72%; scoring the candidate from the parent 53.60%; domain-conditional PMI 54.82% (mean) or 75.18% (summed). More than 90% of summed-forward errors pick a name with a higher prior than the true child [Source](https://arxiv.org/html/2610.00997) [F].
- Limits: the better direction conditions on the NOTABLE entity and the advantage flips otherwise; one relation; 1 call per candidate [Source](https://arxiv.org/html/2610.00997) [F].
- Reverse scoring elsewhere: a reverse LM as noisy channel lifts best-of-64 GSM8K 81.8 -> 84.1 [Source](https://arxiv.org/html/2507.01335v4) [H]; forward-backward reasoning beats self-consistency on math [Source](https://aclanthology.org/2024.findings-acl.397/) [H].
- **Popularity trap**: wrong answers tend to be more popular, or to co-occur more with the question entity, than the truth, and confidence follows popularity [Source](https://aclanthology.org/2026.emnlp-main.1231.pdf) [H]. With all distractors more popular than the truth, models pick a popular wrong option 66% of the time [Source](https://aclanthology.org/2026.emnlp-main.439.pdf) [H].
- **PMI**: corrects surface-form competition [Source](https://aclanthology.org/2021.emnlp-main.564/) [H], but can hurt strong models [Source](https://arxiv.org/abs/2305.14596) [H].
- **P(True) with other samples shown** improves self-evaluation on short answers [Source](https://arxiv.org/abs/2207.05221) [H].
- **Several wordings**: agreement across prompts gives better-calibrated confidence than one prompt [Source](https://aclanthology.org/2023.trustnlp-1.28.pdf) [H]; answers that shift less under neutral context changes are more often correct, over 26 models [Source](https://arxiv.org/abs/2608.10315) [H]; models often answer correctly under at least one paraphrase, with mismatch rates above 23% [Source](https://arxiv.org/abs/2607.22554) [H].
- **Generator-validator**: GPT-4 agreed with itself 76% of the time [Source](https://arxiv.org/abs/2310.01846) [H].
- **DoLa** contrasts layers to improve factuality [Source](https://proceedings.iclr.cc/paper_files/paper/2024/hash/edc36117f795ca52a0cbf6a7b3882859-Abstract-Conference.html) [H].
- **Verification plus MCMC** raises accuracy 0.488 -> 0.552 with about 100 distinct answers kept; SMC with the same score collapses to 13 and loses accuracy (base Qwen3-1.7B, MATH500) [Source](https://arxiv.org/html/2606.00739) [H].
- **Conformal sets** need a LABELED calibration set and typically guarantee at least one admissible answer, not that every kept one is right [Source](https://research.google/pubs/conformal-language-modeling/) [H].

### Inferences
- Under a coherent joint, log p(q|h) - log p(q) equals log p(h|q) - log p(h), i.e. the PMI that already failed. A backward check can only win through INCOHERENCE between directions. The editing result above (forward edit, reverse unchanged) is evidence that this incoherence is large in LLaDA/Dream.
- The popularity trap matches our "few questions flip to one strong wrong answer", and P(True) helped most exactly on relations with strong common-answer priors.

### Gaps
- Typicality as a correctness signal: nothing quantitative found.

---

## 4. Questions with MANY valid answers

### Takeaway
Agreement and entropy degrade as valid answers multiply, and no function of the answer distribution alone can fix this. The evidence must come from outside p(answer | question).

### Cited Findings
- LLaMA-3.1-70B, 1 -> 6 valid answers: accuracy RISES 48.0 -> 61.7 while consistency confidence FALLS 51.3 -> 35.9 [Source](https://arxiv.org/html/2602.07842v2) [H].
- AUROC, single-answer set -> mixture of 1/2/4/6 answers: consistency 80.2 -> 75.3, semantic entropy 78.9 -> 72.5, perplexity 80.9 -> 73.8, P(True) with candidates shown 76.0 -> 71.1, summed probability of all sampled answers 80.5 -> 76.7 [Source](https://arxiv.org/html/2602.07842v2) [H].
- **Non-identifiability** (Prop. 3.3): from the predictive distribution alone, model uncertainty and genuine answer multiplicity cannot be separated. Semantic entropy falls 0.80 -> 0.52 on ambiguous questions (Llama-3.1-8B) [Source](https://arxiv.org/html/2511.04418v2) [H].
- **Conflict:** the MAQA paper finds AUROC declines but consistency and entropy stay useful (above 60) [Source](https://aclanthology.org/2025.findings-naacl.325.pdf) [H]. Data and targets differ; I did not reconcile them.
- Listing candidates as A/B/C spreads probability over several true answers and adds position bias; fixes are unnormalised logits, shuffling, or a pointwise Yes/No [Source](https://proceedings.mlr.press/v239/ren23a/ren23a.pdf) [H].
- With retrieval, splitting a question into one check per constraint and keeping answers that pass ALL raised QAMPARI precision by 21.17 points (8B model); removing the per-constraint checks cost 8.73-24.12 F1 [Source](https://aclanthology.org/2025.findings-acl.354.pdf) [H].

### Inferences
- Prop. 3.3 fits our own 18 failures: they were all functions of the first-token distribution. It is about uncertainty over a question, not about choosing between two heads, so it supports the pattern but does not prove it.
- A pointwise check (one candidate at a time) is the right form here. Scores that make candidates compete punish rare correct answers.

### Gaps
- No published method found that raises the number of distinct correct answers at fixed accuracy with a label-free verifier, for dLLMs or AR models. This is one search plus the reading above, not an exhaustive novelty check.

---

## 5. Can a masked LM verify several candidates in one forward pass?

### Takeaway
Yes for forward scores. For checks where the question must react to the candidate, use a batch: with 8 parallel draws, 8 candidates already cost just one pass per draw.

### Cited Findings
- **dLLM precedent:** an infilling method lays out several candidate blocks, each attending to the shared context and itself but never to other candidates; "masked scoring probes" share the position id of the token they score [Source](https://arxiv.org/html/2609.02108) [H].
- **AR precedent:** masking between items plus reused position ids gives the same score as separate prompts up to floating-point error [Source](https://arxiv.org/abs/2610.36383) [H]. Blocking cross-candidate attention is what matters most for order invariance [Source](https://arxiv.org/html/2604.27599) [H].
- Batched verification nodes for dLLMs exist [Source](https://arxiv.org/html/2510.04147v1) [H].

### Inferences
- The exact-equality result does NOT carry over to LLaDA/Dream: attention is bidirectional, so prompt tokens would see every candidate. Blocking that changes the prompt representation.
- A packed canvas therefore cannot give p(question span | candidate); that needs one row per candidate.
- One pass with a masked head scores ALL possible heads. So a second WORDING costs 1 pass per question, i.e. 1/8 pass per draw.

### Gaps
- No accuracy comparison of packed against separate scoring on LLaDA or Dream found.

---

## 6. Light-probe or label-using methods (kept apart; not training-free)

| Method | Labels | Reported | Mark |
|---|---|---|---|
| TI | 200 calibration labels | LLaDA AUROC 86.44 / 86.61 TriviaQA [Source](https://arxiv.org/html/2612.28946) | F |
| TraceDet | trained | 72.0 LLaDA, 80.8 Dream [Source](https://arxiv.org/abs/2510.01274) | H |
| DynHD | trained | 84.2 / 84.3 [Source](https://arxiv.org/html/2603.16459) | H |
| DeMTS | trained | 87.3 / 87.4 [Source](https://arxiv.org/html/2608.14632) | H |
| TDGNet | trained | 0.68 / 0.73, own re-run setup [Source](https://arxiv.org/html/2602.08048) | H |
| Linear probe on a dLLM | trained | step-0 AUC 0.61-0.80 reflects prompt difficulty; denoising adds +0.08 to +0.11 on reasoning [Source](https://aclanthology.org/2026.acl-srw.15/) | H |
| Within-question probe gate | trained | within-question 0.50-0.79; random-split validation leaks question identity [Source](https://arxiv.org/html/2608.17124) | H |

- All but the last row are ACROSS questions. Section 2 shows a trained probe can fall from 0.95 to 0.65-0.74 within questions, so a probe is not an easy way out.
- If one is trained, split folds by question and train on non-modal heads only.
- TRE, DynHD and DeMTS reuse baseline rows from TraceDet; the LME paper re-ran them and got very different values (semantic entropy at LLaDA/TriviaQA-64: 84.69 against 67.3). Do not compare AUROCs across papers.

---

## 7. How good must a signal be? (own calculation)

Setup: a pushed draw takes a non-modal head (50% correct); a rejected push returns to the modal head (71.5%). Equal-variance binormal score, by script.

| Within-question AUROC, non-modal heads | Accuracy points lost per pushed draw, keeping 50% | keeping 30% | Share of pushes that can be kept at ZERO accuracy loss |
|---|---|---|---|
| 0.50 | 10.7 | 6.4 | 0% |
| 0.60 | 7.2 | 3.4 | 2% |
| 0.65 | 5.4 | 1.8 | 12% |
| 0.70 | 3.5 | 0.2 | 28% |
| 0.75 | 1.6 | gain 1.4 | 42% |
| 0.80 | gain 0.5 | gain 3.0 | 52% |

- **0.70 is the right bar:** it is where a useful share of pushes (about 28%) becomes free. At 0.65 only 12% do.
- **One-frontier proposition (elementary, my derivation).** Suppose a score S says nothing about correctness among non-modal heads, or about the host's accuracy. Then every gate built on S, random or not, loses (a_m - a_n) / a_n accuracy per correct head gained. All such gates lie on one line through the host.
- **Converse.** If S exceeds the likelihood ratio [a_m / (1 - a_m)] x [(1 - a_n) / a_n] on some set, accepting that set adds correct heads at no accuracy loss. With our rates the ratio is 2.5.
- Closest published identities: accuracy as authorised recovery minus authorised destruction [Source](https://arxiv.org/abs/2608.04618) [H], and the split into coverage, ranking and selection [Source](https://arxiv.org/html/2609.33142) [F].
- Caveats: 50% and 71.5% are averages over different questions, and the modal head may be worse on questions where pushes happen. The table counts correct heads, not NEW answer groups.

---

## 8. Candidate methods

Shared wrapper for all: when a draw is pushed off its own head, check the new head; if it fails, restore the draw's own head. The worst case is then the host plus the cost of the check. Costs are extra passes per draw with 8 draws per question. For checks that need the whole answer, fill the short tail with the next pass's argmax.

**C1. Open verification by infilling (backward check)**
- Mechanism: fix the candidate answer, mask one constraint span of the question, score how well the model writes it back; subtract the same read with the answer masked.
- Why it can leave the frontier: it uses the reverse lookup, which is stored separately from the forward one in LLaDA/Dream, and open checks beat yes/no checks on list questions.
- Cost: at most 1, plus 1/8 for the baseline.
- Closest prior art: Chain-of-Verification, Directional Verification, FOBAR.
- Falsification: AUROC on non-modal heads < 0.60, OR rank correlation > 0.9 with PMI (then it is the signal that already failed). Report separately when the answer is better known than the question entity, since the direction can flip.

**C2. Second wordings propose and confirm**
- Mechanism: read the head distribution under V fixed layouts (answer-first cloze, "another valid answer is", list slot, statement form). Accept a pushed head only if it stays in the nucleus in most OTHER layouts; heads found only elsewhere join the candidate pool.
- Why: an error tied to one wording should not repeat under another key, while a known fact should. It can also ADD correct heads, so it acts on both axes.
- Cost: V/8 (0.5 for V = 4), because one pass scores all heads for all draws.
- Closest prior art: prompt agreement (2023.trustnlp-1.28), C3 (2608.10315), rephrasing (2405.13907).
- Falsification: AUROC of cross-layout rank on non-modal heads after conditioning on p(h) in the original layout; drop below 0.60. Popular wrong answers may survive every wording, so check the known flip questions first.

**C3. Yes/No second look**
- Mechanism: new prompt with question plus candidate, read the Yes and No logits, one candidate per row.
- Why: the only signal with published within-question gains over likelihood on several models, strongest where popular answers dominate.
- Cost: at most 1.
- Closest prior art: P(True) (2207.05221), 2609.33142, PRISM on LLaDA.
- Falsification: AUROC on non-modal heads < 0.60 on both models. Must be run first, because every other check has to beat it.

**C4. Weakest-constraint veto**
- Mechanism: mask each question constraint in turn; for every head take the MINIMUM gain in log p(h) from restoring a constraint; veto heads that ignore one.
- Why: a popular wrong answer often satisfies all constraints but one. The minimum sees that; a whole-question prior averages it away.
- Cost: C/8 (at most 0.5 for C <= 4); one pass scores all heads.
- Closest prior art: per-constraint checks in RI2VER (2025.findings-acl.354), PMI-DC, 2212.09561.
- Falsification: must rank the strong wrong head below correct heads on most flip questions AND beat plain PMI. It is a relative of PMI, so the prior chance is modest.

**C5. Pool, verify, assign**
- Mechanism: collect up to 8 heads (own nucleus plus C2 layouts), score them in one batch with C1 or C3, then deal accepted heads to draws by stratified sampling proportional to p(h) x accept.
- Why: verification comes before allocation, so wrong heads take no draws, and draws no longer need to commit heads at different steps.
- Cost: 1 to 1.5.
- Closest prior art: SimpleStrat (2410.09038), Fork-dLLM (2609.39859), recall-then-verify (2022.acl-long.128).
- Falsification: replay on logged heads with real check scores; must beat current repulsion on recall at equal accuracy.

**C6. Post-head tail race**
- Mechanism: run the pushed head and the own head for 2-3 steps; keep the one whose remaining masks lose entropy faster.
- Why: measures the consequences of a head, not its probability.
- Cost: 2-3 for pushed draws.
- Closest prior art: LME, TRE, WINO (2507.18578).
- Falsification: AUROC of post-commit mask entropy from existing logs. Expect failure on one-token answers, where the tail is only EOS.

**C7. Free question echo**
- Mechanism: C1 without masking: after the head commit, read log-probs at the visible question tokens from passes already being run, minus the pass before the commit.
- Why: same reverse information at zero passes.
- Cost: 0.
- Closest prior art: DiSE.
- Falsification: first check the spread, since visible tokens may sit near probability 1; then the AUROC test.

**C8. Head re-prediction from the tail**
- Mechanism: re-mask only the head and compare p(head | tail, question) with p at commit.
- Why: dense context was not available when the head was drawn.
- Cost: 1.
- Closest prior art: CoDR, BMC.
- Falsification: must reach 0.65 on multi-token answers. Main threat: wrong but fluent names re-predict well.

**C9. Order-curl check**
- Mechanism: compare log p(h) + log p(t|h) with log p(t) + log p(h|t); reject large mismatches.
- Why: incoherence between orders is not visible in p(h).
- Cost: 0 on top of C8.
- Closest prior art: ConTestS (2024.emnlp-main.866), 2605.09303.
- Falsification: must add at least 0.02 AUROC to C8.

**C10. Slate verification**
- Mechanism: all candidates in parallel slots of one canvas, each with its own Yes/No mask; raw logits, 2 shuffles.
- Why: showing other samples helped P(True) on short answers.
- Cost: 1/4.
- Closest prior art: 2207.05221, Ren 2023, 2609.02108.
- Falsification: must come within 0.02 AUROC of C3. High risk, and CoVe found that checks which see the original list do worse.

**C11. Metropolis head move**
- Mechanism: propose a new head, accept with a probability set by the check-score ratio; chains stay independent.
- Why: MCMC with self-verification kept distinct answers where SMC collapsed them.
- Cost: 1 per proposal.
- Closest prior art: 2606.00739, leave-one-out Metropolis (2611.19127), IMH (2604.00375).
- Falsification: a randomised form of the wrapper; must beat it at equal accuracy.

**C12. Decoy-calibrated threshold**
- Mechanism: score same-type decoy heads in the batch; accept a candidate only if it beats most of them.
- Why: sets a per-question threshold without labels. It adds no information, so it needs a check that already works.
- Cost: 1/8 times the check, at batch size 8.
- Closest prior art: conformal language modelling (needs labels).
- Falsification: wrong nucleus heads must beat decoys less often than correct ones. Decoys from other questions may be too easy.

**C13. Layer-gap choice among unused heads (low priority)**
- Mechanism: rank unused heads by final minus intermediate layer logit.
- Why: changes which head is taken, not how often.
- Cost: 0.
- Closest prior art: TICD, DoLa.
- Falsification: AUROC on non-modal pairs. It reads the same context as the 18 failed signals, so expect failure.

---

## 9. Ranking by paper strength (full ACL paper)

My judgement, conditional on the signal passing its test. "Win both" means higher accuracy AND higher coverage than published decoders.

| Rank | Paper built on | New finding or theorem | Closest published paper and what it lacks | Win both? | Verdict |
|---|---|---|---|---|---|
| 1 | **C5 with C2 proposing and C1 checking** | One-frontier proposition, shown to hold across published diversity decoders; only a second context leaves the line | Chain-of-Verification: AR, long multi-prompt pipeline, no sampling and no coverage. SimpleStrat: coverage without any check | Most plausible: C2 adds heads, C1 removes wrong ones | Main paper |
| 2 | **C1 alone in the wrapper** | First measurement of forward/backward disagreement as a correctness signal in dLLMs; one-pass open verification that needs masking | Directional Verification: one relation, AR teachers, used for distillation, no decoding or diversity | Coverage at equal accuracy likely if AUROC >= 0.70; higher accuracy needs checking the modal head too | Main paper |
| 3 | **C2 alone** | Wrong heads are bound to a wording, correct heads are not (to be shown); explained by access states | C3 and prompt agreement: across-question confidence, not selection within a question, no coverage | Possible on both axes, and the cheapest | Main paper if the finding holds; otherwise part of rank 1 |
| 4 | **C4** | The few flip questions are single-constraint violations (to be shown) | RI2VER: needs retrieval and one LLM call per constraint | Accuracy yes, coverage only through the wrapper | Short paper or a section |
| 5 | **C3** | Within-question P(True) on dLLMs, modal answer excluded | PRISM already uses it on LLaDA; 2609.33142 already gives the finding on AR models | Possible | Mandatory baseline, weak novelty |
| 6 | **C6** | A head's consequences reveal its truth | LME, TRE: across questions, detection only | Unlikely on one-token answers | Section, or for longer answers |
| 7 | C7, C8, C9 | Cheap variants of C1 and of order incoherence | DiSE, CoDR, ConTestS | Unlikely alone | Ablations |
| 8 | C10, C11, C12, C13 | None strong | See section 8 | Unlikely alone | Components |

- **What makes rank 1 a paper:** a negative result (18 signals, every published gate on one line), a short proposition that explains it, a dLLM-specific check, and a decoder that leaves the line.
- **Main weakness:** the proposition is elementary, so the paper stands or falls on the empirical gain. A reviewer will ask why an AR model could not do the same; the answer must be the one-pass infilling check, measured against C3 and against multi-prompt CoVe at equal passes.
- **Fairness:** baselines must get the same extra passes (e.g. 34 instead of 32), otherwise the gain looks like added compute.

---

## 10. Cheapest first experiment

- **One re-scoring run, no new decoding.** Take every distinct committed head in existing development logs. Do not touch the held-out test questions.
- **Compute:** C3, C1 (two layouts), C2 (four layouts), C4, C7, C8. This is a few passes per distinct head, not 32.
- **Report on NON-MODAL heads only:** within-question AUROC; the gain over p(h); an equal-weight average of standardised C1 + C2 + C3; and the oracle gain of the wrapper. Bootstrap by question.
- **Order of decisions**
  1. If the ORACLE check gives little recall at fixed accuracy, stop: no signal can help.
  2. If C3 and C1 are both below 0.60 on both models, drop the verification direction.
  3. If the equal-weight average reaches 0.70, run live decoding of C5.
- **Size:** about 200 correct and 200 wrong non-modal heads give +/-0.05 (Hanley-McNeil, assuming independence; clustering widens it). 60 and 60 give +/-0.09, too wide to separate 0.60 from 0.70.
- **Multiplicity:** with 18 signals already tried and more coming, the winner must be confirmed on fresh questions and seeds, with layouts and spans fixed beforehand.
