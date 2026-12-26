# Causes of output homogenization, and training-free interventions inside the model (focus: LLaDA-8B, Dream-7B)

Date: 2026-12-23. "Internal finding N" = item N in `00_internal_context.md`. "Offline test N" = section N in `06_offline_premise_tests.md`. Both are unpublished; nothing from them was used in a search.

**How much of each source was read**
- Main text read in full: SLR (2602.06665, with appendix tables), Karouzos et al. (2604.16027), Random Soft Prompts (2605.11936v1), EoS hidden reasoning (2603.05197), OSE (2612.30508).
- Read in part: Fortier et al. (EMNLP 2026 main.1621), VoidPadding (2606.17999), Where/When/How to steer (2612.11158), Alignment Paradox (2609.32617, sec. 3-5), FoCore (2605.01373), Continuous Context Sampling (ACL SRW 2026.126), BaseCal (ACL 2026 long.234), DiCal (2601.04277, sec. 4), Inter-Trajectory Dependence (2612.28808, sec. 1-4), PDC (2608.25311, sec. 1-2).
- **[E]** = only search excerpts seen. **[A]** = abstract only.
- "Not found" below means not found in my searches. It does not prove absence.

**New to our notes, and must be cited whatever we build:** SLR 2602.06665 (tested on CoverageQA), OSE 2612.30508 (2026-12-18, order noise for dLLMs), 2612.28808 (2026-12-17, "answer coverage" in dLLMs).

---

## 1. Causes: which are supported by interventional evidence?

### Takeaway
Best-supported account: pretraining already holds the preferred modes, SFT exposes and amplifies them, preference tuning sharpens further, and format and first tokens act as the trigger. Weights matter more than format. For dLLMs, the EOS effect is causally shown for length and accuracy, but I found no test of it for diversity.

### Cited Findings

| Candidate cause | Evidence | Type | Verdict |
|---|---|---|---|
| SFT data | Semantic diversity lost at SFT: 62% of Base (Olmo 3 Think) vs 38% (Instruct) — [2604.16027](https://arxiv.org/abs/2604.16027) | Released checkpoints; data and method differ together | Supported, not cleanly causal |
| SFT amplifies, does not create | Controlled LoRA-SFT: injecting the already most frequent metaphor raises it to 48-92%; an implausible one injected once gains 0 — [EMNLP 2026 main.1621](https://aclanthology.org/2026.emnlp-main.1621.pdf) | **Interventional** (training data) | Strong, narrow task |
| Convergence latent in base models | Few-shot or assistant-style prompts alone make base models converge — [same](https://aclanthology.org/2026.emnlp-main.1621.pdf) | **Interventional** (prompt) | Supported |
| Preference tuning | DPO removes 23 more points in Instruct, only 4 in the already collapsed Think — [2604.16027](https://arxiv.org/abs/2604.16027). For narrative text DPO is the steepest drop — [2507.20956](https://arxiv.org/abs/2507.20956) [E] | Stage comparison | Supported; **sources conflict** on which stage dominates |
| Typicality bias | Raters prefer the more base-likely response 51.6-60.8% of the time; weight 0.57±0.07 and 0.65±0.07; theory gives pi_ref^gamma, gamma>1 — [2510.01171](https://arxiv.org/html/2510.01171) [E] | Regression + derivation | Plausible, correlational |
| Typicality, second test | Small share of the logit shift, yet assigned 87-139% / 102-291% of the entropy loss — [Zenodo 25034717](https://doi.org/10.5281/zenodo.25034717) [A] | Counterfactual attribution | Suggestive; single author, not reviewed |
| Chat template | Same weights, other format: WritingPrompts diversity 0.403 vs 0.637; CommonGen 0.360 vs 0.492 — [2505.18949](https://aclanthology.org/2025.findings-emnlp.836.pdf) [E] | **Interventional** (inference) | Strong for open-ended text |
| Format vs weights | Without the chat wrapper, confident errors still sit 4.1-13.7x above base — [2609.32617](https://arxiv.org/html/2609.32617) | **Interventional** | Weights dominate |
| CoT format | Suppressing CoT costs accuracy and does not recover diversity — [2604.16027](https://arxiv.org/abs/2604.16027) | **Interventional**, negative | Not a cause |
| First tokens | Branching factor falls 2-5x overall, up to 12→1.2 at the first positions; a few stylistic tokens induce the same in a base model — [2506.17871v4](https://arxiv.org/html/2506.17871v4) [E] | **Interventional** (prefix) | Strong; matches internal finding 1 |
| Answer calibration | ECE base→instruct: LLaMA-3.1-8B 0.018→0.262, Qwen3-8B 0.042→0.400 — [2609.32617](https://arxiv.org/html/2609.32617). Same pattern on TriviaQA — [BaseCal](https://aclanthology.org/2026.acl-long.234.pdf) | Checkpoint comparison | Strong for *calibration* |
| Where the margin forms | Top-1 margin ≤0.3 until ~85% depth, then above 4.0 within three layers — [2609.32617](https://arxiv.org/html/2609.32617) | Logit lens | Correlational |
| Shared context across samples | One random soft prompt shared by all rollouts gives no Pass@N gain; a fresh one per rollout does — [2605.11936](https://arxiv.org/html/2605.11936v1) | **Interventional** | Direct evidence (AR, maths) |
| Retained context in dLLM repair | Successive repairs of one completion agree far more than restarts; blocking attention lowers agreement — [2612.28808](https://arxiv.org/abs/2612.28808) | **Interventional** | Strong, for post-completion repair only |
| Deterministic sampler (Dream) | 98.1% of commits hit the leftmost mask; 8 seeds give 8 identical outputs on 43.7% of GSM8K prompts — [2612.30508](https://arxiv.org/abs/2612.30508) | Order intervention | Strong; a sampler cause |
| EOS dominance in dLLMs | Banning EOS lifts LLaDA GSM8K (L=B=512) from 28.43 to 70.66 — [2606.17999](https://arxiv.org/html/2606.17999) | **Interventional**, on accuracy | Causal for truncation; untested for diversity |
| EOS pressure vs commitment | EOS preference nearly equal across decoders (0.782 vs 0.766), commitment differs 2x (0.912 vs 0.444) — [2608.05687](https://arxiv.org/html/2608.05687v1) [E] | **Interventional** (commit rule) | The sampler, not the belief |
| EOS tail as compute | Swapping EOS hidden states between runs raises the rank of the other run's answer (LLaDA1.5, Dream) — [2603.05197](https://arxiv.org/html/2603.05197) | **Interventional** (patching) | Strong: the EOS tail influences the answer |
| Attention concentration | Attention temperature beats decoding temperature slightly (Qwen3-1.7B MATH500 Pass@10 93.5 vs 92.8) — [ACL 2026 long.200](https://aclanthology.org/2026.acl-long.200.pdf) [E] | **Interventional**, small | Weak as a cause |

Also useful:
- Not all lost diversity is bad. The share that remains among *correct* outputs is 83.4% on IFEval, 57-64% on maths, 38% on MBPP, under 10% on HumanEval — [2604.16027](https://arxiv.org/abs/2604.16027).
- **Evidence conflicts on whether the base model knows better.** For base: semantic entropy separates right from wrong with AUROC 0.78 in base vs 0.51 in instruct — [2609.32617](https://arxiv.org/html/2609.32617). Against: on multiple choice, output AUROC is 0.29 *higher* in instruct — [2605.22007](https://arxiv.org/html/2605.22007) [E].
- AR models answer one-to-many questions by promoting all answers, then suppressing those already given — [EMNLP 2025 main.815](https://aclanthology.org/2025.emnlp-main.815/) [A].

### Inferences
- Two causes act at our decision point: a model cause (over-sharp head law) and a context cause (all K draws share one prompt and one EOS tail). Head temperature touches neither, which fits internal finding 5.
- Karouzos and Fortier say inference-time fixes cannot suffice. Karouzos only tested removing CoT. Section 2 shows inference-time base mixing does recover diversity, so the claim is too strong as stated.

### Gaps
- No study found that compares base and instruct diversity or calibration for LLaDA or Dream.
- No study found that links EOS commitment to cross-sample diversity in dLLMs.

---

## 2. Internal and prompt-side interventions (general LMs)

### Takeaway
Two interventions add *correct* distinct answers on multi-answer QA for about 2-4 precision points: restoring base weights in a middle block of layers, and letting the model see the other answers. Random head dropout, per-layer noise and uniform base/instruct averaging are weak or harmful.

### Cited Findings

**Base/instruct mixing**
- Selective Layer Restoration (SLR) copies base weights into one middle block (Llama-3.1-8B layers 12-17). No extra inference cost. The block is chosen with a random-number prompt proxy in under 1 h on one A100 — [2602.06665](https://arxiv.org/html/2602.06665v1).
- SLR on CoverageQA, 40 questions, 128 samples, precision / coverage — [2602.06665, Tables 3, 4, 7](https://arxiv.org/html/2602.06665v1):

| Model | Instruct T=1 | Instruct T=1.5 | SLR T=1 | SLR T=1.5 | Late block restored |
|---|---|---|---|---|---|
| Llama-3.1-8B | .986 / .204 | .982 / .329 | .968 / .461 | .947 / .617 | .901 / .274 |
| Qwen-2.5-7B | .999 / .086 | .985 / .123 | .978 / .226 | .962 / .408 | .695 / .206 |
| Gemma-2-9B | .994 / .096 | .990 / .167 | .978 / .307 | .978 / .506 | .951 / .230 |

- BACo routes single tokens to base or aligned model. The best rule gets 31.3% semantic dominance, a random router 17.0% — [PMLR v306](https://proceedings.mlr.press/v306/wang26jo.html) [E].
- Conformative decoding mixes base log-probs *inside the instruct nucleus*: diversity up modestly, precision kept; mixing before truncation gave low quality — [2507.20956](https://arxiv.org/abs/2507.20956) [E].
- Whole-weight interpolation raises pass@k on code — [Hindsight Merging](https://proceedings.mlr.press/v286/veselovsky25a.html) [E]; partial reversion of weight deltas does too — [Timber 2509.23595](https://arxiv.org/html/2509.23595) [E].
- Base probability as a post-hoc confidence score cuts ECE by 42.9% on average — [BaseCal](https://aclanthology.org/2026.acl-long.234.pdf). When base and instruct disagree, final-layer outputs do not tell which is right; support accumulated over late layers does — [DiCal 2601.04277](https://arxiv.org/abs/2601.04277).

**Noise and soft conditioning**
- Random Soft Prompts (10-20 random vectors, fresh per rollout) *re-rank* the first token (Spearman 0.709) at 73.3% accuracy. Temperature 2.0 moves less mass and drops to 20.8% — [2605.11936, Table 3](https://arxiv.org/html/2605.11936v1). Maths only; placed as a prefix on LLaMA-3.1-8B-Instruct it costs 7-9 points — [same](https://arxiv.org/html/2605.11936v1).
- Residual-stream noise raises Vendi score without collapse, but weaker models pay in quality (8.08→6.97); embedding noise can collapse a model fully — [2604.03380](https://arxiv.org/abs/2604.03380) [E].

**Steering across a batch**
- SPREAD pushes hidden states of parallel paths apart; at T=1 unique solutions do not rise (MATH500 3.14 vs 3.14-3.21; AIME24 6.97 vs 6.60-6.67) — [2511.08305](https://arxiv.org/abs/2511.08305) [E].
- In image transformers, repelling batch members inside attention, early steps and middle blocks, beats latent-space repulsion on diversity vs quality — [2603.28762](https://arxiv.org/html/2603.28762) [E]. Noise restricted to principal activation directions keeps alignment where plain noise loses it — [2605.11494](https://arxiv.org/html/2605.11494) [E].

**Attention, heads, layers**
- Randomising attention temperature per layer or per head *lowers* Pass@10 by 2.37% / 2.91% — [ACL 2026 long.200](https://aclanthology.org/2026.acl-long.200.pdf) [E]. Random head pruning also loses to plain sampling — [2506.03978](https://arxiv.org/abs/2506.03978) [E].
- Dropout self-guidance gives no FID gain (2.57 vs 2.56) and worse FD-DINOv2 (90.05 vs 68.64) — [2510.17136](https://arxiv.org/abs/2510.17136) [E].
- Layer contrast (DoLa) removes 8.3% of confident errors at 97% retention — [2609.32617, Table 3](https://arxiv.org/html/2609.32617).

**Prompt side**
- In-context regeneration is the strongest prompt method on NoveltyBench — [poster](https://barry.wang/assets/publication/NoveltyBench/Poster.pdf), [paper](https://arxiv.org/html/2504.05228) [E]. On Mistral-7B it raises distinct 4.37→7.13 but lowers utility 3.62→2.97 — [ACL SRW 2026.126](https://aclanthology.org/2026.acl-srw.126.pdf).

**SAE steering for diversity:** no paper found that uses SAE features to raise cross-sample diversity.

### Inferences
- SLR has not shown that it beats temperature at matched precision. Coverage gained per precision point lost, from its own tables: Llama 0.14 (SLR) vs 0.31 (T=1.5); Gemma 0.13 vs 0.18; Qwen 0.067 vs 0.026. Any test of ours needs the matched curve.
- Methods that *re-rank* (base weights, visible peers, random context) differ in kind from those that *flatten* (temperature, penalties). Everything rejected so far flattens or re-weights one law.

### Gaps
- No persona-ensemble result with a correctness metric on multi-answer QA was found.
- BaseCal reports ECE, Brier and selective accuracy in the parts I read, not ranking of several answers to one question. That ranking is what we need.

---

## 3. Masked diffusion LMs specifically

### Takeaway
Steering, SAE and guidance papers exist for LLaDA/Dream, but they target control or accuracy. Diversity work stays on order, tokens and prompt noise. Not found for dLLMs: layer restoration, EOS-attention blocking for diversity, exchange of answers between draws through the prompt, or keep/revoke of an alternative answer token for coverage.

### Cited Findings
- **Where steering works:** prompt tokens carry the effect; committed tokens carry none (MMLU LLaDA-1.5: none .31, prompt .73, committed .31, masked .34); strength is flat over steps — [2612.11158, Table 1](https://arxiv.org/abs/2612.11158).
- **When:** steering only while an attribute forms gives better quality in 82.2% of matched comparisons; Dream forms attributes late — [2605.10971](https://arxiv.org/html/2605.10971v2) [E].
- **SAEs:** trained on Dream and LLaDA; best steering in deep layers — [2602.05859](https://arxiv.org/html/2602.05859) [E].
- **Pre-draw probes read the question, not the draw:** step-0 correctness AUC 0.67-0.71 on GSM8K, but choosing seeds with it gains 0.0 — [ACL SRW 2026.15](https://doi.org/10.18653/v1/2026.acl-srw.15) [E].
- **Attention:** LLaDA has moving sinks, Dream's start at the rightmost mask — [2510.15731](https://arxiv.org/html/2510.15731) [E]; about 2% of high-attention tokens are MASK — [2601.07894](https://aclanthology.org/2026.findings-acl.404.pdf) [E].
- **Suffix pruning is lossless for speed:** DPad drops distant suffix tokens on LLaDA/Dream at comparable accuracy — [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/5dfd5e960d33adcf3671cf2d06c718ba-Abstract-Conference.html) [E].
- **MASK embedding:** Latent Refinement Decoding feeds back a mix of MASK and top-p embeddings — [2510.11052](https://arxiv.org/html/2510.11052v2) [E]. Not aimed at diversity. No per-draw MASK perturbation found.
- **Verify and revoke:** WINO re-masks tokens whose leave-one-out probability is low, using a shadow [MASK] block in the same pass — [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/435cce71b4007699041dfffa4f034079-Paper-Conference.pdf) [E]. COVER does this without flip-flops — [2602.06161](https://arxiv.org/html/2602.06161v2) [E]. PDC finds correct answers are more reproducible under regeneration and votes on them — [2608.25311](https://arxiv.org/abs/2608.25311). All aim at speed or single-answer accuracy.
- **Early answer convergence:** many answers are fixed by half of the steps — [Prophet, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/daadbff4d4ea884ca3d9d389a1dfc61c-Paper-Conference.pdf) [E].
- **Guidance:** RFG extrapolates away from base (LLaDA GSM8K 79.8→81.3; Dream MBPP 64.6→70.4). Plain base+instruct averaging at every step hurts (LLaDA GSM8K →68.0, Dream 80.9→68.3) — [2509.25604](https://arxiv.org/html/2509.25604v1) [E]. CFG is often needed only early — [2608.08082](https://arxiv.org/abs/2608.08082) [A].
- **Order noise (OSE):** on Dream MATH500, pass@N 73.7 vs 46.0, vote@8 58.2 vs 42.5, single draw within -1.0 to +2.3 across tasks. Order noise and temperature are substitutes and should not be stacked. Tasks are maths, multiple choice and Countdown; no multi-answer coverage — [2612.30508](https://arxiv.org/abs/2612.30508).

### Inferences
- The steering result (committed tokens inert) and the patching result (EOS states matter) conflict. Different tasks and edits may explain it. Any EOS-tail method needs a one-pass check first.
- A full-sequence dLLM recomputes everything each step, so prompt, mask or weights can change mid-run with no cache to rebuild. This is the cleanest "only a dLLM can do this" argument we have.

### Gaps
- No partial-forward or cached trick used for diversity was found.

---

## 4. Reported diversity-correctness numbers on multi-answer tasks

### Takeaway
Large models list many answers at a cost of about 4 precision points; 7-9B models pay 2-7 points for the same prompt trick. I found no full precision-coverage curve at K=8, and nothing for LLaDA or Dream.

### Cited Findings
- CoverageQA variant, N=100, 20 answers per call, mean over models, coverage / precision — [2510.01171, Table 17](https://arxiv.org/pdf/2510.01171) [E]: Direct 0.10 / 1.00; Listing 0.64 / 0.96; Multi-turn 0.51 / 0.96; Verbalized Sampling 0.67 / 0.96; VS multi-turn 0.71 / 0.96.
- 7-9B models with VS, precision / coverage — [2602.06665, Table 6](https://arxiv.org/html/2602.06665v1): Llama .954 / .365, Qwen .978 / .248, Gemma .926 / .192.
- Zero-shot multi-answer prompt on HotPotQA-Modified (k=3): average correct 0.20 vs 0.17 for single-answer RLVR, diversity 0.75 vs 0.59, top-1 0.17 vs 0.19 — [2603.24844](https://arxiv.org/abs/2603.24844) [E].
- AmbigQA: forcing more answers by lowering the end token costs about 7 precision points; answer-conditioned prompting keeps precision (chart values) — [2307.03897](https://arxiv.org/abs/2307.03897) [E].
- TAPS on LLaDA: Pass@5 up (HumanEval+ 52.4→56.7, GSM8K 90.6→91.2), mean accuracy 0.5-1.6 points up at T=0.7; a separate GSM8K test in the same paper reports a mild single-sample drop — [2601.22629](https://arxiv.org/html/2601.22629) [E].

### Inferences
- Verbalized Sampling barely beats plain listing (0.67 vs 0.64). The gain comes from *seeing the other answers*.
- Precision near 1.0 means easy conditions. Their costs will not transfer directly to our ~65% accuracy.

### Gaps
- SLR and VS use 100-128 samples. Coverage at K=8 is not reported.

---

## 5. Candidate methods, ranked by strength as a full ACL paper

The ranking is my judgement. It weighs a new finding or theorem, distance from the closest paper, and a realistic route to winning on both axes.

### 5.0 What "both axes" requires

**Price identity (own derivation, not from a source, needs a proof check).** Swap one duplicate modal draw for an alternative head. Let p_m, p_a be the accuracy of modal and alternative heads, and v the chance that a correct alternative is a new group. Then:
- accuracy changes by 100(p_a - p_m)/K points
- distinct correct groups change by p_a · v

With p_m = 0.715, p_a = 0.50, K = 8 (internal finding 6): -2.7 points for +0.50v groups, a slope of 0.19v groups per point. The measured frontier (0.13-0.15) follows if v is about 0.7-0.8. So the "one frontier" is what a fixed p_a predicts, and **the only lever is p_a**. At p_a = 0.60 the slope more than doubles (0.42v). At p_a = p_m diversity is free.

This could be the theory section of any paper below: *a rule that only reads the head law cannot raise p_a beyond what that law reveals; new information is needed.* Offline test 2 supports the premise (18 head-law signals, none separates).

**Targets, from the offline replay on LLaDA few-shot:**

| Point | Accuracy | Groups |
|---|---|---|
| Default (Det) | 68.2 | 1.20 |
| TLC10 | 64.0 | 1.69 |
| EGI | 51.9 | 1.61 |
| Host + verifier with AUC 0.65 | 65.8 | 1.83 |
| Host + verifier with AUC 0.70 | 65.8 | 2.05 |

A verifier at AUC ≥ 0.65 would beat TLC and EGI on both axes. It would **not** beat the default's accuracy on this setup, because the host itself starts 2.4 points lower.

**Shared cheap test (H0).** Use DEV questions only, never `test_unseen`.
1. Rebuild the canvas at head opening and run one forward pass per condition.
2. Label heads by matching the first token of gold answers.
3. *For verifiers:* within-question AUC for correct vs wrong non-modal heads, on top of probability. Go line 0.70 (offline test 3).
4. *For re-rankers:* compare expected accuracy and groups at K=8 with the head-temperature curve at matched accuracy.
5. Only 23 questions had both kinds of heads, so an AUC there has a wide interval. Label the top ~20 heads per question, not only the drawn ones, before trusting 0.70.

### 5.1 Summary

| Rank | Method | Rules kept? | Win on both axes? | Paper strength |
|---|---|---|---|---|
| 1 | Write, then check | Yes | Yes, if AUC ≥ 0.65-0.70 | Strong |
| 2 | Live peer list | Yes | Possible | Strong if the finding holds |
| 3 | Base layers until the head commits | No (base weights) | Possible; coverage likely | Medium-strong, theme fit |
| 4 | Head blind to committed EOS | Yes | Uncertain | Medium: finding first |
| 5 | Base-checked alternatives | No (second model) | Yes, if AUC ≥ 0.65-0.70 | Medium; crowded |
| 6 | Agreement across prompt views | Yes | Yes, if AUC ≥ 0.65-0.70 | Medium |
| 7 | De-moded soft mask | Yes | Same | Medium-weak; best inside 1 |
| 8 | Per-draw prompt view | Yes | Unlikely | Weak-medium |
| 9 | Slot canvas | Changes the task | Possible | Baseline, not a method paper |
| 10 | On-manifold repulsion | Yes | Unlikely | Weak |
| 11 | Per-draw attention temperature | Yes | Unlikely | Weak |
| 12 | Random soft suffix | Yes | Unlikely | Weak |
| 13 | Layer-trajectory screen | Yes | Unlikely | Weak; free diagnostic |

### 5.2 Details

**1. Write, then check (spend the EOS tail's passes on testing alternatives)**
- Mechanism: commit the obvious EOS tail in bulk. Use the freed passes to write a tentative alternative head plus its short answer, score it, then keep or revoke it. Scores to compare: leave-one-out head probability (shadow mask), reproducibility after re-masking, and a yes/no self-check slot placed in the unused tail.
- Why it could move the frontier: it raises p_a with information that exists only *after* writing (internal finding 6: AUC 0.70-0.75 after vs 0.54-0.56 before).
- Extra cost: designed to be neutral at 32 passes.
- Closest prior: WINO, COVER, PDC, Prophet.
- Cheapest falsification: (a) from logs, does bulk EOS commit change the head law? (b) about 20 heads x 50 questions, one or two passes each; stop if no score reaches within-question AUC 0.70. The internal 0.70-0.75 may be partly *between* questions, so check this first.
- **Paper line.** *New:* a dLLM cannot tell good alternatives before writing them but can after, plus the price identity. *Closest and what it lacks:* WINO revokes tokens to fix parallel-decoding errors in one sample; it has no parallel draws, no alternative answers and no coverage metric. [2612.28808](https://arxiv.org/abs/2612.28808) shows post-completion repair loses coverage and explicitly leaves remasking *during* decoding open. *Both axes:* yes against TLC and EGI if the AUC line is met; not against default accuracy on LLaDA few-shot.

**2. Live peer list**
- Mechanism: when a draw commits its answer, write that answer into the prompt of still-undecided draws ("already given: X, Y").
- Why: the model removes X *and its aliases* and re-ranks the rest using the question. HNR only subtracts mass from one token inside a fixed nucleus.
- Extra cost: a few prompt tokens, 0 passes. Needs staggered head commits, as HNR does.
- Closest prior: in-context regeneration (NoveltyBench), listing, Self-Repulsion.
- Cheapest falsification: H0 with 1, 3 and 5 peer answers inserted; stop if the new top head is correct no more often than ~50%. Control: insert unrelated answers. Risk: the utility drop seen on Mistral-7B.
- **Paper line.** *New:* whether dLLMs have the promote-then-suppress behaviour, and that parallel draws can use it mid-denoising without restart. *Closest and what it lacks:* in-context regeneration is sequential (draw k waits for k-1) and AR; Self-Repulsion acts on token counts, not on meaning. *Both axes:* possible, since it can raise p_a; no direct evidence yet at 7-8B.

**3. Base layers until the head commits**
- Mechanism: run one middle block with base weights until position 0 commits, then switch to full Instruct.
- Why: changes *which* answers rank high; the rest of the answer keeps Instruct quality.
- Extra cost: 0 passes; memory for one block. Needs the Base checkpoint (large download).
- Closest prior: SLR, BACo, Hindsight Merging, Timber.
- Cheapest falsification: fix the block with SLR's proxy, then H0 against the temperature curve. Also run static SLR: if gating adds nothing, no dLLM-specific claim remains.
- **Paper line.** *New:* first localisation of homogenization in a dLLM (weights vs sampler, which layers, which steps), a direct fit to the homogenization theme. *Closest and what it lacks:* SLR is AR only, static over time, and never compares with temperature at matched precision. *Both axes:* coverage very likely up; accuracy more likely slightly down (SLR lost 1.6-2.1 points), so a win over TLC is possible and over the default unlikely. Breaks the "same weights" rule.

**4. Head blind to committed EOS**
- Mechanism: block attention from position 0 to committed EOS tokens (keep 2) until the head commits.
- Why: ~61 of 64 positions are EOS before the head opens (internal finding 2), the same context in every draw.
- Extra cost: none (attention mask).
- Closest prior: VoidPadding's attention test, DPad, 2603.05197.
- Cheapest falsification: H0 with 0, 2, 8 and all EOS visible. Stop if the top head changes on under ~5% of questions.
- **Paper line.** *New:* a causal test of whether the EOS tail itself homogenizes answers. *Closest and what it lacks:* VoidPadding shows the attention effect on overflow in one trajectory, DPad drops the suffix for speed; neither measures diversity. *Both axes:* uncertain. "EOS as compute" predicts an accuracy loss. Publishable as a finding either way, but thin alone; best as the analysis section of 1.

**5. Base-checked alternatives**
- Mechanism: admit a non-modal head only if the Base model, on the same canvas, also ranks it high.
- Why: a second opinion that is better calibrated in AR models.
- Extra cost: 1 Base pass per draw or per question (33 vs 32) and a second 8B model.
- Closest prior: BaseCal, DiCal, conformative decoding, BACo.
- Cheapest falsification: H0 AUC of Base rank, on top of instruct probability. Go line 0.70.
- **Paper line.** *New:* the base model as a *selector among several valid answers*, not a confidence score for one. *Closest and what it lacks:* BaseCal rescales confidence after generation, AR only, single answer. *Both axes:* yes if AUC is met. The prior is mixed: better ECE does not imply better ranking, and one study finds output AUROC 0.29 higher in instruct. Run together with 3, since both need the Base checkpoint.

**6. Agreement across prompt views**
- Mechanism: each of the K draws gets its own mild prompt perturbation; admit a non-modal head only if several views rank it high.
- Why: separates stable alternatives from tail noise with new contexts. Offline test 2 already ruled out agreement across *schedules*, not across prompts.
- Extra cost: none if views come from the K draws.
- Closest prior: TAPS, Random Soft Prompts, self-consistency.
- Cheapest falsification: 16 perturbed passes per question; AUC on top of mean probability. Go line 0.70.
- **Paper line.** *New:* perturbation used to *verify* alternatives instead of to create them. *Closest and what it lacks:* TAPS injects noise to spread draws and never uses agreement between them. *Both axes:* yes if AUC is met; the failure on schedules lowers my expectation.

**7. De-moded soft mask**
- Mechanism: for one step, feed position 0 a mix of MASK and the non-modal, untaken candidates, then read the refreshed law.
- Why: the model sees the alternatives' meaning and can reject them.
- Extra cost: one step already spent.
- Closest prior: Latent Refinement Decoding, soft-masked diffusion.
- Cheapest falsification: AUC of the logit change (after minus before). Go line 0.70.
- **Paper line.** *New:* feedback of the *non-modal* mass as a probe. *Closest and what it lacks:* Latent Refinement Decoding feeds back the predicted mode to improve quality; no diversity goal. *Both axes:* only as a cheaper scorer inside 1.

**8. Per-draw prompt view, then restore**
- Mechanism: each draw sees another example order or a template-free prompt until its head commits, then all return to the standard prompt.
- Why: format causally changes diversity at fixed weights.
- Extra cost: none.
- Closest prior: Price of Format, paraphrase ensembles, TAPS.
- Cheapest falsification: H0 with 8 example orders; compare the mixture law with a temperature-matched single law.
- **Paper line.** *New:* the mid-run switch, possible only in dLLMs. *Closest and what it lacks:* paraphrase ensembles keep the changed prompt to the end and pay its quality cost. *Both axes:* unlikely; mixing laws adds spread, not precision.

**9. Slot canvas**
- Mechanism: one canvas with 8 short answer slots, denoised jointly.
- Why: slots see each other in both directions, so suppression is learned.
- Extra cost: about 1/8 of the current compute.
- Closest prior: listing, Verbalized Sampling, D5P4.
- Cheapest falsification: 50 DEV questions, one canvas each, against TLC and HNR.
- **Paper line.** *New:* little beyond the bidirectional slots. *Closest and what it lacks:* Verbalized Sampling lists left to right in AR models. *Both axes:* possible, and this is a danger to us: reviewers will ask for it, so run it early as a baseline.

**10. On-manifold repulsion between draws**
- Mechanism: in middle layers, push the K hidden states at position 0 apart along principal activation directions.
- Why: acts before any commit, so it does not need staggered heads.
- Extra cost: small, no pass. Needs an initial difference between draws.
- Closest prior: 2603.28762, 2605.11494, SPREAD, ODD.
- Cheapest falsification: H0 with 8 coupled states, one strength.
- **Paper line.** *New:* first use in dLLMs. *Closest and what it lacks:* SPREAD is AR only, and gained nothing in unique solutions at T=1. *Both axes:* unlikely; it adds no correctness information.

**11. Per-draw attention temperature**
- Mechanism: one value from 0.9-1.1 per draw, all layers, until the head commits.
- Why: changes how evidence is weighted, so it can re-rank.
- Extra cost: none.
- Closest prior: ACL 2026 long.200.
- Cheapest falsification: H0 with 5 values; stop if the top-5 order is unchanged on over 95% of questions.
- **Paper line.** *New:* only the transfer to dLLMs. *Closest and what it lacks:* the ACL paper covers AR reasoning, not coverage. *Both axes:* unlikely; its gain over temperature was under 1 point in the example above.

**12. Random soft suffix, removed at head commit**
- Mechanism: per draw, 10-20 random vectors after the prompt, dropped when the head commits.
- Why: re-ranks the first token at little accuracy cost in AR models.
- Extra cost: 10-20 tokens.
- Closest prior: Random Soft Prompts, TAPS.
- Cheapest falsification: H0 against TAPS and temperature at matched accuracy.
- **Paper line.** *New:* very little. *Closest and what it lacks:* Random Soft Prompts lacks dLLMs and multi-answer tasks; TAPS already perturbs prompts in dLLMs. *Both axes:* unlikely. Use it as the perturbation source for 6.

**13. Layer-trajectory screen**
- Mechanism: admit a non-modal head only if it was strong before the late-layer margin jump.
- Why: margins form only in the last ~15% of layers.
- Extra cost: none.
- Closest prior: DoLa, DiCal.
- Cheapest falsification: H0 AUC, free with one instrumented pass. Go line 0.70.
- **Paper line.** *New:* a diagnostic only. *Closest and what it lacks:* DiCal uses late-layer support to choose between two models' answers, for calibration in AR models. *Both axes:* unlikely; probes find no hidden correct entity on confident errors.

### 5.3 Suggested order of work
1. **One instrumented run** on DEV covering 1, 4, 6, 7 and 13. All keep the same weights.
2. **Prompt edits only:** 2 and 9. Run 9 early, because it may be the baseline to beat.
3. **If the Base checkpoint is available:** 3 and 5 together.

If 1 passes the AUC line, the strongest single paper I see is **price identity + 4 as analysis + 1 as method, with 9 and OSE as baselines**. If no verifier passes, 3 is the best fallback, because its layer-and-step localisation is a finding even without a win.

**Do not spend GPU on:** base+instruct averaging at all steps; random head or layer dropout; independent noise per layer or head; unscaled embedding noise; steering only committed tokens; choosing seeds with a step-0 probe; OSE stacked on temperature.
