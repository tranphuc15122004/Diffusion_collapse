# Council outcome (Claude + Codex gpt-6.1-sol + Gemini gemini-4-neon-high), 2026-12-22

Process: Claude committed its position first; both models then answered the same neutral brief blind (only the four notes were shared).

## Claude position (committed first)
# Claude's position (committed before the blind round)

Conclusion: stop tuning floor constants. The best next method is "stratified head + head-only sharpening with a protected modal stratum":
1. Keep per-draw-jitter head stratification (has the any-event >= iid guarantee; shared offset does not, despite +0.04 in replay).
2. Base schedule: start>=1 floor that opens position 0 at ~steps 14-18 and commits it first (LFstart2 or GuardFloor-like), not LF065 (start 0 relatives regressed; A3 lower bound -5.83 on its own selection seeds).
3. Accuracy lever: the A3 gap comes from heads spread off the modal answer (non-modal heads ~52% correct vs modal ~72%) and from "mode flips" when position 0 opens early. Because stratification covers group g with prob ~min(1,8p_g) instead of 1-(1-p_g)^8, the head can be sharpened (head temperature < 0.6, e.g. pick T so that coverage loss is small) and accuracy recovered while keeping most diversity. Constant-free version: choose head temperature per question so that the stratified coverage of the top-k heads is maximal... (not yet worked out).
Confidence: medium-low (0.4) that this beats TLC10 on recall AND passes A3; 0.7 that stratification gain survives.
What would change my mind: offline replay showing sharpening loses more groups than it gains accuracy; or LF065 A30 run surprising on the upside.

## Codex sol (blind)
**My next run would be GuardFloor with jittered head stratification and fixed, mild head cooling.** This targets A3 while preserving coverage through coupling. I would not currently predict that any proposal clears all three CIs.

Decisive findings, citing note question numbers:

- **Screening winners are unreliable.** Seven LF arms’ mean advantage shrank from +2.01 to −0.22 Recall points and +0.053 to −0.182 ΔEH on replication; recall ranks reversed, ρ=−0.56. (`internal_results.md`, Q1)
- **Head stratification is the strongest replicated component:** +0.745 Recall [0.264, 1.329], +0.145 ΔEH [0.068, 0.234], essentially unchanged accuracy. (`internal_results.md`, Q3)
- **The current combination still misses the target:** versus TLC10, +0.28 Recall [−0.48, 1.29]; versus EGI, −0.07 ΔEH; versus Det, −4.19 accuracy points. (`internal_results.md`, Q1)
- **Correct-group diversity is almost entirely head diversity:** different correct groups share the head in only 0–0.5% of non-EGI pairs. Multi-position coupling has little demonstrated payoff. (`draw_mechanisms.md`, Q1–2)
- **Commit context matters:** stratification changes 40% of heads when the head commits first, versus 11% otherwise. GuardFloor makes it first in 96.2% of draws. This supports—but does not establish—transfer of the coupling gain. (`draw_mechanisms.md`, Q3)
- **Accuracy losses arise primarily from wrong heads**, including wrong modal attractors; question-adjusted opening-time associations are nearly flat. More timing tweaks lack a convincing accuracy mechanism. (`draw_mechanisms.md`, Q3–4)
- **Fixed-law extensions face a small estimated ceiling:** about 1.66 groups versus 1.61 already achieved. This is an uncertain estimate, not a proven +0.05 empirical headroom limit. (`extension_designs.md`, Q6)
- **GuardFloor is the most promising accuracy host:** six-seed ΔAcc≈−0.35, versus LFstart2≈−1.38, though GuardFloor’s A3 lower bound remains −4.17. (`internal_results.md`, Q1)
- **Novelty must concern diffusion commit mechanics and guarantees.** Arithmetic sampling already supplies coupled codes; DAST supplies semantic ordering. Neither “stratification” nor “head-first diversity” alone is a defensible novelty claim. (`literature.md`, Q1–2)

**One algorithm to run**

Use the existing GuardFloor configuration unchanged. At each question:

1. Generate a random permutation π of eight strata and independent \(V_i\sim U[0,1)\). Set \(U_i=(\pi(i)+V_i)/8\), independently of position and continuation RNG.
2. Reuse \(U_i\) for position 0 at every step until commitment, using inverse CDF in the existing vocabulary-ID order.
3. For that candidate distribution only, use **head temperature 0.5**, with top-p 0.95 recomputed afterward. All other candidates retain temperature 0.6.
4. Keep the position selector’s original probabilities, scores and RNG: cooling must not feed back into selection before head commitment. Re-gather candidate-dependent bookkeeping correctly.
5. Retain ordinary independent continuation noise. Assert identical pre-head histories between cooled-iid and cooled-stratified controls.

Temperature 0.5 is a **fixed engineering choice, not a theoretically optimal constant**. No sweep.

The rationale is coupling-aware concentration: independent draws waste concentrated mass; stratification can retain moderately probable alternatives while cooling reduces wrong-tail exposure. GuardFloor supplies the diffusion-specific commit control.

**Predictions, explicitly guesses:** relative to uncooled GuardFloor, accuracy +0–1.5 points, Recall +0–0.8 points, ΔEH +0.03–0.15. Recall and EH point-estimate wins are plausible; CI wins remain uncertain. A3 has better prospects than with LF065, but remains the principal risk. Cooling can strengthen a wrong mode and erase rare correct groups. The coupling preserves the **cooled host law**, not the original law; its guarantee covers neither EH nor A3.

The defensible contribution is this interaction plus the commit-time argument, supported by iid/coupled × cooled/uncooled ablations—not a claim of inventing arithmetic sampling.

**Runner-up 1 — GuardFloor + existing jittered head coupling.**  
No cooling; cleanest test of the “head first” mechanism and transferability.  
Likely improves coverage, but cannot improve expected accuracy; A3 may still fail.

**Runner-up 2 — LFstart2 + fixed prompt-level two-ended vocabulary order.**  
Anchor the top two step-0 head candidates at opposite CDF ends; retain independent jitter.  
Cheap and guarantee-compatible, but estimated headroom is tiny and it leaves A3 unresolved.

**Shared offset versus jitter**

Use **independent jitter in the main method**; report systematic coupling as an ablation. Both observations can hold: replay estimates an average +0.037 groups, while a counterexample disproves a universal guarantee. The periodic-event example gives systematic coverage 0.24 versus approximately 0.889 iid (`extension_designs.md`, Q5). Jitter yields
\[
P(\text{miss }A)=\prod_j(1-\bar h_{A,j})\le(1-p_A)^8.
\]
Shared offset does not factor this way. The small replay gain does not justify surrendering the strongest theoretical distinction.

**Cheapest decision test**

Run **50 questions × two fresh seeds, GuardFloor only**, logging head logits at commitment: roughly 30–60 minutes estimated. Replay the fixed 0.5/cooled-jitter proposal offline against uncooled coupling, conservatively treating unseen heads as wrong and ambiguous continuations as uncertain. Stop if cooling loses Recall/EH without recovering accuracy. Replay is a screening test; surviving it warrants a same-device, paired full run with question-level CIs.
## Gemini neon (blind)
## 1. Decisive Insights

- **Diversity is a head-token problem:** 68–79% of hits are duplicate groups; non-EGI same-group correct pairs share token 0 in 97.5–100% of cases, while different-group pairs share token 0 in 0–0.5% and tokens 0–1 in 0.00% (`notes/draw_mechanisms.md:14-31,45-50`). Stratifying positions ≥1 (`D1`/`D4`) has ~0 headroom here.
- **Law-preserving coupling on LFstart2 cannot pass the bar:** On 50q×4 fresh seeds, `lf_strat` hits 1.61 groups (Recall 8.71 vs TLC10 8.43, CI [−0.48,+1.29]; ΔEH vs EGI −0.07 [−0.21,+0.05]; Acc −4.19 [−9.13,+0.44]) (`notes/internal_results.md:36-38`). The bias-corrected union-bound ceiling `sum_g min(1, 8p_g)` is **1.662 groups** (+0.05 headroom ≈ +0.25 pp Recall) (`notes/extension_designs.md:207-220`).
- **LF065 is a selection-bias trap:** 2-seed→replication shrinkage across 7 LF arms cut ΔRecall_TLC from +2.01 to −0.22 pp (Spearman −0.56) and ΔEH_EGI from +0.053 to −0.182; every start-0 arm regressed below TLC10 (`notes/internal_results.md:11,22-30,65`). LF065 already fails A3 on 101/202 (L=−5.83), and 77% of its gain vs RCD-05 comes from 2 questions (`notes/internal_results.md:170-185`).
- **Accuracy loss vs Det is driven by early-open mode flips and modal-share dilution:** 5 questions explain −4.3 of the −4.19 pp gap (without them: +0.14); on `covqa_116` (6% vs 81%), 21/30 wrong LF draws opened pos 0 at step ≤16 (`notes/draw_mechanisms.md:113-124`). Det has higher accuracy on *both* modal (71.7% vs 70.7%) and non-modal (54.8% vs 52.8%) heads (`notes/draw_mechanisms.md:128-135`).
- **Inference on why Det collapses:** Det commits 61.2 EOS tokens before pos 0 (open0=31.7, mean length 1.48 vs LF 1.81) (`notes/draw_mechanisms.md:54,79`), which likely locks answer length via early EOS commits at positions 1–3 and commits later content tokens before pos 0 in 19.1% of draws.
- **Committing pos 0 first maximizes stratification bite:** Stratification changes 40% of heads when pos 0 is the first content commit vs 11% otherwise; committing another content token first also hurts accuracy by −1.0 to −2.4 pp (`notes/draw_mechanisms.md:97-103`). GuardFloor commits pos 0 first in 96.2% (open0=19.5) and nearly matches Det accuracy (70.42% vs 70.76%), though with ~8 tuned constants and L=−4.75 without seed 404 (`notes/draw_mechanisms.md:83`; `notes/internal_results.md:32-33,102`).
- **Tail heads collapse in accuracy, so hard caps underperform tempering:** Rank 1–4 head accuracies are 70%, 57%, 54%, 35% (`notes/draw_mechanisms.md:184`). In replay, `T=1.3+strat` gets 1.768 groups at −1.19 pp Acc vs `cap≤3` at 1.810 groups and −4.01 pp Acc (`notes/draw_mechanisms.md:176-187`).
- **Prior-art constraint:** Vilnis (ICML'23) and DAST (`2609.33038`) own AR systematic coupling; TLC (`2604.09921`), EGI (`2609.34509`), and Self-Repulsion (`2609.39560`) own dLLM order/repulsion (`notes/literature.md:20-55,83-106`). The unoccupied, defensible space is **dLLM fork-synchronizing order control + law-guaranteed head stratification** (which DAST lacks, `notes/literature.md:105,121`).
- **Cross-GPU comparisons are invalid:** L4 vs A30 differed in 99/240 texts (`notes/internal_results.md:117`); all baselines must share one GPU job.

## 2. Proposed Method: Prefix-Protected `strict_tpp` + Nucleus-Native Prior-Ordered Head Stratification

**Algorithm (one unified, dLLM-specific method; zero tuned constants, one a priori buffer `L_buf = gen_len // 4 + 1 = 17`):**
1. **dLLM Order Rule (Prefix-Protected `strict_tpp`):** Run vanilla `Det` (`strict_tpp`, `src/llada_sampler.py`), except while `pos 0` is `[MASK]`, subtract `1e4` from selection scores of positions `1..L_buf-1` (`1..16`). Once `pos 0` commits, lift the penalty and finish by vanilla `strict_tpp`. Because `64 - L_buf = 47` is odd and 2 tokens unmask/step, `{0} ∪ {17..63}` has 48 tokens (24×2): trailing EOS tokens in `17..63` commit first (settling short-answer format, avoiding step ≤16 mode flips), `1..16` stay masked (preventing Det's length-locking), and `pos 0` commits **strictly first in `0..16` in 100% of draws** at a nearly synchronized step `tau_0 ≤ 24` (eliminating cross-draw CDF smearing, `notes/extension_designs.md:38`).
2. **Fork-Only Nucleus-Native Head Law (`D6`):** At `pos 0` only, take existing `p = sample_probs[:, 0]` (already `T=0.6`, `top_p=0.95` in `experiments/reach_dev/strat/run.py`) and undo the protocol's temperature sharpening **strictly inside its nucleus**: `q(v) ∝ p(v)^T` (`= p(v)^0.6`) for `p(v) > 0`, `0` otherwise. Keep `T=0.6` on all continuations `j ≥ 1`. On confident questions (`|support|=1`), `q = p` (0 accuracy tax); on multi-answer questions, native `T_head=1.0` breaks the 1.66-group ceiling without sampling tail junk.
3. **Prior-Ordered Jittered Stratification (`D2a`):** At `step == 0`, fix `sigma = argsort(-p_step0[0, 0], descending=True, stable=True)` (`notes/extension_designs.md:109-116`). Decode `x[:, 0]` via `inverse_cdf(q[:, sigma], u[:, 0])` using the existing reused permuted-jitter code `u[:, 0] = (perm + v)/8`, preserving exact marginals `q` and the AM-GM any-event bound `E[groups] >= iid(q)`.

**Expected effects (inferred estimates/guesses):**
- **Recall@8 vs TLC10:** *Guess: ~9.4–10.1% (+1.0 to +1.7 pp vs TLC10 8.43%, clearing CI).* Removing length-lock + native `q` + synchronized 100% pos-0-first stratification should yield ~1.78–1.92 groups/cell (vs `lf_strat` 1.61).
- **ΔEH vs EGI:** *Guess: +0.08 to +0.16 vs EGI (clearing CI).* Raising groups by +0.20–0.30 at Det-like hits lowers wasted/hits from 68.8% toward ~62–64%.
- **A3 (`Acc − Det` lower 95% CI ≥ −3.0 pp):** *Guess: mean −0.8 to −1.8 pp, L ≈ −2.5 to −3.3 pp (borderline-pass).* Settling 47 trailing EOS eliminates catastrophic mode flips (shrinking CI width from LFstart2's ~4.8 pp toward ~1.8–2.2 pp), and nucleus restriction spares confident questions.

**Biggest risk:** Two-sided—(a) 47 trailing EOS at `L_buf=17` may still sharpen `p_{tau_0}` too close to Det (`|support|=1`), capping groups near ~1.65; or (b) `T_head=1.0` (`p^0.6`) may still cost ~2–2.5 pp on multi-answer questions, pushing `L` just below −3.0.

## 3. Runner-Up Proposals

1. **Prefix-Protected `strict_tpp` + Nucleus Harmonic/Quadratic Self-Repulsion:** Keep `L_buf=17` synchronization, then sample draws `d=0..7` sequentially at `pos 0` from `q_d(v) ∝ p(v)/(1+c_d(v))^2` inside the `T=0.6, top_p=0.95` nucleus.
   This directly prevents non-modal duplicate collisions while leaving dominated questions on the mode, likely maximizing ΔEH and Recall@8 at lower accuracy cost.
   Main drawbacks: loses exact per-draw marginals and overlaps closely with Self-Repulsion (`notes/literature.md:45-52`).

2. **GuardFloor + Prior-Ordered Head Stratification + Midpoint Head Tempering (`T_head=sqrt(T)≈0.775`):** Apply `D2a` jittered stratification (never tested on GuardFloor, where pos 0 is first in 96.2%) with mild nucleus flattening `p^{0.775}` at `pos 0`.
   Lower schedule risk since GuardFloor already beats TLC10/EGI on 6-seed point estimates at 70.42% Acc (`notes/internal_results.md:14,32`).
   Main drawbacks: retains GuardFloor's ~8 hand-tuned constants (`notes/internal_results.md:102`) and non-seed-404 A3 weakness (L=−4.75).

## 4. Adjudication: Permuted Jitter vs. Shared-Offset Systematic

**Use per-draw permuted jitter as the paper's main method; report systematic only as an ablation.**
- The replay gain of systematic (+0.037 groups, `notes/draw_mechanisms.md:174-175`) is **2.5× below** the ~±0.10-group minimum detectable difference of a 4-seed×50q GPU run (`notes/extension_designs.md:247`) and assumes fixed per-question head laws.
- Shared-offset loses the any-event `>= iid` AM-GM guarantee (`notes/extension_designs.md:152-156`, periodic counterexample 0.24 vs 0.887 iid).
- Strategically, shared-offset is identical to Vilnis (2023) and DAST (2026), whereas permuted jitter's exact `E[distinct groups] >= iid` theorem under variable dLLM commit orders is a core theoretical differentiator over DAST (`notes/literature.md:105,121`).

## 5. <1 GPU-Hour Go/No-Go Test

Run **one 100-cell logging pass** (~25–35 min on A30, `notes/extension_designs.md:214,235`) of `Prefix-Protected strict_tpp (L_buf=17)` (`iid`, 50 HS questions × 2 seeds, matched CRN to `Det`), saving `tau_0`, `p_0(pos 0)`, and `p_{tau_0}(pos 0)` nucleus IDs/probs. Because `tau_0` and `p_{tau_0}` are independent of the head uniform (`notes/extension_designs.md:34`), replay offline in seconds on CPU across `T_head ∈ {0.6, 0.775, 1.0}`, `sigma ∈ {id, prior, two-ended}`, jitter vs systematic, and Runner-up 1 using the existing 50-question head→group map. **Go to full 4-seed A30 run** only if (1) base `L_buf=17` eliminates `covqa_116`/`109` mode flips (`Acc − Det ≥ −1.0 pp`) and (2) offline replay achieves ≥1.80 groups at projected `Acc − Det ≥ −1.5 pp` (else test `L_buf=25` in 15 min or pivot to Runner-up 1).

## Claude adjudication
- Agreement (3/3, independent reasons): drop LF065 as main method (selection bias); keep per-draw permuted jitter as the main coupling, shared offset only as ablation (loses any-event >= iid guarantee; +0.037 replay gain is below detectable effect; overlaps Vilnis/DAST); diversity is decided at the head token, so multi-position coupling is not worth it; the host schedule must commit position 0 first.
- Disagreement: head temperature direction. Codex/Claude: cool head (T=0.5) to recover accuracy (A3). Neon: heat head inside the nucleus (q ∝ p^0.6, i.e. native T=1) to break the ~1.66-group ceiling. Neon also proposes a new host schedule (prefix-protected strict_tpp, buffer 17) on the claim that early opening causes mode flips; draw_mechanisms.md finds question-adjusted accuracy nearly flat across opening steps, which weakens that claim (unresolved; covqa_116 is one case).
- Settled by evidence, not vote: all three propose the same decisive test. Log, for each draw, the commit step and the full position-0 candidate distribution at that step (independent of the head uniform), on the host schedule(s), 50 questions x 2 fresh seeds (~30-60 min A30 per host). Then replay offline: head T in {0.5, 0.6, 0.775, 1.0}, vocab order {id, prior, two-ended}, jitter vs shared offset, treating never-seen heads as wrong. Go to a full paired 4-seed run only if a variant reaches >=1.80 groups with projected Acc−Det >= −1.5.
