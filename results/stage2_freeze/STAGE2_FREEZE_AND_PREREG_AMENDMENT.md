# Stage II-E Freeze & Pre-Registration Amendment (Ready for Sealed Phase C)

**Freeze Status:** `LOCKED_FOR_PHASE_C` (`2026-12-14`)  
**Zero Test Leakage Audit:** `clean_zero_leakage = True` across `551` `run_meta.json` and `553` `predictions.jsonl` files (`test_unseen_touched = 0 / 145`, `short_test_touched = 0 / 30`).  
**Colab Compute Ledger:** Start `161.17 CU` -> Post `II-A` `152.57 CU` (`8.60`) -> Post `II-B1` `139.03 CU` (`13.54`) -> Post `II-B2` `130.67 CU` (`8.36`) -> Post `II-C` `114.04 CU` (`16.63`) -> Post `II-D` **`104.02 CU`** (`10.02`). Active sessions: `0`. Remaining cushion above `97.57 CU` Phase C reserve: **`+6.45 CU`**.

---

## 1. Frozen Single Unified Method (`M3 RAC(3,18)`)

Zero per-model or per-task hyperparameter tuning is permitted after this freeze:

- **Algorithm:** Reachability-Aware Commitment (`RAC`) over exact `K=2` Plackett-Luce subsets (`O(M^2)` exact evaluation, exact `O(M)` committed-inclusive boundary-risk suffix `R_t^all`).
- **Frozen Parameters:**
  - `--alg strict_tpp --temperature 0.6 --rank-temperature 0.6 --rank-pre-top-p`
  - `--rac-enable --rac-prior pl15 --rac-alpha 3.0 --rac-gamma 18.0 --rac-eta-h 0.0`
  - `--rac-risk-mode all --rac-u-mode visible --rac-interaction-mode joint --rac-kl-cap 0.0`
  - Full denoising window (`rac_early_window_frac = None`), matched NFE (`0` extra forwards), frozen weights (`bf16`), strictly `i.i.d.` single-sample decoding (`0` cross-draw coupling).
- **Zero-Tuning Block Diffusion Support (`--block-length 32`):** Uses exact global boundary clipping $B_t^{(b)} = \operatorname{clip}(B_t - o_b, 0, b)$ with no change to `(pl15, alpha=3.0, gamma=18.0)`.

---

## 2. Summary of Stage II Validation Evidence (`101` GPU tasks)

1. **Stage II-A (`6` tasks, `8.60 CU`):** Proved Prior Support Trap (`pl05`) and midrank `<eos>` inversion on LLaDA CovQA, confirmed `rac_full_pl15` beat matched `PL20` (+32.2% to +83.9% `vis_tail` across all 8 panels at ~1.8 ms/step), falsified A2 static/local proxy routing, and revealed `first_boundary_step_mean = 1.00-1.10` under `Det`.
2. **Stage II-B1 (`42` tasks, `13.54 CU`):** All tested RAC arms passed `Short32 >= 0.85` (`Dream M3 = 0.917`, `LLaDA M3 = 0.984`). On Dream CovQA, `M3 RAC(3,18)` reached `100 Hits, 33 Groups, Recall=0.0946, Acc=0.625` (exceeding `Det` & `b1c_pl15`). On LLaDA CovQA (`97.56% <eos>`), `KL <= 0.0022` exposed RNG bijection variance between `multinomial(2)` and `_sample_from_probs(pair)`.
3. **Stage II-B2 (`11` tasks, `8.36 CU`):** Verified RNG coupling (`llada/pair_pl15 == llada/a2_rac_r06` on CovQA) and demonstrated RAC mechanism strength on open-ended `InfChat` (`L=128, T=64`): `M3` improved `LLaDA SVP` over matched `pair_pl15` (`0.1315 -> 0.1679`, `p=0.0057`) and boosted `Clean` on both Dream (`0.838 -> 0.875`) and LLaDA (`0.869 -> 0.938`).
4. **Stage II-C Multi-Seed Replication (`30` tasks, `16.63 CU`, fresh seeds `101, 202` + selection seed `42`):**
   - **InfChat vs `Det` (`101, 202`):** Dream `SVP 0.0976 -> 0.1454` (`+0.0477`, `p_holm=0.0036`, `ΔClean=+0.0938`); LLaDA `SVP 0.1232 -> 0.1641` (`+0.0408`, `p_holm=0.0282`, `ΔClean=+0.0688`).
   - **InfChat vs matched `pair_PL15` (`101, 202` / 3-seed `42,101,202`):** Dream `ΔClean=+0.0625 [+0.0063,+0.1281]` (`ΔSVP=+0.0122` fresh, `+0.0108` 3-seed); LLaDA `ΔClean=+0.0406 [+0.0063,+0.0750]` (`ΔSVP=+0.0146` fresh; **`+0.0219, p_holm=0.0268` on 3-seed**). Cuts Dream `Pos0 EOS` by ~50% (`3/3` seeds) and LLaDA `OcclTok` from `23-62` to `0-1`.
   - **CovQA Multi-Seed (`K=8`):** Dream `M3 vs Det` `+0.0169 Recall (p=0.015)`, `+0.0313 Acc` (3-seed); LLaDA `M3` on fresh seeds `(101, 202)` beat BOTH `Det` (`22.0 -> 28.5` Groups, `ΔAcc=-0.0156 >= -0.03`) and `pair_PL15` (`25.0 -> 28.5` Groups, `+0.0064 Recall, p=0.031`), preserving single-seed `seed 42` (`21` Groups) transparently.
   - **`Short32 M3`:** Dream `0.917, 0.958, 0.932` (`all-3 = 0.936`); LLaDA `0.984, 0.953, 0.958` (`all-3 = 0.965`).
   - **Live `U_add` Ablation (`InfChat s101`):** `M3 Joint` and `M3 U_add` match closely at `K=8` (`|ΔSVP| <= 0.0006`, identical `Clean` `0.881` Dream / `0.931` LLaDA).
5. **Stage II-D External Baselines & Block Transfer (`12` tasks, `10.02 CU`, `seed 101`):**
   - **External Comparators (`seed 101`):** `EGI` reaches high `InfChat SVP` (`0.1803` Dream, `0.1730` LLaDA) but collapses `CovQA` Accuracy (`0.544` Dream vs `M3 0.606`; `0.456` LLaDA vs `M3 0.625`, `M3` `+16.9 pp [+4.4, +30.0]`); `TLC (T_pos=1.0)` loses `-3.75 pp` `InfChat Clean` and `-5.0 pp [+1.2, +8.7]` `CovQA Acc` vs `M3` on LLaDA; Stage I `DAEDAL` uses `79.3/81.7` NFEs on InfChat with lower `SVP` (`0.0742` Dream, `0.0904` LLaDA). `M3` uniquely preserves fixed NFE, top-tier `InfChat` `Clean`/`SVP`, and factual `CovQA` accuracy.
   - **Zero-Tuning Block Transfer (`InfChat`, `block_length=32`, `s101`):** `SDAR-8B-Chat-b32` gains `+0.0563 [+0.0063,+0.1187]` `Clean` (`0.912 -> 0.969`), `+0.0893 P(both)`, and `+0.0182 SVP` (`0.1503 -> 0.1684`); `LLaDA2.0-mini` preserves near-ceiling cleanliness (`0.994 -> 0.981`) and `SVP` (`0.1592 -> 0.1576`, `p=0.8266`).

---

## 3. Pre-Registration Amendment for Sealed Phase C

1. **Primary Endpoint (`infinity_chat100 test_unseen`, `50q`, `K=8`, `L=128`, `T=64`, multi-seed `Dream`, `LLaDA` + zero-tuning `SDAR`, `LLaDA2.0-mini`):**
   - Test `M3 RAC(3,18)` vs `b0_det` and matched `pair_pl15` (plus `TLC 1.0`, `EGI`) on **`SVP`**, **`Clean Rate`** (`>= -0.05` guardrail, superiority expected), and **`P(both valid)`**, with paired prompt-level permutation tests and Holm correction across primary model contrasts.
2. **Secondary Endpoint (`coverageqa test_unseen`, `95q`, `K=8`, `L=64`, `T=32`):**
   - Test `Recall@8`, `Distinct Groups`, `Exact Hypergeometric Rarefaction`, and `Per-Draw Accuracy` non-inferiority (`>= -0.03` margin vs `b0_det`), alongside external `TLC 1.0` & `EGI` to confirm M3 avoids EGI/TLC's accuracy drop.
3. **Compliance Guardrail (`short_test_30`, `30q`, `K=8`, `L=64`, `T=32`):**
   - Confirm `Short-Answer Compliance >= 0.85` on Dream and LLaDA.
4. **Scope Calibration Commitments:**
   - Report `U_add` first-order equivalence to `Joint M3` at `K=8` honestly alongside Prop. 3 mathematical structure.
   - Report both `Dream` and `LLaDA` CovQA results (including LLaDA's `97.6% <eos>` ceiling) without dropping negative or flat cells.
