# 04 — Preregistration Amendment, Coauthor Checklist, Rebuttal Playbook & Readiness Gate

> Tài liệu vận hành bảo vệ tính liêm chính khoa học trước, trong và sau hạn nộp **ARR `2027-01-04 23:59 AoE`**.

---

## 1. Research Lock Amendment `v2.1` (Khóa Trước Khi Mở Hold-out Mới)

*Điền SHA-256 thực tế, ký xác nhận cả 2 tác giả **trước** khi chạy `B2a`, `B2b`, `B2c`, `E-NAT`, hoặc `E-F80`.*

```markdown
# Research Lock Amendment v2.1 (Supersedes v2.0-draft scope; preserves v1.0 & PREREG_FIRST SHA-256s)
Date: 2026-12-28 (or signing date before holdout execution)
Sign-off: Author 1 [__] · Author 2 [__]

1. Immutable Anchors (DO NOT EDIT):
   - PREREG_FIRST.md & openfirst.py SHA-256: df6fdbbe1c7f4dae138ecdfdb96747db9e312d9462985116eb6540df40ef4c76
   - newq2.jsonl SHA-256:                    94e1224d529898cd5bba8975480a17549ff5dd1334ff4b84a7d41a94abdfc74b
   - short_test_30.jsonl SHA-256:            97d571021ca8d68833f9cf41a6977d6f53d8ae4b93e0a957182d5ff5ec4eee7b
   - short_answer_suite.jsonl SHA-256:       37855fbc5a9d46908ed8859b89779260ac33bcb780dcc4712092cd4fcc07861d

2. Frozen Additions (record SHA-256 BEFORE first generation):
   - canonical_coverageqa_scorer (match_coverageqa_group_canonical + 100% round-trip test): [SHA256]
   - natural_prefix_N90.jsonl (or N120 / fallback N60; 0 "starts with", unified TAIL regex): [SHA256]
   - newq2rest63_manifest.json (sorted by sha256(id)[120:], flagging 9 overlap IDs):         [SHA256]
   - F80_fresh_blind.jsonl (if Plan A, authored independently without model peeking):        [SHA256]

3. Locked Primary Hypotheses & Rules:
   - H1 (First-Token Sufficiency): ListSample (OpenFirst-Fast) retains >=95% of OpenFirst-Full Acc & #Ans on closed-QA.
   - H2 (Natural Branch-Point): C_2 - C_1 DiD on Natural-Prefix (b=1 vs b>=2) is strictly negative (paired bootstrap, 95% CI < 0).
   - H3 (Two-Regime InfChat): Eq. (5) and OpenFirst contributions reported separately via 2x2+1 factorial (no attribution conflation).
   - H4 (Holdout Discipline): newq2rest63/62/54, short_test_30, and F80 evaluated ONCE; hyperparams (T=4, beta=2.5, shown=16) frozen.
   - T6 Threshold: mean Rep4 < 0.02 (per PREREG_FIRST.md:71); upper 95% CI reported descriptively.
   - Statistical Family: M3 retained for T4/T7; LFstart2 inside 10-comparator Holm family; ΔU_{>=2} reported with eligible fraction.
```

---

## 2. Checklist 12 Mục Cần Xin Coauthor Ngay (P0 — D1 `28/12`)

> *Theo kiểm toán `Astra §8.3`, snapshot repo hiện tại chưa đủ các tệp sau để đóng hoàn toàn numerical audit.*

**Dữ liệu gốc P0:**
- `merged/` (`cells_slim.jsonl.gz`, `sims.json`, `bang_gop.json`)
- `newopen.jsonl`

**12 mục provenance & trace bắt buộc:**
1. Full cells hoặc trace artifacts cho mọi thí nghiệm timing cũ (`tables/cost.tex`).
2. Raw `checked-EGI` và `opendet` kết quả A100.
3. Mã nguồn tạo `when28..31` (kiểm tra khớp `2×2` replay).
4. Mã nguồn `tools/position_numbers.py`.
5. Artifact tương ứng `tools/list_only.json`.
6. Per-question rows cho cả `SRD` legacy (`67.37%`) lẫn `SRD` B200 rerun (`65.26%`).
7. Candidate lists (`options`) ở **full float precision** (nếu còn giữ trước khi `run_first.py:72` làm tròn).
8. Original prompt IDs và model revisions (HF commit SHAs) đã chạy trên A30/B200/A100.
9. A30 / B200 / A100 run manifest (CUDA/PyTorch/transformers/precision).
10. Original human/LLM judge rubric & anonymized ratings cũ (nếu có).
11. Log xác nhận **`41` prompt `newopen`** đã từng chạy model/arm/seed nào (còn `19` untouched hay không).
12. Manifest xác định chính xác provenance của mỗi duplicated cell key khi merge A30 + B200 (`b200_merge.py`).

*Lệnh chạy ngay khi nhận `merged/` (sau khi sửa **B-1, B-2, B-7**):*
```bash
export MERGED_DIR="/path/to/merged"
export OUT_DIR="/path/to/supplement_out"
python3 -m experiments.reach_dev.pool.supplement_3090.audit_group_a merged_audit --merged "$MERGED_DIR" --out "$OUT_DIR"
python3 -m experiments.reach_dev.pool.supplement_3090.blind_judge_prep prepare --merged "$MERGED_DIR" --out "$OUT_DIR/blind_eval" --seed 42 --n-human 50
python3 -m experiments.reach_dev.pool.supplement_3090.report_supplement "$OUT_DIR" --merged "$MERGED_DIR"
```

---

## 3. Rebuttal Playbook — 10 Câu Hỏi Sát Thủ ACL 2027 (English Templates + Pivot)

> *Điền số liệu thực tế `[VAL]` sau khi đóng `E-SCORE` & `E-NAT` — tuyệt đối không điền trước hoặc bịa số.*

### Q1. *"Why use diffusion at all if sampling the verified list already reproduces your results?"*
- **Template:** *"We treat this finding as a central empirical result rather than a flaw: in short closed-QA, our end-to-end `ListSample` (`OpenFirst-Fast`) experiment (Table [X]) recovers `[VAL]%` of `OpenFirst-Full` accuracy and `[VAL]` of its `#Ans` while reducing B200 wall-clock latency to `[VAL]s`. This directly establishes **First-Token Sufficiency** for short-answer tasks. Crucially, the two-regime evaluation shows why full dLLM decoding remains essential on open-ended prompts (`Infinity-Chat`), where continuation order (`Eq. 5`) and bidirectional completion jointly govern SVP and prose quality (Table [Y])."*
- **Pivot nếu `ListSample` thắng hẳn cả open-ended:** Rút gọn đóng góp thành *fast verification-guided first-token decoding & homogenization diagnostic*.

### Q2. *"Your branch-point result is an artifact of explicitly requesting a shared prefix."*
- **Template:** *"We agree that our original diagnostic table (`Table [17]`, now in Appendix) contained explicit `'starts with...'` prompts and mismatched trailing instructions. To isolate natural branching, we constructed a frozen, balanced **Natural-Prefix** benchmark (`N=[90/120]`, zero explicit prefix cues, unified instruction suffix, length-matched across `b=1` and `b>=2`). On this clean diagnostic, the DiD contrast `C_2 - C_1` is `[VAL] [CI_lo, CI_hi]` (Figure 2, Table [B]), confirmed by the `2x2` Step 31/32 causal replay (Table [C])."*
- **Pivot nếu `C_2 - C_1 ≈ 0`:** *"We explicitly retract the claim of universal natural first-token collapse and scope the effect to explicit-prefix / early-commitment regimes."*

### Q3. *"You repeatedly used CoverageQA and Infinity-Chat during development. How can this be considered a held-out evaluation?"*
- **Template:** *"We now disclose full adaptive-reuse provenance in Section 1 and Section 6 (Table [X]), and validate all frozen hyperparameters (`T=4, beta=2.5, shown=16`) on three single-use hold-outs evaluated after Research Lock Amendment v2.1: `newq2rest63` (`63` primary, `62` dropping `newr_023`, and `54` exploratory dropping all 9 overlapping IDs), sealed `short_test_30`, and the independently authored external set `F80` (0 overlap with all dev sets). Canonical alias adjudication (`106/3,150` legacy bugs fixed) is reported side-by-side with legacy scores."*
- **Pivot nếu `newopen` thiếu log 41 prompt:** *"We report `newopen` separated into 19 verified-untouched prompts and 41 prior-touched prompts."*

### Q4. *"On LLaDA, your R@8 comparison with EGI has adjusted `p = 0.71`. What exactly improves?"*
- **Template:** *"We make no claim of significant all-question macro `R@8` gains over `EGI` on `LLaDA` (`p_Holm = [VAL]`). Instead, we disaggregate coverage using the exact estimands: multi-answer `R_macro,2@8` and `R_micro,2@8` on the `|Q_2|=[88]` multi-answer questions, unique valid answers `#Ans` (`[VAL]`), conditional matched-hit diversity `ΔU_{>=2}` (`[VAL]`, eligible fraction `[VAL]`), and accuracy (`[VAL]`). On `LLaDA`, the primary advantage lies in `[accuracy / matched compute Pareto / open-ended SVP]`, not all-question `R@8`."*

### Q5. *"Dream achieves only 84.6% compliance. Does your method harm instruction following?"*
- **Template:** *"We report `Dream`'s `[VAL]%` short-request compliance directly in the main text (Section 5.2 / Limitations) and specify the exact denominator (sealed `short_test_30` + short suite, where `short_num_04` is an arithmetic check). We also quantify the failure breakdown (length vs format vs refusal) and show how `len < 12` routing trades off short-request adherence against open-ended non-truncation."*

### Q6. *"Would the same opening rule work just as well on an autoregressive model?"*
- **Template:** *"We test this directly with `AR+OpenFirst` on `Qwen2.5-7B-Instruct` and `Llama-3.1-8B-Instruct` (KV-cache enabled timing separated from uncached; Table [12]). On AR, first-token list-and-verify yields `[VAL]` `#Ans` and `[VAL]%` Acc at `[VAL]s`, demonstrating `[shared principle / dLLM bidirectional completion advantage for Finish() and symmetric LIST verification]`."*

### Q7. *"How is this different from Prism, Che, Wu, Yeom, and existing reveal-policy work?"*
- **Template:** *"We add direct comparisons and conceptual framing against `Yeom et al. (2608.05687)`, `Xu & Bouyarmane (2612.37904)`, `DiSE (2603.02760)`, `Ahmadi et al. (2610.25932)`, `Frković et al. (2606.12232)`, `Prism (2602.01842)`, and `Che et al. (2610.24795)` (Section 6), plus a local compute-matched `Prism-style` adaptation in Table [11]. Unlike training-based, lineage-coupled SMC, or general confidence-remasking methods, our contribution combines: (i) the causal diagnosis of decoding-induced homogenization via natural branching and `Step 31/32` replay, (ii) the closed-form KL-projected `Eq. (5)` and `∂D_K/∂β` trade-off law, and (iii) the training-free two-regime `OpenFirst / OpenFirst-Fast` decoder."*

### Q8. *"Does self-verification reinforce popularity bias and suppress rare but correct answers?"*
- **Template:** *"We measure answer retention stratified by the base model's own prior rank (`p(v)` ranks 1–3 vs 4–16; Table [E]) and report `∂D_K/∂β` (`Eq. [X]`), explicitly noting that verification upweights precision and can reduce expected `D_K` once frequent answers saturate (`beta=0` yields `[2.78]` expected coverage at `[54.5]%` Acc vs `beta=2.5` at `[2.37]` and `[83.3]%`). We therefore frame `beta=2.5` as an accuracy-constrained trade-off, not a coverage maximizer, and include a human audit of verifier false negatives."*

### Q9. *"Your approach uses 67 extra sequence evaluations. What happens when a user requests just one answer?"*
- **Template:** *"When `K=1`, running the full table is amortized poorly; we report `K=1` (`ListArgmax`), `K=8`, and `K=16` separately under identical `native_batch8` B200 timing (Table [11], Figure 6). For `K=1` closed-QA, `[ListArgmax / standard EGI/Det]` is preferable on latency-per-answer, whereas `OpenFirst-Fast` (`K=8/16`) amortizes `R=67` table evaluations across multiple diverse answers where total FLOPs remain `[VAL]×` that of `EGI-16`."*

### Q10. *"Your Infinity-Chat gains might come entirely from Eq. (5) and fewer broken generations."*
- **Template:** *"Our `2x2+1` factorial on `Infinity-Chat` (Table [7]) explicitly separates `EGI`, `EGI+Eq.(5)`, `Prefix T=0.6+Eq.(5)`, `OpenFirst (verify OFF)`, and `OpenFirst (verify ON)`. `[VAL]%` of the SVP gain arises from `Eq. (5)` preventing premature `<eos>` truncation, while `[VAL]%` arises from opening diversification/verification — verified further by blind multi-judge and 2-annotator human pairwise preference (`kappa=[VAL]`)."*

---

## 4. Final Submission Readiness Gate Checklist (Nhị Phân PASS/FAIL — `2027-01-04 AoE`)

### A. Scientific Integrity & Forensic Closure
- [ ] **Canonical `CoverageQA` scorer** vượt 100% unit test round-trip (`0/3,150` alias fail); bảng Legacy vs Canonical có trong Appendix.
- [ ] **`-0.31 [-0.98, 1.34]`** đã được recompute từ raw `merged/` (không đoán sửa tay).
- [ ] **`SRD` cohort** (`67.37` vs `65.26`) đã đối chiếu & Table 1 dùng duy nhất 1 pipeline đồng nhất.
- [ ] **`Dream Base 94/95`** ghi rõ `(n=94 eligible; 1 decided)`.
- [ ] **`newq2rest63`** sort đúng `sha256(id)[120:]` và báo đủ `63 / 62 / 54`.
- [ ] **`newopen`** rõ provenance `19 untouched / 41 prior-touched` (hoặc loại khỏi nhãn hold-out sạch nếu thiếu log).
- [ ] Mọi tuyên bố chưa được raw output xác nhận đã bị gỡ hoặc đánh dấu `exploratory`.

### B. Statistical Rigor
- [ ] Mọi so sánh cặp dùng seed-matched (0 silent Cartesian fallback sau fix **B-5**).
- [ ] **`M3`** giữ đúng cho `T4/T7`; **`LFstart2`** nằm trong 10-comparator Holm; **`T6`** xét `mean Rep4 < 0.02` (+ upper CI mô tả).
- [ ] `R_macro,2@8`, `R_micro,2@8`, `ΔU_{≥2}` (+ eligible fraction), và `Ĉ` đã recompute sau **E-SCORE**; có cảnh báo Simpson.
- [ ] Human eval có `≥2` annotators độc lập + Cohen's $\kappa$ (ID đã randomized sau fix **B-7**).

### C. Algorithm & Reproducibility
- [ ] **`Eq. (5)`** dạng đóng khớp `rcd_sampler.py` & `policy.py` (`floor_mode='squared'`, không stop guard sai).
- [ ] **`Algorithm 1`** khớp `openfirst.py` (`V:16→8`, cached `z` vs new `L'=2N`, `2N-1`, `len<12`, `BaseTable \n`, `OpenFirst-Fast`).
- [ ] **3 verification prompts nguyên văn** nằm trong thân bài / rõ vị trí tham chiếu.
- [ ] Anonymous Artifact tarball vượt grep ẩn danh, stripped UID/git/paths, và chạy smoke-test tái lập thành công trong thư mục sạch.

### D. Main Evidence & Manuscript (8 Trang)
- [ ] `Natural-Prefix` (`N90`/`N120` hoặc fallback `N60`) đã chạy xong (0 `"starts with"`, unified `TAIL`) & cập nhật `Fig. 2` / Trang 3.
- [ ] `ListSample` E2E (`OpenFirst-Fast`) + `K=1/8/16` + Fair B200 Pareto (`3` chunk modes + `EGI-16` + `Prism-style`) đã hoàn tất.
- [ ] `Infinity-Chat Eq.(5)` factorial & `AR+OpenFirst` (`cached`) đã có số.
- [ ] Đúng **8 trang thân chính** trước `Limitations`; compile **`0` lỗi LaTeX**, **`0` undefined ref/cite**.
- [ ] `Fig. 1–6` font in ≥7.5 pt, Okabe-Ito, đã kiểm tra PyMuPDF montage 180 DPI (`0` đè chữ).
- [ ] `refs.bib` nâng cấp đủ 9 venues, sửa `Jeon et al. Sec 6.2`, thêm 5 bài thiếu, giữ `3` entry `2027` dạng `To appear`, `wu2026coverage` đúng workshop.

### E. Anonymity & ARR Administrative Gate
- [ ] `0` xuất hiện trong PDF/source/figs của: `gop`, `partner`, `anhha`, `tdphuc`, `phuctd8`, `v3.4.3`, `6b289bc01bdca6126f524560`, paths nội bộ.
- [ ] Author list, OpenReview profiles, ORCID, conflict-of-interest, và Responsible NLP checklist hoàn tất **trước `2027-01-04 18:00 AoE`** (để dư 6h đệm trước hard close **`23:59 AoE` / `2027-01-05 11:59 UTC`**).
- [ ] Ghi lịch nhắc **`ACL 2027 commitment deadline: 2027-03-15 AoE`**.
