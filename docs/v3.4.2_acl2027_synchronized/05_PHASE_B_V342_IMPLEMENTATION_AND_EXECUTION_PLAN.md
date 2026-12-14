# 05. Kế hoạch Triển khai Kỹ thuật Execution-Locked (`V3.4.2-Final`: Wave 0 → Wave 3)

> **Trạng thái tài liệu:** **EXECUTION-LOCKED (`2026-12-11`)** — Đã tích hợp đầy đủ 11 mục Hardening Checklist (7 P0 + 4 P1) từ đợt kiểm toán End-to-End Master Plan; **sẵn sàng bắt tay vào code Wave 0 ngay lập tức**.
> **Tài liệu đồng bộ:** [00_README_AND_V341_TO_V342_DELTA.md](00_README_AND_V341_TO_V342_DELTA.md), [01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md](01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md), [03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md](03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md), [04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md](04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md).

---

## 1. Ràng buộc Toàn cục (*Global Engineering Constraints*)

- **Zero Leakage:** `test_unseen` (`145q` = `95 CovQA + 50 InfChat` trong [configs/split_manifest.json](../../configs/split_manifest.json)) và `short_test_30.jsonl` **TUYỆT ĐỐI KHÔNG ĐƯỢC CHẠM** trong suốt `Wave 0`, `Wave 1`, và `Wave 2`. Chỉ mở 1 lần duy nhất ở `Wave 3` sau `Gate B` & Pre-Registration Lock.
- **Statistical Rigor:** Sàn permutation `(b + 1) / (B + 1)` (`B = 10,000`), Holm-Bonferroni theo họ khóa trước, **paired bootstrap Non-Inferiority** ($\delta_{\mathrm{NI}} = -0.03$) cho Phase C (`n=95`) và point-estimate (`ΔAcc >= -0.03`) cho `Gate B (n=20)`.
- **Clean Mechanism Semantics:**
  - `Strict Select-then-Sample TPP` **KHÔNG ĐƯỢC** đọc `x0` (không kết hợp `EOSER` phụ thuộc `x0` hay `stop_candidates = isin(x0, stop_ids)` trong Panel `B1-A`).
  - Toàn bộ 8 ô temperature factorial `LLaDA-Inst` dùng chung chuẩn **`pre-top-p` ranking** (`rank_probs = softmax(logits / T_rank)`).
  - `SAS-Commit` (nếu mở rộng sau `SAS-Pos0`) phải bảo toàn invariants $|S_t| = k_t$, matched-NFE, $|\mathcal{M}_{t+1}| = |\mathcal{M}_t| - k_t$, và log **fallback activation rate**.
- **Prompt Parity:** Khóa `--prompt-mode chat_template` cho mọi Instruct/Chat model trên `InfChat` & `short_suite`/`short_test`.
- **Budget Ceilings (quỹ `137.35 CU`):** `Wave 0 = 0 CU`, `Wave 1 (Gate B1) <= 8 CU`, `Wave 2 (Phase B2) <= 28 CU`, `Wave 3 (Phase C Mechanism + Method) <= 75 CU`, giữ đệm `>= 26 CU`. Đo throughput/CU thực tế ngay ở pilot `B1-A`.
- **Regression Gate:** `python3 -m pytest -q` pass 100% sau mỗi task code.

---

## 2. Wave 0 — Technical Hardening & Gate B1 Code Prep (`11–12/12`, `0 CU` local)

> **Song song Wave 0:** Khởi tạo khung `§1 Introduction` & `§2 Related Work`, kiểm tra điều kiện **Designated Service Contributor (DSC)** của các đồng tác giả.

### Task 0.1 *(P0)*: Sửa EOS Timing, Length-Stratified `H_order`, `D_t` & `N_informative` Rarefaction
- **Files:**
  - Modify: [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py), [src/metrics/trajectory.py](../../src/metrics/trajectory.py), [scripts/analyze_b0_closure.py](../../scripts/analyze_b0_closure.py).
  - Test: [tests/test_stage1_trajectories.py](../../tests/test_stage1_trajectories.py), [tests/test_b0_closure.py](../../tests/test_b0_closure.py).
- **Interfaces:**
  - `compute_eos_timing_metrics(unmask_steps, gen_ids, stop_token_ids) -> dict[str, float]`:
    - `earliest_eos_commit_step`: trung bình theo draw của $\min_{i: y_i \in \mathrm{stop}} \tau(i)$.
    - `boundary_eos_commit_step`: trung bình theo draw của $\tau(\min\{i: y_i \in \mathrm{stop}\})$ (giữ tương thích ngược với cột `First EOS Step` cũ).
    - `eos_before_pos0_rate`: tỷ lệ per-draw có `earliest_eos_commit_step < pos0_step` (báo cả bản dùng `boundary_eos`).
    - `eos_before_content_rate`: tỷ lệ per-draw có `<eos>` commit trước token nội dung đầu tiên bất kỳ.
  - `compute_length_stratified_order_metrics(unmask_steps, gen_ids, stop_token_ids, *, early_step_k: int = 4) -> dict[str, Any]`:
    - Gắn cờ `lockin_act4_length_confounded = (act_len_mean < 8.0)`.
    - Báo cáo `h_order_bits` phân tầng theo `ActLen` (`short: 2–7`, `mid: 8–23`, `long: >=24`), kèm `n_common_positions` & `n_contributing_pairs`.
    - Tính `early_window_content_diversity` $D_t = 1 - \frac{2}{K(K-1)}\sum_{a<b} J(E_t^{(a)}, E_t^{(b)})$ trên các cặp `(pos, token)` nội dung commit trong `early_step_k` bước đầu.
  - Trong `compute_prompt_matched_rarefaction_pair`: bổ sung trả về `n_common` ($m_q \ge 1$), **`n_informative`** ($m_q \ge 2$), và bảng phân phối $m_q$.
- **Verification:** `python3 -m pytest tests/test_stage1_trajectories.py tests/test_b0_closure.py -v` + chạy lại `analyze_stage1_trajectories.py --split val_unseen` (`0 CU`).

### Task 0.2 *(P0)*: Paired Bootstrap Non-Inferiority & Prompt-Level Interaction Contrast
- **Files:**
  - Modify: [src/metrics/stats.py](../../src/metrics/stats.py)
  - Test: [tests/test_metrics.py](../../tests/test_metrics.py)
- **Interfaces:**
  - `paired_non_inferiority_ci(baseline, candidate, *, margin: float = -0.03, n_boot: int = 5000, seed: int = 42) -> dict[str, Any]` — dùng **paired bootstrap CI** (không dùng shifted sign-flip permutation), trả về `diff_mean`, `ci_low`, `ci_high`, `margin`, `non_inferior_ci: bool (ci_low >= margin)`, `non_inferior_point: bool (diff_mean >= margin)`, và `paired_sd` (dùng tính power).
  - `paired_interaction_contrast(r00, r01, r10, r11, *, n_boot: int = 5000, n_perm: int = 10000, seed: int = 42) -> dict[str, Any]` — tính $I(q) = [r_{11}(q) - r_{10}(q)] - [r_{01}(q) - r_{00}(q)]$ theo từng prompt, bootstrap CI 95% và permutation p-value.
- **Verification:** `python3 -m pytest tests/test_metrics.py -v`.

### Task 0.3 *(P0 — Cốt lõi cho Gate B1)*: `pre-top-p` Rank Temp, `Strict Select-then-Sample TPP`, Candidate Acceptance Logger & Local Displacement $d_t$
- **Files:**
  - Modify: [src/llada_sampler.py](../../src/llada_sampler.py), [src/model_loader.py](../../src/model_loader.py), [src/block_order_sampler.py](../../src/block_order_sampler.py), [scripts/run_benchmark.py](../../scripts/run_benchmark.py).
  - Test: `tests/test_gate_b1_semantics.py` (unit test mới kiểm chứng chặt chẽ ngữ nghĩa).
- **Interfaces:**
  - `rank_temperature: float | None = None` và `rank_apply_top_p: bool = True` (mặc định giữ hành vi legacy; khi tách nhiệt độ ở `Gate B1`, đặt `rank_apply_top_p = False` để `rank_probs = softmax(logits / T_rank)` **không bị support mismatch**).
  - `alg = "strict_tpp"`: chọn tập vị trí $S_t$ thuần từ `max_prob = rank_probs.max(dim=-1).values` (không đọc `x0`, không gọi `select_nonstop_positions` lọc theo `x0`, không gọi `EOSER` phụ thuộc `x0`), sau đó mới sample token tại các vị trí đã chọn. Viết unit test khẳng định **thay đổi RNG token sampling KHÔNG làm thay đổi tập vị trí $S_t$** dưới `strict_tpp`!
  - `log_candidate_acceptance: bool = False`: khi bật ở `Gate B1`, tổng hợp histogram gọn theo `(step, prob_bin ∈ 10 bins, is_stop_candidate, is_eligible)` đếm `n_sampled`, `n_selected`, `n_selected_by_det` → lưu file JSON nhẹ (`0` extra forward pass) để tính $\hat{a}(B)$ đúng mẫu số.
  - `local_displacement_dt`: tại mỗi bước $t$ trên đúng cùng trạng thái $z_t$ & candidates, tính $d_t = 1 - |S_t \cap S_t^{\mathrm{det}}| / k_t$ và lưu trung bình theo bước/trajectory vào metadata.

### Task 0.4 *(P1)*: Local `DeBERTa` NLI-Ideas, `short_test_30.jsonl` & Experiment Ledger Script
- Tạo & khóa `data/short_test_30.jsonl` (`30` câu ngắn mới, `6 × 5` nhóm, disjoint 100% với `short_suite` và các tập đóng băng — kiểm chứng bằng test).
- Chạy `DeBERTa-v3-large` NLI-Ideas trên local T4/CPU (`0 CU`) cho các run Stage 1.
- Tạo bảng theo dõi `results/experiment_ledger.json` ghi thời gian chạy & CU thực tế cho từng run ngay từ pilot `B1-A`.

---

## 3. Wave 1 — `Gate B1`: Mechanistic Discovery & Early Option A Calibration (`13–15/12`, `~6–8 CU`)

> **Song song Wave 1:** (a) Khởi chạy **Early Calibration cho 2 Option A Judges** (xác nhận API/70B provider, kiểm tra annotation provenance của NoveltyBench — pairwise Accuracy/F1 vs complete partition ARI — chạy `12/12` regression gate & shuffled-order ARI); (b) Viết nháp `§3 Formalization & Protocol` + phần Phase A của `§4`.

### Task 1.1: `GeoPPL` Backfill (`< 0.2 CU`, ~30 giây A100)
- Chạy `Mistral-7B-v0.3` `GeoPPL` cho 12 run mới `Card 1` + `Task 5A/5B`, cập nhật báo cáo.

### Task 1.2: Panel `B1-A` (Clean `LCR` vs `Strict TPP`) & Panel `B1-B` (Practical Stopping) (`~4 CU`)
- **Panel `B1-A`:** Chạy `2×2` `{maskgit_plus (LCR), strict_tpp} × {alg_temp=0.0, 0.20}` **KHÔNG có `EOSER` phụ thuộc `x0`** trên `Dream-Inst` & `LLaDA-Inst` (`val_unseen CovQA`, `K=8`, `log_candidate_acceptance=True`).
- **Panel `B1-B`:** Chạy đối chứng stopping **độc lập `x0`** (`SAS-Pos0` / phân phối $p(\mathrm{EOS})$) cùng `LCR` & `Strict TPP` trên `Dream-Inst`, `LLaDA-Inst` (`CovQA + InfChat`, `K=8`) và `LLaDA2.0-mini` (`CovQA`, `K=8`).

### Task 1.3: 8-Cell Uniform `pre-top-p` Temperature Factorial trên `LLaDA-Inst` (`~2.5–3.5 CU`)
- Chạy đầy đủ **8 ô** (`T_rank ∈ {0.6, 1.0}` `pre-top-p` × `T_sample ∈ {0.6, 1.0}` `top_p=0.95` × `{Det, Plackett–Luce 0.20}`) trên `LLaDA-Inst` (`val_unseen CovQA`, `K=8`, `log_candidate_acceptance=True`), đối chiếu với legacy runs như protocol bridge.
- Mở rộng **`K=32`** cho **4 ô lát cắt chính** (`Sample × Order` tại `T_rank` cố định) để tính prompt-level interaction $I_r(q)$ kèm CI 95%.
- **Đầu ra `Gate B1` (`results/phase_b_gate_b1/GATE_B1_REPORT.md`):** Kiểm chứng `M1–M3` từ $\hat{a}(B)$ & $I_r(q)$, chốt **Discovery 3** theo đúng bằng chứng thực tế, và chọn nền `Strict TPP` vs `LCR` cho Wave 2.

---

## 4. Wave 2 — `Phase B2`: `Decoupled Commitment`, Factorial Ablation & Gate B (`16–19/12`, `~20–28 CU`)

> **Song song Wave 2:** Hoàn tất **calibrate & khóa 2 Option A Judges** (tuyệt đối trước khi mở `test_unseen`); viết `§4.3` (Gate B1) & `§5` (Decoupled Commitment).

### Task 2.1: Implement `SAS-Pos0` vs `SAS-Commit` & `SN-COE` (`0 CU` code)
- **Files:** [src/ws5_samplers.py](../../src/ws5_samplers.py), [src/llada_sampler.py](../../src/llada_sampler.py), [src/model_loader.py](../../src/model_loader.py), [src/block_order_sampler.py](../../src/block_order_sampler.py), [scripts/run_benchmark.py](../../scripts/run_benchmark.py), `tests/test_decoupled_commitment.py`.
- **`SAS` (chỉ thử `SAS-Pos0` trước, mở rộng `SAS-Commit` nếu cần; KHÔNG dùng `SAS-Logit` toàn canvas):**
  - `SAS-Pos0`: dùng `apply_pos0_stop_veto` hiện có (minimal causal control).
  - `SAS-Commit`: lọc eligibility của ứng viên `<eos>` khi prefix chưa đạt điều kiện tối thiểu, kèm luật fallback tường minh bảo toàn $|S_t| = k_t$, matched-NFE, $|\mathcal{M}_{t+1}| = |\mathcal{M}_t| - k_t$ và ghi log **`fallback_activation_rate`**.
- **`SN-COE`:** Chuẩn hóa điểm vị trí (z-score/IQR hoặc bisection chọn $\tau_t$ theo target entropy trên tập eligible), log **local displacement $d_t$** và **wall-clock runtime**.

### Task 2.2: Factorial `2×2` Ablation, P0/P1 Baselines & Block Transfer (`val_unseen 40q + short_suite 24q`, `chat_template`)
- Trên nền đã chọn ở `Gate B1`, chạy **factorial `2×2` `SAS {OFF, ON} × SN-COE {OFF, ON}`** + **leave-one-out `Strict TPP ↔ LCR`** trên `Dream-Inst` & `LLaDA-Inst` (`T=0.6` & `T=1.0`).
- Chạy P0/P1 baselines đồng chuẩn `chat_template`: `C00`, `C10 (EOSER)`, `Fixed-Scale Plackett–Luce sweep` (`0.1, 0.2, 0.5`), `EGI`, `DAEDAL` (matched-T, ghi `Mean NFE`), `origin`, và chuyển giao sang `LLaDA2.0-mini` & `SDAR-8B-Chat-b32` (cùng 1 bộ siêu tham số).
- Tính **paired accuracy SD thực tế** để xác minh power của Non-Inferiority `-0.03` trên `n=95`.

### Task 2.3: Đánh giá `Gate B` (3 Kịch bản) & Khóa Pre-Registration cho Phase C
- Xác định kịch bản (**A: Strong Method** / **B: Partial Mitigation** / **C: Method Fails → Empirical Analysis Paper**).
- Khóa cứng 1 cấu hình Method (nếu A/B), chọn **Strongest Validation Comparator** bằng quy tắc định trước, khóa **Holm families**, và khóa **2 Option A Judges** đã calibrate.

---

## 5. Wave 3 — `Phase C`: Confirmatory Mechanism & Method + Option A Audit (`20–29/12`, `~60–75 CU`)

> **Song song Wave 3:** Điền bảng/hình `§6`, Qualitative Appendix, và hoàn thiện bản thảo 8 trang (`20/12 – 04/01 AoE`).

### Task 3.1: Held-Out Confirmatory Run (`test_unseen 145q + short_test 30q`, 1 lần duy nhất)
- Chạy trọn ma trận **`C3` (Base pair)**, **`C4` (`C00` vs `C10`)**, **`C5a` (`LCR × Strict TPP × Order`)**, **`C5b` (fixed-rank `Sample × Order` trên `LLaDA`)**, **`C5c` (Block Diffusion `LLaDA2`, `SDAR`)**, và **`C6` (`Decoupled Commitment` + core ablations + Strongest Comparators + `AR Twins` + `K=32` slice)** kèm `GeoPPL` & wall-clock runtime.
- Kiểm tra **Joint Success Criterion** (`ΔRecall@8 > 0` với `p_holm < 0.05` VÀ paired bootstrap `CI_low(ΔAcc) >= -0.03`), báo cáo $N_{\mathrm{common}}$ & $N_{\mathrm{informative}}$ cho `Equal-Hit Rarefaction`.
- *Nhánh P2 tùy chọn:* Chỉ chạy `Self-Repulsive (SR)` / `ReMDM-cap` / `native block parity` sau khi xong toàn bộ mục trên và còn dư `>= 20 CU` + thời gian.

### Task 3.2: Chạy `Card 5 Option A` trên `test_unseen` & Đóng gói Công khai (`0 CU` Colab)
- Chạy `scripts/audit_noveltybench_option_a.py` bằng 2 Judges đã calibrate & khóa ở Wave 2 trên 100% `test_unseen InfChat (50q)` + 3 embedders + `DeBERTa` NLI-Ideas; xuất cross-judge ARI, disagreement cases, và Qualitative Trajectory Case Studies.
- Đóng gói 100% JSONL `test_unseen` phát hành công khai cùng bộ kiểm tra cuối trước hạn **`2027-01-04 23:59 AoE`**.
