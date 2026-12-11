# 05. Kế hoạch Triển khai Kỹ thuật Phase B & Phase C (`V3.4.2`: Wave 0 → Wave 3)

> **Trạng thái tài liệu:** **READY FOR EXECUTION (`2026-12-11`)** | **Chú ý:** Đây là đặc tả kỹ thuật triển khai chi tiết (không chỉnh sửa mã nguồn trong đợt đồng bộ doc này; code được viết theo từng Wave từ `Wave 0` trở đi).
> **Nền tảng tham chiếu:** [00_README_AND_V341_TO_V342_DELTA.md](00_README_AND_V341_TO_V342_DELTA.md), [01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md](01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.2.md), [03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md](03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.2.md), [04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md](04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md).

---

## 1. Ràng buộc Toàn cục (*Global Engineering Constraints*)

- **Zero Leakage:** `test_unseen` (`145q` = `95 CovQA + 50 InfChat` trong [configs/split_manifest.json](../../configs/split_manifest.json)) **TUYỆT ĐỐI KHÔNG ĐƯỢC CHẠM** trong suốt `Wave 0`, `Wave 1`, và `Wave 2`. Chỉ được mở duy nhất 1 lần ở `Wave 3` sau khi đạt `Gate B`.
- **Statistical Floor:** Mọi permutation test dùng `src/metrics/stats.py` với sàn `(b + 1) / (B + 1)` (`B = 10,000`), Holm-Bonferroni tách riêng từng họ kiểm định, và Non-Inferiority margin $\delta_{\text{NI}} = -0.03$ trên Accuracy.
- **Prompt Parity:** Khóa **`--prompt-mode chat_template`** cho mọi Instruct/Chat model (`Dream`, `LLaDA`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) trên `INFINITY-CHAT100` & `short_suite`/`short_test`.
- **Entropy Units:** Toàn bộ entropy ghi bằng **bits (`log2`)**, gắn nhãn rõ `raw` vs `post_T_top_p`.
- **Budget Ceilings (trên quỹ `137.35 CU`):** `Wave 0 = 0 CU`, `Wave 1 (Gate B1) <= 7 CU`, `Wave 2 (Phase B + Card 3) <= 36 CU`, `Wave 3 (Phase C Card 4) <= 74 CU` — luôn giữ đệm dự phòng `>= 20 CU`.
- **Regression Gate:** `python3 -m pytest -q` phải pass 100% sau mỗi task code.

---

## 2. Bảng Ánh xạ Yêu cầu `V3.4.2` → Task Kỹ thuật & Chi phí

| Nguồn yêu cầu (`V3.4.2`) | Vấn đề / Mục tiêu | Task triển khai | Chi phí |
| :--- | :--- | :--- | :---: |
| Phản biện §3.5 & §3.6 | `LockIn Act@4` bị nhiễu khi `ActLen <= 4`; cần đo trực tiếp `First EOS < Pos0` | **Task 0.1** (`analyze_stage1_trajectories.py`) | `0 CU` |
| Phản biện §9 | Claim bảo toàn Accuracy cần kiểm định Non-Inferiority $\delta_{\text{NI}} = -0.03$ | **Task 0.2** (`src/metrics/stats.py`) | `0 CU` |
| Phản biện §2.3 & Phase C prep | Chạy `DeBERTa` NLI-Ideas cho Stage 1 & khóa tập `short_test_30.jsonl` | **Task 0.3** (`Local T4 / CPU`) | `0 CU` |
| `V3.4.1` tồn đọng | Thiếu `GeoPPL` trên 12 run mới `Card 1` + `Task 5A/5B` | **Task 1.1** (`~30s` A100 BF16) | `< 0.2 CU` |
| Phản biện §5.2 | Tách `T_rank` khỏi `T_sample` trong sampler (`Dream`, `LLaDA`) | **Task 1.2** (`--rank-temperature`) | `0 CU` (code) |
| Phản biện §5.1–§5.2 (`Priority 0`) | Gate B1: `2×2` `{LCR, TPP} × {Det, SN-COE}` + decoupled `T_rank=0.6, T_sample=1.0` | **Task 1.3** (`Gate B1` Colab A100) | `~5–7 CU` |
| `V3.4.1/V3.4.2` Phase B Method | Implement `SAS` (`State-Aware Stopping`) + `SN-COE` (`Scale-Normalized Order`) | **Task 2.1** (`src/ws5_samplers.py` + samplers) | `0 CU` (code) |
| Đồng bộ Session song song | Implement `ReMDM-cap` (matched-NFE) & `Self-Repulsive (SR)` (`K=8` batch) + `Method+SR` | **Task 2.2** (`src/` + tests) | `0 CU` (code) |
| `Gate B` & Sàng lọc Baseline 3 Tầng | Chạy `Card 3` (`val_unseen 40q + short_suite 24q`, `chat_template`) & chốt danh sách thăng hạng | **Task 2.3** (`Gate B2` Colab A100) | `~28–36 CU` |
| `Phase C` Confirmatory + `Option A` | Mở 1 lần `test_unseen 145q` + `short_test 30q`; chạy 2 Judges `NoveltyBench v1.1` (`12/12` gate) + Qualitative | **Task 3.1 – 3.3** | `~58–74 CU` |

---

## 3. Wave 0 — Local Fixes, Non-Inferiority & Split Prep (`0 CU`)

### Task 0.1: Length-Guarded `LockIn Act@4`, `order_rank_stability_kendall` & `EOS Before Pos0 Rate`
- **Files:**
  - Modify: [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py)
  - Test: [tests/test_stage1_trajectories.py](../../tests/test_stage1_trajectories.py)
- **Interfaces:**
  - `compute_eos_before_pos0_rate(unmask_steps: np.ndarray, gen_ids: np.ndarray, stop_token_ids: Sequence[int]) -> dict[str, float]` — trả về tỷ lệ lượt có `first_eos_step < unmask_steps[:, 0]` và mean gap `first_eos_step - pos0_step`.
  - `compute_order_rank_stability_kendall(unmask_steps: np.ndarray, gen_ids: np.ndarray, stop_token_ids: Sequence[int]) -> float` — tính Kendall's $\tau$ trung bình theo cặp trên tập vị trí chung tiền-`<eos>` (bỏ qua nếu $< 2$ vị trí chung, không bị nhiễu trần $4$ như `LockIn Act@4`).
  - Trong `analyze_run_trajectories`: gắn cờ `lockin_act4_length_confounded: bool = (act_len_mean < 8.0)` khi in `TRAJECTORY_MECHANISMS.md`.
- **Verification:** `python3 -m pytest tests/test_stage1_trajectories.py -v` + chạy `python3 scripts/analyze_stage1_trajectories.py --split val_unseen` (`0 CU`).

### Task 0.2: Pre-Registered Paired Non-Inferiority Helper
- **Files:**
  - Modify: [src/metrics/stats.py](../../src/metrics/stats.py)
  - Test: [tests/test_metrics.py](../../tests/test_metrics.py)
- **Interfaces:**
  - `paired_non_inferiority_ci(baseline: Sequence[float], candidate: Sequence[float], *, margin: float = -0.03, n_boot: int = 5000, n_perm: int = 10000, seed: int = 42) -> dict[str, Any]` — trả về `diff_mean`, `ci_low`, `ci_high`, `margin`, `non_inferior: bool (ci_low >= margin)`, và one-sided permutation p-value cho $H_0: \mu_{\text{diff}} \le \text{margin}$ với sàn `(b+1)/(B+1)`.
- **Verification:** `python3 -m pytest tests/test_metrics.py -v`.

### Task 0.3: Local `DeBERTa` NLI-Ideas Audit & Khóa `data/short_test_30.jsonl`
- **Files:**
  - Create: `data/short_test_30.jsonl` (`30` câu hỏi ngắn mới, `6` câu × `5` nhóm ràng buộc khớp cấu trúc [data/short_answer_suite.jsonl](../../data/short_answer_suite.jsonl), disjoint 100% với `short_suite`, `CoverageQA`, `InfChat`, `PopQA`).
  - Modify/Run: `scripts/audit_covqa_e6_v2.py` (chạy bổ sung `DeBERTa-v3-large` NLI-Distinct Ideas cho các run `InfChat` Stage 1 trên local T4/CPU `0 CU`).
  - Test: Thêm check disjoint ID & schema `data/short_test_30.jsonl` trong `tests/`.

---

## 4. Wave 1 — `GeoPPL` Backfill & `Gate B1` Micro-Disentanglement (`~5–7 CU` Colab A100)

### Task 1.1: Bù `GeoPPL` (`Mistral-7B-v0.3`) cho `Card 1` & `Task 5A/5B` (`< 0.2 CU`)
- **Action:** Chạy `scripts/evaluate_run.py` trên A100 BF16 (~30 giây) cho 12 run mới của `Card 1` và các run `Task 5A/5B`, xuất JSON tóm tắt và nối cột `GeoPPL` vào `MATCHED_TEMP_REPORT.md`.

### Task 1.2: Tách Nhiệt độ `T_rank` vs `T_sample` trong Sampler (`0 CU` code)
- **Files:**
  - Modify: [src/llada_sampler.py](../../src/llada_sampler.py) (`_sample_block_predictions` & `generate_llada_batch`), [src/model_loader.py](../../src/model_loader.py) (`generate_dream_batch` & `_generate_dream_custom_batch`), [scripts/run_benchmark.py](../../scripts/run_benchmark.py).
  - Test: `tests/test_phase_b_disentangle.py`
- **Interfaces:**
  - Thêm tham số tùy chọn `rank_temperature: float | None = None` (mặc định `None` giữ hành vi cũ `T_rank = T_sample` tương thích ngược 100%).
  - Khi `rank_temperature is not None`:
    - Token ứng viên `x0` vẫn sample từ `sample_probs = TopP(softmax(logits / temperature))`.
    - Điểm xếp hạng vị trí (`max_prob`, `margin`, `chosen_rank_probs`, `neg_entropy`) được tính từ `rank_probs = TopP(softmax(logits / rank_temperature))` (với `chosen_rank_probs = gather(rank_probs, x0)`).
  - CLI: `--rank-temperature` trong `scripts/run_benchmark.py` (ghi vào `run_meta.json`).

### Task 1.3: Chạy `Gate B1` Micro-Disentanglement trên `val_unseen` (`~5–7 CU`)
1. **Nhánh A — Ma trận `2×2` `LCR vs TPP` × `Det vs Order-Only (0.20)`:**
   - Chạy `TPP` (`--alg tpp`) với `Det (0.0)` và `Order-Only (0.20)` trên nền `C10 (eoser_min_gamma=0.4)` tại `T=0.6` (và `T=1.0` trên `LLaDA-Inst`) cho `Dream-Inst`, `LLaDA-Inst` (`CovQA + InfChat`, `K=8`), và `LLaDA2.0-mini` (`CovQA`, `K=8`). Đối chiếu trực tiếp với `LCR (maskgit_plus)` đã có.
2. **Nhánh B — Đối chứng Tách Nhiệt độ (`T_rank=0.6`, `T_sample=1.0`):**
   - Chạy `LLaDA-Inst` (`CovQA val_unseen`, `K=8` & `K=32`, `C10`) với `--temperature 1.0 --rank-temperature 0.6` ở cả `alg_temp = 0.0` và `alg_temp = 0.20`.
3. **Gate B1 Decision Record:** Lưu báo cáo định lượng `results/phase_b_gate_b1/GATE_B1_REPORT.md` chốt: (a) chọn nền **`TPP`** hay **`LCR`** cho `SAS + SN-COE`, và (b) xác nhận tỷ trọng đóng góp của `T_sample` vs `T_rank`.

---

## 5. Wave 2 — Triển khai `SAS + SN-COE`, Baseline 3 Tầng (`Card 3`) & `Gate B` (`~28–36 CU`)

### Task 2.1: Triển khai `SAS` & `SN-COE` (`0 CU` code)
- **Files:**
  - Modify: [src/ws5_samplers.py](../../src/ws5_samplers.py), [src/llada_sampler.py](../../src/llada_sampler.py), [src/model_loader.py](../../src/model_loader.py), [src/block_order_sampler.py](../../src/block_order_sampler.py), [scripts/run_benchmark.py](../../scripts/run_benchmark.py).
  - Test: [tests/test_ws5_samplers.py](../../tests/test_ws5_samplers.py), [tests/test_order_control.py](../../tests/test_order_control.py).
- **Interfaces:**
  - `apply_state_aware_stopping(gen_logits, x_gen, gen_mask, stop_token_ids, *, min_content_prefix: int = 1) -> torch.Tensor`:
    - Không suy giảm confidence `<eos>` theo thời gian toàn cục như `EOSER`.
    - Khi vị trí `0` còn `[MASK]` hoặc số vị trí đã commit liên tiếp từ `0` là `non-stop` chưa đạt `min_content_prefix`, chặn `<eos>` ở vùng tiền tố chưa sẵn sàng (và tùy chọn ở các ô non-ready); ngay khi đã có tiền tố nội dung tối thiểu hợp lệ, mở khóa `<eos>` 100% tự nhiên để bảo toàn `ShortComp` và tránh `Rep4`.
  - `compute_scale_normalized_order_probs(scores: torch.Tensor, eligible_mask: torch.Tensor, *, target_norm_entropy: float = 0.55, mode: str = "zscore_temp", tau: float = 1.0) -> tuple[torch.Tensor, float]`:
    - Chuẩn hóa điểm tự tin trên các ô `eligible` (non-stop đang masked): chuẩn hóa z-score / IQR theo step (hoặc giải $\tau_{\text{pos}}$ bằng bisection nhanh trên CPU/GPU để selection entropy chuẩn hóa đạt `target_norm_entropy`), đảm bảo cùng một tham số tạo mức dịch chuyển vị trí đồng đều trên cả `Dream`, `LLaDA`, `LLaDA2`, và `SDAR`.

### Task 2.2: Triển khai `ReMDM-cap` & `Self-Repulsive (SR)` (`0 CU` code)
- **Files:**
  - Modify/Create: `src/remdm_sr_samplers.py` (hoặc tích hợp gọn vào [src/ws5_samplers.py](../../src/ws5_samplers.py)), nối vào [src/llada_sampler.py](../../src/llada_sampler.py), [src/model_loader.py](../../src/model_loader.py), [scripts/run_benchmark.py](../../scripts/run_benchmark.py).
  - Test: `tests/test_remdm_sr_samplers.py`
- **Interfaces:**
  - `ReMDM-cap` (matched-NFE): triển khai lịch $\sigma_t = \min(\eta_{\text{cap}}, (1 - \alpha_s)/\alpha_t)$ cho remasking theo ngân sách bước `NFE` khớp chuẩn với `C00`/`SAS + SN-COE`.
  - `Self-Repulsive (SR)` (`arXiv:2609.39560`, Tầng 2 Non-`i.i.d.`): trong mỗi forward batch kích thước `K=8` cho cùng 1 prompt, phạt logit các token đã được các mẫu song song khác trong cùng lô commit ở các vị trí tương ứng với hệ số $\lambda_{\text{rep}}$; hỗ trợ kết hợp trực giao **`SAS + SN-COE + SR`**.

### Task 2.3: Chạy `Card 3` (`val_unseen 40q + short_suite 24q`, khóa `chat_template`) & Đánh giá `Gate B` (`~28–36 CU`)
- Chạy ablation `2×2` (`Baseline`, `SAS only`, `SN-COE only`, `SAS + SN-COE`) ở cả `T=0.6` & `T=1.0`.
- Chạy đầy đủ Baseline 3 Tầng (`origin`, `ReMDM-cap`, `EGI`, `DAEDAL` đồng nhiệt độ, `OSE`-style fixed sweep, `SR`, `SAS + SN-COE + SR`, Block Diffusion `LLaDA2` & `SDAR` dùng `chat_template`).
- Xuất báo cáo `Gate B` kiểm tra đủ 4 điều kiện ở [04_GATE_G1_...md](04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.2.md#c-tiêu-chí-vượt-cổng-b-gate-b-trên-val_unseen--short_suite-trước-khi-mở-test_unseen), khóa cứng **1 bộ siêu tham số duy nhất** và **danh sách comparator thăng hạng** trước khi mở `test_unseen`.

---

## 6. Wave 3 — Phase C (`Card 4` & `Card 5 Option A`) (`~58–74 CU` + API/CPU)

### Task 3.1: Chạy `Card 4` (`test_unseen 145q` + `short_test 30q`, 1 lần duy nhất)
- Mở duy nhất 1 lần `95 CoverageQA + 50 INFINITY-CHAT100 + 30 short_test` cho các hệ thống đã khóa tại `Gate B` (Full-Canvas + Block Diffusion + AR Twins + `SR` + `Method+SR`, `K=8` chính + lát cắt `K=32` `CovQA`), kèm `GeoPPL` (`Mistral-7B-v0.3`).

### Task 3.2: Triển khai & Chạy `Card 5 Option A` (Verifiable Multi-Judge Audit)
- **Files:**
  - Create: `scripts/audit_noveltybench_option_a.py` (kèm `tests/test_audit_option_a.py`).
- **Pipeline:**
  1. Kiểm tra `12/12` adversarial gate trên **2 Strong Judges độc lập** (1 Open-Weight 70B + 1 Frontier API) với rubric `NoveltyBench v1.1` (*Functional Equivalence* → `distinct_k`, `utility_k`).
  2. Chạy chấm 100% `test_unseen InfChat (50q)` cho các hệ thống chính; tính `Cross-Judge ARI`, `Spearman rho`, đối chứng `BGE-M3` / `E5-large-v2` / `Contriever`, và `DeBERTa-v3-large` NLI-Ideas.
  3. Tính toàn bộ bảng kiểm định `H1–H6` (CI 95%, `p_holm`, Equal-Hit Rarefaction, Non-Inferiority $\delta_{\text{NI}} = -0.03$).

### Task 3.3: Qualitative Trajectory Case Studies & Đóng gói Công khai (`0 CU`)
- Chọn tự động + kiểm tra trực tiếp `6–8` ca đối chiếu từ `test_unseen` (`CovQA` + `InfChat`) minh họa rõ: `C00/C10` commit `<eos>` hay khóa thứ tự tại bước nào vs `SAS + SN-COE` mở được valid mode nào.
- Đóng gói bộ JSONL `test_unseen` chuẩn bị phát hành công khai cùng bản thảo `§1–§8` cho hạn **`2027-01-04 23:59 AoE`**.
