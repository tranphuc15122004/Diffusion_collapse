# Bộ Tài liệu Nâng cấp V3.4.1 — Phase A Complete + Stage 1 & Wave 2 Hardening

> **Thư mục:** `docs/v3.4_phase_a_complete/`  
> **Ngày khóa phiên bản:** `2026-12-08` (`V3.4.1` — Reviewer-Hardened sau Gate M0 + Wave 1–2)  
> **Đích đến:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)  
> **Trạng thái hiện tại:** **Phase A (`WS-5 + E1–E8 + E6 V2`) + Stage 1 (`Card 1 + Card 2`) + Wave 2 Probes (`Gate M0 + LLaDA T=1.0 Order + Block/Open-Ended`) ĐÃ HOÀN TẤT 100% trên `val_unseen` & `short_suite`** | **`0 / 145` câu rò rỉ từ `test_unseen`** | **`90 / 90` unit tests PASS** | **Số dư Colab còn `137.35 CU`**

---

## 1. Cấu trúc Thư mục (Đọc theo thứ tự 00 → 04)

Thư mục này tập trung toàn bộ bản nâng cấp **V3.4** của bài toán, câu chuyện paper, bằng chứng thực nghiệm, hệ thống kỹ thuật (model, dataset, metric, hạ tầng) và lộ trình Phase B/C tại một nơi duy nhất để bạn dễ đọc, đối chiếu và kiểm chứng từng con số:

| Tài liệu | Nội dung chính | Dùng để kiểm chứng gì? |
| :--- | :--- | :--- |
| **[00_README_AND_V33_TO_V34_DELTA.md](00_README_AND_V33_TO_V34_DELTA.md)** *(tài liệu này)* | Tổng quan thư mục, bảng thay đổi trực diện `V3.3 → V3.4`, và bảng kiểm chứng nguồn dữ liệu. | Nhìn nhanh toàn bộ thay đổi của câu chuyện và trạng thái hệ thống. |
| **[01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.md](01_PROBLEM_SCOPE_AND_PAPER_STORY_V3.4.md)** | Phát biểu bài toán, câu chuyện cơ chế **3 tầng**, bản đồ Claim `C0–C6`, và ranh giới khẳng định (*Claim Boundaries*). | Chốt khung lập luận `§1–§3` của paper trước khi thiết kế/chạy Phase B Method. |
| **[02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.md](02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.md)** | Toàn bộ bảng số đã xác minh từ Phase A + Card 1 + Card 2 + 20 quỹ đạo chẩn đoán, kèm **7 Insight cốt lõi (`I1–I7`)**. | Kiểm tra mọi con số, CI 95%, `p_raw`/`p_holm`, rarefaction và chỉ số quỹ đạo. |
| **[03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.md](03_EXPERIMENTAL_SYSTEM_MODELS_DATASETS_METRICS_V3.4.md)** | Đặc tả đầy đủ mọi phạm vi liên quan: **10 checkpoint (Full-Canvas + Block Diffusion + AR)**, **Dataset & Split Governance**, **Hệ thống Metric 4 tầng**, và **Hạ tầng Code/Colab**. | Kiểm tra tính nhất quán giữa paper, `configs/r6_protocol.yaml`, `src/` và `scripts/`. |
| **[04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.md](04_GATE_G1_VERDICT_AND_PHASE_BC_ROADMAP_V3.4.md)** | Phán quyết chính thức **Cổng G1**, thiết kế nâng cấp **Phase B Method (V3.4)** rút từ Stage 1, và kế hoạch **Phase C (`test_unseen 145q` + Human Audit)**. | Chốt quyết định tiếp theo (có chạy micro-check `t050` hay sang ngay Phase B/C). |

---

## 2. Bảng Thay đổi Trực diện `V3.3 → V3.4` (Câu chuyện thay đổi như thế nào?)

| Trục phân tích | Phiên bản cũ (`V3.3`) | Phiên bản nâng cấp (`V3.4` sau Stage 1) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Đối chứng nhiệt độ AR vs dLLM** | dLLM chạy ở `T = 0.6`, AR chạy ở `T = 1.0` — bị hở phản biện lệch nhiệt độ. | **Đã khóa kín cả `T = 0.6` lẫn `T = 1.0` cho cả `Base` và `Instruct`.** Khoảng cách Base dLLM vs AR giữ nguyên ~2× ở cả hai nhiệt độ (`17 vs 43` và `23 vs 50` Dream/Qwen; `21 vs 44` và `27 vs 56` LLaDA/Llama). | **Củng cố mạnh** |
| **So sánh `Qwen-Inst` vs `Dream-Inst`** | Mặc định AR Instruct luôn rộng hơn dLLM Instruct trên `CovQA`. | **Phân hóa rõ theo nhiệt độ:** Ở `T = 0.6`, `Qwen-Inst` cũng bị RLHF nén mạnh nên hòa `Dream C10` (`22 vs 22`). Khi tăng lên `T = 1.0`, AR bật mạnh (`22 → 32`, `K=32: 26 → 49`), còn `Dream C10` bị khóa cứng (`22 → 22`, `K=32: 31`). | **Hiệu chỉnh & Phát hiện mới** |
| **Vai trò của `EOSER (C10)`** | Coi `C10` là mốc an toàn trung tính (chỉ bị `Rep4` cao trên Dream). | **`EOSER` là đánh đổi 2 chiều có định lượng:** Giữ `0/160` rỗng và cải thiện nhẹ `InfChat SymValidPair` ở `T=0.6`, nhưng **kéo `Pos0 Step` từ cuối lên sớm trên cả 20 câu** (`LLaDA 21.48→10.03`, `Dream 15.41→10.73`), làm tăng `Rep4%` có ý nghĩa thống kê ở cả 4 cặp `C10−C00` (`p_raw=0.0025–0.0365`), làm tụt `Cov Groups` so với `C00`, và khóa cứng `Dream` trước tăng nhiệt độ (`22→22`). | **Xác nhận định lượng (`C10−C00`)** |
| **Giả thuyết thuần thứ tự (`Order-Only`) & Gate M0** | Suy đoán từ `const05` (`28→45`) rằng chỉ cần nhiễu thứ tự non-stop là phá được trần `LLaDA-Inst`; bản `V3.4` từng gán `0.09 bits` cho "Step-1 Entropy Collapse". | **Gate M0 (`Outcome M0-B`) bác bỏ "Step-1 Entropy Collapse" như nhiễu đo lường:** Tại `Pos0` không bị `<eos>` pha loãng, `LLaDA-Inst` KHÔNG sụp entropy (`Raw Pos0 = 4.16` vs `Base 4.06`; `T=0.6 Pos0 = 1.46` vs `Base 1.81` / `Dream-Inst 1.19`). Con số `0.09` cũ đến từ **`Frac EOS Argmax = 0.941`** (94.1% canvas đoán `<eos>` ngay Step 1). Khi mở `T=1.0` + `Order-Only` (`Task 5A`), `LLaDA-Inst` bật lên **`K=32: 37→48`** (`ΔFirst EOS = -0.44`), chứng minh tương tác **`T × Order`** không cần giả thuyết sụp đổ bước 1. | **Đính chính cơ chế quan trọng (Gate M0-B)** |
| **Phạm vi kiến trúc & Tác vụ mở (`InfChat + short`)** | Chỉ có 2 full-canvas dLLM (`Dream-7B`, `LLaDA-8B`) trên `CovQA`. | **Mở rộng sang 2 Block Diffusion (`b=32`) trên CẢ `CovQA` lẫn `INFINITY-CHAT100 + short_suite` (`Task 5B`):** `LLaDA2.0-mini` bị khóa cứng trên `CovQA` (`17→17` @`K=8..32`), nhiễu thứ tự mở khóa **`17→24` (`K=32`, Acc `0.781→0.812`)** và tăng mạnh **`InfChat SymValidPair 0.132→0.175` (`p_raw=0.0176`)** kèm `ShortComp 0.901→0.917`; `Dream` cũng tăng `SymValidPair 0.113→0.166` (`p_raw=0.0590`). | **Mở rộng toàn diện cả 3 tác vụ** |
| **Hệ thống Metric chẩn đoán quỹ đạo** | Chủ yếu `EBLR`, `H_order`, `rho_LTR`. | Bổ sung bộ chỉ số cơ chế trong `scripts/analyze_stage1_trajectories.py`: **`LockIn Act@4`**, **`LockIn All@4`**, **`First EOS Step`**, **`ActLen`**, **`Pos0 EOS`**, **`Branch DiffGrp / SameGrp`**, và **`Step1 H_mask`** (kèm minh bạch chuẩn `raw` vs `post-T/top_p`). | **Nâng cấp hệ thống đo** |
| **Kiểm định thống kê & An toàn mã nguồn** | Permutation p-value thô có thể ra `0.0`; `Dream-Base T=1.0` có thể crash `NoneType` khi decode token đệm. | Chuẩn hóa Monte Carlo floor `(b+1)/(B+1)` trong `src/metrics/stats.py`; thêm `safe_decode_ids` chống crash vocab đệm; nâng tổng test lên **`90/90` passing**. | **Nâng cấp kỹ thuật** |

---

## 3. Bảng Kiểm chứng Nguồn Dữ liệu Gốc (Single-Source-of-Truth Traceability)

Mọi con số trong thư mục `docs/v3.4_phase_a_complete/` đều được trích trực tiếp từ các tệp kết quả và cấu hình dưới đây (không suy diễn):

| Nguồn | Đường dẫn tuyệt đối trong repo | Phạm vi xác minh |
| :--- | :--- | :--- |
| **Split Governance** | [configs/split_manifest.json](../../configs/split_manifest.json) | `445` câu đóng băng (`145 CovQA`, `100 InfChat`, `200 PopQA`), `val_unseen = 40q`, `test_unseen = 145q` (`0` rò rỉ). |
| **Protocol chuẩn** | [configs/r6_protocol.yaml](../../configs/r6_protocol.yaml) | ID 10 checkpoint + evaluator, `mask_token_id`, `stop_token_ids`, ngân sách giải mã. |
| **Card 1 Report** | [results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md](../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md) & [matched_temp_report.json](../../results/phase_b_matched_temp/matched_temp_report.json) | `20` run `val_unseen (K=8)`, `6` run `K=32`, `8` run `short_suite`, `14` paired contrasts. |
| **Card 2 Report** | [results/phase_b_order_control/val_unseen/order_control_report.json](../../results/phase_b_order_control/val_unseen/order_control_report.json) | `4` model (`dream`, `llada`, `sdar`, `llada2`), `K = 8, 16, 24, 32`, `frac_changed`, `first_eos_step_shift`, equal-hit rarefaction. |
| **Trajectory Mechanisms & Gate M0** | [TRAJECTORY_MECHANISMS.md](../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md) & [STEP1_ENTROPY_PROBE.md](../../results/phase_b_stage1_diagnostics/STEP1_ENTROPY_PROBE.md) | `20` run quỹ đạo (`LockIn`, `Pos0 Step`, `Dream EOS-shift` stratification) + Gate M0 unified bits probe (`6` dLLMs). |
| **Wave 2 Probes (`5A + 5B`)** | [order_control.llada_report.json](../../results/phase_b_order_control_t10/val_unseen/order_control.llada_report.json) & [BLOCK_OPEN_VAL_REPORT.md](../../results/phase_b_block_open_val/BLOCK_OPEN_VAL_REPORT.md) | `LLaDA T=1.0 × Order-Only` (`2×2`) + `4` model trên `INFINITY-CHAT100 + short_suite`. |
| **Stage 1 Timing Logs** | [results/phase_b_stage1_logs/](../../results/phase_b_stage1_logs/) (`5` file JSON) | Toàn bộ `25` tác vụ Stage 1 trên A100 đều kết thúc `returncode = 0`. |
| **Phase A Closure (V3.3)** | [docs/current/PHASE_A_FINAL_REPORT.md](../current/PHASE_A_FINAL_REPORT.md) & [results/phase_b0/PHASE_A_S4_TABLES.md](../../results/phase_b0/PHASE_A_S4_TABLES.md) | `E1–E8`, `E6 V2`, `WS-3` causal `<eos>` interventions (`30` prompts, `40/40` incidence). |
| **Kế hoạch bổ sung gốc** | [docs/current/PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](../current/PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md) | Ma trận Gate G1 và thiết kế Card 1–5. |
