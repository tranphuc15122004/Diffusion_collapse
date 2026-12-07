# Kế hoạch Thực nghiệm Bổ sung — Đóng 4 Khoảng trống Phạm vi (Stage 1 → Stage 2)

> **Ngày khóa bản v1.1:** `2026-12-07` *(Cập nhật trước chạy full A100: bổ sung 2 run `dLLM-Base T=1.0`, vá sàn `p-value (b+1)/(B+1)` trong `src/metrics/stats.py`, thêm phân tích cơ chế quỹ đạo 0-CU `analyze_stage1_trajectories.py`, thêm nhánh dự phòng `--order-temp 0.50` cho Cổng G1, và khóa phạm vi Card 5 gọn về 4 cấu hình cốt lõi)*
> **Vai trò tài liệu:** **Nguồn chuẩn duy nhất (Single Source of Truth)** cho toàn bộ thực nghiệm bổ sung sau Phase A (`V3.3 FINAL`), thống nhất không mâu thuẫn giữa [PROBLEM_SCOPE_V3.3_FINAL.md](PROBLEM_SCOPE_V3.3_FINAL.md), [PAPER_EXPERIMENT_SCOPE.md](PAPER_EXPERIMENT_SCOPE.md), [PHASE_B_ORDER_CONTROL_RUNBOOK.md](PHASE_B_ORDER_CONTROL_RUNBOOK.md), [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md) và mã thực thi trong `scripts/`.  
> **Hạ tầng thực thi khóa:** **Colab A100** (số dư hiện có `197.17 CU`; 3 tài khoản Modal đã gần hết credit nên không dùng cho đợt này) + **Local Tesla T4 (15 GB)** cho chấm metric (`BGE-M3`, `DeBERTa`, `Contriever`, `E5`), kiểm thử và thống kê.  
> **Quy tắc bất biến chống rò rỉ:** **`test_unseen` (`145q` = `95 CovQA + 50 InfChat` trong [SPLIT_MANIFEST.json](SPLIT_MANIFEST.json)) bị KHÓA CỨNG ở toàn bộ Chặng 1** (`0` lượt chạy). Chỉ mở **đúng 1 lần** ở Chặng 2 sau khi đã chốt toàn bộ cấu hình, nhiệt độ tham chiếu, comparator và rubric đánh giá.

---

## 1. Bảng Giải quyết Mâu thuẫn & Đồng bộ Giữa Các Tài liệu Hiện hành

Trước khi chạy thêm bất kỳ GPU job nào, mọi mâu thuẫn giữa các tài liệu Phase A (`V3.2 / V3.3`) và đề xuất mới được khóa thống nhất như sau:

| Hạng mục từng mâu thuẫn | Sai lệch cũ giữa các tài liệu | Quy ước KHÓA CHÍNH THỨC từ tài liệu này trở đi |
| :--- | :--- | :--- |
| **Kích thước canvas `INFINITY-CHAT100`** | `PAPER_MANUSCRIPT_DRAFT_V3.3.md` ghi `L=256`, trong khi [configs/r6_protocol.yaml](../../configs/r6_protocol.yaml) và toàn bộ trajectory Phase A/B0 chạy ở `L=128, T=64` (`T=L/2`) / `T=128` (`T=L`). | **Khóa `L = 128, T = 64` (`T = L/2` chính) và `T = 128` (`T = L` kiểm tra độ nhạy)** cho toàn bộ bảng chính và đối chứng mới. Nếu sau này kiểm tra `L = 256`, chỉ ghi là kiểm tra độ nhạy riêng. |
| **Metric `CoverageQA` (`Coverage Recall@8` vs `NR@8`)** | V3.3/Gate B dùng `NR@8` (mẫu số $\min(8, G_q)$); `PAPER_EXPERIMENT_SCOPE.md` và `run_order_control.py` dùng **SimpleStrat `Coverage Recall@8`** (mẫu số $G_q$). | **Báo song song và tách rạch ròi:** bảng chính của paper & Card 1–2 dùng **SimpleStrat `Coverage Recall@8` + `Per-draw Accuracy` + `Empty Rate` + `Equal-Hit Rarefaction`**; vẫn ghi thêm `NR@8` trong JSON/phụ lục để nối chuỗi với Phase A. **Không dùng chéo biên non-inferiority** (`-0.025` chỉ thuộc `NR@8`, không áp thẳng cho `Coverage Recall@8`). |
| **Metric `INFINITY-CHAT100` (`SymValidPair` vs cặp phân tách)** | `analyze_phase_a_complete_s4.py` dùng `1 - cos` trực tiếp, còn `src/metrics/h1_h2.py` chặn vào `[0, 1]`; `PAPER_EXPERIMENT_SCOPE.md` ưu tiên tách `Mean Pairwise Cosine ↓` và `Clean Response Rate ↑`. | **Báo cặp phân tách ở bảng chính:** `Mean Pairwise Cosine (clean outputs) ↓` (tính trực tiếp trên vector chuẩn hóa L2 `BAAI/bge-m3`, báo kèm `n_prompts` có $\ge 2$ mẫu clean) + **`Clean Response Rate ↑`** (mẫu số luôn là 8 trên đủ 100% prompt) + `Empty Rate ↓` + `Rep4 ↓`. Khi báo `SymValidPair` để nối với Phase A, chấm cả hai nhánh bằng **cùng một hàm** (`1 - cos` không chặn, nhất quán với S4). |
| **Biến nhiễu nhiệt độ (`0.6` vs `1.0`)** | Phase A/B0 chạy toàn bộ dLLM ở `T = 0.6` nhưng chạy AR ở `T = 1.0`. | **Không kết luận khoảng cách dLLM vs AR từ cặp khác nhiệt độ.** Card 1 chạy đủ **đối chứng đồng nhiệt độ ở cả `T = 0.6` và `T = 1.0`** trên `val_unseen`; sau Card 1 mới khóa nhiệt độ chuẩn cho Chặng 2. |
| **Diễn giải `LLaDA C11 (22)` vs `const05 (45)` ở `K=32`** | V3.3 dùng `const05` để suy luận về *thứ tự mở khóa*, nhưng `const05` đổi đồng thời 4 yếu tố (`alg=entropy`, `NFE=64`, `eos_sup=0.35`, `alg_temp=0.5`, `TAPS=0`). | **Giới hạn diễn giải Phase A:** `C11 vs const05` chỉ chứng minh *trọng số cố định còn chứa độ phủ rộng hơn*. **Quy nhân quả riêng cho thứ tự mở khóa** chỉ dựa vào **Card 2** (`run_order_control.py`, thay đúng 1 biến `alg_temp: 0.0 -> 0.20`, giữ nguyên `TAPS=0`, `<eos>` commit và `NFE=32`). |
| **Cách viết `WS-3 Dream CovQA` & `Dream DAEDAL`** | V3.3 trích chọn lọc `A - C = +0.142` ở `i*=63` (trong khi `A - B` âm ở mọi bin prefix) và khái quát quá rộng về các baseline 2025–2026 dù `Dream DAEDAL` đạt `34` nhóm `CovQA`, `Rep4=1.69%`, `ShortComp=0.911`. | Báo cáo đầy đủ: (a) spillover dương `A - B` xác lập trên `InfChat` (cả 2 model) và `LLaDA CovQA`, còn `Dream CovQA` rơi vào mép phải `i*=63` với `A - B` âm; (b) ghi nhận rõ `Dream DAEDAL` thành công trên `CovQA`/`Rep4`/`ShortComp` nhưng vẫn thấp trên `InfChat` (`SVP=0.074`, `Short<12w=45%`). |
| **Định dạng `p-value` hoán vị** | Bảng S4 cũ có dòng in `p_raw = 0.0000, p_holm = 0.0000`; `src/metrics/stats.py` trước bản v1.1 chưa cộng `+1`. | Toàn bộ kiểm định từ Chặng 1 trở đi (cả [src/metrics/stats.py](../../src/metrics/stats.py) cho Card 2 lẫn [scripts/analyze_matched_temp_control.py](../../scripts/analyze_matched_temp_control.py) cho Card 1) bắt buộc dùng hiệu chỉnh Monte Carlo `(b + 1) / (B + 1)` (`B = 10,000`, sàn $p \ge 0.0001$) rồi mới áp Holm-Bonferroni; tuyệt đối không in `p = 0.0000`. |
| **Hạ tầng tính toán & phiên bản `transformers`** | Tài liệu cũ chỉ dùng Modal 3 tài khoản và mặc định một bản `transformers==4.57.6`. | Toàn bộ GPU chạy trên **Colab A100** (`scripts/launch_colab_stage1.sh`). Riêng `JetLM/SDAR-8B-Chat-b32` bắt buộc dùng **`transformers==4.52.4` + `flash_attn`** (vì `modeling_sdar.py` import `LossKwargs` đã bị xóa ở `4.57.6`); toàn bộ checkpoint còn lại (kể cả `LLaDA2.0-mini`) khóa **`transformers==4.57.6`**. |

---

## 2. Cấu trúc 3 Bước Tổng thể & Thang Kiểm chứng R0–R7

Toàn bộ lộ trình được tách dứt khoát làm **3 bước nối tiếp** để **hoàn thiện tuyệt đối Problem Analysis (§1–§3 trước Method)** mà **không làm rò rỉ `test_unseen (145q)`**:

- **Bước 1 — Đóng dứt điểm Phase A (Problem Analysis, Claims & Insights — Chặng 1: `Card 1` + `Card 2` trên `val_unseen`, `0` đụng `test_unseen`):** Gỡ confound nhiệt độ (`0.6` vs `1.0`), cô lập thuần thứ tự mở khóa (`TAPS=0`, cố định `<eos>`), kiểm chứng chuyển giao sang Block Diffusion (`SDAR-8B-Chat-b32`, `LLaDA2.0-mini`) và giải thích cơ chế `C10` vs `C00` → **khóa cứng §1–§3 của paper trước khi sang Method**.
- **Bước 2 — Phase B: Đề xuất & Kiểm thử Method (`Card 3` / `SAS+COE` + `RPD` / `ReMDM-cap` + `state-shuffle`, vẫn chỉ dùng `val_unseen` + `short_suite`):** Dựa trên Problem đã chốt ở Bước 1, kiểm tra vượt **`C10`** và đạt **Gate B** (hoặc dừng ở *Empirical Diagnosis Paper*).
- **Bước 3 — Phase C: Thực nghiệm cuối & Human Audit (Chặng 2: `Card 4` `test_unseen 145q` + `short_test 30q` mới + `Card 5` Blind Dual-Annotator Human Audit):** Mở `test_unseen` **ĐÚNG 1 LẦN** cho cả baseline chẩn đoán lẫn Method cuối.

```mermaid
flowchart TD
    R0["R0: Khoa 5 Cards & Quy uoc Khong Mau Thuan"] --> R12["R1-R2: Unit Tests + Dry-Run (79 tests xanh, 0 leak)"]
    R12 --> R4["R4: Colab A100 Smoke (Qwen T=0.6, LLaDA2 VRAM, SDAR flash_attn)"]
    R4 -- "Dat R4" --> S1A["BUOC 1 (Chặng 1A) — Card 1: Matched-Temperature (val_unseen)"]
    S1A --> S1B["BUOC 1 (Chặng 1B) — Card 2: Order-Only + Block Diffusion (4 model, CovQA K=32)"]
    S1B --> G1{"Cong G1: Chot Cứng Problem, Claims & Insights (§1-§3 truoc Method)"}
    G1 --> P2["BUOC 2 (Phase B) — Card 3: De xuat & Kiem thu Method + RPD/ReMDM-cap (val_unseen)"]
    P2 --> LOCK["Khoa cung Protocol Cuoi + Bo short_test 30q + Rubric Human Audit"]
    LOCK --> S2A["BUOC 3 (Chặng 2A) — Card 4: One-Shot Confirmatory test_unseen (145q) + short_test (30q)"]
    S2A --> S2B["BUOC 3 (Chặng 2B) — Card 5: Blind Dual-Annotator Set-Level Human Audit"]
    S2B --> R7["R7: Hoan thien Manuscript ACL 2027"]
```

### Quy tắc thăng hạng / dừng (Promotion & Stop Gates)
- **R0 → R1–R2:** Toàn bộ 5 Cards đã có biến đổi duy nhất, primary metric, guardrails và tiêu chí quyết định ghi trước.
- **R1–R2 → R4:** `python3 -m pytest -q` xanh 100%, `--dry-run` xác nhận `0` đường dẫn tới `test_unseen`.
- **R4 → Chặng 1 (`R5` trên `val_unseen`):** Cả 3 tác vụ smoke (`smoke_ar_qwen_t06`, `smoke_llada2_block`, `smoke_sdar_block`) thoát mã `0` trên Colab A100, xác nhận `flash_attn` hoạt động cho `SDAR` và `LLaDA2.0-mini` không OOM ở `batch_size=8`. Nếu bất kỳ mục smoke nào lỗi → **DỪNG ngay**, sửa rồi mới chạy full.
- **Chặng 1 → Chặng 2 (`R6` trên `test_unseen`):** Phải hoàn tất đánh giá định lượng Card 1 + Card 2 trên máy local, chốt xong quyết định ở **Cổng G1** (Mục 4), đóng băng danh sách comparator + nhiệt độ + tập `short_test` mới + rubric chấm người trước khi mở `test_unseen` đúng 1 lần.

---

## 3. Năm Experiment Cards Chính thức (Chuẩn R0)

### Card 1 — Đối chứng Đồng nhiệt độ (*Matched-Temperature Control*) `[Đóng Gap 4]`
- **Câu hỏi:** Khoảng cách độ phủ `CoverageQA` và đa dạng `INFINITY-CHAT` giữa dLLM (`Dream`, `LLaDA`) và AR (`Qwen2.5-7B`, `Llama-3.1-8B`) có còn tồn tại khi so ở **cùng nhiệt độ lấy mẫu token** (`T = 0.6` với nhau, và `T = 1.0` với nhau) hay chỉ là hệ quả của việc so `0.6 vs 1.0`?
- **Giả thuyết có thể bác bỏ:** Ngay ở cùng nhiệt độ (`T = 0.6` và `T = 1.0`), `LLaDA-8B-Inst (C10)` vẫn bị thu hẹp độ phủ nhóm `CoverageQA` đáng kể so với `Llama-3.1-8B-Inst AR`, trong khi tăng nhiệt độ `dLLM` lên `T = 1.0` không giải quyết trọn vẹn nút thắt chất lượng (`Rep4` / `ShortComp`).
- **Đối chứng sẵn có (Phase A/B0):**
  - `dLLM T = 0.6`: `Dream/LLaDA` `Base C00`, `Inst C00`, `Inst C10 (T=L/2)` trên `val_unseen` & `short_suite`.
  - `AR T = 1.0`: `Qwen2.5-7B / Llama-3.1-8B` `Base` & `Inst` trên `val_unseen`, `K=32`, `short_suite`.
- **Biến đổi duy nhất (`temperature`):** Giữ nguyên toàn bộ prompt mode (`unified_fewshot` cho `CovQA`/`Base`; `chat_template` cho `InfChat`/`short_suite` của `Inst`), `top_p = 0.95`, `seed = 42`, `BF16`, `T = L/2`, chỉ chạy 2 lát cắt bổ sung:
  1. **`card1_ar_t06` (8 run):** `Qwen-Inst`, `Llama-Inst` (`val_unseen 40q K=8`, `CovQA K=32` gộp chunk 0, `short_suite 24q`) và `Qwen-Base`, `Llama-Base` (`val_unseen 40q K=8`) ở **`T = 0.6`**.
  2. **`card1_dllm_t10` (10 run, gồm 2 run Base có thể chạy tách qua `--stage card1_dllm_base_t10`):** `Dream-Inst`, `LLaDA-Inst` (`C00` `val_unseen 40q`, `C10` `val_unseen 40q`, `C10` `CovQA K=32` gộp chunk 0, `C10` `short_suite 24q`) **và `Dream-Base`, `LLaDA-Base` (`C00` `val_unseen 40q K=8`)** ở **`T = 1.0`** để khép kín đối chứng 3 chiều (`Base × Instruct × AR`) ở cả hai mức nhiệt độ.
- **Primary metric & Tiêu chí xác nhận:** Chênh lệch ghép cặp theo prompt của **`Coverage Recall@8`** (và `Equal-Hit Rarefaction`) giữa `LLaDA C10` và `Llama-AR` ở cùng `T = 0.6` và cùng `T = 1.0` (`p_holm < 0.05` hoặc CI 95% ghép cặp không cắt `0`).
- **Guardrails:** `Per-draw Accuracy`, `Empty Rate`, `InfChat Clean Rate`, `Rep4 < 2%`, `ShortComp >= 85%`.
- **Dữ liệu / Split:** `val_unseen (40q)` + `short_suite (24q)` (`0` đụng `test_unseen`).
- **Mã thực thi & Đánh giá:** [scripts/run_phase_b_stage1_colab.py](../../scripts/run_phase_b_stage1_colab.py) (`--stage card1_ar_t06`, `--stage card1_dllm_t10`) → chấm bằng [scripts/analyze_matched_temp_control.py](../../scripts/analyze_matched_temp_control.py).
- **Giới hạn diễn giải (Exploratory-only):** `n = 20` prompt/tác vụ trên `val_unseen` dùng để gỡ biến nhiễu và chọn nhiệt độ chuẩn, chưa thay thế xác nhận trên `test_unseen (145q)`.

---

### Card 2 — Đối chứng Thuần Thứ tự Mở khóa & Chuyển giao Block Diffusion `[Đóng Gap 2 + Cô lập Bottleneck 2]`
- **Câu hỏi:** Trên cùng checkpoint, khi **tắt `TAPS` (`taps_sigma = 0`)**, giữ nguyên quy tắc dừng `<eos>` và giữ nguyên ngân sách forward (`NFE = 32`), việc ngẫu nhiên hóa thứ tự mở khóa riêng cho các vị trí **không phải token dừng** có làm tăng số nhóm đáp án đúng tìm được trên cả **full-canvas dLLM** lẫn **block diffusion** hay không?
- **Giả thuyết có thể bác bỏ:** Chuyển từ xếp hạng confidence tất định (`alg_temp = 0.0`) sang lấy mẫu vị trí non-stop (`alg_temp = 0.20` với `position_rng` tách biệt) làm tăng `Coverage Recall@8` và số nhóm ở cùng số lượt đúng (`Equal-Hit Rarefaction`) trên `LLaDA-8B-Inst`, đồng thời kiểm định xem hiệu ứng có lặp lại trên `Dream-7B-Inst`, `SDAR-8B-Chat-b32` và `LLaDA2.0-mini`.
- **Ma trận 4 checkpoint chính (đã khóa revision trong [scripts/run_order_control.py](../../scripts/run_order_control.py)):**

| Họ giải mã | Model & Revision cố định | Cấu hình nhánh đối chứng (`alg_temp = 0.0`) | `transformers` | Ghi chú |
| :--- | :--- | :--- | :---: | :--- |
| Full-canvas (AR-init) | `Dream-org/Dream-v0-Instruct-7B` (`05334cb9...`) | `C10` (`maskgit_plus`, `EOSER linear 0.4`, `TAPS=0`) | `4.57.6` | Nối trực tiếp Phase A |
| Full-canvas (From-scratch) | `GSAI-ML/LLaDA-8B-Instruct` (`08b83a6f...`) | `C10` (`maskgit_plus`, `EOSER linear 0.4`, `TAPS=0`) | `4.57.6` | Ca trọng tâm Bottleneck 2 |
| Block diffusion (Dense 8B) | `JetLM/SDAR-8B-Chat-b32` (`76fd4333...`) | 2 block × 32 tok, 16 bước/block, confidence top-2 | `4.52.4` | Cần prebuilt `flash_attn` |
| Block diffusion (MoE 16B) | `inclusionAI/LLaDA2.0-mini` (`dad945ca...`) | 2 block × 32 tok, 16 bước/block, confidence top-2 | `4.57.6` | ~32 GB BF16, ưu tiên A100 |

- **Biến đổi duy nhất:** `--alg-temp 0.0` vs `--alg-temp 0.20` kết hợp `--preserve-stop-commitments` (giữ nguyên tập vị trí EOS của top-k tất định ở từng trạng thái, chỉ lấy mẫu vị trí non-stop bằng `position_rng` riêng). Mọi tham số khác (`L=64`, `T=32`, `NFE=32`, `K=32`, `temp=0.6`, `top_p=0.95`, `seed=42`, `bsz=8`) đồng nhất tuyệt đối giữa 2 nhánh.
- **Primary metric & Tiêu chí xác nhận:** `ΔCoverage Recall@8` (can thiệp − đối chứng) ở $K=8$, hiệu chỉnh Holm trên 4 model chính + **`Equal-Hit Rarefaction`** và đường cong $K = 8, 16, 24, 32$. Kiểm tra thao tác: `fraction_positions_with_changed_commit_step > 0` và **`first_eos_step_shift`** (chứng minh hiệu ứng không đi vòng qua việc đẩy lùi thời điểm `<eos>`).
- **Guardrails:** `Per-draw Accuracy` không suy giảm mạnh, `Empty Rate` không tăng, `NFE = 32` khớp chính xác, runtime hai nhánh cùng model phải trùng khớp.
- **Nhánh dự phòng trước Cổng G1 (`--stage card2_llada_fallback_t050`):** Vì `scores` của `maskgit_plus` nằm trong `[0, 1]`, nếu `alg_temp = 0.20` trên `LLaDA` cho thao tác quá yếu (`fraction_positions_with_changed_commit_step < 0.05` hoặc hiệu ứng gần `0` dù `Order Lock-in` vẫn cao), chạy thêm đúng 1 probe dự phòng `--order-temp 0.50` vào thư mục tách biệt `results/phase_b_order_control_t050/` trước khi kết luận Kịch bản C.
- **Phân tích cơ chế quỹ đạo thuần CPU (`0 CU`):** Ngay sau Card 1 & Card 2, chạy [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py) trên toàn bộ `.npz` để báo cáo `Order Lock-in (Jaccard Top-4)`, `H_order (bits)`, `First EOS Step`, `Step-1 Mask Entropy`, và `Branching Step` (cặp khác nhóm vs cùng nhóm) nhằm giải thích *tại sao* các họ model phân hóa.
- **Dữ liệu / Split:** `val_unseen CoverageQA (20q, K=32)` (`0` đụng `test_unseen`).
- **Mã thực thi:** [scripts/run_phase_b_stage1_colab.py](../../scripts/run_phase_b_stage1_colab.py) (`--stage card2_full_canvas`, `--stage card2_block_diff`) gọi trực tiếp [scripts/run_order_control.py](../../scripts/run_order_control.py) → xuất `results/phase_b_order_control/val_unseen/order_control_report.json`.
- **Mở rộng có điều kiện (theo quyết định A3):** Nếu `SDAR-8B-Chat-b32` hoặc `LLaDA2.0-mini` cho tín hiệu rõ trên `CovQA K=32`, mở rộng thêm `INFINITY-CHAT100` (`L=128, T=64`) và `short_suite` (`24q`) cho 2 model này trước khi khóa Chặng 2.

---

### Card 3 — Comparator Bổ sung (`RPD`, `ReMDM-cap`) & Thử nghiệm Cơ chế Phase B *(Có điều kiện — kích hoạt sau Cổng G1)* `[Đóng phần còn lại Gap 4]`
- **Điều kiện kích hoạt:** Chỉ triển khai sau khi có kết quả Card 1 + Card 2 ở **Cổng G1**:
  - **Nhánh 3A (Bắt buộc nếu claim thuật toán dừng theo trạng thái `SAS`):** Cài đặt đối chứng **`RPD`** (trì hoãn commit dựa trên bất định prefix tích lũy) + **within-step shuffled-state control** ở cùng bước $t$, chạy trên `val_unseen (40q)` + `short_suite (24q)` ở `T = L/2` (`Dream` & `LLaDA`).
  - **Nhánh 3B (Khuyến nghị trước Chặng 2 để khóa phản biện literature remasking):** Cài đặt **`ReMDM-cap`** với tổng ngân sách khớp `NFE = T = L/2` trên `Dream` & `LLaDA` (`val_unseen 40q` + `short_suite 24q`).
- **Primary metric & Guardrails:** Giữ nguyên Gate B: `InfChat` (`Mean Pairwise Cosine ↓`, `Clean Rate ↑`, `SymValidPair ↑`), `CovQA` (`Coverage Recall@8 ↑`, `NR@8`), `Rep4 < 2%`, `ShortComp >= 85%`.

---

### Card 4 — Xác nhận Quy mô lớn trên Tập Giữ kín (*Held-Out Confirmatory Study*) `[Đóng Gap 1]`
- **Câu hỏi:** Các kết luận về (1) hiệu ứng đồng nhất hóa theo nhiệt độ khớp, (2) chênh lệch độ phủ giữa các bộ giải mã trên cùng trọng số, và (3) hiệu ứng của thứ tự mở khóa (và phương pháp Phase B nếu vượt Gate B) có tổng quát hóa với độ mạnh thống kê cao trên dữ liệu chưa từng nhìn thấy hay không?
- **Dữ liệu / Split (MỞ ĐÚNG 1 LẦN):**
  - **`test_unseen` (`145q` = `95 CoverageQA` + `50 INFINITY-CHAT100`):** giữ nguyên tuyệt đối danh sách ID trong [configs/split_manifest.json](../../configs/split_manifest.json).
  - **Tập `short_test` mới (`30q`, khóa trước khi chạy):** Thiết kế 30 câu hỏi ngắn mới tách biệt hoàn toàn khỏi `short_suite (24q)` (cùng 4 nhóm ràng buộc: single-entity, single-number, 1-line title/sentence, exact-bullet list) để bảo vệ mọi claim held-out về `Short-Answer Compliance`.
- **Bộ comparator khóa trước (chốt danh sách cuối tại Cổng G1):**
  - `Dream-7B-Inst` & `LLaDA-8B-Inst`: `C00`, `C10`, `C10 + Nonstop-Order` (từ Card 2), `DAEDAL`, (`SAS+COE` nếu pass Gate B; `RPD`/`ReMDM-cap` nếu bật Card 3).
  - Block Diffusion (từ kết quả Card 2): `SDAR-8B-Chat-b32`, `LLaDA2.0-mini` (nhánh đối chứng vs nhánh can thiệp thứ tự trên `95 CovQA`, và `InfChat` nếu đã mở rộng).
  - AR tham chiếu: `Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst` (kèm `Base` nếu cần giữ đối chứng 3 chiều) chạy ở **đúng nhiệt độ đã khóa từ Card 1** (ưu tiên chạy cả `T = 0.6` lẫn `T = 1.0` cho AR trên `test_unseen` vì chi phí AR rất nhỏ!).
- **Ngân sách & Thống kê:** `Native BF16`, `K = 8` cho toàn bộ bảng chính (`K = 32` cho nhánh `CoverageQA` chọn lọc nếu cần đường cong scaling), `L = 64, T = 32` (`CovQA`), `L = 128, T = 64` (`InfChat`), `Mistral-7B-v0.3` GeoPPL, `5,000` bootstrap + `10,000` permutation `(b+1)/(B+1)` với Holm-Bonferroni.
- **Quy tắc báo cáo:** Bảng chính của paper báo **riêng `test_unseen (145q)`**; không gộp lẫn `val_unseen` hay `dev_touched` (`PopQA 200q`, `fm4_30`) vào bảng chính.

---

### Card 5 — Kiểm toán Con người Mù Hai Người chấm Cấp Tập mẫu (*Blind Dual-Annotator Set-Level Human Audit*) `[Đóng Gap 3]`
- **Câu hỏi:** Khi embedding (`BGE-M3`) hoặc `CoverageQA` matcher ghi nhận khác biệt đa dạng giữa các decoder, người đọc thật có thực sự nhận được **nhiều ý tưởng/đáp án hợp lệ, đúng yêu cầu và phân biệt hơn** trong một tập $K = 8$ câu trả lời hay không?
- **Mẫu chấm (lấy từ đầu ra `test_unseen` của Card 4):**
  - **`INFINITY-CHAT100`:** Lấy mẫu phân tầng `15–20` prompt từ `50` prompt `test_unseen` × `K = 8` câu trả lời × **`4` cấu hình cốt lõi** (`C10`, `Order/Method`, `DAEDAL`, `AR` trên mỗi họ ưu tiên; giữ gọn `4` cấu hình để 2 người chấm duy trì chất lượng đạt $\alpha \ge 0.70$) → `120–160` câu trả lời / cấu hình.
  - **`CoverageQA` lát cắt kiểm chứng:** `15` prompt từ `95` prompt `test_unseen` × `K = 8` (tập trung các mẫu unmatched / nghi ngờ đồng nghĩa để bổ sung cho NLI).
- **Quy trình mù hóa & chấm độc lập:**
  - Xuất gói chấm ẩn hoàn toàn tên model, sampler, nhiệt độ và thứ tự (xáo trộn ngẫu nhiên bằng `seed = 42`, lưu khóa giải mã riêng).
  - **2 người chấm độc lập** đánh giá theo 2 cấp:
    1. **Cấp từng phản hồi (Response-level):** Nhãn hoàn thành `{Complete Substantive, Premature Cutoff, Spurious Refusal, Degenerate Loop/Junk}`, mức độ đúng yêu cầu/không lỗi sự kiện rõ rệt (`Yes/No`), và độ trôi chảy tự nhiên (`1–5` Likert).
    2. **Cấp cả tập `K = 8` (Set-level):** Đếm số **ý tưởng / phương án hợp lệ thực sự khác biệt nhau** (`Distinct Valid Ideas@8`, phạm vi `0..8`) trong cùng 1 prompt.
- **Tiêu chí chất lượng kiểm toán:**
  - Độ đồng thuận liên người chấm: **Krippendorff's $\alpha \ge 0.70$** (báo cáo riêng cho nhãn response-level và `Distinct Valid Ideas@8`; nếu $\alpha < 0.70$, tổ chức vòng hiệu chuẩn rubric trên 5 prompt `val_unseen` trước khi chấm lại).
  - Báo cáo ma trận nhầm lẫn giữa nhãn con người vs bộ lọc tự động `SymClean%`, và hệ số tương quan Spearman giữa `Distinct Valid Ideas@8` với `Mean Pairwise Cosine` / `SymValidPair`.

---

## 4. Cổng Quyết định G1 (Sau Chặng 1 — Không để Xung đột Hướng đi)

Ngay sau khi Chặng 1 (`Card 1 + Card 2`) hoàn tất và chấm xong trên máy local, áp dụng đúng ma trận quyết định sau để chốt cấu trúc paper cho Chặng 2:

| Kịch bản kết quả Chặng 1 | Cách đọc khoa học | Hành động Chặng 2 |
| :--- | :--- | :--- |
| **Kịch bản A (Kỳ vọng mạnh nhất):** Card 1 xác nhận khoảng cách dLLM vs AR vẫn tồn tại ở cùng nhiệt độ (`T=0.6` và `T=1.0`), **VÀ** Card 2 cho thấy đổi thứ tự non-stop tăng `Coverage Recall@8` + `Rarefaction` trên `LLaDA` (và lặp lại hoặc phân hóa rõ trên `SDAR` / `LLaDA2.0-mini`) mà không làm tụt `Accuracy`/`Empty`. | Cả 2 nút thắt đều đứng vững và tách biệt sạch khỏi confound nhiệt độ + `const05`. | Giữ nguyên trục **Diagnosis + Recovery Conditions** (hoặc chạy thêm Card 3 nếu muốn nâng lên **Diagnosis + Minimal Method `SAS+COE`**), sau đó mở **Card 4 (`test_unseen 145q`) + Card 5 (Human Audit)**. |
| **Kịch bản B (Chỉ 1 trong 2 nhánh dương rõ):** Ví dụ khoảng cách với AR thu hẹp mạnh ở `T=1.0`, nhưng hiệu ứng **trong cùng checkpoint** (đổi thứ tự mở khóa / quy tắc dừng trên cố định trọng số) vẫn mạnh và rõ trên `LLaDA`/`SDAR`/`LLaDA2`. | Tác động decoding vẫn có thật, nhưng **không được khung bài thành "dLLM luôn kém AR"**. | Chuyển trọng tâm tiêu đề & lập luận sang **so sánh các decoder trên cùng trọng số cố định** (giữ AR đồng nhiệt độ làm mốc mô tả), mở Card 4 + Card 5 với claim hiệu chỉnh chặt. |
| **Kịch bản C (Order-only `alg_temp = 0.20` cho hiệu ứng gần 0 trên cả 4 model):** `ΔRecall@8 ≈ 0` dù `fraction_positions_with_changed_commit_step > 0`. | Bác bỏ giả thuyết "chỉ cần nhiễu thứ tự non-stop ở `0.20` là phá được trần `LLaDA`"; chứng tỏ sự thu hẹp gắn chặt hơn với tương tác `<eos>` hoặc biên độ nhiệt độ vị trí / hàm điểm (`entropy` vs `maskgit_plus`). | **Không ép viết thành paper đề xuất thuật toán.** Chẩn đoán thêm 1 biến (so `maskgit_plus` vs `entropy` hoặc biên độ `alg_temp`) trên `val_unseen` trước khi mở Card 4 ở dạng **Empirical Diagnosis Paper** cho ACL Special Theme. |

---

## 5. Quy trình Thực thi Colab A100 (Đã triển khai & Sẵn sàng Chạy)

1. **Khởi chạy Chặng 1 trên Colab A100 (tự động retry khi A100 bận 503):**
   ```bash
   mkdir -p logs
   stdbuf -oL -eL bash scripts/launch_colab_stage1.sh 2>&1 | tee logs/colab_stage1.log
   ```
   - Tự động thử `--gpu A100 --high-mem` → `--gpu A100`, nghỉ `20s`/vòng cho đến khi được cấp máy (`MAX_ATTEMPTS=0`).
   - Tự cài prebuilt wheel `flash_attn`, tự đổi `transformers==4.52.4` riêng cho `SDAR` và `4.57.6` cho các model khác, tự xóa cache trọng số HF giữa các họ model để không tràn ổ đĩa Colab.
   - **Tải kết quả về máy local ngay sau từng stage** (`card1_ar_t06`, `card1_dllm_t10`, `card2_full_canvas`, `card2_block_diff`) vào `results/phase_b_matched_temp/` và `results/phase_b_order_control/`, và luôn gọi `colab stop` khi thoát.
2. **Đánh giá cục bộ ngay khi tải xong (Local T4 / CPU, `0 CU`):**
   ```bash
   python3 scripts/analyze_matched_temp_control.py
   python3 scripts/run_order_control.py --split val_unseen --evaluate-only
   python3 scripts/analyze_stage1_trajectories.py --split val_unseen
   ```
3. **Danh sách kiểm tra trước khi chuyển sang Chặng 2:**
   - [ ] `results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md` hoàn tất đủ **18 run Card 1** (gồm 2 run `dLLM-Base T=1.0`, `0` lỗi, `0` rò rỉ `test_unseen`).
   - [ ] `results/phase_b_order_control/val_unseen/order_control_report.json` hoàn tất đủ 4 model chính (`dream`, `llada`, `sdar`, `llada2`) với `p_holm` ($\ge 0.0001$), `first_eos_step_shift` và `equal_hit_rarefaction`.
   - [ ] `results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md` hoàn tất (`Order Lock-in`, `First EOS Step`, `Branching Step`, `Step1 H_mask`).
   - [ ] Ghi biên bản chốt **Cổng G1** (chọn Kịch bản A / B / C, chốt nhiệt độ chuẩn, chốt có chạy Card 3 hay không).
   - [ ] Khóa file tập `short_test` mới (`30q`) và viết script xuất gói mù hóa + chấm `Krippendorff's α` cho Card 5.
   - [ ] Chỉnh sửa đồng bộ [PAPER_MANUSCRIPT_DRAFT_V3.3.md](PAPER_MANUSCRIPT_DRAFT_V3.3.md) theo đúng bảng mục 1 trước khi mở `test_unseen (145q)`.
