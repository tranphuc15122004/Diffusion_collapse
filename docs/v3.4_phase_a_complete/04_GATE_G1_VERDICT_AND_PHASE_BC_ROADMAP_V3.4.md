# 04. Phán quyết Cổng G1 & Lộ trình Nâng cấp Phase B / Phase C (`V3.4`)

> **Mục tiêu tài liệu:** Ghi nhận phán quyết chính thức tại **Cổng G1** sau Stage 1, cập nhật thiết kế **Phase B Method (`V3.4`)** theo đúng bài học cơ chế vừa phát hiện, và khóa kế hoạch **Phase C (`test_unseen 145q` + `short_test 30q` + Human Audit)** cùng dự toán ngân sách Colab (`159.67 CU`).

---

## 1. Phán quyết Chính thức tại Cổng G1 (*Gate G1 Verdict*)

Đối chiếu kết quả Stage 1 với ma trận quyết định trong [PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](../current/PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md#L137-L145):

- **Phán quyết:** **ĐẠT KỊCH BẢN A/B HIỆU CHỈNH (*Calibrated Scenario A/B*) — Đủ điều kiện ĐÓNG HOÀN TOÀN Phase A (`§1–§3`) và mở Phase B.**
- **Vì sao đạt & cần hiệu chỉnh gì:**
  1. **Card 1 (Matched-T `0.6` & `1.0`):** Khẳng định chắc chắn khoảng cách dLLM vs AR không phải lỗi nhiệt độ (đặc biệt trên `Base` ~2× ở cả 2 nhiệt độ và bất đối xứng mở rộng khi tăng `T = 0.6 → 1.0`), đồng thời phát hiện thêm cái giá ẩn của **`EOSER (C10)`** (khóa `Dream` ở `22 → 22` và làm tụt `Cov Groups` so với `C00` ở cả `T=0.6` và `T=1.0`).
  2. **Card 2 (Order-Only `alg_temp=0.20` + Block Diffusion):**
     - Xác nhận khóa quỹ đạo tồn tại mạnh trên cả 4 model (`LockIn Act@4 = 0.748–1.000`).
     - Xác nhận nhiễu thứ tự thuần phá khóa và mở độ phủ rõ rệt trên **`Dream`** (`22 → 27`, `p_raref = 0.0332`) và **`LLaDA2.0-mini`** (phá đóng băng `17 → 24` ở `K=32`, **tăng Accuracy `0.781 → 0.812`**).
     - Giải thích được trọn vẹn vì sao **`LLaDA-8B-Inst`** chỉ tăng nhẹ (`17→20`, `22→26`) và **`SDAR-8B-Chat-b32`** đi ngang (`21→22`, `28→28`): do **`Step1 H_mask = 0.09 bits`** trên `LLaDA-Inst` ở `T=0.6` và biên độ dịch chuyển vị trí chỉ `9.6%` trên `SDAR` ở `alg_temp = 0.20`.

---

## 2. Bước Kiểm tra Bổ sung Tùy chọn Trước Phase B (Optional Micro-Checks)

Trước khi bước vào thiết kế/chạy phương pháp Phase B trên `val_unseen`, có **2 thí nghiệm nhỏ tùy chọn** (không bắt buộc để đóng Phase A, nhưng giúp làm sạch 100% câu hỏi về biên độ `alg_temp`):

| Micro-Check | Mục đích khoa học | Ước tính chi phí Colab | Khuyến nghị |
| :--- | :--- | :---: | :--- |
| **`M1: card2_llada_fallback_t050`** *(đã viết sẵn trong `run_phase_b_stage1_colab.py`)* | Kiểm chứng trên `LLaDA-Inst` (`T=0.6`, `K=32`, giữ `<eos>`) xem tăng `alg_temp: 0.20 → 0.50` có phá thêm trần hay vẫn bị `Step1 H_mask = 0.09` chặn cứng. | ~`14` phút (~`2.3 CU`) | **Nên chạy nếu muốn chốt dứt điểm biên độ thứ tự của `LLaDA` trước khi viết Phase B.** |
| **`M2: sdar_t050` (hoặc chuẩn hóa z-score)** | Kiểm chứng trên `SDAR-8B-Chat-b32` xem khi tăng biên độ để `frac_changed` đạt `~25–50%` (tương đương `LLaDA2`), `SDAR` có phá được vùng phẳng `28 → 28` hay không. | ~`15` phút (~`2.4 CU`) | **Tùy chọn — có thể gộp trực tiếp vào vòng ablation của Phase B Method.** |

---

## 3. Thiết kế Nâng cấp cho Phase B Method (`V3.4` — Rút trực tiếp từ Stage 1)

### 3.1 Vì sao thiết kế V3.3 (`C10 + order noise 0.20`) chưa đủ?
Stage 1 đã chứng minh rõ 3 điểm mù nếu chỉ lấy `C10 (EOSER)` cộng thêm `alg_temp = 0.20`:
1. **`C10 (EOSER)` tự làm tụt độ phủ so với chính `C00`:** `Dream T=1.0: 31 → 22`; `LLaDA T=1.0: 30 → 23`; `Dream T=0.6: 25 → 22`; `LLaDA T=0.6: 22 → 17` vì ép cam kết `pos-0` quá sớm.
2. **Nhiễu thứ tự đơn thuần bị chặn trần bởi `Step1 H_mask = 0.09` trên `LLaDA-Inst` (`T=0.6`):** Nếu phân phối bước 1 đã gần đơn đỉnh, đổi thứ tự không mở được nhóm mới.
3. **`alg_temp` cố định (`0.20`) không tổng quát giữa các kiến trúc:** Đẩy `92.9%` vị trí trên `Dream` nhưng chỉ `9.6%` trên `SDAR`.

### 3.2 Kiến trúc Phương pháp Đề xuất (`V3.4`: Training-Free, Matched-NFE, `i.i.d.` Single-Sample)
Để đánh bại **cả `C00` lẫn `C10`** trên **Full-Canvas (`Dream`, `LLaDA`) lẫn Block Diffusion (`LLaDA2.0-mini`, `SDAR`)** mà vẫn giữ `Empty = 0`, `Rep4 < 2%`, `ShortComp >= 85%`, phương pháp Phase B cần thiết kế xoay quanh **3 thành phần có nguyên lý rõ ràng** (và ablation sạch $2\times 2$ / leave-one-out trên `val_unseen`):

1. **Thành phần 1 — State-Aware Stopping (`SAS`, thay cho `EOSER` toàn cục):**
   - Thay vì giảm trọng số `<eos>` mù theo thời gian toàn canvas (làm `pos-0` bị ép commit sớm như `EOSER`), chỉ bảo vệ **trạng thái rỗng (`pos-0` / prefix chưa có nội dung tối thiểu)** và mở khóa `<eos>` tự nhiên ngay khi có ít nhất một cụm nội dung hợp lệ (tránh vừa lỗi rỗng như `TAPS`, vừa overshoot như `const05`, vừa co cụm `pos-0` sớm như `EOSER`).
2. **Thành phần 2 — Early-Step Token Entropy Restoration (`ETER` / Annealed Token Temp):**
   - Với các checkpoint bị RLHF nén entropy bước 1 (`LLaDA-Inst`: `Step1 H_mask = 0.09` ở `T=0.6` → `0.47` ở `T=1.0`), áp dụng nhiệt độ token cao hơn **chỉ ở các bước khử nhiễu đầu tiên** (ví dụ $T_{\text{tok}}(t)$ giảm dần từ $1.0 \to 0.6$ trong $10\text{--}25\%$ bước đầu — vừa phá sụp bước 1 để mở nhánh đáp án ngay `step 1–2`, vừa giữ độ chính xác & độ trôi chảy ở phần hoàn thiện câu!).
   - Kiểm chứng trực tiếp: so `T=1.0` cố định vs `T=1.0 → 0.6` annealed để giữ `Per-Draw Accuracy` & `GeoPPL` tốt hơn `T=1.0` phẳng.
3. **Thành phần 3 — Scale-Normalized Non-Stop Order Exploration (`SN-COE`):**
   - Chuẩn hóa điểm tự tin các vị trí `[MASK]` (non-stop) theo độ lệch chuẩn / IQR nội bộ bước hiện tại (z-score hoặc entropy-targeted temperature $\tau_{\text{pos}}$ sao cho normalized selection entropy đạt mục tiêu ổn định trên mọi model), khắc phục triệt để tình trạng cùng một `alg_temp` quá mạnh trên `Dream` (`92.9%`) nhưng quá yếu trên `SDAR` (`9.6%`).

### 3.3 Tiêu chí Vượt Cổng B (`Gate B` trên `val_unseen` + `short_suite` trước khi mở `test_unseen`)
Phương pháp ứng viên Phase B chỉ được phép mở `test_unseen` khi đạt đồng thời trên **cả `Dream-7B-Inst` và `LLaDA-8B-Inst`** (ở cùng `NFE` với `C00`/`C10`, `TAPS = off`):
- **Độ phủ (`CovQA`):** `Coverage Recall@8` & `Distinct Groups` vượt rõ rệt **`C10`** (và đạt tối thiểu ngang hoặc vượt **`C00`** ở cùng nhiệt độ cơ sở), với `Per-Draw Accuracy` không tụt quá `-0.03` và `Empty Rate = 0%`.
- **Đa dạng mở (`InfChat`):** Giảm `Mean Pairwise Cosine ↓` và tăng `SymValidPair ↑` so với cả `C00` và `C10`, giữ `Clean Response Rate` không tụt quá `-0.03`.
- **Guardrails cứng:** `Rep-4% < 2.0%` trên cả hai model, `Short-Answer Strict Compliance >= 85%` trên `short_suite (24q)`, và `GeoPPL` (`Mistral-7B-v0.3`) không xấu đi vượt ngưỡng chấp nhận.
- **Chuyển giao Block Diffusion:** Lặp lại hướng tăng độ phủ + bảo toàn Accuracy trên **`LLaDA2.0-mini`** và **`SDAR-8B-Chat-b32`**.
- **Đối chiếu Baseline mạnh 2025–2026 (`Card 3`):** So sánh trực diện trên cùng `val_unseen` với `C00`, `C10 (EOSER)`, `Order-Only (Card 2)`, `DAEDAL`, và (nếu dùng gating theo entropy tiền tố / remasking) `RPD` / `ReMDM-cap`.

---

## 4. Lộ trình Phase C — Xác nhận Tập Giữ kín & Kiểm toán Con người (`Card 4 + Card 5`)

**Chỉ thực hiện ĐÚNG 1 LẦN sau khi chốt xong toàn bộ thiết kế & siêu tham số tại Cổng B:**

### 4.1 Card 4 — Confirmatory Study trên `test_unseen (145q)` + `short_test (30q)`
- **Dữ liệu mở lần duy nhất:**
  - `test_unseen`: **`95 CoverageQA`** + **`50 INFINITY-CHAT100`** (`145` câu trong [configs/split_manifest.json](../../configs/split_manifest.json)).
  - `short_test`: **`30` câu hỏi ngắn mới** (khóa danh sách trước khi chạy, tách biệt hoàn toàn với `short_suite 24q`, cùng 5 nhóm ràng buộc).
- **Bộ comparator khóa trước (Native BF16, `K = 8` bảng chính + `K = 32` cho lát cắt scaling `CovQA` chọn lọc):**
  - `Dream-7B-Inst` & `LLaDA-8B-Inst`: `C00`, `C10 (EOSER)`, `Order-Only (Card 2)`, `DAEDAL`, và **Phase B Method (`V3.4`)** (+ `Base` tham chiếu nếu cần cho bảng chính).
  - Block Diffusion: `LLaDA2.0-mini`, `SDAR-8B-Chat-b32` (control vs order/method trên `95 CovQA`, mở rộng `50 InfChat` nếu phương pháp Phase B có tín hiệu mạnh).
  - AR tham chiếu đồng nhiệt độ: `Qwen2.5-7B-Inst` & `Llama-3.1-8B-Inst` ở **cả `T = 0.6` lẫn `T = 1.0`** (chi phí AR rất thấp).

### 4.2 Card 5 — Blind Dual-Annotator Set-Level Human Audit
- **Mẫu chấm (từ đầu ra `test_unseen` của Card 4):**
  - `INFINITY-CHAT100`: `15–20` prompt phân tầng × `K = 8` × `4` cấu hình cốt lõi (`C10`, `Phase B Method`, `DAEDAL`, `AR`) → `120–160` câu trả lời / cấu hình.
  - `CoverageQA`: `15` prompt × `K = 8` kiểm tra thực tế các mẫu unmatched / nghi ngờ đồng nghĩa.
- **Mù hóa & Tiêu chí đồng thuận:** Xáo trộn ẩn hoàn toàn tên model/decoder (`seed = 42`), 2 người chấm độc lập chấm: (1) Response-level `{Complete Substantive, Premature Cutoff, Spurious Refusal, Degenerate Loop/Junk}` + `Valid/On-topic` + Fluency `1–5`; (2) Set-level **`Distinct Valid Ideas@8` (`0..8`)**. Yêu cầu **Krippendorff's $\alpha \ge 0.70$**; báo cáo ma trận nhầm lẫn với `SymClean%` và tương quan Spearman giữa `Distinct Valid Ideas@8` với `Pairwise Cosine` / `SymValidPair`.

---

## 5. Dự toán Ngân sách Colab A100 (`Hiện còn 159.67 CU`, tốc độ `9.59 CU/giờ`)

| Giai đoạn tiếp theo | Ước tính giờ A100 | Ước tính CU | Số dư dự kiến còn lại |
| :--- | :---: | :---: | :---: |
| Số dư hiện tại sau Stage 1 | — | — | **`159.67 CU`** |
| *(Tùy chọn)* Micro-check `M1` (`llada_t050`) + `M2` (`sdar_t050`) | ~`0.5` giờ | ~`5 CU` | ~`154.7 CU` |
| **Phase B:** Phát triển & ablation Method V3.4 + `Card 3` trên `val_unseen (40q)` + `short_suite (24q)` | ~`2.5 – 3.5` giờ | ~`24 – 34 CU` | ~`120 – 130 CU` |
| **Phase C (`Card 4`):** Confirmatory run 1 lần trên `test_unseen (145q)` + `short_test (30q)` (Full-Canvas + Block Diffusion + AR) | ~`6.5 – 8.5` giờ | ~`62 – 82 CU` | **~`40 – 65 CU` dư dự phòng** |

→ **Kết luận tài nguyên:** Với **`159.67 CU`** còn lại, chúng ta hoàn toàn đủ ngân sách A100 Native BF16 để chạy gọn cả **Phase B** lẫn **Phase C (`test_unseen 145q`)** mà không cần chạm vào Modal free tier.
