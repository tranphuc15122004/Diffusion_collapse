# 04. Phán quyết Cổng G1, Gate M0 & Lộ trình Nâng cấp Phase B / Phase C (`V3.4.1`)

> **Mục tiêu tài liệu:** Ghi nhận phán quyết chính thức tại **Cổng G1** + **Gate M0 (`Outcome M0-B`)** sau Stage 1 & Wave 2, cập nhật thiết kế tinh gọn **Phase B Method (`V3.4.1`: `SAS + SN-COE`, bỏ `ETER`)**, và khóa kế hoạch **Phase C (`test_unseen 145q` + `short_test 30q` + Human Audit)** cùng dự toán ngân sách Colab (`137.35 CU`).

---

## 1. Phán quyết Chính thức tại Cổng G1 (*Gate G1 Verdict*)

Đối chiếu kết quả Stage 1 với ma trận quyết định trong [PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](../current/PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md#L137-L145):

- **Phán quyết:** **ĐẠT KỊCH BẢN A/B HIỆU CHỈNH (*Calibrated Scenario A/B*) — Đủ điều kiện ĐÓNG HOÀN TOÀN Phase A (`§1–§3`) và mở Phase B.**
- **Vì sao đạt & cần hiệu chỉnh gì:**
  1. **Card 1 (Matched-T `0.6` & `1.0`):** Khẳng định chắc chắn khoảng cách dLLM vs AR không phải lỗi nhiệt độ (đặc biệt trên `Base` ~2× ở cả 2 nhiệt độ và bất đối xứng mở rộng khi tăng `T = 0.6 → 1.0`), đồng thời phát hiện thêm cái giá ẩn của **`EOSER (C10)`** (khóa `Dream` ở `22 → 22` và làm tụt `Cov Groups` so với `C00` ở cả `T=0.6` và `T=1.0`).
  2. **Card 2 (Order-Only `alg_temp=0.20` + Block Diffusion):**
     - Xác nhận khóa quỹ đạo tồn tại mạnh trên cả 4 model (`LockIn Act@4 = 0.748–1.000`).
     - Xác nhận nhiễu thứ tự thuần phá khóa và mở độ phủ rõ rệt trên **`Dream`** (`22 → 27`, `p_raref = 0.0332`) và **`LLaDA2.0-mini`** (phá đóng băng `17 → 24` ở `K=32`, **tăng Accuracy `0.781 → 0.812`**).
     - **Gate M0 (`Outcome M0-B`) + Task 5A/5B (`Wave 2`):** Xác minh `LLaDA-Inst` **KHÔNG** bị sụp entropy tại `Pos0` (`1.46 bits` ở `T=0.6`), mà bị `Frac EOS Argmax = 0.941`; đồng thời chứng minh `LLaDA T=1.0 × Order-Only` bật lên `K=32: 37→48` (`ΔEOS=-0.44`) và `Order-Only` cải thiện `LLaDA2.0-mini` trên `INFINITY-CHAT100` (`SymValidPair 0.132→0.175, p_raw=0.0176`) + `ShortComp` (`0.917`).

---

## 2. Kết luận Wave 2 Probes (`ĐÃ CHẠY XONG`, thay thế mục Tùy chọn cũ)

| Probe Wave 2 | Kết quả đã xác nhận | Quyết định khóa cho Phase B |
| :--- | :--- | :--- |
| **`Task 4` (`Gate M0`)** | `LLaDA-Inst T=0.6 Pos0 = 1.46 bits` (ngang `SDAR 1.47`, `Dream-Base 1.48`), `Frac EOS Argmax = 0.941` (`Dream 0.869`, `SDAR 0.850`, `LLaDA2 0.661` vs `Base 0.000`). | **Chốt `Outcome M0-B`:** Loại bỏ `ETER` & thuật ngữ *"Step-1 Entropy Collapse"*; tập trung xử lý `<eos>` canvas dominance & lock-in. |
| **`Task 5A` (`LLaDA T=1.0 × Order`)** | `ΔFirst EOS = -0.44`, `K=8: 23→28` (`Rarefaction +0.24`), `K=32: 37→48` (`+11` nhóm, gấp >2× mốc `T=0.6`). | Chốt tương tác **`T × Order`** không cần `ETER` nhân tạo; Phase B đánh giá đồng chuẩn ở cả `T=0.6` và `T=1.0`. |
| **`Task 5B` (`InfChat + short`)** | `LLaDA2` `SVP 0.132→0.175` (`p=0.0176`), `Dream` `0.113→0.166` (`p=0.0590`), `LLaDA T=0.6` `0.133→0.136`, `SDAR` `0.063→0.079`. | Chứng minh cơ chế mở rộng sang cả **open-ended** & giữ `ShortComp` trên Block Diffusion. |
| **Lưu ý đầu Phase B** | Chạy `Mistral-7B-v0.3` `GeoPPL` cho `Card 1` (~30s A100 BF16) do T4 local bị tiến trình ngoài `PID 710367` chiếm `10.22 GiB`. | Bổ sung `GeoPPL` đầy đủ ngay khi mở phiên Phase B đầu tiên. |

---

## 3. Thiết kế Nâng cấp cho Phase B Method (`V3.4` — Rút trực tiếp từ Stage 1)

### 3.1 Vì sao thiết kế V3.3 (`C10 + order noise 0.20`) chưa đủ?
Stage 1 & Wave 2 đã chứng minh rõ 3 điểm mù nếu chỉ lấy `C10 (EOSER)` cộng thêm `alg_temp = 0.20`:
1. **`C10 (EOSER)` tự làm tụt độ phủ so với chính `C00`:** Kéo `Pos0 Step` lên sớm (`LLaDA 21.48→10.03`), làm tăng `Rep4%` (`p=0.0025–0.0365`) và khóa `Dream T=1.0` (`22→22` vs `31`).
2. **Thống trị `<eos>` bước 1 (`Frac EOS Argmax = 66%–94%`) + nhiệt độ `T=0.6` giới hạn biên độ mở nhánh trên `LLaDA-Inst`:** Gate M0-B cho thấy `Pos0` vẫn còn `1.46 bits`, nên không cần `ETER` nhân tạo; chỉ cần giải phóng nhiệt độ token (`T=1.0`) hoặc ngăn `<eos>` thống trị bước đầu kết hợp nhiễu thứ tự.
3. **`alg_temp` cố định (`0.20`) không tổng quát giữa các kiến trúc:** Đẩy `92.9%` vị trí trên `Dream` (kéo theo `ΔEOS=+7.33`, `ΔAcc=-3.75%`) nhưng chỉ `9.6%` trên `SDAR`.

### 3.2 Kiến trúc Phương pháp Tinh gọn (`V3.4.1`: Training-Free, Matched-NFE, `i.i.d.` Single-Sample)
Theo phán quyết **Gate M0 (`Outcome M0-B`)**, loại bỏ `ETER` và thiết kế phương pháp Phase B xoay quanh **2 thành phần tinh gọn có nguyên lý rõ ràng** (ablation sạch $2\times 2$ trên `val_unseen` ở cả `T = 0.6` và `T = 1.0`):

1. **Thành phần 1 — State-Aware Stopping (`SAS`, thay cho `EOSER` toàn cục):**
   - Thay vì giảm trọng số `<eos>` mù theo thời gian toàn canvas (làm `pos-0` bị ép commit sớm như `EOSER` và gây chimera/co cụm), chỉ bảo vệ **trạng thái rỗng (`pos-0` / prefix chưa có nội dung tối thiểu)** và mở khóa `<eos>` tự nhiên ngay khi có ít nhất một cụm nội dung hợp lệ (tránh vừa lỗi rỗng như `TAPS`, vừa overshoot như `const05`, vừa co cụm `pos-0` sớm như `EOSER`).
2. **Thành phần 2 — Scale-Normalized Non-Stop Order Exploration (`SN-COE`):**
   - Chuẩn hóa điểm tự tin các vị trí `[MASK]` (non-stop) theo độ lệch chuẩn / IQR nội bộ bước hiện tại (z-score hoặc entropy-targeted temperature $\tau_{\text{pos}}$ sao cho normalized selection entropy đạt mục tiêu ổn định trên mọi model), khắc phục triệt để tình trạng cùng một `alg_temp` quá mạnh trên `Dream` (`92.9%`, `ΔEOS=+7.33`) nhưng quá yếu trên `SDAR` (`9.6%`).
   - *(Đánh giá ở cả `T = 0.6` và `T = 1.0` để tận dụng tương tác `T × Order` đã chứng minh ở Task 5A.)*

### 3.3 Tiêu chí Vượt Cổng B (`Gate B` trên `val_unseen` + `short_suite` trước khi mở `test_unseen`)
Phương pháp ứng viên Phase B chỉ được phép mở `test_unseen` khi đạt đồng thời trên **cả `Dream-7B-Inst` và `LLaDA-8B-Inst`** (ở cùng `NFE` với `C00`/`C10`, `TAPS = off`):
- **Độ phủ (`CovQA`):** `Coverage Recall@8` & `Distinct Groups` vượt rõ rệt **`C10`** (và đạt tối thiểu ngang hoặc vượt **`C00`** ở cùng nhiệt độ cơ sở), với `Per-Draw Accuracy` không tụt quá `-0.03` và `Empty Rate = 0%`.
- **Đa dạng mở (`InfChat`):** Giảm `Mean Pairwise Cosine ↓` và tăng `SymValidPair ↑` so với cả `C00` và `C10`, giữ `Clean Response Rate` không tụt quá `-0.03`.
- **Guardrails cứng:** `Rep-4% < 2.0%` trên cả hai model, `Short-Answer Strict Compliance >= 85%` trên `short_suite (24q)`, và `GeoPPL` (`Mistral-7B-v0.3`) không xấu đi vượt ngưỡng chấp nhận.
- **Chuyển giao Block Diffusion:** Lặp lại hướng tăng độ phủ + bảo toàn Accuracy trên **`LLaDA2.0-mini`** và **`SDAR-8B-Chat-b32`**.
- **Đối chiếu Baseline mạnh 2025–2026 (`Card 3`) & Chuẩn Prompt Phase B/C:**
  - Khóa bắt buộc **`open_prompt_mode = chat_template`** cho mọi Instruct/Chat model (`Dream-7B-Inst`, `LLaDA-8B-Inst`, `LLaDA2.0-mini`, `SDAR-8B-Chat-b32`) trên `INFINITY-CHAT100` & `short_suite` (chạy lại baseline `Control` & `Order-Only` đồng chuẩn `chat_template` ngay trong vòng Phase B để bảng so sánh sạch tuyệt đối).
  - Chạy bù `GeoPPL` (`Mistral-7B-v0.3`, ~30s A100) cho 12 run `Card 1` + `Task 5A/5B` ngay đầu phiên Phase B đầu tiên.
  - So sánh trực diện trên cùng `val_unseen` và cùng **nhiệt độ khớp** với `C00`, `C10 (EOSER)`, `Order-Only (Card 2)`, `DAEDAL` (chạy đúng đồng nhiệt độ `0.6`/`1.0`), tùy chọn 1 dòng cổ điển `origin` (nếu muốn chốt baseline cổ điển trên `val_unseen`), và (nếu Phase B dùng gating theo entropy tiền tố / remasking) `RPD` / `ReMDM-cap`.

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

## 5. Dự toán Ngân sách Colab A100 (`Hiện còn 137.35 CU`, sau khi hoàn tất Stage 1 + Wave 2)

| Giai đoạn tiếp theo | Ước tính giờ A100 | Ước tính CU | Số dư dự kiến còn lại |
| :--- | :---: | :---: | :---: |
| Số dư hiện tại sau Stage 1 + Wave 2 (`Gate M0 + 5A + 5B`) | — | — | **`137.35 CU`** |
| **Phase B:** `Card 1 GeoPPL` (`~30s`) + ablation `SAS + SN-COE` + `Card 3` trên `val_unseen (40q)` + `short_suite (24q)` | ~`2.5 – 3.5` giờ | ~`24 – 34 CU` | ~`103 – 113 CU` |
| **Phase C (`Card 4`):** Confirmatory run 1 lần trên `test_unseen (145q)` + `short_test (30q)` (Full-Canvas + Block Diffusion + AR) | ~`6.5 – 8.5` giờ | ~`62 – 82 CU` | **~`21 – 51 CU` dư dự phòng** |

→ **Kết luận tài nguyên:** Với **`137.35 CU`** còn lại, chúng ta hoàn toàn đủ ngân sách A100 Native BF16 để chạy gọn cả **Phase B** lẫn **Phase C (`test_unseen 145q`)** mà không cần chạm vào Modal free tier.
