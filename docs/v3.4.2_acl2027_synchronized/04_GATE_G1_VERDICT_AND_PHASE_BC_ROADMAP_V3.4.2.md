# 04. Phán quyết Cổng G1, Lộ trình Phase B 2 Giai đoạn & Phase C Option A (`V3.4.2`)

> **Mục tiêu tài liệu:** Ghi nhận phán quyết **Gate G1 (`Calibrated Scenario A/B`)** & **Gate M0 (`Outcome M0-B`)**, chốt lộ trình **Phase B 2 giai đoạn (`Gate B1 Micro-Disentanglement` → `Gate B2 SAS+SN-COE & Baseline 3 Tầng`)**, quy tắc sàng lọc tiết kiệm CU cho **Phase C (`Card 4` + `Card 5 Option A LOCKED`)**, cân đối ngân sách **`137.35 CU`**, và lịch thực thi **24 ngày (`2026-12-11 → 2027-01-04 23:59 AoE`)**.

---

## 1. Tóm tắt Đóng Phase A (`Gate G1 + Gate M0-B`)

- **Phán quyết Cổng G1:** **ĐẠT KỊCH BẢN A/B HIỆU CHỈNH** — Đóng hoàn toàn Phase A (`tag: phase-a-v3.4.1-locked`), đủ cơ sở chuyển sang Phase B trên `val_unseen (40q)` + `short_suite (24q)` với **`0 / 145` rò rỉ từ `test_unseen`**.
- **Kết luận Gate M0 (`Outcome M0-B`):** Đã bác bỏ giả thuyết *"Step-1 Pos0 Entropy Collapse"* (`LLaDA-Inst T=0.6 Pos0 = 1.46 bits`, ngang `SDAR 1.47` và `Dream-Base 1.48`), loại bỏ `ETER`, và chứng minh tương tác **`T × Order`** (`Task 5A`: `LLaDA T=1.0 × Order-Only` bật **`K=32: 22 → 37 → 48`**, `ΔFirst EOS = -0.44`) cùng chuyển giao sang Block Diffusion (`LLaDA2.0-mini`: `CovQA K=32: 17→24`, `InfChat SVP: 0.132→0.175, p=0.0176`).

---

## 2. Lộ trình Phase B Hợp nhất (`val_unseen 40q` + `short_suite 24q`)

Phase B trong `V3.4.2` được chia thành **2 cổng nối tiếp (`Gate B1 → Gate B2`)** để giải quyết dứt điểm mọi confound cơ chế trước khi khóa thiết kế cuối:

### 2.1 Giai đoạn B1 — Micro-Disentanglement & `GeoPPL` Backfill (`~5–7 CU`, chạy đầu tiên)

1. **`GeoPPL` Backfill (~30s A100, `< 0.2 CU`):** Chạy `Mistral-7B-v0.3` cho 12 run mới của `Card 1` + `Task 5A/5B` để lấp đầy bảng fluency Phase A.
2. **Ma trận `2×2` Tách `LCR` vs `TPP` (`val_unseen`, `K=8`):**
   - Chạy `{LCR (maskgit_plus), TPP (max_prob)} × {Deterministic, SN-COE / Order-Only}` (trên cùng quy tắc dừng sạch `C10`/`SAS`, cùng `T`, `top_p=0.95`, `NFE=32/64`) trên **`Dream-7B-Inst`** & **`LLaDA-8B-Inst`** (`CovQA + InfChat`), và **`LLaDA2.0-mini`** (`CovQA`).
   - **Quy tắc quyết định Gate B1:**
     - *Trường hợp 1 (`TPP` cải thiện đáng kể mà không đánh đổi `ShortComp`/`Acc`, và `SN-COE` vẫn cộng thêm gain trên nền `TPP`):* Đặt **`SAS + SN-COE`** trên nền **`TPP`** (gỡ rối sạch cả token filtering lẫn order lock-in).
     - *Trường hợp 2 (`TPP` và `LCR` ngang nhau hoặc `TPP` nhạy hơn với `<eos>` noise):* Giữ nền **`LCR` (`maskgit_plus`)** hoặc báo cáo song song cả 2 chế độ, đồng thời ghi nhận định lượng mức độ đóng góp riêng của `TPP` vs `Order`.
3. **Tách Nhiệt độ `T_rank` vs `T_sample` (`~0.5–1.0 CU`):**
   - Trên `LLaDA-8B-Inst` (`CovQA val_unseen`, `K=8` & `K=32`), chạy **`T_rank = 0.6` cố định, `T_sample = 1.0`** với cả `Det` và `Order-Only (0.20)`, đối chiếu trực tiếp với `Card 1 T=0.6` (`T_rank=T_sample=0.6`) và `Task 5A` (`T_rank=T_sample=1.0`).
   - Cho phép phân tách rõ: bao nhiêu phần trong cú nhảy `22 → 48` đến từ **độ rộng phân phối token (`T_sample`)** và bao nhiêu phần đến từ **làm phẳng điểm xếp hạng (`T_rank`)**.

### 2.2 Giai đoạn B2 — Thiết kế `SAS + SN-COE` & Sàng lọc Baseline 3 Tầng (`~28–36 CU`)

#### A. Thiết kế Gỡ rối Tối giản (`Training-Free, Matched-NFE, i.i.d. Single-Sample`)
Xoay quanh nguyên lý **Confidence-Role Entanglement**, phương pháp Phase B gồm đúng 2 thành phần tinh gọn (ablation sạch `2×2`: `Baseline`, `SAS only`, `SN-COE only`, `SAS + SN-COE` ở cả `T=0.6` và `T=1.0`):

1. **Thành phần 1 — State-Aware Stopping (`SAS`, thay thế `EOSER` toàn cục):**
   - **Vấn đề của `EOSER`:** Giảm confidence `<eos>` theo bước $t$ trên toàn canvas $\Rightarrow$ ép `Pos0` commit quá sớm (`21.48 → 10.03`), làm tăng `Rep4%` và khóa cứng `Dream T=1.0`.
   - **Cơ chế `SAS`:** Tách biệt điều kiện dừng khỏi cuộc đua confidence trước khi nội dung hình thành:
     - **Bảo vệ tiền tố/rỗng (*Prefix Readiness Gate*):** Khi vị trí `0` chưa được mở khóa hoặc số token nội dung non-stop đã mở khóa liên tiếp ở đầu câu trả lời nhỏ hơn ngưỡng tối thiểu $m_{\min}$ (ví dụ `pos 0` luôn veto `<eos>`, và `<eos>` chỉ được phép mở khóa tự nhiên khi đã có ít nhất một cụm nội dung tối thiểu — tùy chọn kiểm tra trên `val_unseen`), chặn dứt điểm sập rỗng `pos-0` và `First EOS < Pos0`.
     - **Mở khóa `<eos>` tự nhiên (*Natural Termination Release*):** Ngay sau khi nội dung tối thiểu đã hiện diện, **KHÔNG** ép giảm $\gamma_t$ mù quáng lên `<eos>` toàn canvas như `EOSER` hay chặn cứng `eos35`, cho phép mô hình tự kết thúc gọn gàng theo đúng ràng buộc độ dài (`ShortComp >= 0.85`).
2. **Thành phần 2 — Scale-Normalized Non-Stop Order Exploration (`SN-COE`):**
   - **Vấn đề của fixed `alg_temp = 0.20` (`OSE`-style Plackett–Luce):** Biên độ điểm $c_i$ khác nhau rất lớn giữa `Dream`, `LLaDA`, `LLaDA2`, `SDAR` (`frac_changed`: `92.9%` vs `9.6%`).
   - **Cơ chế `SN-COE`:** Tại mỗi bước trên tập vị trí non-stop đang `[MASK]`, chuẩn hóa điểm $c_i$ nội bộ bước hiện tại (theo z-score / IQR hoặc tìm nhiệt độ hiệu dụng $\tau_{\text{pos}}(t)$ bằng bisection 0-cost sao cho normalized selection entropy $H_{\pi}(t)/\log|M_t|$ bám đúng mục tiêu $H^* \in (0, 1)$, kết hợp lịch trình giảm dần `high_to_low` hoặc constant đã kiểm chứng ở `WS-2d`), bảo toàn `<eos>` top-k sau cổng `SAS` (hoặc trên nền `TPP` theo kết quả `Gate B1`). Nhờ đó, **một tham số duy nhất** tạo mức xê dịch vị trí đồng đều trên cả Full-Canvas lẫn Block Diffusion mà không cần tuning riêng từng kiến trúc.

#### B. Hệ thống Baseline 3 Tầng (`Card 3` — Chuẩn `chat_template` cho toàn bộ Open-Ended & Short)
- **Tầng 1 — Đối thủ trực tiếp cùng phạm vi (*Fixed-Weight, Training-Free, `i.i.d.`, Matched-NFE*):**
  `C00` (Default `maskgit_plus`), **`origin`** (Random unmasking MDLM), `EOSER (C10)`, `TAPS (C01)` & `C11`, **`Order-Only / OSE-style Plackett–Luce sweep`**, **`TPP`**, **`EGI`**, `DAEDAL` (đồng nhiệt độ `0.6`/`1.0`, ghi rõ `Mean NFE`), **`ReMDM-cap`** (`arXiv:2503.00307`, cùng `NFE`), và **`SAS + SN-COE`** (+ ablation `SAS only`, `SN-COE only`).
- **Tầng 2 — Đối thủ nới lỏng phạm vi (*Relaxed-Scope: Non-`i.i.d.` & AR Anchors*, tách `\midrule` riêng):**
  **`Self-Repulsive Sampling (SR)`** (`arXiv:2609.39560`, coupled `K=8` batch peer-commitment logit penalty), **`SAS + SN-COE + SR`** (kiểm chứng tính trực giao cộng dồn), và **`AR Twins`** (`Qwen2.5-7B-Inst`, `Llama-3.1-8B-Inst`) ở cả `T=0.6` và `T=1.0`.
- **Tầng 3 — Ngoài phạm vi (*Conceptual Comparison trong `§2 Related Work`*):**
  `Rainbow Padding`, `VoidPadding`, `CJ-GRPO`/`JustGRPO` (training-time); `Verbalized Sampling` (không vừa 8 đáp án đầy đủ trong `L=64/128`); `Fork-First Sampling (FFS)` (đòi biết trước thuộc tính fork); `IMH` / `SAKE` (không khớp NFE / cần Gram state ngoài).

#### C. Tiêu chí Vượt Cổng B (`Gate B` trên `val_unseen` + `short_suite` trước khi mở `test_unseen`)
Phương pháp `SAS + SN-COE` chỉ được phép mở `test_unseen (145q)` khi đạt **tất cả** điều kiện sau ở cùng `NFE`:
1. **Phải thắng rõ trên Full-Canvas (`Dream-7B-Inst` & `LLaDA-8B-Inst`):**
   - `CovQA`: `Coverage Recall@8` & `Distinct Groups` vượt rõ `C10`, tối thiểu ngang/vượt `C00` ở cùng nhiệt độ, `Empty Rate = 0%`, và `Per-Draw Accuracy` thỏa **Non-Inferiority `ci_low >= -0.03`**.
   - `InfChat` (`chat_template`): Giảm `Mean Pairwise Cosine ↓` và tăng `SymValidPair ↑` so với cả `C00` và `C10` (`Clean%` tụt không quá `-0.03`).
2. **Guardrails an toàn cứng:** `Rep-4% < 2.0%`, `Short-Answer Strict Compliance >= 85%` trên `short_suite (24q)`, `GeoPPL` (`Mistral-7B-v0.3`) không suy giảm bất thường.
3. **Chuyển giao Block Diffusion (`LLaDA2.0-mini` & `SDAR-8B-Chat-b32`):** Lặp lại xu hướng tăng coverage/SVP mà bảo toàn Accuracy (`>= -0.03`) và không đòi tuning lại tham số từ đầu.
4. **Hơn fixed-noise `OSE`-style:** Đạt biên chất lượng–coverage tốt hơn sweep `alg_temp` cố định xuyên kiến trúc.

---

## 3. Lộ trình Phase C — Confirmatory Study & Kiểm toán Độc lập (`Card 4 + Card 5 Option A`)

### 3.1 Giả thuyết Tiền đăng ký cho Phase C (*6 Confirmatory Hypotheses `H1–H6`*)
- **`H1`:** Trên `test_unseen (95 CovQA + 50 InfChat)`, `SAS + SN-COE` làm tăng `Coverage Recall@8` và `SymValidPair` một cách có ý nghĩa thống kê (`p_holm < 0.05`) so với `C00`, `C10 (EOSER)`, và `OSE`-style fixed noise.
- **`H2`:** Lợi ích `CovQA` vẫn tồn tại dương sau khi kiểm soát số lượt đúng bằng **Prompt-Matched Equal-Hit Rarefaction** (loại trừ khả năng gain chỉ đến từ tăng hit).
- **`H3`:** Lợi ích khám phá không đến từ riêng token filtering (`TPP`) hay từ việc phình độ dài / phá short compliance (`ShortComp >= 85%`, `Rep4 < 2.0%`).
- **`H4`:** Hiện tượng Lock-In và hiệu quả gỡ rối xuất hiện trên cả **Full-Canvas (`Dream`, `LLaDA`)** lẫn **Block Diffusion (`LLaDA2.0-mini`, `SDAR-8B-Chat-b32`)**.
- **`H5` (`Option A`):** Sự gia tăng đa dạng trên `INFINITY-CHAT100` được xác nhận đồng thuận bởi **2 Strong LLM Judges độc lập chuẩn `NoveltyBench v1.1`** (`distinct_k` & `utility_k`, đều vượt `12/12` gate) + `3` embedders + `DeBERTa` NLI-Ideas.
- **`H6`:** `Per-Draw Accuracy` giữ trong biên **Non-Inferiority $\delta_{\text{NI}} = -0.03$** ở cùng `NFE`; khi ghép với batch repulsion (`SAS + SN-COE + SR`), độ phủ tiếp tục tăng cộng dồn.

### 3.2 Quy tắc Sàng lọc Tiết kiệm CU cho `Card 4` (`test_unseen 145q` + `short_test 30q`)
Thay vì chạy mù toàn bộ ~12 cấu hình trên `145q` (sẽ ngốn `88+ CU` và siết đệm dự phòng), `Phase B` đóng vai trò **vòng sàng lọc chính thức**:
- **Full-Canvas (`Dream-7B-Inst` & `LLaDA-8B-Inst`, `K=8` bảng chính + `K=32` lát cắt `CovQA`):**
  - *Luôn giữ:* `C00`, `C10 (EOSER)`, `Order-Only (OSE-style)`, `DAEDAL`, **`SAS + SN-COE`**, **`Self-Repulsive (SR)`**, **`SAS + SN-COE + SR`**, và `AR Twins` (`Qwen`, `Llama` ở `T=0.6` & `T=1.0`).
  - *Thăng hạng chọn lọc từ `Card 3` Phase B:* Đại diện mạnh nhất trong nhóm `{origin, TPP, EGI, ReMDM-cap}` (hoặc tối đa 2 đại diện cạnh tranh nhất tùy kết quả `val_unseen`).
- **Block Diffusion (`LLaDA2.0-mini` & `SDAR-8B-Chat-b32`):** `Control` vs `Order-Only` vs **`SAS + SN-COE`** (đồng chuẩn `chat_template`) trên `95 CovQA`, `50 InfChat`, và `30 short_test`.

### 3.3 `Card 5` — `Option A LOCKED` (Zero Human Table, 100% Verifiable Multi-Judge Audit)

> [!NOTE]
> **Quyết định đã chốt (`2026-12-11`):** Khóa **`Option A`** làm giao thức kiểm toán chính thức cho bản nộp ARR `2027-01-04`. Không đưa bảng Human Eval thuê ngoài nhằm loại bỏ hoàn toàn rủi ro annotator spam / AI-spam và nghi ngờ tự vẽ số; thay bằng **4 chân kiềng tái lập 100% bằng code**. *(Option B — External Blind Human Audit có 15% gold traps — được lưu dự phòng như tùy chọn bổ sung cho bản camera-ready nếu reviewer yêu cầu.)*

1. **Chân kiềng 1 — `3` Họ Embedder Độc lập:** `BAAI/bge-m3`, `intfloat/e5-large-v2`, `facebook/contriever` trên `INFINITY-CHAT100 (50q)` kèm Spearman rank correlation giữa các họ.
2. **Chân kiềng 2 — `DeBERTa-v3-large` NLI:** Đo `NLI-Distinct Idea Clusters` trên `InfChat (50q)` và kiểm tra synonym chưa khớp trên `CovQA (95q)`.
3. **Chân kiềng 3 — `2` Strong LLM Judges Độc lập theo chuẩn `NoveltyBench v1.1`:**
   - Gồm **1 Open-Weight 70B (`Qwen2.5-72B-Instruct` hoặc `Llama-3.3-70B-Instruct`) + 1 Frontier API (`GPT-4o` / `Gemini`)**.
   - Cả hai đều phải pass **`12/12` adversarial sanity gate** (sửa triệt để mức `9/12` của `Mistral-7B` ở `E6 V2`).
   - Chấm trên **100% `test_unseen InfChat (50q)`** cho các hệ thống chính (`C00`, `C10`, `DAEDAL`, `SAS+SN-COE`, `SR`, `AR`) để xuất `distinct_k`, `utility_k`, và **Cross-Judge ARI / Spearman**.
4. **Chân kiềng 4 — Minh bạch Tuyệt đối:** Công khai **100% file JSONL đầu ra của `test_unseen`** + **Qualitative Trajectory Case Studies** trong `§7` & Appendix (trình bày nguyên văn các valid modes bị `C00`/`C10` bỏ lỡ và bước trajectory cụ thể mà `SAS + SN-COE` đã mở lại được).

---

## 4. Dự toán Ngân sách `137.35 CU` & Lịch 24 Ngày (`11/12 → 04/01 AoE`)

| Giai đoạn | Nội dung chính | Chi phí dự kiến (`CU`) | Số dư dự kiến | Mốc thời gian |
| :--- | :--- | :---: | :---: | :---: |
| **Hiện tại** | Phase A `V3.4.1` đã khóa (`90/90` tests, `0` leak) | — | **`137.35 CU`** | `2026-12-11` |
| **Wave 0 (`0 CU`)** | Fix `LockIn` guard + `EOS<Pos0`, Non-Inferiority `stats.py`, `DeBERTa` Stage 1, khóa `short_test_30.jsonl` | `0 CU` *(Local)* | **`137.35 CU`** | `11/12` |
| **Wave 1 (`Gate B1`)** | `Card 1 GeoPPL` (~30s) + `LCR vs TPP` (`2×2`) + `T_rank=0.6, T_sample=1.0` | `~5 – 7 CU` | **`~130 – 132 CU`** | `12/12 – 13/12` |
| **Wave 2 (`Phase B / Gate B2`)** | Code & ablation `SAS + SN-COE` + **Baseline 3 Tầng (`Card 3`)** (`chat_template` `val_unseen + short_suite`) + pass `Gate B` | `~28 – 36 CU` | **`~94 – 104 CU`** | `14/12 – 17/12` |
| **Wave 3a (`Phase C / Card 4`)** | Mở 1 lần `test_unseen (145q)` + `short_test (30q)` với bộ comparator đã sàng lọc | `~58 – 74 CU` | **`~20 – 46 CU` đệm** | `18/12 – 23/12` |
| **Wave 3b (`Card 5 Option A`)** | Chạy `2` Strong `NoveltyBench v1.1` Judges (`12/12` gate) + NLI + 3 embedders + Qualitative Trajectory Cases | `0 CU` *(API/CPU)* | **`~20 – 46 CU` đệm** | `24/12 – 28/12` |
| **Manuscript & Final QA** | Viết đầy đủ `§1–§8` + Figures + Non-Inferiority CI + ACL Checklist + **Xác nhận điều kiện Designated Service Contributor (quy định 08/12/2026)** | `0 CU` | **`~20 – 46 CU` đệm** | `29/12 – 04/01 AoE` |
