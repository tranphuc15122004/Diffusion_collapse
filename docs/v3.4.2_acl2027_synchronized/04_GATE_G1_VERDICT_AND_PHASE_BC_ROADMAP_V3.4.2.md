# 04. Master Roadmap Đã Khóa Thực thi: Gate B1 → Phase B2 → Phase C (`V3.4.2-Final`)

> **Mục tiêu tài liệu:** Khóa **lộ trình thực thi cuối cùng (*Execution-Locked Master Plan*)** nối liền `Wave 0` → **`Gate B1` (Clean Causal Disentanglement)** → **`Phase B2` (`Decoupled Commitment` + Factorial Ablation + Gate B 3 Kịch bản)** → **`Phase C` (Xác nhận ĐỒNG THỜI Mechanism `C3–C5` & Method `C6` + Calibrated Option A)**, kèm **Experiment Ledger**, **thứ tự cắt giảm CU**, và lịch **24 ngày (`2026-12-11 → 2027-01-04 23:59 AoE`)**.

---

## 1. Tóm tắt Đóng Phase A (`Gate G1 + Gate M0-B`)

- **Phán quyết Cổng G1:** **ĐẠT KỊCH BẢN A/B HIỆU CHỈNH** — Khóa nền tảng Phase A (`tag: phase-a-v3.4.1-locked`, `0/145` rò rỉ từ `test_unseen`, `90/90` unit tests PASS, số dư Colab **`137.35 CU`**).
- **Chuyển từ Method-Driven sang Discovery-Driven:** Không khóa trước kết luận của Discovery 3 hay ép giữ `SAS`/`SN-COE` trước khi có kết quả `Gate B1`. Mọi quyết định cấu trúc method đều do dữ liệu `Gate B1` & `Phase B2` dẫn dắt.

---

## 2. Chặng 1B — `Gate B1`: Clean Causal Disentanglement (`13–15/12`, `~6–8 CU`)

`Gate B1` khắc phục triệt để **3 lỗi thiết kế** đã phát hiện ở bản sơ thảo trước khi bấm chạy GPU:

1. **Bù `GeoPPL` (`Mistral-7B-v0.3`, ~30 giây, `< 0.2 CU`):** Hoàn thiện cột fluency cho 12 run mới của `Card 1` + `Task 5A/5B`.
2. **Panel `B1-A` — Clean Token Filtering × Order (KHÔNG phụ thuộc `x0`):**
   - **Vì sao phải tách khỏi `EOSER (C10)` nguyên bản?** Trong [src/ws5_samplers.py](../../src/ws5_samplers.py#L70-L79), `EOSER` nhân $\gamma_t$ dựa trên `x0 == stop_id` (đọc token đã sample), mâu thuẫn ngữ nghĩa với `Strict Select-then-Sample TPP`.
   - **Thiết kế Panel `B1-A`:** Chạy `2×2` **`{LCR, Strict Select-then-Sample TPP} × {Deterministic, Fixed-Scale Plackett–Luce 0.20}`** **KHÔNG có `EOSER` hay `stop_candidates` phụ thuộc `x0`** trên `Dream-Inst` & `LLaDA-Inst` (`val_unseen CovQA`, `K=8`).
   - **Panel `B1-B` (Practical Stopping):** Chạy trên nền stopping **chỉ phụ thuộc phân phối mô hình hoặc trạng thái canvas** (`SAS-Pos0` hoặc phân phối $p(\mathrm{EOS})$, không phụ thuộc token đã sample `x0`; đặt tên tách bạch khỏi `C10` nguyên bản) trên `Dream-Inst`, `LLaDA-Inst` (`CovQA + InfChat`, `K=8`) và `LLaDA2.0-mini` (`CovQA`, `K=8`).
3. **Temperature Factorial 8 Ô Đồng nhất `pre-top-p` trên `LLaDA-Inst` (`CovQA`):**
   - **KHÔNG trộn `post-top-p` cũ với `pre-top-p` mới.** Chạy đầy đủ cả **8 ô $2\times2\times2$** (`T_rank ∈ {0.6, 1.0}` `pre-top-p` × `T_sample ∈ {0.6, 1.0}` `top_p=0.95` × `{Det, Plackett–Luce 0.20}`) ở **`K=8`** trên `LLaDA-Inst` (giữ kết quả legacy làm protocol bridge).
   - Mở rộng lên **`K=32`** cho **lát cắt chính (`Sample × Order` ở `T_rank` cố định)** để kiểm định trực tiếp **prompt-level interaction contrast**:
     $$I_r(q) = \big[R_{r,1,1}(q) - R_{r,1,0}(q)\big] - \big[R_{r,0,1}(q) - R_{r,0,0}(q)\big]$$
4. **Logging Cơ chế (`0` extra NFE):** Ghi **candidate-level acceptance histogram $\hat{a}(B)$** (đủ cả mẫu số bị loại) và **local commitment-set displacement $d_t(S_t, S_t^{\mathrm{det}})$** tại đúng cùng canvas state & candidates.

### Ma trận Diễn giải Kết quả Sau `Gate B1` (Khóa Cơ chế Discovery 3)

| Tín hiệu quan sát tại `Gate B1` | Kết luận khoa học & Quyết định thiết kế Method |
| :--- | :--- |
| `Strict TPP` giải quyết phần lớn coverage gap | `LCR` filtering là nút thắt lớn → chọn **`Strict TPP`** làm nền cho `Decoupled Commitment`. |
| Stochastic order vẫn tạo gain rõ trên `Strict TPP` | Commitment order có đóng góp độc lập ngoài filtering → có cơ sở mạnh cho **`SN-COE`**. |
| `Sample × Order` interaction $I_r(q) > 0$ vẫn tồn tại ở `T_rank` cố định | Xác nhận bổ trợ thực sự giữa token uncertainty và order exploration. |
| Interaction biến mất khi cố định `T_rank` | Gain trước đây chủ yếu đến từ hiệu ứng thang đo ranking → thu hẹp kết luận trung thực theo dữ liệu. |
| Stopping control độc lập `x0` cải thiện trên cả `LCR` & `TPP` | Stopping là nút thắt riêng biệt → thiết kế **`SAS-Pos0 / SAS-Commit`** ở Phase B2. |

---

## 3. Chặng 2 — `Phase B2`: Thiết kế `Decoupled Commitment` & Gate B (`16–19/12`, `~20–28 CU`)

### 3.1 Ba Nguyên lý Thiết kế (Chỉ giữ thành phần có đóng góp được xác nhận)
1. **Token–Position Decoupling:** Nền `Strict TPP` hoặc `LCR` theo kết quả `Gate B1`.
2. **Stop–Content Decoupling (`SAS` — Bỏ hoàn toàn `SAS-Logit` toàn canvas):**
   - **Thử tối thiểu trước:** **`SAS-Pos0`** (chỉ veto `<eos>` tại vị trí `0` — minimal causal control, không bóp méo xác suất token toàn canvas).
   - **Chỉ mở rộng sang `SAS-Commit`** (gating ở mức commitment eligibility) nếu `SAS-Pos0` chưa đủ xử lý premature EOS. Bắt buộc khóa rõ **invariants ngân sách** ($|S_t| = k_t$, $\mathrm{NFE}_{\mathrm{method}} = \mathrm{NFE}_{\mathrm{control}}$, $|\mathcal{M}_{t+1}| = |\mathcal{M}_t| - k_t$), khai báo tường minh cơ chế fallback khi số ô eligible $< k_t$ và báo cáo **fallback activation rate**.
3. **Calibrated Exploration (`SN-COE`):**
   - Dùng z-score/IQR hoặc entropy-targeted $\tau_t$ trên tập eligible non-stop.
   - Đánh giá trên 2 trục tách biệt: **(a) Exploration calibration** (đo **local displacement $d_t$** tại cùng state/candidates xem có đồng đều hơn `Fixed-Scale Plackett–Luce` giữa 4 model không) và **(b) Practical reachability/transferability** (có vượt hoặc ngang tuned fixed-noise bằng 1 bộ siêu tham số dùng chung không).

### 3.2 Factorial Ablation `2×2` & Phân tầng Baseline (`val_unseen 40q + short_suite 24q`, khóa `chat_template`)
- **Factorial Ablation (KHÔNG dùng incremental ablation):** Trên nền token–position đã chọn ở `Gate B1`, chạy đầy đủ `2×2` **`SAS {OFF, ON} × SN-COE {OFF, ON}`** trên `Dream-Inst` & `LLaDA-Inst` (tính trực tiếp interaction $R_{11}-R_{10}-R_{01}+R_{00}$), cộng **1 nhánh leave-one-out** đổi `Strict TPP ↔ LCR` trong full method.
- **Thứ tự ưu tiên Baseline (dựa vào giá trị khoa học cho Core RQ):**
  - **P0 (Bắt buộc):** `C00`, `C10 (EOSER)`, `LCR vs Strict TPP`, `Fixed-Scale Plackett–Luce sweep` (`alg_temp ∈ {0.1, 0.2, 0.5}`), `EGI`, và các ô factorial `SAS × SN-COE`.
  - **P1 (Quan trọng):** `DAEDAL` (đồng nhiệt độ, báo `Mean NFE`), `origin`, `AR Base/Inst`, `TAPS` (case study đã có).
  - **P2/P3 (Tùy chọn — CHỈ chạy sau Phase C nếu dư `>= 20 CU` & thời gian):** `ReMDM-cap`, `Self-Repulsive (SR)`, `Method + SR`, `native block sampler parity`.

### 3.3 Cây Quyết định 3 Kịch bản tại `Gate B` (và Pre-Registration Lock)
Trên `val_unseen (n=20)`, dùng **point estimate `ΔAcc >= -0.03`** + CI minh bạch (KHÔNG dùng `ci_low >= -0.03` làm hard gate ở `n=20` để tránh loại oan do thiếu power):
- **Kịch bản A — Strong Method:** `CovQA` vượt `C10` & `>= C00`, `InfChat` cải thiện `Cosine`/`SVP`, `Empty=0%`, `Rep4<2.0%`, `ShortComp>=85%`, `ΔAcc >= -0.03`, transfer dương sang `LLaDA2`/`SDAR` → **Chạy Phase C đầy đủ (Mechanism + Full Method)**.
- **Kịch bản B — Partial Mitigation:** Mechanism rõ nhưng method chỉ hiệu quả trong một số điều kiện/kiến trúc → **Thu hẹp claim method trung thực, vẫn chạy Phase C xác nhận cơ chế & điều kiện hiệu quả**.
- **Kịch bản C — Method Fails:** `SAS`/`SN-COE` không tạo gain vững → **DỪNG tuning vô hạn**; chuyển trọng tâm sang bài **Empirical & Mechanistic Analysis** xuất sắc cho Special Theme ACL 2027.
- **Pre-Registration Lock trước khi mở `test_unseen`:** Khóa cứng (1) 1 cấu hình Method duy nhất, (2) **Strongest Validation Comparator** theo quy tắc định trước (coverage cao nhất trong các baseline đạt guardrails), (3) các **Holm-Bonferroni families**, và (4) **cặp Judge Option A đã calibrate xong**.

---

## 4. Chặng 3 — `Phase C`: Confirmatory Study cho CẢ Mechanism & Method (`20–29/12`, `~60–75 CU`)

Mở duy nhất 1 lần **`test_unseen (95 CovQA + 50 InfChat)` + `short_test_30.jsonl (30q)`**:

### 4.1 Ma trận Held-Out Bắt buộc (`C3–C6`)

| Claim | Đối chứng Held-Out Bắt buộc trên `test_unseen` | Phạm vi tối thiểu |
| :---: | :--- | :--- |
| **`C3`** | Matched-temperature `Base dLLM` vs `Base AR` | Ít nhất 1 cặp (`LLaDA-Base vs Llama-Base`, `T=0.6 & 1.0`) |
| **`C4`** | `C00` vs `C10 (EOSER)` kèm trajectory diagnostics (`earliest/boundary EOS`, `Pos0`, `Rep4`) | `Dream-Inst` & `LLaDA-Inst` |
| **`C5a`** | `LCR` vs `Strict TPP` × `{Det, Stoch}` | `LLaDA-Inst` (`CovQA`) |
| **`C5b`** | `Sample Temp × Order` ở **`T_rank` cố định** (xác nhận prompt-level $I_r(q)$) | `LLaDA-Inst` (`CovQA`) |
| **`C5c`** | Controlled default vs stochastic order trên Block Diffusion | `LLaDA2.0-mini` & `SDAR-8B-Chat-b32` |
| **`C6`** | `Decoupled Commitment` vs **`C00`**, **`Strongest Validation Comparator`**, các P0/P1 baselines & core ablations | `Dream-Inst`, `LLaDA-Inst`, `LLaDA2`, `SDAR` + `AR Twins` |

### 4.2 Tiêu chuẩn Thành công Đồng thời (*Joint Success Criterion*) & Phân tầng Thống kê
- **2 Primary Comparisons (khóa trước):** (1) `Method vs C00` và (2) `Method vs Strongest Validation Comparator`.
- **Joint Success Criterion trên `CovQA (95q)`:** Phải đạt đồng thời **$\Delta\mathrm{Recall@8} > 0$** (`p_holm < 0.05`) **VÀ** **paired bootstrap $\mathrm{CI}_{\mathrm{lower}}(\Delta\mathrm{Accuracy}) \ge -0.03$** (tính trước statistical power của NI bằng variance thực tế từ `Gate B1/B2`).
- **Key Secondary (`Equal-Hit Rarefaction`):** Bắt buộc báo cáo cả **$N_{\mathrm{common}}$** lẫn **$N_{\mathrm{informative}} = |\{q: \min(h_A, h_B) \ge 2\}|$** + phân phối $m_q$.
- **Quality & Efficiency:** `Rep4 < 2.0%`, `ShortComp >= 85%` (`short_test 30q`), `GeoPPL`, `Mean NFE` + **wall-clock runtime**.

### 4.3 `Card 5 Option A` — Early Calibration & Provenance Check (`13–29/12`)
- **Hiệu chuẩn SỚM (`13–18/12`, song song `Gate B1/Phase B2`, TRƯỚC khi mở `test_unseen`):**
  1. Xác nhận API provider, model revision, quantization (70B), chi phí và decoding settings cố định cho 2 Judges.
  2. Kiểm tra **annotation provenance** của dữ liệu công khai NoveltyBench: nếu là **pairwise equivalence labels** thì báo cáo `Accuracy / F1 / Precision / Recall`; chỉ báo cáo `ARI` khi có **complete human partitions** thực sự.
  3. Chạy `12/12` adversarial regression test + **shuffled-response-order ARI** trên tập con.
- **Chạy Audit trên `test_unseen (23–29/12)`:** Báo cáo 3 embedders (`BGE-M3`, `E5-large-v2`, `Contriever`) + `DeBERTa` NLI-Ideas + 2 Judges (`NoveltyBench-style protocol`) + disagreement cases + **công khai 100% JSONL `test_unseen`** và Qualitative Trajectory Case Studies.

---

## 5. Experiment Ledger, Thứ tự Cắt giảm CU & Lịch 24 Ngày (`137.35 CU`)

### 5.1 Experiment Ledger (Đo throughput & CU thực tế ở pilot trước khi scale)

| ID | Nội dung | Model | Split / Task | `K` | `NFE` | Số cấu hình | Ưu tiên | Dự kiến CU |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | `GeoPPL` backfill (`Mistral-7B-v0.3`) | Card 1 + 5A/5B | `val_unseen` | 8 | — | 12+ runs | **P0** | `< 0.2` |
| **`B1-A`** | Clean `LCR vs Strict TPP × {Det, Stoch}` (no `x0`-EOSER) | `Dream`, `LLaDA` | `CovQA val` | 8 | 32 | 4 / model | **P0** | `~1.5` *(pilot)* |
| **`B1-B`** | Practical stopping (`SAS-Pos0` / dist-based) | `Dream`, `LLaDA`, `LLaDA2` | `CovQA+Inf val` | 8 | 32/64 | 2–4 / model | **P0** | `~2.5` *(pilot)* |
| **`B1-T`** | 8-cell uniform `pre-top-p` `T_rank × T_sample × Order` (+ `K=32` fixed-rank slice) | `LLaDA-Inst` | `CovQA val` | 8 / 32 | 32 | 8 (`K=8`) + 4 (`K=32`) | **P0** | `~2.5–3.5` *(pilot)* |
| **`B2-A`** | `SAS-Pos0/Commit` + `SN-COE` factorial `2×2` + leave-one-out | `Dream`, `LLaDA` | `val + short` (`chat_template`) | 8 | 32/64 | 5 / model × 2 T | **P0** | `~12–16` |
| **`B2-B`** | P0/P1 baselines (`Fixed Plackett–Luce`, `EGI`, `DAEDAL`, `origin`) + Block transfer | `Dream`, `LLaDA`, `LLaDA2`, `SDAR` | `val + short` (`chat_template`) | 8 | 32/64 | Sàng lọc | **P0/P1** | `~8–12` |
| **`C3–C5`** | Held-out Mechanism (`Base pair`, `C00/C10`, `LCR/TPP`, fixed-rank `T×Order`, Block) | `LLaDA`, `Dream`, `Base`, `LLaDA2`, `SDAR` | `test_unseen 145q` | 8 | 32/64 | Khóa từ `Gate B1` | **P0** | `~22–28` |
| **`C6`** | Held-out Method + Core Ablations + Strongest Comparators + `AR` + `K=32` slice | 4 dLLMs + 2 AR | `test_unseen 145q + short 30q` | 8 / 32 | 32/64 | Khóa tại `Gate B` | **P0** | `~38–47` |
| **`P2`** | Optional: `SR`, `Method+SR`, `ReMDM-cap`, `native block parity` | `Dream`/`LLaDA`/Block | `val` / `test` | 8 | 32/64 | Tùy chọn | **P2** | Chỉ khi dư `>= 20 CU` |
| **Tổng** | **Quỹ hiện có: `137.35 CU`** | — | — | — | — | — | — | **`~86–111 CU` (đệm `~26–51 CU`)** |

### 5.2 Thứ tự Cắt giảm Bắt buộc nếu Thiếu CU / Thời gian
- **Cắt trước (theo thứ tự 1 → 5):** (1) `Method + SR` → (2) `SR` & `ReMDM-cap` → (3) Mở rộng `K=32` trên mọi comparator → (4) Cặp `Base` thứ hai ở Phase C → (5) Baseline P1 phụ trên toàn bộ tasks.
- **TUYỆT ĐỐI KHÔNG CẮT:** `Gate B1` clean factorial (`B1-A`, `B1-T`), Held-out mechanistic contrasts (`C3–C5`), và Joint Success Criterion (`ΔRecall@8` + Accuracy NI + core factorial ablation).

### 5.3 Lịch Thực thi Song song (`2026-12-11 → 2027-01-04 23:59 AoE`)

| Giai đoạn | Thời gian | Hoạt động song song (Audit & Manuscript) |
| :--- | :---: | :--- |
| **Wave 0 — Technical Hardening (`0 CU`)** | **11–12/12** | Bắt đầu khung `§1 Intro`, `§2 Related Work`, kiểm tra điều kiện **Designated Service Contributor (DSC)** của đồng tác giả. |
| **Gate B1 — Mechanistic Discovery (`~6–8 CU`)** | **13–15/12** | Bắt đầu **calibrate 2 Judges Option A** trên NoveltyBench + viết `§3 Formalization & Protocol` + phần Phase A của `§4`. |
| **Phase B2 — `Decoupled Commitment` (`~20–28 CU`)** | **16–19/12** | Hoàn tất **calibrate & khóa Option A Judges**; viết `§4.3` (Gate B1) & `§5` (Method); **Pre-Registration Lock** cho Phase C. |
| **Phase C — Confirmatory (`~60–75 CU`)** | **20–27/12** | Chạy `Option A` Audit song song từ `23/12`; hoàn thiện bảng & hình `§6`, Appendix, Qualitative Trajectories. |
| **Final Polish, Reproducibility & Submission** | **28/12–04/01 AoE** | Rà soát thống kê, Non-Inferiority CI, công khai JSONL bundle, ACL Checklist, nộp trước `2027-01-04 23:59 AoE` (`05/01 18:59 ICT`). |
