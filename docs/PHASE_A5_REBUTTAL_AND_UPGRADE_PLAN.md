# Phản biện Chuyên môn Đánh giá Scope V3 & Kế hoạch Cải tiến Phase A (`Phase A.5+ / Gate 4B`)

> **Hội nghị mục tiêu:** ACL 2027 Main Conference — Special Theme Track (*Homogenization and Knowledge Collapse in LLMs*)
> **Trạng thái:** **HOÀN TẤT (`2026-12-02`) — GATE 4B ĐÃ CHỐT: Scenario A/B (Strong Conditional GO) → [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md)**
> **Tài liệu liên quan:** [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md) | [PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md) | [PHASE_A5_REVALIDATION_REPORT.md](PHASE_A5_REVALIDATION_REPORT.md) | [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md)
> **Nguyên tắc bất di bất dịch:** Giữ nguyên `data/frozen/` (`445q`, `seed=42`), giữ chặt trục **Special Theme ACL 2027 (*Homogenization & Knowledge Collapse*)**, không mở rộng thành "Phase A.6 vô tận".

---

## PHẦN I — PHẢN BIỆN CHUYÊN MÔN ĐỐI VỚI BẢN ĐÁNH GIÁ SCOPE V3

Bản đánh giá ngoài đối với `PROBLEM_SCOPE_V3.md` có chất lượng cao (tương đương góc nhìn Area Chair / Senior Reviewer ở ACL/ICML). Sau khi kiểm chứng độc lập bằng tìm kiếm literature 2025–2026, đọc trực tiếp mã nguồn ([llada_sampler.py](../src/llada_sampler.py), [fluency.py](../src/metrics/fluency.py)) và đối chiếu JSON thực nghiệm ([phase_a5_eval.json](../results/phase_a5/phase_a5_eval.json)), chúng tôi phân loại phản hồi thành **3 nhóm rành mạch**: **(A) Chấp nhận tuyệt đối & sửa ngay**, **(B) Phản biện lại bằng bằng chứng mã nguồn/dữ liệu**, và **(C) Giới hạn phạm vi để không lệch Special Theme ACL 2027**.

---

### A. 6 Điểm Tiếp thu Tuyệt đối (Đã xác minh là chính xác)

1. **Cảnh báo cạnh tranh Novelty với loạt nghiên cứu 2025–2026 là hoàn toàn có cơ sở:**
   Kiểm chứng thực tế xác nhận toàn bộ 9 bài báo phản biện nêu ra đều tồn tại và có giao thoa trực tiếp nếu ta giữ nguyên cách đặt vấn đề V3:
   - *Rainbow Padding* (ICLR 2026, `arXiv:2510.03680`): đã phân tích trực tiếp `<eos>` overflow, hiệu ứng canvas dài → câu trả lời ngắn, và lan truyền EOS ngược trên Dream & LLaDA (giải bằng fine-tuning LoRA với đa token padding).
   - *The Flexibility Trap* (ICML 2026), *Low-Confidence Remasking Traps Flexibility* (`arXiv:2609.34509`, 09/2026), *Who Gets Unmasked?* (`arXiv:2610.24795`, 10/2026), *Is Your Diffusion Sampler Actually Correct?* (ICML 2026), *Re-evaluating Confidence Remasking* (`arXiv:2606.12232`, NeurIPS 2026 / ICML'26W): đều đã đánh trực diện vào sai lệch do sampler (LCR token-filtering bias, peeking bias, thu hẹp rollout diversity, sự sụp đổ khi remask).
   - *Cập nhật quét arXiv bổ sung (`12/2026`, xem [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md)):* đã tích hợp thêm cụm 8 bài mới gồm **`TAPS`** (`arXiv:2601.22629`, NeurIPS 2026), **`EOSER`** (`arXiv:2509.23924`), **`Locally Confident, Globally Stuck`** (`arXiv:2604.00375`, COLM 2026), **`SAKE`** (`arXiv:2608.00024`), **`Self-Repulsive Sampling (SR)`** (`arXiv:2609.39560`), **`Fork-dLLM`** (`arXiv:2609.39859`), **`Reliable Parallel Decoding (RPD)`** (`arXiv:2609.36452`), **`VoidPadding`** (`arXiv:2606.17999`) và 4 bài Homogenization trên AR (`2508.01491`, `2510.04226`, `2601.06116`, `2604.16027`).
   - *DAEDAL* (ICLR 2026), *Survival-Guided Length Control* (EMNLP 2026), *LR-DLLM* (`arXiv:2602.07546`, 02/2026): đều là phương pháp **training-free** điều chỉnh độ dài / kiểm soát EOS.
   - **Hành động:** Không được claim EOS flood hay confidence-induced diversity drop là phát hiện mới đầu tiên; phải cập nhật toàn bộ bảng Related Work 2026 và tái định vị mũi nhọn vào khoảng trống mà các bài trên chưa giải quyết.

2. **Câu hỏi H1 (Truncation-mediated) vs H2 (Direct Semantic Homogenization) là nút thắt sống còn:**
   Hiện tại `Dream entropy (OFF, OFF)` có `ActLen = 12.8` (`Trunc = 80.8%`), trong khi `(ON, ON)` có `ActLen = 126.2`. Nếu không đo `Valid-Only VS_0.5` (cố định cỡ mẫu $m$) và `Length-Matched VS_0.5`, reviewer Special Theme có thể bác bỏ toàn bộ luận điểm homogenization chỉ với một câu: *"Đây là ảo giác đo lường do cắt cụt, không phải homogenization thực chất."*

3. **Bắt đúng lỗi mâu thuẫn PPL & cách đặt tên metric:**
   - [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md) (mục Gate B) yêu cầu giảm PPL `-15%` đến `-30%` so với `(ON, ON)` (vốn đang ở mức `4.79–5.31` do bị lặp kéo tụt!), mâu thuẫn trực tiếp với [PROBLEM_SCOPE_V3.md](PROBLEM_SCOPE_V3.md) (vùng sạch `8.0–14.0`).
   - [src/metrics/fluency.py](../src/metrics/fluency.py) (`summarize_corpus_ppl_from_nlls`) thực chất tính $\exp(\text{mean}(\text{per\_question\_nlls}))$ = **Prompt-Macro Geometric PPL**, không phải token-weighted corpus perplexity.
   - **Hành động:** Chuyển PPL về vai trò **diagnostic metric** (không đặt cứng ngưỡng `8–14` hay giảm `-15%` làm hard gate), đổi tên rõ thành `Prompt-Macro GeoPPL` (và log thêm `Token-Weighted Corpus PPL` nếu cần đối chiếu).

4. **Nhận diện `Explicit LTR` (`A3`) là baseline mạnh bị bỏ sót trong bảng đối chiếu:**
   Kiểm tra lại [phase_a5_eval.json](../results/phase_a5/phase_a5_eval.json) xác nhận trên cùng tập `fm4_30`, `A3` (`Dream Explicit LTR`, `T=L`) đạt `VS_0.5 = 4.209`, `CovQA Prec = 0.767`, `4-gram Rep = 0.83%`, `ActLen = 88.0`, `GeoPPL = 5.93` — vượt `(ON, ON)` (`VS_0.5 = 4.166`, `Prec = 0.673`, `Rep = 9.69%`, `ActLen = 126.2`) trên hầu hết các trục chất lượng trừ `Trunc` (`10.0%` vs `1.25%`). Phải đưa `Explicit LTR` thành baseline bắt buộc.

5. **Cảnh báo rủi ro "tổ hợp 3 heuristic" ở PA-AMR và giả thuyết annealing chưa được kiểm chứng:**
   Bảng `A5-3` thực tế cho thấy giảm nhiễu vị trí (`(ON, ON) -> (ON, OFF)`) làm **tăng gần gấp đôi 4-gram repetition** (`9.7% -> 15.6%` Dream, `5.9% -> 10.4%` LLaDA). Do đó giả thuyết *"hạ $\tau_{\text{alg}}(t) \to 0$ ở pha cuối sẽ triệt lặp"* chưa có cơ sở và **bắt buộc phải kiểm chứng lịch trình noise trước khi thiết kế Phase B**.

6. **Hiệu chỉnh ngôn từ khoa học quá mạnh:**
   - Rút các cụm từ quá tay: *"100% đến từ NaN"*, *"purely an inference-time decoding collapse"*, *"Post-training did NOT erase diversity"*, *"bác bỏ hoàn toàn FM-3"*, và *"synergistic recovery"* (interaction effect $I_{AB} = Y_{11} - Y_{10} - Y_{01} + Y_{00}$ trên `VS_0.5` đều âm từ `-0.516` đến `-0.947`; chỉ 2/4 ô giảm lặp `>= 50%`).
   - Thay bằng ngôn ngữ bảo vệ được: *"decoding-induced suppression of accessible diversity"*, *"complementary interventions"*, *"no evidence of substantial asymmetric long-tail degradation under corrected BF16 settings"*, và bổ sung kiểm định đầy đủ từng contrast trong bảng `2×2`.

---

### B. 4 Điểm Phản biện Sắc bén (Bảo vệ Bằng chứng Thực tế & Vị thế Bài báo)

Bên cạnh 6 điểm đúng trên, có **4 điểm trong bản đánh giá cần được phản biện lại bằng mã nguồn, dữ liệu đã có và chiến lược ACL 2027**:

| # | Luận điểm trong bản đánh giá | Phản biện bằng chứng từ mã nguồn & dữ liệu thực tế | Hệ quả cho kế hoạch hành động |
| :--- | :--- | :--- | :--- |
| **1** | **Mục 5.2 (LCR vs Select-then-sample):** Lo ngại `alg_temp` chỉ đang sửa bias `sample-then-select` (LCR) và nếu chuyển sang `select-then-sample` (`TPP`) thì collapse sẽ biến mất. | Trong [src/llada_sampler.py](../src/llada_sampler.py) (`L60-69`, `L167-172`), **chỉ có `maskgit_plus` dùng `chosen_sample_probs` (sample-then-select / LCR)**; còn **`entropy` và `topk_margin` vốn ĐÃ là `select-then-sample`** (tính trực tiếp trên phân phối `sample_probs`, không phụ thuộc token đã sample `x0`). Dù vậy, trên Bảng A5-3, `entropy` **vẫn sụp `Trunc=67.5%–80.0%`** ở `(OFF, OFF)` và **vẫn lặp `10.4%–15.6%`** ở `(ON, OFF)` (dù nhẹ hơn `maskgit+` khoảng `3%–7.4%` lặp và `+0.5–0.86` `VS_0.5`). | **Bác bỏ giả định "sửa LCR là xong":** Tách LCR vs `TPP`/`entropy` là cần thiết để rõ cơ chế, nhưng dữ liệu đã chỉ ra *select-then-sample* vẫn sụp đổ mạnh qua termination & order coupling. |
| **2** | **Mục 5.5 (`Explicit LTR` là baseline khó nhất, có thể làm mờ lý do dùng non-sequential diffusion):** Dựa trên kết quả `A3` của Dream. | `A3` mới chạy **duy nhất trên `Dream-7B`** (mô hình khởi tạo từ trọng số AR `Qwen2.5`) và ở chế độ **`T = L = 128` (1 token/step)** — đánh đổi toàn bộ lợi thế song song của dLLM để chạy chậm gấp `5–6×` AR. Chưa có bằng chứng `Explicit LTR` sạch trên **`LLaDA-8B`** (huấn luyện masked diffusion từ đầu), và khi **nén bước song song ($T < L$)** — nơi dLLM thực sự có lý do tồn tại — LTR sẽ suy giảm (thực tế ngay tại `PopQA T=16`, `A3` tụt xuống `0.456/0.125` so với `A2` `0.500/0.156`). | Kiểm chứng `Explicit LTR` trên **cả `LLaDA-8B`** và đặc biệt tại **chế độ song song ($T = L/2, L/4$)**. Nếu non-sequential controller vượt LTR khi $T < L$ (hoặc trên LLaDA), ta khóa chặt lý do tồn tại của diffusion decoding. |
| **3** | **Mục 4.2 & 7.2 (Đánh giá thấp khoảng trống Special Theme & đề xuất đổi tên sang `Termination–Diversity Coupling`):** Rủi ro làm lệch hướng khỏi ACL 2027 Special Theme. | Các bài length-control 2026 (*Rainbow Padding*, *DAEDAL*, *Survival-Guided*, *LR-DLLM*) chỉ đánh giá **single-sample `pass@1` / tốc độ** (GSM8K, MATH, HumanEval), **không đo k-sample semantic homogenization (`VS_0.5`, idea clusters) hay multi-answer factual coverage (`CoverageQA`)**. Các bài diversity/bias 2026 (*Flexibility Trap*, *LCR*, *Who Gets Unmasked?*) lại **không mổ xẻ Failure Transmutation** (*Truncation ↔ Forced-Length 4-gram Repetition ↔ Valid Diversity*). Đổi tên bài thành thuần *"Termination–Diversity Coupling"* dễ bị Chair gán nhãn lệch Special Theme. | **Từ chối đổi hướng sang length-control engineering.** Giữ nguyên trục **Homogenization & Valid Knowledge Coverage (ACL 2027 Special Theme)**, lấy **Failure Transmutation & Valid Diversity Recovery** làm mũi nhọn phân biệt với toàn bộ 9 bài 2026. |
| **4** | **Mục 8 (Đề xuất chạy trọn 5 Experiment gồm cài đặt lại 4 hệ thống 2026):** Nguy cơ sa lầy *scope creep*. | Cài lại cùng lúc `DAEDAL` + `Survival-Guided` + `LR-DLLM` + fine-tune/load `Rainbow Padding` (vốn là phương pháp **fine-tuning**, ngoài phạm vi **training-free**) cộng với Exp 4 & Exp 5 sẽ biến kiểm chứng nhỏ thành "Phase A.6 kéo dài nhiều tuần", đốt ngân sách và chậm tiến độ Phase B–C. | Chắt lọc thành **vòng `Phase A.5+` tinh gọn trong 1.5–2 ngày (`~$4.5–5.5` Modal)**: chạy 100% phần cốt lõi (`H1 vs H2`, `TPP/EGI/Explicit LTR` + parallel $T<L$, noise timing, và tối đa **1** baseline length-control training-free đại diện). |

---

## PHẦN II — ĐỊNH VỊ LẠI CORE PROBLEM (`DRAFT SCOPE V3.1`) & 3 RANH GIỚI ĐỎ

### 1. Đề xuất Đóng khung Bài toán Mới (Giữ chặt ACL 2027 Special Theme)

> **Working Title / Core Scope (V3.1 Draft):**
> **Beyond Premature Termination: Diagnosing Failure Transmutation and Recovering Valid Semantic Diversity in Discrete Diffusion LLMs**

- **Câu hỏi nghiên cứu trung tâm (RQ):**
  *Dưới đối chứng song sinh với các mô hình AR (`Dream-7B/Qwen2.5-7B`, `LLaDA-8B/Llama-3.1-8B`), hiện tượng đồng nhất hóa ngữ nghĩa và suy giảm độ phủ tri thức đa đáp án trong dLLM đến đâu là do cắt cụt sớm (`H1`) và đến đâu là do sai lệch phân phối trực tiếp của bộ giải mã (`H2`); tại sao các can thiệp sửa cắt cụt hoặc thêm nhiễu đơn lẻ lại dẫn đến **Failure Transmutation** (bão hòa độ dài & lặp 4-gram); và liệu có thể thiết kế một nguyên lý kiểm soát cam kết **training-free, iso-NFE** để khôi phục **Valid Semantic Diversity & Multi-Answer Coverage** (kể cả trong chế độ giải mã song song $T < L$) hay không?*

### 2. Ba Ranh giới Đỏ (Guardrails chống lệch hướng)

1. **Ranh giới Theme:** Mọi lập luận, biểu đồ và bảng chính phải xoay quanh **Homogenization (`VS_0.5`, Valid Idea Clusters, Set-Level Human Diversity)** và **Multi-Answer Knowledge Coverage (`CoverageQA NormRecall@8 & Precision@8`)** — *không* trượt sang bài tối ưu `pass@1` trên GSM8K/MATH.
2. **Ranh giới Phạm vi:** Chỉ đối chiếu trong khuôn khổ **training-free, iso-NFE**. Các phương pháp yêu cầu fine-tuning (*Rainbow Padding*, *JustGRPO*) được phân tích kỹ trong Related Work như hướng bổ trợ trực giao, không chạy fine-tuning.
3. **Ranh giới Ngân sách & Thời gian:** Toàn bộ vòng nâng cấp **Phase A.5+** bị khóa trần ở **`<= 2 ngày`** và **`<= $6` Modal credit** (trên tổng `~$66.45` free credit còn lại), bảo toàn `> $60` cho Phase B và Phase C Full `445q`.

### 3. Bảng Định vị Mới so với Literature 2025–2026 (Dùng cho Section 1 & Related Work)

| Nhóm công trình 2025–2026 | Đại diện tiêu biểu | Trọng tâm của họ | Khác biệt cốt lõi của bài báo chúng ta |
| :--- | :--- | :--- | :--- |
| **EOS Overflow & Variable-Length dLLM** | *Rainbow Padding* (ICLR'26), *DAEDAL* (ICLR'26), *Survival-Guided* (EMNLP'26), *LR-DLLM* (02/26) | Sửa cắt cụt / tăng tốc độ suy luận, đánh giá **single-sample `pass@1`** (GSM8K, MATH, HumanEval). *Rainbow Padding* cần fine-tuning. | Đánh giá dưới **lăng kính phân phối đa mẫu ($K=8$)**: chứng minh sửa EOS/độ dài đơn thuần vẫn để lại **Secondary 4-gram Repetition** hoặc **Direct Semantic Homogenization (`H2`)** trên `InfChat` & `CovQA`. |
| **Sampler Bias & Flexibility Collapse** | *The Flexibility Trap* (ICML'26), *LCR Traps Flexibility* (09/26), *Who Gets Unmasked?* (10/26), *Is Your Sampler Correct?* (ICML'26) | Phân tích LCR token-filtering bias, peeking bias, hoặc sai số phân phối trên lý thuyết/reasoning/stereotype. | Mở rộng sang **Failure Transmutation** (tương tác 3 chiều *Termination ↔ Forced-Length Repetition ↔ Valid Diversity*), chứng minh ngay cả `select-then-sample` (`entropy`/`TPP`) vẫn gặp nút thắt liên kết này, và đối chứng song sinh trực tiếp với AR twins. |
| **Post-hoc Confidence Remasking** | *ReMDM* (2025), *Re-evaluating Confidence Remasking* (06/26) | Tự sửa lỗi bằng remasking sau bước đầu; bài 06/26 chỉ ra remasking làm trầm trọng diversity collapse khi stochastic. | Thiết kế bộ điều khiển **iso-NFE không remask thừa**, tập trung trực tiếp vào quyết định cam kết ban đầu (commitment utility giữa content token và EOS token) thay vì sửa hậu kỳ. |

---

## PHẦN III — KẾ HOẠCH CHI TIẾT CẢI TIẾN PHASE A (`Phase A.5+ / Gate 4B`)

Thay vì mở rộng dàn trải, kế hoạch gồm **4 Workstream tuần tự – phân nhánh rõ ràng**, bắt đầu bằng thí nghiệm **rẻ nhất (`$0` GPU) nhưng quyết định toàn bộ hướng đi**.

---

### Workstream 1 (P0 — `$0` GPU, ~30–60 phút): Phân tách `H1` vs `H2` có Kiểm soát Selection Bias & Hoàn thiện Thống kê Factorial

**Mục tiêu:** Trả lời chặt chẽ câu hỏi về homogenization trên toàn bộ `predictions.jsonl` đã có ở `results/phase_a_bf16/all_runs/` và `results/phase_a5/all_runs/` (không sinh lại, `$0` Modal; có thể dùng local T4/CPU miễn phí cho `BAAI/bge-m3`).

- **Module & Script xây mới:** `src/metrics/h1_h2.py`, `scripts/analyze_h1_h2_homogenization.py`, kèm unit tests trong `tests/test_h1_h2_metrics.py`.
- **Các phép đo có kiểm soát biến nhiễu (tích hợp phản biện vòng 2):**
  1. **Valid-Pair Diversity (Primary Joint Metric — tránh selection bias & không bỏ prompt nào):**
     $$D_{\text{valid-pair}}(q) = \frac{2}{K(K-1)} \sum_{i < j} v_i v_j \, d(y_i, y_j), \quad d(y_i, y_j) = \text{clip}(1 - \cos(e_i, e_j), 0, 1) \in [0, 1]$$
     Đo trực tiếp kỳ vọng khác biệt ngữ nghĩa hợp lệ trên toàn bộ sampling budget $K=8$ cho cả hai định nghĩa hợp lệ: **Substantive** (`outcome == "substantive"`) và **Clean-Valid** (`substantive` VÀ `4-gram Repeat(y_i) < 0.05`). Báo cáo song song với `Validity Rate (%)` và `Unconditional VS_0.5`.
  2. **Common-Support Size-Matched Valid-Only `VS_0.5(m)` ($m \in \{2, 4, 6\}$):**
     - Đối với mỗi cặp tương phản $(A, B)$, chỉ tính trên **tập prompt đủ điều kiện chung** $\mathcal{Q}_{A,B}^{(m)} = \{q : n_A^{\text{valid}}(q) \ge m \land n_B^{\text{valid}}(q) \ge m\}$ bằng trung bình tổ hợp / bootstrap $B=200$ mẫu đúng kích thước $m$.
     - **Bắt buộc báo cáo kèm:** $|\mathcal{Q}_{A,B}^{(m)}|$, paired difference $\Delta D_{A,B}^{\text{valid}}$, 95% bootstrap CI và paired permutation $p_{\text{holm}}$ (không rút kết luận mạnh nếu $|\mathcal{Q}_{A,B}^{(m)}|$ quá nhỏ).
  3. **Fixed-Window Prefix Diversity (`W ∈ {32, 64}` từ chuẩn hóa bằng whitespace — chung đơn vị giữa mọi model):**
     - Cắt theo **số từ chung** (không dùng tokenizer riêng từng model) và định vị đúng là **bằng chứng bổ trợ kiểm soát độ dài quan sát** (*"diversity differences persist after matching observed length & validity"* — không over-claim chứng minh nhân quả thuần túy từ biến post-treatment).
     - Khai thác trực tiếp tương phản **`(ON, OFF)` vs `(ON, ON)`** (cả hai đều có `ActLen ≈ 126`, `Trunc ≈ 0%`) làm kiểm soát termination trực tiếp sạch nhất đã có sẵn!
  4. **Valid-Answer Multi-Answer Coverage trên `CoverageQA`:**
     - Báo cáo `Valid NormRecall@8`, `Unique Valid Groups / Valid Response`, `Non-Refusal Rate`.
  5. **Hoàn thiện Kiểm định Bảng `2×2` Factorial (`A5-3`):**
     - Xuất đầy đủ interaction effect $I_{AB} = Y_{11} - Y_{10} - Y_{01} + Y_{00}$ (kèm 95% CI) và **paired permutation $p_{\text{holm}}$ cho đủ 6 cặp tương phản** trên `VS_0.5`, `Valid-Pair Diversity`, `Trunc`, `4-gram Repeat`, `Substantive`, `CovQA NormRecall@8`.

---

### Workstream 2 (P0 cuốn chiếu — `~$3.5–4.5` Modal, ~45–60 phút song song): Tách Cơ chế Sampler (`TPP`, `EGI`), Đối chứng Song song (`T = L/2` iso-NFE) & Baseline Length-Control

**Thứ tự cuốn chiếu thông minh (tiết kiệm GPU nếu kịch bản thay đổi):**
- **WS-2a (`TPP` & `EGI` đúng chuẩn gốc):**
  - `tpp`: `conf = sample_probs.max(dim=-1).values` (select-then-sample thuần túy).
  - `egi`: **đúng theo paper gốc** (*bước 1 chọn vị trí entropy cao nhất → các bước sau dùng `TPP`*), không trộn lẫn với các biến thể khác.
- **WS-2b (1 Baseline Length-Control Training-Free đáng tin cậy):**
  - Kiểm tra mã nguồn chính thức của `DAEDAL` (ICLR 2026) / `Survival-Guided Length Control` (EMNLP 2026); nếu có repo công khai tương thích `Dream`/`LLaDA` thì chạy đúng bản gốc. Nếu chưa có code chính thức cho cả 2 model trong khung 2 ngày, chạy 1 `internal EOS-hazard / adaptive-length control` và **gắn nhãn minh bạch là internal diagnostic control** (không tự gọi là reproduction của `DAEDAL`).
- **WS-2c (Đối chứng Song song `iso-NFE` đồng bộ tại `T = L/2`):**
  - Đã kiểm tra `a3_dream_inst_bf16_explicit_ltr_s64/run_meta.json`: `A3` chạy `"steps": 0` (tức mặc định `T = L`: `64` bước CovQA, `128` bước InfChat).
  - Bổ sung `LLaDA Explicit LTR` tại `T = L`, **và** đối chứng đồng bộ **cả `Explicit LTR` lẫn các non-sequential baselines (`entropy`, `TPP`, `EGI`, `entropy + eos35 + noise`) tại đúng cùng ngân sách song song `T = L/2`** (`64` bước InfChat / `32` bước CovQA). Chỉ mở rộng sang `T = L/4` nếu thấy research gap rõ.
- **WS-2d (CHỈ chạy sau khi WS-1 + WS-2a/b/c xác nhận còn gap — Noise Timing có kiểm soát exploration):**
  - Cặp đảo ngược đối xứng: **`high_to_low` (`1.0 → 0.0`)** vs **`low_to_high` (`0.0 → 1.0`)** vs **`constant 0.5`** (cùng nhiệt độ trung bình `0.5`) + `first_step`.
  - Log **normalized position-selection entropy** $\widetilde{H}_\pi(t) = H_\pi(t) / \log |M_t|$ (khi $|M_t| \ge 2$) để đo lượng exploration thực tế thay vì chỉ dựa vào hyperparameter `alg_temp`.

---

### Workstream 3 (P1 — CHỈ chạy nếu WS-2 xác nhận cơ chế cần kiểm chứng, `$0` trên local Tesla T4, ~30 phút): Vi-can thiệp EOS 3 Nhánh tại Cùng Vị trí $i^*$

**Mục tiêu:** Cô lập hoàn toàn ảnh hưởng đặc thù của token `<eos>` khỏi ảnh hưởng chung của việc điền một token bất kỳ (nâng cấp từ 2 nhánh lên **3 nhánh tại cùng vị trí $i^*$**):
- Từ cùng trạng thái $x_t$ tại mốc sớm ($t \approx 0.15T$) trên `5` prompt tiêu biểu (`infchat_032`, `infchat_035` + 3 prompt mở):
  - **Nhánh A (`Commit EOS @ i*`):** $x_t^A = x_t[i^* \leftarrow \text{EOS}]$
  - **Nhánh B (`Defer / Keep MASK @ i*`):** $x_t^B = x_t$ (giữ nguyên `[MASK]` tại $i^*$)
  - **Nhánh C (`Commit Top Non-EOS Content @ i*`):** $x_t^C = x_t[i^* \leftarrow v_{\text{content}}^*]$ tại **đúng cùng vị trí $i^*$**
- Đo ngay sau 1 bước: $\Delta P_{\text{EOS}}^{A-B}(j)$ (hiệu ứng thêm EOS) vs $\Delta P_{\text{EOS}}^{A-C}(j)$ (hiệu ứng đặc thù EOS so với thêm content token ở cùng vị trí); kèm rollout policy-level (cùng NFE, cùng seed) đo khác biệt về `ActLen`, `4-gram Repeat`, `Semantic Cluster`.

---

### Workstream 4 (CPU, ~2 giờ): Đóng băng `PROBLEM_SCOPE_V3.1.md`, Tách Dev/Held-Out & Chốt Gate 4B

1. **Phát hành `PROBLEM_SCOPE_V3.1.md`:** Cập nhật đầy đủ kết quả WS-1/2/3, bảng đối chiếu 9 paper 2025–2026, và chỉnh ngôn từ khoa học chuẩn xác.
2. **Xóa mâu thuẫn PPL trong `MASTER_EXECUTION_ROADMAP.md`:** Bỏ yêu cầu giảm PPL `-15%..-30%` so với `(ON, ON)`; đổi tên thành **`Prompt-Macro GeoPPL`** ở vai trò diagnostic guardrail (đi kèm `4-gram Repeat`, `Distinct-2`, `ActLen`, và Human Eval).
3. **Tách rõ Development Split vs Held-Out Evaluation Split:** Khóa rõ `fm4_30` là **development split** (dùng cho chẩn đoán & thiết kế); Phase C sẽ báo cáo tách biệt phần **unseen held-out questions** trong `445q`.
4. **Nâng cấp Human Audit (Phase C):** Bổ sung **Set-Level Diversity Rating** (chấm cả tập $K=8$ response để xác nhận ý tưởng khác biệt thật sự hay chỉ paraphrase).
5. **Giữ *Asymmetric Commitment Utility* là Candidate Mechanism (không ép cứng):** Chỉ chọn làm nguyên lý chính cho Phase B nếu dữ liệu WS-1 → WS-3 xác nhận rõ sai lệch giữa local confidence và downstream utility, và tìm được tín hiệu state-dependent gọn sạch ở strict iso-NFE.

---

## PHẦN IV — QUYẾT TOÁN NGÂN SÁCH & SCIENTIFIC DECISION GATE 4B (GO / NO-GO)

### 1. Tác động lên Ngân sách Tính toán Hiện có

| Tài nguyên | Dư hiện tại | Dự chi tối đa cho `Phase A.5+` | Dư lại cho **Phase B + Phase C Full `445q`** |
| :--- | :---: | :---: | :---: |
| **Modal `tdphuc-work`** | `~$24.47 / $30` | `~$1.5` | **`~$22.97`** (`$0` billed) |
| **Modal `phuclk30`** | `~$22.90 / $30` | `~$1.2` | **`~$21.70`** (`$0` billed) |
| **Modal `no1ceboy`** | `~$19.08 / $30` | `~$1.8` | **`~$17.28`** (`$0` billed) |
| **Colab CLI** | `200.00 units` | `0 units` | **`200.00 units`** (nguyên vẹn) |
| **Local `Tesla T4`** | Miễn phí | `~0.5–1h` (WS-1 embed + WS-3) | Miễn phí |
| **Tổng cộng** | **`~$66.45` Modal + `200` Colab** | **`~$4.5` (`< 7%` quỹ còn lại)** | **`~$61.95` Modal + `200` Colab** |

### 2. Scientific Decision Gate 4B (4 Kịch bản Quyết định Thực chất — Không chỉ là Checklist Hoàn thành)

Sau khi hoàn tất WS-1 và WS-2a/b/c, đối chiếu kết quả vào đúng 1 trong 4 kịch bản sau trước khi mở Phase B:

| Kịch bản | Dấu hiệu thực nghiệm (kèm 95% CI, common support $|\mathcal{Q}^{(m)}|$, paired $p_{\text{holm}}$) | Hành động quyết định cho Phase B |
| :--- | :--- | :--- |
| **Scenario A — Strong GO** | Khác biệt diversity vẫn bền vững sau khi kiểm soát termination & length (trên `(ON, OFF)` vs `(ON, ON)`, common-support `Valid-Only VS`, `Valid-Pair Diversity`), **VÀ** `TPP`/`EGI` + length-control baseline vẫn để lại khoảng trống rõ về *valid diversity / repetition*. | **Khởi động Phase B** tập trung vào nguyên lý kiểm soát cam kết chung (joint commitment control) cho cả `T=L` và `T=L/2`. |
| **Scenario B — Conditional GO** | Phần lớn suy giảm diversity ban đầu gắn với truncation (`H1`), **nhưng** các baseline mạnh (`TPP`, `EGI`, length-control, `Explicit LTR` ở $T<L$) vẫn không thể đồng thời giải quyết **Failure Transmutation** (*Premature Termination ↔ Forced-Length Repetition ↔ Valid Semantic Coverage*). | **Khởi động Phase B** xoay quanh **Failure Transmutation & Valid Diversity Recovery** (khẳng định trung thực về mặt nhân quả, không over-claim `H2`). |
| **Scenario C — Narrow Scope** | Khoảng trống chỉ xuất hiện rõ ở **chế độ giải mã song song ($T < L$)** hoặc trên một nhóm prompt/mô hình cụ thể (ví dụ `LLaDA` khác `Dream`). | **Thu hẹp scope V3.1** đúng vào failure regime có bằng chứng mạnh, không claim universal collapse ở `T=L`. |
| **Scenario D — No-Go / Pivot** | Các baseline hiện có (`TPP`/`EGI` + length-control hoặc `Parallel Explicit LTR`) đã đồng thời đạt chất lượng, `Valid-Pair Diversity`, `CovQA` và không lặp tại cùng ngân sách NFE. | **DỪNG thiết kế PA-AMR** (không cố làm method vì sunk cost); thảo luận pivot câu hỏi nghiên cứu hoặc chuyển sang hướng diagnostic/benchmark chuyên sâu. |

---

### 3. Kết quả Quyết định Gate 4B (`2026-12-02` — ĐÃ CHỐT)

- **Phán quyết chính thức:** **Scenario A/B — Strong Conditional GO** (chi tiết số liệu kiểm định trong [PHASE_A5_PLUS_REPORT.md](PHASE_A5_PLUS_REPORT.md) và đặc tả đóng băng trong [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md)).
- **Tất toán ngân sách thực tế `Phase A.5+` (`29` lượt Modal A100 BF16+FP32 + GPU Eval + `WS-1`/`WS-3` T4):**
  - Chi phí phát sinh thực tế: **`~$2.64`** free credits trên 3 tài khoản Modal (`Billed Cost = $0.00` trên cả 3 tài khoản), tiết kiệm hơn dự toán `~$4.5–5.5`.
  - Quỹ còn lại sẵn sàng cho **Phase B + Phase C Full `445q`**: `tdphuc-work` **`~$23.68 / $30`**, `phuclk30` **`~$21.06 / $30`**, `no1ceboy` **`~$19.07 / $30`** (tổng **`~$63.81` Modal free credits** + **`200.00 / 200.00` Colab units** + Local `Tesla T4`).
