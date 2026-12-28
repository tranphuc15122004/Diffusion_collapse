# Master Execution Plan — Story, Core Insight & Phân Tầng Thực Nghiệm (`2.5 → 3.5 → 4.0 → 4.5/5`)

> **Tài liệu điều hành duy nhất (Single Source of Truth)** hợp nhất kết quả từ:
> - **Phản biện mù Vòng 1 & Vòng 2** ([Vòng 1](../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md) → [Vòng 2](../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md)),
> - **Phiên hội tụ 3 bên 2 vòng** ([`01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md`](./01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md)),
> - **Thẩm định bản review ngoài `3.5/5` & giải phẫu chuẩn `4.5/5`** ([`02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md`](./02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md)), và
> - **★ Phiên phản biện bổ sung `REFT + EGI + FFS` & `Infinity-Chat` (`Clear 4.0–4.5`)** ([`03_NOVELTY_REFT_INFINITY_CHAT_AUDIT.md`](./03_NOVELTY_REFT_INFINITY_CHAT_AUDIT.md)), và
> - **★ Phiên chốt thiết kế `2× B200` (Thuật toán `v2`, Ma trận Dataset & Hệ Model dLLM)** ([`04_ALGO_V2_DATASETS_MODELS_MATRIX.md`](./04_ALGO_V2_DATASETS_MODELS_MATRIX.md)) *(lưu ý: `Claude Opus 5.5` gặp hạn ngạch tuần 429 nên Panelist #2 fallback công khai sang `Sol gpt-6.2-sol`)*.
>
> **Cập nhật lần cuối:** `2026-12-28` · **Hạ tầng xác nhận:** **`2× B200`** (offline) + `1× RTX 3090`.

---

## 1. Bối cảnh & Bước Ngoặt Novelty (`REFT + EGI + FFS`)

1. **Vòng lặp vá phản biện đã bão hòa (`3–0`):** Vòng 1 (`OpenFirst`) → ARR **`2.5/5`**; Vòng 2 (`SCOUT`) → ARR **vẫn `2.5/5` (`3/3`)**, `Clarity` tụt **`3.5 → 2.8`**, `Confidence` phản đối tăng **`4.0 → 4.3`**. Nguyên nhân gốc: bán `SCOUT` như decoding method trong khi dữ liệu phản chứng `SCOUT`, đắp phụ lục mà chưa vá 10 lỗi pháp y gốc (`knowledge.py` `106/3,150` alias, `rank_chunk_size=1`, `M3`/`LFstart2`, lệch `3×` latency, `Eq. (3)` claim Bayes sai, `ICLR 2027 To appear`, `momo4382/QAMPARI`).
2. **Thẩm định review ngoài `3.5/5` (`3–0`):** Nhìn đúng Theme Fit `5/5` & cấu trúc `Where–When–How`, nhưng mù kỹ thuật trước 10 lỗi pháp y. Xác suất thực tế của PDF hiện tại: **`~10% Main / 25–40% Findings / 50–65% Reject`** (không phải `45/40/15`).
3. **★ Phản biện bổ sung `REFT + EGI + FFS` (`3–0` ĐẢO CHIỀU PHIẾU `2–1` CŨ):**
   - `kim2026reft` (`arXiv:2605.28295`, Soeun Kim & **Albert No** — cùng tác giả senior với **`EGI` `jeon2026lcr`**!) đã có trong `refs.bib:295-301` dưới tựa v1 và mới được nhắc đúng 1 câu ở `related.tex:10`. Tựa v2 (*"Where Rollouts Begin: Low-Load, High-Leverage First-Token Diversification for RLVR"*) **đánh sập** phương án lùi về `First-Content-Token Commitment` (`3–0 CÓ`).
   - Do đó, **bài báo KHÔNG được neo novelty ở "first token"** mà phải neo ở **2 trụ chỉ MDLM mới có**: *latent branch-point alignment ($b$ biến thiên)* + *bidirectional late-context backward suppression ($(b, t^*)$)*.

---

## 2. Câu Chuyện & Core Insight Đã Khóa (`Option A: Mechanistic Analysis-First`)

### 2.1. Thông điệp trung tâm (ACL 2027 Special Theme Track — Fit `5/5`)
- **Tách rạch ròi khái niệm:** **`parametric knowledge collapse`** (mất kiến thức trong trọng số — bài KHÔNG chứng minh) vs **`inference-time answer collapse`** (mất khả năng truy cập các đáp án hợp lệ do thứ tự và thời điểm commit khi decoding — trọng tâm bài).
- **Core Insight mới (`3–0` đồng thuận):**
  1. **Trụ 1 (*Latent Branch-Point Alignment*):** Điểm quyết định bám theo vị trí phân kỳ tự nhiên $b$ của các đáp án hợp lệ (chỉ trùng token `1` khi không có shared prefix; khác vị trí `1` của `REFT`, khác global $\arg\max H$ của `EGI`, và khác slot thuộc tính định trước của `FFS`).
  2. **Trụ 2 (*Bidirectional Late-Context Backward Suppression*):** Khác hoàn toàn AR (`REFT`) bị ràng buộc nhân quả trái-sang-phải, MDLM cho phép các token hậu cảnh/EOS/template commit *sớm hơn về thời gian* khi $b$ còn masked, từ đó **nén ngược** phân phối các đáp án hợp lệ còn lại ($M_t, H_t, N_{\mathrm{eff},t}, C_t = \sum_g \pi_{g,t}^2$).
- **Cấu trúc:** **`Where – When – How`**, giữ nguyên tiêu đề *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* (nhưng biến dấu hỏi thành kiểm định phản chứng thực thụ!).
- **Tận dụng điểm mạnh có sẵn (`3–0`):** **`List-only` ≈ `Full`** (`64.08/1.85` vs `63.50/1.87`, nhanh `6.6–7.2×`) = *scientific finding*; quỹ đạo theo bước ($M_t, H_t, N_{\mathrm{eff},t}=\exp(H_t)$); và **conditional collision concentration** $C = \sum_g \pi_g^2$ với $\mathbb{E}[D_2 \mid \text{both correct}] = 2 - C$.

### 2.2. Bảng quyết định các xung đột chiến lược (đã cập nhật `2026-12-28`)

| Xung đột | Quyết định khóa cứng | Tỷ lệ | Ghi chú |
| :--- | :--- | :---: | :--- |
| **`First-Content-Token` vs `Branch-Point + Backward Suppression`** | **Bỏ `First-Content-Token` làm centerpiece**; chọn **`Branch-Point Alignment` (`b`) + `Late-Context Backward Suppression` (`t*`)** | **3–0** ✅ | Đảo chiều phiếu `2–1` cũ sau khi xét `REFT + EGI + FFS`. Nếu `#3` FAIL, lùi về claim *timing/backward suppression* ($t^*$), KHÔNG lùi về token 1! |
| **`Infinity-Chat` & Generality** | **`IC-C (Hybrid)`**: hạ `Infinity-Chat` xuống **≤2 câu *Boundary Condition* ở Main + 1 bảng Appendix minh bạch** (`Distance −0.003/+0.010` n.s., `self-check off 88%/98%`, `prefix +11.96/+12.07 pp` vs full `−3.14/−3.39 pp`, format `94.5%/84.6%`, `0h` GPU mới) **VÀ** thêm **đúng `1` tác vụ multi-token phi-factoid có verifier xác định (`#5b`)** | **3–0** ✅ | Chọn 1 sau pilot gate `≤1h B200`: *Countdown/Game-of-24 đa nghiệm* (ưu tiên vì tự nhiên `b>1`), *Path/Graph generation* (`12–32` actions), hoặc *Short SQL/Python* (AST/unit-test). |
| **Vai trò `SCOUT` & Thuật toán `v2`** | **`3–0` `UPGRADE-PROBE`:** xây `v2` tối giản (*mechanism-derived intervention*: `b̂` phi-oracle + *branch-before-context* `0` extra NFE; **`2–1` tắt `exp(β s)` & hoãn Bayes gating** sang ablation bậc 3). Giữ `SCOUT v1` + `List-only` làm ablation đối chứng; xóa sạch claim SOTA / universal decoder | **3–0** ✅ | Xem chi tiết tại [`04_ALGO_V2_DATASETS_MODELS_MATRIX.md`](./04_ALGO_V2_DATASETS_MODELS_MATRIX.md). `refs.bib` bắt buộc cập nhật tựa v2 cho `kim2026reft`. |
| **Tác vụ `#5b` & Hệ model dLLM** | **`#5b` = `Constrained Path/Graph` (Multi-Route Symbolic DAG, `4–8` bước, `2–1`)**; `0` benchmark thêm (`3–0`). **Model:** `LLaDA2.0-mini` **`✓ (4.0)` tại `#2`**, `SDAR-8B-Chat-b32` **`★ (4.5)` tại `#2`**, AR Twins (`Qwen2.5-7B`, `Llama-3.1-8B`) **`✓ (4.0)` tại `#2/#3`**; `0` tải thêm dLLM khác (`3–0`) | **3–0 / 2–1** ✅ | Kiểm tra đường dẫn trọng số `LLaDA2.0-mini`/`SDAR` trên node offline trước Batch 2 (`SDAR` cần `transformers==4.52.4`). |
| **Mục tiêu `Clear 4.0` có kịp `2027-01-04 AoE`?** | **KHÔNG (`3–0`).** Trần thực tế ngày `04/01` là **`3.0–3.5/5`** (Findings vững / Main borderline). `Clear 4.0` cần **`~1.5–4` tuần**; `Strong 4.5` cần **`~5–8` tuần**. | **3–0** ✅ | Quyết định giữa **Con đường A** (`04/01`, `3.0–3.5`) vs **Con đường B** (dời chu kỳ, `4.0`) vs **Con đường C** (dời chu kỳ, `4.5`). |

### 2.3. Đoạn định vị 4 câu tiếng Anh cập nhật cho Introduction (`REFT` + `EGI` + `FFS`)
> Kim and No (REFT) show that diversifying the first token after `<think>` is a low-load, high-leverage way to broaden autoregressive RLVR rollouts, while Jeon et al. (EGI) show that low-confidence remasking traps flexibility in masked diffusion language models (MDLMs) and introduce step-1 maximum-entropy exploration. Che et al. (FFS) further demonstrate that confidence-ordered peeking biases predefined semantic forks through prematurely committed context. These works fix the decisive site at the first position, the first denoising step, or a predefined attribute slot, leaving open whether answer-level homogenization tracks where distinct valid answers naturally diverge—and whether later-position tokens committed earlier in denoising compress valid alternatives backward before that branch is resolved. We test this hypothesis via naturally shared answer prefixes, reference-free branch-point probes, schedule-frozen backward-suppression interventions with valid-group trajectories ($M_t, H_t, N_{\mathrm{eff},t}, C_t$), and matched-scale autoregressive counterfactuals, explicitly separating inference-time answer collapse from parametric knowledge collapse.

---

## 3. Kế Hoạch Thực Nghiệm Phân Tầng (`#0` + Tầng `3.5` → `4.0` → `4.5`)

> **Mốc thời gian cứng:** `2027-01-04 23:59 AoE` chỉ đủ cho **`#0 + #1 + #2`** (trần **`3.0–3.5/5`**). Muốn **`Clear 4.0`** bắt buộc hoàn thành `#0–#3 + #5 + #5b` (+ `#4` theo đa số `2–1`); muốn **`Strong 4.5`** hoàn thành thêm `#5-full + #6`.

| Tầng | # | Thực nghiệm (thiết kế tối giản, khóa trước) | Đóng lỗ hổng nào | GPU-giờ (`B`=`B200`, `R`=`3090`) | Kịp `04/01`? | Tiêu chí `PASS / PIVOT / STOP` dạng số |
| :--- | :-: | :--- | :--- | :---: | :---: | :--- |
| **Bắt buộc (`0` TN mới)** | **`#0`** | **Vá 10 lỗi pháp y + `refs.bib` `REFT` v2 + bảng Appendix `IC-C`:** sửa `src/metrics/knowledge.py` (`3,150/3,150`), gỡ `rank_chunk_size=1` (`b200_arms.py:120-121`, `llada_sampler.py:640`, `model_loader.py:611`), đo lại latency 1 nguồn, xóa ghost `M3`/`LFstart2`, đồng bộ `top-p=0.95` Table 1, bỏ luật `β` nhìn `EGI`, công khai `Claude-63` (`-0.41`), `Prompt-5`, `EGI 0.849` QAMPARI, sửa `ICLR 2027` & `momo4382/QAMPARI`, 3 lỗi hình. | Toàn bộ 10 lỗi pháp y + rủi ro `REFT` citation & `Infinity-Chat` | `0.5–4h B` + CPU | **Có (cầu chì `30/12`)** | **PASS:** `0/3,150` alias lệch, `0` ghost arm, latency `<5%` chênh. **STOP `04/01`:** quá `30/12` chưa sạch hoặc `List-only ≈ Full` sụp (`>1.5 pp` Acc) / mất `>50%` coverage. |
| **Tầng 1 (`→ 3.5`)** | **`#1`** | **Fair Comparison Table + `List-only` Replay + $C=\sum_g \pi_g^2$:** ghép cặp Full vs `List-only`, đặt `Det`, `EGI-8/16`, `Prompt-5`, `List-only`, `SCOUT` cùng wall-clock & `top-p=0.95` (`β` cố định, `0` retuning). | W5, W6, `Prompt-5`, fairness | `4–8h B` | **Có** | **PASS:** `List-only` giữ `≥95%` `#Ans` (`≤1.5 pp` Acc), nhanh `≥5×`. **PIVOT:** `Prompt-5`/`EGI-16` thắng → ghi thẳng vai trò *probe*. |
| **Tầng 1–2 (`→ 3.5 / 4.0`)** | **`#2`** | **Clean Timing + *Late-Context Backward Suppression* + Trajectory ($M_t, H_t, N_{\mathrm{eff},t}, C_t$):** `schedule-frozen`, `fresh RNG ≥3 seeds`, `k=1` tách parallel commit `31→32`; so 3 điều kiện từ cùng trạng thái `b` masked: *(i) commit `b` trước*, *(ii) commit hậu cảnh phân biệt/EOS trước `b`*, *(iii) matched control context ít thông tin*. Tách riêng $M_t=0$. | W3 + **lá chắn độc quyền MDLM trước `REFT`** | `8–22h B` | **Một phần** *(bản rút gọn kịp `04/01`)* | **PASS:** excess suppression giảm $N_{\mathrm{eff}}$ `≥10%` hoặc `ΔC_t ≤ −0.04` (95% CI loại `0` cả 2 MDLM). **STOP:** CI chứa `0` cả 2 → hủy claim backward suppression. |
| **Tầng 2 (`→ 4.0`)** | **`#3`** | **Natural Shared-Prefix Crossover (`N≥60–80`, `0` ép prefix, `0` LLM-gen) + Reference-free `b̂`:** so token `1` (`REFT`), `b`, `b+1`, `EGI`; `b̂` từ independent pilot trie / margin top-2 (không đọc gold hay eval draws). | W2 (`19/20` prefix artifact, oracle `b`) + **phân tách `REFT/EGI/FFS`** | `8–18h B` | **Không** *(rất sát nếu kịp)* | **PASS:** `b` thắng cả `1` & `b+1` (CI loại `0`, `≥40` cặp hợp lệ; `4.5` đòi CI riêng từng model); `b̂` khớp `±1` `≥70–85%` & giữ `≥70–80%` oracle gain. **STOP:** thua/hòa `1` → hạ claim `b>1` (lùi về $t^*$). |
| **Tầng 2 (`→ 4.0`)** | **`#5`** | **AR / `REFT`-style Counterfactual (`Qwen2.5-7B-Inst`):** `AR-std` (`top-p=0.95`), `REFT` fixed token-1, `AR-b` trên `#1` & `#3` (*cấm `AR+SCOUT`*). | Tách phần chung AR/MDLM vs **backward suppression đặc thù MDLM** | `≤4h R` *(0h B)* | **Có (tùy chọn)** | **PASS:** định lượng `backward suppression = 0` trên AR & `b`-alloc chỉ trùng `REFT` khi `b=1`. **STOP:** cắt sau `4h R`. |
| **Tầng 2 (`→ 4.0`)** | **`#5b`** | **ĐÚNG `1` tác vụ Multi-Token phi-factoid có Verifier xác định (`N=100–150`):** chọn 1 sau pilot gate: *Countdown/Game-of-24 đa nghiệm* (ưu tiên), *Path/Graph* (`12–32` actions), hoặc *Short SQL/Python* (AST/unit-test). Thay `Infinity-Chat` ở Main. | **`Generality 3.0 → ≥4.0`** | `6–24h B` | **Không** | **Pilot (`≤1h B`):** `Det` valid `≥25%`. **Full PASS:** valid `≥35%`, `≥50%` có $b>1$, `b̂` giảm $C$ / tăng distinct valid vượt `Det`/`REFT`/`EGI` (CI loại `0`), mất validity `≤2–5 pp`. |
| **Tầng 2 (`→ 4.0`, `2–1`)** | **`#4`** | **Clean Locked-Config Held-Out (`N≥150`, `0%` overlap dev)** *(Bayes calibrated gating `σ((s−τ)/T)` chỉ mở sau `#2–#3` PASS)* | W4 (`Claude-63` `-0.41`), lỗi toán `Eq. (3)` | `16–18h B` | **Không** | **PASS:** giữ `≥60–70%` effect dev (CI loại `0`); với Bayes gating xóa sụp `Tesla`-type. **STOP:** âm `< −0.15` vs `EGI` → bỏ nhánh gating. |
| **Tầng 3 (`→ 4.5`)** | **`#5-full` + `#6`** | **AR họ 2 (`Llama-3.1-8B-Inst`) + Cross-Family MDLM (`LLaDA2.0-mini`/`SDAR`) + Causal Rescue (`b̂` + chặn hậu cảnh trên `T ∈ {16,32,64}`)** | **Top 5–10% Main / Oral** | `+20–36h B` + `+6–8h R` | **Không** | **PASS:** tái lập cả 2 trụ (`crossover` & `backward suppression`, CI loại `0`) trên họ MDLM thứ 3 + 2 họ AR; rescue `≥50%` support mất trên `≥2/3` mức `T`. |

**Tổng ngân sách & thời gian thực tế (`2× B200` + `1× RTX 3090`, gồm `+15–20%` overhead song song):**
- **Gói `04/01` *(KHÔNG khuyến nghị — `3–0` dời chu kỳ)*:** trần **`3.0–3.5/5`** (chỉ kịp `#0 + #1 + #2` rút gọn).
- **Gói `Clear 4.0`:** `#0 + #1 + #2 (+ LLaDA2.0-mini & AR Twins) + #3 + #4 + #5b` + `v2` (`UPGRADE-PROBE`) ≈ **`~20–55h` wall-clock trên `2× B200`** (`37–88h` `1×B200`) + `4–16h` `3090` · **`7–16` ngày công** (nút thắt thật).
- **Gói `Strong 4.5`:** trọn bộ + `SDAR-b32` + Base pairs + mở rộng `#4/#5b` ≈ **`~35–78h` wall-clock trên `2× B200`** (`66.5–124h` `1×B200`) + `8–30h` `3090` · **`11–24` ngày công**.
- *Chi tiết ma trận `Model × Nhóm TN`, thiết kế `v2` và lịch chạy **3 Batch** xem [`04_ALGO_V2_DATASETS_MODELS_MATRIX.md`](./04_ALGO_V2_DATASETS_MODELS_MATRIX.md).*

---

## 4. Danh Sách ĐỎ & Quy Tắc Chống Luẩn Quẩn (`Stop-Loop Rule`)

**CẤM TUYỆT ĐỐI (kể cả khi nhắm `4.5/5`):**
- ❌ **Hồi sinh `Infinity-Chat` thành thí nghiệm Main** (cấm thêm prompt/seed, ép ngưỡng `12` token, chạy lại LLM-judge kéo `Distance`). Đóng băng theo `IC-C`.
- ❌ **Mở thêm `3–4` benchmark open-ended chat / creative writing** (WildChat, AlpacaEval, MT-Bench…). Đúng **`1` slot `#5b`** có verifier xác định.
- ❌ **Biến bài báo thành "`REFT` phiên bản diffusion" hoặc nhảy sang RLVR / Math `Pass@k`** (`MATH`/`GSM8K`/`AIME` — sân nhà `REFT + EGI`).
- ❌ **Giữ `First-Content-Token Commitment` (`f`) làm centerpiece** nếu `#3` FAIL *(khi đó lùi về $t^*$ / backward suppression, không lùi về token 1)*.
- ❌ **Dùng forced prefix / câu LLM sinh làm bằng chứng chính cho `b > 1`**, hoặc **dùng oracle `b` trong inference** như phương pháp triển khai.
- ❌ **Quét lại grid `122` configs**, tune `β` nhìn `EGI`, chạy `AR+SCOUT`, huấn luyện router `b̂` phức tạp, hoặc claim *parametric knowledge collapse* / *SOTA universal decoder* / *first work*.
- ❌ **Giấu `Claude-63`, `Prompt-5`, `QAMPARI EGI 0.849`**, giữ ghost `M3`/`LFstart2`, hoặc nộp bản vá gấp `04/01` dưới danh nghĩa mục tiêu `Clear 4.0`.

**`Stop-Loop Rule`:** Hoàn tất danh sách của con đường đã chọn → chạy **DUY NHẤT 1 lượt Verification Gate** (alias `0/3,150`, latency `<5%`, `0` ghost arm, `0` lỗi `ICLR 2027` & `momo4382`, `REFT` v2 cited đúng, `Main ≤ 8 trang / ≤ 5 hình`, tái lập bảng chính từ raw predictions, 1 người đọc nguội tóm đúng luận điểm trong `≤2` câu). **CẤM mở Vòng 3 phản biện mở rộng.**

---

## 5. Ba Con Đường Rõ Ràng Để Quyết Định Ngay Hôm Nay

| Con đường | Hạn / Chu kỳ | Gói thực nghiệm | Kỳ vọng điểm | Phù hợp khi |
| :--- | :--- | :--- | :---: | :--- |
| **A — Nộp sớm ACL 2027** | **`2027-01-04 AoE`** *(cầu chì `30/12`)* | `#0 + #1 + #2 rút gọn` (+ `#5` gọn) + `IC-C` | **`3.0–3.5/5`** *(Findings vững, Main borderline)* | Bắt buộc phải giữ mốc ACL 2027 (`03/15`) và chấp nhận rủi ro thua về novelty trước `REFT/EGI/FFS`. |
| **B — Dời chu kỳ lấy `Clear 4.0`** *(Khuyến nghị cân bằng)* | **ARR kế tiếp** (`+1.5–4` tuần) | `#0 + #1 + #2 + #3 + #5 + #5b` (+ `#4` `2–1`) | **`~4.0/5`** *(Clear Accept Main)* | Muốn chắc suất Main A\* với chi phí vừa phải, giải sạch cả `REFT+EGI+FFS` lẫn `Generality`. |
| **C — Dời chu kỳ đánh `Strong 4.5`** | **ARR / EMNLP / NeurIPS / COLM 2027** (`+5–8` tuần) | Trọn bộ `B` + `#5-full` + `#6` (`LLaDA2.0`/`SDAR` + causal rescue) | **`~4.5/5`** *(Strong Accept / Oral-level)* | Ưu tiên tối đa tác động khoa học dài hạn và sẵn sàng đầu tư `66–124h B200`. |
