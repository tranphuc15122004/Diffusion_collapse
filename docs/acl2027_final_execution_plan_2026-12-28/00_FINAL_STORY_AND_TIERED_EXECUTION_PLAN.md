# Master Execution Plan — Story, Core Insight & Phân Tầng Thực Nghiệm (`2.5 → 3.5 → 4.0 → 4.5/5`)

> **Tài liệu điều hành duy nhất (Single Source of Truth)** hợp nhất kết quả từ:
> - **Phản biện mù Vòng 1 & Vòng 2** ([Vòng 1](../peer_review_2026-12-28/00_AREA_CHAIR_META_REVIEW.md) → [Vòng 2](../peer_review_round2_2026-12-28/00_AREA_CHAIR_META_REVIEW_ROUND2.md)),
> - **Phiên hội tụ 3 bên 2 vòng** ([`01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md`](./01_LOCKED_3WAY_CONVERGENCE_CONTRACT.md)), và
> - **Thẩm định bản review ngoài `3.5/5` & giải phẫu chuẩn `4.5/5`** ([`02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md`](./02_EXTERNAL_35_CRITIQUE_AND_45_BLUEPRINT.md)).
>
> **Ngày khóa:** `2026-12-28` · **Hội đồng:** `Astra 6.3` × `Claude Opus 5.5` × `Neon` (`100%` model thật, `0` fallback).

---

## 1. Bối cảnh & Vì Sao Phải Khóa Kế Hoạch Này

1. **Vòng lặp vá phản biện đã bão hòa (đồng thuận `3–0`):**
   - Vòng 1 (`OpenFirst`, `23` trang, `6` hình, `42` refs) → ARR **`2.5/5`** (`Weak Reject Main`, `Borderline Findings`).
   - Vòng 2 (`SCOUT`, `25` trang, `11` hình, `54` refs — thêm `natural.tex`, `controls.tex`, `QAMPARI-500`, `63-Claude`, `Fork-First`, `Prompt-5`, `LLM-judge`, `top-p`) → ARR **vẫn `2.5/5` (`3/3` tuyệt đối đồng thuận)**, `Clarity` tụt **`3.5 → 2.8`**, `Confidence` phản đối tăng **`4.0 → 4.3`**.
   - Nguyên nhân gốc: **bán `SCOUT` như decoding method trong khi dữ liệu mở rộng lại phản chứng `SCOUT`**, cộng với đắp thêm phụ lục mà bỏ sót bug code gốc (`knowledge.py` `106/3,150` alias, `rank_chunk_size=1`) và tự tạo thêm lỗi mới (`M3`/`LFstart2`, lệch `3×` độ trễ `1.37s` vs `4.1/4.0s`, claim Bayes sai cho `Eq. (3)`, `ICLR 2027 To appear`, `momo4382/QAMPARI`).
2. **Thẩm định bản review ngoài `3.5/5` (đồng thuận `3–0`):**
   - Bản review ngoài **nhìn đúng tiềm năng câu chuyện & Theme Fit `5/5`**, nhưng **mù kỹ thuật kiểm định** (chính nó ghi chưa kiểm code/raw/bibliography) và bỏ sót **10 lỗi pháp y nặng**.
   - Do đó, xác suất `45% Main / 40% Findings / 15% Reject` trên PDF hiện tại là **quá lạc quan**; xác suất thực tế cả 3 biên đánh giá là **`~10% Main / 25–40% Findings / 50–65% Reject`**.

---

## 2. Câu Chuyện & Core Insight Đã Chốt (`Option A: Mechanistic Analysis-First`)

### 2.1. Thông điệp trung tâm (ACL 2027 Special Theme Track — Fit `5/5`)
- **Chủ đề:** *Homogenization and Knowledge Collapse in LLMs* — bắt buộc tách rạch ròi **`parametric knowledge collapse`** (mất kiến thức trong trọng số — bài KHÔNG chứng minh) khỏi **`inference-time answer collapse`** (suy giảm khả năng truy cập các đáp án hợp lệ do cơ chế decoding — trọng tâm bài).
- **Câu hỏi lõi:** *"Knowledge availability ≠ answer availability"* — **Does answer collapse arise from what the model knows, or from how the decoder decides what to generate?**
- **Cấu trúc kể chuyện:** **`Where – When – How`**, giữ nguyên tiêu đề *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"*.
- **Các yếu tố đáng giá kế thừa từ bản review ngoài (`3–0`):**
  - Biến **`List-only` ≈ `Full`** (`64.08/1.85` vs `63.50/1.87`, nhanh `6.6–7.2×`) thành **scientific finding** (*answer identity largely committed before most denoising steps*).
  - Bổ sung **step trajectory** ($H_t$, $N_{\mathrm{eff},t} = \exp(H_t)$, **valid-answer mass** theo bước $t$).
  - Bổ sung **conditional collision concentration** $C = \sum_g \pi_g^2$, gắn với matched coverage qua hệ thức $\mathbb{E}[D_2 \mid \text{both correct}] = 2 - C$ (estimator $\widehat C = \sum_g n_g(n_g-1)/[n(n-1)]$).

### 2.2. Giải quyết dứt khoát 3 xung đột chiến lược

| Xung đột | Quyết định khóa cứng | Tỷ lệ |
| :--- | :--- | :---: |
| **`Infinity-Chat`** | **CẮT khỏi Main.** Chỉ giữ `1–2` câu *Boundary Condition* ở Limitations/Appendix (`self-check` tắt ở `88%/98%` prompt, distance `−0.003/+0.010` n.s.). | **3–0** ✅ |
| **Core Insight (`04/01`)** | **`First-Content-Token Commitment`** (`f`, reference-free) làm trung tâm cho `04/01`; **`Branch-Point Alignment`** (`b`) chỉ được thăng lên Main *nếu* natural shared-prefix crossover (không ép prefix) **PASS**! *(Neon thiểu số ưu tiên giữ `Branch-Point` làm trung tâm cho mục tiêu `4.5/5`.)* | **2–1** |
| **Vai trò `SCOUT` & `Eq. (3)`** | **`SCOUT` / `SCOUT-List` = diagnostic probes** (xóa sạch claim SOTA / universal decoder / Pareto-dominant). Bản `04/01` **giữ nguyên code `Eq. (3)` nhưng xóa claim Bayes**; bản `4.0–4.5` (Tầng 2/3) thử **Bayes calibrated gating `σ((s−τ)/T)`**. | **3–0** ✅ |

### 2.3. Đoạn định vị Novelty sẵn sàng dán vào Introduction (tách khỏi `Jeon`/`Che`)
> *Concurrent work exploits early or forked decoding in masked diffusion LMs to raise rollout diversity and Pass@k (Jeon et al., 2026; Che et al., 2026). We ask a distinct diagnostic question: when along the unmasking trajectory does answer identity become fixed, and how much probability mass over distinct valid answers survives up to that point? Using matched-count rarefaction and collision concentration $C=\sum_g \pi_g^2$, we separate inference-time suppression from missing knowledge, treat SCOUT and SCOUT-List strictly as operational probes rather than a SOTA decoder, and test whether collapse tracks the first content token or the semantic branch point.*

---

## 3. Kế Hoạch Thực Nghiệm Phân Tầng (`#0` + Tầng 1 → 2 → 3)

> **Sự thật thẳng thắn về `4.5/5` (`3–0`):** **KHÔNG thể đạt `4.5/5` trong 7 ngày trước `2027-01-04 AoE` (`0%`).** Trần thực tế ngày `04/01` là **`3.0–3.5/5`** (Findings vững, cửa Main hợp lý). Muốn chạm **`4.5/5` (Strong Accept / Top 5–10% Main)** cần **`+4–10` tuần sau `04/01`**.

| Tầng | # | Thực nghiệm (thiết kế tối giản) | Đóng lỗ hổng nào | GPU-giờ | Kịp `04/01`? | Tiêu chí `PASS / PIVOT / STOP` (dạng số) |
| :--- | :-: | :--- | :--- | :---: | :---: | :--- |
| **Bắt buộc (`0` TN mới)** | **`#0`** | **Vá lỗi pháp y & rescore:** sửa `src/metrics/knowledge.py` (`3,150/3,150` round-trip); gỡ `rank_chunk_size=1` ở `b200_arms.py:120-121`, `llada_sampler.py:640`, `model_loader.py:611`; đo lại latency 1 nguồn; xóa ghost `M3`/`LFstart2`; áp `top-p=0.95` đồng bộ Table 1; bỏ luật `β` nhìn `EGI`; ghi `EGI 0.849` QAMPARI; đưa `Claude-63` (`-0.41`) & `Prompt-5` lên Main; sửa `ICLR 2027 To appear` & `momo4382/QAMPARI`; sửa 3 lỗi hình. | Toàn bộ 10 lỗi nhóm (iii) (`2.5 → 3.0`) | `0.5–4h` B200 + CPU | **Có (hạn `30/12`)** | **PASS:** `0/3,150` alias lệch, `0` ghost arm, text–table lệch `≤5%`. **Cầu chì `30/12`:** nếu sau vá alias mà `List-only ≈ Full` sụp (`>1.5 pp` Acc) hoặc mất `>50%` coverage gain → **dừng `04/01`**, chuyển Con đường 2! |
| **Tầng 1 (`→ 3.5`)** | **`#1`** | **Fair Comparison Table + `List-only` Replay & `C = Σπ_g²`:** ghép cặp Full vs `List-only` từ cùng state (`r_free − r_fixed`); đặt `Det`, `EGI-8/16`, `Prompt-5`, `List-only`, `SCOUT` cùng wall-clock & `top-p=0.95` (`β` cố định, zero retuning). | W5, W6, `Prompt-5`, fairness, biến `List-only` thành finding | `4–8h` B200 | **Có** | **PASS:** `List-only` giữ `≥95%` `#Ans` & chênh `≤1.5 pp` Acc so với Full; `L(r_free − r_fixed) ≥ 0.10`. **PIVOT:** nếu `Prompt-5` / `EGI-16` thắng → ghi thẳng vai trò *probe*. |
| **Tầng 1 (`→ 3.5`)** | **`#2`** | **Clean Timing + Step Trajectory (`H_t`, `N_eff,t`, valid-group mass, `C_t`):** thay đổi visibility ở `step 1/16/31`; `hidden` **khóa schedule**, `rewritten` **fresh RNG `≥3` seeds**, thêm arm **`k=1` token/bước** tách parallel commit `31→32`. | W3, nhân quả §4.2 | `6–14h` B200 | **Có** | **PASS:** `≥70%` mass khóa sớm hoặc `L(C_late − C_early) ≥ 0.05` (2 model). **PIVOT:** chỉ 1 model đạt → thu hẹp theo model. **STOP:** CI chứa `0` cả 2 → rút claim timing. |
| **Tầng 2 (`→ 4.0`)** | **`#3`** | **Natural Shared-Prefix Crossover (`N≥40–80`, `0` ép prefix, `0` LLM-gen):** xác định `b` từ mẫu mô hình (`≥16` draws) hoặc pool chuẩn `PopQA`/`QAMPARI` non-floor; so explore tại `f` vs `b` vs `b+1` (`100%` audit tay nếu `40` câu). | W2 (`19/20` prefix artifact, oracle `b`) | `6–12h` B200 | **Sát hạn** *(chỉ chạy nếu dữ liệu sạch kịp `29–30/12`)* | **PASS:** matched gain `≥+0.30` (`CI > 0`) cả 2 model & `≥60%` cặp đủ hits. **Thất bại:** hạ `Branch-Point` xuống Appendix, giữ `First-Content-Token`. |
| **Tầng 2 (`→ 4.0`)** | **`#4`** | **Clean Locked-Config Held-Out (`N≥150`, `0%` overlap dev) + Bayes Calibrated Gating `σ((s−τ)/T)`:** test khóa cứng trước khi chạy; kiểm tra giảm `C` mà không đè đuôi đúng (`Tesla`). | W4 (`Claude-63`), lỗi toán `Eq. (3)` | `16–18h` B200 | **Không** *(sau `04/01`)* | **PASS:** giảm `C ≥ 25%` ở cùng Acc (`±1 pp`) & không thua `EGI` trên held-out sạch. **STOP:** không mở rộng frontier → chốt trade-off do nhiễu verifier. |
| **Tầng 3 (`→ 4.5`)** | **`#5`** | **Matched-Scale AR Counterfactual (`Qwen2.5-7B-Inst`, tùy chọn `+ Llama-3.1-8B-Inst`):** chạy `#1–#2` + `List-only`-style (*cấm `AR+SCOUT`*) để tách *MDLM-specific* vs *decoding-general*. | Câu hỏi "tại sao diffusion?" | `≤4h` **3090** (bản gọn 1 model) / `10–12h` (đầy đủ) | **Gọn: Có** *(tùy chọn, không gate)* / **Đầy đủ: Không** | **PASS:** định lượng rạch ròi `ΔN_eff` / `Δ#Ans` AR vs Dream (chiều nào cũng là finding hợp lệ). |
| **Tầng 3 (`→ 4.5`)** | **`#6`** | **Cross-Family MDLM (`LLaDA2.0-mini`/`SDAR`) + Tác vụ Phi-Factoid (verifier xác định: short code/SQL/constrained reasoning) + Causal Rescue (`b̂` không oracle):** test dự báo từ trajectory sớm & so với `Prompt-5`/`EGI-16` cùng compute. | `Generality 3.0` → **Top 5–10% Main / Oral** | `30–60h` B200 (`+4–8` tuần) | **Không** *(chu kỳ sau)* | **PASS:** tái lập `Where–When–How` trên model thứ 3 + phi-factoid & causal rescue `L(ΔC) ≥ 0.05` (`ΔAcc ≥ -2 pp`). |

---

## 4. Danh Sách ĐỎ & Quy Tắc Chống Luẩn Quẩn (`Stop-Loop Rule`)

**VẪN CẤM (kể cả khi nhắm `4.5/5`):**
- ❌ Đưa `Infinity-Chat` / `SVP` / `LLM-judge` / `Eq. (5)` trở lại Main.
- ❌ Quét lại grid `122` configs hoặc tune `β` nhìn vào `EGI`.
- ❌ Claim *parametric knowledge collapse*, *SOTA universal decoder*, hoặc *semantic homogenization*.
- ❌ Thêm "định lý trang trí" tương tự `Eq. (1)/(4)` — chỉ giữ toán sinh dự đoán kiểm được (`C(β)`, `E[D_2] = 2 − C`).
- ❌ Giấu `Claude-63`, `Prompt-5`, `QAMPARI EGI 0.849` ở cuối Appendix; giữ ghost baselines `M3`/`LFstart2`.
- ❌ Chạy `AR+SCOUT`, `EGI-32/64`, LLM-generated held-out mới, hoặc để Appendix phình quá `12–15` trang bảng rác (`Main ≤ 8 trang / ≤ 5 hình`).

**`Stop-Loop Rule` (hiệu lực tuyệt đối):**
Hoàn tất danh sách của con đường đã chọn → chạy **DUY NHẤT 1 lượt Verification Gate** (kiểm tra số liệu, ẩn danh, citations, tái lập từ raw predictions, `≤8` trang, 1 người đọc nguội tóm đúng luận điểm trong `≤2` câu). Lỗi vệ sinh → sửa chữ/số. **CẤM sinh thí nghiệm thứ 6. CẤM mở Vòng 3 phản biện mở rộng.**

---

## 5. Hai Con Đường Chiến Lược & Lịch Thực Thi

### Con đường 1 *(Đa số `2–1`: Astra & Claude khuyến nghị)* — Nộp `2027-01-04 AoE` (ACL 2027 Theme Track)
*Kỳ vọng thực tế: **`ARR 3.0–3.5`** (Findings vững, cửa Main hợp lý nhờ Theme Fit `5/5`, lấy review ARR làm đầu vào nâng cấp Tầng 3).*

| Ngày | Việc khóa cứng |
| :--- | :--- |
| **`28–29/12`** | Chạy `#0` (vá `knowledge.py`, `rank_chunk_size=1`, latency, `M3`/`LFstart2`, `ICLR 2027`, `momo4382`); khóa hash tập `#3` (nếu có). |
| **`30/12`** | **★ CẦU CHÌ STOP:** xác nhận `#0` PASS (alias không đánh sập `List-only ≈ Full` / `>50%` coverage). Nếu sụp → chuyển thẳng Con đường 2! |
| **`30/12–01/01`** | Hoàn tất **`#1` + `#2`** trên B200 (+ **`#3`** nếu sạch & **`#5` bản gọn `Qwen2.5-7B` `≤4h` trên `3090`** nếu dư giờ). Đóng băng số liệu `01/01` tối. |
| **`02/01`** | Viết lại Main **`≤8` trang / `≤5` hình** đúng nhánh `PASS/PIVOT/STOP` (`First-Content-Token` làm trung tâm; công khai `Claude-63`/`QAMPARI-500`/`Prompt-5`/`EGI-16`). |
| **`03/01`** | **DUY NHẤT 1 lượt Verification Gate** + sửa hình/bảng/PDF. |
| **`04/01 AoE`** | **NỘP ARR** (mục tiêu trước `18:00 AoE`). |

### Con đường 2 *(Thiểu số: Neon khuyến nghị)* — Bỏ qua `04/01`, Đầu tư chuẩn **`4.5/5`** (`+4–10` tuần)
*Phù hợp nếu không bị áp lực deadline ACL 2027 (`2027-03-15`) và muốn nhắm thẳng **Strong Accept / Oral-level** ở chu kỳ ARR/hội nghị top kế tiếp (EMNLP / NeurIPS / COLM 2027).*

- **Tuần 1–2:** Hoàn tất `#0`, xây sạch `#3` (`Natural Shared-Prefix`, `0` ép prefix) + `#4` (`Locked-Config Held-Out N≥150`, `0%` overlap dev, kiểm tay độc lập).
- **Tuần 3–4:** Hoàn tất `#2` (`Clean Timing + H_t/N_eff,t`), `#4` (**Bayes calibrated gating `σ((s−τ)/T)`** + đường cong $C(\beta)$), và `#5` (**`AR Counterfactual` đầy đủ** `Qwen2.5-7B` + `Llama-3.1-8B`).
- **Tuần 5–7:** Hoàn tất `#6` (**`LLaDA2.0-mini` / `SDAR`** + tác vụ **phi-factoid có verifier xác định** + **`b̂` causal rescue** kiểm định ngoài mẫu).
- **Tuần 8:** Viết lại `8` trang sắc gọn, Anonymous Artifact Package, Verification Gate & nộp.
