# Tổng Hợp 3 Biên — Thẩm Định Review `3.5/5`, Câu Chuyện Cốt Lõi & Lộ Trình `3.5 → 4.0 → 4.5/5`

> **Hội đồng (`3/3 exit 0`, 100% model thật):** **Astra 6.3** (`gpt-6.3-astra`, `xhigh`, `4m10s`, `18 KB`) · **Claude Opus 5.5** (`claude-opus-5-5-medium`, `3m49s`, `16 KB`) · **Neon** (`gemini-4-neon-xhigh`, `5m17s`, `25 KB`).

---

## 1. Thẩm định Phản biện Bản Review Ngoài (`3.5/5`) — Đồng thuận `3–0`

**Kết luận chung:** Bản review ngoài **giỏi đóng khung câu chuyện nhưng mù kỹ thuật kiểm định** (chính tác giả review thừa nhận chưa kiểm code/raw/bibliography). Nó chấm quá cao so với mặt bằng pháp y Vòng 2 (`2.5/5`, `3/3` biên mù).

| Nhóm | Nhận định đáng chú ý | Phán quyết `3` biên |
| :--- | :--- | :--- |
| **(i) Đúng & Nên Tiếp Thu** | Theme Fit **`5/5`** (tách rõ *inference-time answer collapse* khỏi *parametric knowledge collapse*) · **`Knowledge ≠ answer availability`** · khung trình bày **`Where–When–How`** · biến **`List-only`** thành scientific finding · bổ sung trajectory **$H_t$, $N_{\mathrm{eff},t}$, valid-answer mass** · dùng **$C = \sum_g \pi_g^2$** (`E[D_2 \| both correct] = 2 - C`!) | **3–0 nhận ngay** |
| **(ii) Đúng Nhưng Nông** | `W1` (novelty vs `Jeon`/`Che`: chưa nêu phát hiện vượt early-branching) · `W2` (`19/20` forced-prefix nhưng vẫn đẩy làm centerpiece) · `W3` (trajectory chỉ mô tả, chưa tách schedule/RNG) · `W4` (xin test mới mà quên `Claude-63` đã âm!) · `W6` (vẽ Pareto trên latency bị bug) · `Eq. (1)/(4)` đúng nhưng bỏ sót lỗi mục tiêu `Eq. (3)` | **Siết thành cổng số cứng** |
| **(iii) Mù Kỹ Thuật / Quá Lạc Quan** | Bỏ sót **10 lỗi pháp y nặng**: bug `knowledge.py` **`106/3,150` alias** (`40/95` câu) · bug 3 tầng `rank_chunk_size=1` (`Det` chậm giả `2×`) · ghost **`M3`/`LFstart2`** (`T4=no`) · lệch `3×` latency (`1.37s` vs `4.1/4.0s`) · **`Claude-63` `-0.41 [-0.64, -0.18]`** ở trang 25 · **`Prompt-5` `2.42/2.36 > SCOUT 1.90/2.26`** · Table 1 thiếu `top-p=0.95` & `β` nhìn `EGI` · bỏ sót `EGI 0.849` ở QAMPARI · `Eq. (3)` đè `Tesla 7.06% → 0.07%` · `self-check` tắt `88%/98%` trên `Infinity-Chat` · `ICLR 2027 To appear` & rò rỉ ẩn danh `momo4382/QAMPARI` | **Bác `Soundness/Repro 3.5`** |

**Phản biện xác suất `45% Main / 40% Findings / 15% Reject`:**
- **Astra:** `10% Main / 40% Findings / 50% Reject`
- **Claude:** `10% Main / 35% Findings / 55% Reject` *(lên `20–25% / 45–50% / 25–30%` nếu sạch `#0` + Tầng 1 PASS)*
- **Neon:** `<10% Main / 25–30% Findings / 60–65% Reject`
→ **Cả 3 bác bỏ mức lạc quan 85% accept** trên bản thảo hiện tại.

---

## 2. Chốt Câu Chuyện & Core Insight (Giải Quyết 3 Xung Đột)

| Xung đột | `Astra 6.3` | `Claude Opus 5.5` | `Neon` | **Kết quả** |
| :--- | :--- | :--- | :--- | :---: |
| **1. `Infinity-Chat`** | **Cắt khỏi Main** (1 đoạn App.) | **Cắt khỏi Main** (1 câu Lim.) | **Cắt khỏi Main** (2 câu Lim.) | **3–0 CẮT** ✅ |
| **2. Core Insight** | **`First-Content-Token Commitment`** (`f`); `Branch-Point` là điều kiện biên | **`First-Content-Token Commitment`**; `Branch-Point` cần ≥40 natural + ≥+0.30 CI>0 | **`Branch-Point Alignment`** (`Where–When–How`); `b=1` là trường hợp riêng | **2–1: `First-Content-Token` cho `04/01`**, nâng cấp `Branch-Point` nếu natural crossover PASS |
| **3. `b̂` & `SCOUT`** | Không làm `b̂` cho `04/01`; `SCOUT`/`List-only` = diagnostic probes | Không làm `b̂` cho `04/01`; `SCOUT`/`List-only` = probes | `b̂` nội sinh để gỡ oracle (Tầng 2/3); `SCOUT` = probe | **3–0: `SCOUT` = probe** · **2–1: hoãn `b̂` sang Tầng 2/3** |
| **4. Quyết định `04/01` vs Dời** | **Con đường 1** (nộp `04/01`, kỳ vọng `3.0–3.5`) | **Con đường 1** (nộp `04/01`, cổng cắt cứng **`30/12`**) | **Con đường 2** (bỏ `04/01`, +4–6 tuần đánh `4.5/5`; nếu ép `04/01` thì cắt cứng `30/12`) | **2–1: Con đường 1 + cầu chì `30/12`!** |

*Ghi chú định vị chuẩn (rút từ `Astra` & `Claude`, tránh overclaim "first work"):*
> *Concurrent work exploits early or forked decoding in masked diffusion LMs to raise rollout diversity and Pass@k (Jeon et al., 2026; Che et al., 2026). We ask a distinct diagnostic question: when along the unmasking trajectory does answer identity become fixed, and how much probability mass over distinct valid answers survives up to that point? Using matched-count rarefaction and collision concentration $C=\sum_g \pi_g^2$, we separate inference-time suppression from missing knowledge, treat SCOUT and SCOUT-List strictly as operational probes rather than a SOTA decoder, and test whether collapse tracks the first content token or the semantic branch point.*

---

## 3. Sự Thật Thẳng Thắn Về Chuẩn `4.5 / 5` (Strong Accept / Oral-Level)

- **Có đạt `4.5/5` trước `2027-01-04 AoE` (7 ngày) không?** **`3–0`: KHÔNG (`0%`).**
- **Trần thực tế ngày `04/01`:** **`3.0 – 3.5 / 5`** *(Borderline Main / Findings vững — tận dụng Theme Fit `5/5`, không hứa `4.5`!).*
- **Khoảng cách `3.5 → 4.0 → 4.5`:**
  - **`3.5` (Borderline Main):** metric sạch 100%, `First-Content-Token` + `List-only` + trajectory $H_t/N_{\mathrm{eff},t}$, công khai kết quả âm.
  - **`4.0` (Clear Accept Main):** natural shared-prefix **crossover** sạch không ép prefix (`0` oracle), timing control chuẩn (`schedule-frozen`, `fresh RNG`, `k=1`), clean locked-config held-out mới (`0%` overlap dev).
  - **`4.5` (Strong Accept / Oral-level, cần thêm `+4–10` tuần sau `04/01`):**
    1. **Cơ chế dự báo nhân quả ngoài mẫu** (vd. dự đoán được câu nào bị collapse nặng từ trajectory sớm + *causal rescue* đúng thời điểm — Astra);
    2. **Đối chứng AR cùng cỡ** phân định rạch ròi đâu là đặc hữu MDLM vs chung cho AR (Claude & Neon);
    3. **Cross-family MDLM thế hệ 3 (`LLaDA2.0-mini`/`SDAR`) + tác vụ phi-factoid có verifier xác định** (code/SQL/constrained reasoning — Neon & Claude) **hoặc** decoder không oracle (`b̂` + calibrated gating `σ((s-τ)/T)`) vượt cả `Prompt-5` & `EGI-16` cùng compute trên preregistered test!

---

## 4. Bản Đồ Thực Nghiệm Phân Tầng (Tối Giản, Zero Lan Man)

| Tầng | # | Thực nghiệm (thiết kế tối giản) | Đóng lỗ hổng | GPU-giờ | Kịp `04/01`? | PASS / PIVOT / STOP |
| :--- | :-: | :--- | :--- | :---: | :---: | :--- |
| **Bắt buộc (`0` TN mới)** | **`#0`** | **Vá lỗi pháp y & rescore:** sửa `knowledge.py` (`3,150/3,150`), gỡ `rank_chunk_size=1` ở 3 file, thống nhất latency, xóa/định nghĩa `M3`/`LFstart2`, `top-p=0.95` Table 1, bỏ luật `β` nhìn `EGI`, ghi `EGI 0.849` QAMPARI, công khai `Claude-63`/`Prompt-5`, sửa `ICLR 2027` & `momo4382` | Toàn bộ lỗi nhóm (iii) (`2.5 → 3.0`) | `0.5–3h` B200 | **Có (hạn `30/12`)** | **Cầu chì `30/12`:** nếu sau vá alias mà `List-only ≈ Full` sụp hoặc mất `>50%` coverage gain → **dừng `04/01`**, chuyển Con đường 2! |
| **Tầng 1 (`→ 3.5`)** | **`#1`** | **Rescore Fair Table + `List-only` Replay / `C = Σπ_g²`:** ghép cặp Full vs `List-only` từ cùng state, đo `r_free − r_fixed`, đặt `EGI-16`, `Prompt-5`, `List-only` cùng wall-clock | W5, W6, `Prompt-5`, biến `List-only` thành insight | `5–10h` B200 | **Có** | **PASS:** `List-only` giữ `≥95%` `#Ans` & `≤1.5 pp` Acc chênh Full; `L(r_free − r_fixed) ≥ 0.10`. |
| **Tầng 1 (`→ 3.5`)** | **`#2`** | **Clean Timing + Step Trajectory (`H_t`, `N_eff,t`, valid-group mass, `C_t`):** khóa schedule (`hidden`), fresh RNG (`rewritten`), thêm arm `k=1` tách parallel commit `31→32` | W3, nhân quả §4.2 | `6–14h` B200 | **Có** | **PASS:** `≥70%` mass khóa sớm / `L(C_late − C_early) ≥ 0.05` (2 model). **PIVOT:** 1 model đạt → thu hẹp theo model. **STOP:** CI chứa `0` cả 2 → rút claim timing. |
| **Tầng 2 (`→ 4.0`)** | **`#3`** | **Natural Shared-Prefix Crossover (`N≥40–80`, `0` ép prefix):** `b` từ mẫu mô hình (`≥16` draws) không đọc gold; đối chiếu explore `f` vs `b` vs `b+1` | W2 (`19/20` prefix artifact, oracle `b`) | `8–12h` B200 | **Sát hạn** *(nếu đủ dữ liệu sạch)* | **PASS:** matched gain `≥+0.30` (`CI > 0`) cả 2 model & `≥60%` cặp đủ hits. **Thất bại:** hạ Branch-Point xuống Appendix, giữ `First-Content-Token`. |
| **Tầng 2 (`→ 4.0`)** | **`#4`** | **Clean Locked-Config Held-Out (`N≥150`, `0%` overlap dev) + Bayes Calibrated Gating `σ((s-τ)/T)`:** kiểm tra giảm collision `C` mà không đè đuôi đúng (`Tesla`) | W4 (`Claude-63`), lỗi `Eq. (3)` | `16–18h` B200 | **Không** | **PASS:** giảm `C ≥ 25%` ở cùng Acc (`±1 pp`) & không thua `EGI` trên held-out sạch. |
| **Tầng 3 (`→ 4.5`)** | **`#5`** | **Matched-Scale AR Counterfactual (`Qwen2.5-7B`, `Llama-3.1-8B`):** chạy song song `#1–#2` (+ `List-only`-style) tách cơ chế đặc hữu MDLM vs AR | Câu hỏi "tại sao diffusion?" | `10–12h` B200/3090 | **Không** *(hoặc bản rút gọn `≤4h 3090`)* | **PASS:** phân định định lượng *MDLM-specific* vs *decoding-general* (`ΔN_eff ≥ 2×` hoặc khác biệt `≥0.3 #Ans`). |
| **Tầng 3 (`→ 4.5`)** | **`#6`** | **Cross-Family MDLM (`LLaDA2.0-mini`/`SDAR`) + Tác vụ Phi-Factoid (verifier xác định) + Causal Rescue (`b̂` không oracle):** test dự báo từ trajectory sớm & đánh bại `Prompt-5`/`EGI-16` cùng compute | `Generality 3.0` → **Top 5–10% Main** | `30–60h` B200 (`+4–8w`) | **Không** | **PASS:** tái lập `Where–When–How` trên model thứ 3 + tác vụ phi-factoid & causal rescue `L(ΔC) ≥ 0.05` (`ΔAcc ≥ -2 pp`). |

---

## 5. Danh Sách CẮT / CẤM (Kể Cả Khi Nhắm `4.5/5`)

- ❌ **Cấm** đưa `Infinity-Chat` trở lại Main (dù còn thừa trang).
- ❌ **Cấm** quét lại grid `122` configs / tune `β` nhìn vào `EGI`.
- ❌ **Cấm** claim *parametric knowledge collapse*, *SOTA universal decoder*, hoặc *semantic homogenization* từ dữ liệu hiện tại.
- ❌ **Cấm** viết "định lý trang trí" tương tự `Eq. (1)/(4)` — chỉ giữ toán nếu tạo dự đoán kiểm được (`C(β)`, `E[D_2]=2-C`).
- ❌ **Cấm** dùng LLM-as-a-judge cho tác vụ có verifier xác định; xóa sạch `M3`/`LFstart2`.
- ❌ **Cấm** giấu `Claude-63`, `Prompt-5`, `QAMPARI EGI` xuống cuối Appendix.
- ❌ **Cấm** phình Appendix quá `12–15` trang bảng rác.

---

## 6. Hai Lựa Chọn Dứt Khoát Để Bạn Quyết Định Hôm Nay

- **Con đường 1 *(Đa số `2–1`: Astra & Claude khuyến nghị)* — Nộp `2027-01-04 AoE` vào ACL 2027 Theme Track:** Chạy **`#0 + #1 + #2`** (thêm `#3` nếu dữ liệu sạch kịp trước `01/01`). Đổi `First-Content-Token` làm trung tâm, `SCOUT` làm probe, đặt **cầu chì dừng cứng ngày `30/12`**. Kỳ vọng thực tế **`3.0–3.5/5`** (Findings vững, cửa Main hợp lý nhờ Theme Fit `5/5`, lấy review ARR làm nguyên liệu nâng cấp Tầng 3).
- **Con đường 2 *(Thiểu số: Neon khuyến nghị)* — Bỏ qua `04/01`, đầu tư `+4–10` tuần làm trọn gói `#0 → #6`:** Đánh đổi ACL 2027 Theme Track để thực sự nhắm **`4.5/5` Strong Accept** tại chu kỳ/hội nghị kế tiếp (EMNLP / NeurIPS / COLM 2027) với `b̂` phi-oracle, Bayes calibrated gating, AR counterfactual, MDLM thế hệ 3 và tác vụ phi-factoid.

---

## 7. Toàn Văn 3 Phản Biện & Hồ Sơ Đối Chiếu
- **Astra 6.3 (`18 KB`):** [`critique_1_astra.md`](./external_35_audit/critique_1_astra.md)
- **Claude Opus 5.5 (`16 KB`):** [`critique_2_claude.md`](./external_35_audit/critique_2_claude.md)
- **Neon (`25 KB`):** [`critique_3_neon.md`](./external_35_audit/critique_3_neon.md)
- **Hồ sơ đầu vào (bản review `3.5/5` + Phần B pháp y):** [`dossier_external_review.md`](./external_35_audit/dossier_external_review.md)
