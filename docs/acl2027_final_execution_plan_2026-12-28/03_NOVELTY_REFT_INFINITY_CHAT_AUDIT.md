# Tổng Hợp 3 Biên — Phản Biện Nguy Cơ Novelty (`REFT + EGI + FFS`) & Bài Toán `Infinity-Chat` / Long-Output Generality (`Clear 4.0–4.5`)

> **Hội đồng (`3/3 exit 0`, 100% model thật, 0 fallback):** **Astra 6.3** (`gpt-6.3-astra`, `high`, `2m26s`, `18 KB`) · **Claude Opus 5.5** (`claude-opus-5-5-medium`, `3m43s`, `15 KB`) · **Neon** (`gemini-4-neon-xhigh`, `5m23s`, `25 KB`).  
> **Phiên phản biện:** `2026-12-28` · **Cập nhật quan trọng:** **Đảo chiều phiếu `2–1` trước đó** (`First-Content-Token Commitment` → **`Branch-Point Alignment` + `Late-Context Backward Suppression`**) và chốt **`IC-C (Hybrid)`** cho `Infinity-Chat`.

---

## 1. Bảng Biểu Quyết Tổng Hợp 3 Bên (`3–0` Đồng Thuận Tuyệt Đối)

| Câu hỏi chiến lược | `Astra 6.3` | `Claude Opus 5.5` | `Neon` | **Phán quyết** |
| :--- | :--- | :--- | :--- | :---: |
| **1. `REFT` (`2605.28295`) có đánh sập phương án lùi về `First-Content-Token Commitment`?** | **CÓ** *(rút phiếu cũ)* | **CÓ** *(rút phiếu cũ)* | **CÓ** | **3–0 CÓ** ✅ |
| **2. Core Insight mới tách khỏi `REFT + EGI + FFS`** | `Branch-Point Alignment` (`b` biến thiên) + `downstream-before-branch` suppression *(lưu ý `FFS` là đối thủ gần nhất)* | Sự lệch `(b, t*)` + **`Late-Context Backward Suppression`** (chỉ MDLM có) | Hai trụ cộng hưởng: `Latent Branch-Point Phase Transition` + **`Bidirectional Backward Suppression`** | **3–0 Hội tụ 2 trụ** ✅ |
| **3. Phương án xử lý `Infinity-Chat` cho chuẩn `4.0–4.5`** | **`IC-C` (Hybrid)** + *path generation* trên graph/grid (`12–32` actions) | **`IC-C` (Hybrid)** + *Countdown / Game-of-24 đa nghiệm* (tự nhiên `b>1`) | **`IC-C` (Hybrid)** + *short SQL/Python hoặc symbolic synthesis* | **3–0 `IC-C` + 1 tác vụ verifier xác định** ✅ |
| **4. Bản `2027-01-04 AoE` có còn chạm được `Clear 4.0`?** | **KHÔNG** *(trần `3.5`, kỳ vọng `3.0–3.5`)* | **KHÔNG** *(trần `3.5`, `3.5–4.0` chỉ nếu `#2+#3` pass ngay)* | **KHÔNG** *(trần `3.0–3.5`)* | **3–0 KHÔNG** ✅ |
| **5. Vai trò `#4` (held-out `N≥150` + Bayes gating `σ((s−τ)/T)`)** | Đưa held-out vào **`4.0`**; hoãn Bayes gating sau `#2–#3` | Hoãn toàn bộ `#4` sang **`4.5`** | Đưa cả held-out & Bayes gating vào **`4.0`** | **2–1: Held-out ở `4.0`; Bayes gating tùy chọn/sau `#2–#3`** |

---

## 2. Vì Sao `REFT + EGI + FFS` Đánh Sập `First-Content-Token Commitment`

> **Phát hiện nguồn trích dẫn:** `kim2026reft` **đã có trong `refs.bib:295-301`** dưới tựa v1 *"Diversifying RLVR Rollouts via First-Token Exploration"* (`arXiv:2605.28295`, Soeun Kim & **Albert No** — Yonsei Univ.) và chỉ được nhắc đúng **1 câu** ở `related.tex:10`. Bản v2 đổi tựa thành ***"Where Rollouts Begin: Low-Load, High-Leverage First-Token Diversification for RLVR"*** — và **Albert No cũng chính là tác giả senior của `EGI` (`jeon2026lcr`)**!

Nếu giữ `First-Content-Token Commitment` làm thông điệp trung tâm, bài báo sẽ bị kẹp ba mặt:
- **`REFT`** đã chiếm: *first-token concentration, low-load, high-leverage, weakly coupled to downstream correctness*.
- **`EGI`** đã chiếm: *MDLM step-1 high-entropy exploration để thoát Low-Confidence Remasking (LCR)*.
- **`FFS`** đã chiếm: *MDLM context-induced bias lên một semantic fork định trước* (**đối thủ cơ chế nguy hiểm nhất**, như Astra nhấn mạnh).

### Ma trận phân biệt 4 chiều (`REFT` vs `EGI` vs `FFS` vs `Bài của ta`)

| Trục | `REFT` (`2605.28295`) | `EGI` (`2609.34509`) | `FFS` (`2610.24795`) | **Bài của ta (Định vị mới)** |
| :--- | :--- | :--- | :--- | :--- |
| **1. Vị trí khám phá (*locus*)** | Cố định token 1 sau `<think>`. | Masked position có $\arg\max_i H_i$ ở step 1, rồi TPP. | Semantic fork định trước (vd. giới tính nhân vật). | **Latent answer-branch point $b$** biến thiên theo prompt ($b>1$ dưới natural shared prefix); ước lượng phi-oracle $\hat{b}$. |
| **2. Cơ chế thời điểm (*When*)** | Left-to-right bắt buộc (vị trí 1 = bước 1). | Can thiệp ở step 1 để tránh lọc LCR. | Quyết định fork trước mọi token ngữ cảnh khác. | **Phase transition theo bước $t^*$**: tách commit sớm *về thời gian* khỏi *về vị trí*; đo **downstream-before-branch backward suppression**. |
| **3. Estimand đo lường** | `Pass@1/8/64`, rollout diversity (RLVR). | `Pass@k`, rollout diversity (reasoning/RL). | Sampler-induced bias (định kiến/quan điểm). | **Answer-level homogenization**: conditional collision $C_t=\sum_g \pi_{g,t}^2$, valid-group mass $M_t$, $H_t$, $N_{\mathrm{eff},t}=\exp(H_t)$ (tách khỏi accuracy & broken drafts). |
| **4. MDLM vs AR** | Thuần **AR** — backward conditioning *bất khả thi về cấu trúc*. | **MDLM** — LCR & arbitrary-order TPP. | **MDLM** — confidence peeking tạo ngữ cảnh thiên lệch. | **Đối chiếu nhân quả MDLM vs matched-scale AR (`REFT`-style)**: tách phần cục bộ dùng chung khỏi **backward suppression đặc thù MDLM**. |
| **5. Dự đoán phản chứng** | Đa dạng hóa token 1 tăng `Pass@k`. | Step-1 $\arg\max H$ thắng LCR. | Fork-first giảm context-induced bias. | **(i)** Khi $b>1$ tự nhiên, explore tại $b/\hat{b}$ thắng cả `1` (`REFT`), `b+1`, và `EGI`; **(ii)** Chặn commit hậu cảnh/EOS trước $b$ giảm excess suppression & $C_t$ trên MDLM, nhưng **`= 0` trên AR**. |

### Đoạn 4 câu tiếng Anh sẵn sàng dán vào Introduction *(bản tổng hợp sạch từ 3 biên, thay cho `related.tex:10`)*
> Kim and No (REFT) show that diversifying the first token after `<think>` is a low-load, high-leverage way to broaden autoregressive RLVR rollouts, while Jeon et al. (EGI) show that low-confidence remasking traps flexibility in masked diffusion language models (MDLMs) and introduce step-1 maximum-entropy exploration. Che et al. (FFS) further demonstrate that confidence-ordered peeking biases predefined semantic forks through prematurely committed context. These works fix the decisive site at the first position, the first denoising step, or a predefined attribute slot, leaving open whether answer-level homogenization tracks where distinct valid answers naturally diverge—and whether later-position tokens committed earlier in denoising compress valid alternatives backward before that branch is resolved. We test this hypothesis via naturally shared answer prefixes, reference-free branch-point probes, schedule-frozen backward-suppression interventions with valid-group trajectories ($M_t, H_t, N_{\mathrm{eff},t}, C_t$), and matched-scale autoregressive counterfactuals, explicitly separating inference-time answer collapse from parametric knowledge collapse.

---

## 3. Vì Sao Không Thể Giữ Nguyên `Infinity-Chat` Trong Main (`3–0` Chọn `IC-C Hybrid`)

Tác giả đặt câu hỏi đúng về **nỗi lo thiếu *long-output generality*** — nhưng dữ liệu `Infinity-Chat` hiện tại **không chứng minh được *long-output diversity*** và còn tự làm yếu toàn bài nếu giữ nguyên ở Main:

1. **Không phải văn bản dài:** trên canvas `128` token, độ dài trung vị của `SCOUT` chỉ là **`24` từ (LLaDA) / `21` từ (Dream)** (`EGI`: `30 / 21.5`, `Det`: `10 / 9`).
2. **Không tăng đa dạng ngữ nghĩa có ý nghĩa thống kê:** trong các cặp *usable*, chênh lệch mean cosine `Distance` (`SCOUT − EGI`) là **`−0.003` (LLaDA)** và **`+0.010` (Dream)** — **cả 2 CI chứa `0`**. `SVP` tăng (`+0.022 / +0.024`) chủ yếu vì gán điểm `0` cho bản nháp hỏng (`Broken` giảm `10.3% → 4.5%`, `11.7% → 6.3%`; `Usable` tăng `+9.2 / +7.6 pp`).
3. **Cơ chế chính (`self-check`) tắt gần như hoàn toàn:** do `<50%` completion kết thúc trong `12` token (`method.tex:21`), self-check chỉ chạy ở **`6/50` (`12%`) LLaDA** và **`1/50` (`2%`) Dream** (tức **tắt `88%` và `98%`**!).
4. **Ablation `controls.tex:70` tự bác bỏ:** chỉ cần thêm *prefix preference* vào `LFstart2` đã tăng **`+11.96 / +12.07 pp`** usable pairs, còn full `SCOUT` **giảm `3.14 / 3.39 pp`** usable pairs so với ordinary prefix sampling. Strict format compliance của Dream rơi xuống **`84.6%`** (`<85%`), không có ground-truth branch point, `fig_long.png` thiếu CI.

**Giải pháp đồng thuận `3–0` — `IC-C (Hybrid)`:**
- **Ở Main (tối đa `2` câu *Boundary Condition*, tốn `0` GPU-giờ):** nêu trung thực rằng trên prompt mở, lợi ích đến từ giảm bản nháp gãy/ngắn (`continuation usability`), **không** từ tăng khoảng cách ngữ nghĩa có điều kiện.
- **Ở Appendix (`1` bảng minh bạch duy nhất):** báo cáo đầy đủ `SVP`, conditional `Distance` + CI, `Usable`/`Broken`, tỷ lệ bật `self-check` (`12%/2%`), `prefix-continuation` vs full `SCOUT`, và strict format compliance (`94.5%/84.6%`). *(Không bị xem là giấu kết quả âm như `IC-A`!)*
- **Thay thế ở Main bằng ĐÚNG `1` tác vụ multi-token phi-factoid có verifier xác định (`#5b`, `N=100–150`):**
  - Ba ứng viên cụ thể từ 3 biên *(chọn **DUY NHẤT 1** sau pilot gate `≤1h B200`)*:
    1. **Countdown / Game-of-24 đa nghiệm** *(Claude)* — nhanh nhất, verifier số học tất định 100%, **tự nhiên có chung tiền tố `(` / `8 ×` nên đồng thời giải luôn `b > 1`!**
    2. **Constrained Multi-Solution Path / Graph Generation** *(Astra)* — `12–32` actions, nhiều đường tối ưu chia sẻ hành lang chung tự nhiên.
    3. **Short Multi-Solution SQL / Python** *(Neon)* — `15–60` token, kiểm thử SQLite/unit-test + chuẩn hóa AST tính collision $C$.

---

## 4. Phá Catch-22: 5 Trụ Cột Thực Nghiệm & Lộ Trình `Clear 4.0` vs `Strong 4.5`

| Gói | # | Thực nghiệm (tối giản, khóa trước) | GPU-giờ (B200 / 3090) | Thời gian lịch | Tiêu chí `PASS / STOP` dạng số |
| :---: | :-: | :--- | :---: | :---: | :--- |
| **`4.0`** | **`#0`** | **Vá 10 lỗi pháp y + `refs.bib` `kim2026reft` v2 + bảng Appendix `IC-C`** (`knowledge.py` `3,150/3,150`, chunking, latency, ghost arms, `top-p=0.95`, `ICLR 2027`, `momo4382`, 3 hình) | `0.5–4h B` / `0h` | `1–2` ngày | `0/3,150` alias lệch, `0` ghost arm, latency `<5%` chênh lệch. **STOP `04/01`** nếu quá `30/12` chưa sạch hoặc `CoverageQA` đảo dấu. |
| **`4.0`** | **`#1`** | **Fair Comparison Table + `List-only` + $C=\sum_g \pi_g^2$** (`Det`, `EGI-8/16`, `Prompt-5`, `List-only`, `SCOUT`, công khai `Claude-63` & `QAMPARI EGI 0.849`) | `4–8h B` / `0h` | `0.5–2` ngày | `List-only` giữ `≥95%` `#Ans` & nhanh `≥5×`; `0` test-tuned parameter. |
| **`4.0`** | **`#2`** | **Clean Timing + *Late-Context Backward Suppression* + Trajectory (`M_t, H_t, N_eff,t, C_t`)** (`schedule-frozen`, `fresh RNG ≥3 seeds`, `k=1`; so *commit `b` trước* vs *hậu cảnh phân biệt / EOS trước `b`* vs *matched control context*) | `8–22h B` / `0h` | `2–5` ngày | **PASS:** excess suppression giảm $N_{\mathrm{eff}}$ `≥10%` hoặc `ΔC_t ≤ −0.04` (95% CI loại `0` trên 2 MDLM; tách rõ trạng thái $M_t=0$). **STOP:** CI chứa `0` cả 2 model → hủy claim backward suppression. |
| **`4.0`** | **`#3`** | **Natural Shared-Prefix Crossover (`N≥60–80`, `0` ép prefix, `0` LLM-gen) + Reference-free `b̂`** (so token `1` [`REFT`] vs `b` vs `b+1` vs `EGI`; `b̂` từ independent pilot trie / margin top-2) | `8–18h B` / `0h` | `2–7` ngày | **PASS:** `b` thắng cả `1` & `b+1` (CI loại `0`, `≥40` cặp hợp lệ; `4.5` đòi CI riêng từng model); `b̂` khớp `±1` `≥70–85%` & giữ `≥70–80%` oracle gain. **STOP:** thua/hòa `1` → hạ claim `b>1`. |
| **`4.0`** | **`#5`** | **AR / `REFT`-style Counterfactual (`Qwen2.5-7B-Inst`)** (`AR-std`, `REFT` token-1, `AR-b`; cấm `AR+SCOUT`) | `0h` / `≤4h R` | `0.5–1` ngày *(song song)* | **PASS:** chứng minh backward suppression `= 0` trên AR & định lượng rõ phần chung vs phần đặc thù MDLM. |
| **`4.0`** | **`#5b`** | **1 tác vụ Multi-Token phi-factoid có verifier xác định (`N=100–150`)** *(chọn 1 trong 3 ứng viên: Countdown / Path-Graph / Short SQL-Python)* | `6–24h B` / `0h` | `1.5–14` ngày *(tùy tác vụ)* | **Pilot (`≤1h B`):** `Det` valid `≥25%`. **Full PASS:** valid `≥35%`, `≥50%` có $b>1$, `b̂` giảm $C$ / tăng distinct valid vượt `Det`/`REFT`/`EGI` (CI loại `0`), mất validity `≤2–5 pp`. |
| **`4.0` *(2–1)*** | **`#4`** | **Clean Locked-Config Held-Out (`N≥150`, `0%` overlap dev)** *(Bayes gating `σ((s−τ)/T)` chỉ mở sau khi `#2–#3` PASS)* | `16–18h B` / `0h` | `2–4` ngày | **PASS:** giữ `≥60–70%` effect dev (CI loại `0`); nếu chạy Bayes gating thì giảm `C` / xóa sụp `Tesla`-type. **STOP:** vẫn âm `< −0.15` vs `EGI` → bỏ nhánh gating. |
| **Tổng `4.0`** | — | **Gói tối thiểu `Clear 4.0` (ACL Main)** | **`~37–88h B + ≤4h R`** | **`~1.5–4` tuần** *(dùng song song)* | **KHÔNG kịp `2027-01-04 AoE` (chỉ có 7 ngày)!** |
| **`+4.5`** | **`#5-full`** | Thêm họ AR thứ 2 (`Llama-3.1-8B-Inst`) | `0h` / `+6–8h R` | `+1–2` ngày | Khẳng định dự đoán MDLM vs AR trên 2 họ AR. |
| **`+4.5`** | **`#6`** | **Cross-Family MDLM (`LLaDA2.0-mini` / `SDAR`) + Causal Rescue (`b̂` + chặn hậu cảnh trên `T ∈ {16,32,64}`)** | `+20–36h B` / `0h` | `+2–5` tuần | Tái lập cả 2 trụ (`crossover` & `backward suppression`, CI loại `0`) trên họ MDLM thứ 3 & rescue `≥50%` support mất. |
| **Tổng `4.5`** | — | **Gói trọn vẹn `Strong 4.5` (Top 5–10% Main / Oral)** | **`~66.5–124h B + 9–12h R`** | **`~5–8` tuần** | **Chu kỳ ARR / EMNLP / NeurIPS / COLM 2027 kế tiếp.** |

---

## 5. Danh Sách CẮT / CẤM Bổ Sung (Đồng Thuận 3 Biên)

1. **CẤM hồi sinh `Infinity-Chat` thành thí nghiệm Main** (không thêm prompt/seed, không hạ ngưỡng `12` token ép self-check, không chạy lại LLM-judge để cố kéo `Distance`).
2. **CẤM mở thêm `3–4` benchmark open-ended chat / creative writing** (WildChat, AlpacaEval, MT-Bench…). Đúng **`1` slot tác vụ mới có verifier xác định** (`#5b`).
3. **CẤM biến bài báo thành "`REFT` phiên bản diffusion" hoặc nhảy sang RLVR / Math `Pass@k` (`MATH`/`GSM8K`/`AIME`)** — đi thẳng vào sân nhà của `REFT` + `EGI` (cùng lab Albert No).
4. **CẤM giữ `First-Content-Token Commitment` (`f`) làm centerpiece** dù `#3` có FAIL *(khi đó lùi về claim timing/backward suppression $t^*$, không lùi về token 1)*.
5. **CẤM dùng prefix bị ép hoặc câu do LLM sinh làm chứng cứ chính cho `b > 1`**, và **CẤM dùng oracle `b` trong inference** rồi báo cáo như phương pháp triển khai được.
6. **CẤM chạy `AR+SCOUT`, huấn luyện router `b̂` phức tạp, hay tune `β` nhìn vào `EGI`.**
7. **CẤM nộp bản vá gấp `2027-01-04 AoE` dưới danh nghĩa mục tiêu `Clear 4.0`** — nếu mục tiêu cứng là `4.0–4.5`, phải dời chu kỳ; nếu vẫn nộp `04/01`, chấp nhận thẳng kỳ vọng **`3.0–3.5` (Findings chắc / Main borderline)**.

---

## 6. Toàn Văn 3 Phản Biện & Hồ Sơ Đầu Vào
- **Hồ sơ đầu vào:** [`dossier_novelty_infinity_45.md`](./novelty_reft_infinity_audit/dossier_novelty_infinity_45.md) · [`prompt_novelty_infinity_45.md`](./novelty_reft_infinity_audit/prompt_novelty_infinity_45.md)
- **Astra 6.3 (`18 KB`):** [`delib_1_astra.md`](./novelty_reft_infinity_audit/delib_1_astra.md)
- **Claude Opus 5.5 (`15 KB`):** [`delib_2_claude.md`](./novelty_reft_infinity_audit/delib_2_claude.md)
- **Neon (`25 KB`):** [`delib_3_neon.md`](./novelty_reft_infinity_audit/delib_3_neon.md)
