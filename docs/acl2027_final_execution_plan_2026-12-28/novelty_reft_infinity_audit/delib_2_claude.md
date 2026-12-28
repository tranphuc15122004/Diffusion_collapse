# Ý kiến phản biện bổ sung (Claude Opus 5.5): Novelty trước REFT/EGI/FFS và Infinity-Chat

Tôi chỉ đọc `dossier_novelty_infinity_45.md`, không mở file nào khác. Mọi con số dưới đây lấy từ dossier đó.

---

## 1. Rủi ro novelty trước bộ ba REFT + EGI + FFS

### Phán quyết: **CÓ.** REFT đánh sập phương án dùng `First-Content-Token Commitment` làm centerpiece. Tôi rút lại phiếu trong lần bỏ phiếu `2–1` trước.

Lý do:
- Bản v2 của REFT đã tuyên bố gần như đúng điều mà centerpiece `f` muốn nói. First token bị dồn xác suất mạnh (*sharply concentrated*), không chứa logic chi tiết (*low-load*), nhưng bẻ lái cả quỹ đạo phía sau (*high-leverage*), và *weakly coupled to downstream correctness*.
- Ghép thêm EGI (thám hiểm ở step-1, chọn vị trí mask entropy cao nhất trong MDLM) và FFS (quyết định semantic fork trước trong MDLM), thì `f` chỉ còn là "REFT chuyển sang MDLM, áp vào factual QA".
- Lineage càng làm tình hình xấu hơn. Albert No là tác giả senior của cả REFT lẫn EGI. Một reviewer cùng trường phái sẽ nhận ra trong 30 giây.
- Paper hiện chỉ có 1 câu nhắc REFT (`related.tex:10`), lại dùng tựa v1. Reviewer sẽ đọc đó là né tránh.

Nhưng quay về `Branch-Point Alignment` với dữ liệu hiện tại cũng không được:
- `87/88` câu CoverageQA rẽ nhánh ngay ở token 1.
- `19/20` câu later-branch là prefix bị ép.
- QAMPARI tự nhiên cho `−0.002` / `+0.043`, cả hai CI đều chứa 0.

**Lối thoát:** đổi trục novelty từ *vị trí* sang **sự lệch nhau giữa vị trí và thời điểm commit trong denoising**. Chỉ MDLM mới có sự lệch này.

**Core Insight bất khả xâm phạm:**
- Trong MDLM, answer collapse không xảy ra "ở token đầu". Nó xảy ra ở **bước denoising $t^*$** khi span mang đáp án bị khóa.
- Một phần đáng kể của sự khóa đó do **ngữ cảnh phía sau** gây ra: các token ở vị trí > `b` (EOS, dấu câu, định dạng) được commit *sớm hơn về thời gian*, rồi bóp phân phối tại `b` ngược chiều. Ta gọi hiện tượng này là *Late-Context Backward Suppression*.
- Vì vậy, thám hiểm có hiệu quả khi nó căn đúng cặp (`b`, $t^*$), chứ không phải khi nó nhắm vị trí 1 hay vị trí entropy cao nhất.

| Trục | REFT (Kim & No) | EGI (Jeon et al.) | FFS (Che et al.) | **Bài của ta** |
|---|---|---|---|---|
| 1. Vị trí khám phá | First token cố định sau `<think>` | Vị trí mask có entropy cao nhất ở step 1 | Semantic fork định trước (vd. giới tính) | Branch point `b` của answer span, tìm không cần reference (`b̂`), **không giả định `b=1`** |
| 2. Cơ chế thời điểm | Mặc nhiên: AR commit trái → phải, vị trí 1 = thời điểm 1 | Chỉ step đầu, sau đó dùng TPP | Fork quyết định trước mọi token khác | Thời điểm khóa $t^*$ đo được trên quỹ đạo; tách được commit sớm theo thời gian khỏi commit sớm theo vị trí |
| 3. Estimand | `Pass@1/8/64` (RLVR) | `Pass@k`, rollout diversity | Bias/opinion distribution | Trajectory $H_t$, $N_{\mathrm{eff},t}$, valid-group mass, $C=\sum_g\pi_g^2$, cùng phần collapse quy được cho late-context commits |
| 4. MDLM vs AR | Chỉ AR | MDLM, không có mô hình về ngữ cảnh ngược | MDLM, fork do người định nghĩa | **Dựa trên điều kiện chỉ MDLM có:** ngữ cảnh phía sau tồn tại trước khi `b` được commit. AR không thể có backward suppression |
| 5. Dự đoán phản chứng | Đa dạng hóa first token tăng `Pass@k` | Thám hiểm vị trí entropy cao thắng LCR | Fork-first giảm bias | **(i)** Với câu shared-prefix tự nhiên, thám hiểm ở `b` > `1` và > `b+1`. **(ii)** Trì hoãn commit các vị trí > `b` làm tăng $N_{\mathrm{eff}}$ tại `b`. **(iii)** Trên AR, (ii) là rỗng và `b`-allocation chỉ trùng REFT khi `b=1` |

**Bốn câu Introduction (tiếng Anh, thay cho câu hiện tại ở `related.tex:10`):**

> Kim and No (REFT) show that in autoregressive RLVR the first generated token is low-load yet high-leverage, so diversifying it broadens rollouts, while Jeon et al. (EGI) show that low-confidence remasking in masked diffusion models suppresses this flexibility and propose high-entropy first-step exploration. Che et al. (FFS) further argue that diffusion samplers resolve predetermined semantic forks under biased early context and propose deciding such forks first. These works locate the decisive choice at the first position, the first denoising step, or a human-specified fork; none asks *when* in the denoising trajectory the answer-bearing span actually becomes determined, or *what* already-committed context determines it. We study exactly this gap in short-answer and verifiable multi-solution generation, and show that in masked diffusion models answer collapse is often triggered by later-position tokens committed earlier in time—a backward-suppression pathway that has no autoregressive analogue.

---

## 2. Infinity-Chat: trả lời thẳng cho tác giả

Lý do không phải vì "long output không quan trọng". Lý do là **dữ liệu Infinity-Chat hiện tại không đo được long-output diversity, và còn bác bỏ chính cơ chế của paper**:

1. **Không có tăng đa dạng ngữ nghĩa.**
   - Mean cosine Distance của `SCOUT − EGI` là `−0.003` (LLaDA) và `+0.010` (Dream). Cả hai CI đều chứa 0.
   - SVP tăng `+0.022` / `+0.024` gần như hoàn toàn vì *broken* giảm (`10.3% → 4.5%`, `11.7% → 6.3%`), vì SVP gán 0 cho cặp có draft broken.
   - Nói cách khác, cái đang được đo là **usability chứ không phải diversity**.
2. **Đây không phải long output.** Trung vị chỉ `24` / `21` từ trên canvas `128` token.
3. **SCOUT hầu như không chạy trên tập này.** Self-check tắt ở `88%` prompt LLaDA (`6/50`) và `98%` Dream (`1/50`). Thứ đang được đánh giá thực chất là prefix sampling cộng continuation.
4. **Ablation tự bác paper.** So với ordinary prefix sampling, full SCOUT **giảm** usable pairs `3.14` / `3.39 pp`. Trong khi đó, chỉ cần thêm prefix preference vào `LFstart2` đã cho `+11.96` / `+12.07 pp`.
5. **Định dạng và hình vẽ có lỗi.** Format compliance của Dream là `84.6%`, dưới ngưỡng `85%`. `fig_long.png` không có CI.

**Rủi ro nếu giữ trong Main:** một reviewer kỹ tính chỉ cần dòng Distance và con số self-check 88%/98% là đủ viết: *"the long-form evidence shows the method is prefix sampling that reduces truncation, not a diversity mechanism"*. Kết luận đó lan ngược lên toàn bộ narrative.

### Phiếu của tôi: **`IC-C` (Hybrid)**

- **Không chọn `IC-A`:** đây là bản resubmit ARR. Cắt sạch một kết quả đã từng có sẽ trùng đúng lỗi pháp y #6 (chôn kết quả âm), và reviewer cũ sẽ nhận ra.
- **Không chọn `IC-B`:** phải dựng lại thí nghiệm mà vẫn không có verifier, nên không nâng được Generality.
- **`IC-C`:** giữ đúng 2 câu Boundary Condition trong Main, ví dụ: *"On open-ended prompts, gains reflect fewer broken continuations, not larger semantic distance; the collapse model here does not transfer to free-form text."* Appendix có bảng minh bạch gồm Distance CI, tỷ lệ self-check bật 12%/2%, và prefix-continuation vs full SCOUT.

**Tác vụ thay thế: Countdown / Game-of-24 đa nghiệm.**
- Đáp án dài nhiều token, verifier số học xác định, mỗi bài có ≥3 nghiệm khác nhau.
- Quan trọng nhất: các nghiệm **tự nhiên có chung phần mở đầu** (`(`, `8 ×`…), nên cho ra `b > 1` mà không cần ép prefix. Một tác vụ giải đồng thời hai nút thắt: Generality và natural crossover (#3).
- Phương án dự phòng: short SQL có execution-match, đắt hơn.

---

## 3. Phá thế Catch-22: chỉnh tối thiểu trên `#0–#6`

| Thành phần | Vai trò | Điều kiện PASS / STOP |
|---|---|---|
| **`#0` Vá pháp y** | Bắt buộc, chặn mọi thứ khác. Bổ sung: cập nhật tựa v2 của REFT, viết lại Related Work | STOP toàn bộ nếu sau rescore, kết quả CoverageQA chính đổi dấu |
| **`#2` + Late-Context Backward Suppression** (thăng lên centerpiece) | Can thiệp: trì hoãn commit các vị trí > `b` cho đến khi `b` đã commit, so với lịch gốc. Đo $H_t$, $N_{\mathrm{eff},t}$, valid-group mass tại `b`. Đây là thứ REFT trên AR không bao giờ có | PASS: $N_{\mathrm{eff}}$ tại `b` tăng, CI loại 0 trên ≥1/2 model, và ≥25% mức sụt valid-group mass quy được cho late commits. STOP: CI chứa 0 trên cả 2 model thì bỏ claim (ii), lùi về paper chỉ đo trajectory |
| **`#3` Natural Shared-Prefix Crossover** (từ tùy chọn thành **bắt buộc**) | `b` vs `1` vs `b+1`, không ép prefix, không dùng câu do LLM sinh. Nguồn: QAMPARI shared-opening cộng Countdown | PASS: `b` > `1` **và** `b` > `b+1` về số nghiệm đúng phân biệt, CI loại 0, N tự nhiên ≥60, trên ≥1 model. STOP: nếu thua `1`, rút claim về `b`, chỉ giữ claim thời điểm |
| **Reference-free `b̂`** | Bắt buộc ở mức *estimator* cho 4.0: `b̂` = vị trí đầu tiên mà k draft thăm dò phân kỳ theo margin top-2, tái dùng drafts của `#2` | PASS: khớp oracle `b` (±1) ≥70% **và** giữ được ≥70% mức tăng của oracle-`b`. Causal rescue đầy đủ với `b̂` để dành cho gói 4.5 |
| **`#5` AR / REFT-style counterfactual** | Bắt buộc bản gọn (Qwen2.5-7B): so first-token allocation kiểu REFT với `b`-allocation, chạy cả can thiệp backward-suppression. Cấm AR+SCOUT | PASS (dự đoán iii): AR cho hiệu ứng (ii) ≈ 0 và `b`-alloc ≈ REFT khi `b=1`. Nếu AR **cũng** có hiệu ứng tương tự thì claim "đặc thù MDLM" sụp, phải công khai |
| **Countdown (multi-token, có verifier)** | Lấy từ `#6`, đưa vào gói 4.0. N=100–150 bài có ≥3 nghiệm. Baseline: Det, EGI, REFT-style, `b`, `b̂` | PASS: `b̂`-exploration > EGI về distinct-valid-solutions, CI loại 0, trên ≥1 model, và accuracy không giảm quá 2 pp |
| `#1` | Giữ, rút gọn vào 1 bảng | — |
| `#4`, phần còn lại của `#6` | Hoãn sang gói 4.5 | — |

Không thêm benchmark nào khác. Appendix thực tế không phình, vì Infinity-Chat thu lại còn 1 bảng và Countdown thay vào chỗ đó.

---

## 4. Ngày 04/01 và lộ trình 4.0 / 4.5

**(a) Bản `2027-01-04 AoE` có chạm được 4.0 không? KHÔNG**, nếu nói trung thực.
- Còn khoảng 6,5 ngày. Mười lỗi pháp y chưa sửa, phải viết lại narrative, và ba thí nghiệm bắt buộc mới (`#2`+BS, `#3`, Countdown) đều chưa có kết quả.
- Trần thực tế là **3.5** (Findings chắc chắn / Main borderline). Chỉ đạt **3.5–4.0** nếu `#3` và `#2`+BS đều PASS ngay lần chạy đầu trước 02/01.
- Khuyến nghị: lấy **31/12 23:59** làm cầu chì cho `#0`, và **02/01** cho `#2`/`#3`. Nếu chưa PASS thì nộp bản trung thực nhắm Findings, hoặc dời sang chu kỳ ARR kế tiếp với gói 4.0 đầy đủ.

**(b) Gói tối thiểu cho 4.0 và gói trọn vẹn cho 4.5:**

| Gói | Thí nghiệm | GPU-giờ | Thời gian | PASS / STOP |
|---|---|---|---|---|
| **4.0** | `#0` Vá pháp y + rescore | 0.5–4h B200 + CPU | 1–2 ngày | Bảng chính không đổi dấu |
| 4.0 | `#1` Fair Table rút gọn | 4–8h B200 | 0.5 ngày | Mọi baseline đều có `top-p=0.95`, `β` không chọn theo EGI |
| 4.0 | `#2` Trajectory + Backward Suppression | 10–18h B200 | 2 ngày | $\Delta N_{\mathrm{eff}}$ CI loại 0; ≥25% collapse quy được cho late commits |
| 4.0 | `#3` Natural crossover (QAMPARI + Countdown) | 12–18h B200 | 2 ngày | `b` > `1` và `b` > `b+1`, CI loại 0, N≥60 |
| 4.0 | `b̂` estimator | 2–4h B200 (tái dùng drafts) | 0.5 ngày | ≥70% khớp ±1; giữ ≥70% gain |
| 4.0 | `#5` AR/REFT gọn | ≤4h 3090 | 0.5 ngày | Hiệu ứng (ii) trên AR ≈ 0 (CI chứa 0) |
| 4.0 | Countdown đa nghiệm | 8–12h B200 | 1,5 ngày | > EGI về distinct-valid, CI loại 0; accuracy giảm ≤2 pp |
| | **Tổng gói 4.0** | **≈37–64h B200 + 4h 3090** | **≈8–12 ngày** | **Không vừa 04/01** |
| **4.5** | Toàn bộ gói 4.0, cộng thêm: | | | |
| 4.5 | `#4` Held-out khóa cấu hình (N≥150, 0% overlap) + gating `σ((s−τ)/T)` | 16–18h B200 | 2–3 ngày | Gain giữ ≥60% so với dev; không đè đáp án đúng thứ cấp |
| 4.5 | `#5` đầy đủ (+ Llama-3.1-8B) | 10–12h 3090 | 1–2 ngày | Dự đoán (iii) đúng trên cả 2 AR |
| 4.5 | `#6` Cross-family MDLM (LLaDA2.0-mini/SDAR) + causal rescue bằng `b̂` | 30–60h B200 | 4–8 tuần | Hiệu ứng (i) và (ii) tái hiện trên ≥1 họ MDLM thứ ba |

---

## 5. Danh sách CẤM cho giai đoạn mới

1. **CẤM làm lại Infinity-Chat** dưới mọi hình thức: tăng canvas, thêm judge, chạy lại seeds. Chỉ được viết lại 2 câu và 1 bảng Appendix.
2. **CẤM thêm benchmark chat mở** (WildChat, AlpacaEval, NoveltyBench…). Mọi slot tác vụ mới bắt buộc có verifier xác định, và chỉ có đúng 1 slot (Countdown).
3. **CẤM biến paper thành "REFT cho diffusion"**: không đề xuất phương pháp phân bổ rollout, không báo `Pass@k` làm metric chính, không nói về RLVR.
4. **CẤM claim "first work"** hay "first to study commitment in MDLM". Mọi câu so sánh với REFT/EGI/FFS phải chỉ ra đúng trục khác biệt trong bảng ở mục 1.
5. **CẤM giữ `f` làm centerpiece**, kể cả khi `#3` FAIL. Khi đó lùi về claim *thời điểm* ($t^*$, backward suppression), không lùi về first token.
6. **CẤM chạy AR+SCOUT** và cấm tune lại `β` hay ngưỡng self-check trên test, ở bất kỳ tác vụ nào.
7. **CẤM dùng prefix bị ép hoặc câu do LLM sinh** làm bằng chứng cho `b > 1` trong Main. `19/20` câu diagnostic cũ chỉ được nằm ở Appendix, có nhãn *synthetic*.

**Tóm lại:** REFT buộc ta bỏ "first token". Thứ còn đứng được là "**khi nào và do ngữ cảnh nào**" answer span bị khóa trong MDLM. Đó là câu hỏi duy nhất mà cả ba paper kia không trả lời được về mặt cấu trúc. Hạn 04/01 chỉ đủ cho bản 3.5 trung thực. Mức 4.0 cần thêm khoảng 8–12 ngày cho gói tối thiểu ở trên.
