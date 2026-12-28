# Phản biện ARR (blind review): *"First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models"* (\ours{} = SCOUT)

**Phạm vi đã đọc:** toàn bộ `manuscript_bundle.txt` (1.762 dòng, gồm 36 file `.tex` đang được dùng và `refs.bib`), `pre_audit.md`, và trực tiếp cả 11 hình PNG. Tôi không tạo hay sửa file nào. Vị trí trích dẫn có dạng `file:line`, theo số dòng của từng file trong bundle.

---

## 1. Tóm tắt trung lập và bản đồ luận điểm

**Vấn đề.** Khi lấy nhiều mẫu độc lập từ mDLM (LLaDA-8B-Instruct, Dream-v0-Instruct-7B), các mẫu dồn về một tập nhỏ câu trả lời đúng ("answer collapse"). Bài hỏi hai câu: (i) *ở đâu* thì nên khám phá (vị trí token mà các đáp án bắt đầu khác nhau, gọi là *branch point* $b$), và (ii) *khi nào* chọn token đó (confidence order thường điền token đầu ở bước cuối).

**Phương pháp SCOUT** (`sections/method.tex`, `sections/algorithm.tex`). Lấy tối đa 16 token mở đầu không phải stop từ nucleus 0.95. Mỗi ứng viên được hoàn thành tham lam trên canvas 16 vị trí. Mô hình tự kiểm tra bằng 3 prompt, điểm là log-odds Yes/No bị clip ±6.9 (Eq. `eq:check`). Token mở đầu được lấy mẫu theo $q(v)\propto\exp(z(v)/T+\beta s(v))$ với $T=4$, $\beta=2.5$ (Eq. `eq:open`). Phần sau được giải mã theo ưu tiên prefix trái→phải, có phạt stop sớm (Eq. `eq:order`). Chi phí kiểm tra được trừ vào ngân sách 256/512 "sequence evaluations".

**Thiết lập.** CoverageQA (50 dev / 95 eval), QAMPARI (500 simple test; 86 câu có opening chung), Infinity-Chat100 (50/50), PopQA (200), 40 câu chẩn đoán tự soạn. So với Det và 7 decoder đã công bố (EGI, SRD, EOSER, TAPS, TCT, TLC, DAEDAL). Chỉ số: Acc, R@8, #Ans, "#Ans at equal hits" (rarefaction, Eq. `eq:equal`), SVP, Usable, Distance. Phần lớn là 5 seed, bootstrap ghép cặp theo câu hỏi, Holm cho R@8 và SVP.

**Bản đồ luận điểm:**

| ID | Luận điểm | Vị trí |
|---|---|---|
| C1 | Khám phá nên đặt ở branch point: khi $b=2$, dời khám phá từ token 1 sang 2 thu thêm đáp án; khi $b=1$ thì mất | `abstract.tex:1`; `findings.tex:21-23`; Fig. `fig:first` |
| C2 | Timing có tác dụng ngay cả khi giữ nguyên vị trí: Det điền vị trí 1 ở 2 bước cuối (99.6%/100%); chọn muộn làm giảm coverage; giấu token sớm tốn 0.15/0.18; chọn muộn rồi viết lại vẫn mất 0.17/0.18 | `abstract.tex:1`; `findings.tex:38-49`; Fig. `fig:timing` |
| C3 | Tự kiểm tra completion đảo được thứ hạng mà temperature không đảo được (pair ranking 67.1→76.2, 60.6→88.3) | `findings.tex:54-56`; Table `tab:list` |
| C4 | 8 mẫu SCOUT cho nhiều đáp án đúng khác nhau hơn 40 mẫu Det | `abstract.tex:1`; `experiments.tex:16` |
| C5 | Lợi thế so với Det vẫn còn khi khớp số mẫu đúng (0.59/0.79); trên Base, coverage tăng mà Acc gần như không đổi | `experiments.tex:18`; Table `tab:paired`, `tab:base` |
| C6 | So với EGI: coverage ngang (matched), Acc +9.58/+20.95 | `experiments.tex:21` |
| C7 | Trả thẳng completion đã kiểm tra là đủ ("nearly all this coverage") | `abstract.tex:1`; `experiments.tex:31`; Table `tab:steps` |
| C8 | Proxy "vị trí 1" thất bại khi opening bị cố định ("One example is") | `experiments.tex:34`; `conclusion.tex:6` |
| C9 | Trên Infinity-Chat, lợi ích rõ nhất so với EGI là tỷ lệ cặp dùng được; Distance không tăng | `abstract.tex:1`; `experiments.tex:55` |
| C10 | Mệnh đề: tăng $\beta$ có thể tăng Acc nhưng giảm coverage | `method.tex:46-56` |
| C11 (ngầm) | Answer collapse là hiện tượng *giải mã của mDLM*, và SCOUT xử lý nó theo hướng riêng cho diffusion | Title; `introduction.tex:13-15` |
| C12 | Chuyển giao sang QAMPARI (shared openings tự nhiên và 500 câu simple) | `introduction.tex:17`; `findings.tex:28-33`; `experiments.tex:24` |

---

## 2. Điểm mạnh thực chất

1. **Thiết kế can thiệp nhân quả từng biến.** Bài sweep vị trí khám phá (Table `tab:position`), ép bước chọn token đầu, có điều kiện "hidden" (giữ token nhưng che vị trí) và "rewritten" (`findings.tex:45-49`). Đây là cách mổ xẻ tốt hơn mặt bằng các bài "decoding order → diversity".
2. **Khớp số mẫu đúng bằng rarefaction (Eq. `eq:equal`).** Đây là đóng góp phương pháp luận có giá trị: tách "ít lỗi hơn" khỏi "ít lặp hơn". Ví dụ SRD và TLC cùng khoảng 61% Acc nhưng #Ans 0.61 so với 1.25 (`coverage.tex:19`). Ngoài ra bài báo cáo cả các tập con "informative" có $m\ge2$ (`controls.tex:33`).
3. **Báo cáo trung thực các kết quả bất lợi.** QAMPARI matched không có ý nghĩa (`findings.tex:31`). Proxy thất bại (`experiments.tex:34`). LLaDA R@8 so với EGI có Holm $p=.709$ (`tables/paired.tex:50`). Table `tab:criteria` ghi rõ các tiêu chí T1/T4/T5 bị trượt. Dream rơi xuống dưới ngưỡng 85% về format (`experiments.tex:60`). Lower bound của Dream so với TLC đổi dấu khi tăng số resample, và tác giả ghi "unresolved" (`controls.tex:27`).
4. **Mệnh đề (Eq. `eq:slopes`) đúng và có ích cho trực giác.** Hệ số $(1-p_g)^{K-1}$ giải thích vì sao kiểm tra mạnh hơn lại làm mất đáp án hiếm. Tôi đã kiểm tra: $0.95^7/0.5^7=89.4$ ✓. Đẳng thức KL ở `details.tex:41-45` cũng đúng.
5. **Có ablation tách thành phần.** Table `tab:factors` tách prefix order, broad opening và check. Có thêm checked EGI, "Our first token, then Det", Fork-First (`controls.tex:58`) và replay.
6. **Tái lập tốt hơn trung bình.** Có revision checkpoint (`details.tex:19`), prompt kiểm tra đầy đủ (`details.tex:12-16`), seed, quy trình chia split (`tables/data.tex:24`), số GPU-giờ (`appendix.tex:53`), và lý do 15 run Dream bị loại (`appendix.tex:50`).
7. **Số liệu nội bộ rất nhất quán** (xem Mục 7). Tôi đã kiểm tra hơn 100 ô và không thấy lỗi số học thực sự.

---

## 3. Điểm yếu chí mạng (có thể dẫn đến Reject ở ACL Main)

### F1. Phân tích và phương pháp bị đứt mạch; phần cải thiện coverage khi đã khớp số mẫu đúng không đến từ đóng góp riêng của SCOUT
- **Location:** `method.tex:4`; `experiments.tex:21`; `controls.tex:58`; `tables/factors.tex:11,16`; `natural.tex:28`; `conclusion.tex:6`.
- **Evidence:**
  - Phát hiện trung tâm của Mục 4.1 là "khám phá tại branch point $b$". SCOUT lại *luôn* dùng vị trí 1: "*Without references, we use position one as a proxy for the branch point*" (`method.tex:4`). Kết luận thừa nhận việc định vị branch point chỉ là "*natural next step*" (`conclusion.tex:6`).
  - Trên QAMPARI tự nhiên, SCOUT so với Det matched chỉ được **0.012 [0, 0.035] và 0.000 [−0.034, 0.035]** (`natural.tex:28`). Trên 40 câu chẩn đoán với $b\ge2$, SCOUT so với left-to-right là **−0.05 và +0.03** (`tables/position.tex:15,26`).
  - So với EGI, matched chỉ **0.02 [−0.11, 0.14] và 0.08 [−0.03, 0.19]** (`experiments.tex:21`).
  - Đối chứng Fork-First (mở đầu ở nhiệt độ 1, *không kiểm tra*): matched **−0.06 [−0.19, 0.08] và +0.05 [−0.09, 0.20]** (`controls.tex:58`).
  - Bật check làm **giảm** #Ans 0.54 và 0.46 (`tables/factors.tex:11,16`).
- **Severity:** Rất cao.
- **Vì sao reviewer A\* reject:** Phần coverage matched mà SCOUT thắng Det đến từ "lấy mẫu opening sớm trên một tập ứng viên rộng". Đó chính là insight của EGI (`jeon2026lcr`), Fork-First (`che2026whogetsunmasked`) và first-token exploration (`kim2026reft`). Thành phần riêng của SCOUT là self-check, và nó chỉ đổi coverage lấy Acc. Câu chuyện "Tracing → design" trong tiêu đề và `introduction.tex:21` vì vậy là overclaim: phân tích branch point không được hiện thực hoá trong phương pháp.
- **Concrete Fix:** (a) Đóng khung lại đóng góp theo đúng bằng chứng: "self-verified opening sampling cho cùng mức recall với Acc cao hơn nhiều". (b) Hoặc hiện thực hoá branch point không dùng reference: dùng các completion tạm thời để tìm vị trí đầu tiên mà các ứng viên khác nhau, rồi kiểm tra trên QAMPARI-shared và trên 20 câu $b\ge2$. (c) Đưa Fork-First và checked-EGI lên bảng chính.

### F2. Thiếu baseline không phụ thuộc kiến trúc; kết quả trên câu trả lời ngắn không chứng minh được tính đặc thù diffusion
- **Location:** `experiments.tex:31,41`; `tables/steps.tex:18-19`; `controls.tex:64`; `appendix.tex:106,109`; `tables/left.tex`; `tables/cost.tex:11-13`.
- **Evidence:**
  - "List only (replay)" đạt **64.08/1.85 và 68.61/2.24**, tức ngang hoặc hơn SCOUT đầy đủ (63.50/1.87, 67.84/2.27). Cách này mất 0.19–0.21 s so với 1.37 s (`experiments.tex:31`). Như vậy với QA ngắn, SCOUT về bản chất là "liệt kê top-16 token đầu → greedy completion → tự kiểm tra → softmax resample". Thủ tục này áp dụng nguyên vẹn được cho mô hình **autoregressive**.
  - Table `tab:left` chỉ so AR ở $T=0.6/1.0$. Ở $T=1$, **LLaDA+SCOUT thua Llama-3.1-8B 0.55 [−0.75, −0.37]** khi matched (`tables/left.tex:16`). Dream Det vs Qwen ở $T=0.6$ lại là **+0.14** (`tables/left.tex:9`), tức Dream Det *ít* collapse hơn Qwen. C11 vì thế không được ủng hộ.
  - Một baseline prompt đơn giản (xin 5 tên, chọn ngẫu nhiên 1) đạt **2.42 và 2.36** đáp án so với 1.90 và 2.26 của SCOUT (`controls.tex:64`). Main text chỉ viết "*can exceed*" (`experiments.tex:41`).
  - Khi khớp latency, **EGI với 16 mẫu hơn SCOUT với 8 mẫu 0.47 và 0.29 đáp án** (`appendix.tex:106`). EGI 2.3 s/8 mẫu, tức khoảng 4.6 s/16 mẫu, so với SCOUT 4.1 s/8 mẫu (`tables/cost.tex:11,13`).
- **Severity:** Rất cao.
- **Vì sao reviewer A\* reject:** Không có (i) AR + cùng thủ tục enumerate-and-verify và (ii) Det/EGI + rejection hoặc best-of-N bằng self-check ở cùng mức compute, thì không thể kết luận vấn đề và lời giải là "của mDLM". Khi khớp wall-clock, chỉ số coverage chính lại nghiêng về EGI.
- **Concrete Fix:** Thêm vào Table `tab:main`: (1) Llama-3.1-8B/Qwen2.5-7B + SCOUT-style opening (top-16, greedy, 3 prompt kiểm tra, $T=4$, $\beta=2.5$); (2) Det/EGI + self-check filtering ở cùng ngân sách; (3) baseline prompting list-5 với Acc, matched #Ans và CI; (4) đường cong Acc–#Ans theo **latency hoặc FLOPs**, không chỉ theo "sequence evaluations".

### F3. Tập test bị dùng lại một cách thích nghi, điểm vận hành được tune theo đối thủ mạnh nhất, và khả năng tổng quát hoá còn yếu
- **Location:** `coverage.tex:7`; `details.tex:22-27`; `method.tex:59`; `tables/grid.tex:35`; `experiments.tex:24`; `appendix.tex:90-92`; `tables/paired.tex:50`; `controls.tex:13-17,27`.
- **Evidence:**
  - "*We had seen baseline and earlier decoder results on CoverageQA and Infinity-Chat before selecting SCOUT*" (`details.tex:27`). Các biến thể M3 và LFstart2 đã được chạy trên test (`tables/criteria.tex:20`, `appendix.tex:56`). Có 122 cấu hình được so trên dev (`details.tex:22`).
  - Luật chọn $\beta$ được định nghĩa **theo EGI**: "*largest β … whose expected R@8 is not below that of EGI in any group*" (`tables/grid.tex:35`). Kết quả là R@8 trên test của LLaDA ngang EGI ($p_{\text{Holm}}=.709$). "Acc cao hơn ở cùng recall" vì vậy phần lớn là hệ quả của cách chọn điểm vận hành.
  - **91% và 83%** lợi ích matched so với Det nằm ở 47 câu có độ trùng alias cao với dev. Trên 48 câu còn lại chỉ còn 0.11 và 0.26 (`experiments.tex:24`). Ở nhóm "lower" của Fig. `fig:overlap`, **#Ans của SCOUT trên LLaDA (khoảng 1.03) thấp hơn EGI (khoảng 1.08)**. Chỉ 6/48 câu không chung alias nào với dev (`appendix.tex:90`).
  - Sau Holm, R@8 của LLaDA **không có ý nghĩa** so với EGI, TLC, DAEDAL, TCT (`tables/paired.tex:50`).
  - Trên QAMPARI-500 với LLaDA: R@8 của SCOUT 0.839 thấp hơn TLC 1.130, DAEDAL 1.005 *và EGI 0.849*; Acc 3.40 thấp hơn Det 4.175 (`controls.tex:13-17`). Tiêu chí R@8 đã định trước bị trượt (`controls.tex:27`).
- **Severity:** Cao đến rất cao.
- **Vì sao reviewer A\* reject:** Garden of forking paths trên đúng các tập test. Lợi ích tập trung ở những câu giống dev, và benchmark chuyển giao duy nhất ở quy mô lớn thì cho kết quả gần sàn. Reviewer sẽ kết luận: "*generalization not established*".
- **Concrete Fix:** (a) Thêm một held-out mới hoàn toàn, chưa từng thấy kết quả: một bộ multi-answer công khai khác, hoặc CoverageQA-style được tạo và **xác thực thủ công**. 63 câu Claude ở `controls.tex:73` cho kết quả **−0.41 [−0.64, −0.18]** so với EGI trên LLaDA, và kết quả này phải được đưa lên main text. (b) Báo cáo toàn bộ đường Pareto Acc–#Ans của SCOUT và EGI, vì EGI chỉ được thử tăng $T$ ở token đầu (`tables/trade.tex:21-22`). (c) Đưa phân tích overlap và giới hạn "prior evaluation" vào phần Limitations.

---

## 4. Điểm yếu nghiêm trọng cần sửa hoặc bổ sung thực nghiệm

**W1. C1 (vị trí so với lựa chọn) bị gây nhiễu bởi loại prompt.**
- **Location:** `tables/items.tex:9-49`; `findings.tex:26`; `appendix.tex:12`.
- **Evidence:** Có 19/20 câu nhóm "later" là prompt bắt buộc prefix ("*starts with the word …*"). Nhóm $b=1$ chủ yếu là câu "multi-word N". Khám phá token 1 trên câu bắt buộc prefix gây lỗi một cách cơ học (ví dụ *San Francisco* cho câu hỏi "Santa", `appendix.tex:12`). Các hàng $b=3$/$b=4$ của Fig. `fig:first` chỉ có $n=2$–3 câu nhưng hiển thị "+2.00", "+1.83".
- **Thêm:** Danh sách đáp án chẩn đoán "*identify neither their authors nor independent validation*" (`tables/data.tex:28`). Với các câu mở như "*multi-word musical genre*" ($G=15$), khám phá rộng ở $b=1$ dễ sinh ra đáp án đúng nhưng không được tính điểm.
- **Fix:** Thiết kế cân bằng: cùng một tập đáp án, chỉ đổi khung prompt (bài đã làm với "One example is", nên mở rộng ra cho $b=2,3$). Xác thực danh sách đáp án bằng người hoặc nhiều nguồn. Bỏ hoặc gộp các ô $n<5$ trong heatmap.

**W2. Diễn giải timing chưa tách được các cơ chế.**
- **Location:** `findings.tex:38-49`; `limitations.tex:7`; `appendix.tex:69-71`.
- **Evidence:**
  - "Rewriting … reusing the seed" khiến hai lượt dùng chung ngẫu nhiên.
  - "Hidden" làm thay đổi lịch điền các vị trí khác, và chính tác giả đã nói vậy.
  - "First token, last choice" phần lớn là hệ quả cơ học của confidence ranking: vị trí có entropy cao nhất bị điền sau cùng. Đây là luận điểm trung tâm của `jeon2026lcr`.
  - Đo trực tiếp effective opening count chỉ có 1 seed, và **Dream trượt ngưỡng đã định trước** (75% [58, 96], `appendix.tex:71`).
- **Fix:** Chạy rewrite với seed độc lập. Báo cáo phân phối biên của token mở đầu (entropy, support) ở từng điều kiện với ≥2 seed. Thêm điều kiện "late + seed mới".

**W3. Infinity-Chat: lợi ích không đến từ check, và SVP gộp usability với diversity.**
- **Location:** `experiments.tex:50-57`; `appendix.tex:112`; `controls.tex:70`; `details.tex:63-67`.
- **Evidence:**
  - Verification chỉ chạy trên **6/50 prompt (LLaDA) và 1/50 (Dream)**.
  - So với prefix sampling thông thường, SCOUT đầy đủ **mất 3.14 và 3.39 điểm usable pairs** (`controls.tex:70`).
  - Det có Broken 24.2% và 32.8%, độ dài trung vị chỉ 10 và 9 từ. Baseline này thực chất đang gặp vấn đề EOS sớm, nên khó gọi là "chuẩn".
  - SVP gán 0 cho cặp hỏng, nên chủ yếu đo usability. Distance trong cặp usable: −0.003 và +0.010, CI chứa 0.
  - Canvas 128 token (trung vị 24 từ) khó gọi là "longer responses" hay long-form.
- **Fix:** So với prefix-$T{=}0.6$ và với EGI + phạt stop sớm. Báo cáo Distance và Ideas ở cùng độ dài (length-controlled). Không đưa SVP làm cột chính trong Table `tab:main`. Đổi tên thành "short open-ended responses".

**W4. Công bằng về compute và latency.**
- **Location:** `method.tex:69`; `tables/cost.tex`; `experiments.tex:31`.
- **Evidence:** "Sequence evaluation" không phải FLOPs: completion dùng canvas 16, kiểm tra dùng prompt ngắn, Det dùng 64 vị trí. Det và EGI "*both use 64 calls and the same token counts*" nhưng mất 11.3 s so với 5.6 s (`tables/cost.tex:12-13,23`), tức chênh lệch đến từ cài đặt. "*We did not profile individual operations.*" Có mâu thuẫn số latency (Mục 7, mục #2).
- **Fix:** Báo cáo FLOPs hoặc token-forward thực tế. Dùng một implementation chung cho Det, EGI và SCOUT. Vẽ coverage theo wall-clock.

**W5. Tune không đối xứng giữa SCOUT và baseline.**
- **Location:** `details.tex:22`; `appendix.tex:44`; `tables/trade.tex`; `tables/roles.tex`.
- **Evidence:** SCOUT có 122 cấu hình, 16 ứng viên, 3 prompt, $T$, $\beta$, cùng các hằng số 0.15, 18, 32, $f=0.05$, ngưỡng 12, top-512 và clip 6.9. Các baseline block dùng $T=0.6$, không truncation, cấu hình mặc định. SRD greedy (SVP = 0) là strawman cho bài toán diversity. EGI chỉ được quét $T$ ở token đầu theo chiều tăng. Tên "Det" gây hiểu lầm là giải mã tất định, trong khi Det vẫn lấy mẫu ở $T=0.6$.
- **Fix:** Cho mỗi baseline một ngân sách tune tương đương trên dev (lưới $T$, top-p, min-p). Loại SRD khỏi so sánh diversity hoặc ghi chú rõ. Đổi tên Det thành "Conf" hoặc "ConfOrder".

**W6. Độ chặt thống kê và các lần "trượt" tiêu chí đã định trước.**
- **Evidence:**
  - Holm chỉ áp cho R@8 và SVP. Matched #Ans, là chỉ số mà bài coi trọng nhất, không được hiệu chỉnh đa so sánh.
  - Nhiều tiêu chí bị trượt: T1, T4, T5 (`tables/criteria.tex`), format 84.6% < 85% (`appendix.tex:121`), QAMPARI R@8 (`controls.tex:27`), effective opening count của Dream (`appendix.tex:71`).
  - Seed được "extending the initial two" lên 5 (`experiments.tex:11`). Nếu quyết định mở rộng phụ thuộc vào kết quả 2 seed thì đây là optional stopping.
  - SRD Dream không tất định (64/95 rồi 62/95, `appendix.tex:50`). Danh sách ứng viên khác nhau giữa các run ở 19 và 24 câu (`appendix.tex:84`) dù về lý thuyết phải tất định theo prompt.
- **Fix:** Holm cho matched #Ans. Một bảng tổng hợp "planned vs. met". Giải thích nguồn non-determinism (bf16, batch) và báo cáo phương sai giữa các run.

**W7. Phạm vi tổng quát hoá hẹp.** Chỉ có 2 họ mô hình 7–8B, tiếng Anh, câu trả lời rất ngắn (`limitations.tex:4`). Block diffusion (LLaDA2.0-mini, SDAR) chỉ xuất hiện trong pilot random-order trên 20 câu (`tables/partner.tex`), và **chưa từng chạy SCOUT**. Base model dùng few-shot.

**W8. Độ hợp lệ của đánh giá.**
- Với vận động viên, chỉ khớp họ, nên "*can credit a wrong given name*" (`appendix.tex:41`).
- 120 câu dev do Claude Opus 5.6 sinh "*without documented manual validation*" (`details.tex:22`).
- Rating dùng 3 LLM judge. Một judge cùng họ với mô hình sinh dữ liệu dev. Tên "Gemini 4 Neon/Hydrogen" thiếu version hoặc ngày API chính xác. Judge được dặn "*ignoring truncation*". Mỗi phương pháp chỉ có 1 draft/prompt (`appendix.tex:115`). Dream: 0.22 [−0.11, 0.56].

**W9. Độ rõ ràng và tính tự chứa của main text.**
- "M3", "LFstart2" **không được định nghĩa ở đâu cả** (`tables/criteria.tex:20`, `appendix.tex:56`, `controls.tex:43,70`).
- Bằng chứng then chốt nằm ở appendix: Table `tab:paired` (kiểm định chính), `tab:list`, Fig. `fig:method` (được dẫn từ `method.tex:41`), `tab:grid`, `tab:natural`.
- Quy ước "X và Y = LLaDA và Dream" khiến gần như mọi câu có hai số đều mơ hồ. Ví dụ `natural.tex:25`: "*398 and 411 … 126 and 148 … We retain the 123 and 196 draws with no intervention*" không rõ cặp số là theo decoder hay theo model.

---

## 5. Audit claim–evidence, toán học và thuật toán

**Toán học (đã kiểm tra từng phương trình):**
- Eq. `eq:coverage`: $D_1=\sum_g a\pi_g=a$ ✓. Xác suất lặp khi có 2 mẫu đúng là $\sum\pi_g^2$ ✓. Giả định các draft i.i.d. là hợp lệ vì SCOUT dùng chung $q$ cố định theo prompt. Tuy nhiên danh sách ứng viên lại thay đổi giữa các run (`appendix.tex:84`), nên "cố định theo prompt" chỉ đúng trong một run.
- Mệnh đề (Eq. `eq:slopes`): $q'=q(s-\mathbb{E}_q s)$ ⇒ $p_g'=\mathrm{Cov}_q(s,c_g)$ ✓; $D_K'=K\sum(1-p_g)^{K-1}p_g'$ ✓. Đây là một phép đạo hàm một dòng, nên gọi là "Proposition" là hơi phóng đại. Nên gọi là "Observation". Mệnh đề cũng ngầm giả định $c_g$ không phụ thuộc $\beta$, điều này đúng vì continuation được cố định.
- Đẳng thức KL (`details.tex:41-45`) ✓.
- Slope trung bình: $(2.56+2.25+0.99+1.27)/4=1.7675≈1.77$ ✓; $(-0.260-0.312-0.340-0.302)/4=-0.3035$ ✓. Khớp với sai phân trong Table `tab:grid` (2.25→2.5: +2.0 điểm/đơn vị; 2.5→3: +1.4).
- Clip 6.9 ≈ logit(0.999) = 6.907 ✓.
- Chi phí: $1+32+32+2=67$; $\lfloor189/8\rfloor=23$ bước, canvas 46 ✓. Có một điểm cần làm rõ: với Infinity-Chat, khi bỏ qua bước kiểm tra thì $R\approx17$, nên $N=61$ và canvas 122 < 128 của Det. Điều này không được nói rõ.
- Fig. `fig:method`: tỷ lệ Toyota/Chrysler ở $T=4$ là 11.64/4.85 = 2.40, suy ra $r_{T=1}=2.4^4≈33$, suy ra $r_{T=0.6}=33^{1/0.6}≈343$ ✓ 340:1. Tính lại $p_4 e^{2.5s}$: Ford/Chevrolet ≈ 1.376 so với hình 1.364; Ford/Chrysler ≈ 5.51 so với 5.48 ✓ (sai lệch do làm tròn $s$). Tỷ lệ completion được chấp nhận ở $T=0.6$ là 6.97+5.66+2.00+0.16+0.10 = 14.9% ≈ 0.15 ✓; sau check là 98.93% ≈ 0.99 ✓.

**Algorithm 1 (`sections/algorithm.tex`):**
- Dòng 8 và 17 lặp cùng điều kiện "If $|V|\ge2$" (lỗi trình bày).
- Thuật toán **bỏ sót** các phần sau: phạt stop sớm $r_i$, cơ chế đảm bảo bao gồm $f=0.05\ell_L$ "from step three", việc lấy mẫu tập con $\propto\exp(\sum u_i)$ được cài đặt thế nào (đây là conditional Poisson sampling, và độ phức tạp tính toán không được nêu), stop draw trên canvas $2N$ so với phân phối cache trên canvas gốc (`details.tex:59`), và việc trả completion trực tiếp ở chế độ "List only".
- Mô tả "*deliberately simple*" (`conclusion.tex:6`) mâu thuẫn với khoảng 15 siêu tham số.

**Nhân quả so với tương quan:**
- "*Fewer errors alone cannot explain these gains*" (`experiments.tex:18`): ✓ được ủng hộ nhờ phép matched.
- "Gains concentrate on overlap": đây là tương quan và bị gây nhiễu bởi kích thước danh sách đáp án (26 so với 8) và chủ đề (40 câu về quốc gia so với 8), như `appendix.tex:92` thừa nhận. Tác giả cần hồi quy matched gain theo |answer set|, overlap và chủ đề.

**Bảng đối chiếu claim:**

| Claim | Phán định | Lý do chính |
|---|---|---|
| C1 | **Partially Supported** | Đúng trên prompt bắt buộc prefix; trên QAMPARI tự nhiên, matched branch−first là −0.002 và +0.043 (CI chứa 0) |
| C2 | **Partially Supported** | Có hiệu ứng, nhưng bị gây nhiễu bởi seed dùng chung và lịch điền thay đổi; cơ chế chưa tách được |
| C3 | **Supported** | Table `tab:list`, CI hẹp |
| C4 | **Supported, nhưng framing quá đà** | So với Det ở $T=0.6$, baseline yếu nhất. EGI-16 > SCOUT-8 |
| C5 | **Supported** | Table `tab:paired`, `tab:base` |
| C6 | **Supported về Acc; coverage chỉ ngang** | Lợi thế coverage được *thiết kế sẵn* qua luật chọn $\beta$; latency gấp khoảng 1.75 lần |
| C7 | **Supported** | Nhưng làm yếu vai trò của continuation order trên QA ngắn |
| C8 | **Supported (1 seed)** | `controls.tex:67` |
| C9 | **Supported như đã phát biểu; Overclaimed nếu quy công cho "checking"** | Check chỉ chạy trên 6/50 và 1/50 prompt; prefix sampling cho nhiều cặp usable hơn |
| C10 | **Supported** | Table `tab:factors` |
| C11 | **Overclaimed / Unsupported** | Table `tab:left` cho kết quả lẫn lộn; không có AR + cùng thủ tục |
| C12 | **Partially Supported / yếu** | QAMPARI-500 gần sàn (73 và 102 câu có ít nhất một mẫu đúng); LLaDA trượt tiêu chí |

---

## 6. Audit thực nghiệm, baseline, ablation và độ chặt thống kê

| Khía cạnh | Đánh giá | Bằng chứng / Yêu cầu |
|---|---|---|
| Khớp budget | Khớp theo *sequence evaluations*, không khớp FLOPs hay latency | `tables/cost.tex`. Cần FLOPs và đường coverage theo wall-clock |
| Baseline | Đủ số lượng (8), **thiếu AR+verify, Det/EGI+verify, prompting list-k ở main, sampling without replacement** | Bài đã có danh sách 16 ứng viên chứa trung bình 4.4/5.6 đáp án đúng (`tables/list.tex:10-11`) nhưng chỉ đạt 1.87/2.27. Việc giữ "independent draws" (`related.tex:7`) cần lý giải thực tiễn hơn |
| Tune trên dev và dùng lại test | **Có rủi ro** | `details.tex:27`; luật $\beta$ dựa trên EGI; 122 cấu hình |
| Đối chứng tự nhiên và tường minh | Tốt: "One example is", QAMPARI-shared, Fork-First, checked EGI | QAMPARI-shared chỉ có 14/166 và 30/166 cặp đủ thông tin (`natural.tex:11-14`) |
| Metric | Rarefaction tốt. R@8 và #Ans phụ thuộc chất lượng alias | Matching vận động viên lỏng; nên thêm kiểm tra bằng người trên một mẫu đáp án "uncredited" |
| N | 95 câu, CI của Acc rộng khoảng ±6 điểm | Nhiều so sánh Acc không có ý nghĩa (dấu tròn trong Table `tab:main`) |
| Phương sai theo seed | Chỉ thấy CI bootstrap theo câu hỏi, sau khi đã trung bình hoá seed | Cần độ lệch chuẩn giữa các seed, hoặc bootstrap hai tầng (câu × seed) |
| Đa so sánh | Holm cho R@8/SVP ✓; matched #Ans thì không | Bổ sung |
| Độ phủ mô hình | 2 Instruct + 2 Base; block diffusion chỉ có pilot | Chạy SCOUT trên LLaDA2.0-mini/SDAR |
| Tổng quát hoá | Yếu (F3) | Cần held-out mới |
| Judge | 3 LLM, κ 0.87–0.94, 1 draft/prompt | Cần judge mở và tái lập được, nhiều draft hơn, đánh giá có kiểm soát độ dài |

---

## 7. Audit nhất quán số liệu giữa text, bảng, hình và appendix

**Các sai lệch hoặc điểm đáng ngờ:**

1. **Tóm tắt QAMPARI bị bỏ sót.** `experiments.tex:24`: "*TLC and DAEDAL both have higher mean recall than SCOUT on LLaDA*". Theo `controls.tex:14,17`, **EGI 0.849 cũng > SCOUT 0.839**, và #Ans bằng nhau (0.084). Text bỏ qua EGI.
2. **Latency mâu thuẫn.** `experiments.tex:31` nói "*1.37 seconds for both full decoders in the same run*" (12 câu dev). Table `tab:cost` (`tables/cost.tex:11`) cho **4.1/4.0 s** với SCOUT trên "*12 closed … development requests*". Chênh khoảng 3 lần mà không có giải thích. (1.37/0.19 = 7.2× ✓ và 1.37/0.21 ≈ 6.5–6.6× ✓, khớp với `appendix.tex:84`.)
3. **Nhóm overlap thấp: 0.11 hay 0.10.** `experiments.tex:24` ghép seed giống nhau; `appendix.tex:92` dùng mọi cặp seed. Hai con số cho "cùng" một đại lượng nên được ghi rõ là hai cách ghép.
4. **SRD trên Dream được dùng có chọn lọc.** Bảng tiêu chí dùng 67.37% (64/95, run đầu; `tables/criteria.tex:20`). Table `tab:main` dùng 65.26% (62/95, rerun; `appendix.tex:50`). Bảng tiêu đề chọn giá trị thấp hơn của baseline. Với 5 seed SCOUT vẫn cao hơn (67.84), nhưng cần thống nhất hoặc báo cáo cả hai.
5. **Hai định nghĩa "broad opening".** `findings.tex:19,54` dùng tối đa 8 token, căn bậc 4, 2 seed: +0.83/+0.86 và −8.5/−7.5 điểm. `tables/steps.tex:11` và `tables/factors.tex:10,15` dùng 16 ứng viên, $T=4$, canvas ngắn hơn: +0.96/+1.12 và −11.92/−11.21. Cùng một tên gọi cho hai can thiệp khác nhau.
6. **Fig. `fig:story` không nói là raw hay matched.** Panel "Change in #Ans" (≈0.81/1.28/1.15/0.80) khớp với hiệu raw của Table `tab:main`/`tab:base` (1.87−1.06, 2.27−0.99, 2.69−1.54, 2.37−1.57). Giá trị matched trong Table `tab:paired` là 0.59/0.79/0.94/0.63. Caption (`controls.tex:38`) cần ghi rõ "raw".
7. **Chiều của hiệu ứng matching ở "rewritten" trên LLaDA đáng ngờ.** Raw loss = 1.43−1.18 = **0.25**, matched loss = **0.17** (`appendix.tex:69`, `fig_timing`), trong khi rewritten có Acc *cao hơn* early 1.58 điểm (`findings.tex:49`). Thông thường matching sẽ làm loss *tăng*, như trên Dream (0.17 raw → 0.18). Có thể do không đồng nhất giữa các câu hỏi, nhưng cần giải thích. Tương tự, hidden trên Dream có raw 0.62 và matched 0.18, cho thấy phần lớn là do lỗi.
8. **Đối xứng hoàn hảo ở Table `tab:natural` (Dream):** ΔAcc branch−first là +3.69, branch−prefix là −3.69 (`natural.tex:13-14`). Có thể là trùng hợp (49/1.328 draft), nhưng nên kiểm tra lỗi copy.
9. `findings.tex:21`: "0.53" (LLaDA, $b=1$). Từ Table `tab:position`: 0.55 − (0.08+0.03−0.03)/3 = 0.523. Đây là sai lệch làm tròn, chấp nhận được nếu ghi rõ là tính từ số chưa làm tròn.
10. `introduction.tex:17`: "*87 of 88*" là một con số duy nhất, trong khi branch point phụ thuộc tokenizer (98.3% và 98.1%, `findings.tex:16`). Cần nói đây là theo tokenizer nào.
11. `findings.tex:26` ("*19 and 18 later cases, 18 per model require a prefix*") và `appendix.tex:12` ("*20 later branches, 19 … require a prefix*"). Đúng sau khi đối chiếu với Table `tab:items` (LLaDA: 14+2+3 cộng HP; Dream: 13+3+2 cộng HP và treaty), nhưng rất khó theo dõi.
12. `method.tex:66` (≤2 từ: 6.3%/11.9%) và `experiments.tex:57` (tỷ lệ hỏng: 11.3%/17.1%) cùng gọi là "same opening rule + confidence order" nhưng là hai metric khác nhau. Dễ gây nhầm.
13. Fig. `fig:beta`: đường cong mượt giữa β = 0 và 1 có đỉnh khoảng 3.05 (#Ans) và khoảng 5 pp (margin) nhưng **không có điểm lưới** trong khoảng này. Cần nói rõ đường cong được tính giải tích từ danh sách đã lưu hay chỉ là nội suy spline.

**Các nhóm đã kiểm tra và khớp:**
- `tab:main` ↔ `tab:paired`: cả 48 ô Acc/R@8/SVP của Instruct.
- `tab:base` ↔ `tab:paired`: 48 ô, sai lệch làm tròn ≤0.01.
- `tab:steps` ↔ `tab:factors`: 12 ô.
- `tab:main` ↔ `tab:open` ↔ `tab:trade` ↔ `tab:steps` ↔ `fig_teaser` (51.24/0.99; 67.84/2.27).
- `fig_first_token` ↔ `tab:position`: tổng có trọng số theo $n$, ví dụ 1.451 và 1.581 khớp 1.45 và 1.58; nhóm "after token 1" khớp +0.65, +0.15, +0.30 và −0.15, +0.83, +0.30, +0.18.
- Tương tác 1.29+0.48 ≈ 1.76; $b$ so với $b+1$ (raw 1.005 và 1.31, matched 1.02 và 1.49, chiều hợp lý).
- `fig_beta` ↔ `tab:grid` (margin 3.4, 4.5, 0.2, −1.4).
- `fig_long` ↔ `tab:open`.
- `fig_overlap` ↔ 91.4% và 83.3% (từ 47×1.09 và 48×0.10; 47×1.32 và 48×0.26).
- `fig_more_drafts` ↔ text (0.39, 1.06, 0.47, 0.29, 0.65, 0.52).
- Regeneration 775/1.672 = 46.35%, 1.009/1.860 = 54.25%.
- 7.600 = 95×8×5×2; 39 = 2+37 lần stop ngay.
- Split 145 = 50+95; 86 = 48+38; 83 = 46+37; 1.328 = 166×8.
- 47 = 46+3−2.
- Usable gain 9.2×28/100 = 2.58 ✓, 7.6×28/100 = 2.13 ✓.
- Δ checked-EGI 11.21 và 17.74 ✓.

---

## 8. Audit hình vẽ, bảng biểu, trình bày, format và page limit

**Từng hình:**
1. **`fig_teaser`.** Rõ ràng, màu xanh/xám ổn với người mù màu. Nhãn "Accuracy" và "#Ans" đặt *dưới* số thay vì làm tiêu đề cột. Chỉ có Dream. Tiêu chí chọn ví dụ được nêu minh bạch (ID 014), nhưng đây vẫn là một ví dụ cherry-pick có điều kiện.
2. **`fig_first_token`.** Heatmap teal/nâu phân biệt được. Chữ số "n" màu xám và nhỏ. Các ô có $n=2$–3 được tô đậm như các ô $n=20$. Panel phải có trục x không đều (1, 4, 8, …, 31, 32) mà **không có ký hiệu ngắt trục**. Trục y của #Ans bắt đầu từ 1.0, phóng đại cú rơi. **Không có CI**.
3. **`fig_timing`.** Gọn. Nên thêm loss raw bên cạnh matched và giá trị số.
4. **`fig_beta`.** Đường cong giữa các điểm lưới không được giải thích (Mục 7, mục #13). Tiêu đề panel phải "(pp)" sát mép phải, có nguy cơ bị cắt.
5. **`fig_long`.** Dumbbell nối LLaDA với Dream, tức nối hai mô hình khác nhau bằng một đường, gây hiểu sai. **Không có CI** dù text nhấn mạnh "intervals span zero". Trục bị cắt (60–100; 0.12–0.20).
6. **`fig_predicted`.** Chồng chéo nặng ở vùng 60–70%. Error bar mảnh, màu nhạt, khó đọc. Marker "+" lồng trong ô vuông khó phân biệt.
7. **`fig_more_drafts`.** Trục x thang log nhưng không ghi. Vùng CI của SCOUT và EGI chồng nhau thành màu xám-xanh khó tách. Màu Det và DAEDAL (xám đậm và xanh thép) gần nhau khi in đen trắng. Marker khác nhau giúp phần nào.
8. **`fig_method`.** Đây là hình tốt nhất: dạng bảng-hình, minh hoạ được cả mặt hại (Tesla 7.06% → 0.07%). Nhưng hình nằm ở appendix mà lại được dẫn từ main text (`method.tex:41`). Không rõ "Other 9" (44.77% ở $T=4$) đúng hay sai.
9. **`fig_overlap`.** Rõ. Nên ghi số trên panel phải. Đáng nhấn mạnh trong text rằng ở nhóm lower trên LLaDA, SCOUT ≤ EGI.
10. **`fig_story`.** Không ghi rõ raw hay matched (Mục 7, mục #6). Dùng "LLaDA Instruct", không thống nhất với phần còn lại của bài ("LLaDA").
11. **`fig_cut`.** Tốt, có ghi số. Thiếu Det và EGI để làm tham chiếu (dù hai decoder này đã có top-p).

**Bảng và trình bày:** Có 18 bảng dữ liệu, nhiều bảng dùng `adjustbox{max width}` (`grid`, `cost`, `base`, `list`, `criteria`, `trade`, `factors`, `paired`). Font sau khi co có thể nhỏ hơn mức dễ đọc, cần kiểm tra trên PDF. `tables/items.tex` là float `[p]` chiếm cả trang. Văn phong kiểu sổ tay thí nghiệm: câu ngắn, mật độ số liệu rất cao, ít câu dẫn dắt.

**Format:** A4 ✓. Limitations bắt đầu ở trang 8, nên phần thân ≤ 8 trang ✓. Build sạch (1 underfull vbox, vô hại).

**Ẩn danh:**
- Tác giả để "Anonymous ACL submission" ✓; không thấy comment nào lộ danh tính.
- Rủi ro (a): mirror HF `momo4382/QAMPARI` (`tables/data.tex:26`). Nếu đây là tài khoản của tác giả thì sẽ lộ danh tính. Nên dùng nguồn chính thức hoặc mirror ẩn danh.
- Rủi ro (b): tên judge "Gemini 4 Neon/Hydrogen" (`appendix.tex:115`). Nếu đây không phải tên công khai thì có thể gợi ý affiliation. Cần dùng tên và version công khai.

---

## 9. Audit Related Work, citation (`refs.bib`), Limitations và Ethics

**Định vị novelty.** Các công trình gần nhất là `jeon2026lcr` (EGI: confidence order "bẫy" tính linh hoạt, lấy mẫu sớm ở vị trí entropy cao), `wu2026coverage` (*When Does Decoding Order Cost Coverage in dLLMs?*), `che2026whogetsunmasked` (Fork-First), `kim2026reft` (first-token exploration), `ni2026flexibility`, và `banayeeanzade2026sampling` (calibration là nút thắt của diversity, rất gần ý tưởng reweight bằng check). `related.tex` chỉ dành cho mỗi công trình 1 câu. Bài cần một đoạn so sánh trực tiếp, nêu rõ phần nào mới: (i) branch point tách khỏi vị trí, (ii) matched-count, (iii) self-check reweighting. Đặc biệt `wu2026coverage` gần như trùng câu hỏi nghiên cứu.

**Có thể thiếu các công trình sau** (tôi chỉ gợi ý; tác giả cần tự xác minh thông tin trích dẫn):
- Zheng et al. (2024/2025), *"Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling"*: độ chính xác số học khi lấy mẫu categorical làm giảm nhiệt độ hiệu dụng và diversity của MDM. Đây là **confounder trực tiếp**, vì bài dùng bfloat16 (`details.tex:19`).
- Kim et al. (ICML 2025), *"Train for the Worst, Plan for the Best"* (adaptive order trong MDM).
- Peng et al. (2025), path planning cho MDM.
- ReMDM (remasking, inference-time scaling).
- Stochastic Beam Search / Gumbel-top-k (Kool et al., 2019) và diverse beam search (Vijayakumar et al.): SCOUT trên QA ngắn tương đương "1-step beam + rerank".
- Self-consistency (Wang et al., 2023) và semantic entropy (Kuhn et al., 2023) cho việc gom cụm đáp án.
- Kirk et al. (ICLR 2024) về ảnh hưởng của RLHF lên diversity, liên quan đến so sánh Base với Instruct.

**Kiểm tra `refs.bib`:**
- **`hashemzadeh2026order` và `lin2026repair`:** `booktitle = ICLR`, `year = 2027`, `note = To appear`. Tại thời điểm cuối 12/2026, quyết định ICLR thường chỉ công bố khoảng cuối tháng 1. Ghi "To appear ICLR 2027" vì vậy **đáng ngờ**, có thể là nhầm với "under review". Nên chuyển về `@misc` arXiv cho đến khi có quyết định.
- `fan2026canvas` (AAAI 2027, To appear) hợp lý về thời gian. Tuy nhiên arXiv 2612.16437 mới ra tháng 12/2026 mà code đã được dùng cho thí nghiệm 5 seed. Nên ghi rõ phiên bản code hoặc commit.
- Citekey mang "2026" nhưng `year=2027` (cả ba entry) chỉ là vấn đề thẩm mỹ.
- Có 47 entry dạng `@misc`/arXiv. Cần kiểm tra venue đã được cập nhật chưa, nhất là `ye2025dream`, `jeon2026lcr` (đối thủ chính), `kadavath2022language`, `zhang2025verbalized`.
- `yang2025eoser`: tiêu đề có "Fewer Decoding Step" (số ít), cần đối chiếu với bản gốc. "EOSER" là tên kỹ thuật bên trong paper đó, nên nêu rõ.
- `wu2026coverage` là workshop poster, dạng `@misc` + URL, hợp lệ.
- Các citation kinh điển dùng đúng: Hurlbert 1971 (rarefaction), Koehn 2004 (bootstrap), Holm 1979, Hubert–Arabie 1985 (ARI), Cohen 1968 (weighted κ), Holtzman 2020 (top-p).

**Limitations:** Trung thực về tokenization, alias, seed dùng chung khi rewrite, canvas 128 và latency. **Còn thiếu:** (i) đã thấy kết quả test trước khi chọn phương pháp (hiện chỉ có ở `coverage.tex:7`); (ii) lợi ích tập trung ở câu trùng với dev; (iii) số lượng siêu tham số lớn; (iv) dev data và judge đều do LLM sinh hoặc đóng vai; (v) không có cam kết phát hành code; (vi) SCOUT chưa được thử trên block diffusion; (vii) non-determinism (SRD, danh sách ứng viên).

**Ethics:** Có nêu việc check có thể đè đáp án hiếm hoặc ít quen thuộc. Nên lượng hoá: Fig. `fig:method` cho thấy Tesla bị giảm khoảng 100 lần. Một phân tích "popularity bias của check", ví dụ dùng PopQA theo popularity (bài đã có sample hai quintile), sẽ biến lo ngại này thành kết quả. Ngoài ra cần nêu giấy phép của dữ liệu và việc dùng LLM để sinh dữ liệu.

---

## 10. Câu hỏi rebuttal, chấm điểm và lộ trình sửa

### Câu hỏi rebuttal
1. **AR baseline:** Nếu áp nguyên thủ tục SCOUT (top-16 opening, greedy completion, 3 prompt kiểm tra, $T=4$, $\beta=2.5$) cho Llama-3.1-8B và Qwen2.5-7B, matched #Ans so với LLaDA/Dream+SCOUT là bao nhiêu? Nếu tương đương, đâu là phần *riêng của diffusion* trong đóng góp?
2. **Khớp latency:** Ở cùng wall-clock, EGI-16 hơn SCOUT-8 0.47 và 0.29 đáp án (`appendix.tex:106`). Vì sao người dùng nên chọn SCOUT thay vì EGI-16 + một bộ lọc self-check rẻ?
3. **Dùng lại test thích nghi:** Liệt kê mọi lần đánh giá trên 95 câu CoverageQA và 50 prompt Infinity-Chat (gồm M3, LFstart2 và các biến thể khác) trước khi cố định SCOUT. Có bao nhiêu thiết kế bị loại vì kết quả test?
4. **Luật chọn $\beta$ theo EGI:** Nếu luật chọn được định nghĩa mà không tham chiếu đối thủ (ví dụ tối đa hoá expected #Ans với ràng buộc Acc ≥ Det), $\beta$ và kết quả so với EGI thay đổi ra sao? Hãy đưa đường Pareto đầy đủ của cả hai phương pháp.
5. **Branch point → phương pháp:** Vì sao SCOUT không dùng các completion tạm thời (đã có sẵn) để định vị $b$? Có kết quả sơ bộ nào trên QAMPARI-shared không?
6. **Overlap:** Khi hồi quy matched gain theo overlap, |answer set| và chủ đề quốc gia, overlap còn có ý nghĩa không? Kết quả −0.41 [−0.64, −0.18] so với EGI trên 63 câu Claude held-out (`controls.tex:73`) có nghĩa là gì?
7. **Latency 1.37 s so với 4.1 s** cho cùng 12 câu dev: con số nào đúng, và khác nhau ở cấu hình nào?
8. **Infinity-Chat:** Check chỉ chạy trên 6/50 và 1/50 prompt, và prefix sampling có nhiều usable pairs hơn SCOUT. Phần nào của lợi ích so với EGI thuộc về SCOUT, ngoài thứ tự trái→phải và phạt stop sớm?

### Chấm điểm

| Tiêu chí (ARR 1–5) | Điểm | Ghi chú |
|---|---|---|
| Soundness | **3.0** | Can thiệp kỹ, thống kê trung thực; nhưng test bị dùng lại, $\beta$ tune theo EGI, thiếu AR+verify, compute không khớp |
| Excitement / Novelty | **2.5** | Branch point và matched-count là mới; cơ chế opening sớm trùng nhiều với EGI/Fork-First/ReFT; check chỉ đổi coverage lấy Acc |
| Clarity | **2.0** | Mật độ số liệu quá cao, nhãn không định nghĩa (M3, LFstart2), bằng chứng chính nằm ở appendix |
| Reproducibility | **3.0** | Có checkpoint, prompt, seed; không có cam kết code, có non-determinism, judge khó tái lập |
| **Overall Assessment** | **2.5** | Borderline Findings |
| Confidence | **4** | Đã đọc toàn bộ và tự kiểm tra số học |

**Quy đổi NeurIPS/ICML (1–10):** **4/10 (Borderline Reject)**, Confidence 4/5.

**Verdict:**
- **ACL Main: Weak Reject.**
- **ACL Findings: Borderline**, có thể lên Weak Accept nếu xử lý xong F2 và F3 cùng các mục P0 bên dưới.

### Top 5 kill-shot
1. **Không có AR + cùng thủ tục enumerate-verify.** "List only" ≈ SCOUT cho thấy phương pháp không đặc thù diffusion, và LLaDA+SCOUT thua Llama ở $T=1$ (F2).
2. **So với EGI, matched coverage không có ý nghĩa** (0.02, 0.08), trong khi latency gấp khoảng 1.75 lần, và EGI-16 thắng ở cùng wall-clock (F1, F2).
3. **Test bị dùng lại thích nghi, luật $\beta$ tham chiếu EGI, và 91%/83% lợi ích nằm ở câu trùng với dev** (F3).
4. **Branch point, phát hiện trung tâm, không được dùng trong phương pháp;** natural test thất bại khi matched (F1, W1).
5. **Infinity-Chat:** check gần như không chạy, và lợi ích đến từ thứ tự trái→phải (W3).

### Điều kiện để lên Clear Accept (ACL 2027 Main)
- Có baseline AR+SCOUT-style và Det/EGI+self-check ở cùng FLOPs hoặc latency, và SCOUT vẫn hơn về matched #Ans, **hoặc** bài đóng khung lại một cách trung thực thành "phân tích + một thủ tục độc lập với kiến trúc".
- Có kết quả trên một held-out mới hoàn toàn (đáp án xác thực bằng người), Holm cho matched #Ans, và đường Pareto với EGI được tune ở mức tương đương.
- Có một biến thể định vị branch point không dùng reference, giúp cải thiện được trên QAMPARI-shared và trên các câu $b\ge2$.
- Viết lại main text cho tự chứa: đưa `tab:paired`, `fig:method` và các đối chứng then chốt vào thân bài.

### Lộ trình sửa

**P0 (bắt buộc trước khi nộp lại):**
- `sections/experiments.tex` §6.1–6.3 và `tables/main.tex`: thêm AR+SCOUT-style, Det/EGI+self-check, baseline prompting list-5 (Acc, R@8, matched #Ans, CI); thêm cột latency hoặc FLOPs.
- `tables/cost.tex` và `sections/experiments.tex:31`: giải quyết mâu thuẫn 1.37 s / 4.1 s; dùng một implementation chung; profile.
- `sections/details.tex:22-27`, `tables/grid.tex`, `sections/method.tex:59`: báo cáo toàn bộ lịch sử đánh giá trên test; thêm luật chọn $\beta$ không tham chiếu EGI như một phép kiểm tra độ nhạy; thêm đường Pareto SCOUT/EGI (mở rộng `tables/trade.tex`).
- Held-out mới và phân tích hồi quy overlap: `sections/appendix.tex:86-94` và `tables/overlap.tex`. Đưa kết quả 63 câu held-out (`controls.tex:73`) lên main text.
- `sections/abstract.tex`, `sections/introduction.tex:13-21`, `sections/conclusion.tex`: thu hẹp C11, nêu QAMPARI không đạt khi matched, và đóng khung đóng góp của check là "Acc ở cùng recall".
- Định nghĩa M3 và LFstart2 (`tables/criteria.tex:20`, `sections/appendix.tex:56`, `sections/controls.tex:43,70`).

**P1 (rất nên làm):**
- `sections/findings.tex` §4.2 và `tables/timing.tex`: rewrite với seed độc lập; entropy và support của phân phối opening theo từng điều kiện, ≥2 seed.
- `sections/findings.tex` §4.1, `tables/items.tex`, `fig_first_token`: thiết kế cân bằng khung prompt cho $b=2,3$; xác thực danh sách đáp án; gộp hoặc bỏ các ô $n<5$; thêm CI cho panel timing.
- `sections/experiments.tex` §6.6, `tables/open.tex`, `fig_long`: thêm baseline prefix-$T{=}0.6$ và EGI + phạt stop vào bảng chính; Distance có kiểm soát độ dài; CI trên hình; bỏ đường nối giữa hai mô hình; đổi tên "longer responses".
- `sections/appendix.tex:56` (Inference): Holm cho matched #Ans; bảng "planned vs. met"; báo cáo phương sai theo seed.
- Chạy SCOUT trên LLaDA2.0-mini và SDAR (mở rộng `tables/partner.tex`).
- `refs.bib`: sửa `hashemzadeh2026order` và `lin2026repair` (ICLR 2027 "To appear"); cập nhật venue cho các entry `@misc`; thêm Zheng et al. (độ chính xác khi lấy mẫu trong MDM), Kim et al. 2025, stochastic beam search, self-consistency; mở rộng `sections/related.tex` với đoạn so sánh trực tiếp với EGI, `wu2026coverage` và Fork-First.

**P2 (trình bày và hoàn thiện):**
- `sections/controls.tex:38` (caption `fig_story`): ghi "raw".
- `sections/experiments.tex:24`: thêm EGI vào câu so sánh trên QAMPARI.
- `sections/appendix.tex:50`: thống nhất giá trị SRD Dream.
- `sections/findings.tex:54`: đổi tên một trong hai biến thể "broad opening".
- `sections/algorithm.tex`: bỏ điều kiện lặp ở dòng 8/17; bổ sung $r_i$, $f$, cách lấy mẫu tập con, chế độ "list only".
- Đổi tên "Det" thành "Conf" ở mọi file; ghi rõ cặp số nào là LLaDA, cặp nào là Dream ở các chỗ mơ hồ (`sections/natural.tex:25`).
- Hình: ghi "log scale" cho `fig_more_drafts`; giải thích đường cong của `fig_beta`; thêm ký hiệu ngắt trục x cho `fig_first_token`; tăng độ đậm error bar trong `fig_predicted`.
- `sections/limitations.tex`: thêm các mục (i)–(vii) ở Mục 9; thêm cam kết phát hành code.
- Ẩn danh: thay mirror `momo4382` và tên judge bằng tên/version công khai (`tables/data.tex:26`, `sections/appendix.tex:115`).
