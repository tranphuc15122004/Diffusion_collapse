# Thẩm định độc lập — SCOUT từ 3.5 lên 4.5/5

**Phán quyết của tôi: Bản review ngoài nhìn đúng tiềm năng khoa học, nhưng đánh giá quá cao độ trưởng thành của manuscript. Tôi giữ mức `2.5/5` cho bản hiện tại, chọn hướng Mechanistic Analysis-First và đặt trần thực tế `3.5/5` cho ngày 04/01.**

Đánh giá này chỉ sử dụng `dossier_external_review.md`. Tôi coi Phần B là bằng chứng audit đã xác minh theo yêu cầu, không tuyên bố đã tự kiểm tra code, PDF hay các bài liên quan.

## 1. Thẩm định bản review ngoài `3.5/5`

Reviewer ngoài có năng lực xây dựng narrative tốt hơn năng lực kiểm định bằng chứng. Đây là một bản tư vấn sửa bài hữu ích, nhưng chưa đủ tin cậy để dự báo acceptance.

| Phân loại | Nhận định | Phán xét của tôi |
|---|---|---|
| **(i) ĐÚNG & ĐÁNG TIẾP THU** | Theme Fit `5/5`, S1 | Câu hỏi về inference-time homogenization rất đúng chủ đề. Giữ sự phân biệt `Knowledge ≠ answer availability`. Tuy nhiên, khả năng sinh được nhiều đáp án chưa chứng minh mô hình lưu trữ chúng theo một cơ chế knowledge cụ thể. |
| **(i)** | `Where–When–How`, S2 | Đây là cấu trúc kể chuyện tốt nhất. Arbitrary-order decoding cho phép can thiệp vào vị trí và thời điểm quyết định đáp án. Giá trị khoa học nằm ở khả năng thực hiện các can thiệp ấy. |
| **(i)** | W3, \(H_t\), \(N_{\mathrm{eff},t}\), \(C\) | Đưa trajectory lên Main. Đo cả entropy trên vocabulary và concentration trên valid answer groups. Hai đại lượng trả lời hai câu hỏi khác nhau. |
| **(i)** | W5, List-only | Full `1.87/2.27` và List-only `1.85/2.24` gần nhau, trong khi replay nhanh hơn `7.2×/6.6×`. Đây có thể là phát hiện quan trọng nhất bài nếu xác minh được answer identity ở cấp từng trajectory. |
| **(i)** | W7, Infinity-Chat | Phân biệt usability với semantic homogenization là đúng về mặt khái niệm. Quyết định giữ trong Main là chuyện khác. |
| **(ii) ĐÚNG NHƯNG NÔNG** | W1 — Novelty | Liệt kê bốn điểm khác Jeon/Che chưa đủ. Phải xác lập một estimand mới và một intervention trả lời được câu hỏi mà early branching đơn thuần chưa giải quyết. |
| **(ii)** | W2 — Branch oracle | Reviewer nhận ra `19/20` forced-prefix nhưng vẫn nâng Branch-Point Alignment thành centerpiece. QAMPARI matched `−0.002/+0.043`, CI chứa 0, đang trực tiếp làm yếu kết luận ấy. |
| **(ii)** | W3 — Timing | Entropy trajectory chỉ mô tả quá trình. Nó chưa xác định nguyên nhân. Hidden đổi fill schedule, rewritten dùng gấp đôi compute và tái sử dụng seed. Cả hai chưa cô lập được hiệu ứng timing. |
| **(ii)** | W4 — Generalization | `91%/83%` gain đến từ nhóm overlap cao, cộng thêm 122 configurations và eval đã được xem. Cần một phép thử xác nhận độc lập, khóa trước toàn bộ pipeline. |
| **(ii)** | W5–W7 | Aggregate parity chưa chứng minh early commitment. Pareto sweep chưa giải quyết benchmark sai. Semantic distance n.s. chưa chứng minh equivalence. |
| **(iii) MÙ KỸ THUẬT** | S3–S4, Soundness `3.5` | `knowledge.py` ánh xạ sai `106/3,150` aliases trên `40/95` câu, gồm 55 canonical names và 54 groups không tự ánh xạ. `Equatorial Guinea → Guinea` cho thấy chính biến đo answer identity bị hỏng. Mọi headline về coverage, concentration và matched gain phải tính lại. |
| **(iii)** | W6 — Compute fairness | Ba tầng ép `rank_chunk_size=1` khiến Det chậm giả tạo khoảng `2×`. PDF còn ghi `1.37s` và `4.1/4.0s` trên cùng 12 câu dev. Frontier dựng trên số liệu này không có giá trị. |
| **(iii)** | Reproducibility `3.5` | `M3`, `LFstart2` không được định nghĩa nhưng tham gia Holm 10-arm, LLM-judge và quyết định `T4=no` trên Dream Base. Năm baseline thiếu `top-p=0.95`, luật chọn \(\beta\) tham chiếu EGI. |
| **(iii)** | S5 — Trung thực về negative results | Claude held-out 63 câu cho thấy SCOUT thua EGI trên LLaDA `−0.41 [−0.64,−0.18]`, Dream `−0.16 [−0.38,0.06]`. Prompt-5 đạt `2.42/2.36`, vượt SCOUT `1.90/2.26`. QAMPARI LLaDA còn bỏ sót `EGI 0.849 > SCOUT 0.839`. Đây là bằng chứng phản bác trực tiếp câu chuyện method superiority. |
| **(iii)** | Eq. (3), Infinity-Chat, presentation | \(\exp(\beta s)\) khuếch đại khác biệt giữa hai đáp án đều đúng, đẩy Tesla từ `7.06%` xuống `0.07%`. Self-check chỉ hoạt động `6/50` và `1/50` prompts. Thiếu AR control, citation ICLR 2027 chưa có căn cứ trong dossier, rủi ro ẩn danh và ba lỗi hình đều bị bỏ qua. |

**Phản biện xác suất `45% Main / 40% Findings / 15% Reject`.** Con số này ngầm đặt xác suất được nhận ở một trong hai venue lên 85%, trong khi ba reviewer mù cùng chấm `2.5/5`, Soundness trung bình `2.8`, Reproducibility `2.5`. Tôi bác bỏ mức lạc quan đó. Nếu buộc phải đặt cược trên bản hiện tại, tôi chọn **`10% Main / 40% Findings / 50% Reject`**. Đây là prior chủ quan của AC, không phải xác suất đã hiệu chuẩn.

Riêng Eq. (3), tôi điều chỉnh một điểm trong Phần B. Exponential tilting hợp lệ về toán học nếu được định nghĩa là heuristic reweighting. Sai lầm nằm ở việc diễn giải nó như Bayesian verification. Ngay cả \(\sigma(s)\) cũng cần log-odds được hiệu chuẩn để có diễn giải xác suất thích hợp.

## 2. Chốt câu chuyện và insight cốt lõi

### Xung đột 1 — Cắt Infinity-Chat khỏi Main

**Giữ nguyên quyết định 3–0 trước đó.**

Usable pairs tăng `9.2/7.6 pp` đáng ghi nhận. Nhưng semantic distance thay đổi `−0.003/+0.010`, đều n.s., và intervention chủ đạo gần như không hoạt động trên tập này.

Một reviewer khó tính sẽ hỏi ngay vì sao tác giả dùng benchmark mà self-check tắt ở `88%/98%` prompts để kể câu chuyện về SCOUT. Không có câu trả lời thuyết phục.

Giữ tối đa một đoạn trong Appendix dưới nhãn *Boundary condition*, ghi rõ activation rate và kết quả âm. Không thêm embedding model, judge hay benchmark mở.

### Xung đột 2 — Chọn First-Content-Token Commitment

**Đây là centerpiece cho bản 04/01.** Giữ `Where–When–How` làm cấu trúc trình bày. Hạ Branch-Point Alignment xuống thành giả thuyết về điều kiện biên.

Lý do rất đơn giản. `87/88` câu multi-answer của CoverageQA phân nhánh ngay token đầu. Dataset hiện tại gần như không thể phân biệt hai giả thuyết. Các hiệu ứng `+1.45/+1.58` từ forced-prefix rất đẹp nhưng chưa giải quyết được confound.

Tôi định nghĩa \(f\) là token nội dung đầu tiên sau phần định dạng, xác định trước và không nhìn reference. \(b\) là vị trí phân kỳ của các canonical answers, chỉ dùng cho phân tích oracle.

Câu chuyện cần kiểm chứng gồm ba bước.

- **Where** — Thay đổi lựa chọn tại \(f\) làm thay đổi phân phối answer identity đến mức nào?
- **When** — Với cùng ngân sách, trì hoãn quyết định tại \(f\) có làm các đáp án đúng tập trung hơn không?
- **How** — Candidate selection, verification và subsequent denoising đóng góp bao nhiêu vào sự tập trung đó?

**Điểm khó nhất** là tránh phát hiện hiển nhiên rằng hai tên bắt đầu bằng chữ khác nhau thì token đầu khác nhau. Phải đo khả năng đổi identity khi giữ nguyên \(f\), đặc biệt trên nhóm nhiều đáp án hợp lệ có cùng opening.

Branch-Point Alignment chỉ được thăng cấp khi có đủ bốn điều kiện.

1. Natural shared-opening, không có instruction ép prefix, không cung cấp gold prefix cho decoder.
2. Nhóm \(b=f\) và \(b=f+1\) được ghép theo knowledge floor, độ dài và số answer groups. Xác định branch riêng theo tokenizer.
3. Randomize vị trí exploration, giữ nguyên sampler, nhiệt độ, số draws và compute.
4. Có **crossover** trên cả hai model sau matched-count. Explore \(f\) thắng khi \(b=f\), explore \(f+1\) thắng khi \(b=f+1\), CI của interaction loại 0.

Thiếu crossover, giữ kết luận hẹp về first-content token.

### Xung đột 3 — Novelty và vai trò SCOUT

**Không xây \(\hat b\) cho deadline này. SCOUT và SCOUT-List đều là diagnostic probes.** Oracle được phép dùng để kiểm định giả thuyết cơ chế nếu không rò rỉ vào operational decoder.

Bốn câu Introduction đề xuất, giới hạn ở những khác biệt dossier cho phép xác lập.

> Building on Jeon et al.’s EGI and Che et al.’s Fork-First, we ask how decoding decisions redistribute probability among distinct correct answers to the same question. Our primary estimand is the probability that two independent correct draws resolve to the same answer group, with correctness measured separately. We intervene on the position and timing of exploration in masked diffusion decoding to test when answer identity becomes committed and whether this effect follows the point of answer divergence. We use SCOUT and SCOUT-List as diagnostic probes to separate candidate selection and verification from subsequent denoising.

Chưa có căn cứ từ dossier để tuyên bố Jeon hoặc Che chưa từng nghiên cứu bất kỳ thành phần nào trong bốn câu này. Tránh tuyệt đối tuyên bố *first work*.

## 3. Giải phẫu chuẩn `4.5/5`

| Tiêu chí | `3.5` — Borderline Main | `4.0` — Clear Accept | `4.5` — Strong Accept / Oral-level |
|---|---|---|---|
| Câu hỏi | Hiện tượng có thật không? | Cơ chế nào tạo ra hiện tượng? | Cơ chế dự báo được khi nào và cách nào đảo ngược hiện tượng? |
| Insight | Early commitment trên factual QA | Phân biệt position với timing bằng intervention | Quy luật tổng quát dự báo và phục hồi answer diversity |
| Evidence | Metric sạch, held-out khóa trước, hai model | Natural crossover và timing control thành công | Replication ngoài domain, model mới, causal rescue |
| Novelty | Answer-level measurement | Identification vượt qua early-branching heuristic | Dự báo định lượng mới, kiểm định ngoài mẫu |
| SCOUT | Probe có giới hạn rõ | Công cụ phân rã mechanism | Intervention được suy ra từ mechanism |
| Negative results | Công khai đầy đủ | Giải thích được failure regimes | Dự báo trước cả thành công lẫn thất bại |

**Có đạt `4.5` trước `2027-01-04 AoE` không? Không.** Trần thực tế là `3.5`, kỳ vọng trung tâm `3.0–3.5`. Nếu rescoring làm mất kết quả chính, ngay cả `3.5` cũng quá cao.

Để nhắm `4.5`, tôi dự trù **thêm 6–8 tuần sau 04/01**. Hai tuần xây dữ liệu natural branch và audit annotation, hai tuần thực hiện causal controls, hai tuần kiểm định ngoài mẫu và rescue, phần còn lại dành cho replication và viết lại.

Đột phá cần thiết là chứng minh được một dự báo kiểu sau.

*Những câu hỏi có mức suy giảm sớm của effective answer support lớn nhất sẽ chịu answer collapse mạnh nhất khi trì hoãn commitment, đồng thời hưởng lợi nhiều nhất từ can thiệp mở lại lựa chọn đúng thời điểm.*

Nếu dự báo này đứng vững ngoài mẫu, bài có một kết quả khoa học đủ sức thay đổi cách nghiên cứu decoding.

Một chi tiết lý thuyết đáng đưa ngay vào Main là với hai lượt đúng độc lập,

\[
\mathbb E[D_2\mid\text{both correct}]=2-C,
\qquad C=\sum_g\pi_g^2.
\]

Do đó matched coverage tại \(m=2\) và collision concentration là cùng một bằng chứng. Dùng estimator \(\widehat C=\sum_g n_g(n_g-1)/[n(n-1)]\) khi \(n\ge2\). Báo cáo riêng tỷ lệ câu đủ hits và kiểm tra giả định độc lập nếu nhiều draws dùng chung candidate list.

## 4. Bản đồ thực nghiệm phân tầng

Giữ hard cap **5 thí nghiệm mới**, cộng `#0` bắt buộc. GPU-giờ dưới đây là dự toán lập kế hoạch cho `1× B200 / 1× 3090`, chưa phải benchmark xác minh. Không tính thời gian annotation. A4000 dành cho kiểm tra phụ trợ.

Quy ước \(L,U\) là hai đầu paired 95% CI, bootstrap theo question family. PASS yêu cầu cả hai model khi có hai model. PIVOT áp dụng cho vùng còn lại giữa PASS và STOP. STOP dừng claim tương ứng. Các ngưỡng là tiêu chuẩn đề xuất cần khóa trước khi xem kết quả.

| Tầng | # | Thực nghiệm (thiết kế tối giản) | Đóng lỗ hổng nào | GPU-giờ B200/3090 | Kịp 04/01? | PASS / PIVOT / STOP dạng số |
|---|---|---|---|---:|---|---|
| Bắt buộc | **0** | **0 thí nghiệm mới.** Sửa alias, adjudicate ambiguity, rescore cache, sửa chunking ba tầng, reconcile latency, phục hồi hoặc loại ghost arms và tính lại Holm/T4, sửa PDF/citation/ẩn danh. | Tính hợp lệ toàn bộ bài | 0–2 / 0 | **Bắt buộc** | P có 0 lỗi scoring chưa giải quyết. V loại toàn bộ bảng phụ còn lỗi. S còn ≥1 lỗi primary endpoint. |
| 1 → 3.5 | **1** | 120 câu factual QA mới, disjoint answer families, khóa config và \(\beta\) độc lập EGI. Hai model, \(K=8\), Det/EGI/SCOUT cùng sampling policy khả dụng. Prompt-5 báo riêng theo output budget. | Overlap, selection bias, fairness | 4–8 / 0 | Có | P ≥80/120 câu đủ ≥2 hits mỗi arm chính. V 40–79. S <40. Công bố cả khi EGI thắng. |
| 1 → 3.5 | **2** | Paired Full/List-only replay. Từ cùng pre-opening state, giữ hoặc resample \(f\), sinh hai suffix độc lập. Đo xác suất đổi valid identity \(r\), phân tầng shared-opening. | List parity có thực sự là commitment? | 6–12 / 0 | Có | Với \(G=r_{\rm free}-r_{\rm fixed}\), P \(L(G)\ge0.10\), \(U(r_{\rm fixed})\le0.10\). V hiệu ứng yếu. S \(U(G)\le0\). |
| 2 → 4.0 | **3** | Randomize early/late \(f\) bằng hoán đổi với một slot đối chứng, giữ số fill và forward passes. Log \(H_t,N_{\rm eff,t}\), valid mass và \(C\). | Timing confound, entropy chỉ mang tính mô tả | 10–20 / 0 | Có điều kiện | \(T=C_{\rm late}-C_{\rm early}\). P \(L(T)\ge0.05\). V CI còn chứa 0. S \(U(T)\le0\). |
| 2 → 4.0 | **4** | 100 natural \(b=f+1\) và 100 matched \(b=f\). Randomize explore \(f/f+1\), không ép prefix. Đo crossover matched-count. | Forced-prefix artifact | 12–26 / 0 | Khó, thiếu dữ liệu sạch | P ≥60 evaluable/group, cả hai chiều gain ≥0.05 và \(L(I)>0\) với \(I\) là interaction. V 30–59 hoặc CI chứa 0. S <30 hoặc \(U(I)\le0\). |
| 3 → 4.5 | **5** | Khóa predictor từ trajectory sớm. Trên domain và MDLM thứ ba chưa xem, randomize targeted reopening so với sham cùng compute. Thêm AR + cùng verifier làm control cho tính đặc thù. | Predictive mechanism, causal rescue, external validity | 35–70 / 6–12 | Không | P \(L(\Delta C_{\rm rescue})\ge0.05\), \(L(\Delta Acc)\ge-2\) pp, interaction high/low-risk có \(L>0\). V chỉ rescue trung bình. S \(U(\Delta C_{\rm rescue})\le0\). |

**Lịch bảy ngày.** Ngày 1–2 hoàn tất `#0` và khóa protocol. Ngày 2–4 chạy `#1–2`. Ngày 4–5 chạy `#3` nếu pipeline sạch. Ngày 6 đóng kết quả. Ngày 7 dành trọn cho manuscript và audit cuối.

Nút thắt là chất lượng dữ liệu và khả năng nhận diện cơ chế. Thêm GPU không giải quyết được hai vấn đề ấy.

## 5. Danh sách CẮT / CẤM LÀM

1. **Cấm đưa Infinity-Chat trở lại Main**, kể cả khi trang còn trống.
2. **Cấm sweep thêm \(\beta\), temperature, top-p hoặc mở vòng tuning thứ 123.** Chỉ giữ ablation có giả thuyết định trước.
3. **Cấm xây \(\hat b\)** khi natural crossover còn chưa được xác nhận.
4. **Cấm thêm model theo kiểu sưu tập.** Model thứ ba chỉ xuất hiện trong phép thử transfer có dự báo khóa trước.
5. **Cấm Pareto frontier hàng chục cấu hình.** Chỉ cần matched draws, matched wall-clock và Prompt-5 như đối chứng thực dụng.
6. **Cấm nâng occupancy expectation và exponential tilting thành theoretical breakthrough.** Dùng chúng để giải thích trade-off.
7. **Cấm chôn negative results trong Appendix.** Claude held-out, Prompt-5, QAMPARI và List-only cần xuất hiện trong Main.
8. **Cấm tuyên bố knowledge collapse, semantic homogenization hay diffusion-specific superiority** nếu bằng chứng chỉ hỗ trợ inference-time answer concentration trên factual QA.

## 6. Khuyến nghị quyết định cuối cùng

**Tôi khuyến nghị Con đường 1 — nộp `2027-01-04 AoE` theo Option A.** Mục tiêu trung thực là ARR `3.0–3.5`, cạnh tranh Findings và giữ cơ hội Borderline Main bằng `#0–2`, thêm `#3` nếu đủ điều kiện. Chỉ nộp khi primary metric đã sạch và kết luận còn đứng vững sau rescoring. Con đường 2 bỏ qua deadline, đầu tư thêm 6–8 tuần cho `#3–5`, phù hợp nếu tác giả coi Strong Accept là mục tiêu duy nhất và sẵn sàng chấp nhận giả thuyết Branch-Point Alignment có thể bị bác bỏ. Tôi chọn Con đường 1 vì giá trị khoa học hiện tại đủ để xây một bài phân tích có phạm vi rõ, trong khi đột phá `4.5` vẫn là một giả thuyết chưa kiểm chứng. **Đừng đánh đổi một bài `3.5` có thể bảo vệ được để nộp một câu chuyện `4.5` mà dữ liệu hiện tại chưa bảo vệ nổi.**