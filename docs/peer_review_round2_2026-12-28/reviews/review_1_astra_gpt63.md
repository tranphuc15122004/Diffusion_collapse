# Bản phản biện mù cấp Senior Reviewer / Area Chair

**Bản thảo** — *First Token, Last Choice? Tracing Answer Collapse in Masked Diffusion Language Models*

**Phương pháp** — SCOUT (*Scoring Candidate Openings Using Tentative answers*)

**Ngày đánh giá** — 28/12/2026

| Hạng mục | Đánh giá |
|---|---|
| ACL Main | **Weak Reject** |
| ACL Findings | **Weak Accept** |
| ARR Overall | **2,5/5** |
| Quy đổi NeurIPS/ICML | **5/10** |
| Confidence | **4,5/5** |
| Đóng góp giá trị nhất | Phân tích thực nghiệm về vị trí phân nhánh, thời điểm lựa chọn và độ phủ sau khi cân bằng số lượt đúng |
| Rủi ro lớn nhất | Khả năng khái quát hóa, tính độc lập của evaluation và việc định danh cơ chế nhân quả |
| Tình trạng toán học | Các phương trình chính đúng về đại số trong phạm vi giả định đã nêu |
| Tình trạng số liệu | Nhất quán nhìn chung rất tốt, có một số điểm cần giải trình về cách tổng hợp và diễn giải |

**Kết luận ngắn của Area Chair.** Đây là một bài nghiên cứu đáng đọc, có nhiều kết quả thực nghiệm thực sự thú vị và trung thực hơn mặt bằng các bài đề xuất decoding algorithm. Tuy nhiên, phần bằng chứng mạnh nhất hiện tập trung vào một lớp câu hỏi ngắn, có cấu trúc đặc biệt, với độ chồng lấn đáng kể giữa development và evaluation. Khi chuyển sang đối chứng mạnh hơn, câu hỏi có tiền tố chung tự nhiên hoặc tiêu chí semantic diversity, ưu thế của SCOUT thu hẹp rõ rệt.

Tôi đánh giá bài đủ giá trị khoa học để cân nhắc Findings. Để đạt Main, tác giả cần giải quyết vấn đề xác nhận độc lập, tách biệt các cơ chế can thiệp và chứng minh giá trị gia tăng của full SCOUT so với những phương án đơn giản hơn mà chính bài đã phát hiện.

---

## Phạm vi và phương pháp audit

Tôi đã hoàn thành các bước sau trong chế độ chỉ đọc.

- Đọc toàn bộ **1.762 dòng, 138.339 bytes** của `manuscript_bundle.txt`, bao gồm 36 file `.tex` active và toàn bộ 499 dòng `refs.bib`.
- Đối chiếu nội dung bundle với cả 37 file source tương ứng. Nội dung khớp.
- Quan sát trực tiếp **đủ 11 PNG**, đồng thời kiểm tra bố cục của **cả 25 trang PDF**.
- Đọc `pre_audit.md`, kiểm tra metadata, font, liên kết nhúng và các thông số PDF.
- Tái tính các hiệu số, tỷ lệ, kích thước mẫu, các contrast có thể khôi phục từ bảng, một số bootstrap distribution và exact sign-flip test.
- Đối chiếu các tọa độ vector trong hình PDF với số liệu được báo cáo để kiểm tra những kết quả khó xác minh chỉ bằng mắt.
- Không truy cập repository thực nghiệm, tài liệu nội bộ, nguồn Internet, Overleaf trực tuyến hoặc các file template bị loại trừ. Không tạo, sửa hay xóa file.

Có **20 bảng đánh số trong PDF**, gồm 18 bảng trong thư mục `tables/` và hai bảng được khai báo trực tiếp trong `sections/natural.tex`, `sections/controls.tex`. Ba file `tables/timing.tex`, `tables/long.tex`, `tables/overlap.tex` là figure wrappers.

**Giới hạn của phản biện mù.** Tôi có thể kiểm tra tính nhất quán nội tại của citation và bibliography, nhưng không thể xác nhận độc lập tình trạng xuất bản, tác giả, DOI hay nội dung thực của các công trình bên ngoài. Tương tự, những kết quả đòi hỏi per-question predictions hoặc raw trajectories không thể được tái lập hoàn toàn từ bản thảo. Tôi phân biệt rõ các giới hạn này với lỗi đã kiểm chứng được.

Trong phần dưới, `S/` viết tắt cho `sections/`, `T/` cho `tables/`. Các số dòng là số dòng trong file source, không phải số dòng review trên PDF. Khi hai số được đặt cạnh nhau, thứ tự mặc định là LLaDA rồi Dream.

---

# 1. Tóm tắt trung lập và bản đồ luận điểm

## 1.1. Tóm tắt bài báo

Bài nghiên cứu hiện tượng **answer collapse** trong masked diffusion language models, tức việc mô hình liên tục sinh ra một tập nhỏ các đáp án hợp lệ dù câu hỏi có nhiều đáp án đúng.

Câu hỏi khoa học chính là mức độ mà sự tập trung này có thể thay đổi chỉ bằng cách can thiệp vào decoding, trong khi giữ nguyên trọng số mô hình.

Bài phân tách vấn đề thành ba thành phần.

1. **Vị trí lựa chọn.** Token nào thực sự phân biệt các đáp án?
2. **Thời điểm lựa chọn.** Việc chọn token đó muộn có hạn chế những đáp án có thể sinh ra hay không?
3. **Chất lượng lựa chọn.** Có thể mở rộng phân phối tại vị trí đó mà vẫn hạn chế các đáp án sai hay không?

Từ những quan sát thực nghiệm, tác giả xây dựng SCOUT. Phương pháp lấy tối đa 16 candidate first tokens, tạo các greedy completion ngắn, yêu cầu chính mô hình đánh giá từng completion bằng ba cách hỏi rồi lấy mẫu token mở đầu theo phân phối

\[
q(v)\propto\exp\!\left(\frac{z(v)}{T}+\beta s(v)\right).
\]

Sau đó mô hình sinh phần còn lại với ưu tiên mở rộng prefix, kết hợp confidence, stop penalty và một xác suất tối thiểu cho vị trí mask ngoài cùng bên trái.

Đánh giá chính sử dụng LLaDA-8B-Instruct và Dream-v0-Instruct-7B, cùng hai phiên bản Base, trên CoverageQA và Infinity-Chat. Các phân tích bổ sung dùng QAMPARI, PopQA, NoveltyBench và các tập câu hỏi chẩn đoán tự xây dựng.

## 1.2. Bản đồ các claim chính

| ID | Claim | Vị trí và trích dẫn |
|---|---|---|
| C1 | Answer collapse xuất hiện rõ rệt dưới confidence order | `S/introduction.tex:4,13`, §1 — “the same correct answer on 40 independent draws” |
| C2 | Hiệu quả exploration phụ thuộc vào vị trí các đáp án bắt đầu khác nhau | `S/abstract.tex:1`, `S/findings.tex:16–23`, §4.1 — “moving exploration from the first token to the second recovers more of them” |
| C3 | Hiện tượng tại branch point có thể quan sát ngoài các prompt được thiết kế thủ công | `S/findings.tex:28–33`, §4.1, Bảng 11 — “a later choice can recover alternatives” |
| C4 | Chọn opening muộn làm giảm coverage | `S/findings.tex:38–41`, §4.2 — “The largest drop in coverage comes between steps 31 and 32” |
| C5 | Khả năng continuation quan sát opening đóng góp vào coverage | `S/findings.tex:45–46`, Hình 3 — “Hiding it costs 0.15 and 0.18 answers” |
| C6 | Bản thân việc chọn opening muộn vẫn gây thiệt hại sau khi cho phép viết lại | `S/findings.tex:48–49`, §4.2 — “at matched counts we still lose 0.17 and 0.18 answers” |
| C7 | Self-verification cải thiện khả năng xếp hạng candidate đúng | `S/findings.tex:54–56`, Bảng 8 — “Checking completions raises these rates to 76.2% and 88.3%” |
| C8 | Tồn tại trade-off giữa accuracy và expected coverage khi tăng \(\beta\) | `S/method.tex:43–59`, Eq. (4), Hình 4 — “A check can thus reduce errors and still cost coverage” |
| C9 | Tám SCOUT draws tốt hơn 40 Det draws trên CoverageQA | `S/abstract.tex:1`, `S/experiments.tex:16`, §6.2 — “by 0.39 [0.15,0.63] and 1.06 [0.85,1.28]” |
| C10 | SCOUT cải thiện các chỉ số chính so với các decoder đã công bố | `T/main.tex:9–21`, Bảng 1, `S/experiments.tex:18–24` |
| C11 | Mức tăng coverage so với Det vẫn tồn tại khi cân bằng số lượt đúng | `S/experiments.tex:18`, Bảng 3 — “0.59 [0.42,0.77] and 0.79 [0.59,0.99]” |
| C12 | Phần lớn việc lựa chọn đáp án ngắn đã hoàn thành ở candidate list | `S/experiments.tex:29–31`, §6.3 — “most of the work of choosing an answer is already done” |
| C13 | SCOUT thất bại khi token đầu tiên không mang thông tin về lựa chọn | `S/experiments.tex:33–34`, §6.3 — “leaves only one non-stop candidate” |
| C14 | Trên Infinity-Chat, lợi ích chính nằm ở usability | `S/abstract.tex:1`, `S/experiments.tex:50–57`, §6.5 — “More pairs survive” |
| C15 | Candidate-list expectation dự đoán được hiệu năng của full decoding | `S/appendix.tex:77–84`, Hình 7 — “Predicting coverage from the list” |
| C16 | Verification được tính vào decoding budget | `S/method.tex:68–69`, Algorithm 1 — “We count verification against the decoding budget” |

Bài có hai đóng góp tương đối độc lập cần được chấm riêng. Đóng góp thứ nhất là nghiên cứu cơ chế decoding. Đóng góp thứ hai là SCOUT với tư cách một thuật toán có ích trong thực tế.

Theo đánh giá của tôi, **đóng góp thứ nhất mạnh hơn đóng góp thứ hai**.

---

# 2. Điểm mạnh thực chất

## S1. Bài đặt đúng câu hỏi về diversity của các đáp án đúng

**Bằng chứng.** `S/related.tex:4–5`, §2 và `S/coverage.tex:14–23`, §3.

> “Pass@\(k\) gives the same credit for one correct answer repeated \(k\) times as for \(k\) different correct answers.”

Sự phân biệt giữa xác suất tìm được một đáp án đúng và số đáp án đúng khác nhau thực sự có ý nghĩa. Nhiều kết quả về diversity có thể bị nhiễu bởi tỷ lệ lỗi hoặc sự khác nhau bề mặt giữa các response.

Bài xác định rõ đơn vị quan tâm là **accepted answer group**, cho phép đo trực tiếp sự lặp lại của các đáp án hợp lệ.

Ví dụ SRD và TLC trên LLaDA đạt lần lượt 61,05% và 61,45% accuracy, nhưng chỉ thu được 0,61 và 1,25 đáp án đúng khác nhau. Bảng 1 minh họa rất thuyết phục cho động cơ này.

## S2. Rarefaction là một đối chứng thống kê hữu ích

**Bằng chứng.** `S/appendix.tex:60–66`, Eq. (7).

> “We use rarefaction.”

Việc tính kỳ vọng trên tất cả tập con có cùng số lượt đúng tốt hơn đáng kể so với chỉ so sánh raw distinct count hoặc chọn ngẫu nhiên một tập con duy nhất.

Đặc biệt, tác giả giữ cả các cặp có dưới hai hits, đồng thời báo cáo phân tích riêng cho informative pairs tại `S/controls.tex:32–33`.

Đây là một trong những đóng góp phương pháp luận hữu ích nhất của bài. Giới hạn của estimand này được phân tích tại mục 5.

## S3. Thiết kế position intervention có cấu trúc kiểm định được

**Bằng chứng.** `S/findings.tex:19–26`, Bảng 9–10, `S/appendix.tex:10–22`.

Tác giả cung cấp cả 40 câu hỏi, số nhóm đáp án, branch point theo từng tokenizer và contrast theo từng câu.

Tôi đã khôi phục độc lập bốn kết quả chính từ Bảng 10.

| Contrast | LLaDA | Dream |
|---|---:|---:|
| \(b=1\), vị trí đầu so với trung bình ba vị trí sau | 0,525 | 0,408 |
| \(2\le b\le4\), đúng branch so với vị trí đầu | 1,447 | 1,583 |

Các con số này khớp với main text.

Bài còn kiểm tra thay đổi spelling, whole-answer matching, so sánh \(b\) với \(b+1\) và thay đổi response frame trên cùng câu hỏi. Đó là mức đầu tư đáng ghi nhận.

## S4. Tác giả công khai nhiều kết quả bất lợi cho phương pháp

**Bằng chứng.**

- `S/experiments.tex:21` — EGI có matched coverage gần SCOUT.
- `S/experiments.tex:24` — lợi ích tập trung ở câu hỏi có overlap cao.
- `S/experiments.tex:31` — list-only gần tương đương full decoding.
- `S/experiments.tex:41` — broad opening không kiểm tra đạt coverage cao hơn.
- `S/controls.tex:27` — QAMPARI không đạt criterion dự kiến.
- `S/controls.tex:73` — một số generated prompt favor EGI.

Đây là điểm cộng đáng kể về tính trung thực khoa học. Bài không che giấu những đối chứng có khả năng làm suy yếu novelty của SCOUT.

## S5. Phân tích timing tiến xa hơn correlation đơn thuần

**Bằng chứng.** `S/findings.tex:38–49`, Hình 2–3.

Tác giả thực hiện forced timing, hidden opening và rewritten continuation. Đặc biệt, điều kiện hidden giữ opening giống điều kiện visible trong toàn bộ 1.520 draws mỗi mô hình.

Dù vẫn còn confound, chuỗi can thiệp này có giá trị khoa học cao hơn một bài chỉ vẽ correlation giữa entropy, decoding step và diversity.

## S6. Kết quả negative đối với semantic distance được diễn giải khá chuẩn xác

**Bằng chứng.** `S/abstract.tex:1`.

> “We find no clear increase in semantic distance within those pairs.”

Bài không đánh đồng improvement của SVP với semantic diversity thuần túy. Bảng 7 còn phân biệt usable-pair rate, distance, broken rate và số cluster.

Đây là cách diễn giải phù hợp với dữ liệu.

## S7. Phần toán đơn giản nhưng phục vụ đúng câu hỏi thực nghiệm

**Bằng chứng.** `S/method.tex:43–59`, `S/details.tex:39–47`.

Eq. (4) giải thích tại sao tăng xác suất của một đáp án hiếm có ảnh hưởng lên coverage lớn hơn tăng cùng lượng xác suất cho một đáp án vốn phổ biến.

Con số 89 lần được tính chính xác. Quan hệ giữa expected accuracy và coverage slope cũng khớp với số liệu development.

Tôi không xem đây là đóng góp lý thuyết lớn, nhưng nó làm bài rõ ràng hơn.

## S8. Phạm vi kiểm tra thực nghiệm tương đối rộng

Ngoài hai Instruct models, bài có Base models, AR comparisons, QAMPARI, PopQA, generated questions, kiểm tra truncation, temperature, số bước, prompt alternative, spelling và overlap.

`T/data.tex:8–28`, `T/left.tex:9–22`, `T/trade.tex:10–32`, `S/controls.tex:24–73` cung cấp nhiều đối chứng mà một reviewer khó tính thường phải yêu cầu trong rebuttal.

Vấn đề chủ yếu là nhiều đối chứng có sức mạnh thống kê thấp hoặc thay đổi nhiều yếu tố cùng lúc.

---

# 3. Điểm yếu chí mạng có thể dẫn đến Reject

Tôi xác định ba vấn đề có khả năng chặn ACL Main. Không vấn đề nào dưới đây là bằng chứng trực tiếp cho gian lận hay ngụy tạo số liệu.

## F1. Evaluation đã được quan sát trước và phần lớn improvement tập trung ở vùng có overlap cao

**Vị trí** — §3, §6.2, Appendix A và D. `S/coverage.tex:7`, `S/details.tex:22–27`, `S/experiments.tex:24`, `S/appendix.tex:90–94`, `T/data.tex:24`.

**Bằng chứng nguyên văn**

> “We had seen baseline and earlier decoder results on CoverageQA and Infinity-Chat before selecting SCOUT on development data.”

> “We compared 122 configurations on 50 CoverageQA questions and 120 questions with answers generated by Claude Opus 5.6, without documented manual validation.”

> “the 47 questions with higher answer overlap with development data account for 91% and 83% of the matched gains over Det.”

> “Only six of the other 48 share no aliases at all.”

**Mức độ — Critical cho tính xác nhận độc lập và external validity.**

### Tại sao reviewer A* có thể reject

Có ba lớp rủi ro tích lũy.

**Thứ nhất, adaptive reuse.** Tác giả đã thấy kết quả các decoder trên evaluation set trước khi cố định SCOUT. Việc lựa chọn hyperparameter cuối cùng trên development set giảm rủi ro trực tiếp, nhưng không xóa được ảnh hưởng của quá trình thiết kế phương pháp dựa trên những quan sát trước đó.

**Thứ hai, overlap ở mức answer space.** Có 47/95 câu hỏi với maximum alias Jaccard ít nhất 0,40. Trong nhóm 48 câu còn lại, chỉ sáu câu hoàn toàn không chia sẻ alias.

Suy ra ít nhất

\[
95-6=89
\]

câu hỏi evaluation có một mức overlap nào đó, tương đương **93,68%**.

Điều này không tự động cấu thành leakage. Nhiều câu hỏi cùng chủ đề có thể hợp lệ dù câu trả lời trùng nhau. Tuy nhiên, nó làm suy yếu bằng chứng về khả năng khái quát sang một answer space mới.

**Thứ ba, hiệu ứng không đồng đều.**

| Nhóm | \(N\) | Median số đáp án | Câu hỏi country | Matched gain LLaDA | Matched gain Dream |
|---|---:|---:|---:|---:|---:|
| Lower overlap | 48 | 8 | 8 | 0,10 | 0,26 |
| Higher overlap | 47 | 26 | 40 | 1,09 | 1,32 |

Nguồn `S/appendix.tex:90–92`, cách ghép mọi seed pair.

Nhóm higher-overlap có 85,1% câu hỏi country. Nhóm lower-overlap chỉ có 16,7%.

Do đó, ba biến cùng thay đổi mạnh gồm overlap, topic và số đáp án hợp lệ. Không thể kết luận overlap là nguyên nhân của improvement, nhưng cũng chưa có bằng chứng đủ mạnh để bác bỏ khả năng phương pháp đặc biệt phù hợp với các category giàu đáp án phổ biến đã được quan sát trong development.

Hơn nữa, `S/controls.tex:73` báo cáo trên 63 câu hỏi generated chưa dùng để tuning, coverage so với EGI thay đổi

\[
-0.41\;[-0.64,-0.18],\qquad
-0.16\;[-0.38,0.06].
\]

Điều này làm tăng đáng kể mức độ nghiêm trọng của vấn đề.

### Cách sửa cụ thể

1. Đóng băng SCOUT, toàn bộ comparator, grading rule và primary estimand trước một evaluation mới.
2. Thu thập hoặc xây dựng một evaluation set có nhóm chủ đề và answer entities khác development, với answer lists được kiểm tra độc lập.
3. Báo cáo ít nhất ba mức phân tách gồm question-disjoint, category-disjoint và answer-disjoint.
4. Ghép các nhóm theo \(|G_q|\), baseline accuracy, answer length và topic.
5. Thực hiện regression hoặc stratified analysis cho per-question gain, có interaction giữa overlap và answer-set size.
6. Xem kết quả CoverageQA hiện tại là bằng chứng exploratory hoặc internally validated cho tới khi có independent confirmation.

**Điều tôi cần để gỡ F1** là một kết quả độc lập cho thấy lợi ích vẫn tồn tại trên category và answer space mới, đặc biệt khi đối chứng là EGI hoặc checked EGI.

---

## F2. Chưa định danh được cơ chế nhân quả của timing và continuation exposure

**Vị trí** — §4.2, §5.3, Hình 2–3. `S/findings.tex:38–49`, `S/appendix.tex:68–71`, `S/limitations.tex:6–7`.

**Bằng chứng nguyên văn**

> “To test whether access to that token matters, we save the opening sampled at step one but keep its position masked until step 32.”

> “Reserving the position also changes when other tokens are written.”

> “We discard everything except the opening chosen at step 32 and decode again with that token fixed at step one, reusing the seed.”

> “Reusing the seed can couple the late choice to the rewritten continuation.”

**Mức độ — Critical đối với explanatory mechanism.**

### Tại sao reviewer A* có thể reject

Thí nghiệm chứng minh các **chính sách decoding khác nhau** tạo ra kết quả khác nhau. Việc gán toàn bộ phần chênh lệch cho một cơ chế cụ thể cần thêm đối chứng.

### F2.1. Hidden opening thay đổi cả thông tin và schedule

Gọi \(A\) là opening, \(E\) là visibility của opening và \(S\) là schedule các vị trí còn lại.

Hai điều kiện hiện tại gần với

\[
Y(A,E=1,S_{\text{visible}})
\]

và

\[
Y(A,E=0,S_{\text{hidden}}).
\]

Hiệu ứng thuần của visibility đòi hỏi đối chiếu ở cùng schedule \(S\).

Việc giữ opening giống nhau trên toàn bộ 1.520 draws là đối chứng tốt. Tuy vậy, nó chưa loại bỏ đường tác động thông qua việc thay đổi số vị trí còn trống, confidence ranking và phân bổ các vị trí được commit.

Mức giảm 0,15 và 0,18 matched answers vì vậy là **hiệu ứng tổng hợp của hidden intervention**.

### F2.2. Rewriting sử dụng lại seed

Late opening có thể là hàm của randomness đã sinh continuation ban đầu. Khi cùng random stream được dùng lại để sinh continuation mới, opening và continuation randomness có thể phụ thuộc nhau.

Mô hình thực nghiệm hiện có thể tương ứng với

\[
A_{\text{late}}=f(U),\qquad
Y_{\text{rewrite}}=g(A_{\text{late}},U).
\]

Để đo hiệu ứng phân phối opening một cách sạch hơn, cần

\[
Y_{\text{rewrite}}=g(A_{\text{late}},U'),
\qquad U'\perp U.
\]

Đáng chú ý, `S/appendix.tex:25` đã dùng fresh continuation randomness ở regeneration experiment trên development set. Tác giả hoàn toàn có thể mở rộng thiết kế đó sang timing experiment.

### F2.3. Step 31 → 32 có một thành phần cơ học đặc biệt

Theo `S/coverage.tex:26`, Dream điền ba vị trí ở bước cuối và hai vị trí ở phần lớn các bước trước.

`S/findings.tex:46` báo cáo tại step 31, token thứ hai vẫn chưa được điền trong 53,6% và 72,6% draws.

Tại bước cuối, mọi proposal còn lại được sinh đồng thời. Opening không thể được dùng trong prediction của các token commit cùng bước.

Sự sụt giảm quan sát được có thể chịu ảnh hưởng lớn từ synchronous finalization, số token commit cuối cùng và EOS handling.

Đặc biệt trên Dream, coverage giảm khoảng 0,416 đáp án nhưng accuracy giảm tới 17,4 điểm. Matched loss chỉ còn 0,06 với CI chứa 0.

Tôi chưa thấy đủ bằng chứng để diễn giải abrupt final-step cliff như một cơ chế concentration của phân phối opening nói chung.

### Cách sửa cụ thể

Thực hiện một factorial intervention.

| Nguồn opening | Continuation được thấy opening | Continuation RNG |
|---|---|---|
| Early | Có | Fresh |
| Early | Không | Fresh |
| Late | Có | Fresh |
| Late | Không | Fresh |

Các yêu cầu bổ sung:

- Cố định hoặc replay schedule của những vị trí còn lại.
- Giữ nguyên canvas và số forward passes trong từng contrast.
- Tách RNG của position selection, token proposal và continuation.
- Bổ sung điều kiện step 31 với số token commit cuối giống step 32.
- Đo trực tiếp entropy, effective support và xác suất các answer groups tại opening trước và sau conditioning.

Nếu chưa thể bổ sung, nên thu hẹp claim thành hiệu ứng của các decoding intervention cụ thể. `S/limitations.tex:7` đã nhận diện phần lớn vấn đề này, nhưng kết luận chính vẫn cần phản ánh giới hạn tương ứng.

---

## F3. Giá trị gia tăng của SCOUT với tư cách thuật toán chống collapse chưa được chứng minh trước các đối chứng mạnh nhất

**Vị trí** — §6.2–6.4, Bảng 1–3, 14, 17, Hình 9. `S/experiments.tex:21,31,41–43`, `S/controls.tex:58–64`, `S/appendix.tex:106`.

**Bằng chứng nguyên văn**

> “At matched counts, the gaps in distinct correct answers between SCOUT and EGI are just 0.02 [−0.11,0.14] and 0.08 [−0.03,0.19].”

> “With 16 draws, EGI covers 0.47 and 0.29 more answers than eight draws of SCOUT.”

> “Returning the checked completions directly captures nearly all this coverage.”

> “Broadening the opening without checking gives the highest coverage in Table 2.”

**Mức độ — Critical đối với novelty và practical significance của phương pháp.**

### Tại sao reviewer A* có thể reject

Có bốn đối chứng khiến tôi chưa thể xem full SCOUT là một đóng góp thuật toán đủ mạnh cho Main.

### F3.1. So với EGI, improvement ở matched diversity rất nhỏ

| Mô hình | \(\Delta\)Acc | \(\Delta\)R@8 | Raw \(\Delta\#Ans\) | Matched \(\Delta\#Ans\) |
|---|---:|---:|---:|---:|
| LLaDA | +9,58 | +0,37 | +0,07 | +0,02 |
| Dream | +20,95 | +2,62 | +0,43 | +0,08 |

Nguồn Bảng 1 và 3.

Accuracy improvement là đáng kể. Tuy nhiên, hai khoảng tin cậy matched đều chứa 0. Đối với một bài có trọng tâm answer collapse, đây là một hạn chế quan trọng.

CI chứa 0 cũng chưa chứng minh hai phương pháp tương đương. Bài cần báo cáo kết luận theo hướng chưa xác lập được lợi ích bổ sung về số đáp án khác nhau khi cân bằng số lượt đúng.

### F3.2. Fork-First adaptation gần như ngang SCOUT sau matching

`S/controls.tex:58`.

> “matched differences of −0.06 [−0.19,0.08] and +0.05 [−0.09,0.20] answers.”

Một phương pháp đơn giản hơn đã thu được phần lớn lợi ích liên quan đến repetition.

### F3.3. List-only làm suy yếu lý do tồn tại của full continuation trên short QA

Bảng 2.

| Phương pháp | Acc L | #Ans L | Acc D | #Ans D |
|---|---:|---:|---:|---:|
| SCOUT | 63,50 | 1,87 | 67,84 | 2,27 |
| List only, replay | 64,08 | 1,85 | 68,61 | 2,24 |
| List only, expected | 63,80 | 1,89 | 67,98 | 2,25 |

Replay giữ khoảng 98,9% và 98,7% raw coverage của full SCOUT, đồng thời có accuracy cao hơn.

Điều này ủng hộ strongly claim khoa học về giá trị của opening. Nhưng với tư cách thuật toán, một reviewer có thể hỏi tại sao phải giữ phần decoding tốn kém nếu chính bài chứng minh có thể bỏ nó trên tác vụ chính.

### F3.4. Lợi thế theo sequence budget chưa chuyển thành lợi thế theo thời gian thực

Bảng 14 cho thấy SCOUT chậm hơn EGI khoảng 1,78× và 1,67× trên short outputs.

EGI với 16 draws đạt coverage cao hơn. Bài chưa đo trực tiếp hai phương pháp ở cùng ngân sách thời gian và cùng điều kiện batching.

### Cách sửa cụ thể

1. Đưa **List-only SCOUT** thành một variant chính thức với complete evaluation, gồm accuracy, R@8, #Ans, matched coverage và latency.
2. Chạy cùng một candidate checker cho EGI, Fork-First và ordinary prefix sampling với cùng support, temperature và canvas.
3. Thêm baseline trực tiếp lấy mẫu completed answers từ distribution đã check.
4. Công bố Pareto frontier theo ba trục accuracy, coverage và wall-clock cost.
5. Định vị full SCOUT như phương pháp dành cho trường hợp phải sinh continuation dài hoặc linh hoạt, nếu kết quả thực nghiệm ủng hộ phạm vi đó.

Một bài phân tích cơ chế vẫn có thể được chấp nhận dù thuật toán không đạt ưu thế toàn diện. Tác giả nên cân nhắc chuyển trọng tâm novelty theo hướng này.

---

# 4. Điểm yếu nghiêm trọng cần sửa hoặc bổ sung thực nghiệm

## W1. Branch-point experiment bị confound bởi prefix compliance và answer-set composition

**Vị trí** — `S/findings.tex:19–26`, `S/appendix.tex:12–22`, Bảng 9–10.

**Bằng chứng**

> “Among the 20 later branches, 19 prompts require a prefix.”

Bảng 9, `T/position.tex:10–14,21–25`, cho thấy broadening token một trên nhóm later branch làm accuracy giảm:

- LLaDA từ 93,8 xuống 69,1%.
- Dream từ 96,9 xuống 66,3%.

Từ số lượt đúng khôi phục được, mức giảm tương ứng khoảng 24,69 và 30,63 điểm.

Ngoài ra, từ cột \(G\) của Bảng 10, tôi tính được:

| Nhóm | Mean số nhóm đáp án LLaDA | Mean số nhóm đáp án Dream |
|---|---:|---:|
| \(b=1\) | 13,80 | 13,80 |
| \(2\le b\le4\) | 7,68 | 7,44 |

**Mức độ — High.**

**Tác động.** Interaction theo \(b\) chịu ảnh hưởng của instruction structure, độ khó, topic và answer-space size. Matching số hits xử lý một phần vấn đề, nhưng không làm các nhóm trở thành đối chứng tương đương.

Tôi ghi nhận đối chứng \(b\) so với \(b+1\), whole-answer scoring và sentence experiment đã giảm đáng kể rủi ro này.

**Cách sửa.** Thiết kế matched prompt families với cùng tập đáp án được biểu diễn qua nhiều frame, randomize branch location trong từng family và bootstrap theo family. Bổ sung condition mà cả token đầu và token sau đều có nhiều candidate hợp lệ, tránh trường hợp vị trí đầu bị khóa gần như tất định.

---

## W2. Natural-prefix evidence chưa xác nhận lợi ích đặc hiệu của branch point

**Vị trí** — `S/natural.tex:11–17,22–28`, Bảng 11, `S/findings.tex:29–33`.

**Bằng chứng**

> “Only 14 and 30 of 166 question–seed pairs have enough correct draws to distinguish repetition rates.”

Đối với contrast branch-minus-first, số informative pairs thực tế còn ít hơn.

| Contrast | LLaDA | Dream |
|---|---:|---:|
| Branch − first | 7/166 | 20/166 |
| Branch − prefix | 14/166 | 30/166 |

Tỷ lệ lần lượt chỉ đạt 4,2%, 12,0%, 8,4% và 18,1%.

**Mức độ — High.**

**Tác động.** Kết quả branch-minus-prefix hỗ trợ việc tăng exploration ở một vị trí muộn có thể mang lại lợi ích. Nó chưa xác nhận rằng vị trí do reference xác định tốt hơn các vị trí lân cận trong natural setting.

Đặc biệt, matched branch-minus-first có CI chứa 0 trên cả hai mô hình.

**Cách sửa.**

- Bổ sung \(b-1,b,b+1\) và random feasible position.
- Chọn vị trí đối chứng có entropy và non-stop support tương đương.
- Tăng số draws hoặc số câu hỏi có đủ khả năng sinh đáp án đúng.
- Báo cáo test-only contrast như một endpoint riêng.
- Đánh giá một estimator \(\hat b\) không dùng reference answers trên cùng tập câu hỏi.

---

## W3. Việc sử dụng oracle branch point chưa chuyển thành khả năng định vị lựa chọn của SCOUT

**Vị trí** — `S/method.tex:4`, `S/conclusion.tex:6`, `S/controls.tex:67`, `S/natural.tex:28`.

**Bằng chứng**

> “Without references, we use position one as a proxy for the branch point.”

> “A natural next step is to use provisional completions to locate where plausible answers first differ.”

**Mức độ — High về novelty.**

**Tác động.** Phần phân tích hay nhất của bài là branch point có thể di chuyển. Thuật toán chính vẫn cố định vị trí một. Do vậy, mối quan hệ giữa discovery và algorithm chưa hoàn chỉnh.

Trên toàn bộ 86 shared-opening questions, SCOUT so với Det có matched difference chỉ 0,012 và 0,000.

**Cách sửa.** Thử một baseline đơn giản dựa vào provisional completions, xác định common prefix của các candidate khác nhau rồi chọn vị trí đầu tiên có entropy hoặc disagreement đủ lớn. So sánh với first-position proxy, EGI và oracle \(b\), tính cả chi phí tìm vị trí.

---

## W4. Prefix-order ablation thay đổi nhiều thành phần cùng lúc

**Vị trí** — `T/factors.tex:9–20`, `S/details.tex:49–59`, `S/coverage.tex:26`, `S/controls.tex:69–70`.

**Bằng chứng**

> “Prefix order”

> “At each step we add 32 to the score ... and subtract 32 ...”

> “\(u_i=c_i/0.15-18\,r_i\).”

**Mức độ — High.**

**Tác động.** Contrast đầu của Bảng 6 được gọi là “Prefix order”, nhưng Det và SCOUT-style continuation khác nhau ở nhiều khía cạnh:

- Deterministic ranking và stochastic subset selection.
- Confidence trước hoặc sau truncation.
- Prefix bonus.
- Premature-stop penalty.
- Minimum inclusion probability.

Tác giả có LFstart2 control ở `S/controls.tex:70`, nhưng chỉ báo cáo chủ yếu usable-pair effect trên Infinity-Chat và không định nghĩa hoàn chỉnh LFstart2.

**Cách sửa.** Tách thành incremental ablation trên cả CoverageQA và Infinity-Chat.

| Variant | Stochastic order | Stop penalty | Floor | Prefix priority |
|---|---|---|---|---|
| A | Không | Không | Không | Không |
| B | Có | Không | Không | Không |
| C | Có | Có | Không | Không |
| D | Có | Có | Có | Không |
| E | Có | Có | Có | Có |

Giữ nguyên opening, token sampler, canvas và seed.

---

## W5. Tuning rule phụ thuộc mạnh vào generated development data chưa được xác minh

**Vị trí** — `S/details.tex:22–27`, `T/grid.tex:10–35`, Hình 4.

**Bằng chứng**

> “without documented manual validation”

> “CoverageQA alone would select \(\beta=3\).”

**Mức độ — High.**

**Tác động.** Generated data có vai trò quyết định đối với lựa chọn \(\beta=2.5\). Nếu answer lists của 120 generated questions chứa false positives, incomplete sets hoặc category bias, criterion chọn tham số có thể thay đổi.

Ngoài ra, threshold dựa trên measured EGI R@8, vốn là một noisy estimate.

Tại \(\beta=2.5\), margin nhỏ nhất chỉ khoảng 0,2 điểm. Không có CI cho chính margin này.

**Cách sửa.**

- Kiểm tra thủ công một mẫu đại diện, ưu tiên các câu có ảnh hưởng lớn lên quyết định chọn \(\beta\).
- Bootstrap lại toàn bộ model-selection procedure.
- Báo cáo xác suất chọn từng \(\beta\).
- Công bố cách tạo 122 configurations và danh sách 48 random splits.
- Làm rõ lý do cuối cùng chọn \(T=4\), vì \(T=8\) cũng thỏa mọi constraint trong Bảng 4.

---

## W6. Grading CoverageQA có nguy cơ tạo differential measurement error giữa decoder

**Vị trí** — `S/appendix.tex:40–41`, `S/controls.tex:67`, `S/details.tex:19`.

**Bằng chứng**

> “credit the first group with a matching alias at word boundaries”

> “For athletes we match final words, which can credit a wrong given name.”

**Mức độ — High đối với accuracy và coverage.**

**Tác động.** Một decoder sinh câu dài hơn hoặc liệt kê nhiều thực thể có nhiều cơ hội khớp alias vô tình. Việc chọn group đầu tiên còn gây ảnh hưởng bởi thứ tự alias và cách giải quyết ambiguous matches.

Bài có whole-answer sensitivity rất hữu ích:

- SCOUT đạt 62,1% và 66,7% accuracy.
- Coverage đạt 1,81 và 2,24.
- EGI đạt 1,63 và 1,71 coverage.

Kết quả này giảm lo ngại, nhưng chưa cung cấp paired CI hoặc accuracy đầy đủ cho các phương pháp khác dưới cùng scoring rule.

**Cách sửa.** Công bố scorer specification, alias ordering, normalization, xử lý nhiều đáp án trong một response, danh sách refusal patterns và một manual audit mù trên các trường hợp disagreement giữa scoring rules.

---

## W7. Infinity-Chat đo usability tốt hơn semantic diversity

**Vị trí** — `S/experiments.tex:50–57`, `T/open.tex:9–21`, `S/appendix.tex:112`, `S/details.tex:61–69`.

**Bằng chứng**

> “verification runs on just six of 50 prompts on LLaDA and one on Dream.”

> “Mean distance within usable pairs changes by −0.003 and +0.010, with both intervals spanning zero.”

**Mức độ — High đối với phạm vi đóng góp.**

**Tác động.** Tỷ lệ verification thực sự hoạt động chỉ là 12% và 2%. Những kết quả Infinity-Chat vì vậy chủ yếu phản ánh routing và continuation policy.

Trên Dream, nếu chỉ một trong 50 prompt chạy verification và các prompt được gán trọng số bằng nhau, sự khác biệt của riêng prompt đó chỉ có thể đóng góp tối đa hai điểm phần trăm vào mean usable-pair rate. Improvement tổng thể là 7,6 điểm.

Điều đó cho thấy phần lớn improvement phải đến từ những điều kiện khác của decoder, theo routing mà bài báo cáo.

Distance còn chịu selection effect vì chỉ tính trên các cặp sống sót qua bộ lọc của từng phương pháp.

**Cách sửa.**

- Báo cáo SVP cho checker-on, checker-off và fallback routing.
- Thêm semantic diversity trên common usable support giữa hai decoder.
- So sánh response được matched theo length và truncation status.
- Đánh giá nhiều decoding lengths, chẳng hạn 128, 256 và 512 vị trí.
- Bổ sung human evaluation trên các cặp được chọn phân tầng.

---

## W8. LLM-as-judge protocol có adaptive analysis và length bias

**Vị trí** — `S/appendix.tex:114–115`, `S/experiments.tex:60`.

**Bằng chứng**

> “We fixed the analysis after Claude Opus 5.6 rated the 300 texts and before Gemini 4 Neon and Gemini 4 Hydrogen rated them.”

> “ignoring truncation.”

**Mức độ — High đối với quality claim.**

**Tác động.**

- Analysis được cố định sau khi đã thấy kết quả một judge.
- Hai judge còn lại có thể chia sẻ bias vì cùng dòng mô hình.
- Mỗi prompt chỉ chọn một draft cho mỗi phương pháp và model.
- Việc bỏ qua truncation loại bỏ một failure mode quan trọng của fixed-canvas generation.
- Sáu response xuất hiện trong cùng một context có thể gây anchoring và comparative bias.

Quadratically weighted \(\kappa=0.87–0.94\) cho thấy agreement cao giữa các judge. Nó chưa xác nhận agreement với con người hay absence of systematic bias.

**Cách sửa.** Báo cáo riêng hai judge được chạy sau analysis freeze, thực hiện leave-one-judge-out analysis, randomize lại vị trí response, bổ sung evaluation có phạt truncation và công bố chính xác judge prompt, sampling configuration cũng như cách tạo CI từ nhiều judge.

---

## W9. Tính tái lập còn thiếu ở các thành phần quan trọng

**Vị trí** — `S/details.tex:16–22,49–59`, `S/appendix.tex:44–56`, `S/controls.tex:43,70`, `T/data.tex:24–28`.

**Bằng chứng**

> “Records identify neither their authors nor independent validation of the answer lists.”

> “keeping the first record for duplicate runs.”

> “despite identical source hashes.”

**Mức độ — High.**

**Tác động.** Bài cung cấp checkpoint revision, seeds và verification prompts khá tốt, nhưng chưa cho phép độc giả tái lập hoàn toàn những phép so sánh quan trọng nhất.

Các thiếu hụt trong bản thảo gồm:

- Danh sách ID cụ thể của 30 pilot items cho mỗi dataset.
- Answer groups và aliases của 40 diagnostic questions.
- Generated development questions và answer lists.
- Định nghĩa M3, LFstart2.
- Phương pháp lấy mẫu subset theo Eq. (5).
- Exact lexical token definition, stop token set và decoding fallback.
- Revision của implementation cho các baseline.
- Cấu hình GPU, batching và numerical determinism.

**Cách sửa.** Cung cấp artifact ẩn danh hoặc supplementary material chứa frozen split manifest, scoring implementation, baseline configs, algorithm specification và per-question metrics.

---

## W10. Generalization sang AR, block diffusion và long-form còn hạn chế

**Vị trí** — `T/left.tex:9–22`, `T/partner.tex:7–13`, `S/limitations.tex:4,10`.

**Bằng chứng**

> “We study two model families in English.”

Trên LLaDA, SCOUT thua Llama-3.1-8B-Instruct tại \(T=1\) về matched coverage 0,55 đáp án.

Trên Dream, phương pháp thắng Qwen2.5-7B-Instruct 0,84 đáp án.

Bảng 18 có LLaDA2.0-mini và SDAR, nhưng chỉ kiểm tra random writing order ở pilot 20 câu hỏi.

**Mức độ — Medium–High.**

**Tác động.** Các kết quả chưa thiết lập answer collapse có tính đặc thù của masked diffusion hoặc khái quát rộng sang block diffusion architectures.

**Cách sửa.** Chạy ít nhất một cấu hình đầy đủ của SCOUT trên một block-diffusion model, thêm AR opening-only/verification control và thu hẹp các phát biểu tổng quát về mDLM nếu chưa có dữ liệu bổ sung.

---

# 5. Audit Claim–Evidence, toán học và thuật toán

## 5.1. Eq. (1) — Expected coverage

**Vị trí** — `S/coverage.tex:14–19`, §3, trang 3.

\[
D_K=\sum_g[1-(1-a\pi_g)^K].
\]

Đặt

\[
p_g=a\pi_g.
\]

Nếu mỗi draft được chấm vào tối đa một group, các draft có cùng phân phối và độc lập có điều kiện theo câu hỏi, xác suất không quan sát group \(g\) là

\[
(1-p_g)^K.
\]

Dùng linearity of expectation cho indicator của từng group sẽ thu được Eq. (1).

**Kết luận — Đúng.**

Các hệ quả cũng đúng:

\[
D_1=\sum_g p_g=a,
\]

và conditional collision probability của hai correct draws là

\[
\Pr(G_1=G_2\mid C_1=C_2=1)=\sum_g\pi_g^2.
\]

### Điểm cần bổ sung

Bài nên định nghĩa \(\pi_g\) cho trường hợp \(a=0\), hoặc viết Eq. (1) trực tiếp theo unconditional group probability \(p_g\).

Ngoài ra, `S/appendix.tex:84` thừa nhận candidate lists khác nhau giữa các run trên 19 và 24 câu hỏi. Do đó, tính độc lập nên được phát biểu rõ là **conditional on the fixed candidate list and decoding configuration**.

Nếu candidate list \(L\) thay đổi ngẫu nhiên giữa các batch, expected coverage phù hợp là

\[
\mathbb E_L\left[
\sum_g\left(1-(1-p_{g,L})^K\right)
\right].
\]

Không nhất thiết bằng

\[
\sum_g\left[1-(1-\mathbb E_Lp_{g,L})^K\right].
\]

Hàm coverage theo \(p\) là concave với \(K\ge2\), nên hai cách gộp này có thể tạo ra systematic difference.

Điểm này liên quan trực tiếp đến Hình 9 và việc gộp nhiều run.

---

## 5.2. Eq. (2) — Verification score

**Vị trí** — `S/method.tex:23–29`, `S/details.tex:10–16`.

\[
s(v)=\frac13\sum_{j=1}^3
\operatorname{clip}(\ell_j(v),-6.9,6.9).
\]

Với

\[
\ell_j(v)=\log P_j(\mathrm{Yes})-\log P_j(\mathrm{No}).
\]

**Kết luận — Hợp lệ về toán học.**

Kiểm tra numerical clipping:

\[
\log\frac{0.999}{0.001}
=\log 999
\approx6.9068.
\]

Mô tả 6,9 là xấp xỉ log odds tại 0,999 chính xác nếu chuẩn hóa trong hai lựa chọn Yes/No.

### Vấn đề về diễn giải

`S/details.tex:16` nêu mô hình cộng xác suất các spelling có và không có capital/leading space.

Cần xác nhận:

- Các spelling có cùng token ID được deduplicate.
- Các spelling có nhiều token được xử lý thế nào khi chỉ có một masked position.
- Log probabilities được tính ở temperature nào.
- Có probability floor trước khi lấy log hay không.
- Các response Yes/No không thuộc những spelling đã chọn được xử lý ra sao.

Giá trị \(s(v)\) là proxy score. Bài chưa chứng minh nó là calibrated probability of correctness.

Tác giả báo cáo ranking performance trong Bảng 8, đây là evidence phù hợp cho discrimination. Nếu muốn dùng ngôn ngữ calibration, cần thêm reliability diagram, Brier score hoặc log loss.

---

## 5.3. Eq. (3) — Opening distribution

**Vị trí** — `S/method.tex:34–39`.

\[
q_\beta(v)=
\frac{\exp(z(v)/T+\beta s(v))}
{\sum_{u\in V}\exp(z(u)/T+\beta s(u))}.
\]

**Kết luận — Đúng và chuẩn hóa hợp lệ.**

Tỷ số giữa hai candidate là

\[
\log\frac{q_\beta(v)}{q_\beta(u)}
=
\frac{z(v)-z(u)}{T}
+\beta(s(v)-s(u)).
\]

Nếu chỉ tăng temperature, thứ tự hai token không thay đổi. Verification có khả năng đảo thứ tự nếu score difference đủ lớn.

### Kiểm tra ví dụ Toyota và Chrysler

`S/method.tex:41`, Hình 6.

> “from 340:1 to 2.4:1.”

Từ temperature scaling,

\[
340^{0.6/4}=2.3973.
\]

Kết quả khớp 2,4.

Hình 6 hiển thị 56,00% và 0,16% tại \(T=0.6\). Chia trực tiếp cho ra 350. Tuy nhiên, tỷ lệ 340 vẫn khả thi với xác suất chưa làm tròn của Chrysler khoảng 0,1647%.

Tôi không xem đây là lỗi số học.

### Vấn đề support

\(V\) là support lấy từ temperature-one nucleus và giới hạn 16 candidate. Vì thế \(q_\beta\) không tương đương với top-\(p=0.95\) áp dụng sau temperature \(T=4\).

Cần tránh mô tả SCOUT như trường hợp có cùng final token truncation với tất cả baseline nếu Hình 11 chỉ thống nhất top-\(p\) ở những bước thông thường.

---

## 5.4. Immediate stop và distribution thực sự được sử dụng

**Vị trí** — `S/method.tex:34`, `S/details.tex:45,59`, `S/algorithm.tex:20–27`.

> “Each draft keeps any immediate stop drawn by the reference sampler.”

Chi tiết Appendix A cho biết stop draw được lấy từ canvas mới dài \(2N\), còn candidate logits được lấy từ original canvas.

Conditional distribution thực tế cần được viết rõ hơn:

\[
P(X_1=v)=
\begin{cases}
P_{\text{ordinary,new}}(v), & v\in\mathcal S,\\
(1-\rho_{\text{new}})q_\beta(v), & v\in V,\\
0,&\text{các trường hợp khác},
\end{cases}
\]

với điều kiện \(|V|\ge2\) và \(\mathcal S\) là tập stop tokens.

\[
\rho_{\text{new}}
=\sum_{v\in\mathcal S}P_{\text{ordinary,new}}(v).
\]

Điểm cần làm rõ là ordinary sampler trên canvas mới có thể khác Det trên canvas gốc. Vì thế “reference sampler” dễ khiến độc giả hiểu nhầm rằng xác suất stop của Det ban đầu được bảo toàn chính xác.

Trên CoverageQA, 39/7.600 draws dừng ngay, tương đương 0,513%. Ảnh hưởng thực nghiệm có vẻ nhỏ ở benchmark này. Chưa có kết quả tương ứng cho Infinity-Chat.

---

## 5.5. Eq. (4) — Đạo hàm accuracy và coverage

**Vị trí** — `S/method.tex:43–56`.

\[
p'_g=\operatorname{Cov}_{q}(s,c_g),
\]

\[
a'=\sum_gp'_g,
\]

\[
D'_K=K\sum_g(1-p_g)^{K-1}p'_g.
\]

Tự kiểm tra lại:

\[
\frac{\partial q_\beta(v)}{\partial\beta}
=q_\beta(v)\left[s(v)-\mathbb E_qs\right].
\]

Với \(c_g(v)\) cố định theo \(\beta\),

\[
\begin{aligned}
p'_g
&=\sum_vc_g(v)q'_\beta(v)\\
&=\mathbb E_q[sc_g]-\mathbb E_q[s]\mathbb E_q[c_g].
\end{aligned}
\]

Đạo hàm Eq. (1) cho ngay biểu thức còn lại.

**Kết luận — Đúng.**

### Kiểm tra hệ số 89×

\[
\frac{0.95^7}{0.50^7}
=89.38717.
\]

Khớp mô tả “about 89 times”.

### Kiểm tra slope trung bình

`S/details.tex:47`.

\[
\frac{2.56+2.25+0.99+1.27}{4}
=1.7675.
\]

\[
\frac{-0.260-0.312-0.340-0.302}{4}
=-0.3035.
\]

Khớp \(+1.77\) accuracy points và \(-0.30\) answers trong main text.

### Giới hạn khoa học

Proposition là một kết quả trực tiếp của exponential tilting và occupancy probability. Nó chưa thiết lập:

- Tính tối ưu toàn cục của \(\beta=2.5\).
- Tính đơn điệu của accuracy theo \(\beta\).
- Tính unimodal của coverage.
- Khả năng tổng quát sang các trường hợp \(c_g\) thay đổi theo check, candidate list hoặc routing.

Case study của hai mô hình hỗ trợ local trade-off. Nếu bài giữ phạm vi này, không có vấn đề soundness.

---

## 5.6. KL characterization

**Vị trí** — `S/details.tex:39–45`.

\[
\beta\mathbb E_r[s]-\mathrm{KL}(r\|p_T)
=\log Z_T-\mathrm{KL}(r\|q).
\]

Thay

\[
q(v)=p_T(v)e^{\beta s(v)}/Z_T
\]

vào định nghĩa KL cho kết quả chính xác.

Vì \(p_T(v)>0\) trên finite support \(V\), maximizer là duy nhất.

**Kết luận — Đúng.**

Thuật ngữ nên dùng là KL-regularized exponential tilting hoặc variational characterization. Nếu muốn gọi đây là KL projection thì cần định nghĩa tường minh feasible set, constraint và hướng KL.

Tôi không xem kết quả này đủ novelty để đứng độc lập như một theoretical contribution.

---

## 5.7. Eq. (5) — Continuation order, exposure penalty và floor

**Vị trí** — `S/details.tex:49–59`, trang 14.

\[
u_i=c_i/0.15-18r_i,
\]

\[
r_i=
\frac{\mathbf1\{i<h\}e_i\sum_{j>i}\ell_j}
{\max(1,\sum_j\ell_j)}.
\]

Nếu \(e_i,\ell_j\in[0,1]\), thì

\[
0\le r_i\le e_i\le1.
\]

Suy ra score cơ sở có biên

\[
-18\le u_i\le6.6667.
\]

Sau đó tác giả cộng hoặc trừ 32 cho một số vị trí.

### 5.7.1. Exposure penalty hợp lý nhưng còn thiếu định nghĩa thao tác

> “let \(\ell_j\) be the lexical token probability at a mask and the lexical indicator at a filled position.”

Chưa xác định chính xác thế nào là lexical token. Các trường hợp cần quy định gồm punctuation, newline, whitespace-only token, continuation subword, special tokens và token chứa đồng thời chữ và ký tự đặc biệt.

Cũng cần làm rõ \(e_i,\ell_i\) được tính trước hay sau top-\(p\), tại temperature nào.

Đây là chi tiết ảnh hưởng trực tiếp tới thuật toán, không nên để người đọc tự suy đoán.

### 5.7.2. Phân phối trên tập con chưa có sampling algorithm hoàn chỉnh

Tác giả mô tả

\[
P(S)\propto\exp\left(\sum_{i\in S}u_i\right),
\qquad |S|=k.
\]

Đặt \(w_i=e^{u_i}\). Khi đó

\[
P(S)=\frac{\prod_{i\in S}w_i}{e_k(w)},
\]

với \(e_k\) là elementary symmetric polynomial bậc \(k\).

Xác suất inclusion của \(L\) là

\[
p_L=\frac{w_Le_{k-1}(w_{-L})}{e_k(w)}.
\]

Đây là thông tin cần thiết để tái lập floor chính xác.

Lấy mẫu tuần tự không hoàn lại theo softmax hoặc dùng Gumbel top-\(k\) theo cách thông thường nhìn chung tạo ra một distribution khác.

**Cách sửa.** Bổ sung pseudocode tính normalization, inclusion probability và sampling subset. Có thể sử dụng dynamic programming theo số phần tử và số vị trí còn cần chọn, kết hợp log-space computation.

### 5.7.3. Floor đúng về xác suất

`S/details.tex:59`.

Với \(p<f=0.05\ell_L\), tác giả nhân xác suất các tập chứa \(L\) với \(f/p\), các tập còn lại với \((1-f)/(1-p)\).

Tổng xác suất sau điều chỉnh là

\[
p\frac fp+(1-p)\frac{1-f}{1-p}=1.
\]

Xác suất inclusion mới đúng bằng \(f\). Hai conditional distributions được bảo toàn.

**Kết luận — Đúng.**

Về mặt biến phân, đây cũng là nghiệm tối thiểu hóa

\[
\mathrm{KL}(\widetilde P\|P)
\]

với constraint \(\widetilde P(L\in S)\ge f\), khi constraint ban đầu bị vi phạm.

Tuy nhiên, cần nêu xử lý numerical underflow khi \(p\) gần 0 và cách tránh tính tỷ lệ không ổn định.

### 5.7.4. Soft preference chưa bảo đảm opening luôn được commit ở step một

`S/details.tex:59`.

> “The opening occupies one of the positions committed in step one.”

Trong khi Algorithm 1 dòng 22 của pseudocode, `S/algorithm.tex:27`, chỉ ghi:

> “Commit the scheduled positions using the prefix preference and Eq. (5).”

Bonus \(+32\) là hữu hạn nên mọi subset vẫn có xác suất dương trong mô hình toán học. Nếu opening bắt buộc được commit, phải ghi rõ hard constraint

\[
P(S_1\mid 1\in S_1).
\]

Nếu implementation chỉ sử dụng bonus, câu phát biểu bảo đảm hiện tại cần đổi thành xác suất rất cao.

**Đây là một ambiguity thuật toán thực sự.** Tôi chưa có bằng chứng cho thấy implementation sai, nhưng Algorithm 1 chưa đủ để quyết định giữa hai cách thực hiện.

---

## 5.8. Algorithm 1 — Audit tuần tự

**Vị trí** — `S/algorithm.tex:5–29`, trang 12.

| Dòng pseudocode | Nội dung | Đánh giá |
|---|---|---|
| 1–2 | Original canvas \(B/4\), top 512, nucleus 0.95, tối đa 16 | Hợp lý cho \(K=8\). \(B/4\) đang gắn với cấu hình cụ thể |
| 3–6 | Thử tối đa tám candidate và kiểm tra stop trong 12 vị trí | Logic rõ. Trường hợp đúng một nửa được chuyển sang verification |
| 7–11 | Hoàn thành candidate còn lại và dùng ba check | Cần đưa deduplication, forward/reverse list scoring vào pseudocode |
| 12–14 | Cache \(q\) | Đúng nếu list cố định trong batch |
| 15–16 | Tính \(N\), tạo canvas \(2N\) | Đúng về budget. Thiếu cách xác định chính xác \(R\) trong từng route |
| 17–21 | Sample ordinary proposals rồi thay opening không phải stop | Hợp lệ. Cần mô tả xác suất stop phụ thuộc canvas mới |
| 22 | Commit theo prefix preference và Eq. (5) | Thiếu \(k_t\), subset sampler và hard constraint ở bước đầu |
| 23–24 | Trả response tới stop đầu tiên | Cần định nghĩa trường hợp không gặp stop và trạng thái truncation |

Một điểm quan trọng khác là \(|V|<2\) chỉ làm phương pháp bỏ qua opening replacement. Sau đó nó vẫn có thể dùng shortened canvas và SCOUT continuation order.

Vì vậy, câu “we keep the reference draw” ở `S/method.tex:19` nên được diễn đạt chính xác là giữ **ordinary first-token proposal**. Không thể suy ra toàn bộ decoder quay lại Det.

---

## 5.9. Budget và số sequence evaluations

**Vị trí** — `S/method.tex:69`, `S/algorithm.tex:5–23`.

Với 16 candidate được verify đầy đủ và không tiết kiệm từ deduplication,

\[
R=1+2(16)+2(16)+2=67.
\]

### Short answers

\[
N=\left\lfloor\frac{256-67}{8}\right\rfloor=23.
\]

\[
L=2N=46.
\]

\[
R+KN=67+184=251.
\]

Còn thừa năm sequence evaluations.

### Long answers

\[
N=\left\lfloor\frac{512-67}{8}\right\rfloor=55.
\]

\[
L=110,\qquad R+KN=507.
\]

### Các route khác theo Algorithm 1

| Route | \(R\) | \(N\) ngắn | Canvas ngắn | \(N\) dài | Canvas dài |
|---|---:|---:|---:|---:|---:|
| 16 candidate, đủ check | 67 | 23 | 46 | 55 | 110 |
| Tám candidate, bỏ check do length | 17 | 29 | 58 | 61 | 122 |
| Không đủ hai candidate | 1 | 31 | 62 | 63 | 126 |

Bảng trên áp dụng khi mỗi sequence được tính đúng theo mô tả, không tái sử dụng original forward cho decoding.

**Kết luận — Số học budget chính xác.**

Tuy nhiên, verification thay đổi cả length budget. Đó là một nguồn confounding quan trọng khi so sánh với Det, EGI hoặc ordinary prefix sampling.

---

## 5.10. Eq. (6) — SVP và Distance

**Vị trí** — `S/details.tex:61–67`, `T/open.tex:21`.

\[
\mathrm{SVP}
=\frac1{28}\sum_{i<j}w_iw_j(1-e_i^\top e_j).
\]

Với tám drafts,

\[
\binom82=28.
\]

Nếu một batch có \(M\) usable drafts, tỷ lệ usable pairs là

\[
U=\frac{\binom M2}{28}.
\]

Gọi \(d\) là mean cosine distance của usable pairs trong batch, khi \(M\ge2\),

\[
\mathrm{SVP}=Ud.
\]

Nếu \(M<2\), SVP bằng 0.

**Kết luận — Đúng.**

### Kiểm tra độc lập bằng Bảng 7

Có thể khôi phục pooled distance xấp xỉ bằng tỷ số mean SVP trên mean usable-pair rate.

LLaDA:

\[
\frac{0.163}{0.926}-\frac{0.141}{0.834}
=0.00696.
\]

Dream:

\[
\frac{0.181}{0.886}-\frac{0.157}{0.810}
=0.01046.
\]

Khớp \(+0.007\) và \(+0.011\) trong `S/appendix.tex:112`.

Với prompt-weighted Distance, chênh lệch là \(-0.003\) và \(+0.010\).

Hai cách tổng hợp cho dấu khác nhau trên LLaDA. Đây là evidence cho thấy semantic conclusion phụ thuộc estimand. Bài đã diễn giải thận trọng.

---

## 5.11. Eq. (7) — Equal hits và giới hạn diễn giải

**Vị trí** — `S/appendix.tex:61–66`.

\[
U(m)=\sum_g\left[
1-\frac{\binom{n-n_g}{m}}{\binom nm}
\right].
\]

Một tập con ngẫu nhiên gồm \(m\) correct draws bỏ qua group \(g\) với xác suất

\[
\frac{\binom{n-n_g}{m}}{\binom nm}.
\]

Phương trình đúng.

Ví dụ trong `S/coverage.tex:21` cũng đúng vì

\[
\binom53=10.
\]

Khi \(m=0\), cả hai kỳ vọng là 0. Khi \(m=1\), cả hai đều bằng 1. Difference bằng 0 trong cả hai trường hợp.

### Vấn đề quan trọng về estimand

Đặt

\[
m_{AB}=\min(n_A,n_B).
\]

Khi so sánh \(A\) với \(C\), ta có thể thu được \(m_{AC}\ne m_{AB}\).

Do đó,

\[
\Delta_{AB}
=\mathbb E[U_A(m_{AB})-U_B(m_{AB})]
\]

không phải một thuộc tính độc lập của \(A\). Nó phụ thuộc comparator.

Hệ quả:

1. Matched differences không nhất thiết có tính bắc cầu.
2. Không được cộng hoặc trừ các matched contrasts khác comparator để phân rã nguyên nhân.
3. Việc có ít correct draws làm contribution của nhiều câu hỏi bằng 0.
4. Matching trên outcome sau intervention chưa xác lập causal direct effect của repetition.

**Đề xuất bổ sung.** Báo cáo rarefaction curves tại \(m=2,3,4,\ldots\), conditional collision rate, effective answer count và common-support sensitivity. Việc này sẽ làm rõ liệu gains đến từ distribution của correct answers hay từ thay đổi thành phần câu hỏi đủ hits.

---

## 5.12. Bảng phán quyết Claim–Evidence

| ID | Trạng thái | Nhận định |
|---|---|---|
| C1 | **Supported** | Được minh họa rõ bằng Hình 1, Bảng 1 và đường coverage theo \(K\) |
| C2 | **Supported** | Bằng chứng mạnh trên controlled prompts, cần giữ phạm vi đó |
| C3 | **Partially Supported** | Natural branch-minus-prefix dương, branch-minus-first sau matching chưa rõ |
| C4 | **Supported** | Forced timing thay đổi coverage trong cấu hình được thử |
| C5 | **Partially Supported** | Hidden intervention làm giảm coverage, còn schedule confounding |
| C6 | **Partially Supported** | Rewrite gap tồn tại, khả năng coupling do reuse seed chưa được loại bỏ |
| C7 | **Supported** | Ranking improvement trên candidate lists được báo cáo nhất quán |
| C8 | **Supported** | Đạo hàm đúng, numerical slope phù hợp tại các development configurations |
| C9 | **Supported** | Đúng trên CoverageQA với comparator Det, cần làm rõ aggregation |
| C10 | **Partially Supported** | Mean tốt nhất trên Bảng 1, chưa đủ bằng chứng ưu thế đồng đều hoặc matched-cost |
| C11 | **Supported** | Matched gain so với Det rõ ràng, comparator dependence cần được nhấn mạnh |
| C12 | **Supported** | Replay và regeneration ủng hộ mạnh trên short Instruct QA |
| C13 | **Partially Supported** | Failure rõ trên LLaDA, CI so với EGI trên Dream chứa 0 |
| C14 | **Supported** | Usability tăng, chưa thấy tăng semantic distance rõ ràng |
| C15 | **Partially Supported** | MAE aggregate chính xác, phần lớn predictions retrospective |
| C16 | **Supported** | Sequence accounting đúng |
| C16 mở rộng sang equal FLOPs hoặc equal latency | **Unsupported** | Chưa có matched-compute comparison tương ứng |
| Khái quát rằng SCOUT giải quyết answer collapse trên mọi dạng mDLM | **Overclaimed nếu sử dụng** | Dữ liệu hiện tại chưa đủ cho phát biểu rộng này |

---

# 6. Audit thực nghiệm, baseline, ablation và độ chặt thống kê

## 6.1. Kích thước mẫu thực sự

| Experiment | Đơn vị câu hỏi/prompt | Seeds | Quy mô đáng chú ý | Nguồn |
|---|---:|---:|---|---|
| CoverageQA evaluation | 95 | 5 | 3.800 draws/model/decoder | `S/coverage.tex:7`, `S/experiments.tex:11` |
| Infinity-Chat evaluation | 50 | 5 | 2.000 draws và 7.000 within-batch pairs | `S/coverage.tex:11` |
| Position diagnostic | 40 | 2 | 640 draws/model/condition | Bảng 9–10 |
| Timing | 95 | 2 | 1.520 draws/model/condition | `S/findings.tex:46` |
| Natural QAMPARI | 83/model | 2 | 1.328 draws/model/condition | Bảng 11 |
| QAMPARI transfer | 500 | 1 | 4.000 draws/model/decoder | Bảng 20 |
| PopQA | 200 | 1 | 1.600 draws/model/decoder | `S/controls.tex:30` |
| Regeneration | 50 | Một cặp seed | 400 corresponding pairs/model | `S/appendix.tex:25` |
| Judge evaluation | 50 | 1 | 300 texts tổng cộng | `S/appendix.tex:115` |
| Strict-format evaluation | 24 | Chưa ghi trực tiếp tại bảng | Cần xác nhận denominator | Bảng 19 |
| Latency | 12 closed, 4 open | Chưa nêu số lần lặp | Rất nhỏ | Bảng 14 |

Điểm cần tránh là dùng số lượng drafts hoặc pairs như số quan sát độc lập cho generalization over questions.

Bài đã bootstrap theo question sau khi trung bình seed. Đây là lựa chọn hợp lý hơn nhiều so với pseudo-replication ở mức từng draft.

Tuy nhiên, question-level bootstrap vẫn giả định các câu hỏi đủ độc lập với nhau, điều đáng nghi ngờ khi có nhiều country questions và shared aliases.

---

## 6.2. Baseline coverage và fairness

### Những gì tác giả đã làm tốt

`S/experiments.tex:9`, `S/appendix.tex:44`, Bảng 13.

Bài so sánh với tám comparator gồm Det, EGI, EOSER, SRD, TAPS, TCT, TLC và DAEDAL.

Ngoài default configurations, còn có:

- Top-\(p\) matching trong Hình 11.
- Temperature sweep và doubled steps trong Bảng 17.
- Checked EGI.
- Fork-First adaptation.
- Prompt yêu cầu năm đáp án.
- AR comparisons.
- Ordinary prefix sampling.
- List-only replay.

Vì thế, chỉ trích chung chung rằng “bài không có baseline mạnh” sẽ thiếu công bằng.

### Những đối chứng vẫn còn thiếu hoặc chưa đồng nhất

| Đối chứng cần bổ sung | Điều cần giữ cố định | Câu hỏi khoa học |
|---|---|---|
| EGI + identical checker | Candidate support, \(T,\beta\), canvas, continuation | Vị trí đầu có ưu thế riêng không? |
| Prefix + verifier cùng budget | Routing, top-\(p\), RNG | Check đóng góp bao nhiêu? |
| Fork-First + checker | Cùng candidate scoring và continuation | Novelty hơn prior first-token exploration ở đâu? |
| List-only sampled | Cùng stop handling và candidate assignments | Full continuation có đáng chi phí không? |
| Generate-and-rerank | Cùng sequence/FLOP budget | Candidate-first scoring tốt hơn rerank đáp án hoàn chỉnh không? |
| Matched wall-clock EGI/TLC | Cùng GPU, batch, reference runtime | Decoder nào tốt hơn dưới budget triển khai? |
| SimpleStrat-style prompt | Cùng đầu ra một đáp án và cùng budget | Lợi ích đến từ diffusion order hay cách elicitation? |

Các phương pháp tạo phụ thuộc giữa samples có thể được báo cáo thành một nhóm riêng cho practical diversity. Không bắt buộc đưa chúng vào phép kiểm định giả thuyết independent draws của Eq. (1).

---

## 6.3. Fairness về FLOPs, model calls và micro-chunking

**Vị trí** — `T/cost.tex:11–23`, `S/appendix.tex:52–53`.

| Decoder | LLaDA closed | Dream closed | LLaDA open | Dream open |
|---|---:|---:|---:|---:|
| SCOUT | 4,1 s | 4,0 s | 11,0 s | 11,4 s |
| Det | 3,5 s | 3,9 s | 11,3 s | 12,0 s |
| EGI | 2,3 s | 2,4 s | 5,6 s | 5,6 s |
| TLC | 1,8 s | 1,7 s | 4,1 s | 4,1 s |

Tỷ lệ SCOUT/EGI:

\[
1.78,\quad1.67,\quad1.96,\quad2.04.
\]

Tỷ lệ SCOUT/TLC trên closed outputs:

\[
2.28,\qquad2.35.
\]

Bảng 14 cũng cho thấy Det và EGI có cùng số sequence và model calls trên open requests nhưng latency khác nhau khoảng hai lần.

> “We did not profile individual operations.”

Bằng chứng này đủ để khẳng định sequence count là proxy chi phí chưa đầy đủ.

Một sequence đánh giá completion dài 16 mask, một sequence đánh giá list prompt dài và một sequence đánh giá canvas 128 mask không có cùng computational cost.

### Các phép đo cần bổ sung

1. Tổng số input tokens và masked positions được xử lý qua toàn bộ forward passes.
2. Phân bố sequence length theo từng route.
3. Số model calls, batch size thực tế và maximum micro-batch.
4. Peak allocated GPU memory.
5. Số lần warm-up, timing repetitions, GPU synchronization.
6. Median, IQR và p95 latency.
7. So sánh khi cho phép tất cả phương pháp tối ưu batching ở cùng memory ceiling.
8. Matched-cost performance curves trên nhiều mức thời gian.

Tôi không có cơ sở cho rằng tác giả đã cố tình micro-chunk baseline. Bản thảo hiện chưa đủ thông tin để loại trừ ảnh hưởng của batching và implementation.

---

## 6.4. Vấn đề tuning và test reuse

**Vị trí** — `S/details.tex:21–27`, `T/data.tex:23–26`, `T/grid.tex:35`.

Có các điểm tích cực:

- Development/evaluation được chia rõ.
- Có rule lựa chọn \(\beta\) trước SCOUT evaluation.
- Có phân tích loại ba generated items bị flagged.
- Có điều kiện chính thức trong Bảng 16.
- Có QAMPARI transfer được mô tả là cố định comparison trước khi chạy.

Tuy nhiên, cần phân biệt **parameter freeze** với **hypothesis independence**.

Nếu nhiều vòng phát triển phương pháp đã chịu ảnh hưởng của evaluation evidence, CI và p-value ở vòng cuối không phản ánh toàn bộ uncertainty của quá trình nghiên cứu.

Con số 122 configuration không có nghĩa là cần máy móc Bonferroni trên 122 cấu hình nếu chúng thực sự chỉ được lựa chọn bằng độc lập development data. Rủi ro chính nằm ở lịch sử adaptive reuse và overlap mà F1 mô tả.

---

## 6.5. Statistical inference và Holm correction

**Vị trí** — `S/appendix.tex:55–56`, `T/paired.tex:50`.

Tác giả báo cáo:

- 20.000 paired bootstrap resamples.
- Unadjusted percentile intervals.
- 20.000 paired sign-flip draws.
- Holm correction trên mười comparison cho mỗi model và mỗi metric R@8, SVP.

Đây là một protocol đáng kể so với nhiều bài decoding.

### Kết quả cần đọc chính xác

| Comparison | R@8 LLaDA | Holm-adjusted \(p\) |
|---|---:|---:|
| SCOUT − EGI | +0,37 | 0,709 |
| SCOUT − TLC | +2,79 | 0,081 |
| SCOUT − DAEDAL | +3,13 | 0,081 |
| SCOUT − TCT | +3,18 | 0,081 |

Ba contrast cuối có unadjusted CI loại 0 nhưng không vượt Holm ở mức 0,05.

Việc nhiều comparison có cùng adjusted \(p=0.081\) hoàn toàn có thể xảy ra do tính đơn điệu của Holm-adjusted p-values. Đây không phải lỗi tự thân.

### Điểm yếu

- Acc và matched #Ans không thuộc family được nêu là đã điều chỉnh.
- Positional interventions, timing, subsets, generated data và judge comparisons tạo thêm nhiều giả thuyết.
- Các criterion T1–T7 không được gắn với một decision framework tổng thể.
- Sign-flip test cần nêu rõ test statistic và giả định exchangeability/symmetry.
- M3 và LFstart2 nằm trong family nhưng chưa được định nghĩa đầy đủ.
- Thiếu bảng toàn bộ raw và adjusted p-values.

**Cách sửa.** Chỉ định rõ primary, secondary và exploratory endpoints. Công bố đủ mười test trong mỗi Holm family, kể cả hai comparator nội bộ, cùng raw p, adjusted p, observed statistic và cách xử lý ties.

---

## 6.6. Tái kiểm định độc lập các position contrasts

Đây là phần tôi có thể tái tính sâu nhất vì Bảng 10 cung cấp per-question effect.

**Nguồn** — `T/items.tex:9–49,52`, `S/appendix.tex:14`.

Với hai seed, các effects tại \(b=1\) nằm trên lưới \(1/6\), các effects tại \(b>1\) nằm trên lưới \(1/2\). Tôi khôi phục các giá trị tương ứng rồi tính exact two-sided sign-flip distribution cho mean contrast.

| Model | Nhóm | \(N\) | Dương / 0 / âm | Mean | Exact sign-flip \(p\) |
|---|---|---:|---:|---:|---:|
| LLaDA | \(b=1\) | 20 | 14 / 4 / 2 | 0,525 | 0,00244 |
| Dream | \(b=1\) | 20 | 15 / 1 / 4 | 0,408 | 0,00301 |
| LLaDA | \(2\le b\le4\) | 19 | 16 / 3 / 0 | 1,447 | 0,0000305 |
| Dream | \(2\le b\le4\) | 18 | 18 / 0 / 0 | 1,583 | 0,00000763 |

Bốn contrast vẫn vượt ngưỡng 0,05 nếu áp dụng Holm chỉ trên family bốn test này.

Tôi cũng tính lại percentile bootstrap distribution bằng convolution rời rạc trên các giá trị đã khôi phục.

| Contrast | CI trong bài | CI tái tính xấp xỉ |
|---|---|---|
| LLaDA immediate | [0,25, 0,80] | [0,25, 0,81] |
| Dream immediate | [0,18, 0,64] | [0,18, 0,64] |
| LLaDA later | [0,95, 1,95] | [0,95, 1,97] |
| Dream later | [1,19, 1,97] | [1,19, 2,00] |

Sai khác ở upper quantile tương thích với percentile rời rạc, rounding và Monte Carlo variability.

**Kết luận.** Kết quả controlled branch experiment có nền tảng số liệu tốt. Vấn đề của experiment này chủ yếu nằm ở construct validity và generalization.

---

## 6.7. Seed variance và numerical reproducibility

**Vị trí** — `S/appendix.tex:49–50,84`.

> “Greedy SRD on Dream scored 64/95 initially and 62/95 on rerun, losing IDs 071 and 123 despite identical source hashes.”

\[
64/95=67.37\%,\qquad62/95=65.26\%.
\]

Chênh lệch 2,11 điểm accuracy ở một decoder greedy không thể xem nhẹ, đặc biệt vì SCOUT chỉ hơn rerun SRD 2,58 điểm trên Dream.

Trong một số điều kiện, sự khác biệt giữa hai run của cùng baseline có cùng bậc độ lớn với claimed method improvement.

Candidate membership cũng thay đổi trên:

\[
19/95=20\%,\qquad24/95=25.26\%.
\]

**Đề xuất.**

- Báo cáo metric mean, standard deviation và range theo seed.
- Phân tích leave-one-seed-out.
- Phân biệt sampling seed variability với numerical implementation variability.
- Ghi phiên bản GPU kernel, precision, software và determinism flags.
- Chạy ít nhất một controlled reproducibility rerun cho SCOUT và EGI.
- Dùng two-way bootstrap hoặc hierarchical analysis nếu muốn suy luận đồng thời theo question và random run.

---

## 6.8. QAMPARI transfer

**Vị trí** — `S/controls.tex:13–30`, Bảng 20.

| Decoder | Acc L | R@8 L | #Ans L | Acc D | R@8 D | #Ans D |
|---|---:|---:|---:|---:|---:|---:|
| Det | 4,175 | 0,580 | 0,056 | 7,400 | 1,034 | 0,092 |
| EGI | 2,000 | 0,849 | 0,084 | 4,225 | 1,289 | 0,138 |
| DAEDAL | 4,825 | 1,005 | 0,100 | 7,850 | 1,118 | 0,116 |
| TLC | 3,625 | 1,130 | 0,106 | 7,450 | 1,548 | 0,170 |
| SCOUT | 3,400 | 0,839 | 0,084 | 7,800 | 1,894 | 0,184 |

### Nhận định

LLaDA:

- SCOUT có accuracy thấp hơn Det 0,775 điểm.
- Relative reduction khoảng 18,56%.
- R@8 thấp hơn EGI 0,010 điểm.
- R@8 thấp hơn TLC 0,291 điểm.
- #Ans bằng EGI, thấp hơn TLC và DAEDAL.

Dream:

- SCOUT tăng 0,400 điểm accuracy so với Det.
- Tăng 0,860 điểm R@8 so với Det.
- Tăng 0,346 điểm R@8 so với TLC.
- #Ans gấp hai lần Det.

Nhưng theo `S/experiments.tex:24`, chỉ 12 và 33 câu hỏi có ít nhất hai correct draws ở cả SCOUT và Det, tương đương 2,4% và 6,6% dataset.

Đặc biệt đáng khen là tác giả báo cáo sensitivity của lower bound trước TLC:

> “0.00027 points at 20,000 resamples to −0.0013 at 500,000.”

Cách xử lý “unresolved” là đúng.

**Phán quyết.** QAMPARI là evidence quan trọng về giới hạn transfer. Nó chưa đủ để xác nhận generalization mạnh của cơ chế hoặc thuật toán.

---

## 6.9. Natural controls và explicit controls

Các controls đã có cần được ghi nhận đúng.

| Control | Kết quả | Ý nghĩa |
|---|---|---|
| All spellings | Interaction còn 1,01 và 1,17 | Ít nhạy với canonical spelling trên diagnostic set |
| Whole-answer matching | Interaction còn 0,97 và 0,98 | Hiệu ứng không hoàn toàn do substring matching |
| \(b\) so với \(b+1\) | Matched gain 1,02 và 1,49 | Hỗ trợ specificity trong controlled setting |
| Required sentence frame | Matched gain 0,76 và 0,87 khi chuyển exploration | Hỗ trợ vai trò vị trí mang nội dung |
| Natural QAMPARI | Matched branch-first chưa rõ | Giới hạn generalization |
| Generated prefix questions | +1,64 và +2,04 | Evidence bổ sung, cần validation |
| PopQA | +2,81 và +0,31 accuracy points | Single-answer sensitivity |
| Prompt five answers | Coverage cao hơn SCOUT | Baseline đơn giản rất cạnh tranh |
| Fork-First adaptation | Matched difference gần 0 | Verification chủ yếu cải thiện accuracy |
| LFstart2 | Usable pairs tăng khoảng 12 điểm | Prefix policy có đóng góp độc lập |

Nguồn `S/appendix.tex:19–22`, `S/findings.tex:23–33`, `S/controls.tex:30,58–73`.

Điểm yếu còn lại là các controls phân tán qua nhiều trang và mỗi control thường dùng seed, support hoặc budget khác nhau. Reviewer khó xây dựng một bức tranh thống nhất từ các kết quả này.

---

# 7. Audit nhất quán số liệu xuyên suốt văn bản, bảng, hình và Appendix

## 7.1. Kết luận tổng quát

Tôi không phát hiện một lỗi cộng trừ lớn làm đảo ngược kết luận chính.

Các phép đối chiếu cho thấy phần lớn sai khác nằm trong giới hạn làm tròn hoặc xuất phát từ cách gộp seed khác nhau. Tuy nhiên, có một số điểm cần sửa vì độc giả không thể tự xác định chính xác estimand hoặc denominator.

Tôi phân chia thành ba nhóm gồm số liệu khớp, sai khác giải thích được và bất nhất cần làm rõ.

---

## 7.2. N1 — Tổng số câu hỏi, mẫu và nhóm

| Vị trí | Kiểm tra | Kết quả |
|---|---|---|
| `S/coverage.tex:7`, `T/data.tex:8` | \(50+95=145\) | Khớp |
| `S/coverage.tex:11`, `T/data.tex:10` | \(50+50=100\) | Khớp |
| `T/data.tex:24` | \(30+20=50\) development mỗi dataset | Khớp |
| `S/introduction.tex:17`, `S/controls.tex:30` | 95 total, 88 multi-answer, 7 còn lại | Khớp |
| `S/natural.tex:22` | \(48+38=86\) | Khớp |
| `S/natural.tex:22` | \(46+37=83\) mỗi tokenizer | Khớp |
| `S/coverage.tex:9`, `T/data.tex:12` | \(500+86-34=552\) unique questions | Khớp |
| `S/controls.tex:25` | \(415+85=500\) | Khớp |
| `S/appendix.tex:90` | \(46+3-2=47\) overlapping | Khớp |
| `S/appendix.tex:90–92` | \(47+48=95\) | Khớp |
| `S/details.tex:22` | \(50+120=170\) development items | Khớp |
| `S/appendix.tex:112` | \(38+6+6=50\), \(45+4+1=50\) | Khớp |
| `S/appendix.tex:115` | \(50\times2\times3=300\) texts | Khớp |
| `S/controls.tex:33` | \(95\times5\times5=2.375\) | Khớp |
| `S/findings.tex:46` | \(95\times2\times8=1.520\) | Khớp |
| `S/natural.tex:25` | \(83\times2\times8=1.328\) | Khớp |
| `S/experiments.tex:31` | \(95\times5\times8\times2=7.600\) | Khớp |

Câu “87 of 88” trong Introduction là số câu mà đa số cặp answer khác nhau ở token đầu. Con số 98,3% và 98,1% trong Findings là trung bình tỷ lệ cặp theo câu hỏi. Hai đại lượng đó không mâu thuẫn.

---

## 7.3. N2 — Bảng 1 và Bảng 3

Tôi đã đối chiếu toàn bộ 32 hàng comparator trên bốn checkpoint với Bảng 1 và 5 ở các cột Acc, R@8, SVP, đồng thời kiểm tra các CI và marker tương ứng.

Không có hiệu số vượt sai số làm tròn cho phép.

### Các trường hợp có sai khác hiển thị

| Model | Comparator, metric | Trừ số đã in | Bảng 3 |
|---|---|---:|---:|
| LLaDA | EGI R@8 | 0,36 | 0,37 |
| Dream | DAEDAL Acc | 2,02 | 2,03 |
| Dream | DAEDAL SVP | 0,114 | 0,113 |
| Dream | EOSER SVP | 0,102 | 0,101 |
| Dream | Det Acc | 16,60 | 16,61 |
| Dream Base | TLC Acc | 2,31 | 2,32 |
| Dream Base | TLC R@8 | 2,34 | 2,33 |
| Dream Base | DAEDAL R@8 | 6,71 | 6,70 |
| Dream Base | TCT Acc | 0,60 | 0,61 |
| Dream Base | SRD Acc | 0,44 | 0,45 |
| Dream Base | Det Acc | 0,02 | 0,03 |
| LLaDA Base | EGI Acc | −2,82 | −2,83 |
| LLaDA Base | TCT SVP | 0,093 | 0,092 |
| LLaDA Base | SRD Acc | −4,60 | −4,61 |
| LLaDA Base | TAPS R@8 | 6,27 | 6,26 |

Nguồn `T/main.tex:9–18`, `T/base.tex:10–19`, `T/paired.tex:9–46`.

Ví dụ Dream so với Det có thể khôi phục trực tiếp từ correct counts:

\[
\frac{2578-1947}{3800}\times100
=16.605263\%.
\]

Làm tròn cho ra 16,61 điểm.

**Phán quyết.** Không có lỗi số học đáng kể. Nên thêm chú thích “Differences are computed before rounding.”

---

## 7.4. N3 — Bảng 2 và Bảng 6

**Vị trí** — `T/steps.tex:9–12`, `T/factors.tex:9–16`, `S/experiments.tex:41`.

| Contrast | LLaDA ΔAcc | LLaDA Δ#Ans | Dream ΔAcc | Dream Δ#Ans |
|---|---:|---:|---:|---:|
| Det → Prefix | +1,26 | +0,38 | +9,53 | +0,62 |
| Prefix → Broad | −11,92 | +0,96 | −11,21 | +1,12 |
| Broad → Check | +14,82 | −0,54 | +18,29 | −0,46 |

Các hiệu số Acc từ correct counts:

\[
\frac{2303-2255}{3800}100=1.2632,
\]

\[
\frac{1850-2303}{3800}100=-11.9211,
\]

\[
\frac{2413-1850}{3800}100=14.8158.
\]

Dream:

\[
\frac{2309-1947}{3800}100=9.5263,
\]

\[
\frac{1883-2309}{3800}100=-11.2105,
\]

\[
\frac{2578-1883}{3800}100=18.2895.
\]

Tất cả khớp.

Tổng ba contrast của Bảng 6 trên LLaDA là \(0.38+0.96-0.54=0.80\) đáp án, trong khi trừ số hiển thị ở Bảng 1 cho 0,81. Hình 10 cho phép khôi phục raw difference khoảng 0,80421. Sai khác do rounding.

---

## 7.5. N4 — Bảng 4 và Hình 4

**Vị trí** — `T/grid.tex:10–35`, `S/method.tex:59`.

Từ các cột CovQA và Generated dev, tôi tính lại minimum recall margin so với EGI.

| \(\beta\) | Mean Acc | Mean #Ans | Minimum R@8 margin |
|---:|---:|---:|---:|
| 0 | 54,5 | 2,78 | +3,4 |
| 1 | 77,9 | 2,90 | +4,5 |
| 1,5 | 80,6 | 2,72 | +3,6 |
| 1,75 | 81,5 | 2,62 | +2,8 |
| 2 | 82,2 | 2,53 | +2,0 |
| 2,25 | 82,8 | 2,45 | +1,1 |
| 2,5 | 83,3 | 2,37 | +0,2 |
| 3 | 84,0 | 2,23 | −1,4 |
| 5 | 85,8 | 1,84 | −5,6 |

Hình 4 phù hợp với các điểm grid.

Bảng 4 cũng đánh dấu đúng toàn bộ các ô thấp hơn EGI.

### Điểm cần sửa

`T/grid.tex:35` quy định chọn largest \(\beta\) từ 1 đến 3. Phương pháp chọn 2,5 chính xác theo rule đó.

Tuy nhiên:

- \(T=8,\beta=2.5\) cũng có `ok = yes`.
- Mean #Ans tăng từ 2,37 lên 2,45.
- Mean Acc chỉ giảm từ 83,3 xuống 83,0.
- Minimum recall margin tăng từ 0,2 lên 0,8.

Bài cần giải thích rule chọn \(T\) rõ như rule chọn \(\beta\). Hiện chưa thể tái lập hoàn toàn joint selection từ Bảng 4.

`CovQA` là abbreviation đã được giải thích tại caption. Nó không phải một metric độc lập.

---

## 7.6. N5 — Bảng 9, 10 và Hình 2

Từ `T/items.tex:9–49`, tôi khôi phục phân bố branch point.

| \(b\) | LLaDA | Dream |
|---:|---:|---:|
| 1 | 20 | 20 |
| 2 | 14 | 13 |
| 3 | 2 | 3 |
| 4 | 3 | 2 |
| 5 | 1 | 2 |
| Tổng | 40 | 40 |

Khớp Hình 2 và `S/appendix.tex:12`.

Số câu \(b=2\) hoặc 3:

\[
14+2=16,\qquad13+3=16.
\]

Khớp `S/findings.tex:23`.

Tổng later-group contrast:

\[
\frac{27.5}{19}=1.44737,
\]

\[
\frac{28.5}{18}=1.58333.
\]

Tại \(b=2\):

\[
18/14=1.28571,\qquad18.5/13=1.42308.
\]

Tại \(b=1\), từ Bảng 9 và lưới count 40 batch:

\[
1.675-2.15=-0.475,
\]

\[
1.95-2.30=-0.35.
\]

Interaction:

\[
1.28571-(-0.475)=1.76071,
\]

\[
1.42308-(-0.35)=1.77308.
\]

Khớp 1,76 và 1,77 trong `S/appendix.tex:19`.

### Một điểm dễ gây nhầm

Bảng 9 dùng toàn bộ nhóm 20 later questions, còn heatmap Hình 2 bỏ các câu \(b>4\). Do vậy, các giá trị trung bình từ hai presentation không nhất thiết khớp trực tiếp.

Caption đã giải thích phần này. Tôi không xem là lỗi.

---

## 7.7. N6 — Timing, Hình 2 và Hình 3

Tôi khôi phục từ các tọa độ vector của Hình 2 các giá trị đầu và cuối sau đây.

| Model | Step | #Ans | Acc |
|---|---:|---:|---:|
| LLaDA | 1 | 1,43158 | 60,98684 |
| LLaDA | 31 | 1,28421 | 61,51316 |
| LLaDA | 32 | 1,05789 | 59,21053 |
| Dream | 1 | 1,53158 | 60,06579 |
| Dream | 31 | 1,39474 | 64,07895 |
| Dream | 32 | 0,97895 | 46,64474 |

Dream step 31 so với 32:

\[
64.07895-46.64474=17.43421
\]

điểm accuracy.

Khớp 17,4 trong `S/findings.tex:41`.

Hình 3 cũng khớp các matched losses.

| Intervention | LLaDA | Dream |
|---|---:|---:|
| Early, hidden | 0,15 [0,08, 0,24] | 0,18 [0,10, 0,25] |
| Late, original | 0,21 [0,09, 0,34] | 0,26 [0,13, 0,39] |
| Late, rewritten | 0,17 [0,04, 0,30] | 0,18 [0,05, 0,33] |

`S/appendix.tex:69` ghi raw coverage của early/hidden/late/rewritten là 1,43/1,09/1,06/1,18 và 1,53/0,91/0,98/1,36.

Raw loss và matched loss khác nhau đúng như thiết kế. Không có bằng chứng sai số.

---

## 7.8. N7 — Hình 6 và ví dụ American car brand

**Vị trí** — `S/method.tex:41`, `S/details.tex:32`.

Tổng xác suất hiển thị theo từng cột:

- \(T=0.6\) đạt 100%.
- \(T=4\) đạt 100%.
- \(T=4+\text{check}\) đạt xấp xỉ 100%, tính đến hai ô \(<0.01\%\).

Tổng mass của các accepted candidates hiển thị:

\[
6.97+5.66+2.00+0.16+0.10=14.89\%.
\]

Sau check:

\[
31.32+42.73+0.07+7.80+17.01=98.93\%.
\]

Tương ứng 0,15 và 0,99 trong main text.

Hình cũng minh họa một failure case đáng chú ý. Tesla là đáp án được công nhận nhưng giảm từ 7,06% xuống 0,07% sau check.

Điều này củng cố nhận định rằng verifier có thể gây concentration trong tập correct answers.

---

## 7.9. N8 — Hình 7 và prediction errors

**Vị trí** — `S/appendix.tex:77–84`.

Từ tọa độ các điểm của Hình 7, tôi khôi phục 21 cặp expected–observed cho mỗi metric và tính lại MAE.

| Nhóm | Số điểm | Acc MAE tái tính | #Ans MAE tái tính | Trong bài |
|---|---:|---:|---:|---|
| Before generation | 6 | 2,12398 | 0,07988 | 2,12 và 0,080 |
| After generation | 15 | 0,80417 | 0,04435 | 0,80 và 0,044 |

**Khớp rất tốt.**

Tuy nhiên, cả sáu prospective accuracy predictions đều thấp hơn observed accuracy. Đây là dấu hiệu có thể có systematic bias tại các cấu hình prospective, dù sáu điểm có phụ thuộc nhau và chưa đủ để kết luận.

Nên báo cáo signed error và per-question calibration ngoài MAE.

---

## 7.10. N9 — Hình 8, overlap và tỷ lệ 91%/83%

`S/experiments.tex:24` dùng identical-seed pairing.

Theo `S/appendix.tex:66`, overall matched gains theo cách đó là 0,59 và 0,78.

Từ lower-group gains 0,11 và 0,26:

\[
1-\frac{48(0.11)}{95(0.59)}
=90.58\%,
\]

\[
1-\frac{48(0.26)}{95(0.78)}
=83.16\%.
\]

Khớp 91% và 83%.

Với all-seed-pair values trong `S/appendix.tex:92`:

\[
\frac{47(1.09)+48(0.10)}{95}
=0.5898,
\]

\[
\frac{47(1.32)+48(0.26)}{95}
=0.7844.
\]

Sai khác nhỏ với 0,79 trong Bảng 3 nằm trong biên rounding của các group means.

### Phân tích answer length

`S/appendix.tex:94`.

\[
\frac{57(1.11)+38(0.35)}{95}=0.806,
\]

\[
\frac{56(1.68)+39(0.72)}{95}=1.286.
\]

Khớp mức raw gain ở Bảng 1 và Hình 10 trong giới hạn làm tròn.

---

## 7.11. N10 — Hình 9 và claim tám draws so với 40 draws

**Vị trí** — `S/experiments.tex:16,21`, `S/appendix.tex:101,106`.

Từ tọa độ vector Hình 9:

| Decoder | K | LLaDA | Dream |
|---|---:|---:|---:|
| SCOUT | 8 | 1,87384 | 2,27160 |
| EGI | 8 | 1,76977 | 1,82614 |
| EGI | 16 | 2,34439 | 2,56178 |
| SCOUT | 40 | 3,13684 | 3,81053 |
| EGI | 40 | 3,24211 | 3,77895 |
| Det | 40 | 1,47368 | 1,21053 |

### Kết quả khớp

EGI 16 so với SCOUT 8:

\[
2.34439-1.87384=0.47055,
\]

\[
2.56178-2.27160=0.29018.
\]

Khớp 0,47 và 0,29.

Tại \(K=40\), các số 3,24/3,14 và 3,78/3,81 cũng khớp caption.

### Điểm đáng ngờ cần giải trình

`S/experiments.tex:16` ghi

> “by 0.39 [0.15,0.63] and 1.06 [0.85,1.28] per question.”

Nếu dùng đúng các điểm Hình 9:

\[
1.87384-1.47368=0.40016,
\]

\[
2.27160-1.21053=1.06107.
\]

Dream khớp. LLaDA cho **0,40**, khác 0,39.

Khả năng cao main text dùng intact batches, trong khi Hình 9 dùng mọi subset của 40 drafts như caption ghi rõ. Nếu vậy hai số vẫn có thể cùng đúng.

**Cách sửa.** Nêu trực tiếp aggregation của comparison 8-vs-40 trong §6.2 và xác định CI được bootstrap từ estimand nào. Nếu sử dụng intact batches, không nên khiến người đọc hiểu chênh lệch đó được đọc trực tiếp từ hai điểm trên Hình 9.

---

## 7.12. N11 — List-only replay và full continuation

**Vị trí** — `T/steps.tex:12,18–19`, `S/controls.tex:60–61`, `S/appendix.tex:84`.

LLaDA, nếu full decoding cứu 10 wrong completions và làm mất 32 correct completions, net change là

\[
10-32=-22.
\]

\[
-22/3800\times100=-0.57895.
\]

Bảng 2:

\[
63.50-64.08=-0.58.
\]

Dream:

\[
29-58=-29,
\]

\[
-29/3800\times100=-0.76316.
\]

Khớp sai khác giữa 67,84 và 68,61 trong giới hạn rounding.

Immediate stops:

\[
2+37=39.
\]

Khớp `S/details.tex:45`.

### Điểm cần sửa rõ ràng

`S/appendix.tex:84`:

> “Full decoding adds at most 0.02 mean answers on the Instruct models and Dream Base.”

Trong khi `S/controls.tex:61` báo cáo full-minus-replay là

\[
+0.015,\qquad+0.029.
\]

Nếu hai câu dùng cùng comparator thì Dream vượt 0,02.

Có thể Appendix A đang nói về **expected list-only** vì

\[
2.27-2.25=0.02,
\]

còn Appendix F nói về **replay**.

Cần định danh comparator rõ ràng. Đây là bất nhất diễn đạt cụ thể, chưa đủ bằng chứng để kết luận số liệu gốc sai.

---

## 7.13. N12 — Tốc độ list-only và latency chính

**Vị trí** — `S/experiments.tex:31`, `S/appendix.tex:84`, `T/cost.tex:11,23`.

Main text:

> “0.19 and 0.21 seconds ... versus 1.37 seconds for both full decoders in the same run.”

Các tỷ lệ:

\[
1.37/0.19=7.2105,
\]

\[
1.37/0.21=6.5238.
\]

Appendix ghi 7,2× và 6,6×.

Mức 6,6× vẫn nằm trong phạm vi có thể giải thích bằng raw time chưa làm tròn.

**Điểm đáng lo hơn** là full SCOUT ở Bảng 14 có latency 4,1 và 4,0 giây, khác khoảng ba lần so với 1,37 giây trong experiment list-only.

Hai benchmark timing có thể khác GPU, implementation, batching hoặc stage of development. Bản thảo chưa mô tả đủ.

Tác giả cần ghi rõ hardware và protocol của cả hai lần đo. Không nên đặt hai nhóm latency ở các section khác nhau mà thiếu giải thích tương ứng.

---

## 7.14. N13 — Regeneration arithmetic

`S/appendix.tex:25`, `S/experiments.tex:29`.

\[
0/268=0\%.
\]

\[
8/291=2.749\%.
\]

\[
775/1672=46.352\%.
\]

\[
1009/1860=54.247\%.
\]

Khớp 46,4% và 54,2% sau rounding.

Với 50 câu hỏi, mỗi câu tám drafts, có 400 corresponding pairs và

\[
50\times8\times7=2.800
\]

cross-index pairs cho mỗi mô hình.

Các mẫu số 268, 291, 1.672, 1.860 là số cặp cả hai cùng đúng. Không có bất nhất.

Tuy nhiên, pairs chia sẻ draft nên không được dùng binomial CI ngây thơ. Appendix đã nhận diện điều này.

---

## 7.15. N14 — Informative pairs và matched effect

`S/controls.tex:33`.

Tỷ lệ informative pairs:

| Comparator | LLaDA | Dream |
|---|---:|---:|
| Det | 1.434/2.375 = 60,38% | 1.363/2.375 = 57,39% |
| EGI | 1.543/2.375 = 64,97% | 1.563/2.375 = 65,81% |

Nếu các cặp còn lại có matched gain bằng 0:

\[
0.98(1434/2375)=0.5917,
\]

\[
1.37(1363/2375)=0.7862.
\]

So với EGI:

\[
0.03(1543/2375)=0.0195,
\]

\[
0.12(1563/2375)=0.0790.
\]

Khớp 0,59, 0,79, 0,02 và 0,08 trong Bảng 3.

Đây là một consistency check đặc biệt tốt.

---

## 7.16. N15 — Natural QAMPARI

`S/natural.tex:11–14,28`, `S/findings.tex:31–33`.

LLaDA:

\[
0.289-0.199=0.090.
\]

Dream:

\[
0.506-0.386=0.120.
\]

Từ dev/test means:

\[
\frac{46(0.109)+37(0.068)}{83}
=0.09072,
\]

\[
\frac{46(0.141)+37(0.095)}{83}
=0.12049.
\]

Khớp với các giá trị được báo cáo trong biên rounding của thành phần.

Modal reference prefix reproduction:

- LLaDA — \(398/1328=29,97\%\).
- Dream — \(411/1328=30,95\%\).

Khi explore token đầu:

- LLaDA — \(126/1328=9,49\%\).
- Dream — \(148/1328=11,14\%\).

Có 123 và 196 draws không thực hiện được intervention, tương đương 9,26% và 14,76%.

Các con số này nên xuất hiện trong discussion chính vì chúng giải thích tại sao oracle position vẫn có tác dụng hạn chế.

---

## 7.17. N16 — Bảng 20 và QAMPARI transfer

Tôi chuyển Acc và #Ans về integer counts.

| Decoder | Correct draws L | Tổng distinct L | Correct draws D | Tổng distinct D |
|---|---:|---:|---:|---:|
| Det | 167 | 28 | 296 | 46 |
| EGI | 80 | 42 | 169 | 69 |
| DAEDAL | 193 | 50 | 314 | 58 |
| TLC | 145 | 53 | 298 | 85 |
| SCOUT | 136 | 42 | 312 | 92 |

Tất cả đều là số nguyên hợp lệ trên 4.000 draws và 500 câu hỏi.

R@8 gain so với Det:

\[
0.839-0.580=0.259,
\]

\[
1.894-1.034=0.860.
\]

Khớp +0,26 và +0,86.

Accuracy gain so với EGI:

\[
3.400-2.000=1.400,
\]

\[
7.800-4.225=3.575.
\]

Khớp +1,40 và +3,58.

---

## 7.18. N17 — Infinity-Chat và judge scores

**Vị trí** — `T/open.tex:16–21`, `S/experiments.tex:55,60`, `S/appendix.tex:115`.

Usable-pair increment:

\[
92.6-83.4=9.2,
\]

\[
88.6-81.0=7.6.
\]

Số cặp tăng trung bình:

\[
28(0.092)=2.576,
\]

\[
28(0.076)=2.128.
\]

Khớp 2,6 và 2,1.

SVP:

\[
0.163-0.141=0.022,
\]

\[
0.181-0.157=0.024.
\]

Judge means:

\[
(0.58+0.66+0.70)/3=0.6467,
\]

\[
(0.22+0.28+0.16)/3=0.22.
\]

Khớp 0,65 và 0,22.

Bảng 1 và Bảng 7 khớp toàn bộ giá trị SVP và Broken tương ứng.

---

## 7.19. N18 — Các bảng còn lại

| Bảng | Nội dung kiểm tra | Kết quả |
|---|---|---|
| Bảng 5 | Base means, optima, đối chiếu Bảng 3 và Hình 10 | Khớp |
| Bảng 8 | Số eligible lists, ranking, top-token success, CI chứa estimates | Khớp nội tại |
| Bảng 12 | Dataset totals và split descriptions | Khớp, thiếu manifest |
| Bảng 13 | Position/token policy với §6.1 | Khớp ở mức tổng quan |
| Bảng 14 | Sequence counts và runtime ratios | Số học đúng, protocol latency cần làm rõ |
| Bảng 15 | AR matched directions với Appendix E | Khớp |
| Bảng 16 | T1–T7 với các dữ liệu công bố | Phần lớn khớp, thiếu M3 và LFstart2 để tái kiểm tra hoàn toàn |
| Bảng 17 | Default rows Det, EGI, TLC và SCOUT so với Bảng 1 | Khớp toàn bộ |
| Bảng 18 | 20 câu × 8 draws, pilot accuracy và direction | Khớp trong giới hạn làm tròn |
| Bảng 19 | Đủ 24 prompts, constraint groups | Đủ, còn ambiguity trong scoring |
| Bảng 20 | Integer counts và transfer differences | Khớp |

### Bảng 16 và SRD

`T/criteria.tex:20` dùng 67,37% cho Dream SRD ở initial comparison, trong khi Bảng 1 dùng 65,26%.

`S/appendix.tex:50` giải thích rõ lý do thay đổi.

Đây là một exception đã được công bố, không phải lỗi tráo số liệu. Tuy vậy, cần thêm sensitivity sử dụng cùng một SRD run cho mọi comparison.

### Bảng 17 và 15 missing Dream runs

`S/appendix.tex:50` nói:

> “Table 17 excludes 15 Dream runs with undecodable tokens (nine Det, four EGI, two TLC).”

Từ các số aggregate không thể xác nhận chính xác chúng nằm ở configuration, question và seed nào.

Cần thêm valid \(N\) cho từng hàng, nguyên nhân undecodable token và missing-as-failure results cho cả R@8, #Ans. Câu “at most 0.26 points” hiện chỉ nói đến accuracy.

### Bảng 19 và strict-format compliance

`T/short.tex:17,23,33–35` có các yêu cầu “under 25 words”, “under 8 words”, “under 35 words” nhưng cột Word cap lần lượt ghi 25, 8, 35.

Cần xác định implementation sử dụng `<` hay `≤`. Một off-by-one có thể ảnh hưởng kết quả, đặc biệt khi Dream đạt 84,6% trước target 85%.

---

# 8. Audit hình vẽ, bảng biểu, trình bày và tuân thủ format

## 8.1. Kiểm tra trực tiếp đủ 11 hình

Nhìn chung, thiết kế hình có chất lượng tốt, palette khá nhất quán, sử dụng marker hình học để hỗ trợ phân biệt model. Tôi không quan sát thấy hiện tượng cắt mất nội dung chính hoặc chồng chữ nghiêm trọng trong 11 PNG.

Những vấn đề lớn nhất là kích thước chữ khi thu nhỏ vào ACL layout, overplotting và cách visual encoding có thể dẫn đến diễn giải quá mức.

### Hình 1 — `fig_teaser.png`

**Vị trí** — Trang 2, `S/introduction.tex:6–11`.

**Đánh giá — 8,5/10.**

Teaser rõ ràng và có tính ghi nhớ. Hàng SCOUT gồm Fe, Fe, Ti, Ni, Fe, Ni, Mn, Cu, tương ứng năm đáp án khác nhau. Det có một.

Mean accuracy và #Ans bên phải khớp Bảng 1:

- Det 51,24% và 0,99.
- SCOUT 67,84% và 2,27.

Sáu metals trong 40 draws ở Introduction khác năm metals của tám draws đầu, phù hợp với hai sample sizes.

**Điểm yếu.** Cột “Distinct” và “#Ans” có thể khiến người đọc mất vài giây để phân biệt example với dataset mean. Câu hỏi được chọn theo một criterion có conditioning trên Det collapse.

**Sửa.** Ghi trực tiếp “Example, \(K=8\)” và “95-question mean, \(K=8\)” trên hai panel. Có thể thêm tỷ lệ câu hỏi mà Det lặp lại toàn bộ tám lần để contextualize ví dụ.

---

### Hình 2 — `fig_first_token.png`

**Vị trí** — Trang 4, `S/findings.tex:1–6`.

**Đánh giá — 7,5/10.**

Heatmap minh họa khá mạnh sự dịch chuyển của branch point. Dấu âm và con số trong từng ô giúp người dùng bị hạn chế nhận biết màu.

Các giá trị \(n=20,14,2,3\) và \(20,13,3,2\) khớp Bảng 10.

**Điểm yếu.**

1. Các hàng \(n=2\) hoặc 3 có màu nổi bật ngang \(n=20\), có thể khiến người xem đánh giá quá cao độ ổn định.
2. Không có colorbar hoặc mô tả rõ common scale của hai heatmap.
3. Panel timing dùng các khoảng cách ngang bằng nhau cho 1, 4, 8, 16, 24, 28, 30, 31, 32. Caption có giải thích phần cuối được mở rộng, nhưng slope thị giác vẫn dễ bị đọc sai.
4. Chữ trên trục timing nhỏ khi in ở kích thước thực.
5. Panel timing chưa có uncertainty.

**Sửa.** Dùng heatmap có common colorbar, đánh dấu hàng \(n<5\), thêm CI hoặc confidence ribbon cho timing và dùng inset riêng cho steps 28–32.

---

### Hình 3 — `fig_timing.png`

**Vị trí** — Trang 4, `T/timing.tex:1–6`.

**Đánh giá — 8/10.**

Forest plot gọn, các CI khớp số liệu Appendix. Marker tròn/vuông hỗ trợ đọc không phụ thuộc màu.

**Điểm yếu.** Nhãn “Early, hidden”, “Late, original”, “Late, rewritten” chưa thể hiện rằng schedule có thể thay đổi và rewriting tốn thêm decoding pass.

X-axis được đặt theo “Loss”, khác chiều với nhiều hình “Gain” phía sau.

**Sửa.** Ghi trực tiếp “Matched #Ans loss vs early-visible” và thêm một cột nhỏ về số decoding passes. Đưa caveat schedule vào caption.

---

### Hình 4 — `fig_beta.png`

**Vị trí** — Trang 6, `S/method.tex:6–11`.

**Đánh giá — 8/10.**

Ba panel cho thấy trade-off khá rõ. Diamond tại 2,5, đường threshold 0 và vùng tô nhạt phía dưới là những lựa chọn tốt.

Các điểm grid khớp Bảng 4.

**Điểm yếu.** Đường cong trơn có cực đại giữa \(\beta=0\) và 1, trong khi bảng chỉ cung cấp một số điểm grid rời rạc.

Nếu đường cong được tính trực tiếp từ Eq. (3) trên dense grid thì hoàn toàn hợp lệ. Caption cần ghi rõ. Nếu đây là spline nội suy, extrema ở giữa không nên được xem là evidence.

Margin 0,2 điểm tại \(\beta=2.5\) khá nhỏ so với measurement uncertainty của EGI nhưng hình không thể hiện điều đó.

**Sửa.** Chú thích cách tạo đường cong, bổ sung uncertainty cho minimum recall margin và đánh dấu riêng feasible grid points.

---

### Hình 5 — `fig_long.png`

**Vị trí** — Trang 8, `T/long.tex:1–6`.

**Đánh giá — 6,5/10.**

Các tọa độ phù hợp Bảng 7. Hình compact và không có clipping.

**Điểm yếu chính.** Đường nối hai marker đang nối LLaDA và Dream trong cùng một method. So sánh mà người đọc cần nhất là EGI → SCOUT trong cùng model.

Chênh lệch Distance nhỏ khó đọc, đặc biệt LLaDA 0,184 so với 0,181. Không có CI nên visual có thể tạo cảm giác khác biệt đáng kể hơn thực tế.

**Sửa.** Chuyển thành paired difference plot SCOUT−EGI theo model, có zero line và CI cho Usable, Distance, SVP. Đây là một trong những hình nên sửa đầu tiên.

---

### Hình 6 — `fig_method.png`

**Vị trí** — Trang 14, `S/details.tex:29–34`.

**Đánh giá — 9/10.**

Hình giải thích thuật toán hiệu quả nhất trong bài. Nó minh họa đồng thời việc flatten logits, đảo ranking, giành lại acceptance mass và suppression của một valid candidate.

Dấu ✓/× hỗ trợ phân biệt màu. Các số liệu chính khớp Eq. (3) trong phạm vi rounding.

**Điểm yếu.**

- Dòng “Other 9 (total)” không phân tách accepted/uncredited mass.
- Chưa nêu rõ \(\beta=2.5\) ở tiêu đề cột cuối.
- Đây là generated development example theo `S/details.tex:47`, trong khi caption chưa nói trực tiếp.
- Được đặt tận trang 14 dù là hình có giá trị giải thích method cao nhất.

**Sửa.** Cân nhắc chuyển hình hoặc một phiên bản rút gọn lên §5. Ghi rõ generated example, \(\beta\) và việc mọi distribution được chuẩn hóa trên cùng candidate list.

---

### Hình 7 — `fig_predicted.png`

**Vị trí** — Trang 22, `S/appendix.tex:74–79`.

**Đánh giá — 7/10.**

Đường diagonal, phân biệt before/after generation bằng filled/hollow markers và model bằng shape là hợp lý.

Tôi đã tái tính được MAE từ tọa độ và xác nhận số liệu.

**Điểm yếu.**

- Nhiều điểm chồng lên nhau tại Accuracy 60–70% và #Ans 2–2,5.
- Dấu “+” cho Base checkpoint nằm trong marker nhỏ, khó đọc ở kích thước PDF.
- CI dọc bị chồng và có độ tương phản thấp.
- Khoảng cách aggregated points tới diagonal chưa cho biết per-question predictive quality.

**Sửa.** Tách prospective và retrospective thành hai hàng, thêm residual plot, in MAE trực tiếp và nêu số điểm chia sẻ cùng candidate lists. Có thể giảm phần khoảng trắng phía trên legend.

---

### Hình 8 — `fig_overlap.png`

**Vị trí** — Trang 22, `T/overlap.tex:1–6`.

**Đánh giá — 8/10 về nội dung, 7/10 về trình bày.**

Đây là một trong những hình có ý nghĩa quyết định đối với đánh giá validity.

Các điểm ở nhóm Lower cho thấy SCOUT đạt khoảng 1,03 và 1,30 answers, so với khoảng 1,09 và 0,95 của EGI. Ở nhóm Higher các giá trị tương ứng là 2,72/3,26 và 2,52/2,74.

Những số này có ý nghĩa hơn nhiều so với một câu chung chung về overlap.

**Điểm yếu.**

- Marker diamond màu xanh được dùng cho SCOUT và đồng thời cho matched gain ở panel khác.
- “Lower/Higher” chưa hiện trực tiếp threshold và \(N\).
- Panel đầu và giữa thiếu CI.
- Topic composition không xuất hiện trong hình.

**Sửa.** Ghi trực tiếp `Lower (n=48, median G=8)` và `Higher (n=47, median G=26)`. Đưa phần chính của hình lên main paper hoặc thêm bảng rút gọn ngay bên cạnh §6.2.

---

### Hình 9 — `fig_more_drafts.png`

**Vị trí** — Trang 23, `S/appendix.tex:98–103`.

**Đánh giá — 8,5/10.**

Đường coverage theo \(K\) là một evidence quan trọng. Hình cho thấy EGI vượt SCOUT trên LLaDA ở vùng \(K\) lớn, giúp tránh diễn giải quá mức từ \(K=8\).

**Điểm yếu.**

- Trục \(K\) được biểu diễn theo khoảng cách gần log nhưng chưa ghi rõ transform.
- DAEDAL và Det có màu gần nhau khi xem grayscale.
- Shaded intervals của SCOUT và EGI chồng lên nhau đáng kể.
- Sự khác biệt giữa subset-averaged và intact-batch evaluation rất dễ bị bỏ qua.

**Sửa.** Ghi log scale, đánh dấu \(K=8\) và \(K=40\), thêm paired-difference inset và tách riêng raw point estimates dùng trong headline.

---

### Hình 10 — `fig_story.png`

**Vị trí** — Trang 24, `S/controls.tex:35–40`.

**Đánh giá — 8/10.**

Clean forest plot. Tôi khôi phục được các accuracy differences xấp xỉ:

\[
4.1579,\quad16.6053,\quad0.0658,\quad0.0263.
\]

Các raw #Ans differences:

\[
0.8042,\quad1.2821,\quad1.1526,\quad0.7958.
\]

Khớp Bảng 1 và 5.

**Điểm yếu.** Caption “little change in mean accuracy” đúng về point estimate, nhưng CI của hai Base models còn rộng khoảng ±5 điểm.

Do đó, chưa thể suy ra equivalence hoặc non-inferiority.

**Sửa.** Thêm equivalence margin hoặc nhắc rõ uncertainty. Nên đổi axis thành “Raw change in #Ans” để phân biệt Bảng 3.

---

### Hình 11 — `fig_cut.png`

**Vị trí** — Trang 25, `S/controls.tex:45–50`.

**Đánh giá — 8,5/10.**

Đây là một robustness figure tốt. Các point estimates và CI cho R@8 đều nằm phía dương ở cả mười model–decoder comparisons.

Từ vector figure, lower bound nhỏ nhất xấp xỉ +0,31 điểm ở TLC trên LLaDA.

**Điểm yếu.**

- Ba hàng đầu có ba seed, hai hàng cuối có hai seed.
- Không đánh dấu multiplicity-adjusted significance.
- “applying top-\(p\) 0.95 to all token samplers” cần làm rõ ngoại lệ của SCOUT opening distribution.
- Hình không có EGI vì EGI vốn đã dùng truncation. Điều này hợp lý nhưng nên nhắc ở caption để tránh hiểu completeness sai.

**Sửa.** Thêm \(n_{\text{seeds}}\) bên cạnh từng hàng và ghi “unadjusted paired 95% intervals”.

---

## 8.2. Audit typography và bố cục bảng

### Bảng 1

Trang 7, `T/main.tex:2–21`.

13 cột trong hai-column layout, `\footnotesize`, superscript circle nằm sát số bằng `\rlap`.

Bảng vẫn đọc được ở kích thước tiêu chuẩn. Tuy vậy, typography khá dày và circle dễ bị bỏ qua.

Một vấn đề lớn hơn là các số in đậm biểu thị best mean, trong khi ở Bảng 3 bold biểu thị CI loại 0. Bảng 4 lại dùng bold cho những giá trị **thấp hơn** baseline.

**Đề xuất.** Chuẩn hóa visual convention hoặc nhắc semantics thật nổi bật trong từng bảng.

### Bảng 3

Trang 13, `T/paired.tex:1–52`.

32 hàng với bốn metric và CI. Đây là bảng hữu ích nhưng dày nhất bài. Có thể tách Instruct và Base thành hai bảng hoặc highlight các comparison chủ yếu.

### Bảng 4 và Bảng 6

Trang 14–15, `T/grid.tex:3–35`, `T/factors.tex:3–20`.

Việc dùng `adjustbox` để đưa bảng vào một cột làm chữ nhỏ hơn các bảng thông thường. Đặc biệt Bảng 6 có nhiều CI sát nhau.

Nên giảm precision ở những cột không quan trọng hoặc mở rộng thành hai cột.

### Bảng 10

Trang 18, `T/items.tex:1–54`.

Cung cấp toàn bộ diagnostic prompts là điểm cộng lớn về transparency. Nhưng lợi ích tái lập vẫn bị hạn chế do thiếu answer lists thực tế.

### Bảng 19

Trang 24, `T/short.tex:1–40`.

Danh sách 24 request dễ đọc, nhưng cần phân biệt instruction thực sự đưa vào model với implicit cap do evaluator áp đặt.

---

## 8.3. Cấu trúc và clarity

### Vấn đề 1. Thuật ngữ “first token” có hai nghĩa

`S/abstract.tex:1`, `T/roles.tex:18`.

> “the first token of an answer can be the last one chosen.”

> “‘Once’ applies to the first token written.”

Trong mDLM, “first token” có thể chỉ:

- Token ở sequence position 1.
- Token đầu tiên được commit theo decoding time.

EGI chọn vị trí entropy cao nhất nên hai khái niệm không luôn trùng nhau.

**Sửa.** Dùng nhất quán `position one`, `first committed token`, `first answer-bearing token`.

### Vấn đề 2. “Coverage” có nhiều đơn vị

`S/coverage.tex:16,23`.

\(D_K\) là expected distinct count. R@8 là normalized coverage. Trong một số đoạn, từ coverage được dùng cho cả hai đại lượng.

**Sửa.** Đặt phương trình riêng cho Acc, #Ans và R@8. Dùng `answer count` và `answer-set recall` khi trình bày chênh lệch để tránh nhầm đơn vị.

### Vấn đề 3. “Prefix sampling” và “left to right” chưa được phân biệt đầy đủ

`S/findings.tex:19`, `S/method.tex:64`, `T/position.tex:10`, `T/steps.tex:10`.

Một số đoạn có thể khiến người đọc nghĩ toàn bộ chuỗi được sinh autoregressively, trong khi phương pháp vẫn điền thêm vị trí phía sau song song.

**Sửa.** Định nghĩa một lần và dùng tên riêng cho prefix-prioritized parallel decoding.

### Vấn đề 4. Các mã M3 và LFstart2

`S/appendix.tex:56,115`, `T/criteria.tex:20`, `S/controls.tex:43,70`.

Hai tên này xuất hiện trong statistical family, judge evaluation và ablation nhưng không có specification tương ứng.

Đây là lỗi reproducibility rõ ràng nhất về thuật ngữ.

### Vấn đề 5. Cấu trúc văn phong và dấu hiệu AI-writing

Bài sử dụng nhiều tiểu mục dạng hỏi:

- “Where do answers diverge?”
- “Can the continuation adapt?”
- “Can rewriting recover the loss?”
- “Which alternatives are worth keeping?”

Phong cách này giúp đọc nhanh và tạo mạch kể chuyện khá rõ. Tuy nhiên, các câu ngắn, generic topic sentences và cấu trúc hỏi–đáp lặp lại có thể khiến một số reviewer cảm thấy bản thảo được biên tập quá công thức.

Tôi không có bằng chứng để suy luận tác giả đã sử dụng AI viết bài chỉ từ văn phong.

Điểm cần cải thiện là precision và research positioning. Nên thêm một đoạn cuối Introduction nêu ba đóng góp có phạm vi rõ ràng, đồng thời giảm các câu chuyển đoạn không mang thông tin thực nghiệm.

---

## 8.4. Page limit, A4, anonymity và build

| Hạng mục | Kiểm tra | Phán quyết |
|---|---|---|
| Document class | `main.tex:1–2`, 11pt, review ACL | Phù hợp cấu hình được mô tả |
| Title và author | `main.tex:21–23` | Anonymous ACL submission |
| Khổ giấy | 595,276 × 841,89 pt | A4 |
| Tổng trang | 25 | Khớp |
| Kết thúc Conclusion | Trang 8, trước dòng PDF 601 | Trong giới hạn tám trang được yêu cầu |
| Limitations | Bắt đầu trang 8 | Đạt |
| Ethical Considerations | Trang 9 | Có |
| References | Trang 9–11 | Có |
| Appendix A | Bắt đầu trang 12 | Khớp |
| PDF Author | Trống | Không phát hiện lộ danh tính |
| PDF Title/Subject/Keywords | Trống | Không phát hiện lộ danh tính |
| Font | Các font được kiểm tra đều embedded | Tốt |
| File đính kèm trong PDF | Không phát hiện | Tốt |
| Liên kết nhúng | 62 URI khác nhau, thuộc bibliography và tài nguyên công khai | Không phát hiện đường dẫn cá nhân |
| Source comments | Comment ở `main.tex:41` về spacing | Không chứa danh tính |
| Undefined citation/ref | 0 theo pre-audit | Đạt |
| Overfull hbox ≥ 5pt | 0 theo pre-audit | Đạt |
| Underfull vbox | Một cảnh báo | Không thấy ảnh hưởng nghiêm trọng |

Tôi đã kiểm tra trực tiếp các trang PDF và không thấy phần thân chính tràn sang trang 9.

`main.tex:42–53` có `\raggedbottom`, hook cho bibliography và float parameters tùy chỉnh sau main body. Tôi không phát hiện việc thay đổi margin, font size của toàn bộ nội dung hoặc thủ thuật làm ngắn main text một cách bất thường.

**Kết luận format.** Đạt yêu cầu tám trang và A4 theo tiêu chí do người yêu cầu cung cấp. Không có lỗi anonymity xác định được trong tài liệu đã kiểm tra. Tôi chưa xác nhận độc lập các quy định hành chính ACL 2027 bên ngoài hồ sơ được cung cấp.

---

# 9. Audit Related Work, citation, Limitations và Ethics

## 9.1. Kiểm kê `refs.bib`

Tôi đã đọc toàn bộ 54 entry và kiểm tra cấu trúc nội tại.

| Loại | Số lượng |
|---|---:|
| `@inproceedings` | 25 |
| `@misc` | 25 |
| `@article` | 4 |
| Tổng | 54 |
| Có `eprint` | 46 |
| Có DOI | 16 |
| `@misc` có arXiv eprint | 24 |
| `@misc` workshop poster | 1 |
| Năm 2027, `To appear` | 3 |

Có 54 title khác nhau, 46 eprint khác nhau và 16 DOI khác nhau trong bibliography.

Con số 47 của pre-audit là tập hợp rộng các entry có `@misc`, arXiv, CoRR hoặc dạng tương tự. Nó không có nghĩa là bài có 47 entry BibTeX thuộc loại `@misc`.

Không phát hiện duplicate citation key hoặc tài liệu chưa được cite.

---

## 9.2. Novelty so với các công trình gần nhất

Phân tích dưới đây dựa trên cách bản thảo mô tả prior work và metadata trong bibliography. Tôi không khẳng định các prior papers thực sự chỉ làm những gì tác giả tóm tắt.

| Công trình | Vị trí | Phần giao nhau với bài | Điều cần phân biệt |
|---|---|---|---|
| Jeon et al., Low-Confidence Remasking | `refs.bib:96–102`, `S/related.tex:13` | Position selection, suppression of rare proposals, EGI | Contribution bên ngoài việc thay EGI bằng opening verifier |
| Che et al., Who Gets Unmasked? | `refs.bib:121–127`, `S/related.tex:10` | Early fork commitment | Branch location có giá trị ngoài designated first-choice intervention hay không |
| Kim & No, First-Token Exploration | `refs.bib:295–301`, `S/related.tex:10` | First-token diversification | Đáp án đúng khác nhau thay vì reasoning trajectory |
| Wu et al., When Does Decoding Order Cost Coverage? | `refs.bib:139–145`, `S/related.tex:13` | Decoding order, coverage | Khác biệt giữa Pass@32 và accepted-answer coverage |
| Ni et al., Flexibility Trap | `refs.bib:104–110` | Giá trị của arbitrary order | Tách cơ chế sampling và timing |
| Hashemzadeh et al., Sample the Order | `refs.bib:129–137` | Test-time scaling bằng order | Đối chứng cùng budget với diversification theo position |
| Bai et al., Prism | `refs.bib:330–337`, `S/related.tex:16` | Diffusion search và self-verification | Candidate opening scoring bổ sung gì so với checking intermediate completions |
| Banayeeanzade et al. | `refs.bib:471–477`, `S/related.tex:16` | Ranking, calibration và diversity | Đóng góp riêng của model-based ranking trong masked generation |
| Wong et al., SimpleStrat | `refs.bib:238–247` | CoverageQA, stratification | So sánh trực tiếp với prompting hoặc stratified generation |
| Lin et al., Inter-Trajectory Dependence | `refs.bib:198–206` | Answer coverage và dependence | Giá trị của independent-draw setting |
| Olausson et al. | `refs.bib:75–84` | Position và token temperatures | Khác biệt giữa temperature tuning và verification-based reweighting |

### Điểm novelty có khả năng bảo vệ được

1. Xác định reference branch point độc lập với model drafts rồi dịch chuyển exploration trên controlled prompts.
2. Kết hợp forced timing, hidden opening và rewriting.
3. Dùng matched correct draws để tách một phần accuracy effect khỏi distinct-answer recovery.
4. Định lượng mức độ candidate-list distribution đã dự đoán response cuối cùng.

### Điểm novelty khó bảo vệ hơn

- Khám phá token đầu tiên.
- Dùng temperature cao cho một quyết định quan trọng.
- Self-evaluation của completion.
- Nhân logit distribution với exponential verifier score.
- Điều chỉnh confidence order để tránh premature stop.

Mỗi thành phần đều được đặt cạnh prior work tương đối gần trong chính bibliography.

**Đề xuất.** Thêm một comparative matrix ngắn giữa SCOUT, EGI, Fork-First, Prism, first-token exploration và stratified prompting, với các cột reference access, decision location, verification unit, independent sampling, output objective và budget.

---

## 9.3. Ba entry `year = 2027`

Tại thời điểm đánh giá cuối tháng 12/2026, ba entry này cần được ưu tiên kiểm tra.

### B1. `fan2026canvas`

`refs.bib:57–65`.

> “Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models”

> `booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence}`

> `year = {2027}`

> `note = {To appear}`

> `eprint = {2612.16437}`

**Nhận xét.** Đây là nguồn của SRD, một baseline quan trọng.

Năm 2027 không tự động sai nếu công trình đã được chấp nhận và sẽ xuất bản năm 2027. Tuy nhiên, hồ sơ nộp chỉ cho thấy metadata do tác giả khai báo.

**Yêu cầu.** Xác minh acceptance status, version của implementation và version được dùng để chạy SRD. Nếu chưa có xác nhận công khai phù hợp, sử dụng preprint metadata.

### B2. `hashemzadeh2026order`

`refs.bib:129–137`.

> “Sample the Order, Not the Token: Test-Time Scaling for Masked Diffusion Language Models”

> `booktitle = {International Conference on Learning Representations}`

> `year = {2027}`

> `eprint = {2612.30508}`

**Nhận xét.** Entry này rất gần chủ đề chính và có arXiv identifier thuộc tháng 12/2026.

Cần xác minh cả trạng thái “To appear” lẫn việc nội dung được trích dẫn có đúng với version hiện tại. Việc có preprint tháng 12/2026 tự thân chưa xác nhận publication status năm 2027.

### B3. `lin2026repair`

`refs.bib:198–206`.

> “Inter-Trajectory Dependence Limits Answer Coverage in Local dLLM Repair”

> `year = {2027}`

> `eprint = {2612.28808}`

**Nhận xét.** Bài sử dụng nguồn này ở `S/related.tex:7` để biện minh cho việc bảo toàn independent draws.

Cần kiểm tra xem kết luận về dependence có được chứng minh trong phạm vi local repair hay tổng quát cho mọi dạng coordinated sampling.

**Đánh giá chung.** Tôi không có căn cứ gọi ba tài liệu này là citation giả. Tôi xem cả ba là các entry có **publication metadata cần được xác minh độc lập trước khi nộp**.

Tên citation key chứa năm 2026 trong khi BibTeX year là 2027 không phải lỗi kỹ thuật. Key có thể phản ánh thời điểm tạo entry.

---

## 9.4. Các điểm citation đáng ngờ khác

### B4. Claim rất cụ thể về EGI nhưng bibliography chỉ trỏ preprint

`S/appendix.tex:44`.

> “EGI follows Section 6.2 of Jeon et al.”

`refs.bib:96–102`, arXiv `2609.34509`.

Bài dựa đáng kể vào chi tiết EGI, gồm temperature, entropy selection và cách apply truncation. Cần cố định version được tham chiếu và xác nhận Section 6.2 thực sự tương ứng với implementation sử dụng.

### B5. Phân biệt đóng góp của EOSER và paper training

`refs.bib:49–55`.

> “Taming Masked Diffusion Language Models via Consistency Trajectory Reinforcement Learning with Fewer Decoding Step”

Trong khi `S/experiments.tex:9` và `S/appendix.tex:44` dùng EOSER như một released decoding method.

Tiêu đề nguồn tập trung vào reinforcement learning. Chưa thể xác nhận từ bản thảo EOSER thuộc phần nào và có áp dụng hợp lệ dưới training-free conditions của bài hay không.

**Sửa.** Ghi cụ thể algorithm/section được áp dụng và xác nhận không yêu cầu checkpoint đã qua huấn luyện bổ sung.

### B6. Wu et al. workshop poster

`refs.bib:139–145`.

> “Poster at the NeurIPS 2026 Workshop on Diffusion Language Models: Foundations, Efficiency, and Reasoning.”

Tác giả mô tả rõ workshop poster, đây là điểm tốt. Tuy vậy, `S/related.tex:13` trích chi tiết “First”, “Or” và Pass@32.

Cần đảm bảo các claim đó có thể truy ngược trên tài liệu được dẫn và phân biệt phạm vi peer review của workshop với main proceedings.

### B7. Holtzman et al. được đặt sau một câu gồm nhiều thao tác

`S/coverage.tex:26`.

> “Det ranks positions by the largest token probability after applying \(T=0.6\) and top-\(p\) 0.95, independently of the sampled token.”

`refs.bib:40–47` là *The Curious Case of Neural Text Degeneration*.

Cách đặt citation có thể khiến người đọc tưởng nguồn này hỗ trợ toàn bộ confidence-order implementation.

**Sửa.** Đặt citation ngay sau nucleus sampling, sau đó mô tả deterministic position ranking như lựa chọn thiết kế của bài hoặc dẫn nguồn trực tiếp tương ứng.

### B8. Metadata các arXiv entry cũ

Các entry cần được kiểm tra khả năng đã có publication version trước cuối 2026 gồm:

- `ye2025dream`, `refs.bib:32–38`.
- `yang2025eoser`, `refs.bib:49–55`.
- `wu2026taps`, `refs.bib:67–73`.
- `ni2026flexibility`, `refs.bib:104–110`.
- `kim2025rainbow`, `refs.bib:147–153`.
- `zhang2025verbalized`, `refs.bib:249–255`.
- `li2025samplesmart`, `refs.bib:303–309`.
- `bie2025llada2`, `refs.bib:455–461`.
- `cheng2025sdar`, `refs.bib:463–469`.

Đây là danh sách cần kiểm chứng, không phải kết luận rằng chúng đã có venue.

### B9. Metadata DOI và author

Một số entry đặt DOI theo các format khác nhau, chẳng hạn `refs.bib:169,263` so với `refs.bib:345,383,404`.

Sự khác biệt format chưa đủ để kết luận DOI sai. Tôi đã xác nhận các DOI trong bibliography được nhúng vào PDF dưới dạng liên kết tương ứng, nhưng chưa kiểm tra khả năng resolve.

Các entry sử dụng `and others` cũng cần đối chiếu author ordering với official metadata khi tác giả thực hiện bước kiểm tra ngoài phạm vi blind review.

### B10. Khoảng trống Related Work

Tôi không bổ sung tên các paper bên ngoài mà chưa xác minh được. Tuy nhiên, bản thảo nên thảo luận rõ hơn các dòng nghiên cứu sau:

- Occupancy-based expected distinct sampling.
- Species richness và rarefaction trong đánh giá diversity.
- Sampling without replacement và coordinated diversification.
- Lookahead decoding, candidate reranking và verifier-guided decoding.
- Semantic equivalence của answer groups dưới incomplete references.
- Calibration và uncertainty của LLM self-verification.
- Decoding order trong block diffusion và semi-autoregressive generation.

Một số dòng đã có nguồn liên quan trong `refs.bib`, đặc biệt Hurlbert, FUDGE, controlled decoding và Prism. Bài có thể định vị sâu hơn bằng chính những nguồn đang có.

---

## 9.5. Limitations

**Vị trí** — `S/limitations.tex:1–10`.

Phần này có chất lượng khá tốt. Tác giả công khai:

- Hai model families và một ngôn ngữ.
- Phụ thuộc spelling/tokenization.
- Oracle branch location.
- Missing aliases.
- Sparse hits.
- Schedule confounding.
- RNG reuse.
- Latency differences.
- Truncation và hạn chế của usability filter.

Tôi đánh giá cao việc nêu chính xác giới hạn của timing intervention.

Tuy nhiên, năm điểm quan trọng khác cần xuất hiện trực tiếp trong Limitations:

1. Evaluation đã được quan sát qua các phiên bản trước của phương pháp.
2. Answer-set overlap và category concentration.
3. Generated development labels chưa được manual validation.
4. Candidate support khác nhau giữa các run và greedy baseline không hoàn toàn tái lập.
5. Điểm chất lượng dựa trên model judges và analysis được cố định sau một judge.

Đây là những hạn chế có thể thay đổi cách người đọc đánh giá độ tin cậy của kết quả chính.

---

## 9.6. Ethical Considerations

**Vị trí** — `S/limitations.tex:12–14`.

> “A mistaken check can suppress an unfamiliar name across all eight draws.”

Đây là một nhận định phù hợp, được minh họa phần nào qua Hình 6.

Tác giả cũng thừa nhận chưa đo demographic differences, tránh đưa ra fairness claim vượt dữ liệu.

Những bổ sung đáng cân nhắc:

- Đánh giá bias của verifier theo mức độ phổ biến của entity.
- Sử dụng PopQA popularity strata đã có để phân tích rare-entity suppression.
- Nêu rõ provenance của generated questions.
- Báo cáo cách xử lý dữ liệu khi sử dụng external model judges.
- Mô tả giới hạn của reference-based correctness đối với các đáp án hợp lệ nhưng ít phổ biến.

`S/appendix.tex:53` công khai một phần GPU hours, gồm 37 B200 hours, 13 A30/L4 hours, ít nhất 60 giờ development và khoảng ba A100 hours. Tổng cộng ít nhất khoảng 113 accelerator-hours được mô tả, nhưng tác giả đã ghi rõ còn nhiều run chưa bao gồm.

Không nên dùng con số đó như tổng chi phí hoàn chỉnh của dự án.

---

# 10. Câu hỏi rebuttal, chấm điểm A* và lộ trình sửa

## 10.1. Tám câu hỏi rebuttal có thể quyết định Accept/Reject

### Q1. Independent confirmation và overlap

`S/details.tex:27`, `S/appendix.tex:90–92`.

Các tác giả có thể cung cấp một evaluation thực sự mới sau khi freeze SCOUT, trong đó không chia sẻ category hoặc answer entities với development, và báo cáo cả raw lẫn matched gain trước EGI không?

Nếu chưa có dataset mới, hiệu ứng còn bao nhiêu sau khi điều chỉnh đồng thời answer-set size, topic, baseline accuracy và answer length?

Đây là câu hỏi quan trọng nhất đối với quyết định Main của tôi.

### Q2. Timing có còn hiệu lực khi schedule và randomness được kiểm soát?

`S/findings.tex:46–49`, `S/limitations.tex:7`.

Khi giữ nguyên schedule của các vị trí khác và dùng independent continuation RNG cho late opening, matched losses 0,15–0,18 còn tồn tại không?

Xin cung cấp separate effects của visibility, opening distribution và schedule.

### Q3. SCOUT thực sự cải thiện repetition so với EGI bao nhiêu?

`T/paired.tex:9,19`, `S/controls.tex:58`.

Hai matched advantages so với EGI chỉ đạt 0,02 và 0,08. Với Fork-First, các contrast là −0,06 và +0,05.

Các tác giả có thể cung cấp rarefaction curves trên common correct-hit support và báo cáo mức cải thiện tối thiểu có ý nghĩa thực tế không?

### Q4. Vì sao cần full SCOUT trên tác vụ chính?

`T/steps.tex:12,18–19`, `S/controls.tex:61`.

List-only replay có accuracy cao hơn và giữ khoảng 99% coverage.

Các tác giả có thể báo cáo một live list-only decoder có cùng immediate-stop semantics, cùng hardware và năm seeds, gồm R@8, matched #Ans và latency không?

Nếu nó đạt cùng hiệu năng, đóng góp thuật toán chính nên được xác định lại thế nào?

### Q5. Khi matched wall-clock và matched FLOPs, ranking có thay đổi không?

`T/cost.tex:11–23`, `S/experiments.tex:21`.

SCOUT chậm hơn EGI khoảng 1,7–2 lần. Đồng thời 16 EGI draws đạt coverage cao hơn tám SCOUT draws.

Xin cung cấp comparison tại cùng latency trên một GPU và giải thích sự khác biệt giữa full decoding 1,37 giây với 4,0–4,1 giây.

### Q6. Branch specificity có tồn tại trên natural questions?

`S/natural.tex:11–28`.

Branch-minus-first sau matching chưa khác 0, chỉ có 7/166 và 20/166 informative pairs.

Các tác giả có thể chạy \(b-1,b,b+1\) trên một tập natural questions có cao hơn về hit rate, đồng thời dùng một predicted branch point không truy cập reference không?

### Q7. Algorithm implementation có đúng với distribution được công bố?

`S/details.tex:49–59`, `S/algorithm.tex:20–27`.

Các tác giả sử dụng thuật toán nào để sample fixed-cardinality subset theo

\[
P(S)\propto e^{\sum_{i\in S}u_i}?
\]

Xác suất inclusion \(p_L\) được tính chính xác hay xấp xỉ? Position one được hard-force tại step một hay chỉ được cộng 32? M3 và LFstart2 được cấu hình ra sao?

### Q8. Stability của hyperparameter và judge conclusions

`S/details.tex:22–27`, `S/appendix.tex:115`.

Trong bootstrap toàn bộ development selection, \(\beta=2.5\) được chọn bao nhiêu phần trăm số lần? Kết quả thay đổi thế nào nếu loại generated labels chưa xác minh?

Đối với Infinity-Chat, kết luận quality còn giữ được khi chỉ dùng hai judge đánh giá sau analysis freeze, tính cả truncation và kiểm soát response length không?

---

## 10.2. Bảng chấm điểm ARR và quy đổi NeurIPS/ICML

Các điểm dưới đây phản ánh judgment của reviewer. Quy đổi giữa các hội nghị là đánh giá tương đối, không phải bảng chuyển đổi hành chính chính thức.

| Tiêu chí | ARR 1–5 | Quy đổi 1–10 | Lý do |
|---|---:|---:|---|
| **Soundness** | **3,0** | **6,0** | Toán đúng, nhiều controls tốt, còn confounding và adaptive evaluation |
| **Excitement / Novelty** | **3,5** | **7,0** | Branch-point và timing đáng quan tâm, novelty thuật toán hạn chế hơn |
| **Clarity** | **4,0** | **8,0** | Mạch kể chuyện tốt, hình khá đẹp, một số thuật ngữ và aggregation chưa rõ |
| **Reproducibility** | **2,5** | **5,0** | Chi tiết nhiều nhưng thiếu algorithm specification, data manifests và stability evidence |
| **Experimental rigor** | **3,0** | **6,0** | Nhiều baseline, có CI và Holm, chưa matched compute hoặc independent confirmation đầy đủ |
| **Significance** | **3,0** | **6,0** | Kết quả hữu ích cho short multi-answer QA, transfer không đồng đều |
| **Overall** | **2,5** | **5,0** | Giá trị khoa học đủ rõ, vẫn còn ba vấn đề chặn Main |
| **Confidence** | **4,5** | **9,0** | Đã đọc toàn bộ source, hình, PDF và tái kiểm tra số liệu. Thiếu raw trajectories và nguồn citation bên ngoài |

### Phán quyết riêng theo venue

| Venue | Verdict | Nhận định |
|---|---|---|
| **ACL 2027 Main** | **Weak Reject** | Cần một vòng xác nhận độc lập và cơ chế can thiệp sạch hơn |
| **ACL 2027 Findings** | **Weak Accept** | Đóng góp phân tích có giá trị, kết quả negative hữu ích và trình bày trung thực |
| **NeurIPS** | **Weak Reject — 5/10** | Cơ chế chưa định danh đủ chặt, thuật toán có tính kết hợp nhiều thành phần đã biết |
| **ICML** | **Weak Reject — 5/10** | Chưa có theoretical hoặc empirical advantage đủ mạnh trước matched-cost baselines |

Tôi sẽ không đề xuất Strong Reject. Hồ sơ có nhiều kết quả thật sự đáng quan tâm và không có lỗi toán học nền tảng hay sai lệch số liệu lớn đã được xác minh.

---

## 10.3. Top 5 Kill-Shots có thể khiến bài bị Reject

| Hạng | Kill-shot | Evidence quyết định |
|---:|---|---|
| **1** | Evaluation đã được quan sát trước, và 91%/83% matched improvement tập trung ở nhóm high-overlap | `S/details.tex:27`, `S/experiments.tex:24` |
| **2** | Không có clear matched-diversity gain so với EGI hoặc Fork-First | `T/paired.tex:9,19`, `S/controls.tex:58` |
| **3** | Timing intervention còn schedule confounding và RNG coupling | `S/findings.tex:46–49` |
| **4** | List-only giữ khoảng 99% coverage, accuracy còn cao hơn, full decoder tốn nhiều thời gian hơn | `T/steps.tex:12,18–19`, `S/experiments.tex:31` |
| **5** | Natural branch-minus-first chưa được xác nhận, QAMPARI transfer không đạt criterion dự kiến | `S/natural.tex:11–14`, `S/controls.tex:27` |

Một reviewer có thể dựa riêng vào Kill-shot 1 và 3 để phản đối paper như một nghiên cứu cơ chế. Reviewer thiên về algorithm có thể dựa vào 2 và 4 để phản đối novelty và efficiency.

---

## 10.4. Điều kiện để nâng lên Clear Accept tại ACL 2027 Main

Tôi sẽ cân nhắc nâng lên **4/5 ARR, khoảng 8/10** nếu revision tạo được phần lớn các bằng chứng sau.

### Điều kiện A. Một independent evaluation đủ thuyết phục

- Mô hình và hyperparameter được freeze trước.
- Ít nhất một tập dữ liệu có answer spaces mới.
- Có scoring được xác nhận độc lập.
- Báo cáo EGI, SCOUT, list-only, checked EGI và một prompting baseline.
- CI đủ hẹp để phân biệt improvement có ý nghĩa thực tế.

Không cần mọi model đều đạt SOTA, nhưng phải xác định được khi nào phương pháp có lợi và kết luận đó phải được xác nhận ngoài tập đã dùng để phát triển.

### Điều kiện B. Timing mechanism được kiểm tra sạch hơn

- Fixed schedule hoặc schedule-replayed control.
- Fresh independent continuation randomness.
- Kiểm soát final-step commit cardinality.
- Phân tích trực tiếp opening distribution.
- Báo cáo confidence intervals cho các contrast định danh riêng từng cơ chế.

Nếu timing result còn giữ được sau các control này, tôi sẽ nâng đáng kể Soundness.

### Điều kiện C. Giá trị của branch location được nâng từ oracle sang inference-time prediction

Tác giả có thể chọn một trong hai hướng.

- Xây dựng predicted branch-point estimator có lợi ích trên natural shared openings.
- Hoặc chuyển trọng tâm sang một bài mechanistic study với giới hạn rõ ràng rằng SCOUT chỉ là một operational probe sử dụng first-position proxy.

Hướng thứ hai vẫn có khả năng đạt Main nếu phân tích cơ chế đủ mạnh.

### Điều kiện D. Clarify practical contribution của list-only và full SCOUT

Cần biết chính xác trong điều kiện nào continuation giúp ích, khi nào list-only đã đủ, và mức giá phải trả cho phần cải thiện.

Một Pareto frontier tốt có giá trị hơn việc thêm nhiều baseline default.

### Điều kiện E. Reproducibility package hoàn chỉnh

- Frozen data manifests.
- Diagnostic labels và aliases.
- Scorer.
- Complete Algorithm 1.
- M3/LFstart2 specification.
- Per-question result files.
- Seed/run sensitivity.
- Bibliography đã xác minh.

---

## 10.5. Action Plan P0 / P1 / P2 ánh xạ trực tiếp vào source

### P0 — Bắt buộc trước khi kỳ vọng ACL Main

| Ưu tiên | Việc cần làm | File/bảng/hình liên quan | Tiêu chí hoàn thành |
|---|---|---|---|
| P0.1 | Independent evaluation, answer-disjoint hoặc category-disjoint | `S/coverage.tex`, `S/details.tex`, `T/data.tex`, `S/controls.tex`, Hình 8 | Có bảng frozen transfer và paired CI mới |
| P0.2 | Timing factorial control với fresh RNG và schedule replay | `S/findings.tex:38–49`, `S/appendix.tex:68–71`, Hình 2–3 | Tách được visibility, schedule, opening selection |
| P0.3 | Live list-only decoder và matched-cost comparisons | `S/experiments.tex:16–43`, `T/main.tex`, `T/steps.tex`, `T/cost.tex`, Hình 9 | Có performance–latency curves trên cùng hardware |
| P0.4 | Chuẩn hóa checked EGI, Fork-First và SCOUT | `S/appendix.tex:27–30`, `S/controls.tex:58`, `T/factors.tex` | Cùng support, canvas, budget và continuation |
| P0.5 | Viết đầy đủ subset sampling, floor, stop handling và first-step constraint | `S/algorithm.tex`, `S/details.tex:49–59` | Có thể triển khai lại từ manuscript |
| P0.6 | Xác định rõ estimand của 8-vs-40, replay và expected list | `S/experiments.tex:16,31`, `S/appendix.tex:84,101–106` | Mọi con số có comparator và aggregation duy nhất |
| P0.7 | Thu hẹp các claim nhân quả, generalization và efficiency | `S/abstract.tex`, `S/introduction.tex`, `S/conclusion.tex`, `S/limitations.tex` | Claim phản ánh đúng evidence sau controls |

### P1 — Nâng độ chặt và sức cạnh tranh

| Ưu tiên | Việc cần làm | File/bảng/hình liên quan |
|---|---|---|
| P1.1 | Natural branch \(b-1,b,b+1\), entropy-matched và predicted \(\hat b\) | `S/natural.tex`, `S/findings.tex`, Bảng 11 |
| P1.2 | Rarefaction curves, conditional collision và common-support analysis | `S/coverage.tex`, `S/appendix.tex`, Bảng 3 |
| P1.3 | Bootstrap toàn bộ hyperparameter selection | `S/details.tex`, `T/grid.tex`, Hình 4 |
| P1.4 | Xác minh generated labels, disagreement audit | `S/details.tex`, `T/data.tex`, `S/controls.tex` |
| P1.5 | Seed variance, numerical reproducibility và baseline rerun | `S/appendix.tex:49–56`, `T/criteria.tex`, `T/trade.tex` |
| P1.6 | Công bố full Holm family và định nghĩa M3/LFstart2 | `T/paired.tex`, `T/criteria.tex`, `S/controls.tex` |
| P1.7 | Length-matched quality, truncation-aware evaluation và checker routing ablation | `S/experiments.tex:50–60`, `T/open.tex`, Hình 5 |
| P1.8 | Full evaluation trên ít nhất một block-diffusion checkpoint | `T/partner.tex`, `S/appendix.tex`, `S/limitations.tex` |
| P1.9 | Xác minh ba citation năm 2027 và các baseline references | `refs.bib`, `S/related.tex`, `S/appendix.tex:44` |

### P2 — Hoàn thiện presentation và khả năng đọc

| Ưu tiên | Việc cần làm | File/bảng/hình liên quan |
|---|---|---|
| P2.1 | Chuẩn hóa notation cho sequence position và decoding time | `S/coverage.tex`, `S/findings.tex`, `T/roles.tex` |
| P2.2 | Định nghĩa Acc, R@8, #Ans bằng công thức | `S/coverage.tex` |
| P2.3 | Chuyển American-car example hoặc bản rút gọn lên main paper | `S/method.tex`, `S/details.tex`, Hình 6 |
| P2.4 | Đưa overlap result lên vị trí nổi bật hơn | `S/experiments.tex`, Hình 8 |
| P2.5 | Cải thiện uncertainty visualization và marker overlap | Hình 2, 4, 5, 7, 9, 11 |
| P2.6 | Chuẩn hóa bold, circle, significance legend và rounding notes | Bảng 1, 3, 4, 5, 6, 17 |
| P2.7 | Ghi rõ strict inequality của word caps | `T/short.tex`, `S/appendix.tex:121` |
| P2.8 | Mở rộng discussion về verifier bias và rare entities | `S/limitations.tex`, `S/controls.tex` |

---

## 10.6. Khuyến nghị cuối cùng của Area Chair

Nếu phải lựa chọn một chiến lược revision duy nhất, tôi khuyến nghị **đặt nghiên cứu cơ chế answer collapse làm trung tâm và xem SCOUT là công cụ thực nghiệm để kiểm tra các dự đoán của cơ chế đó**.

Kết quả khoa học có sức thuyết phục nhất của bản thảo là ba quan sát sau.

- Exploration có giá trị khác nhau tùy vị trí mà các đáp án hợp lệ thực sự phân kỳ.
- Khả năng phục hồi đáp án chịu ảnh hưởng mạnh của decoding schedule, đặc biệt ở giai đoạn cuối.
- Trên short-answer QA, phân phối của một tập nhỏ provisional completions đã giải thích được phần lớn coverage cuối cùng.

Kết quả thứ ba đặc biệt thú vị. Việc full decoding hầu như không cải thiện list-only có thể trở thành một phát hiện quan trọng về cách mDLM phân bổ answer probability. Hiện tại, phát hiện đó đồng thời làm suy yếu lập luận về sự cần thiết của full SCOUT.

**Verdict cuối cùng — ACL Main: Weak Reject. ACL Findings: Weak Accept.**

Bài có một nền tảng thực nghiệm tốt, nhiều kết quả có thể tái kiểm tra và mức độ trung thực đáng ghi nhận. Khoảng cách tới Main nằm chủ yếu ở chất lượng xác nhận độc lập, khả năng định danh causal mechanism và việc chứng minh phần giá trị bổ sung so với những đối chứng đơn giản, mạnh và rẻ hơn.