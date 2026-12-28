# Blind Peer Review — *Where Do the Other Answers Go? Tracing Answer Collapse in Masked Diffusion Language Models*

**Loại đánh giá:** Phản biện độc lập mô phỏng Senior Reviewer / Area Chair trước khi submission.  
**Mốc đánh giá:** 28/12/2026.  
**Đối tượng:** Bản PDF 23 trang, project `6b289bc01bdca6126f524560`.

| Tiêu chí | Đánh giá |
|---|---|
| **ARR Overall** | **2.5/5 — Borderline Findings** |
| **ACL Main** | **Weak Reject** |
| **NeurIPS / ICML** | **4/10 — Weak Reject** |
| **Confidence** | **4/5** |
| Đóng góp mạnh nhất | Thí nghiệm đảo chiều hiệu ứng khi thay đổi vị trí exploration theo branch point |
| Rủi ro lớn nhất | Confounding trong diagnostic benchmark, tính mới so với các công trình cuối 2026, và khả năng giải thích kết quả bằng một candidate-list decoder đơn giản hơn |

**Nhận định tổng quát:** Bài có một phát hiện thực nghiệm đáng công bố. Tuy nhiên, ở trạng thái hiện tại, bằng chứng mạnh nhất ủng hộ một kết luận hẹp hơn câu chuyện khoa học mà bản thảo muốn xây dựng. Tôi chưa sẵn sàng đề nghị ACL Main. Tôi sẽ cân nhắc Findings nếu tác giả giải quyết tốt các vấn đề về experimental identification, reproducibility và evaluation integrity.

### Phạm vi và giới hạn của bản audit

Tôi đã thực hiện các bước sau trong chế độ chỉ đọc.

- Đọc toàn bộ `manuscript_bundle.txt`, gồm 1.511 dòng, đối chiếu nội dung với **30 file `.tex` active và `refs.bib`** trong thư mục source. Không phát hiện khác biệt nội dung.
- Đọc đủ 17 bảng, Algorithm 1, toàn bộ Appendix A–E, Limitations và Ethical Considerations.
- Quan sát trực tiếp cả sáu PNG. Đồng thời đọc tọa độ vector trong các PDF hình để kiểm tra những số liệu bị làm tròn hoặc khó đọc trên PNG.
- Kiểm tra PDF thực tế, vị trí các section, kích thước trang, metadata, font và số thứ tự bảng/hình.
- Tính lại các hiệu số, tỷ lệ, một số bootstrap distribution và exact paired sign-flip tests mà dữ liệu công bố cho phép.
- Tra cứu các công trình công khai qua arXiv, ACL Anthology, proceedings và chương trình hội nghị. Không đưa nội dung bản thảo chưa công bố lên dịch vụ tìm kiếm.
- Không tạo, sửa, xóa file. Không sử dụng các file template và file ngoài danh sách active mà bạn yêu cầu bỏ qua.

Tôi **không có dữ liệu từng draft, logits, candidate lists, individual judge ratings hoặc implementation thực nghiệm** trong phạm vi tài liệu được chỉ định. Vì vậy, tôi phân biệt rõ ba mức độ bằng chứng dưới đây.

| Ký hiệu | Ý nghĩa |
|---|---|
| **✓ Verified** | Kiểm tra trực tiếp được từ tài liệu, dữ liệu bảng, hình hoặc nguồn công khai |
| **△ Concern** | Có căn cứ cụ thể để nghi ngờ, cần raw data hoặc code để kết luận |
| **✗ Error** | Có mâu thuẫn hoặc lỗi có thể xác định trực tiếp |

Các đường dẫn dạng `sections/findings.tex:25` dưới đây là số dòng source, không phải số dòng in bên lề PDF.

---

# 1. Tóm tắt trung lập & Bản đồ luận điểm

## 1.1. Paper summary

Bài báo nghiên cứu hiện tượng **answer collapse** trong masked diffusion language models, tức nhiều lần sampling độc lập tập trung vào một số ít câu trả lời đúng dù tồn tại nhiều đáp án hợp lệ.

Thiết kế nghiên cứu có ba tầng.

### Tầng thứ nhất — Định nghĩa và đo lường coverage

Bài sử dụng CoverageQA với 50 câu development và 95 câu evaluation, mỗi batch gồm tám independent drafts. Bài phân biệt:

- `Acc`: tỷ lệ draft đúng.
- `#Ans`: số nhóm đáp án đúng khác nhau.
- `R@8`: tỷ lệ nhóm đáp án hợp lệ được bao phủ.
- `#Ans at equal hits`: số đáp án khác nhau sau khi cân bằng số draft đúng.

Điểm quan trọng là một decoder có thể tăng coverage bằng hai cách khác nhau, tăng accuracy hoặc giảm repetition trong các draft đúng.

### Tầng thứ hai — Xác định vị trí và thời điểm xảy ra collapse

Bài thực hiện hai nhóm intervention.

1. Trên 40 diagnostic questions, thay đổi vị trí được sampling rộng hơn, sử dụng \(T=4\) tại một trong bốn token đầu tiên.
2. Trên 95 CoverageQA questions, ép vị trí đầu tiên được unmask tại các bước khác nhau trong 32 decoding steps.

Tác giả định nghĩa **branch point** từ các reference answers, bằng vị trí khác nhau đầu tiên phổ biến nhất giữa các cặp đáp án hợp lệ.

Phát hiện trung tâm là vị trí có lợi nhất cho exploration thường trùng với branch point. Với các câu hỏi mà đáp án khác nhau ngay từ token đầu tiên, trì hoãn token đó tới bước cuối làm giảm coverage.

### Tầng thứ ba — Đề xuất OpenFirst

OpenFirst xây dựng một phân phối cho first token theo quy trình:

1. Tính logits \(z(v)\) ở vị trí đầu tiên trên fully masked canvas.
2. Lấy tối đa 16 candidate tokens từ top 512 và nucleus 0.95.
3. Tạo greedy completions trên canvas 16 vị trí, dùng hai forward passes.
4. Kiểm tra độ dài để quyết định có chạy verification hay không.
5. Nếu đủ điều kiện, sử dụng chính backbone model để đánh giá mỗi completion bằng ba dạng prompt.
6. Reweight candidate logits theo

\[
q(v)=
\frac{\exp(z(v)/T+\beta s(v))}
{\sum_{u\in V}\exp(z(u)/T+\beta s(u))},
\qquad T=4,\quad\beta=2.5.
\]

7. Sampling độc lập tám opening tokens rồi tiếp tục generation bằng prefix-oriented decoding.

Hai backbone chính là LLaDA-8B-Instruct và Dream-v0-Instruct-7B. Bài còn đánh giá hai Base variants, chín decoder configurations chính, các autoregressive comparators, Infinity-Chat, 24 strict-format prompts và một số development diagnostics.

## 1.2. Claim map

| ID | Claim và trích dẫn nguyên văn | Vị trí |
|---|---|---|
| **C1** | “answer collapse” là sự tập trung repeated draws trên một tập nhỏ câu trả lời hợp lệ | `sections/introduction.tex:13`, `sections/coverage.tex:4–15` |
| **C2** | “exploration helps most where correct answers first diverge” | `sections/abstract.tex:1`, `sections/findings.tex:20–31`, Figure 2 |
| **C3** | “The reversal persists when we match the number of correct draws.” | `sections/introduction.tex:17`, `sections/appendix.tex:16–18` |
| **C4** | “On 87 of 88 CoverageQA questions with multiple answers, most answer pairs differ at the first token.” | `sections/introduction.tex:19`, `sections/findings.tex:20` |
| **C5** | “The steepest drop comes between the last two steps.” | `sections/introduction.tex:19`, `sections/findings.tex:36–46`, Figure 2 |
| **C6** | “Choosing it just one step earlier recovers much of the lost coverage.” | `sections/abstract.tex:1`, `sections/findings.tex:41` |
| **C7** | “both models distinguish correct from incorrect answers more reliably once they see a completion” | `sections/abstract.tex:1`, `sections/findings.tex:55`, Table 8 |
| **C8** | “eight draws from OpenFirst cover more distinct correct answers per question on CoverageQA than forty under confidence-based decoding” | `sections/abstract.tex:1`, `sections/experiments.tex:18`, Figure 6 |
| **C9** | OpenFirst giảm repetition ngay cả sau khi match số câu trả lời đúng | `sections/experiments.tex:23`, Table 3 |
| **C10** | “The clearest advantage for OpenFirst is accuracy” khi so với EGI | `sections/experiments.tex:35–37`, Table 3 |
| **C11** | “The list alone predicts mean accuracy within 0.3 points and coverage within 0.03 answers” | `sections/experiments.tex:47`, Table 2, Figure 5 |
| **C12** | Khi các câu trả lời có chung opening, OpenFirst đạt coverage gần prefix sampling thông thường | `sections/method.tex:4`, `sections/experiments.tex:50–54`, `sections/conclusion.tex:8` |
| **C13** | “verification trades some coverage for accuracy” | `sections/experiments.tex:61–63`, Tables 2 và 6 |
| **C14** | “OpenFirst leads on SVP on all four models.” | `sections/experiments.tex:75`, Tables 1, 3, 5 và 7 |
| **C15** | Verification được tính vào decoding budget | `sections/method.tex:57`, `sections/experiments.tex:11,80`, Algorithm 1, Table 11 |

Đây là một bài **mechanistic empirical analysis kết hợp decoding method**. Theo tôi, giá trị khoa học của paper phụ thuộc chủ yếu vào C2–C7, trong khi sức cạnh tranh với các method papers phụ thuộc vào C8–C15.

---

# 2. Điểm mạnh thực chất

## S1. Phân biệt accuracy và diversity trong các câu trả lời đúng là đóng góp hữu ích

**Location:** `sections/coverage.tex:10–19`, `sections/appendix.tex:62–71`, Eq. (1), Eq. (8), Table 3.

> “If one decoder gets five drafts right and another gets three, we average coverage over all ten triples from the five and compare it with coverage of the other three.”

Đây là một lựa chọn đánh giá tốt hơn đáng kể so với việc chỉ báo cáo distinct outputs, self-BLEU, embedding diversity hoặc Pass@\(k\).

Ví dụ, Table 1 cho LLaDA:

| Decoder | Acc | #Ans |
|---|---:|---:|
| SRD | 61.05 | 0.61 |
| TLC | 61.45 | 1.25 |

Accuracy gần như bằng nhau nhưng số câu trả lời đúng khác nhau chênh hơn hai lần.

Bài nhận diện được điều mà nhiều nghiên cứu decoding bỏ qua, đó là một model có thể trả lời đúng thường xuyên nhưng gần như không cung cấp thêm thông tin khi người dùng yêu cầu lựa chọn khác.

**Đánh giá:** Đây là một trong những phần nên giữ nguyên về mặt ý tưởng khi sửa bài.

## S2. Thí nghiệm đảo chiều vị trí exploration có tín hiệu thống kê thực sự

**Location:** `sections/findings.tex:25–31`, `sections/appendix.tex:13–18`, `tables/items.tex:9–49`, Figure 2.

> “Moving exploration from token one to two costs 0.48 and 0.35 answers when questions branch at one [...] but adds 1.29 and 1.42 when they branch at two.”

Tôi đã tái tính các contrast từ Table 17. Cả bốn giá trị chính đều khớp.

Đặc biệt, với các câu có branch point muộn:

- LLaDA có 16 positive effects, 3 ties, 0 negative effects.
- Dream có 18 positive effects, 0 ties, 0 negative effects.

Đây là tín hiệu mạnh, khó quy toàn bộ cho một hoặc hai outlier.

Điểm yếu của thí nghiệm nằm ở **cách giải thích nguyên nhân và khả năng khái quát**, không nằm ở việc các giá trị trung bình thiếu tín hiệu.

## S3. Phân biệt position selection và token sampling tương đối chặt chẽ

**Location:** `sections/coverage.tex:22`, `sections/related.tex:13`, `sections/findings.tex:38`.

> “Det ranks positions by the probability of their likeliest token, then samples at \(T=0.6\) and top-\(p\) 0.95.”

Việc sử dụng ranking theo maximum probability trước khi sampling giúp tránh một confound quan trọng của low-confidence remasking, trong đó token hiếm sau khi được sampling lại có xác suất thấp được commit.

Đây là lựa chọn thực nghiệm có cơ sở từ [Jeon et al., 2026](https://arxiv.org/abs/2609.34509). Nhờ vậy, timing intervention có giá trị hơn một thí nghiệm chỉ thay đổi default LLaDA sampler.

## S4. Ablation của verification thực sự cô lập được một thành phần quan trọng

**Location:** `sections/experiments.tex:63`, `tables/factors.tex:11–17,21`.

> “To isolate the score in Eq. (3), we hold the canvas, order and candidates fixed.”

Với cùng candidates, canvas và order, thay \(\beta=0\) bằng \(\beta=2.5\) tạo ra:

| Model | \(\Delta\)Acc | \(\Delta\)#Ans |
|---|---:|---:|
| LLaDA | +14.82 | −0.54 |
| Dream | +18.29 | −0.46 |

Đây là một clean intervention thuyết phục. Bài cũng báo cáo tác dụng bất lợi của verification đối với coverage, giúp người đọc hiểu trade-off thực.

## S5. Mức độ trung thực về các kết quả bất lợi cao hơn mặt bằng chung

Các ví dụ đáng ghi nhận:

- `sections/experiments.tex:35–37`: thừa nhận matched coverage của EGI và OpenFirst khá gần.
- `sections/experiments.tex:40`: báo cáo EGI vượt OpenFirst trên lower-overlap LLaDA.
- `sections/experiments.tex:52`: thừa nhận cả bốn CI đều chứa zero.
- `sections/experiments.tex:77`: báo cáo giảm compliance.
- `sections/experiments.tex:80`: thừa nhận cả bảy published baselines đều nhanh hơn trên closed benchmark.
- `sections/appendix.tex:125`: phân biệt predictions được ghi trước và predictions tính hồi cứu.
- `sections/details.tex:23`: công khai việc đã sử dụng evaluation prompts với các decoder trước đó.

Những disclosure này có giá trị cao. Reviewer nên đánh giá tích cực tính minh bạch, đồng thời vẫn yêu cầu giải quyết các hạn chế khoa học mà chúng chỉ ra.

## S6. Statistical protocol có nhiều thành phần đúng

**Location:** `sections/appendix.tex:59,67,69,74,77`.

Bài thực hiện:

- Paired question bootstrap.
- Trung bình seeds trong từng question trước khi bootstrap.
- 20.000 resamples.
- Holm correction cho một số họ kiểm định.
- Sensitivity analysis với identical seeds.
- Rotating held-out seed khi đo previously unseen answers.
- Bootstrap trực tiếp tỷ lệ recovery.

Đặc biệt:

> “Seed pairs are never treated as independent observations in the bootstrap.”

Đây là lựa chọn đúng, tránh pseudoreplication do \(5\times5\) seed pairs.

## S7. Có kiểm tra Base models, autoregressive comparators và các boundary conditions

**Location:** Tables 5, 9, 12, 15, 16.

Bài không chỉ báo cáo hai Instruct checkpoints. Các kết quả Base cho thấy vấn đề diversity tồn tại cả khi không sử dụng cùng instruction-tuning behavior.

Table 12 còn chỉ ra rằng Llama-3.1-8B-Instruct tại \(T=1\) có thể vượt LLaDA + OpenFirst về matched coverage. Đây là thông tin hữu ích để định vị giới hạn của phương pháp.

---

# 3. Điểm yếu chí mạng — Fatal / Reject-Blocking Major Flaws

Tôi sử dụng nhãn **Fatal** cho những vấn đề có thể khiến reviewer từ chối phiên bản hiện tại. Một số có thể giải quyết bằng thu hẹp claim và thay đổi định vị contribution, không nhất thiết đòi hỏi thiết kế lại toàn bộ paper.

## F1. Branch-point benchmark bị confound gần như hoàn toàn với explicit prefix constraints

**Location:** `sections/abstract.tex:1`, `sections/findings.tex:18–31`, `sections/appendix.tex:7,10,13`, `tables/items.tex:9–49`, `sections/limitations.tex:4`.

**Quote/Evidence**

> “We find that exploration helps most where correct answers first diverge.”

> “The other 20 often specify a prefix.”

> “Since most late branches occur in prompts that specify an opening, the contrasts also reflect how well the decoder respects that constraint.”

**Severity:** **Critical — Construct validity / causal interpretation.**

### Phát hiện độc lập

Tôi phân loại trực tiếp các câu ở Table 17 theo việc prompt có yêu cầu sẵn phần mở đầu hay không.

| Nhóm | LLaDA | Dream |
|---|---:|---:|
| Branch at token 1 | 20 | 20 |
| Branch tại token 2–4 | 19 | 18 |
| Trong nhóm 2–4, có explicit prefix constraint | **18/19** | **18/18** |
| Trong nhóm 2–4, không có explicit prefix constraint | **1/19** | **0/18** |

Câu duy nhất không đặt trước prefix và vẫn được phân tích như một late branch là:

> “Name a famous historical peace treaty.”

`tables/items.tex:33`

Câu này có \(b=4\) với LLaDA nhưng \(b=5\) với Dream, nên bị loại khỏi contrast chính của Dream.

Các câu late-branch còn lại chủ yếu có dạng:

- “starts with the word New”
- “starts with the word Santa”
- “starts with the words Gulf of”
- “starts with the words University of”

### Why A* reviewers reject

Nếu người dùng đã yêu cầu đáp án bắt đầu bằng `New`, tăng temperature tại token `New` có thể khiến model vi phạm instruction. Tăng temperature tại token tiếp theo cho phép model thực hiện đúng yêu cầu mà vẫn khám phá các lựa chọn khác.

Một decoder chỉ cần biết vị trí đầu tiên không bị khóa bởi instruction cũng có thể tạo ra hiệu ứng tương tự.

Do đó, thí nghiệm hiện tại chưa tách được ba explanation:

1. Exploration có ích tại semantic branch point.
2. Exploration có ích tại vị trí đầu tiên không bị ràng buộc.
3. Exploration có ích tại vị trí có conditional entropy cao sau một deterministic prefix.

Kết quả accuracy trong `tables/position.tex:11–12,22–23` củng cố concern này.

| Late-branch group | Prefix \(T=0.6\) | Broad token 1 | Chênh lệch |
|---|---:|---:|---:|
| LLaDA | 93.8% | 69.1% | −24.7 pp |
| Dream | 96.9% | 66.3% | −30.6 pp |

Matched-hit analysis giúp loại bớt ảnh hưởng của số draft sai. Tuy nhiên, nó không loại bỏ sự khác biệt về **cấu trúc không gian đáp án hợp lệ** và tác động của việc sampling tại một vị trí mà mọi đáp án đúng đều phải giống nhau.

Tôi còn tính được median số accepted groups từ Table 17:

| Nhóm | Median \(G\), LLaDA | Median \(G\), Dream |
|---|---:|---:|
| \(b=1\) | 14.5 | 14.5 |
| \(2\le b\le4\) | 7 | 7 |

Hai nhóm khác nhau cả về domain, prompt structure và answer-set size.

### Concrete Fix

**Thí nghiệm có giá trị cao nhất cho toàn bài** là thiết kế một diagnostic set gần factorial.

| | Explicit prefix | Naturally shared prefix hoặc unrestricted |
|---|---|---|
| \(b=1\) | North/South, lựa chọn nhiều opening hợp lệ | Câu hỏi thông thường |
| \(b>1\) | New, Santa, Gulf of | Các câu có natural common prefixes, không yêu cầu từ đầu |

Tôi đề nghị tối thiểu 25–40 câu mỗi cell, cân bằng tương đối \(G\), độ dài và domain. Đây là mục tiêu thiết kế thực nghiệm, không phải một ngưỡng thống kê bắt buộc.

Bổ sung các controls:

- **Forced-prefix baseline:** khóa hoàn toàn prefix đã được yêu cầu rồi mới sampling.
- **First-free-position baseline:** chọn token đầu tiên không bị instruction ràng buộc.
- **Entropy baseline:** chọn vị trí có predictive entropy lớn nhất trong prefix.
- **Counterfactual prompting:** giữ cùng tập đáp án, thay đổi cách diễn đạt để thêm hoặc bỏ explicit prefix.
- **Alias perturbation:** thay first-listed spelling bằng các alias khác.

Nếu không thể bổ sung dữ liệu, phải thu hẹp abstract thành một kết luận về **short constrained-answer tasks**, trong đó nhiều câu hỏi quy định sẵn prefix.

**Đây là reject blocker số một của tôi.**

---

## F2. Evaluation set đã tham gia vào quá trình phát triển nghiên cứu và answer overlap quá lớn để coi kết quả là một phép thử độc lập hoàn toàn

**Location:** `sections/details.tex:18–26`, `sections/appendix.tex:102–107`, `tables/overlap.tex:10–17`, `sections/experiments.tex:40`.

**Quote/Evidence**

> “We had evaluated baselines and earlier decoders on the CoverageQA and Infinity-Chat evaluation prompts.”

> “We selected the parameters of OpenFirst on development data and fixed them before evaluating OpenFirst on either set.”

> “only six share no aliases at all with the development sets.”

**Severity:** **Critical — Adaptive evaluation / external validity.**

### Phân biệt hai loại rủi ro

Tôi không tìm thấy bằng chứng đủ để cáo buộc tác giả trực tiếp hyperparameter-tune OpenFirst trên test labels.

Tuy nhiên, hai vấn đề khác vẫn tồn tại.

#### A. Adaptive reuse of benchmark

Tác giả đã nhìn thấy kết quả các baseline và earlier decoders trên chính evaluation prompts. Những kết quả đó có thể ảnh hưởng tới:

- Việc chọn first-token intervention.
- Lựa chọn verifier prompts.
- Thiết kế continuation sampler.
- Định nghĩa success criteria.
- Việc lựa chọn các subgroup analysis.
- Việc nhấn mạnh metric hoặc comparator nào.

Freeze \(\beta,T\) trước final evaluation giúp giảm nguy cơ trực tiếp, nhưng chưa khôi phục tính độc lập hoàn toàn của tập test.

#### B. Answer vocabulary overlap

Theo `sections/appendix.tex:104`:

\[
46+3-2=47
\]

evaluation questions có overlap cao với development data.

\[
47/95=49.47\%.
\]

Chỉ:

\[
6/95=6.32\%
\]

không có bất kỳ answer alias chung nào với development sets.

Table 15 cho thấy hiệu ứng thay đổi rất mạnh theo subgroup.

| Model | Matched gain, lower overlap | Matched gain, higher overlap | Tỷ lệ cao/thấp |
|---|---:|---:|---:|
| LLaDA | 0.11 | 1.09 | 9.91× |
| Dream | 0.26 | 1.32 | 5.08× |

Từ số liệu đã làm tròn, tỷ trọng đóng góp của nhóm higher-overlap vào tổng matched improvement là:

\[
\frac{47(1.09)}{47(1.09)+48(0.11)}
\approx90.7\%,
\]

\[
\frac{47(1.32)}{47(1.32)+48(0.26)}
\approx83.3\%.
\]

Đây là một kết quả đặc biệt quan trọng.

### Why A* reviewers reject

Một reviewer có thể kết luận rằng phần lớn improvement đến từ một dạng câu hỏi mà hệ thống đã được phát triển trên các domain và answer sets tương tự.

Bản thảo đã thừa nhận một confound quan trọng khác tại `sections/appendix.tex:107`.

> “The higher-overlap group has a median of 26 accepted answers and includes 40 country questions.”

Điều này có nghĩa là dữ liệu hiện tại cũng không chứng minh được overlap là nguyên nhân tạo gain.

**Cả hai explanation đều chưa được phân biệt:** method generalizes tốt hơn trên câu có nhiều đáp án, hoặc method hưởng lợi từ việc phát triển trên answer distributions quen thuộc.

### Concrete Fix

1. Tạo một **fresh evaluation set** sau khi khóa toàn bộ decoder, judge prompts và scoring rules.
2. Tách development/test theo domain, answer-group connected components hoặc entity vocabulary.
3. Công bố đầy đủ split IDs và normalization pipeline.
4. Báo cáo regression hoặc stratified analysis:

\[
\Delta D_i=
\alpha+
\gamma_1\operatorname{Overlap}_i+
\gamma_2\log G_i+
\gamma_3\operatorname{Domain}_i+
\gamma_4\operatorname{Length}_i+
\epsilon_i.
\]

5. Dùng clustered bootstrap theo domain hoặc answer-set cluster khi số cluster đủ lớn.
6. Phân biệt rõ `previously observed evaluation set` với `fresh held-out set` trong abstract và experiment section.

Nếu chỉ bổ sung một benchmark mới, tôi ưu tiên benchmark này hơn việc tăng số seed trên 95 câu cũ.

---

## F3. Candidate-list shortcut gần như tái tạo toàn bộ kết quả chính, khiến giá trị của full OpenFirst decoder chưa được xác lập

**Location:** `sections/method.tex:45–57`, `sections/experiments.tex:45–47`, `tables/steps.tex:13,19,22`, `sections/appendix.tex:94`.

**Quote/Evidence**

> “The list alone predicts mean accuracy within 0.3 points and coverage within 0.03 answers.”

> “The shortcut always returns a listed candidate and thus omits the separate immediate-stop draw.”

> “We have no end-to-end timing for this variant.”

**Severity:** **Critical — Method significance / missing dominant baseline.**

### Bằng chứng

| Model | Decoder | Acc | #Ans |
|---|---|---:|---:|
| LLaDA | OpenFirst | 63.50 | 1.87 |
| LLaDA | List only (expected) | **63.80** | **1.89** |
| Dream | OpenFirst | 67.84 | **2.27** |
| Dream | List only (expected) | **67.98** | 2.25 |

Các CI đã được cung cấp trong Appendix C:

- LLaDA, full minus list: \(-0.30[-1.58,0.89]\) Acc, \(-0.02[-0.08,0.03]\) answers.
- Dream: \(-0.14[-1.72,1.75]\) Acc, \(+0.02[-0.05,0.09]\) answers.

Đây là một phát hiện rất mạnh, nhưng nó tạo ra câu hỏi khó cho chính method.

Nếu gần như toàn bộ quality và coverage có thể thu được từ việc:

1. Enumerate first-token candidates.
2. Greedily complete.
3. Verify.
4. Sample directly from the completed list.

thì tại sao cần tiếp tục chạy full diffusion decoding cho tám drafts trên CoverageQA?

### Phân tích chi phí

Theo `sections/method.tex:57`, trong trường hợp list có 16 candidates:

\[
R=1+32+32+2=67.
\]

Full decoder dùng:

\[
67+8\left\lfloor\frac{256-67}{8}\right\rfloor
=67+184=251.
\]

Nếu shortcut thực sự có thể dừng ngay sau khi xây dựng và score candidate list, phần sequence evaluations có thể giảm lý thuyết:

\[
1-\frac{67}{251}=73.31\%.
\]

Đây chưa phải đo lường latency thực tế, nhưng là động lực đủ mạnh để bắt buộc chạy baseline đó.

### Why A* reviewers reject

Hiện tại, paper cho thấy một **generate–verify–resample mechanism** rất hiệu quả trên short answer tasks.

Paper chưa chứng minh rằng stochastic continuation sau quá trình này tạo ra một lợi ích đáng kể trên benchmark chính.

Nghiêm trọng hơn, nếu một phương pháp đơn giản hơn, rẻ hơn và có cùng performance xuất hiện ngay trong Appendix mà chưa được benchmark end-to-end, reviewer có thể xem method contribution là chưa hoàn chỉnh.

### Concrete Fix

Bổ sung bốn baseline vào Table 2 và cost table.

| Baseline | Mục đích |
|---|---|
| `ListSample` | Sample trực tiếp greedy completions theo \(q\) |
| `ListSample + stop` | Giữ cùng immediate-stop behavior với full method |
| `ListArgmax` | Tách ảnh hưởng của sampling và verification |
| `ListSample-8` | Đo lợi ích của 16 candidates thay vì 8 |

Đo cho từng baseline:

- Actual sampled Acc, R@8, #Ans.
- Exact-match và human-validated correctness.
- Sequence evaluations, processed tokens, calls, latency.
- One-word, multiword, shared-prefix và long-form subsets.

Nếu shortcut thắng trên closed QA, hãy đưa nó thành một đóng góp riêng. Full OpenFirst có thể vẫn hữu ích cho các tác vụ cần continuation dài.

---

## F4. Novelty của cả first-token intervention lẫn verification bị đe dọa bởi các công trình rất gần

**Location:** `sections/introduction.tex:15`, `sections/related.tex:10–16`, `sections/method.tex:4–47`, `refs.bib:101–153,308–346`.

**Quote/Evidence**

> “Our main contribution is an analysis of answer collapse that separates where the decoder explores from when it commits to a token.”

> “Prism scores intermediate completions to guide diffusion search.”

> “OpenFirst scores completions to reweight openings before sampling.”

**Severity:** **High to Critical — Novelty / significance**, đặc biệt đối với NeurIPS và ICML.

### Những overlap cần giải quyết

| Thành phần | Prior work gần nhất |
|---|---|
| Delaying uncertain tokens làm giảm exploration | [Ni et al.](https://arxiv.org/abs/2601.15165) |
| Selection rule có thể loại bỏ rare sampled tokens | [Jeon et al.](https://arxiv.org/abs/2609.34509) |
| Exploration tại highest-entropy initial position | EGI, Jeon et al. |
| Quyết định một designated fork trước | [Che et al.](https://arxiv.org/abs/2610.24795) |
| Diversify first-token top-\(N\) candidates | [Kim & No, REFT](https://arxiv.org/abs/2605.28295) |
| Greedy intermediate completions và self-verification trong discrete diffusion | [Bai et al., Prism](https://arxiv.org/abs/2602.01842) |
| Tách token temperature và position randomness | [Olausson et al.](https://arxiv.org/abs/2604.09921) |
| Order-space exploration không thay đổi token temperature | [Hashemzadeh et al.](https://arxiv.org/abs/2612.30508) |

Đặc biệt, Prism đã sử dụng chính dLLM để đánh giá binary correctness của completed hypotheses bằng Yes/No prompts trong quá trình decoding. Che et al. đã đề xuất Fork-First Sampling trên LLaDA và Dream.

### Why A* reviewers reject

Đóng góp thuật toán hiện tại có thể bị reviewer diễn giải là sự kết hợp của:

- Top-\(N\) first-token exploration.
- Two-pass completion.
- Self-verification.
- Exponential reweighting.
- Prefix decoding.

Từng thành phần đều có prior art.

Điều thực sự khác biệt của bài có khả năng là **reference-defined answer divergence**, **correctness-conditioned repetition**, và **terminal-step intervention**.

Nhưng chính phần reference-defined divergence lại gặp F1. Điều này khiến novelty và experimental identification phụ thuộc lẫn nhau.

### Concrete Fix

Thêm một bảng Related Work với các cột:

| Method | Position selection | Commitment time intervention | Completion verification | Independent samples | Distinct correct answers | Matched hits |
|---|---|---|---|---|---|---|

Bổ sung ít nhất:

- REFT-style top-\(N\) independent opening sampling.
- Che-style fork-first control trên các diagnostic tasks phù hợp.
- Prism-style single-prompt verification.
- OSE hoặc một implementation order-randomization tương đương.
- `ListSample` từ F3.

Tôi sẽ ưu tiên định vị paper là một **controlled study về answer-level diversity trong mDLMs** với OpenFirst như practical consequence của analysis.

---

# 4. Điểm yếu nghiêm trọng cần sửa / bổ sung thực nghiệm

## W1. Timing intervention xác định được total effect nhưng chưa xác định cơ chế

**Location:** `sections/findings.tex:36–46`, `sections/appendix.tex:77–84`, `sections/limitations.tex:7`.

**Quote/Evidence**

> “The next pass can then adapt the continuation to the opening.”

> “Moving the choice also changes the context in which the model makes it.”

**Severity:** High — mechanistic interpretation.

**Why A* reviewers reject**

Khi ép first token tại step 31 thay vì 32, đồng thời thay đổi:

- Context có sẵn lúc tính first-token logits.
- Số token tương lai có thể condition trên opening.
- Tập token được commit cùng opening.
- Vị trí của các stop tokens.
- Khả năng position two nhận được một conditional update.

Ở Dream, bước cuối còn có ba positions thay vì hai. Đây là confound đáng kể.

Limitations đã thừa nhận combined effect. Tuy vậy, một bài nhấn mạnh “Tracing Answer Collapse” sẽ được kỳ vọng đi xa hơn mô tả total effect.

**Concrete Fix**

Thực hiện \(2\times2\) intervention:

| | Continuation không được cập nhật sau opening | Continuation được cập nhật sau opening |
|---|---|---|
| Opening distribution tại step 31 | A | B |
| Opening distribution tại step 32 | C | D |

Có thể lưu states và logits, sau đó replay một bước conditional update, đồng thời giữ fixed position set.

Thêm một control ép token ở vị trí hai hoặc một random non-branch position có entropy tương đương.

---

## W2. Generalization của timing effect sang Base models đang yếu

**Location:** `sections/abstract.tex:1`, `sections/appendix.tex:77`.

**Quote/Evidence**

> “On the Base models, the first token is filled at mean step 13.6 on Dream Base and 16.5 on LLaDA Base among questions with varying openings.”

**Severity:** High — generalizability.

**Why A* reviewers reject**

Câu chuyện timing được xây dựng xung quanh việc first token thường bị trì hoãn tới cuối cùng. Nhưng trên Base models, first token xuất hiện gần giữa quá trình.

Trong khi đó OpenFirst vẫn tăng coverage đáng kể:

- Dream Base: \(1.57\rightarrow2.37\).
- LLaDA Base: \(1.54\rightarrow2.69\).

Điều này cho thấy gain của OpenFirst có thể đến chủ yếu từ candidate support và verifier reweighting, kể cả khi hiện tượng terminal delay không phổ biến.

**Concrete Fix**

Chạy cùng forced-step sweep trên hai Base models. Báo cáo tương quan theo question giữa:

\[
\text{natural commitment time}
\]

và

\[
D_8(\text{OpenFirst})-D_8(\text{Det}).
\]

Thu hẹp timing claim tới hai Instruct checkpoints nếu không bổ sung được.

---

## W3. Baseline fairness bị ảnh hưởng bởi sự khác nhau đồng thời về truncation, blocking và implementation

**Location:** `sections/experiments.tex:9–11`, `sections/appendix.tex:42–44`, `tables/roles.tex:8–19`.

**Quote/Evidence**

> “Det, EGI and OpenFirst use top-\(p\) 0.95. The five released stochastic decoders omit truncation.”

> “The five block decoders use \(T=0.6\) without nucleus truncation.”

**Severity:** High — benchmark fairness.

**Why A* reviewers reject**

Cùng \(T=0.6\) không đồng nghĩa với cùng sampling distribution.

Ở đây các phương pháp khác nhau trên nhiều chiều:

- Top-\(p\) truncation.
- Block size.
- Token temperature.
- Position selection trước hoặc sau token draw.
- Variable canvas length.
- Adaptive step count.
- EOS handling.
- Implementation efficiency.

Tác giả có chạy TLC sensitivity tại `sections/appendix.tex:44`, nhưng trial đó thay đổi cả blocking lẫn truncation:

> “62.8% accuracy [...] compared with 64.9% [...] with 1.62 versus 1.43 distinct correct answers.”

Khoảng cách \(0.19\) #Ans này lớn hơn giả sử so với gap OpenFirst–EGI trên LLaDA là khoảng \(0.07\) #Ans.

**Concrete Fix**

Giữ hai track riêng:

1. Official implementation với recommended configuration.
2. Unified implementation với cùng tokenizer, temperature, top-\(p\), canvas, block và generation budget, trong phạm vi mỗi algorithm cho phép.

Với TLC/TCT/EGI, tối thiểu chạy factorial:

\[
p\in\{0.95,1.0\},\qquad
B_{\rm block}\in\{32,64\}.
\]

Đồng thời báo cáo cấu hình tương thích tốt nhất được chọn trên development data.

---

## W4. So sánh với EGI chưa chứng minh ưu thế về branch-aware diversity

**Location:** `sections/experiments.tex:35–37,66–68`, `sections/appendix.tex:26–30`, `tables/paired.tex:10,20`.

**Quote/Evidence**

> “At matched counts the coverage gaps are \(+0.02[-0.11,0.14]\) and \(+0.08[-0.03,0.19]\).”

**Severity:** High — method interpretation.

**Why A* reviewers reject**

So với EGI, lợi ích rõ nhất của OpenFirst là accuracy. Evidence về distinct correct answers sau khi match hits không đủ để khẳng định superiority.

Hơn nữa, `sections/appendix.tex:28` cho thấy khi cả hai sử dụng verification và confidence continuation:

- Checked entropy position so với checked first token cho LLaDA: \(+0.00[-0.11,0.11]\).
- Dream: \(-0.11[-0.24,0.02]\).

Điều này trực tiếp đặt câu hỏi về sự cần thiết của literal first position.

**Concrete Fix**

Thiết kế factorial đầy đủ:

| Position | No check | With check |
|---|---|---|
| First position | ✓ | ✓ |
| Highest entropy | ✓ | ✓ |
| Random eligible position | ✓ | ✓ |
| Reference branch point — oracle diagnostic | ✓ | ✓ |

Giữ nguyên candidate size, \(T,\beta\), continuation policy, step budget và fallback behavior.

Đánh giá interaction giữa position và verification.

---

## W5. Scoring rule có nguy cơ false positives và false negatives khác nhau giữa các decoder

**Location:** `sections/appendix.tex:39,137`, `tables/partner.tex:20`.

**Quote/Evidence**

> “For athletes we match the final word of the response to that of an alias.”

> “For other categories we accept an alias at word boundaries within a longer response.”

> “We therefore also score exact matches against the entire cleaned response.”

**Severity:** High — evaluation validity.

**Why A* reviewers reject**

Các trường hợp sai có thể bao gồm:

- Sai tên đầy đủ nhưng trùng surname.
- Một chuỗi chứa nhiều entities, trong đó có một alias đúng.
- Một câu phủ định chứa tên đúng.
- Một câu trả lời liệt kê nhiều lựa chọn dù prompt yêu cầu một đáp án.
- Hai accepted groups có aliases chồng lấn, dẫn tới phụ thuộc vào thứ tự search.

Bài đã bổ sung exact-match, đây là mitigation đáng kể. Tuy nhiên, exact-match không khắc phục được các đáp án đúng bị thiếu khỏi gold list, đặc biệt trong diagnostic set được xây dựng riêng.

**Concrete Fix**

Lấy mẫu stratified từ:

- Default accept / exact reject.
- Default reject nhưng model verifier accept.
- Các đáp án xuất hiện duy nhất ở một decoder.
- Các câu có nhiều alias hoặc ambiguous surname.

Dùng hai human annotators blind to method, báo inter-annotator agreement và adjudication.

Báo cáo lại method ranking theo human-validated labels trên subset đó.

---

## W6. Self-verifier có thể củng cố chính popularity bias mà phương pháp muốn giảm

**Location:** `sections/method.tex:18–30`, `sections/details.tex:11–15`, `sections/limitations.tex:10,14`, Figure 3.

**Quote/Evidence**

> “Verification shifts probability toward several American brands, though it also discounts Tesla, a valid answer.”

**Severity:** High — validity of verifier and fairness.

**Why A* reviewers reject**

Generator và verifier sử dụng cùng backbone. Những lỗi xuất phát từ shared knowledge gaps, frequency bias hoặc calibration có khả năng tương quan.

Figure 3 minh họa việc Tesla nhận \(s=-0.2\), trong khi Ford nhận \(s=+2.3\).

Chỉ xét thành phần verifier, odds bị thay đổi bởi:

\[
\exp\{2.5(2.3-(-0.2))\}
=e^{6.25}
\approx518.
\]

Một sai lệch verifier tương đối nhỏ trên log-odds scale có thể làm một valid answer gần như biến mất khỏi phân phối.

**Concrete Fix**

Báo cáo:

- Verification false-negative rate trên correct candidates.
- Invalid candidate false-positive rate.
- Calibration theo candidate rank.
- Recall của correct candidates thuộc bottom half trong \(z(v)\).
- Sensitivity với \(\beta\), clip threshold và alternative verifier.
- Comparison giữa self-verification và independent verification trên một subset.

Hai thí nghiệm đặc biệt đáng làm là ranking theo \(s\) khi đã match \(z\), và kiểm tra mức giảm coverage trên rare accepted answers.

---

## W7. Development selection quá rộng so với số câu độc lập

**Location:** `sections/details.tex:18–20`, `tables/grid.tex:11–36`.

**Quote/Evidence**

> “Among 122 configurations, 16 candidates and three prompt forms gave the highest expected accuracy at EGI's recall.”

> “1.5 points when selecting on one half and evaluating on the other (48 random splits).”

**Severity:** Medium–High — selection stability.

**Why A* reviewers reject**

Tác giả chọn trong 122 cấu hình với:

- 50 CoverageQA development questions cho LLaDA.
- 30 cho Dream ở một số comparison.
- 120 generated questions không có independent manual validation.

Random half-splits là một sensitivity check hữu ích. Tuy nhiên, nếu các câu chia sẻ nhiều answer entities, random splitting có thể giữ thông tin tương tự ở cả hai phía.

Cấu hình \(\beta=2.5\) chỉ vượt EGI trên written questions lần lượt \(0.2\) và \(0.4\) recall points.

Quyết định này có thể nhạy với sampling noise của EGI và chất lượng generated answer lists.

**Concrete Fix**

- Grouped cross-validation theo topic và answer-set overlap.
- Bootstrap selection frequency của \((T,\beta,M,J)\).
- Báo tỷ lệ mỗi cấu hình được chọn.
- Báo uncertainty của bốn constraints.
- Cung cấp danh sách toàn bộ 122 configurations, tiêu chí ranking và tie-breaking.

---

## W8. Open-ended gain có thể được giải thích chủ yếu bởi stop suppression và continuation policy

**Location:** `sections/experiments.tex:73–77`, `sections/appendix.tex:127`, `tables/open.tex:17–22`.

**Quote/Evidence**

> “Only six of 50 prompts on LLaDA and one on Dream trigger verification.”

> “Distances within usable pairs change little.”

**Severity:** High — generalization and attribution.

Tỷ lệ verification được kích hoạt:

\[
6/50=12\%,\qquad1/50=2\%.
\]

Trên Dream, chỉ một prompt được verification. Ngay cả khi verification cải thiện usable-pair percentage trên prompt đó từ 0% lên 100%, ảnh hưởng tối đa lên trung bình 50 prompts chỉ là 2 percentage points.

Trong khi đó usable-pair gain so với EGI là 7.6 points.

Vì vậy, phần lớn usable-pair improvement trên Dream nhất thiết liên quan tới các thành phần khác của decoder hoặc khác biệt giữa pipelines.

**Concrete Fix**

Bổ sung trên Infinity-Chat:

- Prefix continuation + standard opening.
- Standard opening + stop penalty.
- Broad opening + no verification.
- OpenFirst với verification forced on.
- OpenFirst với verification forced off.
- EGI + cùng continuation policy.

Báo cáo separately theo verification-eligible và verification-skipped prompts. Tránh dùng kết quả Infinity-Chat làm bằng chứng trực tiếp cho hiệu quả của completion verification.

---

## W9. Qualitative judge study còn quá ít dữ liệu độc lập

**Location:** `sections/experiments.tex:77`, `sections/appendix.tex:129`.

**Quote/Evidence**

> “Three model judges, blind to method, rated one draft per prompt and method on a five-point scale.”

> “We fixed the analysis after the ratings of Claude Opus 5.6 and before the two Gemini models rated the same 300 texts.”

**Severity:** Medium–High — quality evaluation.

**Why A* reviewers reject**

Ba judge cùng chấm một văn bản không tạo thành ba independent test items. Hai Gemini judges còn có khả năng chia sẻ training lineage và evaluation preferences.

Weighted kappa \(0.87–0.94\) cho thấy agreement cao, nhưng agreement không chứng minh correctness hoặc alignment với human preference.

Dream:

\[
+0.22[-0.11,0.56]
\]

không loại trừ việc OpenFirst kém hơn EGI.

Ngoài ra, phân tích được cố định sau khi đã xem judge đầu tiên nên experiment không hoàn toàn prospective.

**Concrete Fix**

Công bố full judging rubric, exact model identifiers, model snapshot, evaluation date, output parser, sampling seed và prompt order.

Tăng số draft được chấm trên mỗi prompt. Bổ sung human evaluation trên một subset và thực hiện bootstrap ở cấp prompt, có tính tới judge dependence.

---

## W10. SRD được mô tả là deterministic nhưng accuracy thay đổi giữa hai đợt evaluation

**Location:** `sections/experiments.tex:9`, `sections/appendix.tex:54,120`, `tables/main.tex:12`, `tables/criteria.tex:21`.

**Quote/Evidence**

> “SRD is deterministic.”

> “SRD had an Acc of 67.37 in a first run of the published decoders.”

Nhưng Table 1 cho Dream SRD:

> “65.26”

**Severity:** High — reproducibility / evaluation consistency.

### Kiểm tra số học

\[
67.37-65.26=2.11\text{ pp}.
\]

Với 95 câu hỏi:

\[
64/95=67.3684\%,
\]

\[
62/95=65.2632\%.
\]

Các kết quả tương ứng với chênh lệch hai câu đúng trên một deterministic run.

Sự khác biệt có thể đến từ numerical nondeterminism, kernel, hardware, changed prompts, code revision hoặc scoring revision. Bản thảo hiện tại chưa xác định nguyên nhân.

**Concrete Fix**

Báo cáo:

- Hai SRD evaluations dùng cùng hoặc khác commit.
- Hardware, precision và kernel.
- Prompt hashes.
- Question-level disagreements.
- Conventional deterministic re-run trên cùng environment.
- Assertion rằng repeated greedy runs tạo output giống nhau nếu đó là claim intended.

Nếu khác biệt do environment, cần gọi đây là `greedy decoding with observed run-to-run variation` và giải thích ảnh hưởng lên T1 criteria.

---

## W11. Full decoder chưa được mô tả đủ để triển khai độc lập một cách duy nhất

**Location:** `sections/algorithm.tex:7–22`, `sections/details.tex:39–46`, `sections/appendix.tex:42,54,56`.

**Quote/Evidence**

> “We reweight sets if necessary to meet this floor.”

> “fill \(2N\) positions in \(N\) steps with the chosen opening and a left-to-right prefix of up to 16 tokens”

**Severity:** High — reproducibility.

Câu mô tả trên không xác định duy nhất:

- Cách tính expected fraction of words after a position.
- Cách xử lý masks khi chưa có full text.
- Cách lấy mẫu subset \(S\).
- Cách impose marginal probability floor.
- Cách chuyển từ original canvas sang shorter canvas.
- Cách xử lý vị trí đầu tiên đã được commit trong schedule.
- Cách kết thúc khi draft có immediate stop.

Các chi tiết này đều có khả năng ảnh hưởng mạnh tới open-ended results.

**Concrete Fix**

Đưa pseudocode đầy đủ cho continuation selection, routing, masked-length computation và budget vào Appendix A. Cung cấp anonymous implementation hoặc minimal executable reference implementation cùng với evaluation artifacts.

---

## W12. Abstract chưa thể hiện đầy đủ những điều kiện giới hạn ý nghĩa của kết quả nổi bật nhất

**Location:** `sections/abstract.tex:1`, `sections/experiments.tex:35–40,73–80`.

**Quote/Evidence**

> “On both models, eight draws from OpenFirst cover more distinct correct answers per question on CoverageQA than forty under confidence-based decoding.”

**Severity:** Medium–High — significance framing.

Kết quả này đúng về số học. Tuy nhiên, abstract không cho biết:

- Comparator là một specific Det policy.
- EGI đạt coverage tương đương ở \(K=40\).
- Matched-hit superiority so với EGI chưa rõ.
- Verification chủ yếu hoạt động trên short answers.
- CoverageQA chỉ có 95 evaluation questions.

**Concrete Fix**

Một cách viết chặt hơn:

> On 95 short-answer CoverageQA questions, OpenFirst yields 1.87 and 2.27 distinct correct answers in eight draws, compared with 1.47 and 1.21 in forty draws from a fixed confidence-order decoder. Against entropy-guided initialization, its clearest gain is accuracy.

Cách viết này vẫn có sức nặng và làm rõ comparator thực tế.

---

# 5. Audit Claim–Evidence & Toán học / Thuật toán

## 5.1. Eq. (1) — Expected coverage

**Location:** `sections/coverage.tex:10–15`.

Nguyên văn:

\[
D_K=\sum_g[1-(1-a\pi_g)^K].
\]

### Kiểm tra

Đặt \(X_k\) là đáp án của draft thứ \(k\), \(g\) là một valid answer group.

Với:

\[
P(X_k=g)=a\pi_g,
\]

và các draft độc lập, cùng phân phối,

\[
P(g\text{ không xuất hiện})=(1-a\pi_g)^K.
\]

Định nghĩa indicator:

\[
I_g=\mathbf 1\{\exists k:X_k=g\}.
\]

Khi đó:

\[
\mathbb E\left[\sum_g I_g\right]
=
\sum_g\mathbb E[I_g]
=
\sum_g[1-(1-a\pi_g)^K].
\]

**Verdict: ✓ Đúng.**

Không cần giả định các indicator của các nhóm \(g\) độc lập với nhau.

### Các điều kiện cần nói rõ

1. Các groups phải mutually exclusive theo scoring rule.
2. \(a>0\) để định nghĩa \(\pi_g=P(g\mid\text{correct})\). Nếu \(a=0\), quy ước \(D_K=0\).
3. Các draft phải i.i.d. với phân phối cố định trong question.
4. Nếu shared candidate list có randomness, cần condition trên list đó.

Nếu \(L\) là một random candidate list:

\[
D_K=
\mathbb E_L\left[
\sum_g\left\{1-(1-p_g(L))^K\right\}
\right].
\]

Thay \(p_g(L)\) bằng unconditional marginal có thể làm sai expected coverage vì hàm saturation là concave.

OpenFirst sử dụng greedy list nên conditional independence là một giả định khá hợp lý nếu việc xây dựng list thực sự deterministic.

### Cơ hội cải thiện theoretical framing

Khai triển cho \(K=2\):

\[
D_2
=
2a-a^2\sum_g\pi_g^2.
\]

Vì vậy:

\[
2D_1-D_2=a^2\sum_g\pi_g^2.
\]

Đây là decomposition trực tiếp giữa correctness và concentration, sẽ giúp Section 3 có chiều sâu hơn.

Đồng thời:

\[
D_{K+1}-D_K
=
\sum_gp_g(1-p_g)^K.
\]

Công thức này kết nối tự nhiên với nhận xét về 32→40 draws tại `sections/findings.tex:11`.

Tôi khuyên bổ sung hai phương trình này và giảm một phần prose lặp lại.

---

## 5.2. `Acc`, `#Ans`, `R@8` và `CovQA`

**Location:** `sections/coverage.tex:19`, `tables/main.tex:22`, `tables/grid.tex:36`.

### Định nghĩa nên được viết minh bạch hơn

Với question \(i\), seed \(s\), \(K=8\) và \(G_i\) accepted groups:

\[
A_{is}=\frac1K\sum_{k=1}^{K}
\mathbf 1\{X_{isk}\text{ correct}\},
\]

\[
D_{is}
=
\sum_{g=1}^{G_i}
\mathbf 1\{n_{isg}>0\},
\]

\[
R_{is}=\frac{D_{is}}{G_i}.
\]

Khi đó:

\[
\operatorname{Acc}
=
\frac{100}{N}\sum_i\frac1S\sum_sA_{is},
\]

\[
\#\mathrm{Ans}
=
\frac1N\sum_i\frac1S\sum_sD_{is},
\]

\[
R@8
=
\frac{100}{N}\sum_i\frac1S\sum_s
\frac{D_{is}}{G_i}.
\]

`CovQA` trong Table 4 là viết tắt của CoverageQA, không phải một metric khác.

### Concern về metric weighting

\(\#\mathrm{Ans}\) và \(R@8\) có implicit weighting khác nhau.

Ví dụ, tìm thêm một valid answer:

- Với \(G_i=2\), tăng 50 recall points.
- Với \(G_i=50\), tăng 2 recall points.

Vì vậy, không thể suy ra R@8 từ mean #Ans và median answer-set size.

Điều này đặc biệt quan trọng vì method selection sử dụng R@8, trong khi abstract và primary narrative nhấn mạnh #Ans.

**Fix:** Tuyên bố rõ primary estimand là gì trước khi trình bày kết quả. Báo cáo normalized coverage ceiling:

\[
D^{\rm norm}_{is}
=
\frac{D_{is}}{\min(K,G_i)}
\]

như sensitivity metric.

---

## 5.3. Branch point definition

**Location:** `sections/findings.tex:20`, `sections/appendix.tex:7`.

> “We take the modal position over unordered pairs, breaking ties in favor of the earlier position.”

Định nghĩa có thể formalize:

\[
b_i=
\operatorname*{arg\,max}_{j}
\sum_{g<h}
\mathbf1\{\operatorname{LCP}(y_g,y_h)+1=j\}.
\]

**Verdict: ✓ Hợp lệ như một descriptive statistic.**

### Vấn đề 1 — Modal divergence chưa chắc là vị trí quan trọng nhất cho model

Giả sử có 20 valid answers. Mười tám đáp án rất hiếm khác nhau ngay token một, trong khi hai đáp án model thực sự tạo ra chia sẻ prefix dài.

Reference modal branch có thể bằng 1 dù model-specific branch chủ yếu muộn hơn.

Đề nghị bổ sung:

\[
b_i^{\rm weighted}
=
\arg\max_j
\sum_{g<h}
\tilde\pi_g\tilde\pi_h
\mathbf1\{b_{gh}=j\}.
\]

Đây chỉ nên dùng như secondary diagnostic, vì sử dụng observed answers có thể gây selection bias.

### Vấn đề 2 — First-listed spelling là một arbitrary representation

`sections/appendix.tex:7`:

> “We use the first spelling in each answer group and tokenize it without special tokens.”

Điều này có thể bị ảnh hưởng bởi:

- Việc sử dụng abbreviation.
- Presence of articles.
- Capitalization.
- Leading spaces.
- Chat-template preceding characters.
- Tokenization của string đứng độc lập so với trong continuation.

Đặc biệt, `sections/appendix.tex:84` đã sử dụng case và leading-space variants cho một analysis khác. Paper cần giải thích tại sao branch definition không áp dụng cùng robustness treatment.

**Fix:** Bootstrap hoặc enumerate alias variants, báo tỷ lệ branch position ổn định và sensitivity của C2–C3.

---

## 5.4. Eq. (2) — Verification score

**Location:** `sections/method.tex:24–29`, `sections/details.tex:15`.

\[
s(v)=
\frac13
\sum_{j=1}^3
\operatorname{clip}(\ell_j(v),-6.9,6.9),
\]

\[
\ell_j(v)=\log P_j(\mathrm{Yes})-\log P_j(\mathrm{No}).
\]

**Verdict: ✓ Đúng về mặt đại số.**

Nhưng ba clarification cần thiết:

### A. Log odds của restricted verbalizer

Vì model có thể phân phối probability cho các token khác Yes và No, score này là:

\[
\log\frac{P(Y)}{P(N)}.
\]

Diễn giải như posterior correctness log-odds chỉ hợp lý nếu điều kiện hóa trên hai verbalizer sets.

Câu:

> “approximately the log odds at probability 0.999”

tại `sections/details.tex:15` đúng theo binary normalization:

\[
\log\frac{0.999}{0.001}
=
6.90675.
\]

### B. Multi-token verbalizers

Bài cần cung cấp token IDs thực tế cho cả hai tokenizers và giải thích trường hợp spelling không encode thành một token.

### C. Clipping và averaging không giao hoán

Theo `sections/details.tex:15`, list prompt được score forward và reverse, sau đó average log odds trước clipping. Điều này hợp lý nhưng phải xuất hiện trực tiếp trong Algorithm 1 để tránh implementation sử dụng:

\[
\frac12[\operatorname{clip}(\ell_f)+
\operatorname{clip}(\ell_r)]
\]

thay vì:

\[
\operatorname{clip}\left(
\frac{\ell_f+\ell_r}{2}
\right).
\]

Hai biểu thức có thể khác đáng kể.

---

## 5.5. Eq. (3) — Opening distribution và immediate-stop probability

**Location:** `sections/method.tex:35–42`, `sections/algorithm.tex:20–21`, `sections/details.tex:46`.

\[
q(v)=
\operatorname{softmax}_{v\in V}
\left(z(v)/T+\beta s(v)\right).
\]

**Verdict: ✓ Đúng như conditional distribution trên retained candidates.**

Tuy nhiên, \(q(v)\) không phải toàn bộ first-token law của actual decoder.

Gọi \(\rho\) là xác suất immediate stop của reference sampler. Với \(|V|\ge2\):

\[
P_{\mathrm{OF}}(v)
=
(1-\rho)q(v),\qquad v\in V.
\]

Với stop token \(e\):

\[
P_{\mathrm{OF}}(e)
=
p_{\rm ref}(e).
\]

Với \(|V|<2\), toàn bộ distribution trở lại \(p_{\rm ref}\).

Từ `sections/details.tex:46`:

\[
\rho_{\rm empirical}=\frac{39}{7600}
=0.0051316.
\]

Tức khoảng 0.513% số draft.

### Hệ quả

Giả sử greedy completion của token \(v\) dẫn tới group \(g(v)\), actual approximation thích hợp hơn là:

\[
\hat p_g
=
(1-\rho)
\sum_{v:g(v)=g}q(v).
\]

Điều này chỉ đúng khi continuation deterministic và \(|V|\ge2\).

Mô hình tổng quát:

\[
p_g
=
(1-\rho)\sum_vq(v)
P(G=g\mid v,\text{continuation}).
\]

Bản thảo đã thừa nhận omission của immediate stops tại `sections/appendix.tex:94`. Do đó đây là **model approximation đã được disclosure**, không phải lỗi xác suất nghiêm trọng chưa được nhận diện.

**Fix:** Đưa đầy đủ conditional law vào Appendix A và báo riêng error do stop omission, fallback, routing và continuation.

---

## 5.6. Eq. (4) — KL-regularized objective

**Location:** `sections/details.tex:32–37`.

\[
J(r)
=
\beta\mathbb E_r[s]
-
\mathrm{KL}(r\|p_T).
\]

Với:

\[
q(v)=
\frac{p_T(v)e^{\beta s(v)}}{Z_T},
\qquad
Z_T=\sum_vp_T(v)e^{\beta s(v)}.
\]

Ta có:

\[
\begin{aligned}
\mathrm{KL}(r\|q)
&=
\sum_vr(v)
\log\frac{r(v)}{p_T(v)}
-\beta\sum_vr(v)s(v)
+\log Z_T\\
&=
\mathrm{KL}(r\|p_T)
-\beta\mathbb E_r[s]
+\log Z_T.
\end{aligned}
\]

Suy ra:

\[
J(r)=\log Z_T-\mathrm{KL}(r\|q).
\]

**Verdict: ✓ Proof đúng.**

### Nhưng đây chưa phải coverage optimization theorem

Objective tối ưu expected verifier score có KL regularization. Trong đó không xuất hiện \(K\), answer groups hay distinct-answer reward.

Nếu:

\[
p_g=\sum_vq(v)c_g(v),
\]

thì:

\[
\frac{\partial D_K}{\partial\beta}
=
K\sum_g
(1-p_g)^{K-1}
\frac{\partial p_g}{\partial\beta},
\]

và với \(c_g(v)\) cố định:

\[
\frac{\partial p_g}{\partial\beta}
=
\operatorname{Cov}_q(s,c_g).
\]

Do đó:

\[
\boxed{
\frac{\partial D_K}{\partial\beta}
=
K\sum_g(1-p_g)^{K-1}
\operatorname{Cov}_q(s,c_g)
}
\]

trong trường hợp conditional list model.

Công thức cho thấy tăng \(\beta\) có thể tăng accuracy trong khi giảm coverage, vì reward cho một group đã được bao phủ có marginal return thấp.

Đây là một bổ sung lý thuyết hữu ích, kết nối Eq. (1), Eq. (3), Table 4 và Table 6.

---

## 5.7. Derivative of accuracy

**Location:** `sections/details.tex:37`, `sections/method.tex:45`.

> “the derivative of \(\sum_vq(v)c(v)\) is \(\mathrm{Cov}_q(s,c)\) for fixed \(c\).”

Từ:

\[
\frac{\partial q(v)}{\partial\beta}
=
q(v)(s(v)-\mathbb E_q[s]),
\]

suy ra:

\[
\frac{\partial}{\partial\beta}
\sum_vq(v)c(v)
=
\operatorname{Cov}_q(s,c).
\]

**Verdict: ✓ Đúng.**

Với unconditional decoder và fixed immediate-stop probability, derivative có thêm hệ số \(1-\rho\).

Điểm cần giữ trong prose là từ **locally**. Positive pairwise ranking accuracy không bảo đảm covariance luôn dương tại mọi \(\beta\). Ranking tốt trung bình cũng không bảo đảm upper tail calibration.

---

## 5.8. Eq. (5) — Continuation order

**Location:** `sections/details.tex:39–44`.

\[
u_i=c_i/0.15-18r_i,
\]

và:

\[
P(S)
\propto
\exp\left(\sum_{i\in S}u_i\right),
\qquad |S|=k.
\]

Thêm \(\pm32\) để ưu tiên prefix.

**Verdict: △ Định nghĩa có cơ sở, implementation chưa được xác định đầy đủ.**

Nếu \(c_i,r_i\in[0,1]\):

\[
-18\le u_i\le6.667.
\]

Khi cộng 32 cho leftmost prefix:

\[
u^{\rm preferred}_{\min}=14.
\]

So với external position có \(u_{\max}=6.667\), khoảng cách tối thiểu:

\[
14-6.667=7.333.
\]

Với một competitor, khối lượng tương đối tối đa:

\[
e^{-7.333}\approx0.000653.
\]

Đây là một ưu tiên rất mạnh. Tuy vậy, với nhiều positions cùng cạnh tranh, xác suất bỏ qua preferred position vẫn dương.

Do đó câu tại `sections/method.tex:52`:

> “we extend the prefix one token per step”

mang nghĩa mạnh hơn stochastic rule trong Appendix.

**Fix:** Nếu implementation thực sự force prefix, hãy mô tả hard constraint. Nếu chỉ dùng sufficiently large logit bonus, hãy gọi là soft priority và báo empirical violation rate.

### Computational complexity

Distribution trên subsets có thể được lấy mẫu chính xác bằng elementary symmetric polynomials với dynamic programming \(O(Lk)\), hoặc enumeration cho \(k\) rất nhỏ.

Sequential softmax sampling without replacement tạo Plackett–Luce subset law, thường khác distribution:

\[
P(S)\propto\prod_{i\in S}e^{u_i}.
\]

Bài cần nêu algorithm thực sự đã dùng.

---

## 5.9. Eq. (6) — SVP

**Location:** `sections/details.tex:48–53`, `tables/open.tex:22`.

\[
\mathrm{SVP}
=
\frac1{28}
\sum_{i<j}
w_iw_j(1-e_i^\top e_j).
\]

Với tám drafts:

\[
\binom82=28.
\]

**Verdict: ✓ Công thức đúng.**

Nếu batch có \(m\) drafts usable, đặt:

\[
U=\frac{\binom m2}{28},
\]

và \(d\) là mean cosine distance trong các usable pairs, thì:

\[
\mathrm{SVP}=Ud
\]

cho từng batch có usable pairs.

Nhưng ở cấp dataset:

\[
\mathbb E[Ud]
\ne
\mathbb E[U]\mathbb E[d]
\]

nói chung.

Ví dụ Table 7:

- LLaDA OpenFirst: \(0.926\times0.181=0.1676\), report \(0.163\).
- LLaDA EGI: \(0.834\times0.184=0.1535\), report \(0.141\).

Đây **không phải lỗi số học**. Caption cho biết `Distance` loại batches không có usable pairs. Vì vậy, product of means còn chịu ảnh hưởng của conditioning.

### Concern về ý nghĩa

SVP là một composite metric của validity và semantic spread. Nó có thể tăng ngay cả khi intrinsic diversity của các usable answers giảm.

Bài đã trung thực về điều đó. Tôi đề nghị đổi tên mô tả trong prose thành `validity-weighted semantic diversity` để làm rõ bản chất.

---

## 5.10. Eq. (7) và mô tả số phương trình

Trong PDF active, phương trình `eq:equal` là công thức matching xuất hiện sau các phương trình trong Appendix A. Tôi sử dụng label source làm định danh ưu tiên dưới đây để tránh nhầm khi điều chỉnh số phương trình giữa các bản compile.

### `eq:equal` — Hypergeometric rarefaction

**Location:** `sections/appendix.tex:62–67`.

\[
U(m)=
\sum_g
\left[
1-\frac{\binom{n-n_g}{m}}{\binom nm}
\right].
\]

Lấy ngẫu nhiên \(m\) phần tử từ \(n\) correct drafts. Số mẫu không chứa group \(g\) là \(\binom{n-n_g}{m}\). Suy ra công thức đúng.

Ví dụ trong `sections/coverage.tex:17`:

\[
\binom53=10.
\]

**Verdict: ✓ Đúng.**

### Hạn chế của matched-hit estimand

Khi:

\[
m=\min(h_1,h_2),
\]

và \(m=0\) hoặc \(m=1\), hai decoder không thể tạo ra contrast dương về số distinct answers sau matching.

Đặc biệt:

\[
U(0)=0,\qquad U(1)=1.
\]

Những questions có ít successful draws đóng góp zero, nên metric có implicit emphasis lên những questions mà cả hai methods đều tìm được nhiều câu đúng.

Matched hits là một descriptive standardization hợp lý. Nó chưa phải một causal decomposition cộng tính chính xác giữa accuracy và repetition.

**Fix:** Báo histogram \(m=0,\ldots,8\), tỷ lệ \(m\ge2\), và thêm conditional analysis ở fixed \(m=2,3,4\), kèm sample size mỗi nhóm.

---

## 5.11. Variance explained by first token

**Location:** `sections/appendix.tex:21–23`.

> “One minus the ratio of the fixed-opening rate to the independent-opening rate estimates the fraction of within-question variance in correctness explained by the opening.”

Kiểm tra số học:

\[
1-\frac{3.5}{18.1}=80.66\%\approx81\%,
\]

\[
1-\frac{2.5}{15.1}=83.44\%\approx83\%.
\]

Với \(Y\in\{0,1\}\) là correctness và \(V\) là first token, nếu hai continuations conditional-independent given \(V\):

\[
P(Y_1\ne Y_2\mid V)
=
2\operatorname{Var}(Y\mid V).
\]

Với independent openings:

\[
P(Y_1\ne Y_2)=2\operatorname{Var}(Y).
\]

Từ law of total variance:

\[
1-\frac{\mathbb E[\operatorname{Var}(Y\mid V)]}
{\operatorname{Var}(Y)}
=
\frac{\operatorname{Var}(\mathbb E[Y\mid V])}
{\operatorname{Var}(Y)}.
\]

**Verdict: ✓ Có cơ sở toán học**, nhưng cần nêu explicit assumptions.

Lưu ý đây là ratio of aggregate within-question variances, không nhất thiết bằng trung bình tỷ lệ variance explained của từng question. Bài nên tránh khiến người đọc hiểu rằng 81–83% mọi sự khác biệt semantic đều được first token quyết định.

---

## 5.12. Algorithm 1 audit

**Location:** `sections/algorithm.tex:6–22`.

| Dòng source | Nội dung | Verdict | Vấn đề cần sửa |
|---|---|---|---|
| 6 | \(K=8,T=4,\beta=2.5,B=256/512\) | ✓ | Khớp main text |
| 7 | Logits trên empty canvas | △ | Ghi rõ 64 hay 128 trước khi budget routing |
| 8 | Top 512 và nucleus 0.95 | △ | Nêu nucleus trên full vocabulary hay renormalized top 512, tie handling |
| 9–10 | Hoàn thành tối đa 8 ứng viên | ✓ | Khớp Method |
| 11 | Stop trong 12 vị trí đầu | ✓ | Tương đương dưới 12 content tokens trước stop nếu đếm từ vị trí 1 |
| 12 | Giữ candidates đã xét, \(s=0\) | ✓ | Cần mô tả behavior khi candidate chưa hoàn thành |
| 14–15 | Hoàn thành toàn bộ và chấm ba prompts | △ | Thiếu dedup, forward/reverse averaging trong pseudocode |
| 18 | \(N=\lfloor(B-R)/K\rfloor\) | ✓ | Đúng về sequence budget |
| 20 | Reference draw | △ | Nêu rõ dùng cached \(z\), temperature, top-\(p\), và có tính thêm evaluation hay không |
| 21 | Redraw theo \(q\) | ✓ | Conditional law chính xác |
| 22 | Fill \(2N\) positions | △ | First token đã fixed và cách tính slot chưa rõ |
| 22 | Left-to-right prefix | △ | Cần thống nhất với soft preference \(\pm32\) |

### Budget cases

Giả sử không có deduplication và initial prediction tốn một sequence.

| Routing case | \(R\) | \(N\), \(B=256\) | \(2N\) | Tổng sequence evaluations |
|---|---:|---:|---:|---:|
| Fallback, <2 candidates | 1 | 31 | 62 | 249 |
| 8 completions, skip verification | 17 | 29 | 58 | 249 |
| 8 candidates, full verification | 35 | 27 | 54 | 251 |
| 16 candidates, full verification | 67 | 23 | 46 | 251 |

Với \(B=512,R=67\):

\[
N=55,\qquad 2N=110,\qquad R+8N=507.
\]

Các con số này phù hợp với reported average costs trong manuscript khi xét routing và deduplication.

Điều chưa rõ là lý do tại sao no-check variant để isolate \(\beta\) có cùng shortened canvas. Nếu actual ablation vẫn chạy verifier rồi nhân score với zero, cần nói rõ đó là một controlled scientific ablation, và báo thêm một efficient no-verification baseline sử dụng lại budget còn dư.

---

## 5.13. Claim–evidence verdict

| Claim | Verdict | Lý do |
|---|---|---|
| C1 — Answer collapse | **Supported** | Repeated drafts và low #Ans được đo trực tiếp trên các checkpoints |
| C2 — Exploration tốt nhất tại branch point | **Overclaimed** | Bằng chứng tốt trên diagnostic set nhưng confound explicit-prefix rất mạnh |
| C3 — Reversal sau matched hits | **Supported** | Matched interaction CI dương trên cả hai models, analysis exploratory |
| C4 — 87/88 immediate divergence | **Partially Supported** | Nhất quán với aggregate pair percentages, thiếu per-question CoverageQA branch data để tái tính |
| C5 — Drop mạnh nhất giữa step 31 và 32 | **Supported** | Đúng trên các forced steps đã đo |
| C6 — One step earlier phục hồi phần lớn coverage | **Supported** | 60.6% và 75.2% từ vector figure, uncertainty đáng kể |
| C7 — Completion judgment tốt hơn logits | **Partially Supported** | Pair-ranking tăng trên mixed lists, thiếu paired ranking contrast và calibration |
| C8 — Eight OpenFirst > forty Det | **Supported** | Hình và bảng xác nhận means, thiếu paired CI trực tiếp cho contrast này |
| C9 — Giảm repetition so với Det | **Supported** | Matched gains lớn, CI dương |
| C10 — Accuracy advantage so với EGI | **Supported** | Cả hai paired CI đều dương |
| C11 — List predicts mean outcomes | **Partially Supported** | Aggregate errors thấp, phần lớn configurations được phân tích hồi cứu |
| C12 — Shared openings cho near-equivalent coverage | **Partially Supported** | Means gần nhau, chưa có equivalence test |
| C13 — Verification đánh đổi coverage lấy accuracy | **Supported** | Clean \(\beta\)-ablation, CI rõ |
| C14 — Highest SVP | **Supported** | Đúng theo metric và protocol đã báo cáo |
| C15 — Verification nằm trong budget | **Supported** | Đúng theo sequence accounting, chưa tương đương FLOPs hoặc latency |

**Hai claim mở rộng mà dữ liệu hiện tại không đủ hỗ trợ:**

- First-token delay là nguyên nhân phổ quát của answer collapse trong mDLMs.
- OpenFirst có diversity–compute frontier tốt hơn mọi baseline mạnh.

Tác giả nên tránh hai cách diễn giải này trong abstract, rebuttal và presentation.

---

# 6. Audit Thực nghiệm, Baseline, Ablation & Độ chặt thống kê

## 6.1. Effective sample size

**Location:** `sections/coverage.tex:7`, `sections/appendix.tex:54,59`, Tables 1 và 5.

| Experiment | Questions/prompts | Seeds | Drafts mỗi method/model | Đơn vị inference hợp lý |
|---|---:|---:|---:|---:|
| CoverageQA Instruct | 95 | 5 | 3.800 | 95 questions |
| Dream Base | 95 | 5 | 3.800 | 95 questions |
| LLaDA Base | 95 | 2 | 1.520 | 95 questions |
| Diagnostic positions | 40 | 2 | 640 | 40 questions |
| Forced timing | 95 | 2 | 1.520 mỗi step | 95 questions |
| Infinity-Chat | 50 | 5 | 2.000 | 50 prompts |
| Fixed-opening regeneration | 50 | 1 original + regenerated | 400 corresponding pairs | 50 questions |
| Closed latency | 12 | Chưa nêu rõ số lần lặp | — | 12 requests |
| Open latency | 4 | Chưa nêu rõ số lần lặp | — | 4 requests |

Bài đã bootstrap đúng ở question level. Tuy nhiên, 95 questions chưa chắc tương ứng với 95 independent semantic units vì có 48 country questions và substantial answer overlap.

Đây là lý do cần clustered analysis bổ sung.

---

## 6.2. Kiểm định độc lập của hai prespecified contrasts

**Location:** `tables/items.tex:9–52`, `sections/findings.tex:25`, `sections/appendix.tex:13,59`.

Từ định nghĩa Table 17, mỗi giá trị \(\Delta_i\) có thể được khôi phục về lattice \(1/6\) do hai seeds và averaging ba alternative positions.

Tôi sử dụng các giá trị đó để tính:

1. Mean.
2. Positive/negative/tied questions.
3. Exact two-sided sign-flip distribution của mean.
4. Exact empirical question-bootstrap distribution bằng convolution.
5. Holm correction bổ sung trên bốn contrasts của hai models.

Đây là **independent sensitivity audit**. Holm family ở đây khác với family do paper định nghĩa cho R@8 và SVP.

| Model | Branch group | \(n\) | Mean tái tính | \(+/-/0\) | Exact sign-flip \(p\) | Holm \(p\) |
|---|---|---:|---:|---|---:|---:|
| LLaDA | \(b=1\) | 20 | 0.5250 | 14/2/4 | 0.002441 | 0.004883 |
| Dream | \(b=1\) | 20 | 0.4083 | 15/4/1 | 0.003006 | 0.004883 |
| LLaDA | \(b=2–4\) | 19 | 1.4474 | 16/0/3 | 0.0000305 | 0.0000916 |
| Dream | \(b=2–4\) | 18 | 1.5833 | 18/0/0 | 0.00000763 | 0.0000305 |

### CI tái tính từ Table 17

| Contrast | Paper 95% CI | Exact empirical-bootstrap CI xấp xỉ |
|---|---|---|
| LLaDA \(b=1\) | [0.25, 0.80] | [0.250, 0.808] |
| Dream \(b=1\) | [0.18, 0.64] | [0.183, 0.642] |
| LLaDA \(b=2–4\) | [0.95, 1.95] | [0.947, 1.974] |
| Dream \(b=2–4\) | [1.19, 1.97] | [1.194, 2.000] |

Sai khác nhỏ phù hợp với Monte Carlo bootstrap và tính rời rạc của statistic. Tôi không coi đây là lỗi.

### Leave-one-question-out sensitivity

| Contrast | Khoảng mean sau khi bỏ từng question |
|---|---:|
| LLaDA \(b=1\) | 0.456–0.596 |
| Dream \(b=1\) | 0.342–0.447 |
| LLaDA \(b=2–4\) | 1.333–1.528 |
| Dream \(b=2–4\) | 1.471–1.647 |

Không contrast nào đảo dấu khi bỏ một question.

**Kết luận quan trọng:** Reviewer không nên reject phần này chỉ với lý do “40 câu quá ít”. Tín hiệu aggregate đủ rõ trên chính bộ câu hỏi đó. Vấn đề cần giải quyết là tính đại diện và identification của diagnostic benchmark.

Exact sign-flip tests vẫn dựa trên symmetry/exchangeability của paired effects dưới null. Chúng không sửa được confound thiết kế.

---

## 6.3. Các branch ở token 3–4 có cỡ mẫu quá nhỏ để kết luận riêng

**Location:** Figure 2, `tables/items.tex:20–24,33`.

| Branch point | LLaDA | Dream |
|---|---:|---:|
| 1 | 20 | 20 |
| 2 | 14 | 13 |
| 3 | 2 | 3 |
| 4 | 3 | 2 |
| 5 | 1 | 2 |

Từ Table 17:

\[
20+14+2+3+1=40,
\]

\[
20+13+3+2+2=40.
\]

Các hàng \(b=3,4\) của heatmap cho effect rất đẹp nhưng chỉ dựa trên 2–3 questions.

Một reviewer sẽ đặc biệt cảnh giác nếu abstract được diễn giải thành một universal rule cho arbitrary branch positions.

**Fix:** Gộp \(b\ge3\) trong main figure hoặc hiển thị individual points với warning về sample size. Thêm ít nhất một extended-prefix evaluation nếu muốn giữ broad claim.

---

## 6.4. Accuracy non-inferiority

**Location:** `sections/experiments.tex:23`, `tables/paired.tex:17,27,37,47`, `tables/criteria.tex:15,21`.

Prespecified margin:

\[
\delta=-3\text{ pp}.
\]

| Model | \(\Delta\)Acc | 95% CI | Lower bound \(>-3\)? |
|---|---:|---:|---|
| LLaDA | +4.16 | [−2.32, 10.61] | Có |
| Dream | +16.61 | [10.16, 23.37] | Có |
| Dream Base | +0.03 | [−4.92, 5.32] | Không |
| LLaDA Base | +0.07 | [−4.74, 4.87] | Không |

**Verdict: ✓ Main text diễn giải đúng.**

Tuy nhiên, LLaDA Instruct vượt margin chỉ:

\[
-2.32-(-3)=0.68\text{ pp}.
\]

Kết quả có thể nhạy với bootstrap strategy hoặc clustering.

**Concrete Fix**

- Giải thích tại sao chọn 3 points, liên hệ với practical utility.
- Báo one-sided non-inferiority test hoặc nói rõ sử dụng lower end của two-sided 95% CI.
- Báo clustered sensitivity.
- Giữ cách diễn đạt `similar mean accuracy` cho Base models. Tránh ngụ ý equivalence hay preservation đã được chứng minh.

---

## 6.5. Nonsignificance không phải equivalence

**Location:** `sections/experiments.tex:52`, `sections/conclusion.tex:8`.

> “The gaps between OpenFirst and prefix sampling are −0.05 [−0.25, 0.15] and +0.03 [−0.20, 0.28] answers.”

Nếu practical equivalence margin được chọn là \(\pm0.1\) answer, cả hai intervals đều vượt xa khoảng đó.

Ngay với \(\pm0.2\), vẫn chưa đủ bằng chứng equivalence.

Tương tự, matched coverage so với EGI có CI chứa zero nhưng cho phép một vài khác biệt có ý nghĩa thực tế.

**Fix:** Chọn trước equivalence margin \(\epsilon\), thực hiện TOST hoặc báo confidence intervals với ngôn ngữ:

> The estimated mean differences were small, with intervals that also allow practically meaningful differences.

Đây là thay đổi nhỏ trong prose nhưng cải thiện đáng kể soundness.

---

## 6.6. Multiple comparisons

**Location:** `sections/appendix.tex:59`, `tables/paired.tex:51`.

> “For each model and metric (R@8 or SVP), we apply Holm's correction to ten prespecified two-sided paired sign-flip tests.”

Tác giả thực hiện correction cho:

\[
4\text{ models}\times2\text{ metrics}\times10
=80
\]

individual tests trong tám separate families.

Tách family theo model và metric có thể defensible nếu mục đích được xác định từ trước.

Tuy nhiên:

- Table 3 bold dựa trên unadjusted CI.
- Table 1 circle dựa trên CI chứa zero.
- Acc và matched #Ans không được mô tả như một phần của Holm family.
- Các contrast liên quan Figure 2, fixed-opening, subgroup, strict format, temperatures và verifier không nằm trong family này.

### Ví dụ quan trọng

LLaDA vs TLC:

- Table 3: R@8 \(+2.79[0.50,5.02]\).
- Appendix C: Holm-adjusted \(p=0.08\).

Tương tự với TCT và DAEDAL.

Một reader chỉ xem Table 3 có thể suy luận significant superiority, trong khi kết quả không vượt threshold 0.05 sau correction.

**Fix:** Thêm cột hoặc marker riêng cho Holm-adjusted rejection. Ghi rõ:

- Unadjusted bootstrap CI.
- Adjusted test conclusion.
- Confirmatory vs exploratory families.

Không cần ép tất cả exploratory analyses vào cùng một omnibus correction.

---

## 6.7. Seed variance và run-to-run variation

**Location:** `sections/appendix.tex:120`, `tables/criteria.tex:11–21`.

OpenFirst có reported seed ranges:

| Model | Acc range | Width | #Ans range | Width |
|---|---:|---:|---:|---:|
| LLaDA | 61.8–65.5 | 3.7 pp | 1.79–1.92 | 0.13 |
| Dream | 65.8–70.3 | 4.5 pp | 2.21–2.35 | 0.14 |

Gap raw #Ans của OpenFirst so với EGI ở LLaDA:

\[
1.87-1.80=0.07.
\]

Khoảng dao động across seeds của OpenFirst lớn hơn gap này.

Điều đó không chứng minh gap vô nghĩa, vì paired difference có thể có variance nhỏ hơn variance của từng method. Nó cho thấy nhu cầu báo cáo paired seed-level outcomes.

**Fix**

Cung cấp bảng nhỏ từng seed cho Det, EGI, TLC, OpenFirst và ListSample, gồm cả:

\[
\Delta_{s}=
\frac1N\sum_i(D_{is}^{\rm OF}-D_{is}^{\rm EGI}).
\]

Ưu tiên bổ sung seeds cho LLaDA–EGI và Base results trước khi tăng số seed cho mọi baseline.

---

## 6.8. Reliability của list-based prediction

**Location:** `sections/appendix.tex:90,94,125`, Figure 5.

Tôi đọc trực tiếp tọa độ 21 markers của từng panel từ `figures/fig_predicted.pdf`, quy đổi theo axes.

### Kết quả tái tính

| Nhóm | Acc MAE | #Ans MAE |
|---|---:|---:|
| Toàn bộ 21 settings | **1.181 pp** | **0.0545** |
| Sáu settings không check trên LLaDA/Dream được bản thảo xác nhận ghi trước | **2.124 pp** | **0.0799** |
| 15 settings còn lại | **0.804 pp** | **0.0443** |

Maximum absolute accuracy error:

\[
4.4666\text{ pp}\approx4.5.
\]

Các con số tổng thể khớp Figure 5 và `sections/appendix.tex:125`.

### Điểm đáng chú ý hơn con số trung bình

Cả sáu prospective no-check accuracy predictions đều thấp hơn measured accuracy trong figure.

Mẫu hình này đáng được kiểm tra thêm. Không thể kết luận post hoc analysis là nguyên nhân làm error thấp hơn, vì prospective và retrospective groups khác nhau về verifier và configurations.

### Vấn đề leakage trong cách đọc Figure 5

Candidate lists được xây dựng mà chưa cần actual stochastic drafts. Tuy nhiên, để tính expected correctness và expected coverage từ các candidate completions, tác giả vẫn cần **gold answer groups**.

Do đó đây là một **reference-dependent offline prediction**. Nó không phải reference-free online estimator cho deployment.

**Fix**

- Đổi x-axis thành `Gold-scored list estimate`.
- Phân biệt prospective và retrospective markers.
- Báo MAE theo model, check/no-check và dataset.
- Báo per-question prediction error, không chỉ error của aggregate means.
- Chạy một fully prospective replication trên fresh held-out data.

---

## 6.9. Compute và latency fairness

**Location:** `tables/cost.tex:12–24`, `sections/experiments.tex:80`.

Tôi tái tính latency ratio trên closed development requests.

| Baseline | OpenFirst / baseline — LLaDA | OpenFirst / baseline — Dream |
|---|---:|---:|
| Det | 1.17× | 1.03× |
| EGI | 1.78× | 1.67× |
| TLC | 2.28× | 2.35× |
| DAEDAL | 4.56× | 4.44× |
| TCT | 5.13× | 5.71× |
| TAPS | 2.16× | 2.11× |
| EOSER | 1.32× | 1.33× |
| SRD | 20.50× | 40.00× |

SRD deterministic nên latency comparison với tám independent stochastic drafts cần được giải thích riêng.

### Sequence evaluation không đồng nghĩa matched FLOPs

Một transformer forward pass với sequence length \(L\) có leading terms phụ thuộc vào:

\[
O(Ld^2+L^2d),
\]

cùng các chi phí embedding, output projection, padding, batching và kernel execution.

Verification prompts có thể dài hơn substantially so với các candidate completions. Hai list checks cũng có thể có \(L\) rất khác với một normal denoising sequence.

Vì vậy, so sánh 251 với 256 sequences chỉ là một proxy.

### Thí nghiệm còn thiếu

Budget-quality Pareto curves:

- #Ans vs wall-clock.
- R@8 vs processed tokens.
- Acc vs wall-clock.
- #Ans at equal hits vs accelerator-seconds.
- #Ans under a fixed four-second budget.
- p50, p90 latency và throughput trên nhiều batch sizes.

Cần tập trung vào EGI, TLC, TCT, DAEDAL, OpenFirst và `ListSample`.

Table 11 chỉ có 12 closed và 4 open development prompts. Đây là cỡ mẫu quá nhỏ cho strong runtime claims.

---

## 6.10. Longer-output generalization

**Location:** `sections/appendix.tex:96,127,133`, `sections/experiments.tex:73–77`.

### One-word vs longer closed answers

| Model | One-word gain | Longer-answer gain |
|---|---:|---:|
| LLaDA | +1.11 | +0.35 |
| Dream | +1.68 | +0.72 |
| Dream Base | +0.94 | +0.59 |

Gains giảm đáng kể khi đáp án dài hơn, đặc biệt trên LLaDA.

Ngoài ra, định nghĩa one-word tại `sections/appendix.tex:96` lấy median length của **model drafts dưới một decoder cụ thể**. Đây là model-dependent classification.

Nên bổ sung một split dựa trên reference answer lengths, vốn độc lập trực tiếp với output của phương pháp được so sánh.

### Strict-format degradation

`sections/appendix.tex:133`:

> “Our prespecified threshold was 85%.”

| Model | Det | OpenFirst | Chênh lệch | Đạt 85%? |
|---|---:|---:|---:|---|
| LLaDA | 100% | 94.5% | −5.5 pp | Có |
| Dream | 95.6% | 84.6% | −11.0 pp | **Không** |

Dream không đạt threshold, dù thiếu chỉ 0.4 pp. Cần trình bày đây là **failed prespecified secondary criterion**, đặc biệt vì `sections/appendix.tex:120` nói Dream đạt toàn bộ bảy criteria.

Hai thông tin không mâu thuẫn nếu 85% thuộc một family khác, nhưng reader cần được thông báo rõ.

### Recommendation

Nếu muốn nhắm NeurIPS/ICML, bổ sung một nhiệm vụ có nhiều đáp án **dài và có thể kiểm chứng được**. Các lựa chọn khả thi:

- Multiword factual alternatives.
- Constrained compositional generation.
- Multiple valid expressions hoặc plans với executable checker.
- Structured generation có nhiều valid outputs và canonicalization xác định.

Infinity-Chat hiện chưa thay thế được một benchmark về distinct correct long-form answers.

---

# 7. Audit nhất quán số liệu xuyên suốt Text – Bảng – Hình – Appendix

## 7.1. Kết luận tổng thể

Tôi không phát hiện lỗi số học lớn làm đảo ngược các headline results. Hầu hết differences nhỏ có thể giải thích bằng rounding, different seed counts hoặc different estimands.

Các vấn đề cần ưu tiên giải trình là:

1. SRD deterministic accuracy thay đổi giữa các runs.
2. Mẫu số có vẻ khác nhau trong Dream Base candidate-list analysis.
3. Numerical presentation trong Figure 3.
4. Một số assertion chưa cho phép tái tính từ dữ liệu công bố.
5. Cách mô tả các tiêu chí prespecified và sensitivity analyses.

---

## 7.2. Table 1, Table 5 và Figure 4 — kiểm tra toàn bộ các điểm

**Locations:** `tables/main.tex:10–19`, `tables/base.tex:11–20`, `sections/experiments.tex:25–32`.

Tôi khôi phục tọa độ 36 model–decoder points từ `figures/fig_story.pdf`.

Tất cả 36 điểm khớp các giá trị Acc và #Ans trong hai bảng trong sai số làm tròn \(<0.005\).

### Headline results từ số chưa làm tròn trên figure

| Model | Det Acc | OF Acc | \(\Delta\)Acc | Det #Ans | OF #Ans | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA | 59.3421 | 63.5000 | +4.1579 | 1.06105 | 1.86526 | 1.75794× |
| Dream | 51.2368 | 67.8421 | +16.6053 | 0.98737 | 2.26947 | 2.29851× |
| Dream Base | 66.7368 | 66.7632 | +0.0263 | 1.57474 | 2.37053 | 1.50535× |
| LLaDA Base | 59.5395 | 59.6053 | +0.0658 | 1.54211 | 2.69474 | 1.74744× |

Figure 4 ghi:

- \(1.8\times,+4.2\).
- \(2.3\times,+16.6\).
- \(1.5\times,+0.0\).
- \(1.7\times,+0.1\).

**✓ Tất cả đều đúng.**

Đặc biệt, LLaDA Base có actual gain khoảng 0.066 point, vì vậy hai statement dưới đây đồng thời đúng:

- `sections/experiments.tex:32`: “less than 0.1 point”
- Figure 4: “accuracy +0.1”

Không có contradiction sau khi xét precision.

---

## 7.3. Table 1 và Table 3 — danh sách chênh lệch rounding

**Locations:** `tables/main.tex:10–19`, `tables/base.tex:11–20`, `tables/paired.tex:10–47`.

Tôi kiểm tra 32 paired rows theo đúng tên decoder, không dựa vào thứ tự trình bày, vì SRD và TAPS được xếp khác thứ tự giữa các bảng.

Các chênh lệch dưới đây là giữa phép trừ từ **số đã in** và **paired difference được report**.

| Model | Baseline | Metric | Từ số in | Table 3 | Chênh lệch |
|---|---|---|---:|---:|---:|
| LLaDA | EGI | R@8 | 0.36 | 0.37 | 0.01 |
| Dream | DAEDAL | Acc | 2.02 | 2.03 | 0.01 |
| Dream | DAEDAL | SVP | 0.114 | 0.113 | 0.001 |
| Dream | EOSER | SVP | 0.102 | 0.101 | 0.001 |
| Dream | Det | Acc | 16.60 | 16.61 | 0.01 |
| Dream Base | TLC | Acc | 2.31 | 2.32 | 0.01 |
| Dream Base | TLC | R@8 | 2.34 | 2.33 | 0.01 |
| Dream Base | DAEDAL | R@8 | 6.71 | 6.70 | 0.01 |
| Dream Base | TCT | Acc | 0.60 | 0.61 | 0.01 |
| Dream Base | SRD | Acc | 0.44 | 0.45 | 0.01 |
| Dream Base | Det | Acc | 0.02 | 0.03 | 0.01 |
| LLaDA Base | EGI | Acc | −2.82 | −2.83 | 0.01 |
| LLaDA Base | TCT | SVP | 0.093 | 0.092 | 0.001 |
| LLaDA Base | SRD | Acc | −4.60 | −4.61 | 0.01 |
| LLaDA Base | TAPS | R@8 | 6.27 | 6.26 | 0.01 |

**✓ Không có bằng chứng arithmetic error.**

Tôi còn đối chiếu tất cả Acc values với denominators 3.800 và 1.520. Các giá trị đều tương thích với integer correct-draft counts.

Ví dụ Dream:

\[
\frac{2578}{3800}\times100=67.8421,
\]

\[
\frac{1947}{3800}\times100=51.2368,
\]

\[
\frac{2578-1947}{3800}\times100=16.6053
\rightarrow16.61.
\]

Điều này giải thích trực tiếp vì sao \(67.84-51.24=16.60\) nhưng Table 3 report 16.61.

**Fix:** Thêm một câu chung vào caption hoặc experimental protocol:

> All differences and ratios are computed before rounding.

---

## 7.4. Table 2 và Table 6 — ablation consistency

**Locations:** `tables/steps.tex:10–13`, `tables/factors.tex:10–17`.

| Model | Thay đổi | Từ Table 2 | Table 6 | Status |
|---|---|---:|---:|---|
| LLaDA | Prefix Acc | +1.27 | +1.26 | Rounding |
| LLaDA | Prefix #Ans | +0.38 | +0.38 | ✓ |
| LLaDA | Broad Acc | −11.93 | −11.92 | Rounding |
| LLaDA | Broad #Ans | +0.97 | +0.96 | Rounding |
| LLaDA | Check Acc | +14.82 | +14.82 | ✓ |
| LLaDA | Check #Ans | −0.54 | −0.54 | ✓ |
| Dream | Prefix Acc | +9.52 | +9.53 | Rounding |
| Dream | Prefix #Ans | +0.62 | +0.62 | ✓ |
| Dream | Broad Acc | −11.21 | −11.21 | ✓ |
| Dream | Broad #Ans | +1.12 | +1.12 | ✓ |
| Dream | Check Acc | +18.29 | +18.29 | ✓ |
| Dream | Check #Ans | −0.46 | −0.46 | ✓ |

Tổng các factor effects:

\[
1.26-11.92+14.82=4.16,
\]

\[
9.53-11.21+18.29=16.61.
\]

Khớp Table 3.

Về #Ans:

\[
0.38+0.96-0.54=0.80,
\]

\[
0.62+1.12-0.46=1.28.
\]

Khớp các unrounded aggregate gains khoảng 0.804 và 1.282.

**✓ Consistent.**

---

## 7.5. EGI ablation của Table 2

**Locations:** `tables/steps.tex:15–17`, `sections/experiments.tex:66–68`, `sections/appendix.tex:28`.

| Contrast | LLaDA | Dream | Nhận xét |
|---|---:|---:|---|
| Checked EGI − EGI Acc | 11.21 | 17.74 | Text 11.2, 17.7 ✓ |
| Checked EGI − EGI #Ans | 0.04 | 0.26 | Text 0.05, 0.27, rounding |
| Checked EGI − checked first + Det Acc | 2.42 | −1.87 | ✓ |
| Checked EGI − checked first + Det #Ans | 0.00 | −0.11 | ✓ |
| Checked EGI − OpenFirst #Ans | −0.03 | −0.17 | Appendix −0.02, −0.17, rounding |

Các chênh lệch 0.01 đều có integer-count configurations tương thích với published precision.

---

## 7.6. Figure 2 — Tái tính từ heatmap và Table 17

### A. First-position branch

LLaDA sử dụng values hiển thị:

\[
0.55-\frac{0.08+0.03-0.03}{3}
=0.5233.
\]

Từ unrounded per-question contrasts của Table 17:

\[
0.525\rightarrow0.53.
\]

Dream:

\[
0.40-\frac{0.05+0.03-0.10}{3}
=0.4067,
\]

giá trị từ Table 17:

\[
0.40833\rightarrow0.41.
\]

**✓ Khớp `sections/findings.tex:25`.**

### B. Later branch points

LLaDA, tổng matched-position gains từ Table 17:

\[
18+3+6.5=27.5,
\]

\[
27.5/19=1.44737\rightarrow1.45.
\]

Dream:

\[
18.5+6+4=28.5,
\]

\[
28.5/18=1.58333\rightarrow1.58.
\]

**✓ Khớp.**

### C. Gain so với unmodified prefix sampler

Từ heatmap và denominator từng hàng:

\[
\text{LLaDA}:
\frac{13+2.5+6}{19}
=
1.13158,
\]

\[
\text{Dream}:
\frac{16.5+5.5+3.5}{18}
=
1.41667.
\]

**✓ Khớp 1.13 và 1.42 tại `sections/findings.tex:28`.**

### D. Exploratory interaction

LLaDA, từ group \(b=1\):

\[
\frac{1.5-11}{20}=-0.475,
\]

và group \(b=2\):

\[
\frac{18}{14}=1.285714.
\]

Interaction:

\[
1.285714-(-0.475)=1.760714.
\]

Dream:

\[
1.423077-(-0.35)=1.773077.
\]

**✓ Khớp 1.76 và 1.77 tại `sections/findings.tex:31`.**

Nếu chỉ cộng hai số đã làm tròn \(1.29+0.48=1.77\), người đọc có thể nghi ngờ discrepancy 0.01 của LLaDA. Việc tính từ unrounded values giải quyết hoàn toàn.

---

## 7.7. Figure 2 — Timing panel

**Locations:** `sections/findings.tex:38–46`, `sections/appendix.tex:71,77`, `figures/fig_first_token.pdf`.

Tọa độ vector cho các giá trị sau:

| Forced step | LLaDA #Ans | Dream #Ans |
|---:|---:|---:|
| 1 | 1.43158 | 1.53158 |
| 4 | 1.42632 | 1.54211 |
| 8 | 1.48421 | 1.46316 |
| 16 | 1.43158 | 1.53684 |
| 24 | 1.43158 | 1.48947 |
| 28 | 1.40526 | 1.40000 |
| 30 | 1.35789 | 1.40000 |
| 31 | 1.28421 | 1.39474 |
| 32 | 1.05789 | 0.97895 |

### Last-step drop

LLaDA:

\[
1.28421-1.05789=0.22632\rightarrow0.23.
\]

Dream:

\[
1.39474-0.97895=0.41579\rightarrow0.42.
\]

Điều này xác nhận `sections/appendix.tex:71`.

Từ số in trong `sections/findings.tex:41`, phép trừ trực tiếp cho \(0.22\) và \(0.41\). Đây là rounding.

### Recovery ratio

Vì mỗi step có \(95\times2=190\) batches:

\[
\mathrm{LLaDA}:
\frac{244-201}{272-201}
=
\frac{43}{71}
=60.56\%.
\]

\[
\mathrm{Dream}:
\frac{265-186}{291-186}
=
\frac{79}{105}
=75.24\%.
\]

**✓ Khớp headline 61% và 75%.**

### Accuracy discrepancy nhỏ

`sections/findings.tex:46`:

> “46.6% to 64.1%.”

`sections/appendix.tex:71`:

> “accuracy itself rises by 17.4 points.”

Từ số in:

\[
64.1-46.6=17.5.
\]

Nhưng với 1.520 drafts:

\[
974/1520=64.079\%,
\]

\[
709/1520=46.645\%,
\]

\[
(974-709)/1520=17.434\%.
\]

Do đó 17.4 là **có thể đúng**. Không đủ raw counts để xác nhận duy nhất.

### Nhận xét về language

CI recovery:

- LLaDA [33,103].
- Dream [50,107].

Upper bound trên 100% có thể xảy ra vì ratio estimator không bị giới hạn bởi 1. Appendix đã giải thích đúng.

---

## 7.8. Figure 6 — Coverage theo số drafts

**Locations:** `sections/experiments.tex:18`, `sections/appendix.tex:114,135`.

Tái tính từ vector:

| Model | Decoder | \(D_1\) | \(D_8\), pooled subsets | \(D_{16}\) | \(D_{40}\) |
|---|---|---:|---:|---:|---:|
| LLaDA | Det | 0.5934 | 1.0563 | 1.2408 | 1.4737 |
| | EGI | 0.5392 | 1.7698 | 2.3444 | 3.2421 |
| | TLC | 0.6145 | 1.2628 | 1.5723 | 2.0632 |
| | DAEDAL | 0.6134 | 1.2011 | 1.4248 | 1.7474 |
| | OpenFirst | 0.6350 | 1.8738 | 2.4069 | 3.1368 |
| Dream | Det | 0.5124 | 0.9775 | 1.0892 | 1.2105 |
| | EGI | 0.4689 | 1.8261 | 2.5618 | 3.7789 |
| | TLC | 0.6166 | 1.5591 | 1.9232 | 2.5053 |
| | DAEDAL | 0.6582 | 1.4066 | 1.6544 | 2.0000 |
| | OpenFirst | 0.6784 | 2.2716 | 2.9491 | 3.8105 |

### A. Eight vs forty

Using intact batches của Table 1 và 40-draft values:

\[
1.86526-1.47368=0.39158,
\]

\[
2.26947-1.21053=1.05894.
\]

Cả hai đều dương rõ về point estimates.

**✓ C8 đúng.**

Tôi sẽ yêu cầu thêm paired 95% CI cho đúng contrast \(D_8^{\rm OF}-D_{40}^{\rm Det}\). Table 3 hiện chưa cho CI đó.

### B. Cùng 40 drafts, EGI rất cạnh tranh

\[
3.13684-3.24211=-0.10527
\]

trên LLaDA.

\[
3.81053-3.77895=+0.03158
\]

trên Dream.

Điều này khớp `sections/experiments.tex:37`.

### C. EGI 16 vs OpenFirst 8

\[
2.34439-1.87384=0.47055,
\]

\[
2.56178-2.27160=0.29018.
\]

**✓ Khớp 0.47 và 0.29 ở `sections/appendix.tex:135`.**

### D. Khác biệt K=8 giữa Figure 6 và Table 1

| Model | Decoder | Table 1 | Figure 6 | Lý do |
|---|---|---:|---:|---|
| LLaDA | EGI | 1.80 | 1.77 | Intact batches vs pooled subsets |
| LLaDA | TLC | 1.25 | 1.26 | Như trên |
| Dream | EGI | 1.84 | 1.83 | Như trên |
| Dream | Det | 0.99 | 0.98 | Như trên |
| Dream | DAEDAL | 1.40 | 1.41 | Như trên |

`sections/appendix.tex:114` đã giải thích chính xác sự khác nhau về estimand. Không phải contradiction.

---

## 7.9. Table 4 — Hyperparameter grid

**Location:** `tables/grid.tex:11–36`, `sections/method.tex:47`.

Thresholds EGI:

\[
(9.7,9.5,23.5,25.9).
\]

Với \(\beta=2.5,T=4\):

\[
(12.2,11.5,23.7,26.3).
\]

Margins:

\[
(+2.5,+2.0,+0.2,+0.4).
\]

Với \(\beta=3\):

\[
(11.6,10.8,22.1,24.9).
\]

Hai written groups không đạt.

**✓ \(\beta=2.5\) là largest qualifying grid value trong khoảng định trước.**

Tất cả `yes/no` trong grid đều tương thích với values hiển thị.

### Development expectation changes

\[
83.3-54.5=28.8\text{ pp},
\]

\[
2.37-2.78=-0.41.
\]

Điểm đáng chú ý:

\[
D_8(\beta=1)=2.90>D_8(\beta=0)=2.78.
\]

Verifying nhẹ có thể đồng thời tăng accuracy và coverage. Trade-off chỉ trở nên rõ hơn ở các \(\beta\) cao.

**Fix:** Tránh ngôn ngữ ngụ ý mọi tăng \(\beta\) đều làm giảm coverage.

---

## 7.10. Table 7 — Open metrics

**Locations:** `tables/main.tex:10–19`, `tables/open.tex:10–22`.

Tất cả 18 cặp values SVP và Broken giữa hai bảng đều khớp.

OpenFirst vs EGI:

\[
92.6-83.4=9.2,
\]

\[
88.6-81.0=7.6.
\]

Mean cosine distance:

\[
0.181-0.184=-0.003,
\]

\[
0.208-0.198=+0.010.
\]

**✓ Khớp `sections/appendix.tex:127`.**

### Broken percentages khác nhau giữa các section

- Five-seed Table 1/7: OpenFirst 4.5%, 6.3%.
- Two-seed intervention `sections/experiments.tex:73`: 5.1%, 6.4%.

Đây là khác biệt seed count đã được nêu. Nên thêm `two-seed subset of the same evaluation` nếu đúng để reader tránh nhầm.

---

## 7.11. Table 8 — Mẫu số đáng nghi của Dream Base

**Location:** `tables/list.tex:11–18`.

Dream Base report:

> “67.0 [57.4, 76.6]” và “89.4 [83.0, 94.7]”.

Nếu 95 questions đều có candidate list và `likeliest right`, `any right` là binary per-question indicators, thì:

\[
63/95=66.32\%,\qquad64/95=67.37\%.
\]

Không có integer numerator nào cho 67.0% sau khi làm tròn một chữ số.

Tương tự:

\[
84/95=88.42\%,\qquad85/95=89.47\%.
\]

Trong khi đó:

\[
63/94=67.02\%,
\]

\[
84/94=89.36\%.
\]

Các confidence limits cũng phù hợp đáng chú ý với denominator 94:

\[
54/94=57.45\%,\quad72/94=76.60\%,
\]

\[
78/94=82.98\%,\quad89/94=94.68\%.
\]

**△ Đây là denominator discrepancy có bằng chứng mạnh.**

Khả năng hợp lý là Dream Base có một question không tạo được eligible candidate list. Điều đó có thể hoàn toàn hợp lệ, nhưng caption chưa nói rõ.

**Fix:** Báo \(n_{\rm eligible}\), \(n_{\rm fallback}\), \(n_{\rm mixed}\), và cách xử lý missing candidate lists cho mọi model, đặc biệt khi so sánh với full-decoder predictions trên 95 questions.

---

## 7.12. Table 9 và Table 17 — Full diagnostic decoder results

**Locations:** `tables/position.tex:11–30`, `tables/items.tex:9–52`, `sections/experiments.tex:50–54`.

Hai groups đều có 20 questions, hai seeds, tức 40 batches mỗi group.

### LLaDA

Từ các số in:

\[
\frac{(1.70-1.13)+(1.78-1.28)}2
=0.535\approx0.54.
\]

Khôi phục integer counts của batch:

\[
\frac{68+71-45-51}{80}
=0.5375.
\]

### Dream

\[
\frac{96+74-29-51}{80}
=1.125\approx1.13.
\]

**✓ Khớp 0.54, 1.13 trong main text.**

### Late branches: 1.78/1.85 vs 1.82/1.92

`tables/position.tex:16,27` báo OpenFirst 1.78 và 1.85 trên cả 20 late-branch questions.

`sections/experiments.tex:54` báo 1.82 và 1.92 trên subset \(b=2–4\).

Nhóm thứ hai loại lần lượt một và hai questions \(b=5\).

Đây là khác biệt denominator hợp lệ. Tuy nhiên, nên thêm \(n=19,18\) ngay vào câu ở Section 6.3.

---

## 7.13. Table 12 — Autoregressive comparisons

**Locations:** `tables/left.tex:10–31`, `sections/appendix.tex:51`.

Tôi đối chiếu toàn bộ tám diffusion rows xuất hiện lặp lại từ Tables 1 và 5.

**✓ Acc, R@8 và #Ans khớp chính xác trên cả tám rows.**

Các matched results cũng khớp prose:

- LLaDA Det vs Llama \(T=0.6\): −0.59.
- LLaDA OpenFirst: +0.03.
- LLaDA Det/OpenFirst vs \(T=1\): −1.17, −0.55.
- Dream Det vs Qwen: +0.14, −0.02.
- Dream OpenFirst: +1.05, +0.84.

Một reader không được phép lấy raw #Ans trừ nhau để kiểm tra cột equal hits. Hai estimands khác nhau.

---

## 7.14. Table 13 — Prespecified criteria

**Locations:** `tables/criteria.tex:11–21`, `sections/appendix.tex:120,133`.

### Kiểm tra số lượng criteria đạt

| Model | Số criteria đạt |
|---|---:|
| LLaDA, 2 seeds | 6/7 |
| LLaDA, 5 seeds | 6/7 |
| Dream, 2 seeds | 6/7 |
| Dream, 5 seeds | 7/7 |
| Dream Base | 4/7 |
| LLaDA Base | 5/7 |

**✓ Main text “Dream meets all seven [...] and LLaDA meets six” đúng cho five-seed Instruct protocol.**

### Ba điểm cần sửa

**A. SRD 67.37 vs 65.26**

Đã phân tích tại W10.

**B. T4, T7 phụ thuộc vào M3**

Caption:

> “T4 and T7 also require a positive lower bound against our earlier decoder M3.”

Tuy nhiên, M3 không có đầy đủ results và intervals trong 17 tables.

Do đó reader không thể independently reconstruct T4/T7.

Đặc biệt Dream Base có R@8 gain so với EGI và Det đều có positive lower CI tại Table 3, nhưng T4 lại `no`. M3 là một explanation khả dĩ cần được báo trực tiếp.

**C. T6 chưa rõ sử dụng mean hay confidence bound**

Caption viết:

> “The others look at the lower end of the 95% interval”

nhưng T6 là điều kiện `Rep < .02`.

Với một upper-limit criterion, bằng chứng bảo thủ thường quan tâm **upper confidence bound**. Caption cần chỉ rõ T6 dựa trên mean, upper bound hay rule khác.

---

## 7.15. Table 14 — Temperature sensitivity

**Locations:** `tables/trade.tex:11–33`, `sections/appendix.tex:54,123,135`.

Các default configurations trong Table 14 khớp Table 1 cho OpenFirst, Det, EGI, TLC.

**✓ Tất cả 24 default Acc/R@8/#Ans values khớp.**

### Claim về Pareto dominance trong các settings đã thử

`sections/appendix.tex:135`:

> “none matches both the mean accuracy and R@8 of OpenFirst on either Instruct model.”

Kiểm tra Table 14 xác nhận claim đúng với các configurations được báo cáo.

Ví dụ LLaDA EGI 64 steps:

- Acc 54.93 < 63.50.
- R@8 12.58 > 12.08.

Không dominate OpenFirst trên cả hai dimensions.

### Missing Dream runs

Theo `sections/appendix.tex:54`:

\[
3+6+4+2=15.
\]

**✓ Tổng đúng.**

Nhưng assertion:

> “Counting every draft in these runs as incorrect lowers any reported accuracy by at most 0.26 percentage points.”

chưa thể verify đầy đủ từ table vì phụ thuộc vào individual missing questions, remaining seeds và cách trung bình within-question.

Đề nghị báo một sensitivity row cho từng affected configuration với missing-as-failure và missing-run rate.

---

## 7.16. Table 15 — Overlap groups

**Locations:** `tables/overlap.tex:10–17`, `sections/appendix.tex:102–107,137`.

Các denominator:

\[
48+47=95,
\]

\[
40+8=48
\]

country questions.

### Weighted reconstruction

| Metric | Tái tính từ subgroup đã làm tròn | Aggregate |
|---|---:|---:|
| LLaDA Det Acc | 59.351 | 59.34 |
| LLaDA EGI Acc | 53.958 | 53.92 |
| LLaDA OF Acc | 63.482 | 63.50 |
| Dream Det Acc | 51.273 | 51.24 |
| Dream EGI Acc | 46.894 | 46.89 |
| Dream OF Acc | 67.814 | 67.84 |
| LLaDA OF #Ans | 1.866 | 1.87 |
| Dream OF #Ans | 2.270 | 2.27 |

Mọi discrepancy nằm trong tolerance hợp lý của subgroup rounding một chữ số cho Acc.

### Các phép trừ có vẻ lệch 0.01

Dream lower:

\[
1.30-0.43=0.87,
\]

table report \(+0.88\).

Dream higher:

\[
3.26-1.56=1.70,
\]

table report \(+1.69\).

Có integer-count configurations tương thích với unrounded aggregate values và cả hai reported differences.

**✓ Không phải lỗi đã xác nhận.**

### Matched gains khác 0.01

\[
\frac{48(0.26)+47(1.32)}{95}
=0.78442.
\]

Làm tròn được 0.78, trong khi Table 3 là 0.79. Table 15 match identical question–seed pairs, Table 3 sử dụng all seed pairs.

`sections/appendix.tex:69` report identical-seed result 0.78.

**✓ Cách tính nhất quán.**

---

## 7.17. Country và length subgroup consistency

**Location:** `sections/appendix.tex:96,137`.

Country split:

\[
\frac{48(1.22)+47(0.38)}{95}
=0.8044,
\]

\[
\frac{48(1.63)+47(0.93)}{95}
=1.2837.
\]

Khớp aggregate gains.

One-word split:

\[
\frac{57(1.11)+38(0.35)}{95}
=0.8060,
\]

\[
\frac{56(1.68)+39(0.72)}{95}
=1.2859.
\]

Dream Base:

\[
\frac{56(0.94)+39(0.59)}{95}
=0.7963.
\]

Các sai số dưới 0.005–0.01 phù hợp với rounding.

**✓ Không phát hiện contradiction.**

---

## 7.18. Fixed-opening regeneration

**Locations:** `sections/experiments.tex:45`, `sections/appendix.tex:21–23`.

Mỗi question có:

\[
8
\]

corresponding pairs và:

\[
8\times7=56
\]

cross-index pairs.

Với 50 questions:

\[
400,\qquad 2800.
\]

Recomputed:

| Statement | Phép tính | Kết quả |
|---|---|---:|
| LLaDA corresponding distinct, given both correct | \(0/268\) | 0% |
| Dream corresponding distinct | \(8/291\) | 2.75% |
| LLaDA cross-index | \(775/1672\) | 46.35% |
| Dream cross-index | \(1009/1860\) | 54.25% |
| LLaDA unconditional cross-index | \(775/2800\) | 27.68% |
| Dream unconditional cross-index | \(1009/2800\) | 36.04% |
| Dream unconditional corresponding | \(8/400\) | 2.0% |

**✓ Khớp manuscript.**

Lưu ý \(0/268\) không chứng minh true disagreement probability chính xác bằng zero. Với independent-binomial approximation, Wilson upper 95% khoảng 1.41%. Do các pairs có nesting theo question, con số này chỉ minh họa độ bất định, không nên dùng thay clustered CI.

---

## 7.19. Figure 3 — Probability mass thiếu giải thích

**Location:** `fig_method.png`, `sections/method.tex:11,42`, `sections/details.tex:60`.

Các giá trị cột `The model guesses`:

\[
33+21+10+8+4+1+1+11=89\%.
\]

Có 11% probability mass chưa được giải thích trong panel.

Trong khi đó cột OpenFirst:

\[
0+0+31+43+0+8+17+1=100\%.
\]

**△ Presentation problem có thể xác định trực tiếp.**

Nếu panel trái thể hiện full-vocabulary softmax nhưng chỉ liệt kê 16 candidates, 11% còn lại nhiều khả năng thuộc omitted tokens ngoài retained set. Nhãn “9 others” khiến người đọc có thể hiểu rằng đã gộp toàn bộ phần còn lại.

### Kiểm tra odds

Từ tỷ lệ Toyota/Chrysler \(33/1\):

\[
33^{1/0.6}=339.51\approx340,
\]

\[
33^{1/4}=2.397\approx2.4.
\]

**✓ Khớp `sections/method.tex:42`.**

### Kiểm tra estimated #Ans của OpenFirst

Dùng bốn correct groups có rounded probabilities rõ ràng:

\[
q=(0.31,0.43,0.08,0.17).
\]

Khi đó:

\[
\sum_g[1-(1-q_g)^8]
\approx3.199.
\]

**✓ Khớp “3.2 different”.**

Không thể khôi phục chính xác 15% correct của baseline từ panel trái do rounded per-token probabilities, omitted mass và temperature change từ 1 sang 0.6.

**Fix:** Thêm chú thích `16 retained candidates, 89% of vocabulary mass` nếu đó là cách tạo hình thực tế, và ghi rõ denominator của probability trên hai panel.

---

## 7.20. Các số còn lại

| Location | Kiểm tra | Verdict |
|---|---|---|
| `sections/coverage.tex:7`, `appendix.tex:7` | \(95-7=88\) multi-answer questions | ✓ |
| `sections/details.tex:18,23` | \(50+120=170\) development items | ✓ |
| `sections/details.tex:26` | \(95-3=92\) sau exclusion | ✓ |
| `sections/appendix.tex:120` | \(24+60=84\), còn 11 questions có 6–15 accepted answers | ✓ |
| `sections/experiments.tex:18` | 5.9%, 32.8%, 7.4%, 46.3% tương thích với 28, 156, 35, 220 trên 475 batches | ✓ |
| `sections/appendix.tex:127` | \(38+6+6=50\), \(45+4+1=50\) | ✓ |
| `sections/appendix.tex:129` | \((0.58+0.66+0.70)/3=0.6467\rightarrow0.65\) | ✓ |
| `sections/appendix.tex:129` | \((0.22+0.28+0.16)/3=0.22\) | ✓ |
| `sections/appendix.tex:56` | \(37+13+3+60=113\) hours tối thiểu, không bao gồm các runs đã loại | ✓ |
| `tables/cost.tex:12` vs `appendix.tex:54` | LLaDA open 508 vs 506 sequences | Development timing vs evaluation, hợp lệ |
| `sections/introduction.tex:4`, `experiments.tex:16` | 21 iron + 19 other draws = 40; iron + five other metals = 6 | ✓ |
| `tables/partner.tex:8–20` | Các tỷ lệ trên 20 questions và eight drafts tương thích với denominators công bố khi áp dụng rounding | Không phát hiện bất thường lớn |
| `sections/details.tex:26` | “less than 0.02 answers” sau exclusion trên Dream | △ Số in cho \(1.30-1.28=0.02\), cần unrounded values |
| `sections/appendix.tex:133` | Compliance percentages của 24 prompts | △ Chưa ghi đủ denominator hoặc số seeds trong đoạn này |

---

# 8. Audit hình vẽ, bảng biểu, trình bày & tuân thủ format

## 8.1. Tổng hợp chất lượng sáu hình

Tôi đánh giá ở cả kích thước PNG độc lập và kích thước thực tế sau khi được scale trong PDF. Font sizes bên dưới là xấp xỉ từ text objects của PDF.

| Figure | Trang | Độ rõ nội dung | Khả năng đọc khi in | Nhận định |
|---|---:|---:|---:|---|
| Fig. 1 `fig_teaser` | 2 | 9/10 | 6/10 | Minh họa tốt, chữ phụ rất nhỏ |
| Fig. 2 `fig_first_token` | 4 | 9/10 | 7/10 | Hình khoa học quan trọng nhất |
| Fig. 3 `fig_method` | 6 | 8/10 | 6/10 | Nhiều thông tin, probability normalization chưa rõ |
| Fig. 4 `fig_story` | 8 | 7/10 | 5/10 | Một số points và labels gần chồng lên nhau |
| Fig. 5 `fig_predicted` | 20 | 7/10 | 5/10 | Overplotting và retrospective ambiguity |
| Fig. 6 `fig_more_drafts` | 21 | 8/10 | 6/10 | Câu chuyện rõ, thiếu uncertainty và log-axis explanation |

Không thấy lỗi cắt xén nghiêm trọng hoặc figure bị render hỏng.

---

## 8.2. Figure 1 — `fig_teaser.png`

**Location:** `sections/introduction.tex:4,6–10`, PDF trang 2.

### Điểm tốt

- Biểu tượng periodic-table phù hợp với câu hỏi transition metals.
- Hai hàng tạo contrast trực quan mạnh.
- Có symbol và tên nguyên tố, hỗ trợ nhận diện khi in grayscale.
- Seed 404 và selection criterion được disclosure.

### Kiểm tra nội dung

Hàng OpenFirst:

\[
\mathrm{Fe,Fe,Ti,Ni,Fe,Ni,Mn,Cu}.
\]

Có năm distinct elements:

\[
\{\mathrm{Fe,Ti,Ni,Mn,Cu}\}.
\]

Caption ghi năm đáp án trong tám drafts là đúng. Intro ghi sáu trên 40 drafts cũng không mâu thuẫn.

Các số atomic numbers được hiển thị phù hợp với chính các nguyên tố trong hình.

### Weaknesses

1. Tên nguyên tố khoảng 4.3 pt và atomic number khoảng 3.7 pt trong compiled PDF.
2. Text “average of 95 questions” không thể hiện ngay five-seed averaging.
3. Người đọc dễ nhầm 100% accuracy của example với 51%/68% của benchmark.
4. Example selection condition yêu cầu cả hai models repeat correct answer tám lần. Đây là một example có điều kiện, không thể đại diện cho tỷ lệ collapse của toàn bộ benchmark.

### Fix

- Bỏ atomic numbers hoặc tăng kích thước hình.
- Tách `Example question` và `CoverageQA mean (95 questions, 5 seeds)` bằng vertical divider rõ ràng.
- Đổi `Usual decoder` thành `Confidence order (Det)`.
- Ghi `8/8 correct` cho từng example row nếu còn không gian.

---

## 8.3. Figure 2 — `fig_first_token.png`

**Location:** `sections/findings.tex:1–5,20–46`.

Đây là hình có giá trị khoa học cao nhất của bản thảo.

### Điểm tốt

- Hai model có màu riêng, đồng thời sử dụng circle/square cho timing.
- Heatmap có values trực tiếp.
- Diagonal emphasis làm nổi bật hypothesis.
- Có \(n\) cho từng row.
- Timing dùng actual step distances.

### Weaknesses

**A. Diagonal emphasis có thể làm tăng cảm giác certainty ở \(n=2\).**

Ô `+2.00` trên LLaDA và `+1.75` trên Dream trông rất thuyết phục dù chỉ có 3 và 2 questions.

**B. Không có uncertainty trên timing curve.**

Đặc biệt, distinction giữa steps 1, 4, 8, 16, 24 là một phần quan trọng của claim.

**C. Heatmap không có chung colorbar định lượng.**

Người đọc phải dựa vào printed values để so magnitude giữa hai model.

**D. Các steps 30–32 gần nhau.**

Hai markers ở cuối bị dồn và đường rơi mạnh làm khó đánh giá từng bước.

**E. Caption không nêu trực tiếp \(T=0.6\) baseline, top-8 content support và số diagnostic questions.**

### Fix

- Thêm uncertainty band hoặc paired contrast inset.
- Dùng hatch/annotation `n ≤ 3` cho hai hàng sâu.
- Bổ sung common quantitative scale.
- Vẽ inset riêng cho steps 28–32.
- Chuyển exploratory interaction từ prose thành một small slope plot với CI nếu đủ chỗ.

**Ưu tiên:** P0 về scientific communication.

---

## 8.4. Figure 3 — `fig_method.png`

**Location:** `sections/method.tex:8–12,24–42`, `sections/details.tex:60`.

### Điểm tốt

- Toyota/Honda/Ford là một example dễ hiểu.
- Verification suppressing Tesla minh họa failure mode thực sự.
- Ba panel đồng bộ theo từng candidate.
- Các bar values cho phép kiểm tra tương đối công thức.

### Weaknesses

1. Tổng mass cột trái chỉ 89%.
2. Header trái là \(\operatorname{softmax}(z)\), bottom summary lại đánh giá tại \(T=0.6\).
3. Header giữa viết:

   \[
   s=\log P(\mathrm{Yes})-\log P(\mathrm{No}),
   \]

   trong khi actual \(s\) là mean của ba clipped log-odds.

4. Biểu tượng `+` và `=` giữa probability bars, log odds và posterior probabilities có thể tạo ấn tượng ba giá trị được cộng trực tiếp.

5. Cụm “asked once per question” dễ bị hiểu thành một verifier evaluation duy nhất, trong khi actual computation có nhiều candidate checks và list checks.

6. Các giá trị 0% cho Tesla và các invalid candidates có thể là rounded values. Softmax trên finite scores vẫn cho xác suất dương.

7. Font của row values xấp xỉ 6 pt sau khi scale.

### Fix

- Biểu diễn rõ phép tính trên logit scale:

\[
z(v)
\longrightarrow z(v)/4
\longrightarrow z(v)/4+2.5s(v)
\longrightarrow q(v).
\]

- Đổi middle header thành `Mean clipped verification log odds`.
- Dùng `<0.5%` thay vì `0%` khi xác suất thực khác zero, nếu phù hợp với dữ liệu.
- Ghi rõ candidate mass outside list.
- Thay `asked once per question` bằng `scores shared across eight drafts`.
- Ghi `trace decoder` trong caption nếu example không sử dụng cùng Det configuration như Table 1.

---

## 8.5. Figure 4 — `fig_story.png`

**Location:** `sections/experiments.tex:25–32`.

### Điểm tốt

- Cùng range axes tạo điều kiện so sánh bốn checkpoints.
- Nearly vertical arrows trên Base models phản ánh đúng số liệu.
- Tôi đã xác minh orientation và coordinates của toàn bộ 36 markers.

### Weaknesses

1. Subtitles khoảng 5 pt, tick labels khoảng 5.3 pt.
2. Các gray baseline points chồng lấp đáng kể, nhất là Dream Base và LLaDA Base.
3. Một số labels như `DAEDAL` nằm gần gridline và các point clusters.
4. Không có CI cho các mũi tên, khiến Base gains về accuracy dễ bị đọc như preserved accuracy đã xác nhận.
5. Legend `published baselines` không cho phép xác định từng point.
6. `answers ×1.8, accuracy +4.2` nên ghi đơn vị percentage points.

### Fix

Tôi đề xuất một trong hai phương án:

- Tăng hình từ `.78\textwidth` lên `.95–.98\textwidth` và giảm decorative padding.
- Dùng main comparison giữa Det, EGI, TLC và OpenFirst, để all-baseline scatter trong Appendix.

Nếu vẫn muốn giữ bốn panels, thêm horizontal paired uncertainty intervals cho \(\Delta\)Acc và ghi `pp` trong subtitle.

---

## 8.6. Figure 5 — `fig_predicted.png`

**Location:** `sections/appendix.tex:87–94,125`.

### Điểm tốt

- Identity line là lựa chọn phù hợp.
- Có CI cho measured outcomes.
- Color encode verifier, marker shape encode model.
- Các values MAE khớp sau khi tái tính từ vector data.

### Weaknesses

1. Nhiều markers chồng lên nhau quanh 60–70% accuracy.
2. Legend `without` thiếu danh từ, nên ghi `without verification`.
3. Chưa phân biệt sáu prospective predictions và 15 retrospective predictions.
4. Axis:

   > “Predicted before any draft is written”

   có thể gây hiểu sai khi phần lớn analysis được tính sau actual runs.

5. `mean gap` chưa cho biết MAE, signed error hay RMSE.
6. Vertical bars chỉ cho measurement uncertainty, trong khi prediction cũng phụ thuộc vào sampled evaluation questions.
7. Ký hiệu lớn và nhỏ khó nhận biết khi in ở kích thước khoảng 5–6 pt.

### Fix

- Tạo hai panels cho prospective và retrospective.
- Ghi `mean absolute error`.
- Dùng residual plot:

\[
\widehat D_8-D_8
\]

theo model, \(T\), \(\beta\).
- Thêm secondary table cho per-question MAE.
- Dùng caption nói rõ predictions được tính bằng reference labels.

---

## 8.7. Figure 6 — `fig_more_drafts.png`

**Location:** `sections/appendix.tex:111–115`.

### Điểm tốt

- End labels giảm nhu cầu tra legend.
- Horizontal dashed line thể hiện trực tiếp câu hỏi eight-vs-forty.
- Các reported values nhất quán với data vector.

### Weaknesses

1. X-axis sử dụng logarithmic spacing nhưng không ghi rõ.
2. Text:

   > “8 drafts of OpenFirst hold more than 40 of Det”

   thiếu complement, hơi khó đọc khi hình đứng độc lập.

3. Đường EGI và OpenFirst gần nhau hoặc giao nhau. Ở Dream \(K=40\), hai marker gần như chồng lên nhau.
4. Không có CI cho headline contrast.
5. TLC và DAEDAL sử dụng gray shades rất gần nhau.
6. \(K=8\) là pooled subset estimate, trong khi headline text trong main sử dụng intact batches.

### Fix

- X-axis `Number of drafts, log scale`.
- Subtitle `OpenFirst at 8 drafts exceeds Det at 40`.
- Đổi DAEDAL sang dashed line.
- Thêm \(\Delta D_8^{\rm OF}-D_{40}^{\rm Det}\) cùng CI.
- Ghi rõ `all-subset estimate` tại \(K=8\).

Theo tôi, đây là figure nên cân nhắc chuyển vào main text vì abstract phụ thuộc trực tiếp vào kết quả này.

---

## 8.8. Bảng biểu

### Table 1 — Quá nhiều mục tiêu trong một bảng

`tables/main.tex:8–22`.

Bảng có 13 columns và trộn hai datasets:

- CoverageQA: Acc, R@8, #Ans.
- Infinity-Chat: SVP, Broken, Rep.

Cấu trúc header hiện chỉ phân nhóm theo model. Nên thêm subgroup headers theo dataset, ngay cả khi phải chuyển Rep sang Appendix.

### Table 3 — Bold và statistical significance

`tables/paired.tex:51`.

Cần ghi rõ bold dựa trên unadjusted intervals. Đặc biệt quan trọng vì Holm correction cho kết luận khác ở một số LLaDA comparisons.

### Table 4 — `written`

`tables/grid.tex:7,36`.

Tên `written` không rõ. Đề nghị `Generated dev` hoặc `Synthetic dev`.

### Table 6

`tables/factors.tex:3–21`.

Font sau `adjustbox` khoảng 8 pt. Vẫn đọc được nhưng column headings nên ghi đơn vị Acc là `pp`.

### Table 8

`tables/list.tex:7–18`.

Thêm \(n_{\rm eligible}\), \(n_{\rm mixed}\) và immediate-stop handling như phân tích ở Section 7.11.

### Table 10

`tables/roles.tex:14–19`.

`once 0.9` và `once Eq. (3)` quá rút gọn. Đề nghị ghi `initial T=0.9` và `initial q(v)`.

### Table 13

`tables/criteria.tex:11–21`.

Không thể reconstruct M3 comparisons. T6 threshold cần rule cụ thể.

### Table 16

`tables/partner.tex:8–23`.

Đang chứa nhiều experiment khác nhau với denominator, model, metric và control khác nhau trong cùng một cột prose.

Nên chia thành:

- Order and EOS interventions.
- Additional models.
- Metric reliability.

Cần nêu nguồn checkpoint cho `LLaDA2.0-mini` và `SDAR`.

### Table 17

`tables/items.tex:9–52`.

Đây là một trong những bảng tốt nhất về auditability vì cho phép tái kiểm tra planned contrasts.

Tuy vậy, nó chưa chứa accepted answer lists. Với câu hỏi như:

> “Name a famous historical peace treaty.”

hoặc:

> “Name a classic multi-word algorithm or data structure in computer science.”

số lượng \(G\) không đủ cho người đọc đánh giá completeness của references.

Nên cung cấp reference lists trong supplementary artifact.

---

## 8.9. Bố cục ACL, anonymity và page limit

### Kiểm tra PDF thực tế

| Thuộc tính | Kết quả |
|---|---|
| Số trang | 23 |
| Page size | 595.276 × 841.89 pt |
| Paper format | A4 |
| PDF version | 1.5 |
| Metadata Author | Trống |
| Metadata Title | Trống |
| Author hiển thị | Anonymous ACL submission |
| Review line numbers | Có |
| Embedded fonts | Có trong các font đã kiểm tra |

### Page boundaries

| Nội dung | Trang PDF |
|---|---|
| Main paper | 1–8 |
| Conclusion | Trang 8, dòng PDF 564–582 |
| Limitations | Bắt đầu trang 8, dòng 583 |
| Ethical Considerations | Trang 9, dòng 604 |
| References | Bắt đầu trang 9, dòng 612, kéo dài tới trang 11 |
| Appendix A | Trang 11, dòng 821 |
| Appendix B | Trang 14 |
| Appendix C | Trang 16 |
| Appendix D | Trang 20 |
| Appendix E | Trang 20–23 |

**✓ Conclusion không tràn sang trang 9.**

**✓ A4 là khổ giấy ACL yêu cầu.** Quy định ACLPUB nêu A4 \(21\times29.7\) cm và long review paper được phép tối đa tám trang nội dung. ARR cho phép thêm phần Limitations và Ethical Considerations sau Conclusion. [ACLPUB Formatting Guidelines](https://acl-org.github.io/ACLPUB/formatting.html) và [ARR Call for Papers](https://aclrollingreview.org/cfp).

Việc Appendix A bắt đầu cùng trang kết thúc References không tự động tạo vi phạm format theo hướng dẫn hiện hành.

### Rủi ro formatting thực sự

Theo ACLPUB, text trong figures/tables cần đủ đọc khi in A4 và việc lạm dụng font nhỏ có thể gây vấn đề khi kiểm tra submission.

Các chữ 3.7–5.3 pt trong Figure 1 và Figure 4 là mối lo thực tế. Tôi chưa có cơ sở kết luận desk reject, nhưng nên sửa trước submission.

`main.tex:45–50` điều chỉnh float placement sau `\appendix`. Không thấy thay đổi margin hoặc font toàn cục để lách page limit.

### Anonymity

`main.tex:23`:

```latex
\author{Anonymous ACL submission}
```

Không thấy author identity, institution, repository URL cá nhân hoặc grant number trong PDF.

Source comments như:

- `sections/algorithm.tex:1`
- `sections/appendix.tex:46–47`
- `sections/details.tex:25,56`
- `refs.bib:1–3,92,110,146`

không xuất hiện trong compiled text nhưng chứa internal experiment paths, project-version notes hoặc ghi chú phối hợp.

**Fix:** Nếu submission phát hành anonymous source bundle, hãy loại các comment nội bộ khỏi bản release. Không có bằng chứng rằng bản PDF hiện tại đã làm lộ danh tính.

---

## 8.10. Writing, clarity và dấu hiệu AI-writing

Không thể xác định tác giả có dùng AI để viết hay không chỉ bằng phong cách văn bản. Tôi không xem những đặc điểm stylistic dưới đây là evidence of misconduct.

Tuy nhiên, có một số điểm khiến prose mang cảm giác được tối ưu hóa theo một narrative template.

| Location | Câu gốc | Vấn đề | Đề xuất |
|---|---|---|---|
| `sections/introduction.tex:15` | “What helps it find a different correct solution on the next draw?” | Rhetorical question hợp lý nhưng lặp thường xuyên | Giữ một câu hỏi chính |
| `sections/related.tex:10` | “Yet different paths can lead to the same answer.” | Đúng nhưng chưa nêu khác biệt quantitative với prior work | Nêu rõ unit of diversity |
| `sections/related.tex:13` | “Does delay still reduce coverage without this filter?” | Tạo cliffhanger ở Related Work | Đổi sang statement về experimental design |
| `sections/findings.tex:13` | “Would it help as much to explore elsewhere?” | Lặp mô thức câu hỏi | Chuyển thành explicit hypothesis |
| `sections/method.tex:4` | “Can a decoder recover alternatives without them?” | Đại từ `them` cần referent rõ | Dùng `without reference answers` |
| `sections/experiments.tex:16` | “Does reduced repetition also explain the gain across CoverageQA?” | Có thể bỏ để tiết kiệm dòng | Đưa trực tiếp vào result |
| `sections/conclusion.tex:8` | “Could a decoder also use provisional completions to decide where to explore?” | Kết thúc hơi mở khi còn nhiều limitations quan trọng | Thêm một câu tổng kết phạm vi trước future work |
| `sections/method.tex:57` | “model calls” và “sequence evaluations” | Chưa định nghĩa formal | Thêm cost definition |
| `sections/coverage.tex:22` | “Det” | Dễ được hiểu là deterministic generation | Dùng `Det-order` hoặc `TPP` |
| `sections/findings.tex:11` | “most frequent response” | Chưa rõ raw string, normalized answer hay group, có gồm wrong answers không | Ghi rõ unit |

Bản thảo đọc trôi chảy và có structure tốt. Vấn đề lớn nhất của writing là quá nhiều chi tiết quyết định interpretation được chuyển sang Appendix, trong khi main text còn khá nhiều rhetorical questions.

Theo tôi có thể thu hồi khoảng 12–20 dòng từ prose để thêm:

- Experimental identification caveat.
- Evaluation history.
- Strongest EGI comparison.
- Direct CI của eight-vs-forty.

---

# 9. Audit Related Work, Citation, Limitations & Ethics

## 9.1. Tổng quan `refs.bib`

Tôi xác nhận:

| Loại entry | Số lượng |
|---|---:|
| `@inproceedings` | 19 |
| `@misc` | 23 |
| Tổng | 42 |
| Có arXiv eprint | 41 |
| Workshop posterior URL thay cho arXiv | 1 |
| `year = 2027` | 3 |

Tỷ lệ entries đang được ghi `@inproceedings`:

\[
19/42=45.24\%.
\]

Đây là tỷ lệ loại BibTeX entry, chưa phải một phép đo chính xác tỷ lệ peer-reviewed publications vì có nhiều preprints đã có proceedings và ba bài `To appear`.

Tôi đã tìm thấy hồ sơ công khai phù hợp cho cả 41 arXiv identifiers và workshop paper còn lại ở mức title/record. Một số venue và author fields cần cập nhật như bên dưới.

Việc đối chiếu trực tiếp một số DOI qua Crossref bị HTTP 429. Tôi đã chuyển sang proceedings và ACL Anthology khi có thể. Hai DOI của COLM chưa được xác minh độc lập đầy đủ. Tôi không coi sự cố truy cập này là bằng chứng DOI sai.

---

## 9.2. Ba entries năm 2027

Đây là phần cần kiểm tra đặc biệt vì thời điểm đánh giá là cuối tháng 12/2026.

| Bib key | Location | Nội dung hiện tại | Kết quả tra cứu |
|---|---|---|---|
| `fan2026canvas` | `refs.bib:63–71` | AAAI 2027, To appear | [arXiv:2612.16437](https://arxiv.org/abs/2612.16437) ghi accepted AAAI 2027 |
| `hashemzadeh2026order` | `refs.bib:136–144` | ICLR 2027, To appear | [arXiv:2612.30508](https://arxiv.org/abs/2612.30508) ghi ICLR 2027, bản cập nhật ngày 24/12/2026 |
| `lin2026repair` | `refs.bib:207–215` | ICLR 2027, To appear | [arXiv:2612.28808](https://arxiv.org/abs/2612.28808) ghi accepted ICLR 2027 |

ICLR 2027 công bố lịch final decisions ngày 16/12/2026, vì vậy publication status tại thời điểm 28/12/2026 là hợp lý về thời gian. [ICLR 2027 Call for Papers](https://iclr.cc/Conferences/2027/CallForPapers).

**Verdict: Không có cơ sở để gọi ba entries này là citation giả hoặc future-year hallucinations.**

Tôi mới xác nhận được acceptance statements trên hồ sơ arXiv của các tác giả, chưa xác nhận độc lập toàn bộ final proceedings entries.

**Fix:**

- Giữ `To appear`.
- Giữ arXiv identifier để reviewer truy cập.
- Cập nhật conference record và page numbers khi có.
- Có thể giữ citation keys 2026 vì keys chỉ phục vụ source management, không ảnh hưởng bibliographic correctness.

---

## 9.3. Các `@misc` có venue công khai nên cập nhật

| Priority | Bib key | Location | Venue hoặc record xác minh được |
|---|---|---|---|
| P0 | `li2026daedal` | `refs.bib:92–99` | [ICLR 2026 proceedings — Beyond Fixed](https://proceedings.iclr.cc/paper_files/paper/2026/hash/940380c12da75e64351cceff4c880557-Abstract-Conference.html) |
| P0 | `ni2026flexibility` | `refs.bib:110–117` | [ICML 2026 official awards announcement](https://blog.icml.cc/2026/07/05/announcing-the-icml-2026-awards/) |
| P0 | `kim2025rainbow` | `refs.bib:155–161` | [ICLR 2026 proceedings — Rainbow Padding](https://proceedings.iclr.cc/paper_files/paper/2026/hash/203221ce5041eddbe0800cef81bfb987-Abstract-Conference.html) |
| P0 | `li2025samplesmart` | `refs.bib:316–322` | [ICLR 2026 proceedings — Sample Smart, Not Hard](https://proceedings.iclr.cc/paper_files/paper/2026/hash/da7ce04b3683b173691ecbb801f2690f-Abstract-Conference.html) |
| P0 | `xie2023selfevaluation` | `refs.bib:332–338` | [NeurIPS 2023 proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/81fde95c4dc79188a69ce5b24d63010b-Abstract-Conference.html) |
| P0 | `mudgal2024controlled` | `refs.bib:359–365` | [ICML 2024, PMLR 235, pp. 36486–36503](https://proceedings.mlr.press/v235/mudgal24a.html) |
| P1 | `wu2026taps` | `refs.bib:73–79` | Có trong [NeurIPS 2026 official program](https://neurips.cc/Downloads/2026) |
| P1 | `lamont2026odd` | `refs.bib:183–189` | Có trong [NeurIPS 2026 official program](https://neurips.cc/Downloads/2026) |
| P1 | `zhang2025verbalized` | `refs.bib:261–267` | Có trong [ICML 2026 official program](https://icml.cc/Downloads/2026) |

Nếu cập nhật cả chín mục này sau khi lấy official BibTeX, số conference-record entries có thể tăng lên khoảng \(28/42=66.7\%\).

Con số này phục vụ bibliographic hygiene. Không nên biến tỷ lệ peer-reviewed references thành thước đo khoa học chính của bài.

### Hai comment đã có thể giải quyết

`refs.bib:92`:

> “The partner's list gives ICLR 2026 as the venue; the arXiv record does not say so.”

Đã có official ICLR proceedings xác nhận DAEDAL.

`refs.bib:110`:

> “The partner's list gives ICML 2026 as the venue; the arXiv record does not say so.”

Official ICML blog xác nhận công trình Flexibility Trap.

---

## 9.4. `wu2026coverage` — workshop paper và nguy cơ novelty overlap

**Location:** `refs.bib:146–153`, `sections/related.tex:13`.

Entry hiện tại ghi:

> “Poster at the NeurIPS 2026 Workshop on Diffusion Language Models: Foundations, Efficiency, and Reasoning”

Tôi xác nhận paper xuất hiện ở mục poster số 57 trong [DiffuLM @ NeurIPS 2026 — Accepted Papers](https://7amin.github.io/diffulm-neurips2026/papers.html).

Tên tác giả trong workshop list là David **A.** Clifton, trong BibTeX là David Clifton. Đây là minor metadata difference.

### Vấn đề quan trọng hơn

`sections/related.tex:13` ghi:

> “Wu et al. find that advancing selected tokens can improve Pass@32.”

Bản tóm tắt có thể truy cập qua [PaperPulse](https://paperpulse.com.cn/authors/junchi-yu) mô tả nghiên cứu về ảnh hưởng của decoding order, parallel co-commitment và các token bị trì hoãn quá lâu.

Tôi chưa xác minh được toàn bộ PDF gốc của Wu do OpenReview challenge. Vì vậy tôi không đề nghị trích dẫn con số thực nghiệm cụ thể của họ mà chưa kiểm tra bản gốc.

Tuy nhiên, nguồn hiện có đủ cho một **novelty concern nghiêm túc**, bởi bài được review cũng sử dụng LLaDA/Dream và nghiên cứu delayed influential tokens.

**Fix bắt buộc:** Đọc và đối chiếu trực tiếp experimental setup của Wu, phân biệt:

- Pass@32 trên solution-finding tasks với distinct correct outcomes.
- One-token-per-step và multiple-token-per-step.
- Adjacent co-commitment.
- Designated token intervention với reference-derived branch intervention.
- Effect của final simultaneous decoding step.

Tác giả cần một đoạn riêng cho paper này, vượt ra ngoài một câu Related Work hiện tại.

---

## 9.5. Kiểm tra những citation liên quan trực tiếp tới novelty

### `kim2026early`

**Location:** `refs.bib:119–126`, `sections/related.tex:13`.

[Early Decisions Matter](https://arxiv.org/abs/2604.10567) nghiên cứu proximity bias và ảnh hưởng của initial unmasking position lên trajectory. Hồ sơ arXiv ghi ICML 2026 camera-ready.

**Verdict:** Citation đúng hướng.

**Concern:** Cụm “traces early commitments” quá ngắn. Nên phân biệt initial spatial unmasking với vị trí literal first output token và endpoint answer diversity.

### `wang2026unmaskedfirst`

**Location:** `refs.bib:171–180`, `sections/related.tex:13`.

[ACL Anthology record](https://aclanthology.org/2026.findings-emnlp.1456/) xác nhận Findings EMNLP 2026, pp. 30992–31012 và DOI đã ghi.

Công trình nghiên cứu entity-first trajectory trong graph-to-text generation.

**Verdict:** ✓ Metadata và claim mô tả phù hợp.

### `che2026whogetsunmasked`

**Location:** `refs.bib:128–134`, `sections/related.tex:10`.

[Che et al.](https://arxiv.org/abs/2610.24795) nghiên cứu sampler-induced bias, probability peeking và Fork-First Sampling. Cách tiếp cận của họ quyết định fork sớm, với distribution có thể kiểm soát.

**Concern:** Đây là closest conceptual ancestor của early decision intervention. Paper cần thảo luận vì sao reference-derived answer branch là generalization hoặc khác biệt khoa học với designated fork.

### `hashemzadeh2026order`

**Location:** `refs.bib:136–144`, `sections/related.tex:13`.

[Sample the Order, Not the Token](https://arxiv.org/abs/2612.30508) trình bày OSE, perturbing position ranking để tăng diversity với token sampling được giữ cố định.

**Concern:** Đây là một baseline khó bỏ qua nếu paper muốn phát biểu về accuracy–diversity frontier. Tác giả có thể có lý do hợp lý vì công trình xuất hiện rất sát thời điểm freeze ngày 24/12/2026. Nên ghi nhận concurrent work và thêm ít nhất một comparison nếu có thể.

### `olausson2026twotemp`

**Location:** `refs.bib:81–90`, `sections/related.tex:13`, `sections/appendix.tex:42`.

[Olausson et al.](https://arxiv.org/abs/2604.09921) nghiên cứu tempered confidence heuristics và interaction giữa randomness của token và position. Bài gốc có cả anchor–fork analysis.

Các \(T_{\rm pos}\) của TLC và TCT là 1 và 0.1 được xác nhận trong [paper gốc](https://arxiv.org/pdf/2604.09921).

**Verdict:** Configuration cơ bản hợp lý.

**Concern:** Related Work cần thảo luận anchor–fork degeneracy và cách paper hiện tại đo divergence từ answer sets. Tôi chưa xác minh độc lập DOI `10.52202/087202-0404` và page range qua publisher endpoint.

### `lamont2026odd`

**Location:** `refs.bib:183–189`, `sections/related.tex:7`.

[Lamont et al.](https://arxiv.org/abs/2603.04893) chủ động discourages redundant parallel generations bằng tương tác giữa samples.

**Verdict:** Bài hiện tại có lý do hợp lý để loại dependent samplers khỏi phần phân tích i.i.d.

**Concern:** Nếu đóng góp thực dụng là trả về tám alternatives cho người dùng, dependent sampling vẫn là comparator thực tế hợp lệ. Có thể đưa vào một bảng riêng, tránh áp dụng Eq. (1) cho các samples phụ thuộc.

### `li2026daedal`

**Location:** `refs.bib:93–99`, `tables/roles.tex:11`.

[DAEDAL](https://proceedings.iclr.cc/paper_files/paper/2026/hash/940380c12da75e64351cceff4c880557-Abstract-Conference.html) là variable-length denoising method.

Mô tả chỉ bằng `confidence threshold` trong Table 10 bỏ qua dynamic length expansion, là thành phần quan trọng để hiểu chi phí và behavior.

**Fix:** Ghi thêm `adaptive canvas expansion` và cấu hình min/max expansion length.

### `yang2025eoser`

**Location:** `refs.bib:55–61`, `sections/appendix.tex:42,44`.

[Yang et al.](https://arxiv.org/abs/2509.23924) thực sự giới thiệu EOS Early Rejection. Tiêu đề có cụm `Fewer Decoding Step` khớp arXiv, vì vậy tôi không coi đó là typo do tác giả bản thảo tạo ra.

Tuy nhiên [paper gốc](https://arxiv.org/pdf/2509.23924) có các experiments EOSER trong full-generation-length block setting. Bản thảo sử dụng blocks of 32 cho cả năm stochastic block decoders.

**Concern:** Released code under a particular configuration chưa chắc tương ứng với operating regime được paper gốc khuyến nghị.

**Fix:** Đối chiếu EOSER với full-block setting trên development data.

### `fortier2026convergence`

**Location:** `refs.bib:269–278`, `sections/introduction.tex:13`.

[ACL Anthology](https://aclanthology.org/2026.emnlp-main.1621/) xác nhận EMNLP 2026, pp. 36846–36865 và DOI.

Claim:

> “Some similarities are already present in base models”

phù hợp với hướng của nghiên cứu gốc.

**Verdict:** ✓ Không phát hiện misattribution.

### `jeon2026lcr` — Citation pointer có khả năng sai trực tiếp

**Location:** `sections/appendix.tex:42`, `refs.bib:101–107`.

> “Our implementation of EGI follows Algorithm 1 of Jeon et al.”

Tôi kiểm tra [PDF của Jeon et al.](https://arxiv.org/pdf/2609.34509) và [HTML arXiv](https://arxiv.org/html/2609.34509v1). EGI được mô tả ở **Section 6.2**, gồm highest-entropy initial position, initial \(T=0.9\), later \(T=0.6\).

Tôi không tìm thấy `Algorithm 1` trong hai phiên bản này.

**✗ Có khả năng cao đây là lỗi cross-document pointer.**

Ngoài ra, paper gốc báo length/block 256/32 cho comparison ở Figure 3. Manuscript hiện tại tự triển khai EGI theo protocol short-output khác.

**Fix:** Thay bằng:

> We implement EGI following Section 6.2 of Jeon et al., adapting the generation length, block schedule, and nucleus truncation to our evaluation protocol.

Cần kiểm tra lại nếu tác giả đang dùng một phiên bản khác có Algorithm 1.

---

## 9.6. Các vấn đề author list và DOI

### Artificial Hivemind

**Location:** `refs.bib:218–228`.

Source đã có comment:

> “Crossref lists nine authors for the proceedings version, without Alon Albalak; the arXiv record has ten.”

Tôi xác nhận discrepancy này qua hai record:

- [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/754d5a526a5ee5a47220664a0eb92751-Abstract-Datasets_and_Benchmarks_Track.html) hiển thị chín tác giả.
- [arXiv:2510.22954](https://arxiv.org/abs/2510.22954) có Alon Albalak trong danh sách mười tác giả.

Tôi không truy cập được published PDF trực tiếp để xác định definitive author list.

**Fix:** Kiểm tra publisher PDF và official BibTeX trước khi sửa. Không tự động xóa tên tác giả chỉ dựa trên một metadata source.

### SimpleStrat

**Location:** `refs.bib:249–259`.

[NeurIPS 2025 record](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a99cbe298888dc87029faa80eb10d2b9-Abstract-Conference.html) xác nhận Alexander Shypula ở vị trí thứ ba.

**✓ `refs.bib` đang dùng đúng proceedings author list.**

### M3-Embedding

**Location:** `refs.bib:384–391`.

[ACL Anthology](https://aclanthology.org/2024.findings-acl.137/) xác nhận `Jianlyu Chen`, dù arXiv có cách Latin hóa khác.

**✓ Giữ nguyên spelling hiện tại.**

### Các DOI xác minh được qua nguồn chính thức

Gồm:

- [Sahoo et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb0b13cc515724ab8015bc978fdde0ad-Abstract.html).
- [Nie et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html).
- [Wang & Zhou, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7a8e7fd295aa04eac4b470ae27f8785c-Abstract-Conference.html).
- [FUDGE, NAACL 2021](https://aclanthology.org/2021.naacl-main.276/).
- Các ACL Anthology records của Wang, Fortier và Chen nêu trên.

Tôi chưa xác nhận đầy đủ publisher DOI metadata của NoveltyBench và A Tale of Two Temperatures. [NoveltyBench arXiv](https://arxiv.org/abs/2504.05228) và [Olausson et al. arXiv](https://arxiv.org/abs/2604.09921) đều có hồ sơ công khai tương ứng.

---

## 9.7. CoverageQA nguồn gốc và split

**Location:** `sections/coverage.tex:7`, `refs.bib:250–259`.

Tổng:

\[
50+95=145.
\]

Bản proceedings của SimpleStrat mô tả phần CoverageQA-Wikipedia có 145 questions. [SimpleStrat — NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/a99cbe298888dc87029faa80eb10d2b9-Paper-Conference.pdf).

Đây là điểm đáng lưu ý vì một phiên bản [arXiv cũ](https://arxiv.org/pdf/2410.09038) mô tả 105 questions.

**✓ Không nên kết luận 145 là sai dựa trên arXiv cũ.**

Tuy nhiên, manuscript nên nói rõ:

- CoverageQA-Wikipedia hay CoverageQA-Curated.
- Release version.
- Vì sao tách 50/95.
- Phương pháp tạo split.
- Có chỉnh sửa answer lists hoặc aliases so với release hay không.
- Tại sao evaluation có seven single-answer questions.

Điều cuối đặc biệt đáng chú ý vì motivation của benchmark là multiple valid answers.

---

## 9.8. Công trình liên quan trực tiếp còn thiếu

### P0 — Yeom et al., *Answer First, Reason Later*

[Answer First, Reason Later: When Commitment Order Costs Accuracy in Diffusion Language Models](https://arxiv.org/abs/2608.05687), tháng 8/2026.

Công trình này sử dụng controlled commitment timing, so sánh answer-position delay với reasoning-position delay, gồm cả LLaDA và Dream.

Đây là prior work rất gần về **experimental identification**. Bài của Yeom et al. còn cho thấy một số trường hợp delaying answer position có thể có lợi trên reasoning tasks.

**Nên đưa vào `sections/related.tex:13` và thảo luận ở `sections/limitations.tex:7`.**

### P1 — Xu & Bouyarmane, *Reveal Policies in Diffusion Language Models*

[arXiv:2612.37904](https://arxiv.org/abs/2612.37904), ngày 22/12/2026.

Công trình phân tích relation giữa reveal policy, conditional incompatibility và final-answer distributions.

Nó cung cấp theoretical context cho câu hỏi tại sao thay đổi order có thể tạo ra phân phối đáp án khác nhau ngay cả khi model parameters cố định.

Xuất hiện rất gần ngày khóa decoder, vì vậy omission có thể hiểu được. Tuy nhiên, paper sẽ được hưởng lợi khi bổ sung.

### P1 — DiSE

[Efficient Self-Evaluation for Diffusion Language Models via Sequence Regeneration](https://arxiv.org/abs/2603.02760).

Đây là alternative self-evaluation strategy tận dụng regeneration probability trong diffusion LM. Có thể dùng làm verifier baseline hoặc ít nhất cần xuất hiện trong Related Work.

### P1 — Diversity-preserving SMC

[Keep the Lineages Alive: Diversity-Preserving SMC for Diffusion LLM Decoding](https://arxiv.org/abs/2610.25932).

Liên quan trực tiếp tới exploration–verification balance, duplicated high-reward trajectories và việc giữ nhiều candidate lineages.

Phương pháp này thuộc dependent generation regime. Nên đặt ở phần related methods ngoài phạm vi i.i.d. analysis.

### P1 — Re-evaluating confidence remasking

[Re-evaluating Confidence Remasking in Masked Diffusion Language Models](https://arxiv.org/abs/2606.12232).

Công trình có liên quan tới compute Pareto frontier, block lengths và diversity under stochastic decoding. Đây là nguồn hỗ trợ cho yêu cầu kiểm soát implementation confounds.

---

## 9.9. Limitations

**Location:** `sections/limitations.tex:3–10`.

Các hạn chế đã thừa nhận tương đối tốt:

- Short English answers.
- Hai model families.
- Tokenizer/spelling dependence.
- Explicit-prefix bias.
- Ít câu có long prefixes.
- Timing là combined intervention.
- Verifier mistakes có thể suppress correct answers.
- SVP gain chủ yếu do usable pairs.

Tuy nhiên, còn thiếu một số hạn chế quan trọng cần đưa từ Appendix vào Limitations.

| Hạn chế | Bằng chứng đã có trong paper |
|---|---|
| Evaluation reuse trước khi freeze final decoder | `sections/details.tex:23` |
| 47/95 high answer overlap | `sections/appendix.tex:104` |
| Development data có 120 generated questions chưa được manual validation | `sections/details.tex:18` |
| Diagnostic answer lists thiếu independent validation | `sections/appendix.tex:10` |
| Candidate-list shortcut có thể cạnh tranh với full decoder | `sections/appendix.tex:94` |
| Dream không đạt strict-format threshold | `sections/appendix.tex:133` |
| Base accuracy preservation chưa được chứng minh | `sections/experiments.tex:32` |
| Runtime cao hơn baselines trên closed QA | `sections/experiments.tex:80` |
| Limited judge sample và partial post hoc analysis | `sections/appendix.tex:129` |

Tôi khuyên thêm khoảng 150–220 từ vào Limitations, vì phần này không tính vào tám trang nội dung chính.

---

## 9.10. Ethics, anonymity và AI-use disclosure

**Location:** `sections/limitations.tex:12–14`, `sections/details.tex:18`, `sections/appendix.tex:129`.

> “Verification can reinforce this pattern if the model systematically discounts unfamiliar names.”

Đây là một ethical concern phù hợp với nghiên cứu. Tuy nhiên, bài còn có thể bổ sung:

- Việc tăng coverage của incorrect answers có thể tăng misinformation exposure.
- Answer-list completeness có thể ưu tiên entities nổi tiếng hoặc dominant English spellings.
- Self-verification có thể reinforce shared cultural and geographical biases.
- Commercial LLM judges có thể thay đổi theo snapshot.
- Cần nêu dataset usage terms và việc xử lý prompts nếu có gửi sang third-party judge services.

Tôi không thấy bằng chứng đủ để yêu cầu in-depth ethics review.

Về AI writing assistance, ARR yêu cầu disclosure phù hợp trong Responsible NLP Checklist cho các hình thức sử dụng generative AI thuộc phạm vi quy định. Việc sử dụng LLM để sinh development data và chấm chất lượng cần được documented rõ như một thành phần phương pháp. Không thể suy ra checklist có thiếu hay không từ PDF này. [ARR Call for Papers — AI policy](https://aclrollingreview.org/cfp).

---

# 10. Câu hỏi rebuttal, chấm điểm A* và lộ trình sửa

## 10.1. Tám câu hỏi rebuttal có thể thay đổi quyết định

### Q1. Branch point hay explicit prefix?

Trong 18/18 late-branch Dream questions được đưa vào contrast chính, người dùng đã chỉ định prefix. Tác giả có thể cung cấp một evaluation mới với naturally shared prefixes và không có explicit prefix constraints, đồng thời match \(G\), answer length và domain không?

**Điều có thể nâng điểm:** Effect vẫn dương rõ, CI loại zero, và branch-aware intervention vượt first-free-position baseline.

### Q2. Kết quả có còn mạnh trên genuinely fresh test data?

Khoảng 90.7% và 83.3% matched gain theo subgroup means đến từ higher-overlap questions. Phương pháp có duy trì improvement trên một benchmark mới được xây dựng sau khi freeze decoder, với answer vocabulary và topic tách khỏi development data không?

**Điều có thể nâng điểm:** Fewer-repeat advantage vẫn tồn tại trên clean split, kể cả khi kiểm soát \(G_i\).

### Q3. Tại sao cần chạy full diffusion continuation trên CoverageQA?

Candidate-list shortcut dự đoán 63.80/1.89 và 67.98/2.25, gần bằng hoặc hơn full decoder ở một vài metrics. Tác giả có thể chạy actual `ListSample` với cùng stop behavior và đo latency, Acc, R@8, #Ans không?

**Điều có thể nâng điểm:** Full continuation có một lợi ích xác định trên multiword hoặc unseen-answer tasks, hoặc tác giả định vị shortcut thành một phương pháp bổ sung có giá trị.

### Q4. First position có thực sự đặc biệt sau khi controls được cân bằng?

Checked EGI và checked first-token + Det không khác rõ về coverage. Với cùng \(T,\beta,V\)-construction, budget, continuation và EOS policy, lợi ích causal của vị trí một so với highest entropy hay random eligible position là bao nhiêu?

**Điều có thể nâng điểm:** Phân lập được interaction giữa choice of position và verification.

### Q5. Last-step drop đến từ yếu tố nào?

Trong forced-step 31 vs 32, phần nào của effect đến từ altered first-token distribution, phần nào từ khả năng continuation được cập nhật, và phần nào từ adjacent co-commitment? Có thể replay cùng opening và giữ cố định các token remaining không?

**Điều có thể nâng điểm:** Controlled decomposition cho thấy một cơ chế có thể kiểm tra và tái sử dụng trên nhiều sampler.

### Q6. Tại sao SRD deterministic lại thay đổi kết quả?

Hai SRD evaluations tương ứng 64/95 và 62/95 correct questions. Chính xác yếu tố nào thay đổi giữa các runs? Những phương pháp khác có chịu cùng implementation revision hoặc scoring revision không?

**Điều có thể nâng điểm:** Cung cấp reproducible audit trail và rerun thống nhất.

### Q7. Verification có làm biến mất valid low-frequency answers không?

Tác giả có thể báo false-negative rate theo candidate rank, answer frequency và category, cùng independent human audit cho các đáp án bị verifier suppress mạnh không?

**Điều có thể nâng điểm:** Accuracy improvement được duy trì mà không tạo ra systematic long-tail suppression quá lớn.

### Q8. Đóng góp còn lại so với Che, Jeon, Wu, Prism và OSE là gì?

Sau khi kiểm soát fork-first selection, entropy-first exploration, self-verification và order-space sampling, thành phần nào tạo ra insight hoặc performance gain chưa có trong prior work?

**Điều có thể nâng điểm:** Một novelty matrix cùng ít nhất hai closely matched baselines, và một analysis cho thấy branch-point hypothesis dự đoán được kết quả ngoài benchmark được dùng để phát triển nó.

---

## 10.2. Chấm điểm theo ARR

Tôi sử dụng mô tả của [ARR Review Form](https://aclrollingreview.org/reviewform). `Clarity` được chấm bổ sung theo yêu cầu của bạn vì đây không phải một trường numeric độc lập trong phiên bản form hiện hành.

| Tiêu chí | Điểm /5 | Lý do |
|---|---:|---|
| **Soundness** | **2.5** | Các công thức chính đúng, statistical protocol tương đối tốt, nhưng confounding và adaptive reuse ảnh hưởng các claim trung tâm |
| **Excitement / Novelty** | **3.5** | Branch-point reversal hấp dẫn, method overlap nhiều với concurrent work |
| **Clarity** | **4.0** | Narrative rõ, có examples tốt, một số implementation details quan trọng nằm quá sâu trong Appendix |
| **Reproducibility** | **3.0** | Nhiều thông số và prompts đã có, nhưng còn thiếu split IDs, references, precise continuation implementation và giải trình SRD |
| **Overall** | **2.5** | Borderline Findings, cần substantial revision trước Main |
| **Confidence** | **4.0** | Đã kiểm tra toàn bộ manuscript và nhiều phép tính độc lập, chưa có raw data hoặc full experimental code |

### Verdict theo venue

| Venue | Điểm đánh giá | Verdict |
|---|---:|---|
| ACL Main | 2.5/5 | **Weak Reject** |
| ACL Findings | 2.5/5 | **Borderline** |
| NeurIPS | 4/10 | **Weak Reject** |
| ICML | 4/10 | **Weak Reject** |

Điểm NeurIPS/ICML là quy đổi đánh giá chuyên môn theo thang 10 được yêu cầu, không phải phép chuyển đổi tuyến tính chính thức giữa các conference forms.

Tôi chưa cho `Strong Reject` vì:

- Không thấy major mathematical invalidity.
- Không thấy fabrication evidence.
- Core interaction có tín hiệu định lượng đáng kể.
- Có nhiều meaningful controls.
- Các tác giả đã disclosure phần lớn limitations và unfavorable comparisons.

Tôi cũng chưa cho `Weak Accept` vì các vấn đề còn lại tác động trực tiếp tới interpretation và significance, vượt khỏi mức bổ sung minor details trong rebuttal.

---

## 10.3. Top 5 Kill-Shots có thể khiến bài bị Reject

| Thứ tự | Kill-shot | Bằng chứng quyết định |
|---:|---|---|
| **1** | **Late branch gần như đồng nhất với explicit-prefix constraint** | 18/19 LLaDA, 18/18 Dream, Table 17 |
| **2** | **Phần lớn matched improvement tập trung ở nhóm answer overlap cao** | Khoảng 91% và 83% tổng weighted gain, Table 15 |
| **3** | **List-only shortcut tái tạo gần hết full decoder với potential cost thấp hơn đáng kể** | Table 2, `appendix.tex:94` |
| **4** | **Novelty overlap với Fork-First, EGI, Prism, REFT và OSE** | `related.tex:10–16` và các paper công khai |
| **5** | **Implementation và evaluation reproducibility chưa đóng kín** | SRD thay đổi 2.11 pp, Dream Base có khả năng thiếu một candidate list, continuation rule chưa đầy đủ |

Trong số này, **F1 và F2 quan trọng nhất cho ACL**. **F3 và F4 đặc biệt nguy hiểm cho NeurIPS/ICML**.

---

## 10.4. Điều kiện để nâng lên Clear Accept

### Mức ACL Findings — khoảng 3.0–3.5/5

Tôi có thể nâng bài tới Findings nếu tác giả:

1. Thu hẹp claim về branch-point mechanism hoặc bổ sung natural-prefix controls.
2. Cung cấp evaluated `ListSample` baseline.
3. Giải trình SRD discrepancy và Dream Base denominator.
4. Công bố anonymous implementation, data splits và diagnostic answer lists.
5. Cập nhật closest related work và điều chỉnh novelty claims.
6. Báo paired CI cho eight-vs-forty.
7. Đưa test-history caveat và overlap analysis vào main paper.

Không nhất thiết cần thêm nhiều model families nếu paper được định vị rõ là controlled analysis của hai families cụ thể.

### Mức ACL Main — khoảng 4.0/5

Cần thêm các kết quả sau:

- Fresh evaluation trên một answer-diverse benchmark không bị adaptive reuse.
- Branch-point reversal ngoài explicit constrained-prefix setting.
- Timing decomposition kiểm soát continuation dependency.
- Strong verifier-matched baselines và OSE/REFT-style comparisons.
- Human-validated audit của answer scoring.
- Một quality–latency frontier thực tế.

Kết quả không nhất thiết phải đánh bại mọi baseline trên mọi metric. Bài cần chứng minh một insight mới, có predictive value và bền vững qua các controls quan trọng.

### Mức ACL Main Oral / Outstanding consideration — khoảng 4.5–5/5

Cần một bước tiến lớn hơn về scientific contribution.

Tôi thấy hai hướng có tiềm năng.

**Hướng A — General branch-point policy**

Từ provisional completions, suy ra vị trí divergence mà không cần gold references, sau đó chọn vị trí exploration thích hợp.

Điều kiện quan trọng là policy phải được khóa trước evaluation và outperform literal-first, entropy-first, random và first-free baselines trên cả immediate và naturally late branches.

**Hướng B — General mechanistic theory of delayed commitment**

Xây dựng một đại lượng có thể dự đoán:

\[
\Delta D_K(j,t)
\]

theo branch structure, commitment time, residual context và khả năng future tokens được cập nhật.

Sau đó kiểm tra prediction trên nhiều model families, parallelism schedules và task classes.

Một trong hai hướng này, nếu thành công, sẽ giúp paper vượt khỏi phạm vi một short-answer decoding heuristic.

---

## 10.5. Action Plan P0 — Bắt buộc trước khi submit

| ID | Việc cần làm | File / bảng / hình | Tiêu chí hoàn thành |
|---|---|---|---|
| P0.1 | Bổ sung natural-prefix diagnostic hoặc thu hẹp claim | `sections/abstract.tex`, `findings.tex`, `appendix.tex`, `tables/items.tex`, Figure 2 | Phân biệt branch point với explicit prefix |
| P0.2 | Tạo fresh evaluation hoặc grouped held-out analysis | `sections/details.tex:18–26`, `appendix.tex:102–107`, `tables/overlap.tex` | Có bằng chứng vượt ra ngoài evaluation đã sử dụng trong development |
| P0.3 | Thực nghiệm actual ListSample | `sections/experiments.tex:45–47`, `tables/steps.tex`, `tables/cost.tex` | Có sampled metrics và latency thực |
| P0.4 | Giải trình SRD discrepancy | `tables/main.tex`, `criteria.tex`, `sections/appendix.tex:120` | Xác định lý do 64/95 → 62/95 |
| P0.5 | Báo candidate-list eligibility | `tables/list.tex`, `sections/appendix.tex:94` | Nêu rõ denominator 94/95 hoặc giải thích khác |
| P0.6 | Bổ sung M3 và LFstart2 results liên quan prespecified tests | `tables/criteria.tex`, `sections/appendix.tex:59` | Reviewer tái tạo được T4–T7 |
| P0.7 | Viết lại Algorithm 1 | `sections/algorithm.tex`, `sections/details.tex:39–46` | Pseudocode xác định duy nhất budget, routing và continuation |
| P0.8 | Bổ sung paired uncertainty cho headline | `sections/experiments.tex:18`, Figure 6 | Có \(D_8^{OF}-D_{40}^{Det}\) với CI |
| P0.9 | Cập nhật các venue đã xác minh và EGI pointer | `refs.bib`, `sections/related.tex`, `appendix.tex:42` | Không còn stale venue comments hoặc incorrect pointer |
| P0.10 | Sửa Figure 3 | `fig_method`, `sections/method.tex:11,42` | Giải thích 89% mass, temperature và verifier score |
| P0.11 | Cập nhật Limitations | `sections/limitations.tex` | Disclosure adaptive reuse, overlap, compliance failure và runtime |
| P0.12 | Chuẩn bị anonymous artifact | Supplementary source, configs, outputs | Có split IDs, gold lists, scoring code, versioned configs, per-question results |

---

## 10.6. Action Plan P1 — Nâng điểm khoa học

| ID | Thí nghiệm / phân tích | File liên quan |
|---|---|---|
| P1.1 | Position × verification factorial | `sections/experiments.tex:56–68`, Tables 2, 6 |
| P1.2 | State replay và controlled timing decomposition | `sections/findings.tex:33–46`, Figure 2 |
| P1.3 | Alias robustness và tokenizer-context sensitivity | `sections/appendix.tex:7`, Table 17 |
| P1.4 | REFT, OSE, Fork-First và simple verifier baselines | `sections/related.tex`, `experiments.tex`, Tables 1, 10 |
| P1.5 | Human validation cho scorer và verifier false negatives | `sections/appendix.tex:39,137`, Table 8 |
| P1.6 | Hierarchical hoặc clustered bootstrap | `sections/appendix.tex:59–74` |
| P1.7 | Prospective per-question list predictions | Figure 5, `sections/appendix.tex:125` |
| P1.8 | Accuracy–coverage–latency frontier | `tables/cost.tex`, `trade.tex` |
| P1.9 | Open-ended continuation ablation | `sections/experiments.tex:73–77`, Table 7 |
| P1.10 | Reference-based multiword split và verifiable long outputs | `sections/appendix.tex:96`, Section 6.5 |
| P1.11 | Coverage derivative theo \(\beta\) | `sections/details.tex:31–37` |
| P1.12 | Generalization trên additional mDLM family nếu feasible | Table 16, Section 6 |

---

## 10.7. Action Plan P2 — Polish trình bày

| File / hình | Sửa đổi |
|---|---|
| `sections/abstract.tex` | Thêm sample size, actual coverage means và named comparator |
| `sections/introduction.tex` | Giảm rhetorical questions, làm rõ novelty hierarchy |
| `sections/related.tex` | Thêm structured comparison, đặc biệt Wu, Che, Prism, Jeon, Yeom |
| `sections/coverage.tex` | Formalize metrics, \(D_2\) và marginal coverage |
| `sections/findings.tex` | Phân biệt natural Det, forced step 32 và trace decoder |
| `sections/method.tex` | Làm rõ conditional \(q(v)\), fallback, clipping và normalization |
| `sections/experiments.tex` | Tách primary analysis khỏi exploratory results |
| `sections/conclusion.tex` | Kết luận với phạm vi evidence cụ thể |
| `fig_teaser` | Tăng font phụ, bỏ atomic numbers nếu cần |
| `fig_first_token` | CI, enlarged final steps, cảnh báo \(n\le3\) |
| `fig_method` | Correct probability labels và transformation diagram |
| `fig_story` | Tăng kích thước, giảm overlapping labels, thêm pp |
| `fig_predicted` | Phân biệt prospective/retrospective và ghi MAE |
| `fig_more_drafts` | Thêm uncertainty, log-axis label, direct contrast |
| `tables/main.tex` | Tách subgroup header theo datasets |
| `tables/paired.tex` | Ghi rõ unadjusted CI và Holm significance |
| `refs.bib` | Đồng nhất records với proceedings, kiểm tra author variants và DOI còn tồn đọng |

---

# Kết luận của Area Chair

**Recommendation: Weak Reject cho ACL Main, Borderline cho Findings.**

Bản thảo có một empirical result đáng chú ý. Việc di chuyển exploration từ token một sang token hai tạo ra hai hiệu ứng trái dấu tùy theo cấu trúc reference answers, và tín hiệu này vẫn còn sau khi match correct-draft counts. Tôi đã kiểm tra độc lập các contrast từ Table 17 và xác nhận cả magnitude lẫn độ ổn định trên bộ diagnostic hiện có.

Các phép tính chính xác, phân tích matching, disclosure kết quả bất lợi và hệ thống ablations là những điểm mạnh thực chất. Không có dấu hiệu cho thấy paper cần bị loại vì lỗi LaTeX, vượt giới hạn trang hoặc sai công thức expected coverage.

Vấn đề quyết định là **khoảng cách giữa độ chắc chắn của kết quả đo được và độ rộng của kết luận khoa học**.

Gần như toàn bộ late-branch evidence hiện đến từ prompts đã quy định sẵn prefix. Phần lớn matched improvement trên CoverageQA đến từ subgroup có answer overlap cao với development data. Một list-only implementation đơn giản hơn có khả năng tái tạo kết quả chính với chi phí thấp hơn nhiều. Các công trình rất gần xuất hiện trong năm 2026 cũng làm tăng yêu cầu về novelty controls.

Nếu chỉ có ngân sách để thực hiện ba cải tiến, tôi sẽ chọn theo thứ tự:

1. **Một diagnostic benchmark tách natural branch points khỏi explicit prefix constraints.**
2. **Một fresh evaluation sau khi khóa toàn bộ phương pháp, với answer overlap được kiểm soát.**
3. **Actual ListSample cùng verifier-matched EGI và latency comparison.**

Ba kết quả này có khả năng thay đổi quyết định acceptance nhiều hơn việc thêm hàng loạt baseline xa, tăng số lượng biểu đồ hoặc tiếp tục tinh chỉnh cách viết.

**Paper có tiềm năng ACL Main sau một vòng substantial revision. Phiên bản hiện tại chưa đạt mức clear accept.**