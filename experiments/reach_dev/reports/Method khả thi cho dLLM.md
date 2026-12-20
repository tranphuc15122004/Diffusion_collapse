# Đo trần trước, rồi mới ghép nhiễu

**Khuyến nghị: viết một bài phân tích cho theme track, không viết bài "phương pháp mới thắng baseline". Dùng ghép nhiễu giữ nguyên luật sinh làm phương pháp nhỏ, có định lý, bên trong bài.** Với bằng chứng hiện có, không lựa chọn nào đủ mạnh để chắc chắn ra bài trước hạn ARR ngày 4/1/2027 ([ACL 2027](https://2027.aclweb.org/)). Bản stratified đã cài đặt **chưa có bảo đảm cho đầu ra cuối** và cần sửa trước khi chạy. Kể cả khi sửa đúng, trên sampler Det mọi cách ghép giữ nguyên luật chỉ thêm được tối đa khoảng **0,07 nhóm đúng mỗi câu** (đo trên DEV của chúng ta). Con số này nhỏ hơn mức mà thiết kế 50 câu × 2 seed phát hiện được (khoảng 0,13). Vì vậy `strat − iid` không nên là kết quả chính. Câu hỏi đáng viết là: trong phần đa dạng mà các sampler dLLM tăng được, bao nhiêu là miễn phí và bao nhiêu phải trả bằng cách đổi luật sinh, tức đổi cả độ đúng.

## Bảo đảm chỉ đúng khi mỗi batch có đúng một số ngẫu nhiên được phân tầng

`run.py` phân tầng độc lập ở **mọi** cặp (bước, vị trí), tức là lấy mẫu Latin hypercube ([run.py](../strat/run.py)). Bất đẳng thức ghi trong [PREREG](../strat/PREREG.md) đúng khi 8 lượt còn chung trạng thái. Nó không kéo dài tới câu trả lời cuối.

Phản ví dụ với K=2 như sau. Token đầu là a hoặc b, mỗi loại xác suất 0,5. Sau a, lượt đúng nếu số ngẫu nhiên thứ hai rơi vào nửa dưới. Sau b, đúng nếu rơi vào nửa trên. Mỗi lượt đúng với p=0,5, nên i.i.d. cho P(ít nhất một lượt đúng)=0,75. Phân tầng cả hai tọa độ luôn đưa hai lượt vào hai nhánh khác nhau. Sau đó cả hai cùng đúng hoặc cùng sai, nên xác suất này chỉ còn **0,5**. `test_local.py` chỉ kiểm tra một bước nên không thấy lỗi.

Cách sửa cho một định lý mạnh hơn hẳn. Giả sử 8 lượt dùng cùng một luật giải mã, mỗi lượt chỉ xem lịch sử của chính nó. Chỉ **một** số U của mỗi lượt được phân tầng giữa 8 lượt, mọi nhiễu khác i.i.d. và độc lập. Khi đó với **mọi** sự kiện A trên đầu ra cuối, P(có lượt rơi vào A) ≥ 1−(1−p)^8. Chứng minh: đặt f(u)=P(A | U=u) và p_i là trung bình của f trên tầng i, trung bình các p_i bằng p. Xác suất trượt cả 8 là ∏(1−p_i) ≤ (1−p)^8 theo AM-GM. Lấy A là "trả lời đúng thuộc nhóm g" rồi cộng theo g, ta được **số nhóm đúng khác nhau kỳ vọng không thấp hơn i.i.d.**, còn độ đúng từng lượt giữ nguyên. Không có hằng số nào phải chỉnh. Đây là lập luận cổ điển của lấy mẫu phân tầng và do chúng ta tự suy ra, không nên trình bày như toán mới.

Có hai cách cài đặt. Cách đơn giản là chỉ phân tầng token tại vị trí 0 khi mở nó ở bước 0. Cách tổng quát là mã số học: mỗi lượt giữ một U, co giãn lại sau mỗi token được ghi, và thay bằng nhiễu độc lập mới khi cạn độ chính xác. Cách này tự dồn tính phân tầng vào các quyết định không chắc chắn đầu tiên, nên không cần chọn bước. Kỹ thuật này đã có cho mô hình tự hồi quy ([Vilnis và cộng sự](https://arxiv.org/abs/2210.15458), [QuasiMoTTo](https://arxiv.org/abs/2607.01179)). Các lượt tìm kiếm của chúng ta chưa thấy ai áp dụng nó để tăng độ phủ ở dLLM. Điều đó chưa chứng minh tính mới, và đây là phép chuyển khá trực tiếp.

## Phần miễn phí nhỏ hơn phần đổi luật

Với sampler giữ nguyên luật từng lượt, xác suất thấy nhóm g trong K lượt không vượt quá min(1, K·p_g) ([QuasiMoTTo, Định lý 2](https://arxiv.org/abs/2607.01179); [Self-Repulsion, Mệnh đề 4](https://arxiv.org/abs/2609.39560)). Chúng ta ước lượng p_g từ các lượt đã lưu trong `colab_runs` (30 câu DEV, 6 seed, 48 lượt mỗi câu):

| Sampler nền | Độ đúng | Nhóm đúng khác nhau @8, i.i.d. | Mức tăng tối đa do ghép (CI 95% theo câu) |
|---|---:|---:|---:|
| Det | 70,8% | 1,17 | **+0,07** [0,02; 0,14] |
| TLC10 | 64,0% | 1,52 | +0,14 [0,08; 0,22] |
| EGI | 51,7% | 1,49 | +0,22 [0,13; 0,32] |

Đổi Det sang TLC10 tăng **0,36 nhóm**, gấp khoảng năm lần trần ghép của Det, nhưng mất độ đúng. Đây là câu chuyện đáng kể cho theme track. Cần lưu ý ba điều. Đây là ước lượng cắm trực tiếp trên tập đã dùng nhiều lần. TLC10 và EGI trong các tệp cục bộ thấp hơn khoảng 2 điểm độ đúng so với [bảng sáu seed](../lf_research/ca_six_summary.csv) (66,4% và 53,9%), trong khi Det khớp. Chênh lệch này phải được truy ra trước khi đưa số vào bài. Trần cũng chỉ là cận trên; stratified trong AR thường đạt ít hơn lattice ([QuasiMoTTo](https://arxiv.org/html/2607.01179)), còn mức đạt được trên dLLM chưa ai đo.

Công suất thống kê quyết định thiết kế. Từ phương sai giữa các seed, mức chênh nhỏ nhất phát hiện được (công suất 80%, hai phía 5%, coi hai nhánh độc lập) như sau:

| Sampler nền | 50 câu × 2 seed | 95 câu × 2 seed | 95 câu × 4 seed | Trần |
|---|---:|---:|---:|---:|
| Det | 0,127 | 0,092 | 0,065 | 0,072 |
| TLC10 | 0,222 | 0,161 | 0,114 | 0,142 |
| EGI | 0,210 | 0,153 | 0,108 | 0,215 |

Det gần như không có cửa. TLC10 cần 4 seed và phải đạt khoảng 80% trần. EGI có cửa với 2 seed nếu đạt khoảng 70% trần, nhưng nền này đúng ít. Phân bố p_g trên test và khi mở vị trí đáp án trước có thể khác, nên phải đo trần i.i.d. trước rồi mới khóa giả thuyết.

## Bốn lựa chọn, xếp theo khả năng bảo vệ trước phản biện

| Hạng | Lựa chọn | Thí nghiệm cần trong 15 ngày | Điều kiện loại bỏ |
|---|---|---|---|
| 1 | **Phân tích: đa dạng miễn phí so với đổi luật**, kèm định lý và bài học lặp seed | Tính trần cho mọi nhánh đã lưu (CPU, không tốn GPU). Trên test_unseen 95: i.i.d. và ghép, nền Det và một nền entropy cao, 2 seed. Thêm ít nhất một model hoặc bộ dữ liệu thứ hai | Không kịp trục thứ hai. Hoặc trần trên test và trục thứ hai cho kết luận ngược nhau mà không giải thích được |
| 2 | **Phương pháp: ghép giữ nguyên luật bằng một U hoặc mã số học** | Test 95 × 4 seed trên nền chọn trước, so với i.i.d. cùng luật; thêm Self-Repulsion làm đối chứng đổi luật | Trần trên val nhỏ hơn mức phát hiện được; lợi ích đo được dưới một nửa trần; phản biện xem là chuyển thẳng arithmetic sampling |
| 3 | **Mở vị trí đáp án ở một bước cố định** (không tín hiệu) | Khóa bước ngay bây giờ, chạy xác nhận trên test với Det, TLC10, EGI, 2–4 seed, cổng độ đúng −3 điểm | Trượt cổng độ đúng; không hơn TLC10; bước 0 khác hành vi bước 7 |
| 4 | **Luật thích nghi (GuardFloor hoặc repulsion mới)** | Không nên chạy | Đã bị loại |

Lựa chọn 1 đứng đầu vì nó còn giá trị khi ghép nhiễu cho kết quả gần bằng không: đó chính là điều trần dự báo. Theme track có chủ đề đo lường và giảm thiểu đồng nhất hóa, và ACL nhận kết quả âm ([CFP](https://2027.aclweb.org/calls/main/)). ARR yêu cầu phản biện không coi đơn giản là điểm yếu ([hướng dẫn](https://aclrollingreview.org/reviewerguidelines)). Vật liệu mạnh nhất chúng ta đã có là bài học lặp seed: trong 22 bản GuardFloor được chọn, **không bản nào giữ được ưu thế equal-hit so với EGI khi bỏ seed sàng lọc**, và GuardFloor trượt ngưỡng độ đúng trên sáu seed, cận dưới −4,17 so với −3 ([báo cáo nội bộ](../lf_research/correctness_aware_coverage.md)). Rủi ro của lựa chọn 1 vẫn lớn: trần và ghép nhiễu đã được hai bài nêu trên bàn tới, và một kết quả âm trên một model, một dataset rất dễ bị bác vì phạm vi hẹp.

Lựa chọn 3 có bằng chứng sơ bộ: trên seed dùng để chỉnh, đổi vị trí đầu đáp án vào ở bước 7 phủ bằng hoặc hơn luật thích nghi. Đây là phân tích hậu nghiệm, và "bước 7" là một hằng số đã chọn sau khi nhìn kết quả. Nhánh `head` đang cài mở ở bước 0, chưa phải luật đó. Các công trình gần đã khai thác thứ tự mở ([EGI](https://arxiv.org/abs/2609.34509), [TLC](https://arxiv.org/abs/2604.09921)), và chốt đáp án sớm làm giảm độ đúng ở bài toán suy luận ([Answer First](https://arxiv.org/html/2608.05687)). Repulsion giữa các lượt cũng đã có [Self-Repulsion](https://arxiv.org/abs/2609.39560) và [ODD](https://arxiv.org/abs/2603.04893).

## Kế hoạch 15 ngày và 6,5 đơn vị tính toán

Ngày 20–21/12, **trước mọi lượt sinh**, sửa PREREG: thay phân tầng mọi tọa độ bằng một U mỗi batch (hoặc mã số học), đổi kết quả chính thành "mức đạt được so với trần", và ghi rõ nền nào dùng để kiểm định. Sửa lúc này hợp lệ vì model chưa chạy. Mã số học cần biết vị trí nào thực sự được ghi ở mỗi bước, nên phải chạm vào khâu chọn vị trí; bản một U tại bước 0 chỉ cần sửa nhỏ. Với nền Det nghiêm ngặt, bản bước 0 gần như vô ích nếu hai vị trí mở đầu gần tất định, vì vậy chỉ dùng nó cùng nhánh `head`.

Ngân sách quyết định phần còn lại. Người dùng Colab đo L4 khoảng **1,5–2,3 đơn vị/giờ** ([Fastero](https://fastero.com/blog/colab-compute-units), [colab-gpu](https://github.com/JamesDimachkie/colab-gpu)), tức 6,5 đơn vị được khoảng 2,8–4 giờ. Một ô (một câu, 8 lượt) mất khoảng 6 giây trên A100 trong log của chúng ta. Nếu L4 chậm hơn 2–3 lần (giả định chưa đo), ta có khoảng 550–1.200 ô. Test 95 câu × 2 nhánh × 2 seed tốn 380 ô. Vì vậy đủ cho một nền cộng một phần nền thứ hai, **không chắc đủ cho Dream**. Đo tốc độ bằng 10 ô đầu rồi mới xếp phần còn lại. Tránh T4: 15 GB ([đo đạc](https://note.com/yasoteien/n/nc06b99188459?hl=en)) không chứa nổi trọng số 8 tỷ tham số ở BF16 (khoảng 16 GB), và dự án từng gặp NaN với fp16. Từ cuối tháng 11 Colab thường không cấp đúng loại GPU đã chọn ([Fastero](https://fastero.com/blog/colab-compute-units)). Nếu chi được, 100 đơn vị giá 9,99 USD (cùng nguồn) sẽ gỡ nút thắt này và đủ cho trục model thứ hai.

Đến ngày 23/12 phải có trần i.i.d. trên val_unseen cho từng nền; 20 câu chỉ đủ để loại nền rõ ràng vô vọng, không đủ để ước lượng chính xác. Chạy test một lần trong 24–27/12, trục thứ hai trong 27–29/12, viết từ 26/12. Nếu ngày 29/12 vẫn chỉ có một model và một dataset, **nên không nộp**: meta-review 1,5 chặn nộp lại ở chu kỳ kế tiếp ([ARR CFP](https://aclrollingreview.org/cfp)). Việc hành chính cần làm sớm gồm hồ sơ OpenReview, người đóng góp dịch vụ, mục Limitations và khai báo dùng AI (cùng nguồn). Một trục thứ hai rẻ là PopQA đã đóng băng trong repo, nơi trần chính là min(1, 8·pass@1); cần kiểm tra trước rằng nó chưa bị dùng để chỉnh phương pháp.

## Kết luận

"Bảo đảm trên đầu ra thật, không hằng số" là đạt được, nhưng chỉ ở dạng khiêm tốn: một U phân tầng cho mỗi batch bảo đảm không kém i.i.d., không bảo đảm hơn một lượng đáng kể. Trên CoverageQA, giới hạn nằm ở phân phối của model: muốn nhiều đáp án đúng khác nhau hơn mức trần thì phải đổi luật sinh, và khi đó bảo đảm về độ đúng mất theo. Vì vậy trần nên là phép đo đầu tiên của mọi ý tưởng tiếp theo, vì nó rẻ, không cần cài phương pháp, và loại được những giả thuyết không thể kiểm định trước khi tốn GPU.

Điều chưa biết vẫn quyết định số phận bài: trần trên câu chưa dùng và trên model thứ hai, mức đạt trần thực tế của stratified trên dLLM, và khả năng đã có bản nộp ICLR 2027 trùng ý tưởng mà chúng ta chưa rà được.
