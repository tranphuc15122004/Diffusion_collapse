# Hai chiều: quy tắc viết trước khi có kết quả

**Đã được thay bằng `next/backward/PREREG.md` ngày 30/12/2026, khi chưa có kết quả nào. Không chạy gói này; nếu có kết quả gửi về thì không mở.**

Ghi ngày 29/12/2026, trước lần chạy đầu tiên trên mô hình thật. Trạng thái: đề xuất. SCOUT cố định ở token 1 vẫn là phương pháp của bài.

## Câu hỏi

Mô hình diffusion viết được ô bên phải trước ô bên trái. Quyền chọn thứ tự đó có lấy lại được đáp án đúng mà thứ tự thường bỏ lỡ hay không? Có hai chỗ dùng, đo riêng từng chỗ.

1. Tìm (`core.openings`). Ở điểm rẽ đầu tiên, xác suất của token u được đọc theo bốn thứ tự. Thứ tự thường: p(u). Ba thứ tự còn lại: viết trước một trong ba ô kế tiếp, mỗi ô thử bốn token v có xác suất cao nhất, rồi đọc lại điểm rẽ. Phần của p(u) mà bốn token đó giải thích được là tổng của p(v) p(u | v). Lấy số lớn nhất trong bốn số, chuẩn hoá, rồi mở cây như X16. Nếu mô hình trả lời như nhau với mọi thứ tự thì số lớn nhất luôn là p(u), tức là không có gì thay đổi.
2. Chấm (`core.back`). Viết đáp án trước, che một nửa số từ của câu hỏi, đọc xác suất mô hình điền lại đúng các từ đó, rồi làm tương tự với nửa kia. Điểm là tổng log xác suất, trừ trung bình của danh sách.

Công thức q ∝ p^(1/4) e^(2,5 s), hai hằng số, tám bản nháp độc lập và cổng vào (thử độ dài của SCOUT) giữ nguyên.

## So sánh

Mốc là X16, bản đã qua nửa B ngày 29/12: cây 112 hàng, 16 đáp án, `conditions~+list:4`. Cây bốn thứ tự cũng chỉ được đọc tối đa 112 hàng, đã tính 12 hàng của ba thứ tự thêm. Cách chấm ngược tốn hai hàng cho mỗi đáp án và hai hàng không có đáp án; `conditions~` tốn một hàng cho mỗi đáp án. Thời gian được báo kèm.

Các bản được xét, không thêm sau khi xem kết quả: tìm bằng một hoặc bốn thứ tự; chấm bằng `c+l` (như X16), `b+l` hoặc `c+b+l`, trong đó c là `conditions~`, l là `list:4`, b là điểm chấm ngược chia cho 1, 3 hoặc 10 rồi cắt ở ±6,9. Tổng cộng 14 bản, kể cả X16.

## Quy tắc

- Chọn trên nửa A (301 câu). Với mỗi bản, lấy mức tăng so với X16 theo từng câu, chia cho sai số chuẩn, ở bốn số: Acc và R@8 trên LLaDA và Dream. Bản được chọn có số nhỏ nhất trong bốn số là lớn nhất, và số đó phải từ 1 trở lên. Không có bản nào đạt thì X16 ở lại và nửa B không được mở.
- Xác nhận trên nửa B (325 câu) đúng một bản. Nửa B đã mở một lần cho X16, nên đây là lần nhìn thứ hai và khoảng tin cậy lấy ở mức 97,5%. Bản mới được nhận khi, trên cả hai mô hình, Acc và R@8 cao hơn SCOUT với khoảng tin cậy nằm trên 0, và trung bình của cả hai cao hơn X16.
- Dù kết quả thế nào cũng báo: số đáp án đúng nằm trong danh sách khi tìm bằng một và bằng bốn thứ tự; khả năng xếp đáp án đúng trên đáp án sai của từng cách chấm; số đáp án đúng khác nhau khi hai bên có cùng số bản nháp đúng; thời gian.
- Nếu không đạt, ý dùng thứ tự để tìm và chấm dừng ở đây. Không thử biến thể khác của ý này trên hai nửa A và B.

## Rò rỉ nhãn

Chỉ dùng 626 câu phát triển của QAMPARI đã lọc câu giống câu test. Đáp án tham chiếu ở trên máy Mac, không nằm trong gói. Gói mang câu hỏi và 16 đáp án do chính mô hình viết ở lần chạy gop3, không ghi đáp án nào đúng. Không có câu test nào trong gói. Hai tập test và phần QAMPARI test chưa mở không được đụng tới ở bước này.

## Đã biết trước khi chạy

- Trên mô hình giả trả lời như nhau với mọi thứ tự, cây bốn thứ tự ra đúng danh sách của cây một thứ tự. Trên mô hình giả bị làm cho đánh giá thấp vài cách mở đầu khi chưa thấy gì bên phải, cây bốn thứ tự lấy lại 84% số đáp án bị giấu, cây một thứ tự 0%. Điều này chỉ cho thấy mã làm đúng việc, không nói gì về mô hình thật.
- Kết quả gop3 trên nửa A cho X16: Acc 5,88 và 10,39, R@8 1,99 và 2,87 (LLaDA, Dream). SCOUT: 5,87 và 9,68, 1,62 và 2,68.
- Cỡ cần có: để nâng cả hai chỉ số, điểm chấm thứ hai phải xếp đáp án đúng trên đáp án sai khoảng 0,72 đến 0,76 (tính bằng điểm giả đọc nhãn nửa A, chỉ để ước lượng).
- Đọc ngược để chấm đã có trong các bài khác (MMI, Li và cộng sự, NAACL 2016; bản cho tác tử dLLM là Reflect Reverse, arXiv 2609.38536). Nếu dùng phải ghi công. Phần của bài này là bảng đáp án mở tại điểm rẽ và các bản nháp độc lập.
