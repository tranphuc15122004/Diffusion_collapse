# Viết ô rẽ nhánh trước: quy tắc viết trước khi có kết quả

Ghi ngày 30/12/2026, trước lần chạy đầu tiên trên mô hình thật. Trạng thái: đề xuất. SCOUT cố định ở token 1 vẫn là phương pháp của bài.

## Ý

Phân tích của bài: đáp án đúng tách nhau ở một ô (ô rẽ nhánh), và đa dạng mất khi ô đó được viết muộn. Thứ tự mặc định của mô hình diffusion viết ô chắc nhất trước, nên để ô rẽ nhánh lại sau. Phương pháp làm ngược lại: ở mỗi bước, tìm ô đang còn nhiều lựa chọn nhất (entropy lớn nhất), dù nó nằm ở đâu, và mở nó trước. Mô hình tự hồi quy chỉ mở được ô trái nhất.

Phần còn lại là bản đã đạt nửa B: cây tối đa 112 hàng, q tỉ lệ với p(đáp án) · P(Yes)/P(No), tám bản nháp độc lập. Luật chọn ô chỉ nhìn những gì đang có trên khung, nên mỗi đáp án có một xác suất rõ ràng. Không thêm hằng số nào.

## So sánh

Ba cây khác nhau đúng một chỗ, luật chọn ô kế tiếp. Phương pháp: `open` (nhiều lựa chọn nhất trước). Đối chứng: `left` (trái trước, như mô hình tự hồi quy) và `sure` (chắc nhất trước, mặc định của mô hình diffusion). Cùng số hàng, cùng câu tự chấm, cùng công thức. Không thêm bản nào sau khi xem kết quả.

Bản nháp đầu còn ba biến thể (`right`, `left+open`, `left+right`). Đã bỏ trước lần chạy thật, theo yêu cầu chỉ giữ thứ có cơ sở: không phân tích nào của bài đỡ chúng.

## Câu hỏi 1: sửa thứ tự mặc định có ích không

`left` và `open` trừ `sure`, ở số đáp án đúng khác nhau và R@8. Hiệu của mỗi câu là trung bình của hai mô hình. Có ích khi khoảng 95% nằm trên 0.

## Câu hỏi 2: có hơn thứ tự mà mô hình tự hồi quy làm được không

`open` trừ `left`. Giữ `open` khi trung bình Acc và R@8 không thấp hơn `left` trên cả hai mô hình, và khoảng 95% của số đáp án đúng khác nhau, hai mô hình gộp, nằm trên 0. Không đạt thì bỏ hẳn ý chọn ô.

Dự đoán ghi trước, luôn được báo: phần hơn nằm ở 212 câu có ít nhất hai đáp án công bố bắt đầu bằng cùng một từ, vì ở đó ô trái nhất không tách được chúng. Ở 414 câu còn lại hai cây có thể gần như nhau.

Bộ lọc rò rỉ đã bỏ mọi câu mà phần lớn đáp án chung từ đầu (`parts` lớn hơn 1), nên ở đa số cặp đáp án của bộ này ô rẽ nhánh vẫn là ô đầu. Vì vậy `open` bằng `left` ở đây không chứng minh rằng quyền chọn ô vô ích ở câu rẽ nhánh muộn; nó chỉ có nghĩa là bài không được viết phần hơn đó.

## Giới hạn

- 626 câu phát triển này đã được mở để chọn và xác nhận bản trước. Lần này chỉ là thăm dò, không phải xác nhận. Nếu được giữ, `open` phải được xác nhận một lần trên câu hỏi mới (phần train của QAMPARI, chưa tải), rồi mới tới tập test.
- Không đạt câu hỏi 2 thì không viết rằng quyền chọn ô đem lại phần hơn so với mô hình tự hồi quy. Khi đó bài chỉ được dùng câu hỏi 1, nếu nó đạt.
- Không có đáp án và không có câu test nào trong gói.
