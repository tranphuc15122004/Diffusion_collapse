# Đọc trước chỗ chưa viết: quy tắc viết trước khi có kết quả

Ghi ngày 30/12/2026, trước lần chạy đầu tiên trên mô hình thật. Trạng thái: đề xuất. SCOUT cố định ở token 1 vẫn là phương pháp của bài.

## Ý

Phân tích của bài: D_K = Σ[1 - (1 - aπ)^K]. Đa dạng mất khi các đáp án đúng phải chia nhau một đơn vị xác suất ở ô rẽ nhánh (π nhỏ), và khi bước chọn không nhận ra đáp án đúng (a nhỏ). Trên câu phát triển, chấm hoàn hảo cùng danh sách cho Acc 23,8 | 28,1, còn `p x odds` cho 7,8 | 10,3 (LLaDA | Dream).

Mô hình diffusion đọc được một ô phía sau khi các ô phía trước còn trống. Dùng ở ô rẽ nhánh, theo hai cách:

1. `lines` (nâng π). Khung gồm 8 dòng, mỗi dòng một đáp án, tất cả còn trống. Luật của token đầu là trung bình của token đầu trên 8 dòng. Mô hình tự hồi quy phải viết xong bốn dòng mới biết dòng thứ năm.
2. `verdict` (nâng a). Viết sẵn Yes (rồi No) phía sau đáp án còn trống, và đọc đáp án. Theo Bayes, hiệu hai log xác suất, cộng log odds của Yes khi đáp án cùng độ dài còn trống, là log odds của Yes khi đã thấy đáp án.

Công thức giữ nguyên: q tỉ lệ với p(đáp án) · P(Yes)/P(No), tám bản nháp độc lập. Không có hằng số được chỉnh: 8 dòng là số bản nháp, bề rộng dòng lấy trung bình từ 2 đến 8.

## Các bản

- `base`: cây thường, `p x odds`. Mốc.
- `lines`: cây có luật token đầu của 8 dòng, nhân odds.
- `verdict`: cây thường, `p x odds`, nhân thêm odds đọc theo chiều phán quyết trước.
- `both`: cả hai.

Hai đối chứng mà mô hình tự hồi quy cũng làm được, không được chọn:

- `first`: như `lines` nhưng chỉ đọc dòng đầu của cùng khung đó.
- `dialog`: như `verdict` nhưng cùng câu hỏi tự chấm đó được đọc theo chiều thường, sau đáp án.

Mọi cây 112 hàng, đã tính 7 hàng đọc các dòng.

## Quy tắc

- Chọn trên nửa A trong ba bản `lines`, `verdict`, `both`. Với mỗi bản lấy mức tăng so với `base` chia sai số chuẩn, ở bốn số: Acc và R@8 trên hai mô hình. Lấy bản có số nhỏ nhất lớn nhất; số đó phải lớn hơn 0. Không có thì dừng, không mở nửa B.
- Xác nhận trên nửa B đúng một bản. Nhận khi Acc và R@8 đều cao hơn `base` với khoảng 97,5% nằm trên 0 (hai mô hình gộp), trung bình của cả hai cao hơn `base` trên từng mô hình.
- Chỉ được viết "nhờ mô hình diffusion" khi bản được nhận còn hơn đối chứng tương ứng (`first` với `lines`, `dialog` với `verdict`; `both` phải hơn bản ghép hai đối chứng) ở số đáp án đúng khác nhau, khoảng 95% trên nửa B, hai mô hình gộp.
- Không thêm bản nào sau khi xem kết quả. Báo mọi kết quả, kể cả khi không đạt.

## Giới hạn

Hai nửa này đã được mở để chọn và nhận `p x odds`, nên đây chưa phải xác nhận cuối. Bản được nhận còn phải chạy một lần trên câu hỏi mới. Gói không có đáp án và không có câu test nào.

Phải trích nếu dùng: Parallel Infilling Reading (EMNLP 2026) đọc nhiều khe song song và thấy các khe dễ lặp nhau; reasoning-as-infilling (COLM 2026) điền sẵn phần sau để suy phần trước.
