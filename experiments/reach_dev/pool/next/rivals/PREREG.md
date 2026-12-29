# p x odds so với Det và EGI trên câu phát triển: quy tắc viết trước khi có kết quả

Ghi ngày 30/12/2026. Trạng thái: đề xuất. Mục đích: xem `p x odds` có trả lời được bốn điểm mà bản phản biện ngày 29/12 nêu với SCOUT không, trước khi nghĩ tới tập test.

Chạy: `det_post`, `egi_paper` (đúng bản công bố) và `egi_check` (EGI cộng bước tự chấm của SCOUT, có sẵn trong `pool/position`), 626 câu phát triển QAMPARI, LLaDA và Dream, 8 bản nháp, seed 101 và 202. `p x odds` và SCOUT đã có, không chạy lại. Không có câu test, không có đáp án trong gói.

Chấm trên cả 626 câu, hai mô hình gộp, khoảng 95% theo câu hỏi. Hai nửa này đã được mở để chọn `p x odds`, nên kết quả là thăm dò.

1. Đa dạng: số đáp án đúng khác nhau hơn Det và hơn EGI, cận dưới trên 0; trung bình cao hơn trên từng mô hình.
2. Điểm rẽ sau token 1 (W2): trên các câu có hai đáp án cùng từ đầu, Acc trung bình không thấp hơn Det trên từng mô hình.
3. Không chỉ là EGI cộng tự chấm: số đáp án đúng khác nhau hơn `egi_check`, cận dưới trên 0.
4. Ít lặp hơn EGI (W1): số đáp án khác nhau ở cùng số bản nháp đúng hơn EGI, cận dưới trên 0. Không đạt thì bài không được viết là ít lặp hơn EGI.

Thiếu điều 1, 2 hoặc 3 thì `p x odds` không thay SCOUT. Thiếu riêng điều 4 thì vẫn giữ được, với giới hạn đã ghi. Điều 4 có độ nhạy thấp: khoảng 84 đến 90% số câu không có bản nháp đúng ở một trong hai bên. Báo mọi kết quả.

Điểm mà lượt này không trả lời: mô hình tự hồi quy cũng làm được `p x odds`.
