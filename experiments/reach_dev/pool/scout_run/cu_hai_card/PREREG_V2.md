# Lượt chạy b200_goi1: ghi trước khi chạy

Viết ngày 29/12/2026. Chưa có kết quả nào của scout_batch. Trước khi viết đã đọc mọi kết quả đến hết 28/12 (gồm bảng của gói openfirst_main) và kết quả partner đưa lên ở commit d3a80d0.

## Chạy gì

1. Toàn bộ 27.922 ô của `scout_batch/plan.py`, giữ nguyên câu hỏi, nhánh, seed và mã sinh.
2. Thêm LLaDA2.0-mini trên 95 câu CoverageQA test: `llada2_det`, `llada2_ord20`, `llada2_openfirst`, seed 404 và 505, tổng cộng 570 ô. Mã lấy nguyên từ commit d3a80d0, hằng số của phương pháp giữ như trên hai mô hình chính. Mô hình ghim ở phiên bản dad945ca.

Hai card chạy song song: card 1 chạy LLaDA và LLaDA2.0-mini, card 2 chạy Dream. Mọi so sánh đều nằm trong một mô hình nên không so sánh nào bắc qua hai card; phần đo thời gian C của mỗi mô hình cũng nằm trọn trên một card.

Seed 404 đã được partner chạy trên 94 câu và số trung bình đã được đọc (#Ans của OpenFirst trừ Det +0,51). Chạy lại vì kết quả từng câu của lượt đó không có trong kho mã, mà khoảng tin cậy ghép cặp cần đủ hai seed trên cùng một máy. Số của partner được giữ làm một lượt độc lập và nêu cùng, kể cả khi hai lượt lệch nhau.

## Thứ tự

Mỗi nhánh một ô để phát hiện nhánh hỏng, rồi P-A, P-Q, R, LLaDA2.0-mini (ngay khi mô hình tải xong), E, A, B, Q ở seed 1201 cùng F và T đủ seed, E ở seed 1301, rồi C (đo thời gian). Các seed thêm của A, B, Q chạy sau cùng. E được đưa lên trước A vì hai mô hình biết ít đáp án của câu QAMPARI: 2 đến 5% lượt đúng trên 500 câu, 6,6 và 14% trên 83 câu.

Trên mỗi card, nếu ở lượt thử P-A mô hình của card đó có dưới 4 trên 40 câu đạt ít nhất hai lượt đúng ở cả hai nhánh so sánh thì A và B của card đó xuống cuối. Quy tắc tương tự cho P-Q và Q. Chỉ đổi thứ tự, không bỏ ô nào. Nếu người chạy dừng sớm, mỗi mức chỉ đọc những seed đã chạy hết và ghi rõ số seed.

## Đọc kết quả

- LLaDA2.0-mini. So sánh chính là OpenFirst trừ Det về #Ans ở cùng số lượt đúng, kèm chênh lệch Acc; so sánh phụ là OpenFirst trừ ord20. Lấy trung bình hai seed theo câu rồi bốc lại theo câu, khoảng 95%. Chỉ viết "mức tăng giữ được trên LLaDA2.0-mini" khi cận dưới của #Ans lớn hơn 0 và cận dưới của Acc lớn hơn −3 điểm. OpenFirst dùng nhiều phép tính hơn Det trên mô hình này (khoảng 287 so với 256 chuỗi mỗi câu) nên phải nêu cả chi phí.
- E và A, câu tách muộn. So `hot_j` với `hot_j_plus_1`, `lead` và `hot_first` ở cùng số lượt đúng; bốc lại theo cụm các cặp có chung tên đáp án. E có đoạn văn chứa đáp án trong đề nên trả lời câu hỏi "mở ở đâu", không nói gì về kiến thức sẵn có của mô hình. Hai mức được báo riêng, không gộp.
- Mức nào có dưới 30 cặp ô đạt ít nhất hai lượt đúng ở cả hai nhánh thì ghi là không đủ dữ liệu để kết luận.
- Các mức còn lại đọc như `scout_batch` đã ghi. Mọi kết quả đều được báo, kể cả khi trái với bài.

Không chọn hằng số, câu hỏi hay nhánh từ các kết quả này. Không chạy thêm seed sau khi đọc kết quả.
