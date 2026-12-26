# OpenFirst trong ba bước

Bài đầy đủ, gồm story, kết quả và các thí nghiệm chứng minh: [OPENFIRST.md](../OPENFIRST.md).

Với câu trả lời ngắn, token đầu gần như quyết định bản nháp sẽ trả lời gì. Vì vậy OpenFirst viết token đó trước tiên, và để mô hình tự kiểm tra các cách mở đầu rồi mới chọn.

1. **Liệt kê.** Chạy mô hình một lần trên canvas trống, lấy các token đầu khả dĩ (top-p 0,95, tối đa 16). Gọi xác suất của chúng là p.
2. **Kiểm tra.** Viết nốt mỗi token thành một câu trả lời ngắn, rồi hỏi mô hình ba câu Yes/No về câu trả lời đó. Điểm s là trung bình của log P(Yes) − log P(No).
3. **Viết.** Mỗi bản nháp tự rút token đầu theo q ∝ p^(1/4)·exp(2,5·s), không nhìn bản khác, rồi viết 16 token đầu từ trái sang phải. Phần còn lại viết theo thứ tự của LFstart2.

Trong công thức, p^(1/4) kéo các xác suất lại gần nhau để có thêm đáp án, còn exp(2,5·s) gần như loại những câu mô hình tự bác để giữ Acc.

Yêu cầu mở như "viết một bài thơ" không có đáp án để kiểm tra, nên s = 0.

![Một câu hỏi đi qua ba bước](fig_method.png)

Đây là một câu dev trên LLaDA. Mô hình dồn hơn một nửa xác suất vào Toyota và Honda, nhưng khi được hỏi thì chính nó bác cả hai. Các bản nháp mở bằng Ford, Chevrolet, General Motors và Chrysler. Tesla đúng mà bị chấm hơi thấp, tức là bước kiểm tra vẫn có lúc sai.

Phần tiếng Anh để đưa vào bài nằm ở [method.tex](method.tex): dưới 500 từ, một công thức, một hình, thuật toán 5 dòng. Các luật phụ gom vào một đoạn ở phụ lục. Mã nằm ở [lfcode/openfirst.py](../lfcode/openfirst.py).

Đây là bản đã khoá ngày 24/12 và đã chạy đủ trên test: [bảng cuối với 5 seed](../BANG_CUOI_2026-12-26.md). Bỏ bước kiểm tra thì Acc giảm 14,82 (LLaDA) và 18,29 (Dream) điểm. Bỏ luật riêng của token đầu thì số đáp án đúng giảm từ 1,87 xuống 1,44 và từ 2,27 xuống 1,61. Bỏ viết từ trái sang thì số bản nháp hỏng ở văn bản mở tăng hơn gấp đôi.

## So với khoá Phase II

Có bốn chỗ lệch: luật của token đầu, thứ tự gần như cố định của 16 ô đầu, các lượt chạy thêm để tự kiểm tra, và canvas ngắn hơn (46 token thay vì 64 với câu ngắn, 122 thay vì 128 với văn bản mở). Partner cần đồng ý trước khi viết bài.
