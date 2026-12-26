# OpenFirst trong một công thức

Bài đầy đủ, gồm story, chỗ mới, kết quả và mọi thí nghiệm đã chạy: [OPENFIRST.md](../OPENFIRST.md).

Bộ giải mã chuẩn dùng xác suất của mô hình cho cả ba việc: viết ô nào trước, rút token nào, và tin token đó tới đâu. Với câu trả lời ngắn, token đầu gần như quyết định bản nháp sẽ trả lời gì, và đó cũng là chỗ cả ba việc đi lệch. OpenFirst viết token đầu trước tiên, và mỗi bản nháp tự rút nó từ

**softmax(z/T + β·s)**, với T = 4 và β = 2,5.

z là logit của mô hình cho từng token đầu, s là điểm mô hình tự chấm câu trả lời mà token đó dẫn tới. Bộ lấy mẫu thường cũng dùng công thức này, với T = 0,6 và không có s. Nhiệt độ cao cho thêm đáp án, còn điểm tự chấm giữ Acc.

![Một câu hỏi và hai số hạng của công thức](fig_method.png)

Đây là một câu dev trên LLaDA. Mô hình dồn hơn một nửa xác suất vào Toyota và Honda, nhưng khi được hỏi thì chính nó bác cả hai. Các bản nháp mở bằng Ford, Chevrolet, General Motors và Chrysler. Tesla đúng mà bị chấm hơi thấp, tức là tự chấm vẫn có lúc sai.

## Cái mới

- Mỗi việc có tín hiệu riêng: thứ tự đọc cho ô viết trước, nhiệt độ cho độ rộng, điểm tự chấm cho độ tin. Trong tám bộ giải mã đem so, không bộ nào chấm câu trả lời.
- Câu trả lời được chấm trước khi viết bản nháp. Mô hình khuếch tán điền mọi ô cùng lúc, nên chỉ cần hai lượt chạy là viết nốt được một token đầu thành câu trả lời ngắn để đem chấm. Hơn 90% bản nháp sau đó viết ra đúng câu đã chấm.
- Có hai nút chỉnh cho hai mục tiêu: T cho độ đa dạng, β cho Acc. Kết quả của tám bản nháp đoán được từ danh sách token đầu, trước khi viết bản nào.

Cho mô hình tự chấm và cộng một điểm vào logit là hai ý đã có, phần method trích đủ.

## Mã làm gì

1. Chạy mô hình một lần trên canvas trống, lấy các token đầu khả dĩ nhất (top-p 0,95, tối đa 16) cùng logit z của chúng.
2. Viết nốt mỗi token thành một câu trả lời ngắn, rồi hỏi mô hình ba kiểu Yes/No về câu đó. Điểm s là trung bình của log P(Yes) − log P(No). Nếu phần lớn các câu chưa kết thúc sau 12 token, như khi được bảo "viết một bài thơ", thì không có đáp án để chấm và s = 0.
3. Mỗi bản nháp rút token đầu từ công thức trên và viết 16 token đầu từ trái sang phải. Phần còn lại viết theo thứ tự ngẫu nhiên, ưu tiên chỗ mô hình chắc. Mọi token sau token đầu rút theo luật thường, T = 0,6 và top-p 0,95.

Mã nằm ở [lfcode/openfirst.py](../lfcode/openfirst.py). Đây là bản đã khoá ngày 24/12 và đã chạy đủ trên test: [bảng cuối với 5 seed](../BANG_CUOI_2026-12-26.md). Bản khoá viết công thức là q ∝ p^(1/4)·exp(2,5·s); hai cách viết cho cùng một kết quả, vì log p chỉ khác z một hằng số.

Bỏ điểm tự chấm thì Acc giảm 14,82 (LLaDA) và 18,29 (Dream) điểm. Trả token đầu về luật gốc thì số đáp án đúng giảm từ 1,87 xuống 1,44 và từ 2,27 xuống 1,61. Bỏ viết từ trái sang thì số bản nháp hỏng ở văn bản mở tăng hơn gấp đôi.

## Đưa vào bài

[method.tex](method.tex) là phần method tiếng Anh, khoảng 1.700 từ, xem nhanh ở [method.pdf](method.pdf) (kèm sẵn các bảng kết quả mà phần này nhắc tới). Phần này có năm mục ngắn, một hình, và một bảng cho thấy mỗi bộ giải mã chọn ô kế tiếp và token kế tiếp bằng cách nào. Số trong đó lấy từ câu dev, trừ chi phí. Phụ lục đi kèm có thuật toán ([figures/algorithm.tex](../figures/algorithm.tex)), nguyên văn ba cách hỏi, cách chọn hằng số, định nghĩa SVP và các luật phụ. Tám bài được trích nằm trong [method.bib](method.bib); các bộ giải mã đem so đã có sẵn trong [references_v343.bib](../../../../docs/v3.4.3_sw_vcd_acl2027/references_v343.bib).

## So với khoá Phase II

Có bốn chỗ lệch: luật của token đầu (nhiệt độ 4 thay vì 0,6, cộng điểm tự chấm), thứ tự gần như cố định của 16 ô đầu, các lượt chạy thêm để tự chấm, và canvas ngắn hơn (thường 46 token thay vì 64 với câu ngắn, 122 thay vì 128 với văn bản mở). Partner cần đồng ý trước khi viết bài.
