# Lượt chạy b200_1card: ghi trước khi chạy

Viết ngày 29/12/2026, trước khi có kết quả nào của lượt này.

## Câu hỏi

SCOUT đang rút rộng token đầu của mỗi bản nháp. Phân tích của bài nói đáp án mất đi ở đúng token mà các đáp án hợp lệ tách nhau, và token đó thường là token đầu nhưng không phải lúc nào cũng vậy (câu "One example is iron" tách ở token thứ tư). Lượt này kiểm bản SCOUT tự tìm token đó và so với bản đang khoá, bản cố định ở token đầu.

## Bản tự tìm chỗ (`scout` trong mã, `moving.py`)

1. Lập bảng mở đầu cho token kế tiếp, đúng như bản khoá.
2. Nếu ít nhất 0,95 trọng số của bảng nằm ở các đáp án thử có cùng từ nội dung đầu tiên (theo cách chuẩn hoá của bộ chấm, bỏ a, an, the), hoặc nucleus chỉ còn một token và không có dấu kết thúc, thì ở đây không có gì để chọn: viết luôn từ đó rồi xét token đứng sau.
3. Ở token đầu tiên không như vậy, làm như bản khoá: rút token này cho từng bản nháp theo công thức cũ (T = 4, β = 2,5), rồi viết phần còn lại.

Mọi chuỗi dùng để tìm chỗ tính vào cùng ngân sách 256 chuỗi mỗi câu. Không thêm hằng số mới: 0,95 là mức nucleus đã dùng. Nếu bảng dừng ở token đầu, tám bản nháp trùng với bản khoá từng token một; vì vậy trên các tập đã chạy, chỉ những câu mà bản mới chuyển chỗ mới được sinh lại, còn những câu khác lấy bản nháp đã lưu.

## Đã đọc gì trước khi viết

Toàn bộ kết quả đến hết 28/12 và kết quả partner đưa lên ở commit d3a80d0. Quy tắc "cùng từ nội dung đầu tiên" được viết khi xem đáp án thử đã lưu của 40 câu chẩn đoán, của tập phát triển, và số câu bị chuyển trên các tập test (CoverageQA 5 | 4 câu, Infinity-Chat 9 | 4, PopQA 29 | 34). Chưa xem điểm nào của bản mới. 201 cặp câu QAMPARI và phần đo thời gian T chưa từng chạy với mô hình nào.

## Các khối

- M, N: SCOUT trên 95 câu CoverageQA test, seed 404 đến 808, và 50 prompt Infinity-Chat test. Seed 404 trên CoverageQA chạy đủ 95 câu để đối chiếu rằng câu không chuyển thì bản nháp trùng bản đã lưu.
- S: 95 câu test với yêu cầu trả lời bằng cả câu "One example is …", seed 505 và 606, năm nhánh `scout`, `openfirst`, `det_post`, `egi_paper`, `egi_check`.
- D: 40 câu chẩn đoán, seed 909 và 1010. Chỉ để tham khảo vì quy tắc được viết khi đã xem các câu này.
- H: mở đầu của SCOUT được rút ở bước 1 nhưng chỉ cho mô hình thấy ở bước cuối (`hidden`), so với `opendet` đã lưu, CoverageQA test, seed 404 và 505. Trả lời câu "việc viết sớm có ích không".
- E1, E2: 201 cặp câu QAMPARI train cùng mẫu câu hỏi, một câu có đáp án tách ở từ đầu, câu kia tách muộn hơn. Mỗi câu kèm năm đoạn văn công bố sẵn có chứa đáp án, nên câu hỏi là "mở ở đâu", không phải "mô hình biết gì". Seed 1201, rồi 1301.
- T: viết token mở đầu sớm hay muộn, cho thấy hay giấu, trên cùng một lịch viết các vị trí khác. CoverageQA test, seed 1201 và 1301.
- P: PopQA, seed 909, chỉ những câu chuyển chỗ.

## Cách đọc

Lấy trung bình các seed theo câu, bốc lại theo câu 20.000 lần, khoảng 95%. #Ans luôn so ở cùng số lượt đúng, kèm chênh lệch Acc. Ở E, câu tách ở token 1 và câu tách muộn được đọc riêng.

Quy tắc chọn phương pháp của bài: dùng bản tự tìm chỗ nếu, trên cả hai mô hình,

1. ở 95 câu "One example is" và ở 201 câu tách muộn của E, chênh lệch #Ans so với bản cố định có cận dưới lớn hơn 0 và Acc không giảm quá 3 điểm (ước lượng điểm);
2. ở CoverageQA test (đủ năm seed), Acc không giảm quá 0,5 điểm và #Ans không giảm quá 0,03; ở Infinity-Chat test, SVP không giảm quá 0,005; ở PopQA, Acc không giảm quá 1 điểm.

Nếu không đạt, bản đang khoá vẫn là phương pháp của bài và lượt này được báo như một phần mở rộng kèm lý do. Người dùng quyết định cuối cùng.

E cũng trả lời phần "ở đâu" của phân tích: `hot_j` (mở ở đúng token tách) so với `hot_first` (mở ở token 1), `lead` và `hot_j_plus_1`, ở câu tách muộn. Nếu E1 đã đủ mà chưa có E2 thì đọc E1 và ghi rõ một seed.

Không chọn hằng số, câu hỏi hay nhánh từ kết quả lượt này. Không thêm seed sau khi đọc kết quả. Mọi kết quả đều được báo, kể cả khi trái với bài.
