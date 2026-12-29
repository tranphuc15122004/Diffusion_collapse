# Kế hoạch khoá trước: vì sao là token đầu

Viết ngày 27/12/2026, trước khi chạy ô nào. OpenFirst (`lfcode/openfirst.py`) đã khoá từ 24/12 và không đổi. Các bản ở đây chỉ để giải thích và đối chứng, không bản nào trở thành phương pháp mới, kết quả ra chiều nào cũng vậy.

## 1. Đã biết gì trước khi viết
- Tập test CoverageQA (95 câu) đã mở nhiều lần. Trên tập này đã đọc kết quả của `hot0`–`hot3`, `lead`, `opendet`, `egi_paper`, `openfirst`, `det_post` và `when1`, `when4`, `when8`, `when16`, `when24`, `when32`.
- Tính từ danh sách đáp án, theo tokenizer của Dream: ở 88 câu test có từ hai đáp án, trung bình 98,1% số cặp đáp án tách nhau ngay ở token 1. Vì vậy tập test không phân biệt được hai cách giải thích: token đầu quan trọng vì nó đứng đầu, hay vì đáp án ngắn tách nhau ở đó.
- Trên 40 câu của partner (`supplement_3090/data/shared_prefix_40.jsonl`, SHA-256 bắt đầu bằng `d6912d07`) mới chỉ đọc câu hỏi và đáp án. Chưa có bản nháp nào.

## 2. Chạy gì
Hai mô hình LLaDA-8B-Instruct và Dream-v0-Instruct-7B, 8 bản nháp mỗi câu, nhiều nhất 256 chuỗi, nhiệt độ 0,6, top-p 0,95.

| Mức | Câu hỏi | Tập | Bản | Seed | Số ô |
|---|---|---|---|---|---:|
| 1 | Token đầu quyết định vì đứng đầu, hay vì đáp án tách nhau ở đó? | 40 câu của partner | `lead`, `hot0`–`hot3`, `openfirst`, `det_post`, `egi_paper`, `egi_check` | 909, 1010 | 1.440 |
| 2 | Cùng danh sách và cùng bộ tự chấm, đặt ở token đầu có hơn đặt ở ô mà EGI chọn không? | CoverageQA test | `egi_check` | 404, 505, 606, 707, 808 | 950 |
| 3 | Số đáp án đúng khác nhau giảm từ bước nào? | CoverageQA test | `when28`, `when30`, `when31` | 404, 505 | 1.140 |

- `hot0`–`hot3`: viết từ trái sang phải, chỉ một ô (token 1, 2, 3 hoặc 4) được lấy từ p^(1/4) của tối đa 8 token nội dung.
- `egi_check`: EGI ghi token đầu tiên của mình vào ô có entropy cao nhất. Ở đây token đó được lấy từ softmax(z/4 + 2,5·s), với danh sách, bộ tự chấm và ngân sách của OpenFirst. Các bước sau là code gốc của EGI.
- **Chỗ tách** của một câu: với mỗi cặp đáp án đúng, lấy cách viết đầu tiên của từng đáp án và tìm token đầu tiên khác nhau, theo tokenizer của chính mô hình đó. Chỗ tách là vị trí gặp nhiều nhất, bằng nhau thì lấy vị trí nhỏ hơn. Tính từ đáp án, không nhìn bản nháp.

## 3. Đọc thế nào
Đọc riêng từng mô hình. Trung bình các seed trong từng câu trước, rồi lấy khoảng tin cậy 95% từ 20.000 lần bootstrap theo câu.

**Mức 1, so sánh chính.** Số đo là số đáp án đúng khác nhau trong 8 bản nháp.
- Câu tách ở token 2 đến 4: làm phẳng đúng chỗ tách trừ làm phẳng token 1.
- Câu tách ở token 1: làm phẳng token 1 trừ trung bình của làm phẳng token 2, 3, 4.

| Kết quả | Bài viết gì |
|---|---|
| Cả hai hiệu có cận dưới trên 0 | Chỗ các đáp án tách nhau mới quyết định độ đa dạng. Với câu trả lời ngắn, chỗ đó gần như luôn là token đầu. |
| Hiệu thứ nhất có cận trên dưới 0, hiệu thứ hai có cận dưới trên 0 | Token đầu quan trọng hơn cả khi đáp án tách nhau ở sau. |
| Trường hợp khác | Chưa phân biệt được. Bài chỉ nói về câu trả lời ngắn tách nhau ở token đầu. |

Câu có chỗ tách từ token 5 trở đi không vào so sánh nào, chỉ được đếm. OpenFirst chỉ đổi token đầu nên không kỳ vọng nó giúp ở nửa có phần đầu chung. Nếu EGI hoặc `egi_check` hơn OpenFirst ở nửa đó thì bài ghi đúng như vậy.

**Mức 2.** Báo Acc, Recall@8 và số đáp án cho ba hiệu: `egi_check` − `egi_paper` (bộ tự chấm giúp EGI bao nhiêu), `egi_check` − `opendet` (cùng bộ tự chấm, cùng cách viết phần sau, chỉ khác vị trí), `egi_check` − `openfirst`. Không dự đoán chiều. Nếu `egi_check` − `opendet` chứa 0 ở cả ba số đo, bài không được nói rằng đặt ở token đầu tốt hơn đặt ở ô có entropy cao nhất.

**Mức 3.** Chỉ mô tả, nối vào đường đã có từ bước 1 đến bước 32.

Kết quả của cả ba mức đều được báo cáo. Không thêm câu, seed hay bản nào sau khi đã đọc số.

## 4. Giới hạn biết trước
- Theo tokenizer của Dream chỉ có 18 câu tách ở token 2 đến 4. Ước từ dữ liệu cũ, khoảng tin cậy của hiệu thứ nhất rộng chừng ±0,5 đáp án, và thêm seed gần như không làm hẹp lại.
- Chưa có ghi chép nào cho biết có người đã soát lại đáp án của 40 câu này.
- `lead`, `openfirst`, `det_post`, `egi_paper` với seed 909, 1010 trên 40 câu trùng với chặng B4 trong kế hoạch của partner. Chạy ở đây thì không chạy lại bên đó, và partner cần đồng ý việc thêm các bản `hot` trước khi có ai đọc số.
- Phần dùng chung trong `src` lấy ở commit `4a7f3c2`, đúng bản của lượt chạy B200 trước, để so được với `opendet`, `egi_paper` và `openfirst` đã có. Mã băm của mọi tệp nằm trong `SHA256SUMS` của gói.
