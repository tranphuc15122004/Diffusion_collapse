# Kế hoạch khoá trước, đợt 2: các số còn thiếu để viết bài

Viết ngày 24/12/2026, khi đợt 1 (`PREREG_PARTS.md`) đang chạy và chưa đọc kết quả nào của nó. Mã băm và giờ khoá ở cuối file.
Người dùng yêu cầu chạy đủ mọi thứ cần thiết rồi đưa bảng cuối. `budget` giữ nguyên bản đã khoá. Đợt này không chọn method, chỉ đo.
Chung cho mọi phần: LLaDA và Dream, prompt chat, 8 bản nháp, nhiệt độ 0,6, top-p 0,95. Khoảng tin cậy 95% từ 20.000 lần bootstrap theo câu; mỗi phương pháp được lấy trung bình qua các seed trong từng câu trước. "Gộp" nghĩa là lấy trung bình hiệu của hai mô hình trên từng câu rồi mới bootstrap.

## A. Văn bản mở cho baseline có phối hợp
InfChat test, 50 prompt, 128 token, 64 bước, seed 404 và 505. Nhánh `sr`, `sr_lf64` (như đợt 1) và LFstart2. `budget`, M3, EGI đã có số từ đêm qua, không chạy lại.
Chỉ số: SVP (BGE-M3), số văn bản khác nhau, tỉ lệ cặp hợp lệ, lặp cụm bốn từ, và điểm chất lượng ở phần F.

| Kết quả | Câu được viết |
|---|---|
| `budget` hơn `sr` và `sr_lf64` về SVP, cận dưới > 0 trên cả hai mô hình | "Văn bản mở đa dạng hơn cả phương pháp phối hợp" |
| Có nhánh SVP cao hơn hoặc chưa tách được | Ghi đúng như vậy, kèm chất lượng và tỉ lệ lặp của nhánh đó |

## B. Xác nhận trên 63 câu chưa từng dùng
63 câu còn lại của bộ `newq2` (thứ tự băm 121–183), chưa phương pháp nào sinh ô nào. Seed 404 và 505. Nhánh: `budget`, EGI, M3, Det (chọn vị trí sau top-p, như partner), LFstart2, `sr`.

Tiêu chí chính, tính trên số **gộp hai mô hình**:
- **B1.** Recall@8 của `budget` cao hơn EGI, M3 và Det: cận dưới của từng hiệu > 0.
- **B2.** Acc của `budget` không kém M3 và Det quá 3 điểm: cận dưới ≥ −3.
- **B3.** Acc của `budget` cao hơn EGI: cận dưới > 0.
- **B4.** Cả hai nguồn của mức tăng Recall@8 đều có: LFstart2 − Det > 0 và `budget` − LFstart2 > 0, cận dưới > 0. Chỉ được viết "mỗi bên khoảng một nửa" nếu phần của thứ tự nằm trong 35–65% ở cả bộ này lẫn tập test; nếu không thì ghi con số đo được.

Số của từng mô hình được báo cáo đầy đủ dù đạt hay không. Trượt tiêu chí nào thì bài ghi là "chưa lặp lại được trên bộ thứ hai". Với `sr`, đọc theo bảng của `PREREG_PARTS.md`.
Dự đoán từ 120 câu dev (độ rộng ước tính ở 63 câu, một seed): Recall hơn EGI khoảng 5,4 ± 3,6 trên LLaDA và 3,4 ± 4,4 trên Dream, nên **riêng Dream có thể không tách được khỏi EGI**. Vì vậy tiêu chí chính đặt trên số gộp.

Phân tích phụ, ghi rõ là phụ: gộp 95 câu test với 63 câu này.

## C. Đo lại cơ chế token đầu
Cơ chế được tìm ra trên 50 câu dev của CoverageQA, sau khi đã thấy kết quả. Đo lại trên 120 câu `newq2` dev. Các câu này đã dùng để khớp trọng số của `budget` nhưng chưa từng dùng cho phép đo cơ chế, và cơ chế nói về Det, không về `budget`. Mã: `mech_report.py`, đã thử trên 50 câu cũ và cho lại đúng các số cũ.

| Kiểm tra, từng mô hình | Ngưỡng | Số trên 50 câu cũ (LLaDA / Dream) |
|---|---|---|
| **M1.** Det ghi token đầu rất muộn | cận dưới của bước trung bình ≥ 28 trên 32 | 31,5 / 31,9 |
| **M2.** Lúc đó token đầu đã mất lựa chọn so với canvas trống | cận trên < 80% | 49% / 60% |
| **M3.** Riêng dấu kết thúc đủ gây ra mức mất đó | tỉ số giải mã thật / đặt tay nằm trọn trong [0,80; 1,25] | 1,01 / 1,04 |
| **M4.** Phần mất chủ yếu là lựa chọn sai | phần từ mở đầu đúng còn lại trừ phần lựa chọn còn lại, cận dưới > 0 | +0,40 / +0,35 |

Ý nào không đạt trên một mô hình thì không được viết cho mô hình đó.

## D. Độ nhạy với khoảng cách chia bản nháp
1,2 là con số duy nhất của `budget` được chọn bằng tay. Đo 0,6 và 2,4 trên 120 câu dev, seed 1, so với 1,2. Chỉ để báo cáo; không đổi 1,2 dù kết quả ra sao.

## E. Câu chỉ có một đáp án đúng
100 câu PopQA (100 câu đầu theo mã băm, đã dùng ở lượt HNR), thêm yêu cầu "chỉ đưa đáp án" như các bộ khác. Nhánh `budget`, M3, Det. Chỉ số: tỉ lệ bản nháp đúng, và tỉ lệ câu có ít nhất một bản nháp đúng. Đây là trường hợp bất lợi nhất cho việc trải rộng; báo cáo như một giới hạn, không có ngưỡng.

## F. Chất lượng văn bản mở
50 prompt InfChat test, hai mô hình, bốn phương pháp (`budget`, M3, EGI, `sr`), mỗi ô một bản nháp chọn ngẫu nhiên trong 8 bản của seed 404 (hạt giống 20261224). Tổng 400 văn bản, trộn trong từng prompt, giấu tên phương pháp và mô hình tới khi chấm xong.
Thang 1–5 như lượt dev: 1 hỏng hoặc sai yêu cầu, 2 kém, 3 tạm được, 4 tốt, 5 rất tốt; văn bản bị cắt vì hết 128 token không bị trừ điểm vì bị cắt. Người chấm là Claude; nếu còn hạn mức thì thêm GPT (Codex) chấm độc lập cùng bộ, và báo độ đồng thuận.

| Kết quả gộp hai mô hình | Câu được viết |
|---|---|
| `budget` − M3 có cận dưới ≥ −0,3 | "Chất lượng không kém M3 quá 0,3 điểm" |
| Không đạt | "Chưa loại được khả năng giảm chất lượng", kèm con số |

## Thứ tự chạy
A seed 404, C, B seed 404, A seed 505, B seed 505, D, E. Trước đó mỗi mô hình chạy một câu cho mỗi loại việc và phải qua các phép so sau, nếu không thì dừng: khoảng cách 1,2 cho đúng 8 bản nháp của `budget`; Self-Repulsion cường độ 0 trên prompt mở cho đúng 8 bản nháp của LFstart2.
Kết quả giữa chừng không dùng để dừng sớm hay thêm nhánh.

## Khoá
**Khoá lúc 10:50 ngày 24/12/2026**, trước khi sinh ô nào của đợt 2 và trước khi đọc kết quả nào của đợt 1. Mã phân tích đã chạy thử trên số cũ và cho lại đúng các số đã biết. Mã băm (12 ký tự đầu của md5):

| File | md5 |
|---|---|
| `run_final.py` | 210b7714b9e6 |
| `final_report.py` | 31b1d2c2df5e |
| `mech_report.py` | d6e6b6914fbc |
| `stop_kind.py` | 1bbe54ed13e8 |
| `run_parts.py` | 59bea3181a84 |
| `repulse.py` | b381a36c2707 |
| `budget.py` | e2e13387094f |
| `budget_weights.json` | 325e283926e1 |
| `opening.py` | 598bd4f69a42 |
| `run_night.py` | d572a493ac92 |
| `night/go_final.sh` | f4a8adb691e7 |
| `night/final_check.py` | 5877b9bbd4d9 |
