# Kết quả gop3 và quyết định chạy X16

**Chạy tiếp X16 trên test. Không cần chạy lại dev.** Kết quả hiện tại vượt tiêu chí chất lượng trên cả LLaDA-8B-Instruct và Dream-v0-Instruct-7B. Chưa có phép đo tốc độ trực tiếp của X16.

## Đối chiếu dữ liệu

Đầu vào là ket_qua_gop3.tar.gz. Manifest và dấu phiên bản khớp gói gop3 gốc. Không thiếu hay trùng ô, không có ô lỗi. Đã kiểm tra đủ ID, model, nhánh và seed cho 1.612 ô. A1 và A2 gồm 301 câu QAMPARI dev mỗi model, B gồm 325 câu mỗi model. O có 30 prompt mở và D chạy đối chứng trên 150 câu A1 mỗi model. D dùng lại câu A1.

## Quyết định trên A

Ba trong 32 cấu hình cải thiện đồng thời Acc và R@8 ở cả hai model. Cả ba đều dùng cây sâu nhất X16. Áp dụng quy tắc chọn ít lần gọi nhất trong phạm vi 0,5 sai số chuẩn của bản mạnh nhất cho ra G1, 112 hàng tìm kiếm mới tối đa, giữ 16 đáp án, conditions~+list:4, T=4, beta=2,5 và viết thẳng đáp án. Bản này cần khoảng 12 lần gọi trên các câu dùng cây. LIGHT và FAST lần lượt cần khoảng 9 và 7. Chênh lệch Acc trên A ở LLaDA chỉ +0,02 điểm. B là bước xác nhận quan trọng.

## Xác nhận trên B

Đơn vị là câu hỏi. So sánh mẫu thực của SCOUT (8 lượt, seed 1401) với kỳ vọng của X16 cho 8 lượt độc lập tính từ bảng đã lưu. Khi X16 không áp dụng, phép tính dùng lại điểm SCOUT theo giao thức. Trên B, điểm SCOUT thực cao hơn điểm tính từ bảng SCOUT ở cả ba độ đo trên cả hai model. Cây được dùng ở 304/325 câu LLaDA và 314/325 câu Dream. Mọi trung bình gồm đủ 325 câu.

| Model | Độ đo | SCOUT | X16 | Chênh lệch | Khoảng tin cậy 95% |
|---|---|---:|---:|---:|---:|
| LLaDA | Acc (%) | 5,077 | 6,705 | +1,628 | [0,117, 3,248] |
| LLaDA | R@8 (%) | 1,537 | 2,043 | +0,506 | [0,094, 0,940] |
| LLaDA | Đáp án đúng khác nhau | 0,142 | 0,190 | +0,048 | [0,007, 0,095] |
| Dream | Acc (%) | 8,577 | 10,496 | +1,919 | [0,093, 3,813] |
| Dream | R@8 (%) | 2,319 | 2,980 | +0,661 | [0,062, 1,324] |
| Dream | Đáp án đúng khác nhau | 0,209 | 0,279 | +0,070 | [0,018, 0,125] |

Bootstrap ghép cặp trên câu hỏi, 10.000 lần, khoảng riêng cho từng độ đo. Acc và R@8 chênh theo điểm phần trăm. Đã tính lại từ từng nhánh, gộp các cách viết cùng đáp án và tính xác suất xuất hiện ít nhất một lần. Sáu chênh lệch và các khoảng đều khớp kết quả gốc ở độ chính xác báo cáo.

Khi giữ cùng số lượt trả lời đúng, chênh lệch số đáp án đúng khác nhau là +0,008 với LLaDA (khoảng từ -0,009 đến +0,025) và +0,018 với Dream (từ -0,001 đến +0,043). Kết quả ủng hộ việc tìm được nhiều đáp án đúng hơn trong tám lượt. Chưa đủ bằng chứng để tách phần tăng do đa dạng hóa khỏi phần tăng do trả lời đúng nhiều hơn.

## Thời gian và test

Trên B, trung vị thời gian cho tám mẫu SCOUT, LIGHT và FAST lần lượt là 4,73 / 0,72 / 0,56 giây ở LLaDA và 4,46 / 0,62 / 0,50 giây ở Dream. Hai bản nhẹ có ít lần gọi hơn X16. Theo amendment 7, cần đo chính X16 trên test trước khi kết luận về tốc độ. O chỉ lưu cây và quyết định định tuyến. O chưa cho biết SVP trên đầu ra dài.

Gói b200_branch_test.tar.gz chứa đúng cấu hình đã khóa và chỉ mang prompt. Lịch full có 480 ô trên hai model. Mỗi phương pháp sinh 14.640 mẫu, với 5 seed cho CoverageQA và Infinity-Chat, 2 seed cho CoverageQA đổi cách hỏi. Thời gian ghép cặp dùng seed đầu của từng câu, SCOUT rồi X16 trên cùng worker, tính cả quá trình lập bảng. Đây là thời gian trong phiên nhiều worker cùng dùng GPU. Chạy fast kiểm tra trước nếu cần, rồi full dùng lại checkpoint. Không chọn lại cấu hình theo fast.

### Chấm trên Mac

Chạy từ thư mục gốc Diffusion_collapse sau khi nhận tệp full. Mã chấm kiểm tra phiên bản, ID, seed, số mẫu và đủ ma trận cosine, lấy trung bình các seed trong từng câu rồi mới bootstrap ghép cặp.

    PYTHONPATH=. ~/bienkieu_env/bin/python -m experiments.reach_dev.pool.next.b200.report_x16 ~/Downloads/ket_qua_branch_test.tar.gz

Các tệp cùng thư mục gồm selection.txt, controls.txt, confirmation.txt, replay.json và source.sha256. Mảng trong replay.json theo thứ tự Acc, số đáp án đúng khác nhau, R@8.
