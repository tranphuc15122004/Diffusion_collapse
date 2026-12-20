# DeferredLeft trên CoverageQA DEV

**Ứng viên duy nhất để xác nhận là DeferredLeft.** Một luật chọn vị trí cố định áp dụng cho cả tám lượt, mỗi lượt có trạng thái riêng. Chỉ kết quả sàng lọc 404 đã có sẵn. Báo cáo này dùng 30 câu × 8 lượt, 32 bước LLaDA-8B-Instruct BF16. [Cấu hình khóa trước khi xác nhận](../leftloop/targets_fused3.json) · [Mã chọn vị trí](../leftloop/fused.py)

## Luật chọn vị trí

Ở mỗi bước, giữ vị trí có độ tin cậy cao nhất trong hai vị trí của Det. Tối đa một lần trong cả quá trình, vị trí thứ hai có thể được thay bằng mask còn trống ngoài cùng bên trái. Mask phải nằm trước STOP đã mở và chưa nằm trong hai vị trí của Det. Quy tắc chỉ dùng phân phối hiện tại và bước trước, không nhìn đáp án hoặc các lượt bên cạnh. Luật lấy mẫu token giữ nguyên.

Đánh số bước từ 0. Gọi hᵥ là giá trị nhỏ hơn giữa hai xác suất sau nucleus liên tiếp của token v tại mask trái. Xét 32 token từ vựng đứng đầu theo xác suất hiện tại, loại token đứng nhất. Gọi h là hᵥ của token thứ hai và M là tổng hᵥ của 31 token còn lại sau khi loại token đứng nhất. Gọi Δ là độ hụt tin cậy so với vị trí thứ hai của Det, G là giá trị Gini nhỏ hơn giữa mask trái và vị trí giữ lại, TV là khoảng cách biến thiên toàn phần qua hai bước tại mask trái.

Ở bước 1 và 2, chọn q cực đại hóa

    J(q) = [1 − (1 − qh)⁸]/8 − (0,10Δ + G + 0,25TV)q − q²/2,    0 ≤ q ≤ 0,35.

Đạo hàm bậc hai bằng −7h²(1−qh)⁶−1 < 0 nên nghiệm là duy nhất. Dùng 24 lần chia đôi trên miền khả thi. Đại lượng đầu là mô hình thay thế cho xác suất thấy một token thay thế trong tám lần thử độc lập cùng xác suất qh. Lập luận này chỉ bảo đảm nghiệm tối ưu của hàm thay thế. Nó không chứng minh token đó đúng hoặc tương ứng với một nhóm đáp án mới.

Ở bước 7, nếu vị trí 0 vẫn bị che, đặt q = 0,9 min(M,1). Ở các bước còn lại và khi không hợp lệ, q = 0. Với C khởi tạo bằng 0, đặt

    z = min(q, max(0, (0,9 − C)/(1 − C)))
    C ← C + (1 − C)z.

Khi chưa can thiệp, dùng z làm xác suất thay vị trí. Sau lần thay đầu tiên, mọi bước còn lại dùng hai vị trí của Det. Theo quy nạp C ≤ 0,9 trên đường chưa can thiệp, vì thế xác suất can thiệp tích lũy không vượt 0,9 khi cố định nhiễu token. Đây là giới hạn tần suất can thiệp, không phải giới hạn suy giảm accuracy.

## Bằng chứng trên seed 404

[Toàn bộ 8.192 cấu hình](../colab_runs/leftruns/analysis/fusion404/screen.csv) · [So sánh trực tiếp](../colab_runs/leftruns/analysis/rank_all/direct.csv) · [Đối chứng của partner](../colab_runs/leftruns/analysis/targets_fuse404/partners.csv)

Chấm lại từ các quỹ đạo đã lưu trên Colab CPU. Đã kiểm tra trùng 2.400 quyết định của 10 cấu hình cũ. Trong 2¹³ tổ hợp có 1.900 mẫu thời điểm can thiệp khác nhau và 1.238 mảng nhóm đáp án khác nhau. 900 cấu hình qua A3, ΔEH so EGI dương và ΔRecall so TLC10 dương. Sau khi yêu cầu hai chênh lệch vẫn dương khi bỏ từng câu và khi lấy kỳ vọng theo nhiễu chọn vị trí, còn 82 cấu hình, tương ứng 35 mảng nhóm. Chọn theo Recall rồi ΔEH, accuracy và ít thành phần hơn khi hòa. Đây là lựa chọn sau khi xem DEV. Bảng lịch sử gồm 262 bản cũ và một ứng viên đã chọn, không cộng dồn với bảng 8.192 cấu hình.

| Luật | Accuracy % | Recall % | Cận dưới ΔAcc vs Det | ΔEH vs EGI |
|---|---:|---:|---:|---:|
| DeferredLeft | 71,67 | 9,433 | −2,50 | +0,161 |
| Chỉ mở cơ hội tại bước 7, RecT7W2K1 | 70,83 | 8,633 | −2,92 | +0,034 |
| Bỏ bước 7 | 70,83 | 7,253 | −2,50 | −0,236 |
| Cho phép can thiệp từ bước 0 | 70,42 | 8,309 | −4,17 | +0,095 |
| Mở rộng cửa sổ sớm đến hết bước 7 | 70,42 | 8,287 | −5,00 | +0,060 |
| Dùng cả 31 token trong mục tiêu sớm | 70,83 | 8,491 | −3,75 | +0,113 |
| Bỏ phạt TV | 71,25 | 9,100 | −2,92 | +0,161 |
| Tăng hệ số Δ từ 0,10 lên 0,25 | 72,08 | 9,052 | −1,67 | +0,110 |

Điểm chung duy nhất của cả 82 cấu hình là cơ hội ở bước 7. Trong 240 lượt, 19 lượt đổi ở bước 1, 17 ở bước 2, 74 ở bước 7 và 130 không đổi. So Det có 6 lượt sai thành đúng và 4 lượt đúng thành sai. So với chỉ can thiệp ở bước 7, luật đầy đủ tăng Recall trên 6 câu, giảm trên 0 câu. Equal-hit tăng trên 7 câu, giảm trên 0 câu. Đây là hiệu ứng quan sát được trong tập đã dùng để chọn cấu hình.

Chênh lệch so RCD-05 là +1,67 điểm accuracy, +1,86 điểm Recall, +0,369 nhóm equal-hit. So v2 là +3,33 điểm, +2,30 điểm và +0,516 nhóm. Tính equal-hit trực tiếp cho từng cặp bằng kỳ vọng số nhóm khi lấy cùng số hit không hoàn lại.

## Độ bất định

Bootstrap ghép cặp 5.000 lần theo câu. Khoảng 95% của ΔAcc so Det là [−2,50, +4,17] điểm, ΔRecall so TLC10 là [−0,006, +2,874] điểm và ΔEH so EGI là [−0,074, +0,442] nhóm. Cả ba chứa 0, chưa tính thiên lệch do chọn cấu hình. A3 chỉ yêu cầu cận dưới ΔAcc ≥ −3 điểm và Recall cao hơn Det.

Khi cố định nhiễu token và tích phân theo thời điểm can thiệp, accuracy kỳ vọng giảm xuống 69,94%, Recall còn 8,444%, ΔEH còn +0,040. Trong [4.096 lần lấy mẫu lại thời điểm can thiệp](../colab_runs/leftruns/analysis/targets_fuse404/sensitivity.json), 1.082 lần đạt A3, 2.859 lần thắng EGI, 2.830 lần thắng TLC10 và 626 lần đạt cả ba (15,28%). Đây là chẩn đoán có điều kiện trên cùng bộ quỹ đạo 404. Các lượt này không cung cấp seed sinh token mới.

Bước xác nhận trên A100 kiểm tra lại thời điểm can thiệp, token, thứ tự, văn bản và nhóm của đủ 240 lượt 404 trước khi chạy 505 và 606. Dùng hai seed mới làm đánh giá chính và báo cáo riêng trung bình cả ba vì 404 đã qua chọn lọc. Cả ba vẫn dùng cùng bộ câu hỏi DEV.
