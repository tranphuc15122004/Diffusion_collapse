# DeferredLeft và thử nghiệm ngưỡng xác suất ở bước 7

**Giữ nguyên DeferredLeft cho xác nhận ba seed.** Ứng viên cải tiến được chọn để nghiên cứu tiếp là **DeferredLeft-M**. Tất cả số dưới đây là kết quả thăm dò trên cùng 30 câu CoverageQA DEV seed 404, mỗi câu 8 lượt. Chấm lại trên Colab CPU từ quỹ đạo LLaDA BF16 đã lưu. Chưa có dữ liệu của hai phương pháp này trên seed 505 hoặc 606 trong lần phân tích này.

## Kết quả đối chiếu trên 404

Mỗi cột ΔEH dùng chính dòng đó làm đối chứng cho phương pháp ở đầu cột. Đơn vị là số nhóm đúng khác nhau sau khi ghép cùng số hit trong từng câu, lấy trung bình 30 câu. Các giá trị không cộng trừ qua đối chứng thứ ba được.

| Đối chứng | Acc % | Recall % | ΔEH của DeferredLeft | ΔEH của DeferredLeft-M |
|---|---:|---:|---:|---:|
| Det | 70,83 | 6,335 | +0,633 | +0,608 |
| EGI | 55,00 | 6,851 | +0,161 | +0,212 |
| TLC10 | 67,50 | 8,107 | +0,377 | +0,358 |
| PL15 | 70,00 | 7,318 | +0,459 | +0,459 |
| M3 | 70,42 | 8,724 | +0,396 | +0,408 |
| Risk | 68,75 | 6,381 | +0,541 | +0,523 |
| leftFloor | 72,50 | 8,309 | +0,565 | +0,570 |
| RCD-05 | 70,00 | 7,572 | +0,369 | +0,358 |
| RCD v2 | 68,33 | 7,131 | +0,516 | +0,494 |
| DeferredLeft | 71,67 | 9,433 | 0 | −0,039 |
| DeferredLeft-M | 72,50 | 10,080 | +0,039 | 0 |

[Dữ liệu ghép cặp của bản gốc](../colab_runs/leftruns/analysis/concentration404/deferred_pairs.csv) · [Dữ liệu ghép cặp của bản cải tiến](../colab_runs/leftruns/analysis/concentration404/finalist_pairs.csv)

Bản M có thêm 2 hit trên 240 lượt so với bản gốc, gồm 4 lượt sửa đúng và 2 lượt làm sai. Trong 30 câu, số câu thắng/thua của bản M so với bản gốc lần lượt là 3/1 về accuracy, 3/2 về Recall và 2/2 về equal-hit. Khoảng bootstrap ghép cặp 95% lần lượt là [−0,83, +2,50] điểm, [−0,790, +2,751] điểm và [−0,233, +0,132] nhóm. Chưa có cơ sở nói bản M hơn bản gốc toàn diện. Cả hai cùng có 7/30 câu chỉ lặp một nhóm đúng dù có ít nhất hai hit.

Đối với M, cận dưới ΔAcc so Det là −1,67 điểm và ΔRecall so Det là +3,745 điểm nên đạt A3. ΔRecall so TLC10 là +1,973 điểm [0,099, 4,247]. ΔEH so EGI là +0,212 [−0,074, 0,541]. Với RCD-05, chênh lệch accuracy +2,50 điểm có khoảng [−0,42, +5,83]. Với v2, cả ba khoảng đều dương. Các khoảng dùng 5.000 mẫu bootstrap theo câu và chưa hiệu chỉnh cho việc lựa chọn cấu hình trên DEV.

## Cơ chế và các lần thử

[Luật gốc](deferred_left.md) giữ vị trí tin cậy nhất, chỉ được phép thay vị trí thứ hai bằng mask trái nhiều nhất một lần. Bản M áp dụng một công thức duy nhất ở mọi lượt. Gọi qₜ là xác suất đề xuất của bản gốc trước khi áp ngân sách, M₇ là tổng phần xác suất chung của 31 token từ vựng thay thế giữa bước 6 và 7, loại token từ vựng đứng đầu theo phân phối hiện tại. Trên các vị trí hợp lệ, đặt

    q'ₜ = qₜ / 2               nếu t = 1 hoặc 2
    q'₇ = 0,90                 nếu vị trí 0 còn che và M₇ ≥ 0,50
    q'₇ = 0,45 M₇              nếu vị trí 0 còn che và M₇ < 0,50
    q'ₜ = 0                    trong các trường hợp còn lại
    zₜ = min(q'ₜ, (0,90 − C)/(1 − C))
    C ← C + (1 − C) zₜ

Khi M₇ ≥ 0,50, C tăng đến đúng 0,90 nếu chưa can thiệp. Vì C là xác suất tích lũy, luật vẫn giới hạn xác suất can thiệp ở 90%. Khi M₇ thấp, giữ một phần cơ hội để không mất hết đa dạng. Ngưỡng 0,50 là giả thuyết thực nghiệm. Công thức không chứng minh token thay thế sẽ đúng. Số bước và cách lấy mẫu token giữ nguyên. [Mã](../leftloop/defer_majority.py) · [Kiểm tra lại xác suất tại 720 điểm quyết định](../leftloop/defer_finalist.py)

1. Trong [108 cấu hình đầu và 84 cấu hình tiếp theo](../colab_runs/leftruns/analysis/concentration404/grid.csv), thử các cách đo mức tập trung của token, thay đổi độ dốc và giảm can thiệp sớm. Tổng cộng 80/192 cấu hình qua ba tiêu chí trên 404. Có 57 bản còn giữ ΔEH và ΔRecall dương khi tích phân theo thời điểm thay vị trí. [Kiểm tra độ nhạy](../colab_runs/leftruns/analysis/concentration404/stress.csv).
2. Với ngưỡng cứng, cả [25 cấu hình lân cận](../colab_runs/leftruns/analysis/concentration404/neighborhood.csv) qua ba tiêu chí. Thực tế chỉ có 10 mẫu thời điểm thay khác nhau. Trên đường chưa đổi, M₇ giống nhau ở cả 8 lượt trong từng câu. Có 12 câu trên hoặc bằng ngưỡng, 18 câu dưới ngưỡng. Đây chủ yếu là tín hiệu phân biệt giữa câu. [Thống kê](../colab_runs/leftruns/analysis/concentration404/counts.json).
3. Khi chỉ dùng ngưỡng cứng với hệ số sớm 0,5, nhóm 12 câu tăng 5,021 điểm Recall so TLC10, còn nhóm 18 câu giảm 0,807 điểm. Trong nhóm dưới ngưỡng, ΔEH kỳ vọng là −0,030. [Phân tầng](../colab_runs/leftruns/analysis/concentration404/strata.csv).
4. [20 phép thử bổ sung gồm cả đối chứng](../colab_runs/leftruns/analysis/concentration404/residual.csv) điều chỉnh phần xác suất dành cho nhóm dưới ngưỡng. Chọn hệ số 0,5 cho cả can thiệp sớm và phần còn lại khi dưới ngưỡng. So với ngưỡng cứng cùng hệ số sớm, ΔEH kỳ vọng nhóm dưới ngưỡng chuyển lên +0,014. Recall kỳ vọng nhóm này vẫn thấp hơn TLC10 0,941 điểm. Bản M đổi vị trí ở 113/240 lượt, gồm 13 lượt ở bước 1, 9 ở bước 2 và 91 ở bước 7.

## Độ ổn định khi thay nhiễu vị trí

| Quy tắc | Acc kỳ vọng % | Recall kỳ vọng % | ΔEH kỳ vọng so EGI | Qua cả ba trên 4.096 lần |
|---|---:|---:|---:|---:|
| DeferredLeft | 69,94 | 8,444 | +0,040 | 626 (15,28%) |
| Chỉ xét bước 7, ngưỡng cứng | 71,21 | 8,482 | +0,049 | 2.953 (72,09%) |
| Ngưỡng cứng, hệ số sớm 0,5 | 70,83 | 8,533 | +0,073 | 1.455 (35,52%) |
| DeferredLeft-M | 70,59 | 8,667 | +0,099 | 1.150 (28,08%) |

Quy tắc chỉ xét bước 7 ổn định nhất theo phép kiểm tra này nhưng kém bản gốc 0,212 nhóm equal-hit khi so trực tiếp trên 404. Bản M ưu tiên độ phủ và equal-hit so với các baseline của bài. Lợi thế về độ ổn định so với bản gốc bị thu hẹp khi tăng xác suất can thiệp ở nhóm dưới ngưỡng. Tỷ lệ phía trên cố định nhiễu token, chỉ lấy mẫu lại thời điểm thay vị trí. Không dùng tỷ lệ này làm xác suất thành công trên seed mới.

## Xác nhận

[Kế hoạch A100](../leftloop/targets_fused3.json) chỉ chạy DeferredLeft gốc. Kiểm tra trực tiếp 240 lượt 404 với quỹ đạo lưu, sau đó mới sinh 505 và 606. Báo cáo riêng từng seed, trung bình hai seed mới và trung bình cả ba. Với mỗi câu, lấy trung bình qua các seed trước khi bootstrap theo câu. Không coi 90 cặp câu–seed là 90 câu độc lập. Có thể tái chấm phần thăm dò trên Colab CPU bằng [script](../../../scripts/defer_colab.sh) với đối số init và LF_SCORING_SESSION trỏ đến phiên CPU.
