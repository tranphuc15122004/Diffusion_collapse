# Các phương án tốt nhất trên LLaDA-8B-Instruct và CoverageQA

> **Bản chụp ngày 21/12, giữ để tra cứu.** Các số ở đây trên 30 câu DEV, trước khi có kết quả tập test. Khuyến nghị chọn GuardFloor không còn dùng: method chính bây giờ là OpenFirst, xem [pool/README.md](../pool/README.md).

**Chọn GuardFloor nếu cần một phương pháp duy nhất cho bài về collapse.** LFstart2 là đối chứng nội bộ mạnh nhất về Recall@8. PersistTail là ứng viên dự phòng có kết quả ba seed tốt về độ phủ. Chưa có bản đạt đồng thời cả ba mục tiêu trên sáu seed.

[Bảng tổng hợp](../ALL_RUNS.md) ghi nhận 412 nhánh sinh trực tiếp trên 30 câu DEV, trong đó 286 nhánh chỉ chạy seed 404 và 13 nhánh có đủ sáu seed. Mỗi câu có 8 lượt sinh mỗi seed. Bootstrap ghép cặp 5.000 lần theo 30 câu sau khi lấy trung bình seed trong từng câu. Khoảng 95% chưa hiệu chỉnh cho quá trình tìm kiếm nhiều cấu hình trên cùng tập DEV.

- **ΔEH** là chênh lệch số nhóm đúng kỳ vọng khi lấy cùng số hit với EGI cho từng cặp câu và seed. Giá trị dương tốt hơn. Khi đổi đối chứng phải tính lại theo cặp.
- **ΔR** là chênh lệch Recall@8 với TLC10, tính theo điểm phần trăm.
- **L** là cận dưới 95% của ΔAccuracy với Det, tính theo điểm phần trăm. A3 yêu cầu L ≥ −3 và recall cao hơn Det. Bộ lọc thăm dò của vòng tìm kiếm còn yêu cầu ΔEH > 0 và ΔR > 0 theo ước lượng điểm.

## Đối chiếu với tiêu chí chính thức của Phase II

Theo [khóa phát triển sau F3, mục 2–4 và 6](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md), **C2 yêu cầu A3 và Recall@8 cao hơn cả năm đối thủ**. Equal-hit với EGI là phép kiểm tra bổ sung của vòng tìm kiếm. Phép so sánh B1 dùng hai đối chứng khác. M3 RAC(3,18) là phương pháp đang được giữ theo quyết định II-E. RCD-05 nằm trong C2, còn RCD v2 là đối chiếu nội bộ bổ sung.

### Các chênh lệch ghép cặp trên sáu seed LLaDA DEV

Mỗi ô là chênh lệch của ứng viên so với phương pháp đầu dòng. Accuracy và Recall@8 tính theo điểm phần trăm, EH theo nhóm. [Các cặp đầy đủ và CI](ca_six_pairs.csv).

| Đối chứng | GuardFloor ΔAcc | ΔRecall | ΔEH | LFstart2 ΔAcc | ΔRecall | ΔEH |
|---|---:|---:|---:|---:|---:|---:|
| Strict TPP Det | −0,347 | +2,778 | +0,566 | −1,389 | +3,843 | +0,457 |
| EGI | +16,528 | +0,937 | +0,037 | +15,486 | +2,002 | −0,096 |
| TLC10 | +4,028 | +0,040 | +0,191 | +2,986 | +1,105 | +0,079 |
| PL15 | +2,292 | +0,870 | +0,328 | +1,250 | +1,935 | +0,218 |
| M3 RAC(3,18) | +2,431 | +0,448 | +0,292 | +1,389 | +1,513 | +0,174 |
| RCD-05 | +1,389 | +0,363 | +0,179 | +0,347 | +1,428 | +0,046 |
| CP15 + Risk18 | +2,153 | +1,318 | +0,330 | +1,111 | +2,383 | +0,217 |

- **A3 và C2 trên sáu seed.** Hai ứng viên đều đứng trên cả năm đối thủ về recall. Cả hai trượt A3 nên C2 cũng trượt. So với TLC10, CI 95% của ΔRecall là [−1,194, +1,163] cho GuardFloor và [−0,042, +2,561] cho LFstart2. Xếp hạng dựa trên trung bình. Không kết luận thắng có ý nghĩa thống kê.
- **B1 còn thiếu dữ liệu.** Với CP15 + Risk18, CI 95% của ΔEH lần lượt là [+0,112, +0,551] và [+0,094, +0,354]. Cận dưới ΔAccuracy tương ứng là 0,000 và −0,972 điểm. Với GuardFloor, khi tắt can thiệp thì trở về Det, do đó phải xem thêm kết quả so với Det trên cùng prior. Cận dưới này trượt. Cần Q_ctrl khớp KL và exposure riêng cho từng ứng viên cùng fork seed 303 tại lịch sử chung. Đối chứng cùng tỷ lệ can thiệp của Risk-constrained EDC không thay được Q_ctrl.
- **Phần còn lại chưa đủ dữ liệu.** Chưa có bảng tương ứng cho Dream, InfChat (A1, A2, B2, C1) hoặc kiểm tra chất lượng A4 trên InfChat và bộ ngắn cho hai ứng viên. Chưa đủ căn cứ thay M3.

### Đúng hai seed DEV quy định trong tài liệu

Trên 101 và 202, Recall@8 trung bình của LFstart2 là **10,213%**, GuardFloor **8,588%**, RCD-05 **8,440%**, TLC10 **8,163%**, PL15 **7,620%**, M3 **7,296%**, EGI **6,879%**, Det **5,362%**. Ở đây RCD-05 đứng đầu năm baseline. Bảng 101/202 (`leftruns/analysis/preview/summary.csv`, chỉ có ở máy) và [các dòng new101, new202 của GuardFloor](ca_six_summary.csv) dùng 30 câu mỗi seed. GuardFloor hơn đối thủ mạnh nhất trung bình 0,148 điểm, nhưng riêng 101 thua TLC10 0,159 điểm và riêng 202 thua RCD-05 0,182 điểm.

Cận dưới gộp 101/202 (`leftruns/analysis/preview/pairs.csv`, chỉ có ở máy) của LFstart2 là −5,000 điểm. Với GuardFloor chỉ có cận riêng từng seed −6,667 và −4,583 trong [bảng đã lưu](ca_six_results.csv). Chưa có cận gộp đúng hai seed để chấm A3 cho GuardFloor. Không lấy trung bình hai cận hoặc dùng kết quả sáu seed thay thế.

### Đọc lại vòng ba seed theo C2

Trên 404, 505, 606, TLC10 đứng đầu năm baseline với recall 8,215%. Trong [22 bản CA-EDC](ca_summary11_arms.csv), có **6 bản** qua A3 và cao hơn cả năm baseline về recall trên tập này. Theo thứ tự recall giảm dần là GuardFloor (8,601%), ConsensusSoft (8,441%), PersistMild (8,342%), CondLate (8,335%), CondAgree (8,282%) và ProbFlat (8,239%). Chỉ GuardFloor còn hơn EGI về equal-hit trong sáu bản. Tập ba seed có 404 đã dùng để chọn cấu hình. Các số này phục vụ thăm dò trên LLaDA, chưa phải xác nhận độc lập theo Phase II.

## 1. Kết quả sáu seed

Các seed là 101, 202, 404, 505, 606, 707. Mỗi dòng có 1.440 lượt. [Dữ liệu đầy đủ](../results_tables/all_arms_dev_touched.csv) và [kiểm tra ngưỡng](ca_six_goals.csv).

| Phương án | Accuracy % | Recall@8 % | L | ΔEH | ΔR |
|---|---:|---:|---:|---:|---:|
| **GuardFloor** | **70,42** | 8,370 | −4,167 | **+0,037** | +0,040 |
| **LFstart2** | 69,38 | **9,435** | −5,972 | −0,096 | **+1,105** |
| leftFloor | 70,07 | 9,020 | −4,863 | −0,147 | +0,690 |
| LFrise | 68,82 | 8,959 | −5,972 | −0,037 | +0,630 |
| RCD-05 | 69,03 | 8,007 | — | −0,104 | −0,322 |
| RCD v2 | 68,33 | 7,574 | — | −0,205 | −0,755 |
| Det | 70,76 | 5,592 | — | −0,481 | −2,737 |
| TLC10 | 66,39 | 8,330 | — | −0,163 | 0 |
| EGI | 53,89 | 7,433 | — | 0 | −0,897 |

**GuardFloor** điều chỉnh thời điểm mở vị trí đầu câu theo độ ổn định của phân phối token. Luật tối ưu độ phủ kỳ vọng với ràng buộc giữ khối lượng dự báo cho đáp án đúng. Chi tiết ở [phần 5–7](correctness_aware_coverage.md). Trên 1.440 lượt so với Det, [65 lượt được cứu, 70 lượt mất hit, 360 lượt đều đúng nhưng đổi nhóm](ca_six_effects.csv). Accuracy trung bình giảm 0,347 điểm, nhưng L thiếu 1,167 điểm để qua A3.

**Bằng chứng mạnh nhất về giảm lặp nằm ở so sánh với Det.** GuardFloor tăng Recall@8 +2,778 điểm [1,612, 4,051] và equal-hit +0,566 nhóm [0,312, 0,841] so với Det. Khi bỏ 404, hai chênh lệch vẫn đạt +2,699 điểm [1,495, 4,046] và +0,532 nhóm [0,285, 0,799]. Cùng số hit, phương pháp vẫn tìm thấy thêm nhóm đúng. Kết quả này chưa chứng minh đạt A3.

**So với các baseline mạnh**, ΔEH với EGI là +0,037 [−0,090, 0,168] và ΔR với TLC10 là +0,040 [−1,194, 1,163]. Cả hai chỉ dương ở 3/6 seed. [Bỏ 404](ca_six_results.csv), ΔEH còn −0,016, ΔR còn −0,232, L còn −4,750. Không đủ bằng chứng để tuyên bố vượt hai baseline này một cách ổn định.

**LFstart2** đặt sàn xác suất cho vị trí mask trái nhất từ bước 2. Bản này có [recall cao nhất](../LEFTFLOOR_LOOP_2026-12-19.md) và hơn TLC10 2,986 điểm accuracy, 1,105 điểm recall, 0,079 nhóm equal-hit. So với EGI, dù recall cao hơn 2,002 điểm, số nhóm đúng khi cân bằng hit lại thấp hơn 0,096. Đây là lý do chọn GuardFloor cho câu hỏi nghiên cứu về collapse.

### So trực tiếp với phương pháp của partner

Mỗi bộ ba là ΔAccuracy, ΔRecall@8 và ΔEH so với đối chứng ở đầu cột. Hai số đầu tính theo điểm phần trăm, số cuối theo nhóm. [Bảng ghép cặp và khoảng tin cậy](ca_six_pairs.csv).

| Ứng viên | RCD-05 | RCD v2 |
|---|---|---|
| GuardFloor | +1,389 / +0,363 / +0,179 | +2,083 / +0,796 / +0,266 |
| LFstart2 | +0,347 / +1,428 / +0,046 | +1,042 / +1,861 / +0,157 |

GuardFloor vẫn hơn cả hai theo ba ước lượng điểm khi loại 404. Mức hơn RCD-05 về recall lúc này chỉ còn +0,048 điểm. Trên sáu seed, khoảng 95% của ΔEH với RCD-05 là [0,001, 0,374] và với v2 là [0,083, 0,458]. Khoảng của ΔRecall với từng bản đều chứa 0.

## 2. Các lựa chọn trên ba seed 404, 505, 606

| Phương án | Accuracy % | Recall@8 % | L | ΔEH | ΔR | Kết quả |
|---|---:|---:|---:|---:|---:|---|
| GuardFloor | 71,39 | 8,601 | −2,917 | +0,006 | +0,386 | Đạt cả ba trên tập này |
| PersistTail | 71,25 | 8,828 | −3,333 | +0,042 | +0,613 | Thiếu 0,333 điểm ở A3 |
| PersistMild | 71,67 | 8,342 | −2,917 | −0,019 | +0,127 | Thiếu EH |
| CondLate | 71,67 | 8,335 | −2,500 | −0,031 | +0,120 | Thiếu EH |
| Mid561 | 71,25 | 8,454 | −3,333 | −0,106 | +0,240 | Thiếu A3 và EH |
| SpreadFlatDrift | 70,42 | 8,552 | −4,444 | −0,091 | +0,337 | Thiếu A3 và EH |
| EOSPeakTV | 72,22 | 7,534 | −2,083 | −0,216 | −0,680 | Accuracy cao, thiếu EH và recall |

Nguồn gồm [CA-EDC](ca_summary11_arms.csv), [tối ưu thời điểm](clock_three.csv) và [adaptive stopping](adaptive_three.csv). Trong [22 bản CA-EDC](ca_summary11_counts.csv), cả 22 đạt ba tiêu chí trên 404, chỉ GuardFloor đạt khi gộp ba seed. Chỉ xét 505 và 606, không bản nào hơn EGI về EH. Riêng PersistTail có ΔEH −0,121 và ΔR +0,024 trên hai seed này. Do đó lợi thế trên ba seed dễ bị chi phối bởi seed chọn cấu hình.

## 3. Risk-constrained EDC trên replay 404

6 họ, mỗi họ 3.888 cấu hình, dùng các nhánh sinh đã lưu của cùng seed 404. [10 cấu hình được chọn](redc_42_selected.csv) qua sàng lọc. Bảng dùng kỳ vọng theo ngẫu nhiên chọn thời điểm với nhiễu token đã cố định. Không có kết quả 505 hay 606 của vòng này.

| Ứng viên | Accuracy kỳ vọng % | Recall@8 kỳ vọng % | ΔEH kỳ vọng | Qua cả ba khi đổi nhiễu vị trí |
|---|---:|---:|---:|---:|
| SafePeak | **72,61** | 9,045 | +0,168 | **79,3%** |
| SafeFragile | 72,20 | 9,015 | +0,178 | 76,9% |
| CoverFragile | 72,11 | 9,033 | **+0,185** | 71,7% |
| SafeOverlap | 72,01 | **9,142** | +0,152 | 70,2% |

Tỷ lệ cuối là trên 2.048 lần đổi nhiễu vị trí ở 404. Không được diễn giải thành xác suất thành công trên seed hoặc câu mới. SafePeak có accuracy 74,17% ở một lần rút, kỳ vọng 72,61%. Khi [giữ cùng tần suất can thiệp](redc_42_matched.csv), so với chi phí cố định, SafePeak chỉ tăng 0,108 điểm accuracy, 0,005 điểm recall và giảm 0,001 nhóm EH. Khi tắt hạn mức, thời điểm thực tế chỉ đổi ở 1/240 lượt. CoverFragile có tác động rõ hơn về accuracy (+0,626 điểm) nhưng giảm 0,013 nhóm EH so với chi phí cố định. [Chứng minh](risk_constrained_coverage.md) kiểm soát tổng chi phí dự báo. Việc chuyển thành bảo đảm về độ đúng thật còn phụ thuộc sai số dự báo.

## 4. Kết luận cho bài

Giữ GuardFloor làm phương pháp chính khi phân tích khả năng giảm lặp và LFstart2 làm đối chứng về độ phủ. Kết luận phù hợp với dữ liệu là trên DEV, thay đổi thời điểm mở vị trí đầu giúp thu được thêm nhóm đúng ngay cả khi cân bằng số lượt đúng với Det. Bằng chứng hiện tại chưa đủ cho tuyên bố giữ accuracy theo A3 hoặc thắng EGI và TLC10 trên câu mới.

[Validation dở dang](../results_tables/all_arms_val_unseen.csv) chỉ có 8 câu cho hướng khác. fork7strat đạt 48,44% accuracy và 4,373% recall, Det đạt 59,38% và 8,800%. Không dùng các số này để đánh giá GuardFloor hay LFstart2. Theo [báo cáo dự án](../SUMMARY_2026-12-20.md), 95 câu test chưa mở.
