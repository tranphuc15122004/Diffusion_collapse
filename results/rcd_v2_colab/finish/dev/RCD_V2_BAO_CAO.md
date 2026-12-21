# RCD v2 · Đánh giá Phase II trên DEV
**88/88 tác vụ chính · 20,352 lượt sinh · 2 mô hình · 2 seed · K = 8**

**Q-Control seed 202 dùng L4 và batch 2.** Các đối chiếu gộp Q-Control chỉ mang tính bổ sung vì khác thiết bị, cách chia batch và chuỗi RNG.

## CONFIRMED · Phạm vi đã xác minh
Kiểm tra cấu hình và dữ liệu xác nhận 88 tác vụ hợp lệ. Không phát hiện prompt thuộc tập niêm phong hoặc bước RCD v2 chưa được chứng nhận. Hiệu chỉnh F0 trên bốn tổ hợp mô hình và tác vụ đã được kiểm tra. Chưa có kết quả xác nhận độc lập về ưu thế của RCD v2.

## EXPLORATORY · Kết quả trên DEV
Mỗi mô hình dùng cùng 30 prompt CoverageQA, 30 Infinity Chat và 24 câu ngắn. Mỗi prompt có 8 lượt sinh cho mỗi seed 101 và 202. Lấy trung bình hai seed trong prompt rồi so sánh ghép cặp. Khoảng tin cậy 95% dùng 5.000 mẫu bootstrap. Kiểm định đổi dấu hai phía dùng 10.000 lần và seed thống kê 42. Các khoảng riêng lẻ chưa điều chỉnh đa kiểm định.

### A · Có thay được M3 không?
A1 đòi SVP và Distinct-K tăng so với Det. A2 đòi SVP tăng so với M3 sau hiệu chỉnh Holm trên hai mô hình. A3 đòi Recall@8 tăng so với Det và cận dưới 95% của chênh lệch Accuracy ≥ −3 điểm phần trăm. A4 yêu cầu Compliance bộ ngắn ≥ 85% và Rep4 < 2% riêng trên từng bộ Infinity Chat và câu ngắn.

| Mô hình | A1 | ΔSVP so M3 [95%] | p Holm | A2 | A3 | A4 |
|---|---:|---:|---:|---:|---:|---:|
| Dream 7B | Đạt | +0.0078 [-0.0093, +0.0255] | 0.7951 | Trượt | Trượt | Đạt |
| LLaDA 8B | Đạt | -0.0011 [-0.0138, +0.0124] | 0.8642 | Trượt | Trượt | Đạt |

SVP là trung bình theo prompt của tỷ lệ cặp hợp lệ nhân khoảng cách cosine trung bình trong cặp hợp lệ. Nếu không có cặp hợp lệ, SVP bằng 0. Distinct-K đếm cụm câu hợp lệ bằng BGE-M3, ngưỡng cosine 0,85 và phân cụm tham lam. Recall@8 tính tỷ lệ nhóm đáp án chuẩn được tìm thấy rồi lấy trung bình theo câu. Accuracy tính tỷ lệ lượt trả lời đúng. Dấu — chỉ phần không có đủ dữ liệu.

### Dream 7B

| Chính sách | SVP | P(cặp hợp lệ) | Distinct-K | Recall % | Acc % | Tuân thủ % | Rep4 chat % | Rep4 ngắn % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RCD v2 | 0.1512 | 0.7333 | 3.5000 | 7.2691 | 60.6250 | 91.1458 | 0.3265 | 0.0000 |
| M3 | 0.1434 | 0.6631 | 3.4500 | 8.1919 | 62.0833 | 93.4896 | 0.7693 | 0.0000 |
| Det | 0.1068 | 0.5917 | 2.4833 | 6.2392 | 60.4167 | 91.9271 | 0.0304 | 0.0000 |
| P | 0.1414 | 0.6327 | 3.4000 | 6.7855 | 59.7917 | 91.9271 | 0.2367 | 0.0000 |
| Q-ctrl | 0.1310 | 0.6244 | 3.3667 | 7.9221 | 61.8750 | — | 0.3983 | — |
| RCD-05 | 0.1480 | 0.7208 | 3.5167 | 7.4046 | 61.8750 | — | 0.2528 | — |
| EGI | 0.2025 | 0.8506 | 4.4500 | 7.4646 | 55.0000 | — | 0.3561 | — |
| TLC10 | 0.1653 | 0.7488 | 3.9000 | 7.7353 | 63.1250 | — | 0.4359 | — |
| PL15 | 0.1319 | 0.5768 | 3.4167 | 7.6526 | 62.2917 | — | 0.6808 | — |

Chênh lệch lấy RCD v2 trừ đối chứng. Recall và Accuracy dùng điểm phần trăm. Kết luận không thua kém Accuracy chỉ áp dụng cho biên −3 điểm.

| Đối chứng | ΔSVP [95%] | ΔRecall [95%] | ΔAcc [95%] | Biên Acc |
|---|---:|---:|---:|---:|
| M3 | +0.0078 [-0.0093, +0.0255] | -0.9227 [-2.3401, +0.3425] | -1.4583 [-4.5833, +1.6667] | Trượt |
| Det | +0.0444 [+0.0251, +0.0649] | +1.0299 [+0.0460, +2.0405] | +0.2083 [-5.0000, +4.7917] | Trượt |
| P | +0.0098 [-0.0018, +0.0208] | +0.4836 [-0.0968, +1.0609] | +0.8333 [-1.4583, +2.9167] | Đạt |
| Q-ctrl | +0.0202 [+0.0079, +0.0329] | -0.6530 [-2.7541, +0.8641] | -1.2500 [-4.5833, +1.8750] | Trượt |
| RCD-05 | +0.0032 [-0.0128, +0.0197] | -0.1354 [-1.3764, +0.8948] | -1.2500 [-4.7917, +1.8750] | Trượt |
| EGI | -0.0513 [-0.0791, -0.0246] | -0.1955 [-1.6045, +1.0948] | +5.6250 [+1.6667, +9.5833] | Đạt |
| TLC10 | -0.0141 [-0.0308, +0.0046] | -0.4661 [-1.7867, +0.7082] | -2.5000 [-7.0833, +1.6667] | Trượt |
| PL15 | +0.0193 [+0.0015, +0.0375] | -0.3835 [-1.8553, +0.9715] | -1.6667 [-5.4167, +1.4583] | Trượt |

### LLaDA 8B

| Chính sách | SVP | P(cặp hợp lệ) | Distinct-K | Recall % | Acc % | Tuân thủ % | Rep4 chat % | Rep4 ngắn % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RCD v2 | 0.1504 | 0.7935 | 3.2333 | 7.3564 | 69.3750 | 96.0938 | 0.4785 | 0.0000 |
| M3 | 0.1515 | 0.8000 | 3.1333 | 7.2960 | 68.3333 | 95.5729 | 0.5878 | 0.0093 |
| Det | 0.1166 | 0.7595 | 2.3667 | 5.3618 | 70.4167 | 96.0938 | 0.8683 | 0.0000 |
| P | 0.1383 | 0.7631 | 3.1833 | 6.9695 | 68.1250 | 96.8750 | 0.3741 | 0.0237 |
| Q-ctrl | 0.1422 | 0.7726 | 3.2667 | 8.7205 | 66.8750 | — | 0.4859 | — |
| RCD-05 | 0.1468 | 0.7929 | 3.3167 | 8.4402 | 70.0000 | — | 0.3989 | — |
| EGI | 0.1601 | 0.7875 | 3.5667 | 6.8795 | 53.5417 | — | 1.1479 | — |
| TLC10 | 0.1604 | 0.8280 | 3.5333 | 8.1629 | 66.8750 | — | 0.5488 | — |
| PL15 | 0.1468 | 0.7595 | 3.2333 | 7.6202 | 68.1250 | — | 0.6231 | — |

Chênh lệch lấy RCD v2 trừ đối chứng. Recall và Accuracy dùng điểm phần trăm. Kết luận không thua kém Accuracy chỉ áp dụng cho biên −3 điểm.

| Đối chứng | ΔSVP [95%] | ΔRecall [95%] | ΔAcc [95%] | Biên Acc |
|---|---:|---:|---:|---:|
| M3 | -0.0011 [-0.0138, +0.0124] | +0.0604 [-2.4081, +2.2464] | +1.0417 [-2.9167, +4.7917] | Đạt |
| Det | +0.0337 [+0.0125, +0.0572] | +1.9946 [+0.7922, +3.5492] | -1.0417 [-6.2500, +3.9583] | Trượt |
| P | +0.0120 [-0.0006, +0.0252] | +0.3869 [-0.1111, +0.8833] | +1.2500 [-0.6250, +3.5417] | Đạt |
| Q-ctrl | +0.0082 [-0.0064, +0.0242] | -1.3641 [-3.4379, +0.1222] | +2.5000 [-0.6250, +5.8333] | Đạt |
| RCD-05 | +0.0035 [-0.0104, +0.0177] | -1.0838 [-2.2912, -0.0420] | -0.6250 [-4.1667, +2.2917] | Trượt |
| EGI | -0.0098 [-0.0360, +0.0136] | +0.4769 [-0.6775, +1.8389] | +15.8333 [+5.4167, +27.2917] | Đạt |
| TLC10 | -0.0100 [-0.0311, +0.0109] | -0.8066 [-2.9238, +0.7528] | +2.5000 [-2.9167, +7.7083] | Đạt |
| PL15 | +0.0035 [-0.0109, +0.0186] | -0.2639 [-2.5042, +1.5371] | +1.2500 [-2.2917, +4.7917] | Đạt |

### B · Đa dạng và cơ chế
P là CP15 + Risk18. Q-ctrl là đối chứng hiệu chỉnh theo từng mô hình và tác vụ. ΔU đo thay đổi số nhóm đúng kỳ vọng khi hai nhánh có cùng số lượt đúng. ΔD đo thay đổi khoảng cách giữa các câu hợp lệ trên phần dữ liệu chung. Ba thành phần tiếp theo phân rã ΔSVP thành tỷ lệ cặp hợp lệ, khoảng cách và phần ngoài hỗ trợ chung.

| So với | ΔU [95%] | ΔD [95%] | Cặp prompt–seed | Tỷ lệ | Khoảng cách | Ngoài |
|---|---:|---:|---:|---:|---:|---:|
| dream / P | +0.1129 [+0.0068, +0.2258] | -0.0116 [-0.0296, +0.0044] | 56/60 | +0.01344 | -0.00500 | +0.00138 |
| dream / Q-ctrl | +0.0474 [-0.0452, +0.1417] | +0.0030 [-0.0122, +0.0189] | 58/60 | +0.01547 | +0.00477 | +0.00000 |
| dream / M3 | -0.0513 [-0.1943, +0.0876] | -0.0072 [-0.0355, +0.0161] | 57/60 | +0.00907 | -0.00145 | +0.00016 |
| llada / P | +0.0708 [-0.0043, +0.1500] | +0.0151 [-0.0027, +0.0370] | 55/60 | +0.00599 | +0.00412 | +0.00190 |
| llada / Q-ctrl | -0.1162 [-0.2822, +0.0300] | +0.0028 [-0.0191, +0.0226] | 57/60 | +0.00600 | +0.00220 | +0.00000 |
| llada / M3 | +0.0717 [-0.0938, +0.2351] | +0.0059 [-0.0073, +0.0196] | 56/60 | -0.00170 | -0.00027 | +0.00083 |

### C · So sánh với các phương pháp khác
Xếp hạng dưới đây dựa trên ước lượng điểm trong từng tác vụ. Không suy ra ưu thế thống kê từ thứ hạng. SVP xét EGI, TLC10, PL15, RCD-05 và RCD v2. Recall@8 xét thêm M3.

**Dream 7B · svp** — EGI 0.20248 · TLC10 0.16527 · RCD v2 0.15120 · RCD-05 0.14799 · PL15 0.13190

**Dream 7B · recall** — M3 0.08192 · TLC10 0.07735 · PL15 0.07653 · EGI 0.07465 · RCD-05 0.07405 · RCD v2 0.07269

**LLaDA 8B · svp** — TLC10 0.16035 · EGI 0.16014 · RCD v2 0.15036 · PL15 0.14684 · RCD-05 0.14682

**LLaDA 8B · recall** — RCD-05 0.08440 · TLC10 0.08163 · PL15 0.07620 · RCD v2 0.07356 · M3 0.07296 · EGI 0.06879

### Chi phí và tần suất can thiệp
RCD v2 chỉ cho phép một lần thay đổi phân phối chọn vị trí trong phần đầu quỹ đạo. TV đo mức thay đổi phân phối so với P. Tỷ lệ bật cao không tự chứng minh cải thiện đầu ra. Thời gian dưới đây là trung bình mỗi seed, lấy run_sec, không tính nạp mô hình. So sánh thời gian chỉ mô tả lần chạy A100 này.

| Mô hình / tập | Bật | TV khi bật | TV mọi bước | NFE | GB đỉnh | v2 (s) | M3 (s) | Δ thời gian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dream / covqa | 92.5% | 0.3457 | 0.00999 | 32 | 19.8 | 189.9 | 174.0 | +9.2% |
| dream / infchat | 96.9% | 0.2950 | 0.00447 | 64 | 24.2 | 506.9 | 411.7 | +23.1% |
| dream / short24 | 98.7% | 0.2167 | 0.00668 | 32 | 19.3 | 121.6 | 110.4 | +10.1% |
| llada / covqa | 82.3% | 0.1709 | 0.00439 | 32 | 18.2 | 191.3 | 181.3 | +5.5% |
| llada / infchat | 100.0% | 0.3452 | 0.00539 | 64 | 21.1 | 486.6 | 398.6 | +22.1% |
| llada / short24 | 95.8% | 0.2992 | 0.00896 | 32 | 18.0 | 114.1 | 104.7 | +9.0% |

### CoverageQA theo số nhóm đáp án chuẩn
So sánh với P ở cùng số lượt đúng. Các tầng có ít prompt chỉ dùng để đặt giả thuyết.

| Mô hình | Đối chứng | Số nhóm | n | ΔU | ΔRecall (điểm) | ΔAcc (điểm) |
|---|---:|---:|---:|---:|---:|---:|
| dream | P | ≤5 | 2 | +0.0000 | +0.00 | +0.00 |
| dream | P | 6–15 | 7 | -0.0429 | -0.60 | +0.00 |
| dream | P | >15 | 21 | +0.1756 | +0.89 | +1.19 |
| dream | Q-ctrl | ≤5 | 2 | +0.0000 | -12.50 | -6.25 |
| dream | Q-ctrl | 6–15 | 7 | +0.0068 | -0.18 | -1.79 |
| dream | Q-ctrl | >15 | 21 | +0.0655 | +0.32 | -0.60 |
| llada | P | ≤5 | 2 | +0.0000 | +0.00 | +0.00 |
| llada | P | 6–15 | 7 | -0.0536 | +0.12 | -0.89 |
| llada | P | >15 | 21 | +0.1190 | +0.51 | +2.08 |
| llada | Q-ctrl | ≤5 | 2 | +0.0000 | -12.50 | -6.25 |
| llada | Q-ctrl | 6–15 | 7 | -0.2143 | -1.79 | +4.46 |
| llada | Q-ctrl | >15 | 21 | -0.0945 | -0.16 | +2.68 |

## FAILED / INCOMPLETE · Tiêu chí chưa đạt
Cả hai mô hình đều trượt A3. So với Det, cận dưới 95% của ΔAccuracy là −5,00 điểm trên Dream và −6,25 điểm trên LLaDA. Các khoảng đều chứa 0. Dữ liệu chưa loại trừ thiệt hại vượt biên 3 điểm, cũng chưa chứng minh Accuracy giảm. Thêm Q-ctrl không thay đổi phép so sánh này.

## HIGHEST VERIFIED RUNG · R5, đánh giá thử trên DEV
Trạng thái của trình chấm là **DIAGNOSTIC_ONLY**. Đã có đủ hai seed cho các so sánh với Det và M3. Dữ liệu này không phải tập xác nhận độc lập. Phiên bản RCD v2 có mã cấu hình `94dd95c2fd72df39`.

## EVIDENCE GAPS · Bằng chứng còn thiếu
Thiếu F2 ghép cặp seed 303 nên chưa thể hoàn tất họ 10 kiểm định B về cơ chế. Chưa có 48 ablation về tín hiệu, thời điểm và tương tác với STOP. Không suy ra tác dụng nhân quả của từng thành phần từ tỷ lệ bật hoặc ΔSVP. Không mở tập test đã niêm phong.

## RECOMMENDED NEXT · Quyết định
**Giữ M3 RAC(3,18) làm phương pháp chính.** Ưu tiên kiểm tra trên DEV xem lợi ích về nhóm đáp án còn giữ được khi hạn chế thay đổi ở các câu dễ mất lượt đúng. So sánh ghép cặp với P và M3, giữ nguyên K, lịch bước, seed và biên Accuracy. Chỉ cân nhắc khóa ứng viên mới khi đạt tiêu chí trên cả hai mô hình. Chưa có cơ sở chi thêm cho toàn bộ ablation của cấu hình này.

### Tài liệu đối chiếu
Quy tắc A/B/C lấy từ `docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md`. Chi tiết phương pháp và kế hoạch nằm ở tài liệu 05 và 06 cùng thư mục. Chỉ số gốc và khoảng tin cậy lưu trong `rcd_v2_dev_summary.json`. Bảng chi tiết tiếng Anh nằm trong `RCD_V2_DEV_REPORT.md`.
