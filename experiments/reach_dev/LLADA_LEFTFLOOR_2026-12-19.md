# Có phương pháp nào vượt các baseline trên LLaDA?

**Chọn leftFloor để phát triển tiếp, giữ RCD-05 làm đối chứng chính về collapse.** Trên cả bốn seed, leftFloor đạt 71,67% accuracy và 9,316% Recall@8. Hai chỉ số cao hơn RCD-05 ở từng seed. Trên hai seed kiểm tra, RCD-05 tìm được nhiều nhóm đúng hơn và ít lặp một nhóm hơn. Vì vậy tuyên bố mạnh nhất hiện tại là leftFloor có triển vọng cải thiện accuracy và macro Recall trên CoverageQA DEV. Chưa chứng minh ưu thế về giảm collapse so với RCD-05.

## Vòng sàng lọc 37 cấu hình

Tập CoverageQA DEV, 30 câu, hai seed 101 và 202, mỗi câu 8 lượt sinh mỗi seed. Dùng lại đúng 13 mốc và 16 phương pháp trong [vòng trước](LLADA_SWEEP_16_2026-12-18.md), thêm 8 phương pháp dưới đây. So sánh theo từng câu, có đủ 60 cặp câu × seed mỗi phương pháp. Cột ΔEH dùng số nhóm đúng chênh lệch sau rút cùng số hit so với Risk. L là cận dưới CI 95% của ΔAccuracy so với Det, tính bằng điểm phần trăm.

| Phương pháp | Thay đổi | Acc (%) | Recall@8 (%) | Nhóm | ΔEH | L |
|---|---|---:|---:|---:|---:|---:|
| **leftFloor** | Từ t=4 chỉ bảo vệ mask trái nhất trước STOP | **72,08** | **9,845** | **1,783** | +0,262 | −3,34 |
| delay3 | Bật sàn từ t=3 | 70,21 | 8,885 | 1,667 | +0,202 | −3,75 |
| until0 | Bật từ t=4 khi vị trí 0 còn mask | 70,21 | 8,797 | 1,633 | +0,177 | −3,96 |
| visibleFloor | Giảm trọng số theo xác suất còn hiển thị | 70,21 | 8,693 | 1,617 | +0,160 | −3,96 |
| delay5 | Bật sàn từ t=5 | 69,79 | 8,225 | 1,583 | +0,147 | −4,38 |
| first3 | Ưu tiên vị trí trái nhất một lần t=3 | 68,13 | 7,773 | 1,567 | +0,123 | −7,92 |
| first5 | Ưu tiên vị trí trái nhất một lần t=5 | 67,71 | 7,519 | 1,550 | +0,148 | −6,88 |
| after0 | Bật từ t=4 sau khi vị trí 0 đã ghi | 68,13 | 6,969 | 1,417 | 0 | −6,88 |

**leftFloor dẫn đầu 37 cấu hình theo các trung bình accuracy, Recall và nhóm đúng trên hai seed sàng lọc**. Trong 8 biến thể mới, nó cũng dẫn đầu Recall trên từng seed riêng với 9,43% và 10,26%. Cận dưới ΔAccuracy so với Det là −3,339 điểm, vẫn thấp hơn ngưỡng −3. Mức xếp hạng này chưa chứng minh phương pháp vượt tất cả đối chứng.

| leftFloor trừ đối chứng | ΔAcc, điểm % | ΔRecall, điểm % [CI 95%] | ΔEH [CI 95%] | Số câu Recall tăng / giảm |
|---|---:|---:|---:|---:|
| Risk | +3,96 | +2,88 [+0,96, +5,79] | +0,262 [+0,116, +0,425] | 13 / 1 |
| RCD v2 | +2,71 | +2,49 [+0,45, +5,49] | +0,197 [+0,044, +0,376] | 11 / 3 |
| floorDelay | +1,88 | +1,05 [+0,14, +2,22] | +0,086 [−0,027, +0,231] | 7 / 2 |
| RCD-05 | +2,08 | +1,41 [−0,25, +3,73] | +0,028 [−0,143, +0,224] | 7 / 7 |

Hai câu `covqa_134` và `covqa_015` đóng góp lần lượt +0,833 và +0,556 điểm vào ΔRecall so với RCD-05. So với RCD-05, leftFloor cứu được 28 hit và mất 18 trong 480 lượt ghép. Trong +1,405 điểm Recall, phần còn lại sau cân bằng hit là +0,509 điểm, phần đi kèm số hit chênh nhau là +0,896 điểm. Khoảng tin cậy của cả ΔRecall và ΔEH đều chứa 0. p Holm cho ΔEH so với Risk là 0,0128 trong họ 8 phương pháp, còn p Holm cho ΔRecall so với RCD-05 là 1,0. Không suy ra xác suất phương pháp đúng hay sai từ các p này.

## Điều ablation hé lộ

- **Phần tác động quan sát được nằm trước quyết định ở vị trí 0.** So với floorDelay, until0 đổi thứ tự 16/480 lượt, chỉ đổi một văn bản và không đổi nhãn nào. So với Risk, after0 đổi thứ tự 8/480 lượt và không đổi văn bản nào. Sàn sau vị trí 0 chỉ thực sự ràng buộc trung bình 0,18 bước, tổng KL 0,0012 nat. Tín hiệu âm này có thể do sàn hầu như không kích hoạt. Chưa kết luận can thiệp khác sau vị trí 0 cũng vô ích.
- **Tập trung sàn vào vị trí trái nhất** nâng tỷ lệ ghi vị trí 0 trong t=4…7 lên 14,8% so với 9,8% của floorDelay. Số bước sàn thực sự ràng buộc tăng từ 12,14 lên 13,55, tổng KL từ 0,659 lên 1,014 nat. Vì vậy tác dụng của chọn đúng vị trí còn lẫn với liều can thiệp. Xem [dẫn xuất nghiệm KL](LLADA_SWEEP_16_2026-12-18.md#vì-sao-cần-kiểm-tra-leftfloor-riêng) và [mã thử nghiệm](round2_policy.py).
- **Thay đổi thời điểm đơn thuần chưa đủ.** delay3, floorDelay, delay5 cho 8,89%, 8,80%, 8,23% Recall. First3, First4, First5 lần lượt 7,77%, 8,42%, 7,52%. Điểm tốt của t=4 trong họ một lần chưa chuyển thành quy luật chung cho họ nhiều bước.

## Kiểm tra độ ổn định với nhiễu mới

Quy tắc chọn được giữ cố định trước khi lấy mẫu mới. Chọn một cấu hình từ 16 bản cũ và một từ 8 bản mới, lọc theo trung bình ΔAccuracy ≥−3 điểm so với Det và ΔEH >0 so với Risk, rồi ưu tiên Recall. [Tên đã khóa](colab_runs/llada_continued/new_lock.json) là floorBand và leftFloor. Chạy lại cả hai cùng 6 mốc trên seed 404 và 505, cùng 30 câu. Các seed này kiểm tra nhiễu lấy mẫu. Chưa đánh giá tổng quát hóa sang câu mới.

### Kết quả trên seed 404 và 505

| Phương pháp | Accuracy (%) | Recall@8 (%) | Nhóm đúng | ΔEH Risk |
|---|---:|---:|---:|---:|
| **leftFloor** | **71,25** | **8,786** | 1,633 | +0,054 |
| RCD-05 | 69,79 | 8,275 | **1,733** | **+0,148** |
| floorDelay | 70,42 | 8,037 | 1,600 | +0,009 |
| floorBand | 69,17 | 8,037 | 1,633 | +0,086 |
| RCD v2 | 67,50 | 7,549 | 1,583 | +0,048 |
| First4 | 67,92 | 7,292 | 1,550 | +0,050 |
| Risk | 67,50 | 6,890 | 1,500 | 0 |
| Det | 70,21 | 5,927 | 1,233 | −0,253 |

**Điều lặp lại.** leftFloor dẫn đầu accuracy và Recall trong 8 cấu hình chạy lại. So với Det, ΔRecall đạt +2,86 điểm [1,17, 5,07], ΔAccuracy +1,04 điểm [−2,71, +5,21]. Trên riêng hai seed này, phương pháp qua ngưỡng số học A3. So với RCD v2, ΔAccuracy +3,75 điểm [1,46, 6,25], ΔRecall +1,24 điểm [−0,52, 3,53].

**Điều chưa lặp lại.** Trên seed mới, leftFloor có ΔEH so với Risk +0,054 [−0,097, +0,222] so với +0,262 khi sàng lọc. So trực tiếp với RCD-05, ΔAccuracy là +1,46 điểm [−0,83, +3,75], ΔRecall +0,51 điểm [−0,88, +2,57], ΔEH **−0,105** [−0,225, +0,011]. Trong +0,51 điểm Recall có −0,26 điểm ở cùng số hit và +0,77 điểm đi kèm chênh lệch hit. Có 5 câu tăng Recall, 10 câu giảm, 15 câu hòa. Bỏ riêng `covqa_134` trong phân tích độ nhạy thì ΔRecall chuyển thành −0,33 điểm.

| Biểu hiện collapse trên 60 cặp câu và seed mới | leftFloor | RCD-05 |
|---|---:|---:|
| Không có hit | 10 | 11 |
| Có ≥2 lượt đúng nhưng cùng một nhóm | 19 | 12 |
| Có ≥2 nhóm đúng | 29 | 35 |

Trên 46 cặp có ≥2 hit cả hai bên thuộc 23 câu, xác suất hai lượt đúng thuộc hai nhóm khác nhau của leftFloor thấp hơn RCD-05 5,03 điểm [−10,60, +0,34]. Độ bất định còn lớn. Quan sát này đặt giới hạn cho tuyên bố giảm collapse.

### Tổng hợp cả bốn seed

Chỉ 8 cấu hình có đủ 4 seed. Mỗi cấu hình có 960 lượt sinh. Bảng này trộn dữ liệu dùng để chọn và dữ liệu chạy lại, chỉ dùng mô tả. Vẫn tính Recall trên 8 lượt mỗi lần.

| Cấu hình | Acc (%) | Recall@8 (%) | Nhóm đúng | ΔEH Risk | L so với Det |
|---|---:|---:|---:|---:|---:|
| **leftFloor** | **71,67** | **9,316** | 1,708 | +0,158 | −2,92 |
| floorBand | 69,17 | 8,427 | 1,633 | +0,126 | −5,42 |
| floorDelay | 70,31 | 8,417 | 1,617 | +0,093 | −4,06 |
| RCD-05 | 69,90 | 8,357 | **1,717** | **+0,200** | −4,27 |
| First4 | 68,65 | 7,857 | 1,608 | +0,122 | −6,25 |
| RCD v2 | 68,44 | 7,453 | 1,550 | +0,059 | −6,46 |
| Risk | 67,81 | 6,930 | 1,458 | 0 | −6,56 |
| Det | 70,31 | 5,644 | 1,200 | −0,230 | 0 |

| Seed | leftFloor Acc / Recall (%) | RCD-05 Acc / Recall (%) |
|---|---:|---:|
| 101 | 70,00 / 9,43 | 68,75 / 8,04 |
| 202 | 74,17 / 10,26 | 71,25 / 8,84 |
| 404 | 72,50 / 8,31 | 70,00 / 7,57 |
| 505 | 70,00 / 9,26 | 69,58 / 8,98 |

Cả bốn lần đều tăng hai trung bình so với RCD-05 nhưng trên cùng các câu. CI 95% ghép cặp theo câu cho ΔAcc +1,77 điểm [−0,52, +4,06], ΔRecall +0,96 điểm [−0,45, +3,05], ΔEH trực tiếp −0,038 [−0,152, +0,093]. Không lấy hiệu hai cột ΔEH Risk để suy ra ΔEH trực tiếp. Phân rã ΔRecall gồm +0,124 điểm khi cùng hit và +0,834 điểm phần dư. Khi hợp cả 32 lượt mỗi câu, leftFloor đạt 2,433 nhóm so với 2,333 ở RCD-05. ΔEH gộp +0,061 [−0,094, +0,226]. Chưa thể kết luận trần số nhóm tiếp cận được đã tăng.

### Điểm đáng theo đuổi cho bài báo

| Tầng số nhóm chuẩn | Số câu | ΔAcc, điểm % | ΔRecall, điểm % | ΔEH trực tiếp |
|---|---:|---:|---:|---:|
| ≤5 | 2 | +9,38 | +12,50 | +0,083 |
| 6–15 | 7 | +4,02 | +2,29 | +0,149 |
| >15 | 21 | +0,30 | −0,59 | −0,112 |

Tất cả chênh lệch ở đây là leftFloor trừ RCD-05 trên bốn seed. Khi bỏ hai câu `covqa_134` và `covqa_015` để xem độ nhạy, ΔRecall chuyển từ +0,96 thành −0,24 điểm [−0,73, +0,28]. Trên 21 câu có nhiều hơn 15 nhóm chuẩn, ΔRecall là −0,59 điểm [−1,12, −0,07]. Đây là phân tích thăm dò, các tầng có thể lẫn ảnh hưởng của chủ đề và mẫu câu. Các kết luận chính vẫn giữ đủ 30 câu.

**Hướng thử tiếp theo.** Kiểm tra giả thuyết bảo vệ vị trí đầu giúp lấy được hit khó, trong khi tập trung toàn bộ sàn vào đó có thể làm mất nhóm trên câu nhiều đáp án. So sánh leftFloor với RCD-05 được khớp mức KL và exposure, đồng thời thử chia sàn cho hai vị trí hợp lệ đầu tiên khi cạnh tranh lexical ở vị trí thứ hai còn cao. Chỉ dùng phân phối token và mask hiện hành. Không dùng G, nhãn, mẫu khác hoặc phân loại câu bằng kết quả chấm để chọn chính sách. Dùng fork cùng lịch sử để kiểm tra vị trí đầu thay đổi có dẫn đến nhóm mới hay chỉ cứu hit. Điều kiện để nâng thành tuyên bố giảm collapse là tăng equal-hit so với RCD-05, Risk và đối chứng khớp trên prompt chưa dùng, cùng với bảo toàn accuracy. Đây là đề xuất nghiên cứu, chưa chạy và chưa xác lập tính mới.

## Dữ liệu kiểm chứng

- [Bảng vòng 2 và CI](colab_runs/llada_continued/round2/RESULTS.md), [đối chiếu trực tiếp](colab_runs/llada_continued/round2/report.json), [kiểm tra thay đổi vị trí và nhóm](colab_runs/llada_continued/audit18/diag2_final.json), [kết quả các seed và độ nhạy](colab_runs/llada_continued/audit18/cross_final.json).
- [Checkpoint 16 phương pháp](colab_runs/llada_continued/sweep18.remote.tar.gz) và [checkpoint vòng 2](colab_runs/llada_continued/round2.remote.tar.gz) đều có 960 batch, [SHA-256](colab_runs/llada_continued/SHA256SUMS) khớp Colab. Vòng 2 gồm 480 batch sàng lọc và 480 batch chạy lại. Tổng cộng 21.600 lượt sinh nếu tính cả 780 batch đối chứng sẵn có. Các phiên Colab bị thu hồi giữa chừng được khôi phục từ checkpoint và kiểm tra mã trước khi chạy tiếp. Tất cả lượt sinh thực hiện trên A100.
- Cùng cách chấm và kiểm định như [báo cáo 16 phương pháp](LLADA_SWEEP_16_2026-12-18.md). Số nhóm chuẩn dùng để chấm có thể thiếu đáp án hợp lệ. Các kết quả chỉ áp dụng cho tập DEV này. Chưa có đánh giá độc lập trên dữ liệu mới, Dream, InfChat hoặc kiểm tra chất lượng A4.
