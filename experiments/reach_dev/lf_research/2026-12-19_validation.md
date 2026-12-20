# Từ sàn lexical đến quyết định thay một vị trí trên LLaDA

[Toán và chứng minh](derivation.md) · [Kế hoạch và giả thuyết](plan.md) · [18 nguồn](sources.csv) · [Kiểm tra số](checks.json) · [Các vòng trước](../LF_TARGETS_2026-12-19.md)

## Thiết kế và giới hạn của bằng chứng

Thử trên LLaDA-8B-Instruct BF16, CoverageQA DEV 30 câu, seed 404, 8 lượt độc lập mỗi câu, 32 NFE, 2 vị trí mỗi bước, 64 token, nhiệt độ 0,6 và top-p 0,95. Toàn bộ lượt sinh và thống kê chạy trên Colab A100. Mỗi bản phải tăng Recall so với Det, có cận dưới bootstrap ghép cặp 95% ΔAccuracy so với Det ≥ −3 điểm, tăng equal-hit so với EGI và tăng Recall so với TLC10. Chỉ bổ sung seed 505 và 606 sau khi đạt. So sánh bổ sung với RCD-05 và RCD v2. Chênh lệch accuracy và Recall là điểm phần trăm, ΔEH là nhóm đúng sau khi rút cùng số hit trong từng cặp. Các CI theo 30 câu không hiệu chỉnh cho toàn bộ quá trình tìm kiếm trên DEV.

| Bản đối chiếu | Accuracy (%) | Recall@8 (%) |
|---|---:|---:|
| Strict TPP Det | 70,83 | 6,335 |
| EGI của repo | 55,00 | 6,851 |
| TLC10 của repo | 67,50 | 8,107 |
| RCD-05 | 70,00 | 7,572 |
| RCD v2 | 68,33 | 7,131 |

[Đối chiếu lại 32 bản cũ và hai bản gốc với partner](../colab_runs/leftruns/analysis/previous32/partners.csv). Trên 404, chưa bản nào trong 32 bản mới trước vòng 5 cùng vượt cả hai bản partner trên ba trung bình. Các con số trên không thay thế bảng F3 của nhóm.

## Đối chiếu văn liệu và phản biện

1. **Độ ổn định đã có tiền lệ nào?** [SWD](sources/23_swd.md), [LESS](sources/11_less.md) và [SAFE](sources/24_safe.md) đã dùng các dạng ổn định hoặc biến động trong giải mã. [Tóm tắt thứ tự](findings/F1_order.md). Không xem riêng việc thêm cổng ổn định là đóng góp mới.
2. **Nhiều token khác nhau có nghĩa là nhiều đáp án đúng hơn?** [EGI](sources/21_egi.md) tách hiệu ứng lọc token và chọn vị trí. [TLC](sources/22_tlc.md) điều khiển độ ngẫu nhiên của thứ tự. [Semantic Uncertainty](sources/25_semantic_uncertainty.md) phân biệt bề mặt và nghĩa. [Tổng hợp](findings/F2_diversity.md). Một lượng lớn token lexical có thể cùng dẫn về một nhóm hoặc cùng sai. Cần đo trực tiếp bằng nhãn sau sinh.
3. **Ghi cùng một token chắc chắn có bảo vệ sự thật?** [Lý thuyết sai số](sources/01_parallel_error.md), [thực nghiệm đa model](sources/02_acl_parallelism.md) và [CAPDEC](sources/03_capdec.md) gợi ý cần xét phụ thuộc. Cận Gini ở đây áp dụng cho mọi luật chung khớp hai biên. Khi model sai biên, cận phải thêm phần sai số ước lượng. Nó không dự báo trực tiếp accuracy.
4. **Tăng trên một seed có thể chỉ là chọn trúng cấu hình?** Có. [Nghiên cứu tương tác lịch và mô hình](sources/04_proxy.md) là động cơ cho kiểm tra ghép lịch sử. [Rarefaction và các cận](findings/F3_bounds.md) giải thích giới hạn của chỉ số thay thế. Đánh giá chính thức còn cần prompt mới. Các nguồn chủ yếu là bài toán học, bài thực nghiệm, mã và tài liệu dự án. Chưa có ba nguồn độc lập khác loại xác nhận hiệu quả của chính thuật toán mới, chưa xác nhận tính mới toàn diện.

## Vòng 5 · Dùng độ thay đổi tại cùng một vị trí

[Kế hoạch](../leftloop/targets5.json) · [Chỉ số](../colab_runs/leftruns/analysis/targets5/goals.csv) · [Partner](../colab_runs/leftruns/analysis/targets5/partners.csv) · [CI ghép cặp](../colab_runs/leftruns/analysis/targets5/pairs.csv)

Lấy TV giữa hai phân phối sau nucleus ở cùng mask trái nhất L. Soft nhân sàn với (1−TV)². Hard tắt sàn khi TV>0,25. Lock còn tăng mạnh ưu tiên cặp top 2 nếu không ổn định. Wait giữ nguyên prior có thưởng cho vị trí chắc chắn ở bước 0, bật sàn từ bước 1. Both thay ngưỡng TV thành 0,35 và chỉ bật khi confidence dưới 0,75. Reverse đảo điều kiện ổn định, không thêm ưu tiên top 2 nên chưa cô lập được tác dụng của việc đảo dấu.

| Bản | Acc | Recall | L so Det | ΔEH EGI | ΔR TLC10 | ΔEH RCD-05 | ΔEH v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| S24soft | 67,50 | 9,687 | −8,33 | +0,076 | +1,580 | +0,241 | +0,381 |
| S24hard | 67,92 | 9,237 | −7,92 | +0,056 | +1,130 | +0,193 | +0,337 |
| S24lock | 68,33 | 9,407 | −7,92 | +0,098 | +1,300 | +0,259 | +0,397 |
| S24wait | 70,83 | 9,986 | −5,42 | +0,026 | +1,879 | +0,147 | +0,277 |
| S24both | 71,25 | 9,468 | −5,00 | −0,095 | +1,361 | +0,018 | +0,150 |
| S2soft | 67,50 | 8,439 | −9,58 | −0,152 | +0,332 | −0,012 | +0,132 |
| S24later | 67,92 | 9,237 | −7,92 | +0,059 | +1,130 | +0,193 | +0,337 |
| S24reverse | 67,92 | 8,262 | −6,25 | −0,132 | +0,155 | +0,013 | +0,150 |

**Trì hoãn sàn ở bước đầu có ích trên seed này.** S24lock và S24wait chỉ khác thời điểm bật sàn. Accuracy tăng từ 68,33 lên 70,83 và Recall tăng từ 9,407 lên 9,986, nhưng ưu thế EH với EGI giảm từ +0,098 xuống +0,026. Trong các bước t=1…3, tín hiệu cho phép sàn ở S24wait trung bình 85% lượt, so với 56,94% ở S24both. Tỷ lệ này chưa phản ánh số lần ràng buộc thực sự làm đổi prior.

**So trực tiếp với partner.** S24wait và S24both là hai bản đầu trong loạt 40 cấu hình vượt cả RCD-05 và RCD v2 ở cả ba trung bình trên 404. Với S24wait, ΔAcc, ΔRecall, ΔEH so với RCD-05 là +0,83 [−3,33, +4,58], +2,415 [+0,303, +5,048], +0,147 [−0,069, +0,376]. So với v2 lần lượt +2,50 [−1,25, +5,83], +2,855 [+0,764, +5,411], +0,277 [+0,049, +0,542]. Nếu bỏ hai câu covqa_015 và covqa_134, ΔEH vẫn +0,126 và +0,266 với hai bản partner nhưng thành −0,067 với EGI.

**Giới hạn.** S24wait bằng Det về accuracy trung bình. Có 7 câu tăng và 5 câu giảm, riêng covqa_109 mất 4 hit trên 8. CI là [−5,42, +4,58]. Với TLC10, trong +1,879 điểm Recall chỉ +0,222 điểm từ phần cân bằng hit, còn +1,657 điểm dư. Ở tầng >15 nhóm, S24wait thua EGI 0,090 nhóm equal-hit. H1 được hỗ trợ một phần trên DEV, chưa xác nhận một hiệu ứng tổng quát. 0/8 qua cả ba tiêu chí. Vòng tiếp theo dùng một lần thay vị trí có ngân sách xác suất để giảm thay đổi ở những câu vốn đã đúng.

## Vòng 6 · Thay tối đa một vị trí ở một bước

[Toán](derivation.md) · [Kế hoạch](../leftloop/targets6.json) · [Bảng điểm](../colab_runs/leftruns/analysis/targets6/goals.csv) · [Partner](../colab_runs/leftruns/analysis/targets6/partners.csv) · [Trước và sau khi đổi](action_diag.csv) · [CI](../colab_runs/leftruns/analysis/targets6/pairs.csv)

Giữ vị trí có confidence cao nhất của Det, cho phép đổi vị trí thứ hai thành mask trái nhất trước biên dừng. Từ t=0…7, chọn xác suất đổi bằng nghiệm của bài toán lõm ở mục 3 của phần toán. Khi đã đổi, theo Det cho hết lượt. H70 dùng ngân sách 0,70, trần 0,24 mỗi bước, α=0,25, ρ=1, λ=1. Hflat chọn luôn trần khả thi, H35 giảm ngân sách, H90 tăng cả ngân sách lẫn trần lên 0,90 và 0,35. Hwait bắt đầu từ bước 1, Hcurrent bỏ lịch sử, Hcheap và Hsafe thay chi phí. Số lượt đổi trên tổng 240 lượt cho biết mức can thiệp thực tế.

| Bản | Lượt đổi | Acc | Recall | L so Det | ΔEH EGI | ΔR TLC10 | ΔEH RCD-05 | ΔEH v2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hflat | 177 | 66,67 | 7,793 | −9,17 | +0,004 | −0,314 | +0,169 | +0,322 |
| H70 | 162 | 67,92 | 7,700 | −8,33 | −0,003 | −0,407 | +0,165 | +0,318 |
| H35 | 78 | 69,58 | 7,122 | −5,00 | −0,188 | −0,985 | −0,059 | +0,076 |
| H90 | 183 | 70,42 | 8,829 | −5,42 | +0,075 | +0,722 | +0,264 | +0,404 |
| Hwait | 159 | 67,92 | 7,888 | −7,50 | −0,034 | −0,219 | +0,142 | +0,290 |
| Hcurrent | 163 | 67,92 | 7,700 | −8,33 | −0,003 | −0,407 | +0,165 | +0,318 |
| Hcheap | 160 | 67,50 | 7,700 | −8,33 | +0,004 | −0,407 | +0,169 | +0,322 |
| Hsafe | 146 | 68,33 | 7,598 | −8,33 | −0,030 | −0,509 | +0,112 | +0,262 |

**Kiểm tra đường sinh.** Với ngân sách 0, cả [24 lượt kiểm tra](../colab_runs/leftruns/lf19/targets6/zero_budget.json) khớp Det về ID, lịch ghi, văn bản và nhóm đúng. Tất cả lượt không đổi cặp trong 8 cấu hình cũng khớp với Det. H90 có sai số tối ưu được chặn trên bằng 6,57×10⁻⁹ tại các bước đã đo. Giới hạn này chỉ áp dụng cho hàm mục tiêu cục bộ.

**Kết quả H90.** 1,900 nhóm đúng, so với RCD-05 tăng 0,42 điểm accuracy, 1,258 điểm Recall và 0,264 nhóm equal-hit. So với v2 tăng lần lượt 2,08, 1,698 và 0,404. ΔEH so với EGI là +0,075 [−0,120, +0,274]. Khi bỏ lần lượt từng câu, giá trị thấp nhất vẫn +0,026. S24lock ở vòng 5 cũng giữ được chiều dương, thấp nhất +0,016. Đây là độ bền theo một câu trên DEV. Ở tầng trên 15 nhóm, H90 tăng 0,035 nhóm so với EGI. Đổi lại, nếu bỏ hai câu covqa_015 và covqa_134 thì ΔR so với TLC10 là −0,119. Cận dưới so với Det vẫn trượt A3.

**Phân rã thay đổi.** H90 cứu 12 lượt sai của Det, làm mất 13 lượt đúng. Trong số lượt đổi cặp, 39 lượt cho nhóm chưa có trong 8 câu trả lời của Det. Đây là số lượt, có thể trùng nhóm. Ở các bước 2–3 có 5 lượt cứu và 3 lượt mất, ở bước 0 là 3 và 5. Những nhóm này được chọn bởi chính decoder nên không diễn giải như nhân quả.

**Phản biện cơ chế.** 183/183 lần đổi của H90 có giá trị min Gini dưới 10⁻⁷. Ít nhất một biên sau top-p gần như điểm khối, nên phí phụ thuộc hầu như không có tác dụng trực tiếp tại các lần đổi. Không thể từ đó kết luận phí hoàn toàn vô dụng ở những bước bị chặn. H70 và Hcurrent cho kết quả trung bình như nhau dù số lượt đổi khác một. Chưa thể quy lợi thế cho phần giao hai phân phối. 0/8 bản đạt ba tiêu chí, không mở seed. Vòng sau tách hiệu ứng ngân sách 0,90 khỏi trần 0,35 và thử Hflat ở đúng cặp tham số đó.

## Vòng 7 · Tách trần từng bước khỏi ngân sách cả lượt

[Thiết kế](../leftloop/targets7.json) · [Đối chiếu từng bản](../colab_runs/leftruns/analysis/targets7/partners.csv)

| Ngân sách | Trần | Bản | ΔR TLC10 | ΔEH EGI | L so Det |
|---:|---:|---|---:|---:|---:|
| 0,70 | 0,24 | H70 | −0,407 | −0,003 | −8,33 |
| 0,70 | 0,35 | B70cap35 | +0,331 | +0,020 | −6,25 |
| 0,90 | 0,24 | B90cap24 | −0,415 | +0,025 | −8,75 |
| 0,90 | 0,35 | H90 | +0,722 | +0,075 | −5,42 |

Tăng riêng ngân sách ở trần 0,24 chưa giúp Recall. Tăng trần lên 0,35 giúp cả hai mức ngân sách. Ở 0,90, tăng tiếp trần lên 0,45 cho cùng ID và lịch ghi trên 240 lượt với H90. B90flat đạt ΔEH +0,090 nhưng L tụt xuống −9,58. K trong hàm thay thế bằng 2, 8, 16 cho Recall lần lượt 8,523%, 8,829%, 7,966% khi số lượt sinh thật luôn là 8. Cả 8 cấu hình mới vượt EGI, 5 vượt thêm TLC10, cả 8 trượt A3.

## Vòng 8–11 · Kiểm tra cơ chế trên cùng nhánh sinh

[Chứng minh tái dựng](derivation.md#6-vì-sao-có-thể-đánh-giá-lại-trên-chín-nhánh) · [Mã](../leftloop/screen_bank.py) · [Kiểm toán chéo](../leftloop/review404.py) · [Dữ liệu](review.json)

A100 chạy mỗi câu thành batch 72 gồm Det và tám nhánh ép đổi ở từng bước, mỗi nhánh 8 lượt. Tổng thời gian đo bên trong 30 lần tạo nhánh khoảng 1.931 giây, có chia sẻ GPU với thí nghiệm trực tiếp. 240 lượt Det và 3.840 lượt kiểm tra trên các bản vòng 6–7 khớp. 163 cấu hình vòng 8–11 được tái dựng trên Colab, tổng thời gian riêng cho chọn nhánh và ghi kết quả khoảng 19,6 giây, chưa tính kiểm toán, truyền và tạo nhánh. Các kết quả dùng lại nhiễu, không cung cấp mẫu độc lập mới. Những điều kiện bổ sung ở vòng 8–11 được thực hiện trong replay, chưa chạy trực tiếp riêng từng bản.

| Vòng | Số bản | Đường sinh khác nhau trong vòng | A3 | Hơn cả EGI và TLC10 theo chỉ số mục tiêu | Hơn cả hai bản partner ở ba trung bình |
|---|---:|---:|---:|---:|---:|
| [8](../colab_runs/leftruns/analysis/targets8/review.csv) | 32 | 30 | 2 | 12 | 8 |
| [9](../colab_runs/leftruns/analysis/targets9/review.csv) | 45 | 24 | 7 | 15 | 24 |
| [10](../colab_runs/leftruns/analysis/targets10/review.csv) | 54 | 48 | 0 | 12 | 22 |
| [11](../colab_runs/leftruns/analysis/targets11/review.csv) | 32 | 27 | 8 | 10 | 14 |

**Vòng 8.** Tính riêng phương án lexical mạnh nhất (Alt1) cho accuracy 72,08% và L −1,25 nhưng mất 0,084 EH và 0,572 điểm Recall so với hai mốc. DriftFee25 cộng 0,25 TV vào phí, có ΔEH +0,127 và ΔR +1,000. Hai chênh lệch vẫn dương khi lần lượt bỏ một câu, nhưng L là −7,08. Gap80 giới hạn chênh lệch confidence ở 0,80, cho L −4,58 và vẫn hơn cả hai mốc. Vòng sau phối hợp giới hạn này với trần và phí.

**Vòng 9.** G80C35P10 và End4C35P10 cùng đạt L −3,75 và hơn hai mốc. ΔEH của End4C35P10 chỉ +0,00040. Với một phương án lexical, tăng phí lên 0,40 đưa accuracy lên 73,33% nhưng ΔEH còn −0,188 và ΔR −0,998. Nhiều giá trị trần tạo cùng quyết định vì nghiệm đã bão hòa bên dưới trần. 45 tên chỉ cho 21 mảng nhóm đáp án khác nhau. Vòng sau thay độ phạt bậc hai và độ dài cửa sổ.

**Vòng 10.** Early3P10L100 đạt 72,08% accuracy, 8,640% Recall và L −3,33 nhưng ΔEH −0,016. Hạ λ từ 1 xuống 0,75 cho ΔEH +0,017, L giảm còn −4,17. Đổi độ phạt có thể đẩy hai mục tiêu theo hai chiều. Không bản nào qua A3.

**Vòng 11.** Cùng trần 0,35, ngân sách 0,90, phí confidence 0,10, gap tối đa 0,80 và ba bước đầu, MassT3P10V50 yêu cầu tổng khối lượng lexical thay thế bền qua hai dự báo ≥0,50 (bước 0 chỉ có dự báo hiện tại). 72/240 lượt đổi. BandT3P10V65 yêu cầu confidence ở mask trái nhất <0,65, đổi 107/240 lượt. Cùng accuracy 71,25%, cận dưới lần lượt −2,50 và −3,75. Khoảng tin cậy ghép cặp phụ thuộc các câu bị thay đổi, kể cả khi trung bình bằng nhau.

| Bản | Recall | ΔEH EGI | ΔR TLC10 | ΔAcc / ΔR / ΔEH RCD-05 | ΔAcc / ΔR / ΔEH RCD v2 |
|---|---:|---:|---:|---:|---:|
| MassT3P10V50 | 8,651 | −0,062 | +0,544 | +1,25 / +1,080 / +0,076 | +2,92 / +1,520 / +0,219 |
| BandT3P10V65 | 8,918 | +0,008 | +0,811 | +1,25 / +1,346 / +0,140 | +2,92 / +1,786 / +0,278 |

[CI ghép cặp](../colab_runs/leftruns/analysis/targets11/pairs.csv) của Mass cho ΔAcc so Det là [−2,50, +3,75], ΔR so TLC10 [−1,479, +2,949], ΔEH so EGI [−0,318, +0,206]. Cả sáu CI so partner đều chứa 0. Band có ΔEH so EGI [−0,236, +0,274]. Không đủ bằng chứng để tuyên bố ưu thế tổng quát.

## Kiểm tra thời điểm đổi trên cùng 240 lượt

Ép đổi đúng một lần ở từng t rồi trở lại Det, các lượt đều đủ điều kiện. Mỗi dòng là một đối chứng cơ chế riêng, không tính vào 219 bản. Cứu và mất tính theo hit của Det, ΔG là thay đổi tổng số nhóm đúng trên 30 câu. [Dữ liệu gốc tổng hợp](review.json)

| t | Cứu | Mất | ΔG | ΔAcc Det | L | ΔEH EGI | ΔR TLC10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 23 | +18 | −5,00 | −12,50 | +0,183 | +0,731 |
| 1 | 10 | 15 | +19 | −2,08 | −5,42 | +0,145 | +1,139 |
| 2 | 6 | 16 | +14 | −4,17 | −9,17 | +0,023 | −0,055 |
| 3 | 9 | 19 | +16 | −4,17 | −10,83 | +0,041 | +0,187 |
| 4 | 14 | 25 | +16 | −4,58 | −12,50 | +0,047 | +0,076 |
| 5 | 10 | 18 | +18 | −3,33 | −7,92 | +0,141 | +0,748 |
| 6 | 12 | 13 | +20 | −0,42 | −7,50 | +0,138 | +1,474 |
| 7 | 9 | 13 | +23 | −1,67 | −6,67 | +0,306 | +1,810 |

Tất cả thời điểm đều tăng tổng nhóm và mất ròng hit. Lợi ích ở bước 2–3 trong tập mà H90 tự chọn không xuất hiện khi buộc đổi trên toàn bộ lượt. Bước 6 có chênh lệch hit nhỏ nhất nhưng tổn thất vẫn có thể tập trung theo câu. Bước 7 tăng độ phủ mạnh nhất trong tám bước. Hai quan sát đều hậu nghiệm trên một seed.

## Kết luận sau 11 vòng

[Bảng đầy đủ](all_results.csv) có 219 cấu hình, 177 mẫu ID kèm lịch ghi khác nhau và 166 mảng nhóm khác nhau. 72 cấu hình hơn cả hai bản partner theo ba trung bình, tương ứng 49 mảng nhóm. 65 hơn cả EGI về equal-hit lẫn TLC10 về Recall. Cận dưới tốt nhất trong 65 bản đó là −3,75. 18 đạt A3, đúng một đạt thêm Recall trên TLC10 và không bản nào đạt thêm equal-hit trên EGI. Chỉ S24lock và DriftFee25 giữ đồng thời hai chênh lệch dương khi lần lượt bỏ từng câu. Chưa mở seed 505 và 606 cho các ứng viên mới.

Dừng chỉnh ngưỡng họ một lần đổi trên 404. Hướng tiếp theo là đánh giá riêng giá trị tiếp diễn của cặp thay thế so với Det trên dữ liệu phát triển tách biệt. Dùng hai nhánh ghép cùng nhiễu để đo xác suất mất hit và xác suất cứu hit có điều kiện theo trạng thái, phân tách theo prompt để đánh giá ngoài mẫu. Nếu dùng được ước lượng rủi ro đã hiệu chuẩn, mới kiểm tra liệu nó hỗ trợ giới hạn mất accuracy trong đồng nhất thức ở mục 1. 30 câu dùng lặp lại ở đây chưa đủ để chứng nhận cận đó. Nếu đòi hỏi tuyệt đối không học từ nhãn, chỉ dùng phép đo này để bác bỏ hoặc kiểm chứng proxy sau khi khóa quy tắc.
