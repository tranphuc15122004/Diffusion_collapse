# DeferredLeft trên ba seed và lý do chọn thời điểm can thiệp

**Kết luận cho DeferredLeft gốc.** Lợi thế trên 404 không lặp lại trên 505 và 606. Cả hai seed mới đều trượt ba tiêu chí. Không mở rộng bản gốc lên sáu seed. Phân tích dưới đây dùng 30 câu CoverageQA DEV, 8 lượt mỗi câu mỗi seed, LLaDA-8B-Instruct BF16, 64 vị trí, 32 lần gọi mô hình. Cả 240 lượt sinh trực tiếp trên 404 khớp thời điểm đổi, thứ tự, token, văn bản và nhóm với dữ liệu đã lưu. Thêm 480 lượt mới trên 505 và 606. Máy chạy là NVIDIA A100-SXM4-40GB.

## Lợi thế nào còn giữ được?

| Seed | Acc % | Recall % | Cận dưới ΔAcc vs Det | ΔRecall vs TLC10 | ΔEH vs EGI | Qua đủ |
|---|---:|---:|---:|---:|---:|---|
| 404, đã dùng chọn cấu hình | 71,67 | 9,433 | −2,50 | +1,326 | +0,161 | Có |
| 505 | 68,75 | 7,888 | −4,58 | −0,554 | −0,296 | Không |
| 606 | 68,75 | 7,690 | −7,08 | −0,405 | −0,175 | Không |
| 505 và 606 | 68,75 | 7,789 | −5,21 | −0,480 | −0,236 | Không |
| Ba seed | 69,72 | 8,337 | −4,03 | +0,122 | −0,103 | Không |

A3 cần cận dưới bootstrap 95% của ΔAcc so Det ≥ −3 điểm và Recall cao hơn Det. Hai tiêu chí khác là ΔEH dương so EGI và ΔRecall dương so TLC10. Trung bình theo seed trong câu rồi bootstrap 5.000 lần theo 30 câu, seed 42. Mỗi cặp được so trực tiếp bằng kỳ vọng số nhóm đúng khi lấy không hoàn lại cùng số hit. Các seed mới vẫn dùng cùng câu hỏi DEV.

Trên 505 và 606, ΔEH so EGI là −0,236 nhóm [−0,456, −0,014]. ΔRecall so TLC10 là −0,480 điểm [−2,142, +1,013]. Riêng 28 câu sau khi bỏ covqa_134 và covqa_015 theo phân tích sẵn có, ΔRecall đổi thành +0,230 điểm. Kết quả Recall nhạy với hai câu này. ΔEH trên 21 câu có trên 15 nhóm chuẩn vẫn là −0,281. Lợi thế Recall gộp ba seed phụ thuộc vào 404. Không dùng trung bình cả ba để thay thế kiểm tra trên hai seed mới.

## Đối chiếu trực tiếp trên ba seed

| Đối chứng | Acc % | Recall % | ΔAcc | ΔRecall | ΔEH |
|---|---:|---:|---:|---:|---:|
| Det | 70,56 | 5,755 | −0,833 | +2,582 | +0,478 |
| PL15 | 68,06 | 7,284 | +1,667 | +1,053 | +0,265 |
| EGI | 54,58 | 8,051 | +15,139 | +0,286 | −0,103 |
| TLC10 | 66,53 | 8,215 | +3,194 | +0,122 | +0,152 |
| M3 | 67,78 | 8,183 | +1,944 | +0,153 | +0,185 |
| Risk | 67,78 | 7,010 | +1,944 | +1,327 | +0,244 |
| leftFloor | 69,72 | 8,654 | 0,000 | −0,317 | +0,176 |
| LFstart2 | 68,75 | 9,080 | +0,972 | −0,743 | +0,098 |
| LFrise | 68,75 | 8,267 | +0,972 | +0,069 | +0,058 |
| RCD-05 | 68,89 | 7,801 | +0,833 | +0,536 | +0,134 |
| RCD v2 | 67,08 | 7,536 | +2,639 | +0,801 | +0,195 |

Chênh lệch tính theo DeferredLeft trừ đối chứng. Với RCD-05, cả ba khoảng tin cậy 95% đều chứa 0. Với v2, chỉ ΔEH có khoảng hoàn toàn dương [+0,008, +0,392]. Trên hai seed mới, chênh lệch với RCD-05 còn (+0,417, −0,127, +0,016) và với v2 còn (+2,292, +0,051, +0,035). Riêng 505, DeferredLeft thua RCD-05 cả ba chỉ số. Riêng 606, DeferredLeft hơn cả hai bản partner về cả ba trung bình. Với Det, tỷ lệ câu chỉ xuất hiện một nhóm dù có ít nhất hai hit giảm từ 42,22% xuống 24,44% khi dùng DeferredLeft, song vẫn cao hơn 22,22% của EGI.

[Bảng đầy đủ](../colab_runs/leftruns/analysis/targets_fused3/summary.csv) · [Chênh lệch và khoảng tin cậy](../colab_runs/leftruns/analysis/targets_fused3/pairs.csv) · [Theo seed và partner](../colab_runs/leftruns/analysis/targets_fused3/partners.csv)

## Vì sao t = 7?

Mốc 7 là chỉ số từ 0 của lần khử nhiễu thứ tám. Với 32 lần gọi và 2 vị trí được mở mỗi lần, ngay trước quyết định này đã mở 14/64 vị trí. Sau quyết định là 16/64. Vì thế có thể mô tả cấu hình là kết thúc cửa sổ can thiệp tại 25% tiến trình. Việc 25% cũng tốt với số bước khác chưa được kiểm định.

Động cơ là trì hoãn việc chốt token đầu chuỗi để mô hình có thêm ngữ cảnh và còn nhiều vị trí chưa mở để phản ứng với token mới. Giả thuyết này không suy ra hằng số 7 từ toán học. [Kiểm tra ép đổi trước đây](2026-12-19_validation.md) cho thấy t=7 thêm 23 nhóm đúng trên 30 câu, nhiều nhất trong 0…7, còn t=6 ít mất hit ròng nhất. Với một luật khác ở thử nghiệm first7 và first11 trên 101, 202, Recall là 8,226% và 7,310%. Không dùng luật khác để kết luận t=7 tối ưu cho DeferredLeft.

Giữ nguyên cơ chế sớm ở t=1,2 và chỉ di chuyển cơ hội cuối trong ngân hàng quỹ đạo 404. Cột L là cận dưới ΔAcc so Det. Bản M ở đây mới được chấm trên quỹ đạo lưu. Hàng bỏ mốc cuối vẫn cho phép can thiệp sớm.

| Mốc cuối | Acc gốc | L gốc | Recall gốc | ΔEH gốc | Acc M | L M | Recall M | ΔEH M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bỏ | 70,83 | −2,50 | 7,253 | −0,236 | 71,67 | 0,00 | 7,087 | −0,270 |
| 3 | 69,17 | −6,25 | 7,800 | −0,131 | 69,58 | −5,42 | 7,487 | −0,128 |
| 4 | 69,17 | −5,83 | 7,914 | −0,021 | 68,33 | −7,92 | 7,571 | −0,102 |
| 5 | 70,00 | −5,42 | 8,253 | −0,088 | 70,00 | −4,58 | 7,710 | −0,118 |
| 6 | 71,67 | −2,92 | 9,363 | −0,011 | 71,67 | −3,75 | 9,194 | +0,007 |
| 7 | 71,67 | −2,50 | 9,433 | +0,161 | 72,50 | −1,67 | 10,080 | +0,212 |

[Toàn bộ phép kiểm tra mốc](../colab_runs/leftruns/analysis/deadline_check/deadline404.csv). Đây là phân tích hậu nghiệm, mốc tốt nhất nằm ở biên trên của dải khảo sát. Với bản gốc, lấy kỳ vọng theo nhiễu vị trí trên 404 còn cho Recall ở t=6 cao hơn t=7 (8,512% và 8,444%). Không có bằng chứng cho một điểm tối ưu phổ quát.

## Tác dụng riêng của cơ hội cuối trên hai seed mới

Đường sinh chỉ được can thiệp tối đa một lần. Nếu bỏ cơ hội ở bước 7, những lượt đã đổi ở bước 1 hoặc 2 giữ nguyên. Những lượt chỉ đổi ở bước 7 quay về đúng đầu ra Det cùng luồng nhiễu token. Các lượt không đổi đều đã kiểm tra khớp Det về token, thứ tự, văn bản và nhóm. Đây là phép tái dựng ghép cặp, không phải một lượt sinh mới. Không thể suy kết quả khi di chuyển mốc sang bước khác trên 505, 606 bằng cách này.

| 505 và 606 | Acc % | Recall % | ΔEH vs EGI | Lặp một nhóm % |
|---|---:|---:|---:|---:|
| Det | 70,42 | 5,465 | −0,630 | 41,67 |
| Chỉ can thiệp sớm | 69,58 | 6,636 | −0,467 | 33,33 |
| Thêm cơ hội t=7 | 68,75 | 7,789 | −0,236 | 25,00 |

Trong 480 lượt, có 135 lượt đổi ở t=7. So với bỏ cơ hội này, 10 lượt sai thành đúng, 14 lượt đúng thành sai và 48 lượt đúng đổi sang nhóm đúng khác. Recall tăng 1,153 điểm [0,195, 2,120], khoảng cách ΔEH so EGI cải thiện 0,232 nhóm [0,088, 0,401], accuracy giảm 0,833 điểm [−3,750, +2,083]. Đây là chênh lệch giữa hai giá trị ΔEH cùng lấy EGI làm mốc. Can thiệp muộn có ích cho độ phủ, song chưa đủ bù phần thiếu hụt so với EGI và TLC10. Các lần can thiệp sớm cũng làm mất ròng 4 hit. Không thể quy toàn bộ tổn thất accuracy cho t=7.

[Đối chứng bỏ mốc cuối](../colab_runs/leftruns/analysis/deadline_effect/targets_fused3_ablation.csv) · [Số lượt cứu và mất theo từng bước](../colab_runs/leftruns/analysis/deadline_effect/targets_fused3_effects.csv)

## Cách trình bày trong bài

> We use a development-selected intervention deadline at the eighth of 32 denoising updates (zero-based index 7). With two tokens committed per update, this closes the intervention window after one quarter of the generated positions have been filled. Among the deadlines examined on the development seed, this was the only one satisfying all three screening criteria. On two additional sampling seeds, allowing the final intervention improved recall relative to early interventions alone, but the full decoder still fell short of the equal-hit baseline.

Để kiểm tra khả năng chuyển sang lịch khác, khóa tỷ lệ ρ=0,25, dùng lần cập nhật đầu tiên mà tỷ lệ vị trí đã mở sau cập nhật đạt ρ. Khi số vị trí mở đều, chỉ số là ceil(ρT)−1. Kiểm tra các mốc hai bên, nhất là 8, 9, 11 cho T=32, và thay đổi T hoặc độ dài sinh trên câu chưa dùng để chọn cấu hình. Đây là thiết kế kiểm chứng tiếp theo.
