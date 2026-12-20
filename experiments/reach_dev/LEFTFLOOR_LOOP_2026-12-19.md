# Thử biến thể leftFloor trên LLaDA-8B-Instruct

## Kết quả chính với baseline trên cùng câu và seed

**Đề xuất LFstart2 cho bước xác nhận trên prompt mới.** Trên CoverageQA DEV, phương pháp đạt Recall@8 cao nhất trong các cấu hình đã đo đủ sáu seed, đồng thời cao hơn PL15 và TLC10 về cả ba trung bình. Strict TPP Det vẫn có accuracy cao nhất. EGI giữ lợi thế về số nhóm đúng sau khi cân bằng số hit. LFstart1 đã được chọn làm ứng viên chính trước 606/707. Việc đề xuất LFstart2 ở đây dựa trên kết quả sau khi đã xem sáu seed.

[Bảng tổng hợp](colab_runs/leftruns/analysis/paper/summary.csv) · [Đối chiếu trực tiếp và CI](colab_runs/leftruns/analysis/paper/pairs.csv) · [Từng seed](colab_runs/leftruns/analysis/paper/seeds.csv) · [Dữ liệu theo câu](colab_runs/leftruns/analysis/paper/audit.json) · [Kế hoạch chạy bù](leftloop/baselines.json)

Mỗi phương pháp có 30 câu × 6 seed × 8 lượt sinh, tổng cộng 1.440 lượt. Sáu seed là 101, 202, 404, 505, 606, 707. Đơn vị suy luận thống kê là **30 câu**. Ba cột Δ lấy LFstart2 trừ từng baseline trên chính các cặp câu × seed đó.

| Phương pháp | Acc (%) | Recall@8 (%) | Nhóm đúng | ΔAcc (điểm %) | ΔRecall (điểm %) | ΔEH (nhóm) |
|---|---:|---:|---:|---:|---:|---:|
| **LFstart2** | 69,38 | **9,435** | 1,772 | — | — | — |
| TLC10 | 66,39 | 8,330 | 1,644 | +2,99 | +1,105 | +0,079 |
| PL15 | 68,13 | 7,500 | 1,494 | +1,25 | +1,935 | +0,218 |
| EGI | 53,89 | 7,433 | 1,606 | +15,49 | +2,002 | −0,096 |
| Strict TPP Det | **70,76** | 5,592 | 1,200 | −1,39 | +3,843 | +0,457 |

| LFstart2 so với | CI 95% ΔAcc | CI 95% ΔRecall | CI 95% ΔEH | Câu có m≥2 ít nhất một seed | Cặp có m≥2 / 180 |
|---|---:|---:|---:|---:|---:|
| TLC10 | [+0,69, +5,76] | [−0,042, +2,561] | [−0,049, +0,211] | 24 | 139 |
| PL15 | [−0,56, +3,26] | [+0,734, +3,300] | [+0,070, +0,375] | 23 | 136 |
| EGI | [+7,15, +24,93] | [+0,265, +4,313] | [−0,251, +0,057] | 22 | 124 |
| Strict TPP Det | [−5,97, +3,20] | [+1,940, +6,260] | [+0,259, +0,669] | 22 | 132 |

### Mức tăng nào gắn với giảm lặp?

- **So với Det**, tỷ lệ cặp câu × seed có ít nhất hai hit nhưng cùng một nhóm giảm từ 41,67% xuống 22,78%. Tỷ lệ có ít nhất hai nhóm đúng tăng từ 31,67% lên 56,11%. Trên hỗ trợ chung có ít nhất hai hit mỗi bên, xác suất hai hit khác nhóm tăng 17,56 điểm [10,22, 25,32]. Cả sáu seed cùng chiều về Recall và equal-hit. Cận dưới ΔAcc −5,97 điểm thấp hơn ngưỡng −3 của A3.
- **So với PL15**, trong +1,935 điểm Recall có +1,097 điểm từ phần cân bằng hit và +0,838 điểm dư. ΔEH dương trên cả sáu seed. Đây là bằng chứng nhất quán nhất về giảm lặp khi so với một baseline ngẫu nhiên. Accuracy giảm ở riêng 606 và 707.
- **So với TLC10**, baseline mạnh nhất về Recall, +1,105 điểm được tách thành +0,337 điểm cân bằng hit và +0,769 điểm dư. Equal-hit tăng ở 10 câu, giảm ở 10 câu và hòa ở 10 câu. Bỏ hai câu covqa_134 và covqa_015 vẫn còn +0,391 điểm Recall và +0,054 nhóm equal-hit. Kết quả ủng hộ ưu thế trung bình, độ chắc chắn về giảm lặp còn thấp.
- **So với EGI**, +2,002 điểm Recall gồm −0,284 điểm cân bằng hit và +2,286 điểm dư. Đặc biệt, ở 21 câu có trên 15 nhóm chuẩn, LFstart2 tăng 10,62 điểm accuracy nhưng chỉ thêm 0,062 điểm Recall và mất 0,163 nhóm equal-hit. Đây là trường hợp nhiều lượt trả lời đúng hơn vẫn tập trung vào các nhóm quen thuộc. EGI có ΔEH tốt hơn LFstart2 ở 5/6 seed.

### Độ ổn định qua các vòng

| Seed | Acc LFstart2 | Recall LFstart2 | Recall TLC10 | ΔAcc với TLC10 | ΔRecall với TLC10 | ΔEH với TLC10 | ΔEH với EGI |
|---|---:|---:|---:|---:|---:|---:|---:|
| 101, 202 · sàng lọc | 71,25 | 10,213 | 8,163 | +4,38 | +2,050 | +0,194 | +0,025 |
| 404, 505 · kiểm tra lại | 70,42 | 8,835 | 8,274 | +3,33 | +0,560 | −0,014 | −0,168 |
| 606, 707 · sau khóa ba bản | 66,46 | 9,258 | 8,552 | +1,25 | +0,706 | +0,059 | −0,145 |
| Bốn seed sau sàng lọc | 68,44 | 9,046 | 8,413 | +2,29 | +0,633 | +0,022 | −0,156 |

Trên bốn seed sau sàng lọc, chênh lệch Recall với TLC10 vẫn dương, phần cân bằng hit quy đổi theo số nhóm chuẩn là −0,297 điểm và phần dư +0,931 điểm. ΔEH thô và phần quy đổi có thể khác dấu vì mỗi câu có số nhóm chuẩn khác nhau. Cặp seed mới dành cho xác nhận cấu hình trên chính DEV. Việc đổi seed chưa đánh giá được khả năng chuyển sang câu hỏi khác.

### Chọn phương pháp cho bài

**LFstart2** dùng prior CP15 + Risk18 ở t=0,1. Từ t=2, tại vị trí mask trái nhất L, lấy a là xác suất token thuộc nhóm từ vựng nếu L trước biên dừng và bằng 0 trong trường hợp còn lại. Với k=2, L được ghi khi và chỉ khi L là vị trí trái nhất của cặp được chọn. Ràng buộc của bộ giải thu gọn thành q(L)·a ≥ 0,05·a². Khi a>0, xác suất chọn L sau chiếu KL là max(p(L), 0,05·a). Giữ tỷ lệ của các cặp bên trong từng tập có L và không có L. Khi a=0, giữ prior. [Mã chính sách](leftloop/policy.py) · [Bộ giải](../../src/rcd_sampler.py).

**Điều chỉnh thời điểm giúp đổi độ phủ lấy accuracy.** So với leftFloor từ t=4, bắt đầu ở t=2 tăng 0,415 điểm Recall và 0,075 nhóm equal-hit, giảm 0,694 điểm accuracy. LFrise có ΔEH với TLC10 cao hơn (+0,137) nhưng chỉ hơn TLC10 0,099 điểm Recall ở bốn seed sau sàng lọc. LFstart1 đã khóa trước đạt 69,44% accuracy và 9,069% Recall, hơn TLC10 0,739 điểm Recall và 0,080 nhóm equal-hit trên sáu seed.

**Phạm vi kết luận.** Có thể báo cáo độ phủ đúng cao hơn trên DEV ở cùng 32 NFE và K=8. Chưa đạt A3 nên chưa đạt trọn C2. Chưa có bằng chứng ưu thế thống kê trên mọi baseline hay phục hồi mode tổng quát. Bước xác nhận cần giữ nguyên cấu hình trên câu mới, đo thêm Dream, InfChat và chất lượng theo giao thức. Muốn quy hiệu ứng cho sàn trái nhất cần có risk-only, Q_ctrl khớp KL và thử nghiệm fork từ cùng lịch sử. Các CI ở đây là từng đối chiếu riêng, chưa hiệu chỉnh cho toàn bộ việc tìm kiếm cấu hình.

### Kiểm tra dữ liệu

Đã tải đủ 480 + 480 + 360 + 420 + 480 batch của năm vòng về máy và so SHA-256 từng tập JSON theo thứ tự tên tệp với bản Colab. Dữ liệu và tệp phân tích trùng khớp. Bốn baseline có đầy đủ sáu seed nhờ dùng lại các cặp đã có và chạy bù EGI, TLC10, PL15, M3 ở bốn seed. [Trình phân tích chạy trên Colab](leftloop/audit.py) kiểm tra trùng lặp, cấu hình, revision, seed theo câu, số nhóm chuẩn, số bước, độ dài, MASK còn sót và lịch ghi trước khi tính điểm.

## Cách đọc

**So sánh chính cho bài** dùng Strict TPP Det, PL15, EGI và TLC10. Hai bản cuối theo triển khai F3 của repo. RCD-05, M3, risk-only và leftFloor là các đối chiếu nội bộ. Các vòng 1–3 dưới đây ghi lại quá trình chọn cấu hình theo mốc nội bộ ban đầu. Giữ nguyên lịch sử lựa chọn để phân biệt kết quả sàng lọc với kết quả trên seed mới. Xem [quy tắc A3, B1, C2](../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md).

Dùng 30 câu CoverageQA `dev_touched` như [thí nghiệm trước](LLADA_LEFTFLOOR_2026-12-19.md). Các lần sinh mới dùng Colab A100 40 GB và 80 GB, BF16, cùng revision, nhiệt độ 0,6, top-p 0,95, 64 vị trí, 32 NFE, 2 vị trí mỗi bước, K=8. Giữ nguyên luật sinh token. Các biến thể leftFloor chỉ thay đổi phân phối vị trí được ghi. Câu hỏi được dùng để định dạng prompt và nhãn chuẩn để chấm theo giao thức cũ. Cơ chế chọn vị trí không dùng nhãn, số nhóm chuẩn hay kết quả từ lượt sinh khác.

Trong một cặp câu × seed, lấy m là số hit nhỏ hơn. Nếu h là số hit của một bên, h_g là số hit của nhóm g, kỳ vọng số nhóm sau rút m hit không hoàn lại là

$$U(m)=\sum_g\left[1-\binom{h-h_g}m/\binom hm\right].$$

ΔEH là chênh lệch hai kỳ vọng trên cùng m, bằng 0 khi m≤1. ΔRecall có thể tách thành ΔEH/G và phần dư gắn với chênh lệch số hit, G là số nhóm chuẩn của câu. Các bảng dùng % cho accuracy và Recall, điểm phần trăm cho chênh lệch hai chỉ số này, số nhóm cho ΔEH. Trung bình seed trong từng câu rồi mới trung bình câu. Bootstrap ghép cặp 5.000 lần theo câu, kiểm định đổi dấu hai phía 10.000 lần, seed 42. CI 95% riêng lẻ. Holm theo từng chỉ số và nhóm phương pháp trong một vòng. Mọi ràng buộc về khoảng tin cậy của nghiên cứu gốc vẫn áp dụng khi đánh giá chính thức.

## Vòng 1 · Thời điểm, cường độ và vị trí thứ hai

Seed 101, 202. [Kế hoạch chạy](leftloop/explore.json) · [CSV](colab_runs/leftruns/analysis/explore/summary.csv) · [Phân tích ghép cặp](colab_runs/leftruns/analysis/explore/audit.json).

Với L là mask trái nhất trước STOP và ℓ là khối xác suất lexical ở L, leftFloor gốc đặt sàn xác suất chọn L bằng 0,05ℓ từ t=4. Bước đầu đánh số 0. RCD-05 đặt sàn bình phương trên kỳ vọng lexical của tất cả vị trí có thể làm lead từ t=0. Ở các bản có vị trí thứ hai, trọng số mới sửa tín hiệu lexical trước khi giải bài toán chiếu KL với một ràng buộc chung. Không có hai sàn xác suất độc lập.

| Cấu hình | Thay đổi | Acc | Recall | Nhóm | ΔAcc | ΔRecall | ΔEH |
|---|---|---:|---:|---:|---:|---:|---:|
| RCD-05 | Đối chứng chính | 70,00 | 8,440 | 1,700 | 0 | 0 | 0 |
| leftFloor | Bản gốc | 72,08 | 9,845 | 1,783 | +2,08 | +1,405 | +0,028 |
| LFearly | Bật từ t=0 | 70,42 | 10,487 | 1,917 | +0,42 | +2,046 | +0,174 |
| LFwarm | RCD-05 ở t=0…3 rồi leftFloor | 70,42 | 9,648 | 1,833 | +0,42 | +1,208 | +0,100 |
| LFstrong | η=0,085 từ t=4 | 70,83 | 9,371 | 1,817 | +0,83 | +0,931 | +0,110 |
| LFcomp | η=0,10 nhân hệ số 1−0,8 lần confidence của L | 69,79 | 9,335 | 1,750 | −0,21 | +0,894 | +0,046 |
| LFpulse | η=0,11 chỉ ở t=4…11 | 69,17 | 9,305 | 1,700 | −0,83 | +0,865 | −0,039 |
| LFbranch | η=0,085, trọng số thứ hai theo độ bất định và khả năng chưa STOP | 69,79 | 8,600 | 1,767 | −0,21 | +0,160 | +0,080 |
| LFtwo | Trọng số thứ hai cố định 0,65 | 70,83 | 8,585 | 1,633 | +0,83 | +0,145 | −0,086 |
| LFweak | η=0,03 từ t=4 | 70,21 | 8,563 | 1,633 | +0,21 | +0,123 | −0,101 |

**Tín hiệu đáng giữ.** Ba biến thể mới có cả ba chênh lệch dương ở trung bình hai seed. Chỉ LFearly đạt trên từng seed riêng, tăng 1 hit mỗi seed. ΔAcc +0,42 [−1,67, +2,50], ΔRecall +2,05 [+0,24, +4,45], ΔEH +0,174 [+0,006, +0,376]. Số câu tăng/giảm lần lượt 6/5, 9/4 và 8/4. p Holm lần lượt 1,00, 0,387 và 0,794. Chưa thể khẳng định thắng thống kê. Trong mức tăng Recall, +1,227 điểm còn lại khi cân bằng hit và +0,820 điểm đi kèm số hit khác nhau. Ở 21 câu có trên 15 nhóm chuẩn, ΔEH +0,119 và ΔRecall +0,304, nhưng ΔAcc −0,60 điểm. Bỏ hai câu có ảnh hưởng lớn từ vòng cũ, ΔRecall vẫn +0,556 và ΔEH +0,104 nhưng ΔAcc −0,45 điểm.

**Cơ chế.** LFearly và LFwarm đều có sàn thực sự ràng buộc trung bình 16,09 bước. Bản tập trung vào L sớm đạt Recall cao hơn 0,84 điểm, nhưng cũng dùng tổng KL cao hơn (1,303 so với 1,141 nat). So với leftFloor, LFearly cải thiện ΔEH +0,155 nhưng mất 1,67 điểm accuracy. Tăng η muộn như LFstrong làm KL lên 1,806 nat mà vẫn kém LFearly về độ phủ. Thêm vị trí thứ hai bằng hệ số cố định và làm yếu sàn đều khiến ΔEH âm. LFbranch tốt hơn LFtwo ở nhóm nhiều đáp án nhưng đồng thời thay đổi η. Chưa thể tách riêng ảnh hưởng của trọng số thứ hai.

**Quyết định.** Thử các mốc giữa t=0 và t=4, thay đổi riêng η ở 4 bước đầu và phần sau, đối chiếu với ngắt sàn sớm hoặc trả lại sàn chung khi confidence thấp. Ưu tiên theo dõi LFearly ở các seed sau.

## Vòng 2 · Tách tác động của 4 bước đầu

Seed 101, 202. [Cấu hình](leftloop/refine.json) · [Bảng kết quả](colab_runs/leftruns/analysis/refine/summary.csv) · [Đối chiếu](colab_runs/leftruns/analysis/refine/audit.json). Các chênh lệch vẫn lấy mốc RCD-05 trên cùng 60 cặp câu × seed. Mọi bản ở vòng này dùng sàn trái nhất từ t=0 với η=0,05 trừ phần ghi trong bảng.

| Cấu hình | Thay đổi | Acc | Recall | Nhóm | ΔAcc | ΔRecall | ΔEH |
|---|---|---:|---:|---:|---:|---:|---:|
| LFready | Dùng sàn chung khi confidence tại L <0,20 | 70,42 | 10,559 | 1,933 | +0,42 | +2,119 | +0,190 |
| LFstart1 | Bắt đầu ở t=1 | 71,04 | 10,280 | 1,867 | +1,04 | +1,839 | +0,112 |
| LFstart2 | Bắt đầu ở t=2 | 71,25 | 10,213 | 1,867 | +1,25 | +1,773 | +0,114 |
| LF065 | η=0,065 | 70,00 | 10,203 | 1,900 | 0,00 | +1,763 | +0,196 |
| LFsettle | η=0,085 ở t=0…3, sau đó 0,05 | 71,04 | 9,994 | 1,900 | +1,04 | +1,554 | +0,186 |
| LFrise | η=0,05 ở t=0…3, sau đó 0,085 | 69,58 | 9,854 | 1,950 | −0,42 | +1,414 | +0,252 |
| LF085 | η=0,085 | 68,75 | 9,580 | 1,850 | −1,25 | +1,140 | +0,149 |
| LFshort | Tắt từ t=12 | 68,96 | 9,131 | 1,783 | −1,04 | +0,691 | +0,059 |

- **Sàn sớm có lợi trên hai seed sàng lọc.** Bốn cấu hình có cả ba trung bình dương. LFstart1, LFstart2, LFready đạt ở từng seed. LFsettle tăng accuracy ở seed 101 và giảm ở 202. LFready cho ΔRecall +2,119 [+0,331, +4,512] và ΔEH +0,190 [+0,022, +0,392]. Sau điều chỉnh Holm, p tương ứng là 0,271 và 0,336. Mức chênh so với LFearly rất nhỏ. Cần kiểm tra số văn bản thực sự thay đổi trước khi quy công cho điều kiện confidence.
- **Độ mạnh sàn và thời điểm tương tác.** Giữ η=0,085 cả lịch làm mất 1,25 điểm accuracy. Đưa phần sàn mạnh vào đầu thay vì cuối giúp LFsettle tăng 1,46 điểm accuracy so với LFrise, đồng thời giảm ΔEH so với RCD-05. LFrise tăng ΔEH ở 14 câu, giảm ở 3 câu, tăng +0,285 nhóm trên 21 câu rộng, bù lại mất 2,08 điểm accuracy ở tầng này. Tổng KL của LFrise là 2,005 nat so với 1,611 ở LFsettle. Vì liều tổng khác nhau, chưa cô lập được hiệu ứng thời điểm.
- **Tính nhạy theo câu.** LFstart2 là cấu hình đáng thử khi cần cân bằng. Cả ba chênh lệch so với RCD-05 vẫn dương khi lần lượt bỏ một câu. Nếu bỏ cùng hai câu từng chi phối kết quả, ΔAcc +0,22, ΔRecall +0,411 và ΔEH +0,050. Ở tầng trên 15 nhóm, ba số lần lượt +0,30, +0,112 và +0,049. Với LFready, bỏ cùng hai câu khiến ΔAcc thành −0,45 dù ΔEH vẫn dương.
- **Chuyển vòng.** [Khóa 6 bản](leftloop/replicate.json) gồm bốn bản dương trên từng seed 101 và 202 của hai vòng, thêm hai lịch đảo cường độ LFsettle và LFrise. So trực tiếp với RCD-05 trên 404 và 505. Các seed này từng được dùng cho baseline và leftFloor nên chỉ là kiểm tra độ ổn định. Dành seed 606 và 707 cho xác nhận tiếp với cấu hình đã chọn.

### Kiểm tra phần cứng

Phiên A100 40 GB chạy 480 batch vòng 1 và 224 batch đầu của vòng 2. Colab thu hồi máy và cấp A100 80 GB. Giữ nguyên phiên bản sampler và mã chính sách, lưu riêng phiên bản trình chạy trước và sau khôi phục. Trên 4 batch chạy lại gồm hai RCD-05 và hai leftFloor, cả 32 lượt khớp toàn bộ token, thứ tự ghi, văn bản và nhãn nhóm. [Biên bản kiểm tra](colab_runs/leftruns/lf19/refine/replay.json). Kiểm tra này chỉ bao phủ các mẫu đã chạy lại.

## Vòng 3 · Kiểm tra lại bằng seed 404 và 505

[CSV hai seed và bốn seed](colab_runs/leftruns/analysis/replicate/summary.csv) · [CI và từng câu](colab_runs/leftruns/analysis/replicate/audit.json). Trên seed 404 và 505, RCD-05 đạt 69,79% accuracy, 8,275% Recall, 1,733 nhóm đúng. Các cột Δ lấy mốc này. Dùng riêng hai seed kiểm tra lại trong bảng.

| Bản | Acc | Recall | Nhóm | ΔAcc | ΔRecall | ΔEH |
|---|---:|---:|---:|---:|---:|---:|
| LFstart2 | 70,42 | 8,835 | 1,717 | +0,63 | +0,560 | −0,019 |
| leftFloor | 71,25 | 8,786 | 1,633 | +1,46 | +0,511 | −0,105 |
| LFstart1 | 71,25 | 8,296 | 1,717 | +1,46 | +0,022 | +0,002 |
| LFsettle | 68,75 | 7,912 | 1,683 | −1,04 | −0,363 | +0,017 |
| LFrise | 69,38 | 7,523 | 1,700 | −0,42 | −0,751 | +0,026 |
| LFearly | 70,83 | 7,511 | 1,617 | +1,04 | −0,764 | −0,079 |
| LFready | 70,83 | 7,511 | 1,617 | +1,04 | −0,764 | −0,079 |

**Đảo thứ hạng.** Hai bản dẫn đầu Recall ở các vòng đầu đều kém RCD-05 khi đổi seed. Khóa sàn ngay bước 0 có thể làm mất nhóm đúng ở một số đường sinh. Chênh lệch khi lùi đến t=1 hoặc t=2 cho thấy thời điểm đầu có vai trò. Cần tách ảnh hưởng của can thiệp ở bước đầu khỏi việc đổi cả quỹ đạo sinh sau đó. Chưa có bằng chứng rằng cổng confidence 0,20 của LFready đem lại lợi ích bền vững.

**Ứng viên chính LFstart1.** Đây là bản duy nhất trong sáu bản vẫn dương cả ba trung bình ở 404/505. Mức tăng rất nhỏ. ΔAcc +1,46 [−1,04, +4,38], ΔRecall +0,022 [−0,662, +0,724], ΔEH +0,002 [−0,133, +0,140]. Ở seed 404, ΔEH −0,008. Ở seed 505, ΔRecall −0,498 điểm. Không có một chiến thắng đồng thời trên từng seed. Nếu bỏ hai câu có ảnh hưởng lớn, cả ΔRecall và ΔEH của LFstart1 đều âm trên cặp seed này.

**Vì sao chọn thêm hai bản.** Trên bốn seed đầu, LFstart1 tăng cả ba trung bình (+1,25, +0,930, +0,057), giữ được chiều tăng khi bỏ hai câu lớn (+0,89, +0,178, +0,015) và có cận dưới ΔAcc so với Det −2,82 điểm. LFstart2 đứng đầu Recall 9,524% so với 9,288% ở LFstart1 nhưng ΔEH gần 0 ở nhóm nhiều đáp án. LFrise đạt ΔEH cao nhất trong 6 bản (+0,139) trong khi mất 0,42 điểm accuracy. Giữ hai bản này để đối chiếu lợi thế về độ phủ và độ lặp. [Khóa lựa chọn](leftloop/fresh.json) trước khi sinh ở 606/707.

## Vòng 4 · Hai seed mới 606 và 707

[Khóa ba ứng viên](leftloop/fresh.json) · [Kết quả 420 batch](colab_runs/leftruns/analysis/fresh/summary.csv) · [Đối chiếu từng câu](colab_runs/leftruns/analysis/fresh/audit.json). Các cột Δ trong bảng sau lấy mốc **Strict TPP Det**. Hai seed này chưa tham gia chọn ba cấu hình. Cả 30 prompt đều đã được dùng ở các vòng trước.

| Bản | Acc | Recall | Nhóm | ΔAcc | ΔRecall | ΔEH |
|---|---:|---:|---:|---:|---:|---:|
| Strict TPP Det | 71,67 | 5,488 | 1,200 | — | — | — |
| LFstart1, chính | 66,04 | 8,631 | 1,700 | −5,63 | +3,143 | +0,449 |
| LFstart2 | 66,46 | 9,258 | 1,733 | −5,21 | +3,770 | +0,445 |
| LFrise | 67,50 | 9,501 | 1,717 | −4,17 | +4,013 | +0,452 |

**Hai kết quả tách biệt.** Cả ba bản đều tăng Recall và ΔEH trên từng seed mới so với Det, đồng thời giảm accuracy trên cả hai seed. LFrise đứng đầu ở hai seed mới nhưng đứng cuối về Recall trong ba bản khi gộp sáu seed. Đổi ứng viên chính sau khi xem 606/707 sẽ biến cặp seed này thành dữ liệu phát triển cho lựa chọn mới.

**Đối chiếu nội bộ.** So với RCD-05 ở 606/707, LFstart1 giảm 1,25 điểm accuracy, tăng 1,324 điểm Recall và 0,048 nhóm equal-hit. LFrise tăng cả ba lần lượt 0,21 điểm, 2,194 điểm và 0,053 nhóm, nhưng giảm 0,057 nhóm equal-hit ở 21 câu có trên 15 nhóm chuẩn. Khi gộp sáu seed, ΔAcc của LFrise so với RCD-05 đổi dấu thành −0,21 điểm.

**Cổng confidence.** [Đếm thay đổi](colab_runs/leftruns/analysis/fresh/sensitivity.json) khi thêm điều kiện 0,20 của LFready vào LFearly trên bốn seed đầu. Số văn bản thay đổi theo thứ tự 101, 202, 404, 505 là 3, 2, 1, 1 trên 240 lượt mỗi seed. Số nhãn nhóm thay đổi là 1, 0, 0, 1. Không nên quy mức Recall cao của LFready cho cổng này.

**Độ bền của LFstart2 so với Det.** Gộp sáu seed, 21 câu tăng Recall và 2 câu giảm. Equal-hit tăng ở 17 câu và giảm ở 1 câu. Bỏ đồng thời covqa_134 và covqa_015 vẫn tăng 2,629 điểm Recall và 0,435 nhóm equal-hit, nhưng giảm 2,08 điểm accuracy. Theo ba tầng có ≤5, 6–15, >15 nhóm chuẩn, ΔEH lần lượt 0,000, +0,388 và +0,514. Hai câu ở tầng nhỏ đóng góp vào Recall chủ yếu qua số hit. Trong chênh lệch toàn bộ +3,843 điểm Recall, +2,298 điểm đến từ phần cân bằng hit và +1,545 điểm từ phần dư. Phân rã này mang tính mô tả.
