# LLaDA · Sàng lọc biến thể của LFstart2 và LFrise

**Kết luận sau 4 vòng.** 19/32 bản vượt TLC10 về Recall, 5/32 vượt EGI về equal-hit và cả 5 đều vượt TLC10 về Recall. Chỉ F14protect đạt A3. **0/32 đạt đồng thời**, do đó dừng ở 404. Không chạy thêm seed. 960 batch mới, 7.680 lượt sinh để tính điểm, ngoài các batch chạy lại để kiểm tra. SHA-256 của từng tập JSON trên máy khớp với Colab.

[Bảng 32 bản](colab_runs/leftruns/analysis/screen_review/screen.csv) · [Ảnh hưởng của từng câu](colab_runs/leftruns/analysis/screen_review/influence.csv) · [Kết quả xét điều kiện](colab_runs/leftruns/analysis/screen_review/summary.json) · [Chính sách vị trí](leftloop/policy.py) · [Mã tổng hợp](leftloop/target_review.py)

**Phát hiện quan trọng nhất.** Chỉ cần bỏ câu covqa_015 trong phân tích độ nhạy, cả 5 bản dẫn trước EGI đều đổi dấu ΔEH. Mức tăng Recall so với TLC10 vẫn dương ở cả 5 bản khi bỏ riêng câu này. Giữ nguyên mọi câu khi tính điểm chính. Đây là lý do cần đánh giá riêng độ phủ và việc giảm lặp giữa những lượt đúng.

## Giao thức tiết kiệm

Mỗi cấu hình mới dùng **một seed 404** trên cùng 30 câu CoverageQA DEV đã dùng ở [vòng sáu seed](LEFTFLOOR_LOOP_2026-12-19.md). Mỗi câu sinh 8 lần, 32 NFE, 64 vị trí, BF16 trên Colab A100. Giữ nguyên phân phối token và chỉ thay đổi phân phối cặp vị trí ghi. Dùng cùng dữ liệu Det, EGI và TLC10 của repo đã chạy ở seed tương ứng. Chỉ chuyển tiếp khi đồng thời thỏa ba điều kiện sau, xét theo số chưa làm tròn.

1. A3 theo [giao thức](../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md). Recall@8 cao hơn Strict TPP Det và cận dưới CI 95% ghép cặp của ΔAccuracy so với Det ≥ −3 điểm phần trăm. Bootstrap 5.000 lần trên 30 câu, seed thống kê 42.
2. ΔEH so với EGI > 0. Tính trực tiếp theo từng cặp câu và seed, cân bằng số hit bằng rút không hoàn lại, gồm cả cặp có dưới 2 hit với chênh lệch 0.
3. Macro Recall@8 cao hơn TLC10.

Khi đạt, bổ sung 505 và 606 để có **tổng ba seed**. Lấy trung bình seed trong câu và áp lại cả ba điều kiện trước khi mở rộng thêm. Kết quả sàng lọc dùng để ra quyết định nội bộ. Việc thử nhiều bản trên cùng 30 câu và một seed dễ gây thiên lệch lựa chọn. Các CI là CI theo câu trong điều kiện đã chọn seed. Chưa thể suy ra kết quả trên prompt mới.

Ở seed 404, Det đạt 70,83% accuracy và 6,335% Recall. TLC10 đạt 8,107% Recall. EGI đạt 55,00% accuracy, 6,851% Recall. Không có một ngưỡng EH cố định của EGI vì m phụ thuộc ứng viên. Trong bảng, L là cận dưới ΔAccuracy, ΔR lấy mốc TLC10, ΔEH lấy mốc EGI. Acc, Recall tính bằng %, L và ΔR tính theo điểm phần trăm, ΔEH tính theo nhóm.

## Vòng 1 · Tăng sàn, ưu tiên vị trí chắc chắn

[Kế hoạch](leftloop/targets.json) · [Bảng điểm](colab_runs/leftruns/analysis/targets/goals.csv) · [Từng đối chiếu](colab_runs/leftruns/analysis/targets/pairs.csv) · [Từng câu](colab_runs/leftruns/analysis/targets/audit.json). Đã thu gọn lịch chạy ban đầu trước khi biết kết quả seed 404. Hoàn tất 240 batch và dừng trước seed 505.

| Bản | Acc | Recall | L | ΔEH | ΔR |
|---|---:|---:|---:|---:|---:|
| LFstart2, gốc | 70,83 | 8,692 | −3,75 | −0,139 | +0,585 |
| LFrise, gốc | 69,58 | 7,280 | −5,00 | −0,098 | −0,827 |
| T2rise | 70,42 | 7,573 | −4,17 | −0,200 | −0,534 |
| T2high | 68,75 | 7,966 | −8,75 | −0,152 | −0,141 |
| TriseHigh | 68,75 | 7,864 | −7,08 | −0,114 | −0,243 |
| T2cool | 68,75 | 8,433 | −8,75 | −0,066 | +0,326 |
| TriseCool | 67,50 | 8,027 | −8,33 | −0,083 | −0,080 |
| T2anchor | 68,75 | 8,170 | −8,33 | −0,154 | +0,063 |
| TriseAnchor | 69,17 | 8,361 | −5,83 | −0,011 | +0,254 |
| T2lateCool | 69,17 | 7,821 | −8,33 | −0,144 | −0,285 |

**Tách cơ chế.** T2high tăng η từ 0,05 lên 0,14 từ t=2. TriseHigh tăng η sau t=3 từ 0,085 lên 0,14, vẫn dùng 0,05 ở bốn bước đầu. Cool hạ nhiệt độ chọn vị trí từ 0,15 xuống 0,09, giữ hệ số risk 18. T2lateCool chỉ hạ xuống 0,075 từ t=8. Anchor cộng 8 vào log trọng số cặp chứa vị trí có xác suất cực đại cao nhất, sau đó áp cùng sàn trái. Cơ chế này vẫn cho phép ghi vị trí khác. KLfloor trong CSV đo phần chiếu so với prior riêng của từng bản. Không dùng nó như KL chung so với CP15 khi thay đổi prior.

**Sàn mạnh có thể ghi quá sớm.** Ở LFstart2, vị trí 0 được ghi tại t trung bình 15,49. T2high đẩy lên 7,63 và đồng thời mất accuracy, Recall, EH. T2cool cải thiện EH so với T2high nhưng L vẫn −8,75. Tăng xác suất ghi sớm đơn thuần chưa đủ.

**Tác dụng của ưu tiên một vị trí phụ thuộc lịch.** So với TriseHigh, TriseAnchor đưa ΔEH từ −0,114 lên −0,011 và L từ −7,08 lên −5,83. Cùng thay đổi trên T2high gần như giữ nguyên ΔEH. TriseAnchor hơn EGI +0,352 nhóm ở 7 câu có 6–15 nhóm chuẩn, nhưng kém −0,134 ở 21 câu trên 15 nhóm. Bỏ hai câu covqa_134 và covqa_015, ΔR so với TLC10 đổi thành −0,918. Chênh lệch gần 0 trên toàn bộ câu che mất sự khác biệt giữa các tầng.

**Quyết định.** 0/8 bản đạt. Vòng sau giữ ưu tiên một vị trí với cường độ sàn thấp hơn hoặc đảo lịch. Nhóm khác sẽ ưu tiên hai vị trí chắc chắn từ một mốc cụ thể để hạn chế sai lệch với Det ở phần sau, đồng thời giữ sàn lexical.

## Vòng 2 · Tách thời điểm khám phá khỏi ưu tiên độ tin cậy

[Kế hoạch](leftloop/targets2.json) · [Bảng điểm](colab_runs/leftruns/analysis/targets2/goals.csv) · [Đối chiếu](colab_runs/leftruns/analysis/targets2/pairs.csv) · [Từng câu](colab_runs/leftruns/analysis/targets2/audit.json). Seed 404, 240 batch. Mốc TriseAnchor được đọc lại từ vòng trước. Hai bản Mid dùng sàn tối đa 0,085. AriseFront đảo lịch thành 0,14 ở bốn bước đầu, sau đó 0,085. Settle và Split cộng 32 vào log trọng số mỗi vị trí thuộc top 2 confidence từ mốc trong cấu hình. Sàn vẫn có thể làm đổi cặp. Lex ưu tiên thêm vị trí có khối lượng từ vựng cao và độ tin cậy thấp ở hai bước đầu.

| Bản | Acc | Recall | L | ΔEH | ΔR |
|---|---:|---:|---:|---:|---:|
| A2mid | 68,75 | 7,983 | −6,67 | −0,160 | −0,124 |
| AriseMid | 69,58 | 7,437 | −5,00 | −0,109 | −0,669 |
| AriseFront | 69,58 | 9,642 | −5,83 | −0,057 | +1,535 |
| AriseSettle | 68,75 | 8,002 | −7,08 | −0,028 | −0,105 |
| A2settle | 68,33 | 8,385 | −7,50 | −0,089 | +0,278 |
| A2split | 69,58 | 8,602 | −6,25 | −0,029 | +0,495 |
| AriseSplit | 68,33 | 8,124 | −7,50 | −0,030 | +0,017 |
| AriseLex | 68,33 | 8,335 | −6,67 | −0,009 | +0,228 |

**Sàn ở đầu lịch.** AriseFront và AriseMid dùng cùng cường độ từ bước 4. Tăng sàn trong bốn bước đầu từ 0,05 lên 0,14 nâng Recall từ 7,437% lên 9,642%, accuracy trung bình bằng nhau. So với TLC10, AriseFront tăng 1,535 điểm Recall, chia thành −0,059 điểm sau cân bằng hit và +1,593 điểm dư. Phần quy đổi trên mỗi câu có thể khác dấu với ΔEH thô vì số nhóm chuẩn khác nhau. Bỏ hai câu từng ảnh hưởng mạnh vẫn còn +0,454 điểm Recall.

**Chỗ còn thiếu.** Ở câu có trên 15 nhóm chuẩn, AriseFront kém EGI 0,200 nhóm equal-hit, trong khi ở tầng 6–15 lại hơn 0,355. AriseLex thu hẹp khoảng cách ở tầng lớn còn −0,092 nhưng L giảm xuống −6,67. Việc ưu tiên top 2 về sau chưa giải quyết được A3. Khi prior dồn lên một cặp, sàn buộc chuyển xác suất sang lựa chọn rất hiếm, nên KLfloor của các bản Settle và Split lên 29–46 nat tích lũy. So với Det, AriseFront có accuracy cao hơn ở 6 câu và thấp hơn ở 8 câu. Một số câu trả lời sai là các tên riêng hợp lệ về cú pháp nhưng không thuộc nhóm đúng.

**Quyết định.** 0/8 bản đạt, không mở rộng seed. Kiểm tra sàn mạnh ở đầu lịch, kết hợp giảm can thiệp nếu vị trí trái nhất đã chắc chắn. Đối chiếu cả cách giảm liên tục và cách chuyển sang ưu tiên hai vị trí confidence cao.

## Vòng 3 · Cường độ sàn và độ chắc chắn ở mask trái nhất

[Kế hoạch](leftloop/targets3.json) · [Bảng điểm](colab_runs/leftruns/analysis/targets3/goals.csv) · [Đối chiếu](colab_runs/leftruns/analysis/targets3/pairs.csv) · [Từng câu](colab_runs/leftruns/analysis/targets3/audit.json). Seed 404, 240 batch. F24 thay η bốn bước đầu của AriseFront từ 0,14 thành 0,24, giữ η=0,085 ở phần sau. Với m là xác suất cao nhất trước nucleus của vị trí mask trái nhất, các bản unc nhân mức sàn với (1−0,8m). Các bản protect tắt sàn và ưu tiên mạnh cặp có confidence cao nhất khi m≥0,35. Prefix chỉ áp sàn khi vị trí 0 còn mask, Lex cộng thưởng từ vựng ở bước đầu, Delay bắt đầu sàn ở t=2.

| Bản | Acc | Recall | L | ΔEH | ΔR |
|---|---:|---:|---:|---:|---:|
| F24 | 67,92 | 9,237 | −7,92 | **+0,059** | **+1,130** |
| F24unc | 67,92 | 8,897 | −7,08 | −0,086 | +0,790 |
| F35unc | 67,08 | 9,358 | −9,58 | +0,001 | +1,251 |
| F24protect | 69,58 | 7,384 | −5,00 | −0,298 | −0,722 |
| F14protect | **70,83** | 7,384 | **−2,92** | −0,304 | −0,722 |
| F24prefix | 69,58 | 7,270 | −5,00 | −0,332 | −0,837 |
| F24lex | 69,58 | 7,384 | −5,00 | −0,298 | −0,722 |
| F24delay | 68,75 | 7,079 | −6,25 | −0,360 | −1,029 |

**Hai tiêu chí đi cùng nhau.** F24 đạt 1,833 nhóm đúng, ΔEH với EGI +0,059 [−0,203, +0,342] trên 30 câu, trong đó 20 câu có ít nhất hai hit ở cả hai bên. EH tăng ở 5 câu, giảm ở 4 câu. Chênh lệch ở tầng trên 15 nhóm vẫn âm −0,035. Bỏ hai câu ảnh hưởng lớn, ΔEH với EGI là −0,026 và ΔR với TLC10 chỉ còn +0,020. Ở F35unc, +0,001 nhóm rất gần hòa. Chưa có bằng chứng về ưu thế bền vững so với EGI.

**Vì sao F24 trượt A3.** ΔAccuracy trung bình −2,917 điểm vừa nằm trong biên 3 điểm, nhưng cận dưới là −7,917. Chỉ 4 câu tăng accuracy và 7 câu giảm. Riêng covqa_109 giảm 4/8 lượt đúng dù có thêm một nhóm sau cân bằng hit với Det. Trong câu này, 4 lượt chuyển sang cùng tên sai. Vẫn cần bảo vệ chất lượng trong lúc mở rộng độ phủ. So với TLC10, F24 tăng 1,130 điểm Recall gồm +0,500 điểm cân bằng hit và +0,630 điểm dư.

**A3 có thể đạt khi hạn chế can thiệp.** F14protect tăng 1,050 điểm Recall so với Det và đạt L=−2,917. Nhưng số bước mà sàn thực sự làm thay đổi prior ở F14protect chỉ 1,71 trên 32, so với 11,31 ở F24. Thời điểm ghi vị trí 0 trung bình dịch từ t=5,63 lên 27,05. Việc áp dụng ngưỡng ở mọi bước đã làm mất phần tăng độ phủ so với TLC10.

**Quyết định.** 0/8 đạt đồng thời. Tập trung một vòng sàng lọc tiếp vào thời điểm áp dụng biện pháp bảo vệ, tách tác động tắt sàn và tác động dồn prior vào top 2. Không mở thêm seed cho F24, F35unc hay F14protect.

## Vòng 4 · Chọn lúc bảo vệ quyết định ghi

[Kế hoạch](leftloop/targets4.json) · [Bảng điểm](colab_runs/leftruns/analysis/targets4/goals.csv) · [Đối chiếu](colab_runs/leftruns/analysis/targets4/pairs.csv) · [Từng câu](colab_runs/leftruns/analysis/targets4/audit.json). Seed 404, 240 batch. Giữ F24 làm gốc, hai bản P18 giảm sàn đầu lịch còn 0,18. Cơ chế bảo vệ mặc định khi m≥0,35 là bỏ sàn và ưu tiên top 2 theo độ tin cậy.

| Bản | Thay đổi | Acc | Recall | L | ΔEH | ΔR |
|---|---|---:|---:|---:|---:|---:|
| P24two | Bảo vệ từ t=2 | 69,17 | 8,186 | −5,00 | −0,111 | +0,079 |
| P24four | Bảo vệ từ t=4 | 68,33 | 9,144 | −7,92 | **+0,076** | +1,037 |
| P24done | Chỉ bảo vệ khi đã ghi vị trí 0 | 67,50 | 9,085 | −8,75 | +0,031 | +0,978 |
| P24loose | Ngưỡng m≥0,70 | 69,17 | 8,567 | −6,67 | −0,085 | +0,460 |
| P24fade | Tắt sàn theo m, giữ prior một vị trí | 69,17 | 8,956 | −5,83 | −0,060 | +0,849 |
| P18 | Sàn 0,18, không bảo vệ | 67,92 | 9,091 | −7,92 | +0,025 | +0,984 |
| P18four | Sàn 0,18, bảo vệ từ t=4 | 67,08 | 8,506 | −9,58 | −0,021 | +0,399 |
| P24gap | Chỉ bảo vệ t=0 và 1 | 68,75 | 8,808 | −8,33 | −0,048 | +0,701 |

**Thời điểm có tác dụng ở seed này.** Từ P24two sang P24four, giữ hai bước 2 và 3 cho chính sách F24 giúp tăng Recall từ 8,186% lên 9,144% và ΔEH từ −0,111 lên +0,076. L giảm từ −5,00 xuống −7,92. Đổi thời điểm đã làm thay đổi cả quỹ đạo phía sau nên chưa thể quy kết cho riêng một vị trí ghi.

**So với các mốc chính.** P24four có ΔEH so với EGI +0,076 [−0,195, +0,356]. Trong 20 câu đủ hai hit ở cả hai bên, 6 câu tăng, 4 giảm. Tầng 6–15 nhóm tăng +0,357 trong khi tầng >15 vẫn −0,011. So với TLC10, ΔR +1,037 [−0,923, +3,305] gồm +0,470 điểm cân bằng hit và +0,567 điểm dư. So với Det, ΔAccuracy −2,50 [−7,92, +2,08]. Hai câu covqa_096 và covqa_109 mất lần lượt 3 và 4 hit trên 8. Tính trên tất cả 30 câu, 4 câu tăng accuracy và 5 giảm. L vẫn dưới ngưỡng dù trung bình giữ trong biên 3 điểm.

**Kiểm tra bỏ từng câu.** Ở covqa_015, P24four hơn EGI 2,5 nhóm sau cân bằng hit. Bỏ riêng câu đó, ΔEH còn −0,008 và ΔR với TLC10 vẫn +0,785 điểm. Nếu bỏ cùng covqa_134, cả hai chênh lệch thành −0,008 và −0,080. Đây là phân tích độ nhạy sau khi xem kết quả.

| Bản | ΔEH đủ 30 câu | ΔEH bỏ covqa_015 | ΔR bỏ covqa_015 |
|---|---:|---:|---:|
| P24four | +0,076 | −0,008 | +0,785 |
| F24 | +0,059 | −0,025 | +0,881 |
| P24done | +0,031 | −0,054 | +0,725 |
| P18 | +0,025 | −0,060 | +0,731 |
| F35unc | +0,001 | −0,110 | +0,719 |

**Quyết định.** Giữ P24four làm đối chiếu về thời điểm, F14protect về bảo toàn accuracy và AriseFront về Recall. Không chọn bản nào để xác nhận ba seed. Nếu mở hướng mới, nên kiểm tra trong cùng quỹ đạo xem phân phối từ ở mask trái nhất có ổn định giữa hai bước hay không. Chỉ nâng sàn khi có nhiều lựa chọn từ vựng và phân phối đã ổn định. Đây là giả thuyết chưa thử, có thể dùng logits sẵn có, không cần thêm NFE. Cần tránh điều chỉnh riêng cho các câu có ảnh hưởng lớn vừa phát hiện.
