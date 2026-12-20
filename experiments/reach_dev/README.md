# Thử nghiệm DEV về thứ tự ghi khi nhiều phương án cùng tồn tại

Ngày 18/12/2026, dựa trên code a234c35 và báo cáo 3a8241c. Đề xuất thăm dò, chưa thay [khóa nghiên cứu 04](../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md). Câu hỏi chính là liệu chọn vị trí có nhiều phương án bền trước biên STOP có tăng số nhóm đáp án đúng khi cân bằng số lượt đúng và giữ accuracy hay không.

## Căn cứ trong kết quả được chia sẻ

[DEV F2](../../results/rcd_overnight/dev/stage2f_summary.json) dùng seed 303. Mỗi ô dưới đây thể hiện chênh lệch nhóm đúng mỗi prompt sau rarefaction, kèm CI 95% theo prompt. Cột cuối là thay đổi tỷ lệ đúng A trừ B. Các hàng có điều kiện chọn lịch sử khác nhau.

| Fork | Dream | LLaDA | ΔAccuracy Dream / LLaDA (điểm %) |
|---|---|---|---|
| RCD-05 so risk-only khi sàn bật lần đầu | 0 [0, 0] | +0,069 [0, 0,172] | −1,92 / −0,43 |
| Nội dung cao so với thấp ở bước 0 | +0,035 [−0,166, 0,267] | +0,400 [0,100, 0,700] | +2,08 / −2,92 |
| Nội dung ở 1/4 đầu so với vị trí dễ STOP ở 1/4 cuối | +0,021 [−0,129, 0,183] | +0,613 [0,329, 0,929] | −2,50 / −4,58 |

Dòng đầu có 13/29 prompt trên Dream/LLaDA, trong đó 8/21 prompt có ít nhất hai hit mỗi nhánh. Hai dòng sau có 30 prompt mỗi model. [Cách chọn cặp](../../src/phase2f_replay.py#L595) còn thay đổi vị trí, confidence và ngữ cảnh. Chưa thể quy hiệu ứng riêng cho EOS. Trường policy_v2 trong báo cáo là phiên bản **giao thức fork** dùng policy_eta. Nó không phải sampler RCD v2 DEV 0.1.

[F3](../../results/rcd_overnight/validation_0.05/stage2f_summary.json) cho RCD-05 tăng SVP so với M3 lần lượt 0,0041 / 0,0046 với p Holm 1,0. So với Strict Det, ΔAccuracy +2,81 / −5,00 điểm %, cận dưới −5,00 / −14,37. Trên LLaDA, 14 câu có trên 15 nhóm chuẩn đóng góp toàn bộ mức giảm điểm trung bình theo ba tầng (−7,14 điểm % trong tầng, hai tầng còn lại 0). Cùng trên LLaDA, so risk-only, seed 404 có 95 → 95 hit, 26 → 26 nhóm, seed 505 có 106 → 96 hit, 26 → 28 nhóm. Vì thế không nên coi thêm nhóm là đã thắng. F3 chỉ dùng để mô tả.

## Đọc toán v2

Các kết quả trong [05](../../docs/v3.4.3_sw_vcd_acl2027/05_RCD_V2_METHOD_SPEC.md) về tính lõm nghiêm, phân rã KL theo lead, DP và đổi luật một lần phù hợp với giả thiết đã nêu. Kết luận này dựa trên đọc công thức và code. Chưa có kiểm chứng đầy đủ độc lập mọi đường chạy số học. Phần thiếu để dự đoán hiệu quả là dấu của thay đổi xác suất nhóm ở §7. Một chuỗi token có thể là alias hoặc sai, và hai vị trí có cùng điểm có thể có continuation rất khác.

**Một ngưỡng loại trừ tính được.** Xét M mask, k vị trí ghi, vị trí 0 có n token LEX đồng xác suất và mọi vị trí khác chắc chắn STOP. Mọi exposure bằng 0. Tỷ lệ số tập có và không có vị trí 0 là k/(M−k). Do đó

$$p=P(J=0)=\left[1+\frac{M-k}{k}\exp((1-1/n)/\tau)\right]^{-1},\quad
g_n=\sqrt{8(n-1)/n^3}.$$

Trước mọi ràng buộc, đối ngẫu tại 0 cho

$$V^*\le V_{free}=\log(1+p(\exp(\beta g_n)-1))/\beta-pg_n.$$

Nếu vế phải dưới 0,005 thì **kể cả bộ giải hoàn hảo cũng bỏ qua bước đó**. Với k cố định và n lớn, p nhỏ và g giảm, hai hiệu ứng cùng đè lợi ích. Với M tăng và k,n cố định, cận về 0. Ví dụ chỉ mô tả một bước, không kết luận rằng tất cả các bước đều bị bỏ. Đếm n token ở một vị trí khác với số nhóm đúng của prompt.

## Đề xuất và chứng minh

Dùng lại P = CP15 + Risk18, cùng lịch k, cùng luật token và suffix của v2. Trên mỗi lượt độc lập, xét bước t từ 1 tới trước ceil(T/4), can thiệp tối đa một lần. Bước đầu t=0 chỉ lưu dự báo. Trên vị trí i còn MASK trước biên B, lấy tối đa 8 token LEX đứng đầu ở bước trước. Với mỗi token v trong tập đó, đặt

$$h_{iv}=\min(p_{t-1,i}(v),p_{t,i}(v)),\qquad
b_i=\sum_{u\ne v}h_{iu}h_{iv}.$$

Ngoài biên đặt b=0. Chỉ dùng xác suất sau nucleus. Một cách hiểu chính xác là lấy hai bản sao độc lập từ phân phối con h, gán phần dư vào một ký hiệu rỗng. b là xác suất cả hai đều LEX và khác nhau. Không thực sự rút thêm mẫu. Nếu z là tổng h thì b bằng z² trừ tổng bình phương, nên 0 ≤ b ≤ z² ≤ a². Nếu chỉ có một token chung thì b=0. Với n từ 2 đến 8 phương án đồng đều giữ nguyên, b=1−1/n. Với n>8 đồng đều và giữ nguyên, b=56/n². Đây là giới hạn chống đuôi phân tán và cũng có thể bỏ lỡ câu nhiều đáp án. Tín hiệu có thể mạnh khi hai alias sai cùng bền.

Gọi π là luật lead của P và δ_j là khối điểm tại lead khả thi j. Với mỗi j xét một đoạn

$$q^{(j)}(w)=(1-w)\pi+w\delta_j,\quad 0\le w\le 0.25.$$

Chọn w lớn nhất thỏa các giới hạn cứng của v2, sau đó chọn j có **mức tăng kỳ vọng** w(b_j−π·b) lớn nhất. Dùng P nếu mức tăng dưới 0,005. Ngưỡng này áp dụng cho gain thô, khác V ròng của v2. Trần 0,25 cùng ngưỡng gain là lựa chọn DEV chưa hiệu chỉnh. Công thức không trừ thêm KL khỏi lợi ích. So với v2 đã đổi cả điểm lẫn họ hành động và mục tiêu, cần các ablation bên dưới.

- Mỗi moment x thuộc a, c, r⁺, r⁰ đổi đúng w(x_j−π·x). Chỉ giới hạn hướng xấu, với ngân sách 0,05π·a, 0,15, 0,01 và 0,01 tương ứng. DP của v2 đã tính trên cả tập với suffix, gồm cả LEX đã ghi khi tính exposure. Giữ E[A_full] ≥ E[A] ≥ 0,95π·a. Bảo đảm chỉ cho bước đang xét.
- Đặt p=π_j và s=p+w(1−p). Theo chain rule, KL của tập bằng kl(s‖p), vì phần còn lại giữ nguyên tỷ lệ. Đạo hàm theo w bằng (1−p) log(s(1−p)/(p(1−s))) ≥ 0. Cắt w bằng 32 vòng chia đôi với trần 0,75 nat, giữ đầu dưới. Trong số học thực sai số mỗi w ≤ 0,25/2³², sai số gain tối đa bằng cận đó. Tối ưu trong hợp các đoạn, không tuyên bố tối ưu toàn simplex. Khi p rất nhỏ, KL vẫn hạn chế w.
- w=0 luôn khả thi. Hỗ trợ đầy đủ do w≤0,25. TV bằng w(1−p), khi bật xác suất j tăng nghiêm ngặt và kỳ vọng b tăng. Nếu không có LEX, mọi b bằng nhau, k=0 hoặc k=M thì dùng P. Chọn vị trí trước khi rút token bằng RNG riêng giữ nguyên luật token cục bộ theo Bayes. Mọi bước khác dùng P, kể cả nếu hành động thực tế không ghi LEX. Không dùng đáp án chuẩn hoặc thông tin giữa các lượt sinh.
- DP, giải theo lead và lấy mẫu tốn O(kM+32M) sau xử lý tín hiệu, lưu thêm O(8L) giữa hai bước. Quét logits để tìm top 8 tốn O(L|V|) với 8 cố định cho bản tham chiếu. Không thêm forward của model trong decoder. Pilot chạy nhiều nhánh để đánh giá nên tốn thêm GPU.

## Phép thử phân biệt chọn sai chỗ và can thiệp quá yếu

Ở cùng lịch sử, cùng continuation, gọi P_j là luật ép lead j rồi lấy suffix theo P. Với K_y là xác suất kết thúc ở nhóm y, do phép trộn,

$$K_y(Q)-K_y(P)=w[K_y(P_j)-K_y(P)].$$

Đẳng thức áp dụng cả cho yield. Ví dụ, nếu w=0,12 và ép lead làm giảm accuracy 20 điểm %, thì riêng ở lịch sử đó thiệt hại kỳ vọng là 2,4 điểm %. Không suy từ biến thiên của confidence ra accuracy. Cũng không nhân chênh lệch Recall@8 hay equal-hit của nhánh ép với w vì các endpoint này phi tuyến. Cận phân phối tổng quát cho một sự kiện là w(1−π_j). Tùy chọn chặt hơn về mặt lý thuyết là ép w(1−π_j) ≤ 0,03 trên mọi lịch sử. Khi chỉ can thiệp một lần, cận TV toàn quỹ đạo đảm bảo chênh accuracy quần thể so với P tối đa 3 điểm %. Điều đó chưa đảm bảo CI, so sánh với Det hay Q_ctrl. Đây chỉ là biến thể, chưa dùng trong pilot.

[Script fork](fork.py) lấy 8 continuation trên mỗi nhánh P, Q và P_j ở lần bật đầu trên lịch sử Strict Det rồi cùng tiếp diễn Strict Det, seed 303. Q là ứng viên. P_j là chẩn đoán có thể vượt ngân sách rủi ro và KL. Để giảm nhiễu khi w nhỏ, [phân tích](analyze.py) tính thêm trung bình theo 256 mặt nạ chọn giữa hai nhánh P và P_j ở từng draw, trọng số w^h(1−w)^(8−h). Mỗi draw ghép cùng vị trí và bước qua các nhánh. Trung bình này tích phân chính xác các đồng xu trộn khi đã có 8 cặp, không sinh thêm quan sát độc lập. Do ghép RNG khác nhánh Q lấy trực tiếp, kỳ vọng **chênh lệch equal-hit ghép cặp** có thể khác. Báo riêng nhánh Q lấy trực tiếp theo endpoint gốc. Không gộp 256 mặt nạ thành cỡ mẫu.

| Kết quả trên DEV | Cách đọc |
|---|---|
| Ép lead vẫn không tăng equal-hit, hoặc làm giảm rõ accuracy | Ưu tiên bác bỏ điểm và thời điểm. Tăng w không sửa được dấu của hiệu ứng một lượt tại cùng lịch sử. |
| Ép tốt, Q hầu như không đổi | Xem w, TV, số lịch sử đủ điều kiện, số câu m≥2 và mức bất định. |
| Q tăng yield nhưng equal-hit phẳng | Chỉ ghi nhận lợi ích về số câu đúng. |
| Q tăng equal-hit, giữ accuracy, vượt cả hai đối chứng thời gian | Đáng mở rộng sang rollout đúng P, rồi so với v2 và hiệu chỉnh lại Q_ctrl trên DEV theo tài liệu 04. |

## Kết quả đã có

[80 trạng thái mô phỏng](synthetic.json) dùng [solver của partner](../../src/rcd_v2_sampler.py) qua [mechanism.py](mechanism.py). Mỗi ô dưới là phần trăm xác suất chọn vị trí 0 trong một bước, M=62, k=2. Các phân phối là đầu vào lý tưởng hóa của DP, không qua model hay nucleus thật. Trừ dòng cuối, tập token giữ nguyên qua hai bước.

| n | P | v2 | Chỉ đổi điểm | Chỉ đổi phép tối ưu | Đổi cả hai |
|---|---|---|---|---|---|
| 2 | 0,1188 | 18,153 | 6,097 | 18,153 | 18,153 |
| 4 | 0,0225 | 0,0225 | 8,308 | 13,674 | 13,674 |
| 8 | 0,0098 | 0,0098 | 9,669 | 12,120 | 12,120 |
| 16 | 0,0064 | 0,0064 | 0,0064 | 11,459 | 11,459 |
| 64 | 0,0047 | 0,0047 | 0,0047 | 0,0047 | 0,0047 |
| 8, đổi hết token | 0,0098 | 0,0098 | 0,0098 | 12,120 | 0,0098 |

Tăng xác suất trong ví dụ tĩnh chủ yếu có thể đạt bằng thay phép tối ưu. Lợi ích riêng của lịch sử ở đây là loại can thiệp khi toàn bộ phương án đổi. Dữ liệu thật mới cho biết bỏ qua các thay đổi này là đúng hay sai. Với n=64 phương pháp vẫn có thể bỏ qua hoàn toàn. Không dùng mô phỏng để kết luận tăng độ phủ đúng.

[Đo lại](timing.py) trên các tệp cục bộ results/phase_b_half/half_{dream,llada}_entropy_default, 30 prompt InfChat DEV × 8, BF16, 64 bước. Có 111/240 và 105/240 lượt ghi ít nhất một token nằm trước STOP cuối ở bước đầu tiên, kể cả FMT. Số lượt có STOP được ghi trước khi ghi bất cứ token nào thuộc prefix cuối là 77/240 và 135/240. Đây là chính sách entropy lịch sử, không ngoại suy sang P. Dữ liệu gốc có thể thiếu khi clone repo sạch. Chờ quan sát thứ hai có thể quá muộn.

## Thực thi và phạm vi

Ở gốc repo, dùng Python trong môi trường có dependencies của dự án. Hai lệnh đầu tái tạo phân tích CPU. Hai lệnh sau minh họa pilot GPU với checkpoint BF16 đã khóa, Transformers 4.57.6, 30 câu CoverageQA DEV. Đổi llada thành dream để chạy model còn lại. Thêm --mode current cho điểm chỉ dùng bước hiện tại cùng cửa sổ bắt đầu t=1, hoặc --mode immediate để cho phép ngay t=0, và dùng tên tệp mới.

~~~bash
~/bienkieu_env/bin/python -m experiments.reach_dev.mechanism
~/bienkieu_env/bin/python -m experiments.reach_dev.timing
python -m experiments.reach_dev.fork llada llada_persistent.jsonl
python -m experiments.reach_dev.analyze llada_persistent.jsonl
~~~

Pilot chỉ đánh giá fork thăm dò, không thay pipeline F0/F2/F3. Chưa bao gồm đối chứng âm độc lập, full rollout, khớp Q_ctrl, bộ ngắn hay đánh giá A/B/C. Tập DEV CoverageQA có 2 câu hẹp, 7 vừa và 21 rộng. Seed mới trên cùng prompt không phải xác nhận độc lập. So sánh các cửa sổ phải báo tỷ lệ đủ điều kiện và dùng cả trung bình trên toàn 30 prompt với đóng góp 0 nếu không can thiệp, vì mỗi luật chọn lịch sử khác nhau.

Tài liệu liên quan gồm [SWD](https://arxiv.org/abs/2604.17068) dùng độ lệch KL qua các bước và [LESS](https://arxiv.org/abs/2606.16908) dùng độ bền top-1 cùng độ ổn định phân phối. Điểm cần kiểm chứng riêng là nhiều khả năng lexical cùng tồn tại, và tác dụng của việc chuyển xác suất từ các hành động chủ yếu ghi STOP. Chưa kết luận tính đầu tiên. Thử nghiệm persist lịch sử trong stash của workspace từng lọc token đuôi khi sample, có kết quả bất lợi. Đề xuất này dùng lịch sử ở tầng chọn vị trí. Đối chứng current là cần thiết để đo thêm giá trị của lịch sử.
