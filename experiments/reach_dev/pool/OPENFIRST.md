# OpenFirst: giữ Acc, tăng độ đa dạng

Cập nhật 26/12/2026. Số của bản khoá ngày 24/12, chạy trên hai tập test của bài.

Hỏi một mô hình khuếch tán cùng một câu tám lần thì trung bình có năm tới sáu câu trả lời y hệt nhau. OpenFirst sửa chuyện này mà không huấn luyện lại: trước khi viết, mô hình tự kiểm tra các cách mở đầu, rồi mỗi bản nháp chọn lấy một cách.

So với bộ giải mã chuẩn (Det, luôn viết trước chỗ mô hình chắc nhất), tám bản nháp của OpenFirst có số đáp án đúng khác nhau gấp 1,5 tới 2,3 lần. Acc trung bình không giảm ở mô hình nào trong bốn mô hình đã thử. Hai mô hình Base giữ nguyên Acc (+0,03 và +0,07 điểm). Hai mô hình Instruct tăng 4,2 và 16,6 điểm, lên mức trung bình cao nhất trong các phương pháp đã so.

| Det → OpenFirst | Acc, % | Số đáp án đúng khác nhau | Câu hỏi có từ ba đáp án đúng khác nhau, % | SVP, văn bản mở |
|---|---|---|---|---|
| LLaDA Instruct | 59,34 → 63,50 | 1,06 → 1,87 | 5,9 → 32,8 | 0,085 → 0,163 |
| Dream Instruct | 51,24 → 67,84 | 0,99 → 2,27 | 7,4 → 46,3 | 0,089 → 0,181 |
| Dream Base | 66,74 → 66,76 | 1,57 → 2,37 | 20,4 → 47,6 | 0,155 → 0,211 |
| LLaDA Base | 59,54 → 59,61 | 1,54 → 2,69 | 21,6 → 49,5 | 0,172 → 0,203 |

Ba cột đầu đo trên 95 câu CoverageQA test, tám bản nháp mỗi câu, năm seed (LLaDA Base hai seed). Cột cuối đo trên 50 yêu cầu mở của InfChat test. SVP cho biết hai bản nháp khác nghĩa nhau bao nhiêu, cặp nào có bản hỏng thì tính 0. Tỉ lệ bản hỏng (rỗng, từ chối hoặc lặp từ) cũng giảm nhiều: từ 24,1% xuống 4,5% trên LLaDA Instruct, từ 32,8% xuống 6,3% trên Dream Instruct.

![Từ Det tới OpenFirst trên bốn mô hình](figures/fig_story.png)

Mỗi chấm là một phương pháp, mũi tên đi từ Det tới OpenFirst. Xét riêng từng seed, cả 17 lượt chạy đều có nhiều đáp án đúng hơn Det. Acc thấp hơn Det ở ba lượt, đều trên mô hình Base, từ 1,45 tới 2,24 điểm.

## Story

| Câu của story | Partner đã chạy | Mình đã chạy |
|---|---|---|
| 1. Mô hình biết nhiều đáp án đúng, nhưng bộ giải mã chuẩn cứ lặp lại một đáp án. | Tăng từ 8 lên 32 bản nháp | 40 bản nháp trên test; đếm đáp án đúng trong các cách mở đầu |
| 2. Tăng đa dạng không bắt buộc mất Acc. | Đổi cách xếp hạng ô; đổi thứ tự viết trên bốn mô hình | Chỉ đổi thứ tự viết, trên test |
| 3. Các phương pháp có sẵn vẫn phải đổi cái này lấy cái kia. | Bảy phương pháp đã công bố, trên đúng hai tập test | Chạy lại cùng câu, cùng seed; đổi nhiệt độ và số bước |
| 4. Chỗ quyết định là token đầu của câu trả lời. | Ghi lại từng bước giải mã; thay dấu kết thúc sớm bằng chữ | Ép bước viết token đầu; làm phẳng từng ô một |
| 5. OpenFirst kéo xác suất của các token đầu lại gần nhau để có thêm đáp án, và để mô hình tự loại cách mở đầu sai để giữ Acc. | – | Thêm từng thừa số của công thức; so hai cách chấm |

## OpenFirst làm gì

Lấy câu "Kể tên một hãng xe Mỹ" làm ví dụ, chạy trên LLaDA:

1. **Liệt kê.** Chạy mô hình một lần trên canvas trống để lấy các token đầu khả dĩ, tối đa 16. Toyota và Honda chiếm hơn một nửa xác suất, dù cả hai là hãng Nhật.
2. **Kiểm tra.** Viết nốt mỗi token thành một câu trả lời ngắn, rồi hỏi chính mô hình xem câu đó có đúng không (ba câu Yes/No, lấy trung bình). Nó bác Toyota và Honda, nhận Ford, Chevrolet, General Motors và Chrysler.
3. **Viết.** Mỗi bản nháp tự rút token đầu theo công thức bên dưới, không nhìn bản khác. Nó viết 16 token đầu từ trái sang phải, phần còn lại viết theo thứ tự của LFstart2 (ưu tiên chỗ chắc, có chút ngẫu nhiên).

![Một câu hỏi đi qua ba bước](openfirst/fig_method.png)

Tesla cũng là hãng Mỹ mà bị chấm hơi thấp, nên bước kiểm tra vẫn có lúc sai.

Xác suất rút token đầu là **q ∝ p^(1/4) · exp(2,5·s)**. Ở đây p là xác suất mô hình cho token đó, còn s là mức mô hình nghiêng về "Yes" khi tự kiểm tra.

Mỗi thừa số lo một nửa của story. Thừa số p^(1/4) lo độ đa dạng: nó kéo các xác suất lại gần nhau, nên Toyota đang gấp 33 lần Chrysler chỉ còn gấp 2,4 lần. Thừa số exp(2,5·s) lo Acc: nó gần như loại những câu mà mô hình tự bác. Đưa từng thừa số vào thì thấy rõ:

| Luật rút token đầu | LLaDA: Acc | số đáp án | Dream: Acc | số đáp án |
|---|---|---|---|---|
| luật gốc, nhiệt độ 0,6 | 60,6 | 1,44 | 60,8 | 1,61 |
| đổi thành p^(1/4) | 48,7 | 2,41 | 49,6 | 2,73 |
| nhân thêm exp(2,5·s), tức là OpenFirst | 63,5 | 1,87 | 67,8 | 2,27 |

Cả ba dòng đều viết 16 token đầu từ trái sang phải; dòng đầu dùng canvas và số bước đầy đủ như baseline. Kéo xác suất lại gần nhau thì có thêm khoảng một đáp án nhưng mất 11 tới 12 điểm Acc. Bước tự kiểm tra lấy lại 15 và 18 điểm, và vẫn giữ được khoảng một nửa số đáp án vừa thêm.

Yêu cầu mở như "viết một bài thơ" không có đáp án để kiểm tra, nên khi đó s = 0 và chỉ còn p^(1/4).

Hai bước đầu được trừ vào ngân sách giải mã. Với câu trả lời ngắn, tám bản nháp đưa 252 (LLaDA) và 251 (Dream) chuỗi qua mô hình, Det cần 256. Số lần gọi mô hình thì nhiều hơn, 38 và 40 so với 32, nên mỗi câu mất 4,1 và 4,0 giây, còn Det mất 3,5 và 3,9 giây.

## Bằng chứng cho từng câu của story

### 1. Mô hình biết nhiều đáp án nhưng cứ lặp lại một

Hỏi tên một kim loại chuyển tiếp, Dream dùng Det trả lời "Iron" cả tám lần, ở cả năm seed. Dùng OpenFirst, seed đầu tiên được năm kim loại (Iron, Nickel, Titanium, Manganese, Copper), bốn seed sau được từ hai tới bốn, và mọi bản nháp đều đúng. LLaDA với câu này chỉ thêm được Copper, ở ba trong năm seed.

Hỏi thêm nhiều lần không giúp mấy. Partner tăng từ 8 lên 32 bản nháp trên bộ giải mã gốc của mô hình: tổng số đáp án của 20 câu hỏi chỉ tăng từ 22,8 lên 30,0 trên Dream và từ 21,9 lên 28,0 trên LLaDA ([tổng kết Phase B0](../../../results/phase_b0/B0_CLOSURE_SUMMARY.md), mục 3). Trên tập test, 40 bản nháp của Det vẫn có Recall thấp hơn 8 bản của OpenFirst: 10,4% so với 11,8% trên LLaDA, 7,8% so với 14,5% trên Dream.

Trong khi đó, đáp án đã có sẵn trong mô hình. Các token đầu mà OpenFirst liệt kê được dẫn tới trung bình 4,4 (LLaDA) và 5,6 (Dream) đáp án đúng, còn tám bản nháp của Det chỉ đưa ra khoảng một.

### 2. Tăng đa dạng không bắt buộc mất Acc

Acc đếm bao nhiêu bản nháp đúng. Độ đa dạng xem các bản đúng đó chia cho bao nhiêu đáp án. Lấy một câu có ba đáp án đúng và 80% bản nháp đúng: chia 70/5/5 thì tám bản nháp chạm trung bình 1,67 đáp án, chia 30/25/25 thì được 2,74. Acc của hai trường hợp bằng nhau.

Partner thấy đúng điều này trên mô hình thật. Với Dream, hai cách xếp hạng ô (theo token vừa rút, hoặc trước khi rút) cùng cho 100 bản đúng trong 160, nhưng cách đầu được 31 đáp án, cách sau được 37 ([Gate B1](../../../results/phase_b_gate_b1/GATE_B1_REPORT.md)). Trên LLaDA là 22 và 29 đáp án, với 99 và 96 bản đúng.

Partner cũng thử thêm ngẫu nhiên vào thứ tự viết, trên bốn mô hình khuếch tán. So với chính bộ giải mã đó khi thứ tự cố định, số đáp án tăng ở cả bốn, còn Acc đổi từ −3,75 tới +3,13 điểm ([bảng 3](../../../docs/v3.4.3_sw_vcd_acl2027/02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.2.md)):

| 20 câu validation, tám bản nháp | Dream | LLaDA | LLaDA2.0-mini | SDAR |
|---|---|---|---|---|
| Tổng số đáp án | 22 → 27 | 17 → 20 | 17 → 21 | 21 → 22 |
| Acc, % | 65,6 → 61,9 | 50,6 → 50,0 | 78,1 → 81,3 | 58,8 → 57,5 |

Trên tập test cũng vậy. Từ Det sang LFstart2 chỉ có thứ tự viết là khác, thế mà số đáp án tăng từ 1,06 lên 1,43 trên LLaDA và từ 0,99 lên 1,68 trên Dream, Acc cũng tăng (59,3 lên 61,3 và 51,2 lên 61,9). OpenFirst dùng lại thứ tự này cho phần sau của câu trả lời.

### 3. Các phương pháp có sẵn phải đổi cái này lấy cái kia

Partner chạy bảy phương pháp đã công bố trên đúng hai tập test của bài ([báo cáo Phase C](../../../results/official_baselines_b200/phase_c/OFFICIAL_BASELINES_REPORT.md)). EGI đa dạng nhất nhưng Acc thấp nhất trên cả hai mô hình. DAEDAL, TCT và SRD chính xác nhất, nhưng ở văn bản mở tám bản nháp của chúng chưa tới hai ý khác nhau (EGI có khoảng 3,5). Mình chạy lại tất cả với cùng câu hỏi và cùng seed như OpenFirst, kết luận không đổi:

| Phương pháp | LLaDA: Acc | số đáp án | Recall@8 | SVP | Dream: Acc | số đáp án | Recall@8 | SVP |
|---|---|---|---|---|---|---|---|---|
| Det | 59,3 | 1,06 | 7,2 | 0,085 | 51,2 | 0,99 | 6,5 | 0,089 |
| EGI | 53,9 | 1,80 | 11,7 | 0,141 | 46,9 | 1,84 | 11,9 | 0,157 |
| TLC | 61,4 | 1,25 | 9,3 | 0,131 | 61,7 | 1,56 | 10,1 | 0,129 |
| TCT | 61,4 | 1,19 | 8,9 | 0,087 | 64,9 | 1,38 | 9,0 | 0,063 |
| DAEDAL | 61,3 | 1,20 | 8,9 | 0,080 | 65,8 | 1,40 | 9,0 | 0,067 |
| SRD (tất định, một seed) | 61,1 | 0,61 | 4,7 | 0,000 | 65,3 | 0,65 | 5,4 | 0,000 |
| TAPS | 58,7 | 1,11 | 7,9 | 0,106 | 47,7 | 1,11 | 7,7 | 0,086 |
| EOSER | 59,6 | 0,79 | 6,0 | 0,091 | 54,8 | 1,04 | 6,8 | 0,079 |
| M3 (của partner) | 60,4 | 1,27 | 9,3 | 0,143 | 60,5 | 1,54 | 10,1 | 0,138 |
| LFstart2 (chỉ đổi thứ tự) | 61,3 | 1,43 | 10,3 | 0,144 | 61,9 | 1,68 | 11,1 | 0,147 |
| **OpenFirst** | **63,5** | **1,87** | **12,1** | **0,163** | **67,8** | **2,27** | **14,5** | **0,181** |

Mình cũng thử tăng nhiệt độ và gấp đôi số bước cho Det, EGI, TLC và LFstart2. Không bản nào có cả Acc lẫn Recall@8 bằng OpenFirst.

### 4. Chỗ quyết định là token đầu

Partner ghi lại từng bước của bộ giải mã gốc. Ở 75% bản nháp của Dream và 90% của LLaDA, nó đặt một dấu kết thúc trước khi viết token đầu ([quỹ đạo giải mã](../../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md)). Nhưng chỉ sửa dấu kết thúc thì không đủ. Khi partner thay một dấu kết thúc sớm bằng chữ, câu dài ra nhiều (6,3 lên 27,9 token trên LLaDA, 1,3 lên 26,5 trên Dream) mà số đáp án gần như đứng yên, 16 thành 18 và 20 thành 18 ([Phase A](../../../docs/current/PHASE_A_FINAL_REPORT.md), mục 2.4).

Can thiệp vào token đầu thì cả hai số đo cùng đổi. Mình giữ nguyên luật của mọi token trong Det, chỉ ép bước viết token đầu (hai seed):

| Bước viết token đầu | LLaDA: Acc | số đáp án | Dream: Acc | số đáp án |
|---|---|---|---|---|
| 1, 4, 8, 16, 24 | 60,9 tới 61,7 | 1,43 tới 1,48 | 60,1 tới 63,4 | 1,46 tới 1,54 |
| 32 (bước cuối) | 59,2 | 1,06 | 46,6 | 0,98 |

Det rơi đúng vào dòng dưới: hễ các bản nháp còn khác nhau ở token đầu, nó để token đó tới hai bước cuối.

Làm phẳng đúng một ô bằng p^(1/4) cũng cho kết luận này. Ở ô đầu, số đáp án tăng thêm 0,82 và 0,86. Ở ô thứ hai, thứ ba và thứ tư thì không tăng.

### 5. Tự kiểm tra giữ được Acc

Bảng hai thừa số ở trên là bằng chứng chính. Bước này có ích vì mô hình chấm tốt hơn đoán: nó xếp cách mở đầu đúng lên trên cách sai ở 76,2% (LLaDA) và 88,3% (Dream) số cặp, còn xác suất chỉ được 67,1% và 60,6%.

Số mũ 2,5 là nút chỉnh giữa hai mục tiêu. Giảm xuống 1 thì được 2,27 (LLaDA) và 2,62 (Dream) đáp án, nhưng Acc còn 58,4 và 62,6. Tăng lên 5 thì Acc là 64,1 và 70,4, còn 1,43 và 1,82 đáp án. Hai lượt này chạy hai seed, sau khi đã chốt 2,5 trên câu dev.

### Số đo có đáng tin không

Partner đã kiểm riêng phần này trong [Phase A](../../../docs/current/PHASE_A_FINAL_REPORT.md) (mục 2.4). So khớp đáp án theo luật chặt hay luật mặc định chỉ lệch nhau tối đa 0,53 điểm. Mô hình suy luận ngôn ngữ không tìm ra đáp án đồng nghĩa nào bị bỏ sót (0/76 và 0/63 trường hợp đem kiểm trên LLaDA). Hai mô hình nhúng khác xếp hạng 30 lượt chạy gần như BGE-M3, tương quan hạng 0,92 và 0,98.

## Phải ghi rõ trong bài

- "Giữ Acc" được kiểm bằng ngưỡng đặt trước: Acc trừ Det, cận dưới của khoảng tin cậy 95% không được thấp hơn −3 điểm. Hai mô hình Instruct đạt: +4,16 [−2,32; 10,61] trên LLaDA và +16,61 [10,16; 23,37] trên Dream. Hai mô hình Base chưa đạt vì khoảng còn rộng, gộp lại là +0,05 [−4,14; 4,41]. Với Base chỉ viết là Acc trung bình không giảm.
- "Acc cao nhất" là nói về trung bình. Trên hai mô hình Instruct, OpenFirst hơn DAEDAL, TCT và SRD từ 2,0 tới 2,9 điểm, nhưng khoảng tin cậy 95% đều chứa 0.
- Phần chắc hơn là độ đa dạng. SVP hơn mọi baseline trên cả hai mô hình Instruct, khoảng tin cậy nằm hẳn trên 0. Recall@8 cũng vậy trên Dream. Trên LLaDA thì hơn mọi baseline trừ EGI (+0,37 [−1,42; 2,27]), mà Acc của EGI thấp hơn 9,58 điểm. Phần hơn LFstart2, bản chỉ đổi thứ tự của mình, cũng chưa chắc trên LLaDA (+1,81 [−0,47; 4,08]).
- Lượt đọc hai seed đầu tiên, Acc của Dream là 66,51, thấp hơn SRD do partner chạy (67,37). Năm seed thì được 67,84. Bài ghi cả hai lần đọc.
- Trên LLaDA Base, mọi phương pháp khác trừ Det đều có Acc cao hơn OpenFirst (60,9 tới 64,2).
- Chuyện token đầu bị để tới cuối đúng với mọi bản nháp trên hai mô hình Instruct. Trên Dream Base và LLaDA Base chỉ có 21% và 34% bản nháp như vậy.
- Lấy nhiều bản nháp thì EGI bắt kịp về recall, từ 16 bản trên LLaDA và ở 40 bản trên Dream.
- Với 24 câu yêu cầu trả lời ngắn của partner, tỉ lệ tuân thủ là 0,945 trên LLaDA và 0,846 trên Dream, sát dưới mức 0,85 đặt trước.
- Không viết "mô hình khuếch tán lặp ý hơn mô hình viết từ trái sang phải" như một kết luận chung. Trên 20 câu validation của partner thì đúng với cả hai mô hình Base (17 so với 43 đáp án, 21 so với 44, [báo cáo cùng nhiệt độ](../../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md)). Trên tập test, cùng nhiệt độ 0,6 và cùng số bản đúng, LLaDA ít đáp án hơn Llama rõ rệt, còn Dream thì không ít hơn Qwen.
- Các số validation của partner ở câu 1, 2 và 4 lấy từ 20 câu hỏi (phần thay dấu kết thúc là 15 câu), chưa chỉnh cho nhiều phép so, và đo trên những bộ giải mã khác Det. Nên ghi là thí nghiệm thăm dò; phần xác nhận là số trên tập test.
- Hai tập test đã mở cho các bản trước của mình. Mọi hằng số của OpenFirst chọn trên câu dev.
- OpenFirst lệch khoá Phase II ở bốn chỗ: luật của token đầu, thứ tự gần như cố định của 16 ô đầu, các lượt chạy thêm để kiểm tra, và canvas ngắn hơn. Partner cần đồng ý trước.

## Dùng khi viết bài

- Phần method bằng tiếng Anh: [openfirst/method.tex](openfirst/method.tex), xem nhanh ở [method.pdf](openfirst/method.pdf).
- Bảng LaTeX: [paper_tables_5seeds.tex](paper_tables_5seeds.tex). Bảng hai thừa số có nhãn `tab:factors`.
- Hình cho phần mở bài: [figures/fig_story.pdf](figures/fig_story.pdf).
- Mọi bảng kèm khoảng tin cậy: [BANG_CUOI_2026-12-26.md](BANG_CUOI_2026-12-26.md).
