# OpenFirst và vai trò của token mở đầu trên DEV50

Ngày 24/12/2026 · CoverageQA, LLaDA-8B-Instruct và Dream-7B, BF16, A30, chat template, 8 mẫu mỗi câu. Đây là phân tích phát triển. Toàn bộ 30 câu dev_touched và 20 câu val_unseen đều đã được xem. Không ô test nào được đọc trong phân tích này.

**Kết luận cho bài.** Vị trí 0 là điểm can thiệp hữu ích khi giải mã câu trả lời ngắn theo OpenFirst. Một phần lựa chọn đáp án đã hình thành ở đây, và chất lượng các hướng mở đầu khác nhau đáng kể. Bằng chứng mạnh nhất là sinh lại với cùng token đầu và nhiễu mới. Cần kiểm tra thêm để khẳng định ô 0 đặc biệt hơn một ô nội dung khác hoặc quy nguyên nhân collapse của decoder gốc cho ô 0.

**Phạm vi trao đổi.** Claude trong đúng phiên Research phân tích các cặp trùng token, chỉ ra yêu cầu giữ STOP, hỗ trợ và mức can thiệp khi so các vị trí. Sau phản biện, Claude sửa phép đo trên các token lặp. Phiên chạm giới hạn trước khi có kết quả chạy lại. Phép fork, đối chứng bổ sung và diễn giải kết quả dưới đây do Codex thực hiện.

## Câu hỏi của bài

**Khi có nhiều đáp án đúng, làm sao để tám lần sinh tìm ra nhiều đáp án đúng khác nhau mà vẫn giữ xác suất trả lời đúng của từng lần?** Với câu trả lời ngắn, có thể điều khiển việc này bằng phân phối tại vị trí 0. Trong dLLM, mô hình có thể ghi nhiều ô phía sau trước khi điền ô 0. Cần tách hai quyết định là khi nào ghi ô 0 và chọn token nào để ghi.

“Token đầu” ở đây là ID ở vị trí đầu tiên của phần sinh, kể cả dấu câu, khoảng trắng và STOP. “Bước đầu” chỉ lần cập nhật đầu tiên của sampler. Hai khái niệm trùng nhau với OpenFirst trong log này. Với LFstart2, ô 0 được ghi ngay bước đầu ở 1/400 mẫu LLaDA và 0/400 mẫu Dream. Xem [phân tích thứ tự và STOP](OpenFirst%20-%20quyết%20định%20sau%20phản%20biện%20với%20Research.md).

### Bằng chứng về đánh đổi

Ở [thí nghiệm LLaDA chat trước đó](../headstrat/CHAT_RESULTS.md), tính lại hiệu EGI trừ từng mốc, ghép theo câu và seed 8181, 8282, 8383, 8484. Lấy trung bình bốn hiệu trong mỗi câu rồi bootstrap 50 câu. Đơn vị Acc và Recall là điểm phần trăm. Cột cuối là chênh lệch số nhóm đúng trong 8 mẫu.

| Mốc trừ khỏi EGI | ΔAcc [95%] | ΔRecall@8 [95%] | Δnhóm đúng |
|---|---:|---:|---:|
| LFstart2 | −5,75 [−9,56, −2,06] | +1,92 [0,45, 3,34] | +0,435 |
| TLC off32 | −4,56 [−8,94, −0,06] | +2,28 [1,22, 3,39] | +0,510 |
| Det của lượt chat | −1,69 [−7,13, 4,13] | +4,25 [3,03, 5,61] | +0,810 |

Có cơ sở nêu đánh đổi so với LFstart2 trên thiết lập này. Chưa đủ cơ sở viết EGI luôn giảm accuracy. Các seed ở đây khác OpenFirst. Không dùng bảng này tính ΔEH của OpenFirst. TLC off32 cũng không tự động thay cho TLC10 trong [ba tiêu chí của dự án](../../../docs/v3.4.3_sw_vcd_acl2027/13_BIENKIEU_LLADA_DEV_SEARCH_SYNTHESIS.md).

## Phương pháp sau phản biện

Giữ [OpenFirst](../pool/lfcode/openfirst.py) làm ứng viên duy nhất trong phạm vi cho phép thay luật lấy mẫu. Không thay tham số theo câu đã chấm. [Runner](../pool/lfcode/run_first.py) hoạt động như sau.

1. Từ prompt và canvas trống, lấy tối đa 16 token nội dung trong nucleus 0,95. Dùng hai lượt greedy trên 16 ô để hoàn thiện thử các lựa chọn. Nếu ít hơn nửa số bản thử đầu tiên kết thúc trước 12 token, giữ tối đa 8 lựa chọn, không chấm tính đúng của văn bản dang dở. Nếu có dưới hai lựa chọn, giữ sampler gốc.
2. Với câu trả lời ngắn, cho chính dLLM đánh giá từng bản thử bằng hai cách hỏi độc lập về hình thức và một cách hỏi theo danh sách đảo xuôi/ngược. Lấy trung bình ba log-odds Yes/No đã chặn ở ±6,9. Hai thứ tự danh sách được gộp thành một điểm. Các điểm này là tín hiệu xếp hạng, chưa được hiệu chuẩn thành xác suất đúng.
3. Gọi \(p_v\) là xác suất thô ở ô 0, \(s_v\) là điểm trên và \(r_v\propto p_v^{1/4}\) trên tập đã chọn. Đặt
\[
 q_v=\frac{r_v e^{2.5s_v}}{\sum_u r_u e^{2.5s_u}}.
\]
   Trên nhánh mở, đặt \(s_v=0\) và dùng nhiệt độ 4 trong bản đang xét. Phân phối tham chiếu thực tế trên canvas đã rút ngắn quyết định STOP. Chỉ khi ô 0 tiếp tục sinh mới dùng \(q\). Điều này bảo toàn xác suất STOP ở ô 0 so với cùng canvas, không bảo toàn độ dài toàn đầu ra.
4. Tính bảng một lần cho prompt. Tám bản sinh lấy mẫu độc lập, không dành riêng token cho từng bản hay trao đổi kết quả. Ghi ô 0 ở bước 1, bảo vệ thứ tự trái sang phải của 16 ô đầu tới khi kết thúc, ưu tiên chọn ô đi kèm ở phía sau khi lịch có nhiều hơn một ô. Các token sau dùng T=0,6, top-p=0,95. Kiểm tra đổi nhiễu của bảy bản khác giữ nguyên bản đầu ở 5/5 prompt mỗi model. Đây là kiểm tra hồi quy nhỏ.
5. Trừ số hàng dành cho bảng khỏi ngân sách decoder, làm tròn lên theo lô 8. Trên DEV50, LLaDA trung bình 251,32 hàng, 38,60 lần gọi, trung vị 6,32 giây mỗi câu. Dream 251,00 hàng, 39,74 lần gọi, 5,31 giây. Cả hai nằm dưới trần 256 hàng. Số lần gọi cao hơn 32. Không tuyên bố bằng NFE, FLOPs hay thời gian. OpenFirst thay cả luật token và lịch sinh nên vượt phạm vi khóa chỉ đổi thứ tự.

**Giới hạn toán học.** Với \(Z=\sum r_v e^{2.5s_v}\), mọi phân phối \(u\) trên cùng tập thỏa
\[
2.5\mathbb E_u s-D_{\mathrm{KL}}(u\Vert r)=\log Z-D_{\mathrm{KL}}(u\Vert q).
\]
Do đó \(q\) tối ưu đúng mục tiêu xếp hạng có phạt KL. Nếu \(h_v=P(\mathrm{hit}\mid v,x)\) và \(q_\beta\propto r\exp(\beta s)\), thì
\[
\frac{d}{d\beta} \mathbb E_{q_\beta} h=\mathrm{Cov}_{q_\beta}(h,s).
\]
Với STOP cố định, nhân thêm xác suất tiếp tục để có đạo hàm Acc. Tăng trọng số tự chấm chỉ có lợi cho Acc khi hiệp phương sai đúng dấu. Biểu thức này không bảo đảm Recall hay EH tăng.

Gọi \(a_g\) là xác suất cuối cùng vào nhóm đúng \(g\), \(H=\sum_g a_g\). Với tám mẫu độc lập, số nhóm đúng kỳ vọng là \(\sum_g[1-(1-a_g)^8]\). Khi so tại cùng \(m\) hit và \(H>0\), thay \(a_g\) bằng \(a_g/H\) và số mũ 8 bằng \(m\). Vì thế dồn thêm khối lượng vào một nhóm đã phổ biến có thể tăng Acc mà giảm EH. Đây là lý do cần đối chứng tắt tự chấm và đo cả ba chỉ số.

## Kết quả CoverageQA trên cùng seed 1

Acc là tỷ lệ mẫu đúng, Recall@8 là tỷ lệ nhóm chuẩn được tìm thấy, lấy trung bình theo câu. G là số nhóm đúng khác nhau trung bình mỗi câu. Đọc trực tiếp các ID, nhãn và thứ tự ghi đã lưu. OpenFirst ghi đúng ô 0 ở bước 1 trong 400/400 mẫu trên mỗi model. Tất cả 50 câu ở mỗi model đều vào nhánh trả lời ngắn.

| Phương pháp | LLaDA Acc | Recall@8 | G | Dream Acc | Recall@8 | G |
|---|---:|---:|---:|---:|---:|---:|
| Det trước top-p, log_det | 56,25 | 6,18 | 1,04 | 45,00 | 5,10 | 0,86 |
| DAEDAL | 59,25 | 6,20 | 1,14 | 65,75 | 7,70 | 1,42 |
| LFstart2 | 63,25 | 8,52 | 1,50 | 64,00 | 8,62 | 1,60 |
| lead, chỉ thứ tự | 62,00 | 9,03 | 1,54 | 63,00 | 9,33 | 1,74 |
| FTL | 69,25 | 12,21 | 2,28 | 73,00 | 10,99 | 2,12 |
| **OpenFirst** | **68,50** | **12,21** | **2,18** | **74,00** | **12,16** | **2,44** |

### Chênh lệch OpenFirst trừ đối chứng

Bootstrap ghép theo câu 5.000 lần, seed 42, khoảng percentile 95%, chưa hiệu chỉnh nhiều so sánh. EH là số nhóm đúng kỳ vọng khi rút không hoàn lại cùng số hit \(m=\min(h_A,h_B)\) ở từng câu. Với \(n\) hit của một nhánh và \(c_g\) hit nhóm \(g\), dùng \(\sum_g[1-\binom{n-c_g}m/\binom nm]\). Khi \(m<2\), hiệu bằng 0 và vẫn tính vào trung bình. Cột n đếm câu có \(m\ge2\).

| Model | Mốc | ΔAcc [95%] | ΔRecall [95%] | ΔEH [95%] | n |
|---|---|---:|---:|---:|---:|
| LLaDA | log_det | +12,25 [2,75, 22] | +6,03 [3,45, 9,41] | +0,799 [0,423, 1,222] | 28 |
| | DAEDAL | +9,25 [0,75, 19] | +6,01 [3,42, 9,36] | +0,779 [0,427, 1,160] | 32 |
| | LFstart2 | +5,25 [−1,75, 12,50] | +3,69 [1,14, 7,09] | +0,537 [0,207, 0,890] | 34 |
| | lead | +6,50 [0, 13,50] | +3,18 [0,14, 6,89] | +0,506 [0,152, 0,914] | 34 |
| | FTL | −0,75 [−6,50, 4,75] | +0,001 [−1,89, 2,10] | −0,039 [−0,282, 0,203] | 38 |
| Dream | log_det | +29,00 [18,50, 40] | +7,07 [4,51, 9,66] | +0,620 [0,378, 0,888] | 29 |
| | DAEDAL | +8,25 [−2,25, 19,50] | +4,46 [3,06, 6,01] | +0,636 [0,381, 0,922] | 33 |
| | LFstart2 | +10,00 [0,75, 20,50] | +3,55 [2,18, 4,98] | +0,546 [0,285, 0,827] | 35 |
| | lead | +11,00 [2,25, 21] | +2,83 [0,93, 4,68] | +0,457 [0,176, 0,754] | 37 |
| | FTL | +1,00 [−3,75, 6,25] | +1,17 [0,02, 2,39] | +0,316 [0,083, 0,553] | 41 |

**Điểm phải giữ trong bài.** Trên LLaDA, chưa tách được OpenFirst khỏi FTL. Trên Dream, Recall và EH khá hơn FTL, nhưng Acc chưa tách được. So với lead, EH tăng ở cả hai model. So sánh này còn thay ngân sách decoder, tập ứng viên và cách chấm nên chưa phân bổ được công cho từng thành phần.

**A3 phụ thuộc tập và bản Det.** Ở DEV50 so với log_det, hai cận dưới Acc dương. Nếu chỉ lấy đúng 30 câu dev_touched theo quy tắc sàng lọc cũ, LLaDA có ΔAcc +6,67 [−5,00, 18,33], ΔRecall +4,46. Cận −5,00 thấp hơn ngưỡng −3. Dream có ΔAcc +27,92 [14,17, 42,50], ΔRecall +6,08. log_det xếp hạng trước top-p, còn mốc det_post của partner xếp hạng sau top-p. Không đánh dấu vượt A3 chính thức, vượt EGI về EH hay vượt TLC10 khi thiếu đúng đối chứng và seed theo khóa.

## Token đầu có vai trò gì?

### Những gì có thể giải thích bằng từ vựng

Với từng cặp mẫu trong cùng câu, xét hai mẫu đều đúng và so nhóm. Lấy trung bình trên các câu có cả cặp trùng lẫn cặp khác token đầu.

| Quan sát OpenFirst | LLaDA | Dream |
|---|---:|---:|
| Số câu đủ hai loại cặp đúng | 35 | 39 |
| Khác nhóm khi trùng token đầu | 0,0% | 3,1% |
| Khác nhóm khi khác token đầu | 72,9% | 78,1% |
| Chênh lệch theo câu, điểm % | +72,9 [58,0, 85,5] | +75,0 [62,4, 86,1] |
| Hai mẫu đều đúng và khác nhóm, trên mọi cặp của cả 50 câu | 27,6% | 35,8% |
| Câu có cùng token mở đầu nhưng một mẫu đúng, một mẫu sai | 4/50 | 1/50 |
| Câu có cùng token mở đầu nhưng hai nhóm đúng khác nhau | 0/50 | 3/50 |

Chẳng hạn, trên Dream, Copper và Cobalt mở đầu cùng ID 34 và đều đúng ở covqa_015. Cũng trên Dream, United Kingdom và United States cùng ID 22372 ở covqa_058 nhưng chỉ United States được chấm đúng. Trên LLaDA, covqa_113 có Box zither và Box zithers với cùng token 6801 và nhãn khác nhau. Nhãn phản ánh cả quy tắc khớp chuỗi của benchmark.

Tách riêng tất cả cặp nhóm chuẩn khác nhau trong từng câu. Token hóa nguyên dạng từng tên và bí danh, không thêm khoảng trắng. Tỷ lệ cặp có hai tập token đầu rời nhau, trung bình đều theo câu, đạt **98,47% trên LLaDA và 98,00% trên Dream**. Thậm chí chỉ giải mã token đầu rồi chấm đã ra đúng nhóm cuối ở 118/274 và 101/296 mẫu đúng. Do đó quan sát khác token đầu đi cùng khác nhóm có thể đến từ tên riêng và cấu trúc đáp án. Tỷ lệ 98% không đo phần phương sai do token đầu gây ra.

Kiểm tra độ nhạy bằng cách yêu cầu toàn bộ câu trả lời sau làm sạch và chuẩn hóa khớp đúng một bí danh. OpenFirst còn 64,50% Acc, 11,97% Recall trên LLaDA và 71,75%, 12,16% trên Dream. ΔAcc so với lead lần lượt +7,50 [1,00, 14,25] và +11,50 [2,75, 21,01]. ΔRecall lần lượt +3,32 [0,28, 7,03] và +3,22 [1,35, 5,00]. Đây là kiểm tra bổ sung, giữ nguyên cách chấm chính của dự án.

### Tự chấm có nhận ra hướng mở đầu hứa hẹn?

Xét các cặp một hit và một miss có hai token nội dung khác nhau trong cùng prompt. Với mỗi cặp, cho 1 điểm nếu xếp token dẫn đến hit cao hơn, 0,5 điểm khi hòa. Tính trung bình trong câu rồi trung bình giữa các câu có cặp. Dùng các giá trị lưu trong log, có làm tròn.

| Điểm xếp hạng | LLaDA, 22 câu | Dream, 21 câu |
|---|---:|---:|
| Xác suất thô của token | 52,13% | 55,95% |
| Điểm tự chấm | 73,54% | 71,60% |
| Trọng số sau khi kết hợp | 71,37% | 71,00% |
| Tự chấm trừ xác suất thô, điểm % | +21,41 [1,49, 41,88] | +15,65 [3,87, 27,60] |

Tín hiệu đủ mạnh để ưu tiên đối chứng beta0. Các cặp này đã qua lấy mẫu bằng chính OpenFirst, nhiều ứng viên không bao giờ được rút và không phải câu nào cũng có cặp hợp lệ. Không gọi con số 73,54% là accuracy của bộ kiểm chứng, hoặc là mức tăng accuracy khi bật nó.

Cả ba nhánh beta0, nocheck và opendet mới có ba câu kiểm tra mỗi model. Với beta0, ba câu có cùng chi phí, loại câu, ứng viên, xác suất và điểm tự chấm như OpenFirst, chỉ bỏ trọng số tự chấm. Mỗi model đổi token đầu 18/24 mẫu. Trên LLaDA, covqa_049 có 8/8 mẫu đúng ở cả hai nhánh nhưng giảm từ 5 xuống 2 nhóm khi bật tự chấm. Đây là ví dụ trực tiếp cho nguy cơ co cụm trở lại. Không dùng ba câu để chọn hệ số.

### Đối chứng trên văn bản mở

InfChat LLaDA, 30 prompt DEV, seed 101, so open_b4 với open_b1. Tên openfirst cũ trên tập này là bản nhiệt độ 1 được đồng bộ sang open_b1. Chỉ đếm một lần. Có 20 prompt đi nhánh mở, 7 nhánh trả lời ngắn, 3 nhánh không cần chọn. Kiểm tra cùng backend, tập ứng viên, xác suất đầu vào, điểm tự chấm, độ dài, chi phí và seed. Hai nhánh ngoài điều kiện can thiệp cho 80/80 chuỗi ID giữ nguyên.

Trong 160 cặp ở nhánh mở, khi đổi T từ 1 lên 4 chỉ ở ô 0, có 113 cặp đổi token đầu. Cả 113 đều khác nhau ở phần văn bản sau khi bỏ 8 token đầu và cắt ở STOP. Với 47 cặp còn lại, toàn bộ hậu tố giữ nguyên. Số token mở đầu khác nhau tăng trung bình 0,95 [0,45, 1,50] trên 8 mẫu, số hậu tố khác nhau sau khi bỏ ô 0 tăng 0,30 [0,00, 0,80]. Đây là bằng chứng can thiệp lan tới các ô sau. Đổi chuỗi không hàm ý đổi ý nghĩa hay chất lượng tốt hơn. Chưa dùng hai nhánh FTL cũ của Dream làm kết quả OpenFirst trên InfChat.

## Cố định token đầu rồi sinh lại trên A30

**Điểm phản biện với Claude Research.** Ước lượng từ các cặp trùng token tự nhiên rẻ và hữu ích để mô tả. Nếu token \(v\) có xác suất \(\pi_v\), xác suất một mẫu mang token này và có ít nhất một bạn cùng token trong bảy mẫu còn lại là \(\pi_v[1-(1-\pi_v)^7]\). Cách bỏ mẫu không có bạn làm mờ các token hiếm. OpenFirst có 24,50% và 25,25% mẫu bị loại theo cách đó. Chỉ xét mẫu đúng còn thay đổi điều kiện chọn. Claude đã điều chỉnh [share_first.py](../pool/lfcode/share_first.py) để cân theo câu, báo độ phủ và dùng mức bất đồng tối đa 1 làm tình huống xấu nhất cho biến nhị phân. Gán mức trung bình của cặp độc lập cho mẫu không có bạn chỉ là giả định. Cận cho phần thiếu quan sát không tự xử lý sai số lấy mẫu.

**Phép đo bổ sung của Codex.** Dùng [runner riêng](../pool/lfcode/openfirst_fork_dev.py). A là 8 mẫu gốc seed 1 của mỗi câu. B giữ chính xác 8 ID vị trí 0 tương ứng, kể cả STOP, giữ nguyên prompt, độ dài canvas và thứ tự ưu tiên. Tất cả nhiễu khác được rút lại với seed 303, kể cả ô thứ hai ở bước đầu nếu có. Ba câu đầu dùng thêm lần chạy lại seed 1 để kiểm tra trùng tuyệt đối ID, thứ tự ghi, văn bản và nhóm. Mã dừng nếu sai. Không dùng nhãn hay hậu tố A để sinh B. Không ghép thành 16 mẫu, không tính B là seed độc lập của phương pháp chính.

Trong một câu, đặt \(V\) là token ở vị trí 0, \(Y\) là chỉ báo hit và \(G\) là vector one-hot của nhóm đúng, bằng vector 0 cho miss. Gọi \(D\) là trung bình trên 8 cặp \((A_i,B_i)\) và \(I\) là trung bình trên 56 cặp \((A_i,B_j),i\ne j\). Cặp ngoài đường chéo vẫn có thể tình cờ trùng token. Khi các bản nháp độc lập và hai phần còn lại độc lập có điều kiện theo \(V\),

\[
\begin{aligned}
\mathbb E(D-I)[Y_A Y_B]&=\operatorname{Var}_V P(Y=1\mid V,x),\\
\mathbb E(D-I)[G_A^\top G_B]&=\sum_g\operatorname{Var}_V P(G=g\mid V,x),\\
\mathbb E(I-D)[\text{hai hit khác nhóm}]&=\sum_g\operatorname{Var}_V P(G=g\mid V,x)-\operatorname{Var}_V P(Y=1\mid V,x).
\end{aligned}
\]

Dòng đầu bằng một nửa chênh lệch xác suất bất đồng đúng/sai giữa cặp độc lập và cặp chia sẻ token. Dòng cuối có thể âm. Đây là hiệu của thay đổi phụ thuộc giữa hai bản sinh, giữ nguyên phân phối biên của mỗi bản theo kỳ vọng. Nâng Acc biên đòi hỏi thay đổi luật chọn token hoặc quá trình hoàn thành. Phép thử không so vị trí 0 với vị trí 1, không chứng minh nguyên nhân collapse của Det, không phải phép kiểm định chính thức trên dữ liệu mới.

[Phân tích bổ sung](../../../scripts/audit_openfirst_fork.py) giới hạn vào token không phải STOP và chưa đủ khớp bất cứ nhóm nào khi chấm riêng token đó. Giữ các câu có từ hai mẫu như vậy để lập được cặp độc lập. Điều kiện dựa trên token trước khi nhìn nhãn cuối của A hay B. Kiểm tra thêm phần chuỗi ID sau token đầu, cắt ở STOP. Đơn vị bootstrap vẫn là câu, không dùng 64 cặp làm 64 quan sát độc lập.

### Kết quả thực nghiệm giữ token đầu

Đã hoàn tất 50/50 câu cho mỗi model, tổng cộng 800 hậu tố mới. Cả hai model tái tạo chính xác 24/24 mẫu kiểm tra khi dùng lại seed cũ. Ở bước 1 LLaDA ghi 2 ô trên 400/400 mẫu, Dream chỉ ghi ô 0 trên 400/400 mẫu. Các phép so sánh đều giữ lịch gốc riêng của từng model.

| Chỉ số trên 50 câu, Δ = độc lập trừ chung token | LLaDA | Dream |
|---|---:|---:|
| Chung token đầu, hai hit khác nhóm | 0,00% | 2,00% |
| Token đầu độc lập, hai hit khác nhóm | 27,68% | 36,04% |
| Δ hai hit khác nhóm, điểm % | 27,68 [19,04, 36,82] | 34,04 [25,50, 42,43] |
| Bất đồng đúng/sai, chung token → độc lập | 3,50% → 18,07% | 2,50% → 15,14% |
| Khác chuỗi sau khi bỏ token 0, chung token → độc lập | 15,50% → 54,36% | 9,00% → 58,64% |
| Δ khác hậu tố, điểm % | 38,86 [30,68, 47,36] | 49,64 [43,11, 55,86] |
| Tỷ phần phương sai đúng/sai gắn với token 0, % | 80,63 [63,95, 93,28] | 83,49 [72,18, 92,97] |
| Acc của A → B | 68,50% → 69,00% | 74,00% → 74,00% |
| Token đầu chưa đủ khớp và có cặp, số câu và mẫu | 40 câu, 279 mẫu | 45 câu, 292 mẫu |
| Δ hai hit khác nhóm trên phần chưa đủ khớp, điểm % | 24,16 [13,84, 35,77] | 26,43 [17,25, 35,97] |
| Tỷ phần phương sai đúng/sai trên phần chưa đủ khớp, % | 76,24 [56,96, 90,87] | 78,89 [62,88, 91,88] |


Tỷ phần phương sai là \(1-D_{\ne}/I_{\ne}\), với \(D_{\ne},I_{\ne}\) là xác suất hai nhãn đúng/sai khác nhau, trung bình theo câu, cho hai kiểu ghép. Theo công thức phương sai toàn phần, tỷ số này ước lượng \(\mathbb E_x\operatorname{Var}_{V\mid x}[\mathbb E(Y\mid V,x)]/\mathbb E_x\operatorname{Var}(Y\mid x)\). Đây không phải tỷ lệ đáp án chắc chắn được định đoạt bởi token đầu hay độ tăng Acc. Các trường hợp cán cân nhãn ít biến động có trọng số nhỏ trong tỷ số. Tính lại cả tỷ số trong từng lần bootstrap.

Chênh lệch giữa A và B về độ đúng biên chỉ là kiểm tra hợp lý. Cùng 8 token đầu nghĩa là hai tập đầu ra phụ thuộc nhau. So sánh chính là hiệu đường chéo với ngoài đường chéo trong mỗi câu, giữ cả mẫu sai. Không coi con số 0 quan sát được trên LLaDA là xác suất tổng thể bằng 0.

**Diễn giải.** Với LLaDA, 14/400 cặp cùng token đổi nhãn đúng/sai khi sinh lại. Dream có 10/400 cặp đổi nhãn và 8/400 cặp cùng đúng nhưng khác nhóm. Tác động vẫn hiện rõ khi loại token đã tự khớp đáp án, và ngay cả phần chuỗi sau vị trí 0 cũng đổi nhiều hơn khi mở lại lựa chọn ở đầu. Tên riêng vẫn có thể quyết định cách viết các token tiếp theo. Thí nghiệm ủng hộ việc chọn hướng mở đầu có kiểm soát trong câu trả lời ngắn, chưa đủ để suy ra cơ chế tương tự cho mọi nhiệm vụ.

### Tại sao cần kiểm tra tự chấm có làm co cụm?

Dream lưu toàn bộ bản hoàn thành thử cho mỗi lựa chọn trên 50 câu. LLaDA không lưu trường said nên không nội suy. Dùng gold **chỉ để chấm sau khi sinh**. Giả định mỗi token luôn hoàn thành thành đúng bản thử greedy đã lưu, tạm điều kiện hóa vào tiếp tục sinh và chuẩn hóa các trọng số đã làm tròn. Cộng trọng số của các bí danh thuộc cùng nhóm. Đây là tính chất của bảng ứng viên, không thay thế kết quả decoder.

| Phân phối trên cùng tập ứng viên Dream | Khối lượng đặt lên bản thử đúng | Kỳ vọng số nhóm đúng nếu rút 8 lần | Xác suất hai lần cùng đúng và khác nhóm |
|---|---:|---:|---:|
| Xác suất thô chuẩn hóa | 57,37% | 2,090 | 23,00% |
| Làm phẳng, beta0 | 46,52% | 2,574 | 22,09% |
| Làm phẳng và tự chấm, OpenFirst | 75,77% | 2,343 | 35,64% |

Tự chấm trừ beta0 trên bản thử cho +29,25 điểm khối lượng đúng [22,64, 36,07] nhưng −0,231 nhóm [−0,452, −0,016]. Xác suất cặp cùng đúng khác nhóm lại tăng 13,55 điểm. **Chỉ số cặp và độ phủ tám mẫu có thể đi ngược chiều.** Một vài nhóm tốt chiếm nhiều xác suất giúp cặp vượt qua hai lần chấm đúng nhưng làm mất cơ hội lấy thêm nhóm ở lượt thứ ba tới thứ tám. Cần đo riêng đường tích lũy nhóm ở K=2, 4, 8 khi có beta0 thật. Giữ nguyên bản hiện tại cho đối chứng.

## Thí nghiệm còn thiếu theo thứ tự ưu tiên

**Giữ nguyên OpenFirst cho lần đối chiếu tiếp theo.** Đã chuẩn bị [runner một seed, chỉ DEV](../pool/lfcode/openfirst_controls_dev.py) cho bốn phép thử đầu bên dưới. Đã kiểm tra hàm so step 1 trên sáu cặp beta0 có sẵn và kiểm tra logic thứ tự bằng tensor giả. Chưa chạy GPU các kế hoạch bổ sung này. Mỗi kế hoạch giữ nguyên những ô sẵn có. Không dùng bất kỳ nhánh nào để chọn đầu ra trong lúc sinh.

| Ưu tiên | Câu hỏi và đối chứng | Cách đọc kết quả |
|---|---|---|
| 1 | **check** hoàn tất beta0, giữ trọn bảng, mức làm phẳng, gate, canvas, số bước, luật STOP và thứ tự. Chỉ thay hệ số 2,5 thành 0. | Nếu Acc tăng nhưng EH giảm, tự chấm đang đánh đổi tính đa dạng lấy xác suất đúng. Báo đường tích lũy nhóm đúng ở K=2, 4, 8. |
| 2 | **law** so beta0 với prior16. Cả hai tự chấm với trọng số 0 và cùng tập token. prior16 dùng T=1 thay vì 4. | Tách lợi ích và chi phí của làm phẳng ở ô 0. nocheck còn đổi số hàng và canvas nên không thay cho phép này. |
| 3 | **order** so OpenFirst với release1. Giữ tất cả ID và vị trí ở bước 1, sau đó release1 trở lại LFstart2. | Nếu release1 giảm Acc rõ thì giữ nhịp giải mã sau ô 0 là thành phần quan trọng. opendet còn đổi cả cách xếp hạng sau top-p. |
| 4 | **refs** chạy EGI và det_post cùng 50 câu, seed 1. Xác nhận thêm đúng cấu hình TLC10, mốc partner và các baseline khóa trước khi kết luận. | Tách kiểm tra cơ chế khỏi tiêu chí thi đấu. Báo ΔEH với EGI, ΔAcc và ΔRecall với đúng Det, ΔRecall với TLC10, cùng chi phí từng cách. |
| 5 | **Đặc thù vị trí** so can thiệp tại ô 0 với ô 1 hoặc đầu từ nội dung kế tiếp trên cùng lịch. Dùng một họ làm phẳng chung, không tự chấm. | Giữ khối lượng STOP và hỗ trợ nội dung của từng vị trí. Khớp mức KL đạt được hoặc so toàn đường Acc–EH. Nếu ô sau làm tốt ngang, thu hẹp nhận định về tính đặc biệt của ô 0. |

Ở phép 5, chọn \(r_j\) là luật nội dung tham chiếu đã chuẩn hóa ở trạng thái ngay trước khi ghi vị trí \(j\). Nghiệm \(q_j(a)\propto r_j^a\), \(0\le a\le1\), thỏa \(\partial_a D_{KL}(q_j(a)\Vert r_j)=(a-1)\operatorname{Var}_{q_j(a)}(\log r_j)\le0\). Dùng chia đôi để khớp liều trên phần hỗ trợ dương. Với STOP cố định, KL toàn ô bằng KL nội dung nhân xác suất tiếp tục. Nếu chỉ có một token khả dĩ hay ô đã nằm sau STOP, báo tỷ lệ không thể can thiệp và hiệu trung bình trên toàn bộ câu. Không tự loại các vị trí thất bại. So T giống nhau có thể gây nhiễu vì ô 1 dễ rơi giữa một từ hoặc gần như đã chắc chắn sau ô 0.

**Giới hạn của câu chuyện.** Thí nghiệm hiện tại cho biết điều gì xảy ra khi ô 0 được ghi sớm. Muốn giải thích vì sao Det co cụm, cần thêm đối chứng giữ nguyên luật token và chỉ đổi thời điểm ghi ô 0 trên một trạng thái chung, đối chiếu ô khác được đưa lên sớm theo cùng quy tắc. Tách trường hợp đã có STOP phía sau. Đối với InfChat cần đo đa dạng ngữ nghĩa trong đầu ra hợp lệ, SVP, Rep4 và tuân thủ câu ngắn. Không ngoại suy từ đáp án thực thể sang văn bản mở.

**Quyết định về seed.** Seed 303 chỉ sinh lại hậu tố của seed 1. Chưa có ba seed độc lập. Chỉ mở rộng sau khi kiểm tra tiêu chí đã định trên đúng đối chứng, giữ nguyên cách tính trên từng model. Các khoảng tin cậy trong báo cáo đo biến thiên giữa câu ở lần chạy này, chưa bao gồm độ nhạy theo seed và quá trình tìm nhiều biến thể.

## Tệp để kiểm tra lại

- [Bảng kết quả và từng hiệu theo câu](../../../results/research_exchange_20261224/openfirst_story.json) do [script kiểm tra DEV](../../../scripts/audit_openfirst_story.py) và [hàm EH](../../../scripts/audit_first_dev50.py) tạo.
- [Đối chứng tên thực thể và bảng ứng viên](../../../results/research_exchange_20261224/lexical.json) do [script phân tích từ vựng](../../../scripts/audit_openfirst_lexical.py) tạo. Chỉ dùng tokenizer cục bộ trên máy chủ.
- [Dữ liệu DEV](../../../results/research_exchange_20261224/dev_sources.tgz) và [đối chứng](../../../results/research_exchange_20261224/dev_refs.tgz) là bản lưu từ máy chủ. [Kiểm thử phép fork](../../../tests/test_openfirst_fork_dev.py) kiểm tra cả trường hợp mọi mẫu sai, hai nhóm đúng, ước lượng hữu hạn âm và chỉ đổi ô 0 ở bước 1.
- [Kết quả LLaDA](../../../results/research_exchange_20261224/fork_llada.json) và [các lượt sinh lại](../../../results/research_exchange_20261224/llada_fork_raw.tgz).
- [Kết quả Dream](../../../results/research_exchange_20261224/fork_dream.json) và [các lượt sinh lại](../../../results/research_exchange_20261224/dream_fork_raw.tgz).

Lệnh chấm trên máy chủ từ thư mục chứa dữ liệu, mã nguồn, tokenizer và cấu hình. Không chạy suy luận GPU khi chấm.

~~~bash
export PYTHONPATH=.
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
~/bk_env/bin/python scripts/audit_openfirst_story.py
~/bk_env/bin/python scripts/audit_openfirst_lexical.py
~/bk_env/bin/python scripts/audit_openfirst_fork.py llada
~/bk_env/bin/python scripts/audit_openfirst_fork.py dream
~~~

