# Tối ưu phân phối thời điểm mở vị trí đầu câu của SpreadFlatDrift

## Câu hỏi và tiêu chí

Ta có thể giảm lặp trong những lượt đúng bằng cách ưu tiên các thời điểm có dự báo từ vựng khác nhau, trong khi vẫn giữ độ chính xác? [SpreadFlatDrift](adaptive_stopping.md) có ΔEH so với EGI bằng −0,091 nhóm, cận dưới ΔAcc so với Det bằng −4,44 điểm và ΔRecall so với TLC10 bằng +0,337 điểm trên ba seed. Độ đa dạng giữa thời điểm chỉ hữu ích nếu các thời điểm dẫn đến những kết quả khác nhau.

LLaDA-8B-Instruct BF16, 30 câu CoverageQA DEV, 8 lượt độc lập, 64 vị trí, 32 lần gọi mô hình cho mỗi lượt. Giữ luật token softmax ở nhiệt độ 0,6, nucleus 0,95. Đối chiếu theo từng câu và cùng nhiễu token. Không đọc token vừa rút trước khi chọn vị trí, không xem đáp án hoặc đầu ra của lượt khác khi chạy luật. Mỗi lượt chỉ được thay vị trí thứ hai của Det bằng vị trí 0 một lần. Giữ nguyên vị trí thứ nhất. Mọi thời điểm t trong báo cáo đánh số từ 0.

Khóa cấu hình trên 404 trước khi sinh trên 505 và 606. A3 cần cận dưới 2,5% bootstrap ghép cặp của ΔAcc so với Det ≥ −3 điểm và recall hơn Det. Hai điều kiện tiếp theo là ΔEH dương so với EGI và ΔRecall dương so với TLC10. Với từng cặp, EH đo chênh lệch kỳ vọng số nhóm đúng khi lấy không hoàn lại cùng số lượt đúng. Trung bình các seed trong mỗi câu trước khi bootstrap 5.000 lần trên 30 câu. Các câu và seed đều từng được dùng ở nghiên cứu trước. Không diễn giải kết quả như kiểm định độc lập trên test.

## Từ phân tán thời gian đến giảm va chạm từ vựng

Gọi π_t là phân phối thời điểm thực sự can thiệp, gồm cả không can thiệp. Xác suất hai lượt độc lập cùng thời điểm là Σπ_t². Cùng một câu, gọi p_t là phân phối nhóm đúng có điều kiện theo thời điểm, tổng khối lượng có thể nhỏ hơn 1. Xác suất hai lượt vừa đúng vừa thuộc cùng nhóm là

$$
\Big\|\sum_t \pi_t p_t\Big\|_2^2=\sum_{s,t}\pi_s\pi_t\langle p_s,p_t\rangle .
$$

Giảm Σπ_t² chưa đủ vì tích chéo giữa hai thời điểm có thể rất lớn. Nếu p_t giống nhau ở mọi t, phân tán thời điểm không thay đổi xác suất trùng nhóm. Ngoài ra, với h là xác suất đúng của một lượt, xác suất trùng nhóm có điều kiện cả hai đúng bằng biểu thức trên chia h² khi h>0. Giảm số hit có thể làm xác suất trùng vô điều kiện nhỏ đi mà không cải thiện độ đa dạng trong các hit. Đây là lý do đánh giá riêng A3 và equal-hit.

Với K lượt độc lập, số nhóm đúng kỳ vọng là Σ_g [1−(1−p_g)^K], p = Σπ_t p_t. Bất đẳng thức Bonferroni bậc hai cho cận dưới K h − K(K−1)‖p‖²/2. Có thể chứng minh trực tiếp bằng 1[n≥1] ≥ n−n(n−1)/2 cho mọi số nguyên n≥0, lấy kỳ vọng trên số lần trúng mỗi nhóm. Cận này có thể âm hoặc lỏng. Cải thiện cận không suy ra cải thiện độ phủ thật.

## Quy tắc trực tuyến

Không quan sát được p_t trong lúc giải mã. Ta thay bằng P_t, phân phối token của vị trí 0 sau nucleus, giữ 32 token lexical dẫn đầu theo đúng ID và gộp phần còn lại vào một ô khác. P₀ là dự báo đầu tiên dùng làm mốc cho phần xác suất chưa phân bổ. Không giả định P₀ là phân phối đầu ra cuối của Det. Lập luận sau đúng cho đại lượng thay thế này.

Chỉ xét lúc vị trí 0 chưa mở, không thuộc hai vị trí Det sắp mở và tất cả vị trí đã mở đều là token kết thúc. M_t là tổng min giữa xác suất hiện tại và bước trước trên các token lexical hạng 2 đến 32 hiện tại. D_t là TV giữa hai dự báo đầy đủ sau nucleus. Đồng hồ A tăng một lượng 1−(1−M_t)⁸ ở mỗi bước hợp lệ từ t=1. Gọi x_t⁰ là khối lượng đề xuất theo SpreadFlatDrift, bằng trọng số mức vừa vượt nhân B min(1,M_t/c), bị bỏ nếu mức chấp nhận này nhân D_t vượt ε. Có thể thay trọng số điểm bằng hiệu CDF liên tục F(A_t)−F(A_{t−1}).

Gọi C là khối lượng đã cấp trước t, Q = P₀ + Σ_{s<t} x_s(P_s−P₀), δ = P_t−P₀. Khi η và x_t⁰ dương, chọn x để cực tiểu hóa

$$
J_t(x)=\tfrac12\|Q+x\delta\|^2+\lambda D_t x+
\frac{(x-x_t^0)^2}{2\eta x_t^0},
\qquad
0\le x\le U_t=\min\{B-C,(1-C)\epsilon/D_t\}.
$$

Với D_t=0, bỏ cận thứ hai. Đạo hàm bậc hai là ‖δ‖²+1/(ηx_t⁰)>0. Nghiệm duy nhất là

$$
x_t=\operatorname{clip}_{[0,U_t]}\left(
\frac{x_t^0-\eta x_t^0(\langle Q,\delta\rangle+\lambda D_t)}
{1+\eta x_t^0\|\delta\|^2}\right).
$$

Với x_t⁰=0 không cấp khối lượng, với η=0 dùng đề xuất trong miền hợp lệ. Khi η=0 và giữ nguyên mọi tham số của SpreadFlatDrift, ta thu lại đúng luật cũ. Nếu ⟨Q,δ⟩ âm đủ lớn, chuyển thêm khối lượng từ dự báo ban đầu sang dự báo mới giúp giảm xác suất va chạm theo mô hình thay thế. Giá trị λD_t phạt thay đổi mạnh. Thành phần bình phương kéo nghiệm về phân phối ban đầu. Nghiệm tối ưu cho từng cập nhật cục bộ. Không sử dụng dự báo tương lai và không tuyên bố tối ưu toàn cục.

Với xác suất điều kiện z_t = x_t/(1−C), quyết định can thiệp nếu chưa từng làm. Cập nhật C thành C+x_t. Trên đường chưa can thiệp, sau khi cố định nhiễu token độc lập với nhiễu vị trí, tích các xác suất sống sót triệt tiêu thành 1−Σx_t. Do đó xác suất dừng ở t đúng bằng x_t, xác suất từng can thiệp không vượt B, z_t D_t ≤ ε, và Q luôn là tổ hợp lồi của các dự báo đã quan sát. Đây là bảo đảm về luật dừng và độ trôi cục bộ, không bảo đảm accuracy hoặc equal-hit.

## Tách quyết định có can thiệp khỏi thời điểm can thiệp

Cập nhật bậc hai vừa thay thời điểm vừa thay tổng xác suất can thiệp. Để tách hai tác động, tại lần đầu vượt mức bằng chứng, cố định ngân sách L = B min(1,M_t/c). Trước mức j, đặt R = L−C và a = w_j/Σ_{h≥j} w_h. Trọng số w đều dương. Nếu tới mức cuối, a = 1 và ta cấp hết phần còn lại. Nếu đường Det mất điều kiện trước đó, phần dư thuộc xác suất không can thiệp. Do đó hai luật có cùng L và luôn chạm mức cuối có cùng xác suất can thiệp, dù phân phối thời điểm có thể khác nhau. Khi bị kiểm duyệt sớm, kết luận này không còn đúng. Vòng 16 dùng hàm bậc hai ở trên với x⁰ = Ra, mẫu số của số hạng phạt là 2ηRa(1−a) và miền [0,R]. Ở biên a = 1, đặt x = R. Trong các vòng 16–18, ε = 1 nên cận TV không còn ràng buộc thực chất.

### Cập nhật theo KL

Đặt ℓ_t là một chỉ báo rủi ro tính từ logits trước khi lấy mẫu. Bản KL95 dùng ℓ_t = 1−max_v p_t(v) ở vị trí 0 trước nucleus, d_t = ℓ_t−trung bình ℓ trên các bước hợp lệ **trước** t. Nếu chưa có lịch sử, đặt d_t = 0. Dấu âm nghĩa là hiện tại tự tin hơn lịch sử, chưa có nghĩa là đáp án chắc chắn đúng. Vòng 17 còn kiểm tra TV, −M và ‖P_t‖². Vòng 18 chia chênh lệch cho độ lệch chuẩn hoặc khoảng biến thiên của lịch sử, đặt d_t = 0 nếu mẫu số ≤ 10⁻⁷. Giới hạn βd_t trong [−40,40] để tránh tràn số. Tại mỗi lần vượt mức, tối ưu phần u của R sẽ dùng ngay.

$$
\min_{0\le u\le1}\;u d_t + \beta^{-1}
\left[u\log\frac{u}{a}+(1-u)\log\frac{1-u}{1-a}\right].
$$

Với β > 0 và 0 < a < 1, đạo hàm là d_t + [logit(u)−logit(a)]/β, đạo hàm bậc hai bằng 1/[βu(1−u)] > 0. Do đó

$$
u^*=\sigma(\operatorname{logit}(a)-\beta d_t),\qquad
x_t=R u^*,\qquad z_t=x_t/(1-C).
$$

Với a = 1, phân kỳ KL hữu hạn duy nhất tại u = 1. Với β → 0, u → a, khôi phục phân bổ theo trọng số. Nếu không mất điều kiện, quy nạp theo các mức cho x_j = L w_j/Σw khi d = 0. Trong mọi trường hợp R không âm và tổng xác suất cấp không vượt L. Quy tắc chỉ quyết định khi nào đổi vị trí, không chọn giữa hai bộ giải mã. Chi phí d_t là chi phí tương đối với quá khứ, không phải ước lượng đã được chứng minh của lợi ích chờ trong tương lai. Đây là nghiệm tối ưu cho bài toán cục bộ đã nêu.

### Kiểm chứng và cách sàng lọc

Trên A100, sinh bổ sung 690 khối × 8 lượt cho 23 thời điểm từ 8 tới 30 trên seed 404. Ghép với nhánh Det và các thời điểm 0–7 đã lưu. Khi thời điểm không hợp lệ thì giữ Det. Với tối đa một lần đổi, trước khi đổi toàn bộ trạng thái giống Det. Sau khi đổi không còn quyết định nào để tối ưu. Vì vậy, khi cố định nhiễu token và dùng nhiễu vị trí độc lập, có thể tính chính xác kỳ vọng theo luật thời điểm bằng cách lấy tổng trên các nhánh. Đã đối chiếu 2.400 hành động cũ và toàn bộ 240 lượt SpreadFlatDrift về token, thứ tự, văn bản và nhóm. [Kiểm tra số](clock_checks.json) trên 2.640 lượt so sánh cách tính trực tuyến và phát lại, 644 trường hợp KL đối chiếu với lưới dày. Sai số lớn nhất dưới 10⁻¹³. Trong 1.040 trường hợp có dự trữ tới được mức cuối, tổng khối lượng bằng L với sai số dưới 10⁻¹⁴.

Để tính EH chính xác khi giữ nhiễu token, ký hiệu p_ig là xác suất lượt i trúng nhóm g sau khi lấy tổng theo thời điểm, h_i = Σ_g p_ig. Gọi H là số hit và N_g là số hit thuộc g. Đa thức sinh của H và số cách chọn m hit không thuộc g là

$$
G_g(y,z)=\prod_i [(1-h_i)+y h_i+yz(h_i-p_{ig})].
$$

Hệ số [yᵏzᵐ] là E[1{H=k} C(k−N_g,m)]. Cho m = min(k,H_EGI). Chia hệ số này cho C(k,m) được xác suất đồng thời có k hit và bỏ sót g trong mẫu m hit. Cộng xác suất xuất hiện từng nhóm rồi trừ số nhóm kỳ vọng của EGI tại cùng m. Khi m=0, cả hai bằng 0. Phép tính này tích phân đúng theo nhiễu vị trí, vẫn điều kiện trên tám chuỗi nhiễu token và kết quả EGI đã lưu cho mỗi câu.

| Vòng | Biến thay đổi | Cấu hình | Đạt ba tiêu chí 404 | Đạt thêm bộ lọc | Bỏ bất kỳ một câu vẫn dương |
|---|---|---:|---:|---:|---:|
| 11 | Tỉ lệ nguyên, B, ε, c | 1.981 | 123 | 42 | 2 |
| 12 | Số mức, độ nghiêng, phạt bậc hai | 1.872 | 57 | 15 | 0 |
| 13 | Cửa sổ liên tục | 2.400 | 94 | 0 | 0 |
| 14 | Tâm, khoảng cách, độ tập trung | 1.512 | 14 | 3 | 2 |
| 15 | Tinh chỉnh phạt quanh các tỉ lệ tốt | 2.160 | 66 | 60 | 7 |
| 16 | Dự trữ ngân sách, phạt bậc hai | 1.890 | 100 | 56 | 17 |
| 17 | Dự trữ, KL với bốn chỉ báo | 2.160 | 254 | 142 | 42 |
| 18 | KL với độ bất định chuẩn hóa | 1.440 | 429 | 214 | 18 |
| Tổng lượt xét | | 15.415 | 1.137 | 532 | 88 |

Bộ lọc yêu cầu ΔEH và ΔRecall dương cả trong kỳ vọng có điều kiện, recall kỳ vọng hơn Det, và không quá 80% khối lượng can thiệp dồn vào một bước. Cột cuối kiểm tra riêng hai chênh lệch kỳ vọng khi lần lượt bỏ một câu, không kiểm tra lại A3. Có thể có cấu hình trùng giữa các vòng. Chỉ chạy thử độ nhạy với 2.048 lần đổi nhiễu vị trí cho tối đa 22 cấu hình ưu tiên mỗi vòng và đối chứng SpreadFlatDrift. Điểm xếp thứ tự là min(ΔEH, EΔEH) + 0,02×cận dưới ΔAcc + 0,03×(EAcc−71) + 0,02×(ERecall−8), đơn vị điểm phần trăm cho accuracy và recall. Đây là quy tắc sàng lọc DEV mang tính kinh nghiệm. Lựa chọn cuối có chủ đích giữ đối chứng và các cơ chế khác nhau. [Đợt đầu](clock_locked.json) và [đợt hai](clock5_locked.json) đã khóa từ 404 trước khi đọc điểm 505 và 606 của các ứng viên mới.

### Kết quả cơ chế trên seed chọn cấu hình

* [Cập nhật bậc hai](clock4_proxy.csv) với cùng trọng số 3:8:1, B = 0,98, c = 0,1 và ε = 1. So với Prior381, Prox381 làm giảm đại lượng thay thế từ 0,477 xuống 0,455 nhưng xác suất cùng nhóm khi cả hai đúng tăng từ 56,2% lên 61,0%. EAcc tăng từ 70,53% lên 71,44% trong khi ERecall giảm từ 8,949% xuống 8,508% và EΔEH giảm từ +0,100 xuống +0,015. Tỷ lệ đạt ba tiêu chí khi đổi nhiễu vị trí tăng từ 4,59% lên 23,58%. Đại lượng thay thế không đủ để chọn luật có EH cao.
* [Cập nhật KL](clock5_proxy.csv) với trọng số 2:9:1, B = 0,95, c = 0,1 và β = 32. So với SpreadFlatDrift, KL95 tăng xác suất cùng thời điểm, tính cả cùng không đổi, từ 42,1% lên 58,2% nhưng giảm xác suất cùng nhóm khi cả hai đúng từ 59,9% xuống 55,4%. Các xác suất cùng nhóm có điều kiện là tỷ số của hai trung bình trên các cặp lượt khác nhau, có trọng số theo số cặp cùng đúng. Chúng không bằng EH.
* [Giữ nguyên trọng số và bỏ cập nhật KL](clock5_pairs.csv) cho EΔEH +0,108 so với KL95 +0,122. Phần tăng riêng do KL là +0,014 nhóm [−0,031, +0,065], EAcc tăng 0,599 điểm và ERecall giảm 0,086 điểm. Phần lớn lợi thế quan sát trên 404 đã có ở phân bổ ban đầu. Chưa có bằng chứng rằng tín hiệu tự tin là nguyên nhân chính.

## Thử độ bền trước khi dùng thêm GPU

Trong 532 cấu hình đã lọc, chỉ 9 có cận dưới bootstrap của chênh lệch **accuracy kỳ vọng theo nhiễu vị trí** đạt −3 điểm. Không có cấu hình nào trong số đó còn giữ cả EΔEH và EΔRecall dương khi lần lượt bỏ từng câu. Từ vòng 19, yêu cầu đồng thời hai điều kiện này trước khi chuyển sang ba seed. Đây là kiểm tra độ nhạy của việc chọn cấu hình. A3 chính thức vẫn tính trên các mẫu sinh trực tiếp.

| Vòng | Phạm vi | Lượt xét | Đạt 404 | Qua lọc cũ | Bỏ một câu | Qua lọc mới |
|---|---|---:|---:|---:|---:|---:|
| 19 | Đổi tâm, độ rộng và chuẩn hóa KL | 2.520 | 43 | 26 | 3 | 0 |
| 20 | Đổi tốc độ đồng hồ, hai mức biên và ngân sách | 2.592 | 552 | 308 | 15 | 1 |
| 21 | Lân cận của cấu hình duy nhất qua vòng 20 | 2.250 | 321 | 320 | 146 | 34 |

Tổng 11 vòng là 22.777 lượt xét, gồm 2.053 lượt qua ba tiêu chí ở 404 và 1.186 lượt đạt thêm bộ lọc ban đầu. [Độ nhạy từng vòng](clock_sensitivity.csv). Vòng 21 có lặp lại cấu hình thắng vòng 20. Do đó 35 lượt qua bộ lọc mới gồm tối đa 34 cấu hình khác nhau. Không được coi số lượt thử là số thí nghiệm độc lập. Trong vòng 20, số mũ của đồng hồ được thay đổi độc lập với K. Tất cả cấu hình lên ba seed đều giữ số mũ 8.

Đợt ba lấy Wide75 làm mốc, các mức (6,12,20), trọng số (4,6,2), β = 1 và B = 0,75, dùng chuẩn hóa độ lệch chuẩn. Wide70 chỉ giảm B xuống 0,70. Từ Wide70, Tilt70 tăng β lên 1,5. Từ Tilt70, Sym70 đổi trọng số thành (3,6,3) và Late70 đổi mức cuối lên 22 trong hai thí nghiệm riêng. [Cấu hình](clock6_locked.json) và [điểm sàng lọc](clock6_selection.json). Trên 404, xác suất qua cả ba tiêu chí khi rút lại nhiễu vị trí lần lượt là 33,59%, 36,33%, 43,26%, 43,21% và 38,13%. Không diễn giải những số này thành xác suất lặp lại kết quả khi đổi seed lấy mẫu token. Cả ba đợt đã được chọn trước khi xem điểm ba seed đầu tiên của các bản mới.

## Đếm chính xác số hit trùng

Với h hit, c_g hit thuộc nhóm g và m = min(h,h_EGI), đặt

$$
D_{g,m}=\frac{m c_g}{h}-1+\frac{\binom{h-c_g}{m}}{\binom{h}{m}},
\qquad
\Delta EH=\sum_g D^{EGI}_{g,m}-\sum_g D^{method}_{g,m}.
$$

Nếu m = 0 thì lấy D = 0. Hạng đầu là số hit kỳ vọng thuộc g trong m hit. Hai hạng sau trừ xác suất thấy g ít nhất một lần. Vì vậy D là số hit thừa kỳ vọng của g và luôn không âm. Khi m ≤ 1 cả hai bên đều bằng 0. Với c_g ≥ 2, chia đều D cho C(c_g,2) cặp trong nhóm rồi cộng theo bốn loại cặp. Đó là phân bổ đối xứng để mô tả số hit thừa, không phải ước lượng hiệu ứng nhân quả của thay đổi thời điểm. Tổng phải khớp ΔEH trên từng khối câu và seed. EGI cũng phải lấy lại mẫu theo m của từng cặp, do đó không thể lấy hiệu hai cột so với EGI để suy ra chênh lệch EH trực tiếp giữa hai phương pháp.

| Bản, ba seed | Cả hai giữ Det | Một lượt đổi | Cả hai đổi cùng lúc | Cả hai đổi khác lúc | Tổng hit thừa | EGI ghép cặp |
|---|---:|---:|---:|---:|---:|---:|
| SpreadFlatDrift | 0,390 | 0,484 | 0,780 | 1,032 | 2,686 | 2,596 |
| Wide5 | 0,374 | 0,486 | 0,635 | 1,204 | 2,699 | 2,591 |
| Prior381 | 0,336 | 0,255 | 1,120 | 0,988 | 2,698 | 2,593 |
| Prox381 | 0,725 | 0,749 | 0,715 | 0,617 | 2,806 | 2,583 |

Mở rộng số mức trong Wide5 giảm phần trùng cùng thời điểm 0,145 nhưng tăng phần trùng khác thời điểm 0,172 so với SpreadFlatDrift. Với Prox381, số lượt đổi giảm từ 628 ở Prior381 xuống 460 trên 720 lượt. Phần trùng có ít nhất một lượt giữ Det tăng từ 0,591 lên 1,474. Việc tăng xác suất không can thiệp có thể che khuất lợi ích phân tán thời điểm trong các lượt còn lại. [Phân rã đầy đủ](clock_duplicates.csv).

## Đối chiếu sinh trực tiếp

### Đợt đầu

[Điểm chọn 404](clock4_selection.json) · [Đối chiếu phương pháp của partner](clock4_partners.csv) · [Thống kê thay đổi](clock4_effects.csv)

| Bản | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI | ΔEH với RCD-05 | ΔEH với v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SpreadFlatDrift | 70,42 | 8,552 | −4,44 | +0,337 | −0,091 | +0,131 | +0,187 |
| Prior381 | 70,69 | 8,032 | −4,17 | −0,183 | −0,105 | +0,136 | +0,202 |
| Soft381 | 71,11 | 7,971 | −3,75 | −0,243 | −0,128 | +0,114 | +0,171 |
| Prox381 | 71,53 | 7,885 | −2,50 | −0,330 | −0,223 | −0,007 | +0,052 |
| Prox291 | 71,39 | 7,806 | −3,19 | −0,408 | −0,185 | +0,036 | +0,088 |
| Mid561 | 71,25 | 8,454 | −3,33 | +0,240 | −0,106 | +0,119 | +0,192 |
| Wide5 | 70,56 | 8,422 | −4,31 | +0,208 | −0,108 | +0,117 | +0,189 |

Prox381 cứu 27 lượt và làm mất 20 lượt đúng so với Det. Cận A3 đạt −2,50, nhưng ΔEH so với EGI là −0,223 [−0,403, −0,037]. Trên riêng 505 và 606, ΔEH xuống −0,348 và ΔRecall với TLC10 xuống −0,766 điểm. Mid561 cứu 33, mất 28, đổi nhóm ở 165 lượt vẫn đúng. Trên hai seed bổ sung, cận dưới còn −4,79 điểm, ΔEH −0,172 và ΔRecall −0,203 điểm. Cả sáu bản đều thua TLC10 về recall khi bỏ 404.

### Đợt hai

[Điểm chọn 404](clock5_selection.json) · [Đối chiếu phương pháp của partner](clock5_partners.csv) · [Thống kê thay đổi](clock5_effects.csv)

| Bản | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI | ΔEH với RCD-05 | ΔEH với v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KL85 | 70,56 | 7,926 | −4,58 | −0,289 | −0,111 | +0,103 | +0,168 |
| KL95 | 70,56 | 7,832 | −4,72 | −0,383 | −0,118 | +0,100 | +0,160 |
| Reserve381 | 70,28 | 8,138 | −5,14 | −0,077 | −0,101 | +0,147 | +0,205 |
| Std85 | 71,11 | 8,007 | −3,75 | −0,207 | −0,111 | +0,111 | +0,172 |
| Range95 | 70,83 | 7,983 | −4,31 | −0,232 | −0,117 | +0,098 | +0,156 |

Cả năm bản hơn hai phương pháp của partner trên ba ước lượng điểm, nhưng khi bỏ 404, cả năm thua RCD-05 về recall. Với KL95, số lần đổi trên 404, 505 và 606 lần lượt là 204, 201 và 204 trên 240 lượt. Số lượt vẫn đúng và đổi nhóm giảm từ 70 xuống 50 và 61. Tần suất hành động giữ được, tác dụng trên nhóm đúng lại thay đổi. Qua ba seed, 33 lượt cứu được bù đúng 33 lượt mất so với Det. Trong phân rã EH, phần trùng cùng thời điểm là 1,227 và khác thời điểm là 0,777. So với SpreadFlatDrift, việc dồn xác suất vào mức giữa đã chuyển loại lặp phổ biến sang cùng thời điểm. ΔEH âm ở 12 câu và dương ở 6 câu. Bỏ từng câu, ΔEH vẫn nằm trong [−0,143, −0,097]. Trên riêng 505 và 606, ΔEH −0,231, ΔRecall −0,856 điểm và cận A3 −6,04 điểm.

### Vì sao ngay cả va chạm nhóm đúng cũng chưa đủ

Khi mẫu cân bằng có m = 2 hit, số hit thừa chính là số cặp trùng. Khi m ≥ 3, một nhóm xuất hiện n lần sinh ra C(n,2) cặp nhưng chỉ có max(n−1,0) hit thừa. Ví dụ với ba hit độc lập cùng phân phối nhóm p, số nhóm kỳ vọng bằng 3−3Σp_g²+Σp_g³. Phân phối (0,50, 0,50, 0) có xác suất trùng cặp 0,5000 và số nhóm kỳ vọng 1,7500. Phân phối (0,68, 0,16, 0,16) có xác suất trùng cặp lớn hơn, 0,5136, và cũng có số nhóm kỳ vọng lớn hơn, 1,781824. Như vậy ngay cả khi giữ nguyên số hit, tối ưu riêng xác suất trùng cặp có thể chọn sai phân phối.

Với mẫu cân bằng không hoàn lại, gọi P = C(m,2) Σ_g C(c_g,2)/C(h,2) khi m ≥ 2 và bằng 0 nếu m < 2. Đây là số cặp trùng kỳ vọng vì mỗi cặp có cùng xác suất được giữ lại. Đặt D = Σ_g D_{g,m} và R = P−D ≥ 0. Tách chính xác ΔEH = (P_EGI−P_method) + (R_method−R_EGI). Hai cột cuối trong bảng phân rã lần lượt lưu hai thành phần trên. Hiệu chỉnh bằng 0 khi m ≤ 2 và có thể đổi thứ tự xếp hạng khi m lớn hơn.

Với chính SpreadFlatDrift, số cặp trùng sau cân bằng trung bình là 6,203 so với 6,323 của EGI. Nếu chỉ đếm cặp, ta sẽ kết luận có lợi thế +0,120. Phần hiệu chỉnh bậc cao là −0,211, làm ΔEH thực thành −0,091. Đây là một trường hợp đảo dấu ngay trong dữ liệu. Ngay cả một đại lượng thay thế dự báo hoàn hảo số cặp trùng cũng có thể chọn sai phương pháp.

### Đợt ba

[Điểm chọn 404](clock6_selection.json) · [Đối chiếu phương pháp của partner](clock6_partners.csv) · [Thống kê thay đổi](clock6_effects.csv)

| Bản | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI | ΔEH với RCD-05 | ΔEH với v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wide75 | 70,83 | 8,120 | −3,61 | −0,095 | −0,122 | +0,113 | +0,158 |
| Wide70 | 71,11 | 8,099 | −3,19 | −0,116 | −0,129 | +0,094 | +0,142 |
| Tilt70 | 70,69 | 8,206 | −3,61 | −0,008 | −0,125 | +0,108 | +0,162 |
| Sym70 | 70,69 | 8,165 | −3,61 | −0,050 | −0,146 | +0,111 | +0,150 |
| Late70 | 70,56 | 7,511 | −3,75 | −0,704 | −0,183 | +0,008 | +0,066 |

Đổi B từ 0,75 xuống 0,70 giảm số can thiệp từ 476 xuống 447. Cận A3 cải thiện 0,42 điểm nhưng vẫn thiếu 0,19 điểm. Đổi riêng β từ 1 lên 1,5 tăng recall 0,108 điểm nhưng giảm accuracy 0,42 điểm. Tilt70 gần hòa TLC10 trên ba seed với ΔRecall −0,008 [−1,252, +1,196] điểm. Khi loại 404, chênh lệch xuống −0,302 điểm. Từ Tilt70, đổi mức cuối từ 20 sang 22 làm recall giảm 0,695 điểm, ΔEH giảm 0,059 nhóm và số lượt đúng đổi nhóm giảm từ 133 xuống 122. Không có bằng chứng nên đợi lâu hơn. Với Wide75, ΔEH từ +0,120 ở 404 xuống −0,358 ở 505 và −0,130 ở 606. Độ bền khi thay nhiễu vị trí đã không dự báo được độ bền khi thay toàn bộ seed.

## Quyết định sau 11 vòng

Số bản đạt từng điều kiện trong 16 cấu hình mới. Cột partner yêu cầu hơn cả RCD-05 lẫn v2 trên cả accuracy, recall và EH theo ước lượng điểm.

| Seed | A3 | Recall > TLC10 | EH > EGI | Đủ ba | Hơn cả hai bản partner |
|---|---:|---:|---:|---:|---:|
| 404 dùng để chọn | 16 | 16 | 16 | 16 | 16 |
| 505 | 1 | 0 | 0 | 0 | 0 |
| 606 | 0 | 3 | 0 | 0 | 13 |
| 505 và 606 | 0 | 0 | 0 | 0 | 3 |
| Cả ba | 1 | 2 | 0 | 0 | 14 |

**Giữ SpreadFlatDrift làm đối chứng chính cho vòng kế.** Trong 16 bản mới, Mid561 có recall cao nhất. Dùng các mức (8,12,16), trọng số 5:6:1, B = 0,90, c = 0,10, ε = 0,15, η = 0. Nó hơn cả RCD-05 và v2 ở ba chỉ số kể cả khi bỏ 404. Trên ba seed, so với RCD-05, Mid561 hơn 2,36 điểm accuracy, 0,654 điểm recall và 0,119 nhóm EH. So với v2, các chênh lệch là +4,17, +0,919 và +0,192. So với TLC10, ΔRecall +0,240 [−0,879, +1,336] điểm. So với EGI, ΔEH −0,106 [−0,266, +0,067] nhóm. Cận A3 thiếu 0,333 điểm.

[So trực tiếp Mid561 với SpreadFlatDrift](clock4_comparisons.csv), ΔAcc +0,833 [−0,417, +2,222] điểm, ΔRecall −0,097 [−0,602, +0,423] điểm, ΔEH −0,002 [−0,148, +0,187] nhóm. Tất cả các khoảng đều chứa 0. Không đủ căn cứ thay bản gốc. Trên 505 và 606 riêng, SpreadFlatDrift vẫn nhỉnh hơn TLC10 0,006 điểm trong khi Mid561 thua 0,203 điểm. Reserve381 tốt nhất trong nhóm mới khi xét riêng ΔEH với EGI, nhưng vẫn thấp hơn 0,101 nhóm. Không bản nào đủ điều kiện mở rộng lên sáu seed.

**Giới hạn và bước nghiên cứu kế tiếp.** 30 câu này đã được dùng lặp lại, gồm cả 26/90 khối câu–seed có m ≤ 1 ở cặp SpreadFlatDrift và EGI. Các khoảng bootstrap chưa hiệu chỉnh theo số lần lựa chọn. Không suy rộng ra TEST hay khẳng định thắng có ý nghĩa thống kê. Ưu tiên kiểm tra trực tiếp quan hệ giữa phân phối token và số nhóm khác nhau ở m = 2, 3, …, 8. Một mục tiêu khả dĩ cho phân phối nhóm đúng có điều kiện q là Σ_g[1−(1−q_g)^m]. Mục tiêu này tính cả lợi ích giảm dần của mỗi nhóm khi tăng m. Trước khi đưa vào bộ giải mã, cần kiểm chứng một ước lượng q từ trạng thái dLLM trên các câu chưa dùng để điều chỉnh, tách dữ liệu xây dựng ước lượng khỏi dữ liệu đánh giá. Chưa có bằng chứng có thể thay nhóm đáp án bằng ID token đầu. Dừng tối ưu các trọng số thời gian trên 404 ở đây.

## Dữ liệu và mã

* [41 phương pháp trên ba seed](clock_three.csv), [từng seed và hai seed bổ sung](clock_all.csv), [từng câu](clock_prompts.csv), [độ nhạy từng câu](clock_diagnostics.csv), [phân rã số hit lặp](clock_duplicates.csv).
* [Đối chiếu đợt 1](clock4_comparisons.csv), [đợt 2](clock5_comparisons.csv), [đợt 3](clock6_comparisons.csv). Nhãn current là 505 và 606, three gồm cả 404. Cột dEH tính riêng trên từng cặp.
* [Chính sách](../leftloop/adaptive_opt.py), [sàng lọc và khóa](../leftloop/adaptive_opt_screen.py), [kiểm tra số](../leftloop/adaptive_opt_check.py), [sinh trên A100](../leftloop/adaptive_gpu.py), [kiểm tra đại lượng thay thế](../leftloop/adaptive_opt_effect.py), [đánh giá ghép cặp](../leftloop/adaptive_report.py). Mỗi bản sinh trực tiếp 720 lượt, tổng 11.520 lượt ứng viên. Đối chiếu 480/480 khối trên 404 và chạy mới 960/960 khối trên 505, 606. Bảng cuối gồm 41 phương pháp × 5 cách gộp. Các lượt sinh và chấm đều thực hiện trên Colab.
