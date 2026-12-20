# Expected distinct coverage cho thời điểm mở vị trí đầu của LLaDA

## Câu hỏi thực nghiệm

Liệu dùng đủ các bậc của số nhóm khác nhau kỳ vọng có cải thiện equal-hit so với chỉ giảm số cặp trùng? Trong [nghiên cứu trước](clock_optimization.md), SpreadFlatDrift có ít hơn EGI 0,120 cặp trùng khi cân bằng số hit nhưng lại ít hơn 0,091 nhóm khác nhau. Đếm cặp có thể xếp sai thứ tự khi một nhóm lặp từ ba lần trở lên.

Dữ liệu vẫn là 30 câu CoverageQA DEV đã từng được dùng. Mỗi câu có 8 lượt độc lập cho mỗi seed. LLaDA-8B-Instruct, revision 08b83a6feb34df1a6011b80c3c00c7563e963b07, BF16, 64 vị trí, 32 lần gọi mô hình, nhiệt độ 0,6 và top-p 0,95. Giữ nguyên token sampler. Chính sách dùng logits hiện tại và lịch sử của chính lượt đang sinh, được phép thay vị trí có ưu tiên thứ hai bằng vị trí 0 tối đa một lần. Không đọc token vừa rút, đáp án, các lượt khác hoặc tương lai để quyết định. Việc dùng chung nhiễu giữa các bản chỉ phục vụ đối chiếu ghép cặp.

Chọn trên 404, chạy lại trực tiếp toàn bộ 404 để đối chiếu trước khi chạy 505 và 606. A3 đòi hỏi cận dưới khoảng 95% bootstrap ghép cặp của ΔAccuracy so với Det ≥ −3 điểm và recall hơn Det. Hai mục tiêu còn lại là ΔEH so với EGI > 0 và ΔRecall so với TLC10 > 0. Lấy trung bình seed trong từng câu, sau đó lấy mẫu lại 30 câu 5.000 lần. ΔEH là hiệu số nhóm đúng kỳ vọng khi rút không hoàn lại cùng m = min(h_method,h_ref) hit trong mỗi khối câu và seed. Mọi so sánh EH phải tính lại cho từng đối chứng.

## Từ số nhóm đúng tới một luật nhân quả

Cho m lượt i.i.d. với xác suất p_g sinh ra nhóm g. Cho phép tổng p_g ≤ 1 khi có lượt thất bại. Số nhóm khác nhau kỳ vọng là

$$
U_m(p)=\sum_g[1-(1-p_g)^m].
$$

Thật vậy, xác suất bỏ sót g trong m lượt là (1−p_g)^m. Cộng kỳ vọng của các chỉ báo xuất hiện cho kết quả trên, không cần giả định các chỉ báo này độc lập. Khi p là phân phối có điều kiện đúng và m là số hit cố định, U là kỳ vọng số nhóm trong m hit. Khi p còn khối lượng thất bại thì m đếm lượt thử. Không đồng nhất hai trường hợp, cũng không đồng nhất với EH quan sát khi m phụ thuộc cả hai bộ giải mã.

Xét F_m = U_m/m để giữ cùng thang đạo hàm giữa các bậc m.

$$
\nabla_g F_m=(1-p_g)^{m-1},\qquad
\nabla^2 F_m=-(m-1)\operatorname{diag}((1-p_g)^{m-2}).
$$

F_m lõm. Với phân phối có tổng 1, F₂ = 1−‖p‖²/2, tương ứng giảm va chạm cặp. Với m lớn, một nhóm có xác suất đã cao có lợi ích biên thấp. Trên phân phối thiếu khối lượng, F₂ còn chứa tổng xác suất thành công. Nếu p và q đều chuẩn hóa, |F_m(p)−F_m(q)| ≤ TV(p,q) vì mọi phần tử gradient thuộc [0,1] và tổng độ lệch bằng 0. Để áp dụng cận này cho nhóm đúng cần một ánh xạ sang cùng không gian nhóm và sai số TV đã kiểm chứng. Hiện chưa có hai điều kiện đó.

### Đại lượng thay thế quan sát được

P_t được tính từ dự báo sau nucleus tại vị trí 0, với tối đa 32 ID token lexical dẫn đầu. So khớp theo ID, không theo thứ hạng. Chỉ xét các bước vị trí 0 còn mask, chưa nằm trong top 2 vị trí Det định mở, và mọi vị trí đã mở đều là token kết thúc. Các cách biểu diễn được thử gồm

- Raw giữ nguyên khối lượng lexical và gộp phần còn lại vào một ô chung.
- Lexical chuẩn hóa lại phần lexical khi có khối lượng dương.
- Stable giữ min theo từng ID giữa bước hiện tại và bước liền trước, gộp khối lượng thiếu vào một ô chung. Ở t = 0 dùng chính dự báo đầu.
- Overlap giữ cùng phần giao như Stable và bỏ ô chung ra khỏi hàm lợi ích. Giao là cận dưới theo từng tọa độ cho mọi tổ hợp lồi của hai dự báo đã cắt. Tính đơn điệu của U cho cận dưới trên độ phủ của hai dự báo token đó. Không suy ra cận dưới của độ phủ đáp án đúng.

Các bước hợp lệ từ t = 1 cộng 1−(1−M_t)⁸ vào đồng hồ. M_t là tổng xác suất giao giữa dự báo trước và hiện tại trên các ID lexical hạng 2–32 hiện tại. Cơ hội mở xuất hiện khi vượt một mức bằng chứng. Các mức này và trọng số là siêu tham số DEV. D_t là TV giữa hai dự báo sau nucleus đầy đủ.

### Bài toán tại mỗi cơ hội

Gọi x_s là xác suất biên đã cấp cho các thời điểm trước đó trên đường chưa can thiệp, C = Σ x_s. A là dự báo đầu hoặc trung bình các dự báo trước t, đại diện cho phương án chờ. Đặt

$$
Q(x)=\sum_{s<t}x_sP_s+(1-C-x)A+xP_t,\qquad d=P_t-A .
$$

Dùng trọng số w_j chuẩn hóa có tổng 1. Trong bản dự trữ, tại lần vượt mức đầu khóa L = B min(1,M_t/0,1). Đặt R = max(0,L−C), a = w_j/Σ_{k≥j} w_k, x₀ = Ra, α = ηx₀(1−a), u = R. Tại mức cuối x₀ = R, α = 0 nên cấp hết phần còn lại. Nếu mất điều kiện sớm thì không cấp phần dư. Trong bản tự do, u = B−C, x₀ = min(u,w_j B min(1,M_t/0,1)), α = ηx₀. Mọi bản được chọn dùng ε = 1 nên cận TV cứng không ràng buộc thêm. Dùng chi phí trôi λD_t x.

$$
J(x)= F_m(Q(x))-\lambda D_t x-\frac{(x-x_0)^2}{2\alpha},\quad 0\le x\le u .
$$

Khi α = 0 đặt x = x₀. Nếu α > 0, J'' ≤ −1/α nên có một nghiệm tối ưu duy nhất. Nghiệm chính xác đến sai số số học có thể tìm bằng chia đôi đạo hàm giảm, kể cả trường hợp nghiệm ở biên. Với 35 lần chia đôi sai số vị trí không vượt u/2³⁵. Một cách rẻ hơn dùng cận dưới bậc hai của F dọc theo d. Đặt

$$
g=\langle (1-Q(x_0))^{m-1},d\rangle-\lambda D_t,
\qquad H=(m-1)\|d\|_2^2.
$$

Do −H ≤ dᵀ∇²F d ≤ 0, với h = x−x₀ ta có J(x) ≥ J(x₀)+gh−(H+1/α)h²/2. Tối đa hóa cận dưới cho cập nhật

$$
x=\operatorname{clip}_{[0,u]}\left(x_0+\frac{\alpha g}{1+\alpha H}\right).
$$

Vì x₀ khả thi và cận dưới bằng J tại x₀, cập nhật này không làm giảm J tại cơ hội hiện tại. Nó trùng nghiệm chính xác khi m = 2. Khi A thay đổi, mỗi cơ hội có một dự báo khác cho phần chưa cấp. Bảo đảm cục bộ không phải bảo đảm tối ưu toàn bộ chuỗi.

Dùng xác suất điều kiện z_t = x/(1−C) và một số ngẫu nhiên độc lập với nhiễu token. Trên đường chưa đổi vị trí và sau khi cố định nhiễu token, tích xác suất sống sót tới t bằng 1−C, nên xác suất biên mở ở t là x. Tổng xác suất can thiệp không vượt B < 1. Nếu đã đổi, các bước sau theo Det.

## Kiểm tra và sàng lọc

Dùng ngân hàng nhánh 404 đã sinh trực tiếp trên A100. Trước quyết định đầu tiên trạng thái giống Det, sau đó không còn quyết định đổi vị trí nào. Vì vậy ghép theo nhánh đã lưu tái hiện chính xác từng lượt khi cố định các nguồn nhiễu. Kỳ vọng có điều kiện lấy tổng trên các thời điểm riêng cho từng lượt và dùng [quy hoạch động equal-hit](clock_optimization.md). Ngoài ba điều kiện trên mẫu 404, còn yêu cầu hai chênh lệch kỳ vọng dương, ERecall > Det, cận dưới ΔAcc kỳ vọng ≥ −3, hai chênh lệch kỳ vọng vẫn dương khi lần lượt bỏ từng câu, và không quá 80% khối lượng can thiệp toàn tập dồn vào một bước. Đây là bộ lọc nghiên cứu kế thừa từ vòng trước. Tối đa 22 bản mỗi vòng được thử 2.048 lần thay nhiễu vị trí trong khi cố định nhiễu token. Các con số này không đo độ bền khi thay token seed.

### Số hit mục tiêu ngẫu nhiên

Vòng 28–29 dùng phép giữ độc lập mỗi lượt với xác suất ρ. Nếu N có phân phối nhị thức với tham số m,ρ, theo công thức sinh xác suất E[(1−p_g)^N] = (1−ρp_g)^m. Do đó tối ưu

$$
F_{m,\rho}(p)=\frac{1}{m\rho}\sum_g [1-(1-\rho p_g)^m].
$$

Thay gradient bằng (1−ρQ)^{m−1} và H bằng ρ(m−1)‖d‖². Vẫn dùng m = 8 lượt thực khi đánh giá. Thao tác giữ chỉ có trong công thức, không xóa đầu ra. ρ là siêu tham số của hàm lợi ích, không phải xác suất đúng đã hiệu chuẩn. Đối chứng bậc hai ở các vòng này giữ nguyên ρ.

| Vòng | Đại lượng và nghiệm | Đã xét | Đạt 404 | Đạt sau lọc độ bền |
|---|---|---:|---:|---:|
| 22 | Raw, cận bậc hai | 2.880 | 498 | 26 |
| 23 | Stable, cận bậc hai | 2.880 | 496 | 27 |
| 24 | Lexical, cận bậc hai | 2.880 | 498 | 26 |
| 25 | Raw và Stable, chia đôi | 576 | 145 | 70 |
| 26 | Overlap, đổi hai mức ngoài | 6.912 | 844 | 235 |
| 27 | Stable, đổi hai mức ngoài | 6.912 | 667 | 146 |
| 28 | Overlap, số lượt nhị thức | 3.456 | 381 | 154 |
| 29 | Stable, số lượt nhị thức | 3.456 | 315 | 96 |
| Tổng | | 29.952 | 3.844 | 780 |

29.952 cấu hình cho 24.720 mẫu quyết định khác nhau trên 240 lượt 404. Trong số đạt điều kiện 404 có 2.939 mẫu quyết định khác nhau. Vòng 22 và 24 trùng thời điểm trên toàn bộ 2.880 cặp tương ứng. Không coi việc chạy lại phép chuẩn hóa là một xác nhận độc lập.

### Đối chứng cơ chế trên 404

- [Đợt 1](edc7_locked.json) có 8 bản gồm cặp Pair75 và Distinct4 chỉ khác m, bộ Hist4, Hist6 và Hist8 chỉ khác m, cùng Stable4, StablePair và Distinct90. [Lý lịch 404](edc7_selection.json) và [đối chứng](edc7_ablation.csv).
- [Đợt 2](edc8_locked.json) có 9 bản. ExactRaw8 và ExactStable8 giải chính xác cùng bài toán trừ cách biểu diễn token. Flat4 và Flat6 bỏ chi phí TV và chỉ khác m. [Lý lịch 404](edc8_selection.json) và [đối chứng](edc8_ablation.csv).
- [Đợt 3](edc9_locked.json) gồm 4 bản nhị thức. Chỉ chọn bản tăng cả ba trung bình có điều kiện so với chính trọng số ban đầu. [Lý lịch 404](edc9_selection.json) và [đối chứng](edc9_ablation.csv). Hai đợt sau được đóng gói chung để dùng lại các hàng đầu vào hoàn toàn giống nhau trên A100. Mỗi bản giữ cấu hình, nhiễu và lịch sử riêng. Không chọn giữa các bộ giải mã trong từng lượt.

Trong các bảng đối chứng, own là trung bình có điều kiện, pair là hiệu so với m = 2 với cùng các tham số khác, prior là hiệu so với η = 0. Chỉ báo correct4 và correct8 là số nhóm đúng kỳ vọng trong mẫu ngẫu nhiên gồm 4 hoặc 8 lượt thử, kể cả lượt sai. Đây là đại lượng khác EH khi cố định số hit. Với các phân phối p_ig khác nhau của tám lượt, xác suất bỏ sót g trong mẫu có kích thước m bằng hệ số bậc m của ∏ᵢ[1+z(1−p_ig)] chia C(8,m). Cách tính này không giả định các chuỗi nhiễu token đã cố định là đồng nhất.

* Stable4 qua cả ba điều kiện trong 90,38% lần rút lại nhiễu vị trí. Trong kỳ vọng, so với m = 2, ΔEH với EGI cải thiện 0,023 nhóm. So với η = 0, accuracy tăng 1,766 điểm, recall giảm 0,294 điểm, ΔEH giảm 0,059 nhóm. Một tỷ lệ qua cao có thể do phần bảo toàn accuracy.
* Trong [66 bản được kiểm tra ở vòng 25–27](edc_contrasts.csv), 4 bản tăng cả ba trung bình so với η = 0, cả 4 đều dùng m = 2. Với Flat6, so với bậc hai, cải thiện 0,076 nhóm về ΔEH và 0,243 điểm recall, đổi lại giảm 0,553 điểm accuracy. So với prior, ΔEH chỉ tăng 0,011 nhóm.
* Trong [44 bản ở vòng 28–29](edc_contrasts28.csv), 4 bản đáp ứng bộ lọc bổ sung. BinFull30 đạt mức tăng lớn nhất về ΔEH so với prior, +0,040 nhóm [−0,007, +0,094]. Cả bốn khoảng đều chứa 0. Đây là số liệu đã qua chọn lọc trên 404.
* [Kiểm tra số đợt 1](edc7_checks.json), [đợt 2](edc8_checks.json) và [đợt 3](edc9_checks.json). Trên 640 bài toán tổng hợp và 640 bài toán nhị thức, lợi ích tốt nhất của lưới 501 điểm so với nghiệm chia đôi dưới 3×10⁻¹². Cập nhật bằng cận dưới không làm giảm mục tiêu trong các phép thử. Đối chiếu cách tính trực tuyến và phát lại trên 1.008 lượt của sáu câu cho sai số khối lượng lớn nhất bằng 0.

## Đối chiếu trực tiếp

### Đợt 1

| Bản | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI | ΔEH với RCD-05 | ΔEH với v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SpreadFlatDrift | 70,42 | 8,552 | −4,44 | +0,337 | −0,091 | +0,131 | +0,187 |
| Stable4 | 71,11 | 7,972 | −3,19 | −0,242 | −0,112 | +0,068 | +0,140 |
| StablePair | 71,67 | 7,946 | −2,22 | −0,268 | −0,143 | +0,046 | +0,104 |
| Pair75 | 70,69 | 7,848 | −2,64 | −0,366 | −0,110 | +0,084 | +0,139 |
| Distinct4 | 70,28 | 7,999 | −3,61 | −0,215 | −0,108 | +0,122 | +0,174 |
| Hist4 | 71,25 | 8,105 | −2,78 | −0,110 | −0,082 | +0,131 | +0,188 |
| Hist6 | 70,97 | 8,126 | −2,92 | −0,089 | −0,079 | +0,141 | +0,192 |
| Hist8 | 70,97 | 8,086 | −2,92 | −0,129 | −0,087 | +0,130 | +0,181 |
| Distinct90 | 70,28 | 8,341 | −4,72 | +0,126 | −0,034 | +0,185 | +0,247 |

[Đối chiếu trực tiếp và khoảng tin cậy](edc7_pairs.csv) · [Thay đổi so với Det](edc7_effects.csv)

- So với Pair75, Distinct4 thay m từ 2 lên 4, tăng recall 0,151 điểm, nhưng cận dưới ΔAcc giảm 0,97 điểm. Hai chênh lệch EH với EGI gần như bằng nhau.
- Hist4, Hist6, Hist8 cho cùng mức recall 7,649% khi gộp riêng 505 và 606. Hist6 và Hist8 trùng cả ΔEH với EGI là −0,241 nhóm trên hai seed này. Hiệu ứng đổi bậc nhỏ so với hiệu ứng đổi seed.
- Hist6 đạt A3 trên ba seed với ΔAcc +0,417 [−2,917, +4,028] điểm. Trên 505 và 606 riêng, cận dưới xuống −3,33 điểm. ΔEH trên 404, 505 và 606 lần lượt là +0,245, −0,352 và −0,130. Tỷ lệ lợi thế do sàng lọc 404 cần được xét khi diễn giải kết quả gộp.
- Distinct90 dùng m = 4, dự báo đầu, η = 64, λ = 0,5, B = 0,9, mức (6,12,20), trọng số 4:6:2. Trên 720 lượt, nó đổi vị trí 579 lần, cứu 34 lượt, mất 36 lượt đúng và đổi nhóm ở 180 lượt vẫn đúng. ΔEH so với EGI −0,034 [−0,214, +0,153]. ΔRecall với TLC10 +0,126 [−1,060, +1,195] điểm. Khi bỏ 404, hai con số còn −0,148 và −0,031. So trực tiếp với SpreadFlatDrift, chênh lệch bằng +0,046 nhóm EH [−0,148, +0,230], −0,211 điểm recall và −0,139 điểm accuracy.
- Distinct90 là bản duy nhất của đợt này còn hơn cả hai bản partner trên cả ba chỉ số khi bỏ 404. Trên ba seed, so với RCD-05, ΔAcc +1,389 điểm, ΔRecall +0,540 điểm, ΔEH +0,185 [0,019, 0,377]. So với v2 lần lượt là +3,194 [0,556, 6,111], +0,805 [0,068, 1,504] và +0,247 [0,082, 0,425]. Các khoảng này chưa hiệu chỉnh tìm kiếm nhiều cấu hình.

### Thử kết hợp hai cách dự báo

Sau khi có kết quả đợt 1, vòng 30 và 31 đặt A = (1−ω)P₀ + ω trung bình P trước t. Đây là một ước lượng duy nhất cho phần xác suất chưa cấp. Vòng 30 dùng Raw, vòng 31 dùng Overlap. Trước khi sàng lọc, yêu cầu bản kết hợp phải đạt ít nhất các giá trị tốt nhất của Hist6 và Distinct90 trên 404 về bốn đại lượng kỳ vọng. Các ngưỡng thực tế đều do Distinct90 quyết định, lần lượt là EAcc 71,189%, cận dưới −2,774 điểm, ERecall 8,973% và EΔEH +0,171 nhóm, dùng giá trị chưa làm tròn trong mã.

| Vòng | Đã xét | Đạt 404 | Đạt độ bền | Giữ cả bốn mức |
|---|---:|---:|---:|---:|
| 30 | 6.000 | 1.702 | 984 | 0 |
| 31 | 6.000 | 1.553 | 713 | 0 |

Với Raw, 865/984 bản giữ cận accuracy nhưng chỉ 24 giữ mức equal-hit. Với Overlap, 686/713 giữ cận accuracy và không bản nào giữ được mức equal-hit. Không chạy thêm seed cho nhánh này. Tổng cộng [10 vòng](edc_screen_counts.json) xét 41.952 cấu hình, 36.566 mẫu hành động khác nhau trên 404, có 7.099 lượt xét qua ba tiêu chí và 2.477 qua lọc độ bền. Số cấu hình đề xuất đã được điều chỉnh theo dữ liệu DEV, không phải số phép thử độc lập.

### Đợt 2 và 3

| Bản | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI | ΔEH với RCD-05 | ΔEH với v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ExactRaw8 | 70,83 | 8,183 | −3,19 | −0,032 | −0,076 | +0,112 | +0,182 |
| ExactStable8 | 70,14 | 8,346 | −4,44 | +0,132 | −0,017 | +0,165 | +0,229 |
| Overlap4 | 70,42 | 8,203 | −4,03 | −0,012 | −0,055 | +0,120 | +0,196 |
| Flat4 | 70,69 | 8,284 | −3,61 | +0,069 | −0,033 | +0,152 | +0,224 |
| Flat6 | 70,42 | 8,328 | −4,58 | +0,113 | −0,024 | +0,144 | +0,221 |
| TailPair | 71,39 | 8,273 | −3,34 | +0,059 | −0,036 | +0,156 | +0,218 |
| Later6 | 70,00 | 8,343 | −4,44 | +0,129 | −0,054 | +0,148 | +0,210 |
| Tail4 | 70,28 | 8,244 | −4,03 | +0,030 | −0,044 | +0,144 | +0,209 |
| Light4 | 69,72 | 8,121 | −4,17 | −0,094 | −0,066 | +0,162 | +0,216 |
| BinOverlap50 | 70,42 | 8,274 | −3,75 | +0,059 | −0,027 | +0,158 | +0,224 |
| BinStable50 | 70,42 | 8,274 | −3,61 | +0,059 | −0,026 | +0,158 | +0,224 |
| BinStable30 | 70,56 | 8,355 | −4,17 | +0,141 | −0,046 | +0,156 | +0,226 |
| BinFull30 | 70,56 | 8,136 | −4,58 | −0,079 | −0,040 | +0,139 | +0,215 |

[So sánh ghép cặp](edc8_pairs.csv) · [Thời điểm và thay đổi kết quả](edc8_effects.csv)

**ExactStable8 gần EGI nhất.** Dùng mức 6, 12, 20, trọng số 4:6:2, ngân sách 0,98, dự báo đầu, λ = 1, η = 64, m = 8 và chia đôi đạo hàm. So với ExactRaw8 chỉ đổi cách biểu diễn token sang Stable. Recall tăng 0,163 điểm và khoảng cách tới EGI thu hẹp 0,059 nhóm. Đổi lại cận dưới ΔAcc giảm từ −3,19 xuống −4,44. Đã can thiệp 626/720 lượt, cứu 33 lượt, mất 36 lượt và đổi nhóm ở 191 lượt vẫn đúng. So trực tiếp với SpreadFlatDrift, ΔEH +0,045 [−0,143, +0,225], ΔAcc −0,278 điểm, ΔRecall −0,205 điểm.

| Seed của ExactStable8 | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI |
|---|---:|---:|---:|---:|---:|
| 404 | 72,08 | 9,367 | −2,09 | +1,260 | +0,259 |
| 505 | 67,08 | 7,532 | −7,92 | −0,910 | −0,204 |
| 606 | 71,25 | 8,141 | −5,83 | +0,046 | −0,106 |
| 505 và 606 | 69,17 | 7,836 | −6,04 | −0,432 | −0,155 |
| Ba seed | 70,14 | 8,346 | −4,44 | +0,132 | −0,017 |

Trên ba seed, ΔEH với EGI có khoảng 95% [−0,197, +0,178], ΔRecall với TLC10 [−1,199, +1,361] điểm. Khi bỏ từng câu, ΔEH dao động từ −0,075 đến +0,031. Lợi thế về recall cũng có thể đổi dấu. Chưa có cơ sở tuyên bố ngang bằng hoặc vượt EGI.

**TailPair** đạt cận A3 gần ngưỡng nhất trong nhóm có recall hơn TLC10. Tuy nhiên, lợi thế recall +0,059 điểm trên ba seed chuyển thành −0,583 khi bỏ 404. Nó dùng m = 2 nên chỉ có thể làm đối chứng cho giả thuyết về bậc cao. **BinStable50** còn thiếu 0,611 điểm ở cận A3, ΔEH −0,026 [−0,206, +0,150], ΔRecall +0,059 [−1,258, +1,284]. Biến thể nhị thức chưa giải quyết được độ nhạy với seed.

### Kết luận về cơ chế

1. [Phân rã trùng lặp](edc_duplicates.csv) cho thấy ExactStable8 có lợi thế +0,163 cặp trùng so với EGI sau khi cân bằng hit. Hiệu chỉnh do các nhóm lặp nhiều hơn hai lần bằng −0,180, nên ΔEH = −0,017. Flat6 có hai thành phần +0,187 và −0,210. Đảo dấu vẫn tồn tại ngay cả khi tối ưu đầy đủ số loại token kỳ vọng.
2. [Thay nhãn nhóm bằng ID token ở vị trí 0](edc_tokens.csv) và giữ đúng cùng các hit cho thấy một sai lệch có thể đo được. EGI trung bình có 1,844 token đầu khác nhau trong các hit nhưng chỉ 1,700 nhóm. ExactStable8 có 1,833 token đầu khác nhau trong các hit và 1,833 nhóm. Với m lấy riêng từng khối theo cặp, ΔEH theo ID là −0,136, chênh lệch do đổi từ ID sang nhóm là +0,119, kết quả thật là −0,017. Có 7/90 khối thay đổi độ chênh lệch. Đây là phép đo trên hit đã biết, không phải bằng chứng rằng tăng đa dạng token sẽ tăng độ phủ đúng.
3. [Bỏ 404](edc_replication.csv) làm ΔEH trung bình của 21 bản giảm từ +0,189 xuống −0,188. Tương quan hạng Spearman giữa hai cách xếp theo ΔEH là 0,042. Với recall là −0,074 và accuracy gần 0. Tỷ lệ qua khi đổi nhiễu vị trí trên 404 chỉ tương quan hạng 0,172 với ΔEH trên hai seed còn lại. Các bản liên quan chặt và đều đã được chọn trên 404 nên chỉ diễn giải mô tả.

## Quyết định

| Nhóm seed | A3 | Recall > TLC10 | EH > EGI | Đủ ba | Hơn cả hai bản partner trên cả ba chỉ số |
|---|---:|---:|---:|---:|---:|
| 404 | 21 | 21 | 21 | 21 | 21 |
| 505 | 3 | 0 | 0 | 0 | 0 |
| 606 | 1 | 5 | 0 | 0 | 21 |
| 505 và 606 | 0 | 0 | 0 | 0 | 4 |
| Cả ba | 5 | 10 | 0 | 0 | 21 |

Không mở rộng lên sáu seed. Cả năm bản đạt A3 đều có recall thấp hơn TLC10. Nếu ưu tiên A3, Hist6 có ΔEH và recall cao nhất trong năm bản đó. Nếu ưu tiên khoảng cách tới EGI, giữ ExactStable8 để nghiên cứu nguyên nhân. Khi bỏ 404, chỉ Distinct90, Flat4, Flat6 và Light4 còn hơn RCD-05 và v2 trên cả ba ước lượng điểm. Không bản mới nào hơn SpreadFlatDrift về cả ba tiêu chí mục tiêu khi bỏ 404.

Hướng tiếp theo là kiểm tra khả năng dự báo **khối lượng đúng của từng nhóm** trước khi tối ưu thêm thời điểm. Có thể dùng các nhánh đã lưu để kiểm tra ngoài mẫu theo câu, đo riêng lỗi dự báo hit và lỗi gộp các biến thể của cùng đáp án. Một mô hình đại diện chưa dự báo được hai đại lượng đó sẽ tiếp tục nhận phần thưởng cho token lạ hoặc đáp án sai. Nếu thử tiếp thì giữ 404 làm bước lọc rẻ, dùng hai seed bổ sung để loại sớm, và dành câu chưa sử dụng cho kiểm định cuối. Không nên tiếp tục chọn trên ba seed này rồi trình bày như kết quả TEST.

## Tái lập

[Quy tắc và bộ giải](../leftloop/adaptive_opt_coverage.py) · [Sàng lọc](../leftloop/adaptive_opt_screen.py) · [Kiểm tra số và đối chứng](../leftloop/adaptive_edc_eval.py) · [So sánh từng cơ chế](../leftloop/adaptive_edc_select.py) · [Kiểm tra kết quả](../leftloop/adaptive_edc_summary.py)

Bản tóm tắt đã đối chiếu 630 khối 404 và 1.260 khối của 505, 606. Mỗi khối gồm tám lượt. Tổng 15.120 lượt ứng viên sinh trực tiếp trên A100. Không cộng thêm các nhánh 404 đã có từ trước vào số này. [Bảng 21 bản](edc_arms.csv), [đối chiếu partner](edc_partners.csv), [62 bản trên ba seed](edc_three.csv), [310 dòng trên năm cách gộp](edc_all.csv), [chẩn đoán theo câu](edc_diagnostics.csv), [dữ liệu từng câu](edc_prompts.csv). Nhãn current là 505 và 606. Khoảng tin cậy là bootstrap mô tả trên DEV, chưa điều chỉnh chọn lọc và so sánh nhiều lần.
