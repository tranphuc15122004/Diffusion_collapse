# Khi nào nên mở vị trí đầu tiên trong dLLM?

**Kết luận sau 10 vòng.** Giữ **SpreadFlatDrift** làm ứng viên nghiên cứu. Bản này hơn RCD-05 và v2 ở ba trung bình ngay cả khi loại seed chọn cấu hình. Chưa bản nào qua đủ A3, equal-hit so với EGI và recall so với TLC10 trên ba seed. Chưa chạy sáu seed. Nếu chỉ giữ các bản đạt A3 gộp, EOSDriftWide có recall cao nhất trong 12 bản adaptive.

[Bảng 25 phương pháp trên ba seed](adaptive_three.csv) · [Bảng tách seed, 125 dòng](adaptive_all.csv) · [Cấu hình cuối](adaptive3_locked.json) · [Luật dừng trực tuyến](../leftloop/adaptive_spread.py)

Đã xét 39.564 cấu hình trên seed 404 bằng dữ liệu nhánh sinh sẵn hoặc sinh bổ sung trên Colab. Nhiều cấu hình có hành vi giống nhau. Ba nhóm bốn bản được khóa và sinh lại trực tiếp trên cả ba seed. Đã đối chiếu 2.880 lượt tái lập 404 và sinh 5.760 lượt mới trên 505, 606. Các con số này không tính lượt đối chứng hoặc chi phí sinh dữ liệu nhánh. Chỉ dùng Colab A100 cho sinh mô hình và CPU Colab cho phân tích.

LLaDA-8B-Instruct, BF16, CoverageQA DEV đã dùng chọn cấu hình, 30 câu × 8 lượt mỗi seed, 64 vị trí và 32 lần gọi mô hình. Tất cả các bước t dưới đây đánh số từ 0. “Dừng” nghĩa là chốt thời điểm can thiệp vào thứ tự mở mask. Mỗi lượt vẫn chạy đủ 32 bước.

## Xuất phát từ phép kiểm tra ngoài seed 404

| Phương pháp | Seed | Acc % | Recall % | ΔEH vs EGI | ΔRecall vs TLC10 (điểm %) | Cận dưới ΔAcc vs Det (điểm %) |
|---|---|---:|---:|---:|---:|---:|
| DeferredLeft | 404 | 71,67 | 9,433 | +0,161 | +1,326 | −2,50 |
| DeferredLeft | 505, 606 | 68,75 | 7,789 | −0,236 | −0,480 | −5,21 |
| DeferredLeft | cả ba | 69,72 | 8,337 | −0,103 | +0,122 | −4,03 |
| DeferredLeft-M | 404 | 72,50 | 10,080 | +0,212 | +1,973 | −1,67 |
| DeferredLeft-M | 505, 606 | 67,29 | 7,508 | −0,204 | −0,760 | −8,54 |
| DeferredLeft-M | cả ba | 69,03 | 8,365 | −0,066 | +0,151 | −5,83 |

Ở ba seed, DeferredLeft-M nhỉnh hơn RCD-05 lần lượt 0,14 điểm accuracy, 0,56 điểm recall và 0,119 nhóm equal-hit. So với v2 các chênh lệch tương ứng là 1,94, 0,83 và 0,180. Nhưng trên 505 và 606, nó thấp hơn RCD-05 ở cả ba trung bình. Vì vậy việc thắng hai bản nội bộ trên số gộp không đủ để mở rộng. Xem thêm [phân tích DeferredLeft](deferred_three_seeds.md).

## Quy tắc và phạm vi bảo đảm

Ở bước t, dùng phân phối token của chính mô hình trước khi chọn vị trí. Giữ vị trí có độ tin cậy lớn nhất. Ta được phép thay vị trí thứ hai bằng vị trí 0 tối đa một lần, khi 0 còn mask và nằm ngoài hai vị trí dẫn đầu. Các lần còn lại theo thứ tự top-2 chuẩn. Phân phối token, số token mở mỗi bước và số lần gọi mô hình giữ nguyên. Mỗi lượt dùng cùng một quy tắc, không cần xem đáp án, nhóm hay các lượt khác.

Gọi p_t là phân phối sau nucleus tại vị trí 0, S_t là 31 ứng viên lexical còn lại sau khi loại ứng viên cao nhất khỏi top 32 lexical hiện tại. Với t ≥ 1, đặt

$$
D_t=\tfrac12\lVert p_t-p_{t-1}\rVert_1,\qquad
M_t=\sum_{v\in S_t}\min\{p_t(v),p_{t-1}(v)\}.
$$

**Bổ đề 1.** M_t là khối lượng chung lớn nhất của hai phân phối trên S_t. Thật vậy, mọi độ đo con bị chặn bởi cả hai đều bị chặn từng tọa độ bởi giá trị min, và chính giá trị min đạt cận. Tương đương, có thể ghép hai biến ngẫu nhiên sao cho xác suất chúng trùng nhau trong S_t bằng M_t, bằng cách đặt min lên đường chéo rồi ghép phần dư. Đây là tính chất của phân phối token. Nhiều token có thể chỉ cùng một đáp án.

Nếu phân phối kế tiếp q nằm trong quả cầu TV bán kính ρ quanh p_t thì

$$
\sum_{v\in S_t}\min\{p_{t-1}(v),p_t(v),q(v)\}\ge [M_t-\rho]_+ .
$$

Khối lượng mất nhiều nhất là tổng phần dương của p_t−q, đúng bằng TV. Chọn ρ = λD_t là giả thiết mô hình hóa độ trôi, cần kiểm tra thực nghiệm. Không có suy luận rằng D ở bước sau luôn giảm. Với s_t = [M_t−λD_t]_+, đặt g_t = 1−(1−s_t)^K. Trong K phép thử Bernoulli độc lập giả định có xác suất thành công s_t, g_t là xác suất có ít nhất một thành công. K là tham số trong công thức, không sinh thêm token. A_t = Σ_{i≤t} I_i g_i là kỳ vọng số bước có cơ hội như vậy nếu I_i là chỉ báo hợp lệ trên đường đi chưa can thiệp. Tính cộng kỳ vọng không yêu cầu các bước độc lập.

**Bổ đề 2.** Chọn ngân sách B < 1 và hàm F nhận giá trị từ 0 đến 1. Với h_t = min(1, s_t/c), đặt

$$
q_t=B I_t F(A_t)h_t,\qquad C_{-1}=0,\qquad
C_t=\max(C_{t-1},q_t),\qquad
z_t=\frac{C_t-C_{t-1}}{1-C_{t-1}}.
$$

Nếu chưa can thiệp, so một số đều độc lập với z_t. Các đại lượng trên đều biết được trước khi chọn vị trí, nên thời điểm đầu tiên thỏa điều kiện là một stopping time với thông tin tại bước t gồm cả số đều vừa rút. Điều kiện hóa trên toàn bộ nhiễu lấy mẫu token độc lập với nhiễu vị trí, xét đường đi khi chưa can thiệp. Khi đó xác suất sống sót đến hết t là tích các (1−z_i) bằng 1−C_t do triệt tiêu liên tiếp. Xác suất dừng tại t đúng bằng C_t−C_{t−1}. Đây cũng là luật của thời điểm đầu C_t vượt một ngưỡng đều duy nhất. C là dãy không giảm nhỏ nhất trội hơn mọi yêu cầu q theo từng bước. Một mục tiêu q lặp lại không tự tiêu thêm ngân sách, nhưng bằng chứng tích lũy A vẫn có thể làm q tăng.

Xác suất có can thiệp không vượt B. Với cùng nhiễu token, hai đầu ra khớp nếu không can thiệp, nên chênh lệch kỳ vọng của mọi điểm từng lượt nằm trong [0,1] có trị tuyệt đối tối đa B. Cận này rất lỏng. Nó không bảo đảm A3, recall, equal-hit, hay tính tối ưu của thời điểm dừng. Để kết luận về chất lượng cần đối chứng thực nghiệm.

## Sáu lượt sàng lọc seed 404

Lần đầu chỉ quan sát t=1…7 do giới hạn dữ liệu nhánh đã lưu. Không ép can thiệp ở bước cuối. Với mỗi lượt, trước lần đổi đầu tiên đường đi trùng Det, sau đó không được đổi nữa. Vì vậy chỉ cần tra nhánh đã sinh đúng thời điểm đó để tái dựng toàn bộ đầu ra. Đáp án chỉ được dùng sau khi đã quyết định thời điểm. Công thức kỳ vọng có điều kiện và equal-hit nằm trong [phân tích phân phối dừng](record_stopping.md).

| Họ quy tắc | Số bản | Đạt cả ba trên 404 | Còn đạt ΔRecall và ΔEH dương sau tích phân nhiễu vị trí |
|---|---:|---:|---:|
| Chuỗi ổn định và tổng khối lượng | 1.620 | 28 | 8 |
| Cập nhật dựa trên độ trôi và ba dự báo | 2.880 | 109 | 3 |
| Cơ hội tích lũy và cận theo TV | 4.320 | 155 | 12 |
| Ngưỡng trải đều | 3.456 | 39 | 9 |
| Hàm lũy thừa | 4.500 | 497 | 56 |
| Xác suất đủ số lần thành công | 2.700 | 32 | 0 |

Trong 19.476 cấu hình có 18.972 luật dừng khác nhau trên dữ liệu này. 860 bản qua tiêu chí quan sát, 88 còn dương cả hai chênh lệch kỳ vọng. Yêu cầu thêm không bước nào chiếm quá 80% số lần can thiệp kỳ vọng và ít nhất hai bước đạt 10% mỗi bước, còn 50 cấu hình với 48 luật. Mỗi luật được thử 2.048 lần lấy lại nhiễu vị trí trên cùng nhiễu token. Tỷ lệ qua được dùng để xếp hạng, không phải xác suất tổng quát hóa. Không bản nào trong 720 bản chờ một chuỗi bước ổn định qua đủ ba tiêu chí quan sát.

| Tên đã khóa | Quy tắc | Tỷ lệ qua khi đổi nhiễu vị trí |
|---|---|---:|
| ASMass | g = M/(M+peak), peak là xác suất lớn nhất trước nucleus, h=1, F=min(A/0,5,1)^4, B=0,6 | 13,82% |
| ASOpportunity | K=2, λ=0, c=0,5, F=1[A≥5], B=0,9 | 64,01% |
| ASDrift | K=4, λ=1, c=0,5, F=1[A≥5,5], B=0,9 | 38,77% |
| ASRamp | K=4, λ=1, c=0,4, F=clip((A−5,5)/0,5,0,1), B=0,9 | 33,45% |

Ba bản sau can thiệp chủ yếu ở t=6 và 7. Ngưỡng tích lũy lớn đặt ra thời điểm sớm nhất có thể, vì mỗi bước chỉ góp tối đa một đơn vị. Cần tách hiệu quả của tín hiệu thích nghi khỏi hiệu quả của việc đơn thuần chờ lâu. Không thể dùng các bản này để kết luận đã loại bỏ phụ thuộc vào cửa sổ tám bước.


## Thử bỏ giới hạn bước bằng một biến cố quan sát được

Trong 240 đường đi Det trên 404, cả 3.840 vị trí được mở trong 8 bước đầu là token kết thúc. Vị trí 0 được mở ở bước thứ 29, 31 hoặc 32 nếu đếm từ 1. Tại từng bước trong tám bước đầu chỉ có 30 bộ thống kê dự báo khác nhau cho 240 lượt. Điều này phù hợp với việc tám lượt của cùng câu có chung ngữ cảnh đến lúc ấy. Lập luận về nhiễu độc lập phải phân biệt nhiễu lấy mẫu với sự đa dạng của trạng thái.

Khi tắt riêng hành động t=7 trong DeferredLeft-M trên 505 và 606 bằng cách thay đúng những lượt đó bằng đường Det ghép cặp, recall giảm 1,150 điểm và ΔEH giảm 0,314 nhóm, nhưng accuracy tăng 2,708 điểm. Trong 178 can thiệp này có 15 lượt từ sai thành đúng, 28 từ đúng thành sai và 64 đổi nhóm trong khi vẫn đúng. Khoảng bootstrap 95% cho tác động của việc bật hành động này là [0,229, 2,003] điểm recall, [0,149, 0,495] nhóm equal-hit và [−7,708, 2,292] điểm accuracy. Phép so sánh có điều kiện trên các đường lấy mẫu đã quan sát. Nó tách tác động của hành động cuối khỏi hành động sớm, chưa cho thấy t=7 tốt nhất.

Vòng tiếp theo dùng điều kiện I_t chặt hơn. Mọi vị trí đã mở trước t đều phải thuộc tập token kết thúc của mô hình. Mở hết giai đoạn này mà không đủ bằng chứng thì giữ nguyên thứ tự. Điều kiện này chỉ dùng token đã có trước hành động. Không nhìn trước token sẽ được mở tại t.

Với g_t = 1−(1−M_t)^K, đặt τ là thời điểm đầu tiên tổng I_i g_i đạt d. Cơ hội duy nhất ở τ có thể được chấp nhận hoặc từ chối. Nếu không đạt thì τ = ∞. Thử K=1 với d thuộc {1,2,3,4,6,8}, và K=8 với d thuộc {4,8,12,16}. K=1 đo khối lượng tích lũy, K=8 đo cơ hội có ít nhất một mẫu được hỗ trợ trong tám phép thử giả định. d là siêu tham số và vẫn tạo cận dưới về số bước. Không có biến thời gian tuyệt đối trong chính sách, không mặc định phải hành động ở bất kỳ bước nào.

Tại τ, đo s = [M−λD]₊. Ngoài hai đối chứng tuyến tính và 1−(1−s)^k có nhân ngân sách B, xét mục tiêu

$$
J(z)=1-(1-sz)^k-k\ell z,\qquad 0\le z\le B.
$$

Hạng đầu là xác suất có ít nhất một dấu hiệu được hỗ trợ nếu k phép thử độc lập cùng có xác suất sz. Hạng hai tính chi phí trên số can thiệp kỳ vọng. Với k≥2 và ℓ>0, J′(z)=k[s(1−sz)^{k−1}−ℓ] và J″(z)=−k(k−1)s²(1−sz)^{k−2}≤0. Nghiệm tối ưu bằng 0 nếu s≤ℓ. Nếu s>ℓ, nghiệm là

$$
z^*=\min\{B, [1-(\ell/s)^{1/(k-1)}]/s\}.
$$

Nghiệm chính xác cho mục tiêu thay thế này. Sự kiện được hỗ trợ có thể vẫn tạo câu sai. Chi phí ℓ không phải ước lượng xác suất sai. Quy tắc không phải một lời giải tối ưu cho bài toán dừng theo accuracy. Tám lượt thực được sinh riêng, không có bước chọn đáp án giữa các phương pháp.

Kiểm tra số trên Colab gồm 2.000 bộ ba phân phối ngẫu nhiên thỏa bất đẳng thức TV, 960 luật dừng có sai số lớn nhất 5,6×10⁻¹⁷ khi đối chiếu tích xác suất sống sót, và 2.880 cấu hình tối ưu hóa với tám đầu vào mỗi bản. Không có điểm nào trong lưới 2.001 giá trị z đạt mục tiêu cao hơn nghiệm giải tích. Xem [mã kiểm tra](../leftloop/adaptive_check.py).

## Kết quả sinh trực tiếp sau khi khóa bốn cấu hình

Mỗi bản sinh lại 30 × 8 lượt seed 404, đối chiếu đủ token, thứ tự, văn bản, nhóm và thời điểm can thiệp trước khi chạy 505 và 606. Cả 960 lượt kiểm tra khớp. Trên hai seed sau có thêm 1.920 lượt sinh cho bốn bản. Det khớp ở từng câu. Khi gom các hàng đầu vào trùng nhau để tiết kiệm tính toán, một batch dùng kích thước tùy ý đã lệch Det và bị bỏ. Sau đó dùng bội số của tám hàng, quay lại batch gốc nếu đối chứng lệch. Việc tái sử dụng kết quả forward chỉ xảy ra cho các hàng có toàn bộ token đầu vào giống hệt nhau trước khi rút nhiễu độc lập.

[So sánh theo seed và theo đối chứng](adaptive_comparisons.csv) · [Đối chứng thời điểm trên 404](adaptive_time_control.csv)

| Bản | Acc 3 seed % | Recall 3 seed % | Cận dưới ΔAcc | ΔRecall vs TLC10 | ΔEH vs EGI | ΔEH vs RCD-05 | ΔEH vs v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ASMass | 69,17 | 8,944 | −4,72 | +0,730 | −0,138 | +0,122 | +0,165 |
| ASOpportunity | 69,72 | 7,305 | −5,14 | −0,909 | −0,191 | −0,013 | +0,053 |
| ASDrift | 69,44 | 7,931 | −5,28 | −0,284 | −0,132 | +0,067 | +0,130 |
| ASRamp | 69,03 | 7,851 | −5,97 | −0,364 | −0,126 | +0,074 | +0,144 |

| Bản | Acc 505 và 606 % | Recall % | Cận dưới ΔAcc | ΔRecall vs TLC10 | ΔEH vs EGI | Sửa đúng / mất đúng / đổi nhóm đúng |
|---|---:|---:|---:|---:|---:|---:|
| ASMass | 68,13 | 8,854 | −6,46 | +0,586 | −0,219 | 13 / 24 / 57 |
| ASOpportunity | 68,75 | 6,579 | −6,67 | −1,690 | −0,290 | 17 / 25 / 56 |
| ASDrift | 68,33 | 7,257 | −7,08 | −1,011 | −0,210 | 17 / 27 / 66 |
| ASRamp | 67,92 | 7,285 | −7,71 | −0,983 | −0,195 | 17 / 29 / 69 |

A3 yêu cầu cận dưới 2,5% của ΔAcc so với Det ≥ −3 điểm và recall cao hơn Det. Hai tiêu chí khác đòi hỏi ΔEH so với EGI và ΔRecall so với TLC10 đều dương. Mỗi lần tính ΔEH chỉ so hai phương pháp, lấy số hit nhỏ hơn và tính kỳ vọng số nhóm đúng khi chọn không hoàn lại. Các ΔEH với hai đối chứng khác nhau không có tính bắc cầu. Trung bình theo seed trong từng câu, bootstrap ghép cặp 5.000 lần theo câu với seed 42. Các khoảng là mô tả trên DEV đã qua tìm kiếm, không hiệu chỉnh toàn bộ quá trình chọn cấu hình.

**Tín hiệu giữ được.** ASMass vượt recall của TLC10 trên 404, 505 và 606 lần lượt 1,016, 0,526 và 0,647 điểm. 322/406 hành động rơi vào t=1 hoặc 2. Trên 505 và 606, ΔRecall là +0,586 điểm với khoảng [−0,717, 1,938] và ΔEH là −0,219 nhóm [−0,366, −0,084]. Trên cả ba seed, ASMass có 1,767 nhóm đúng trung bình so với 1,700 của EGI. Kết quả đảo chiều khi ghép cùng số hit. Recall theo câu còn chia cho số nhóm chuẩn, nên vài nhóm trên câu có ít đáp án mang trọng số lớn. Lợi thế recall đơn lẻ chưa chứng minh đã giải quyết collapse trong các lượt đúng.

**Kiểm tra thích nghi.** Trên 404, lấy trung bình phân phối thời điểm dừng qua mọi câu và lượt, gồm cả xác suất không can thiệp. Dùng phân phối này làm đối chứng độc lập với câu hỏi. Phép tính tích phân chính xác trên các nhánh đã lưu. So với đối chứng, ASMass, ASOpportunity, ASDrift và ASRamp tăng ΔEH lần lượt 0,037, 0,124, 0,046 và 0,080 nhóm. Cả bốn khoảng bootstrap đều chứa 0. Ưu thế của ASOpportunity trên 404 không lặp lại trên hai seed sau. Đổi nhiễu vị trí trong khi cố định nhiễu token đánh giá được một phần độ nhạy, chưa dự báo được độ bền khi đổi cả seed. Không mở rộng bốn bản này lên sáu seed.

## Hai vòng dùng điều kiện EOS thay mốc thời gian

Trên ba seed, Det mở 11.520/11.520 token kết thúc trong tám bước đầu. Trong từng seed, token đầu tiên ngoài tập này sớm nhất xuất hiện ở bước thứ 29. Kết quả mô tả lịch mở mask trên bộ câu hỏi ngắn và chiều dài 64 hiện tại. Nó không cho thấy mô hình đã dừng sinh, và không đủ để kết luận EOS là nguyên nhân duy nhất gây lặp.

- Vòng 7 áp dụng một lần kiểm tra tại thời điểm vượt ngưỡng tích lũy. Có 4.080 cấu hình trên mười mức kết hợp K và d.
- Vòng 8 áp dụng cùng một quy tắc khi tích lũy vượt các mức trong một dãy. K=1 dùng các mức 1, 2, 3, 4, 6, 8. K=8 dùng 4, 8, 12, 16. Ở mức a vừa vượt, nhân mục tiêu xác suất với min(1,a/d)^p rồi cập nhật C theo Bổ đề 2. Bằng chứng có thể yếu ở lần vượt đầu rồi mạnh lên. Nếu đã can thiệp một lần thì không can thiệp thêm. Có 2.592 cấu hình.

Với mỗi lần sinh, mười nhánh được tính bằng cách buộc hành động ở thời điểm vượt ngưỡng tương ứng, nếu tồn tại. Một quy tắc phải tự quyết từ thống kê trước hành động, sau đó mới truy xuất nhánh để chấm. Nếu hai ngưỡng rơi vào cùng thời điểm thì chúng cho cùng nhánh. Mọi lượt không hành động khớp Det. Đối chiếu cả token, thứ tự, nhóm và văn bản với dữ liệu cũ khi nhánh nằm trong tám bước đầu. Trong lần chạy thử đầu, 7 lượt trên một câu chỉ lệch thứ tự mở mask. Bỏ toàn bộ lần thử đó, chạy lại từ đầu với từng forward đúng 8 hàng và kiểm tra trước lúc lưu. Tệp thô có hậu tố precheck bị loại khỏi kết quả. Việc tiền tính nhánh chỉ dùng trong thí nghiệm DEV. Decoder được chọn chạy trực tuyến một đường duy nhất.

Điều kiện đưa lên ba seed gồm vượt đủ ba tiêu chí quan sát trên 404, ΔEH và ΔRecall kỳ vọng vẫn dương sau khi tích phân nhiễu vị trí và không bước nào chiếm trên 80% khối lượng dừng có điều kiện đã can thiệp. Các bản đạt điều kiện được xếp hạng theo độ bền với nhiễu vị trí trong nhóm rút gọn. Hai seed bổ sung đã được xem ở các vòng trước, do đó mọi so sánh ở đây đều thuộc DEV.

## Vòng 9. Phân biệt thời điểm có cơ hội và rủi ro khi chấp nhận

[Thống kê sàng lọc](eos_counts.csv) · [Thí nghiệm ép mở tại từng ngưỡng](eos_clocks.csv) · [Đối chứng có cùng số can thiệp kỳ vọng](eos_controls.csv) · [Các thay đổi bị chặn](eos_rejected.csv)

Vòng 7 có 4 bản qua tiêu chí quan sát và vòng 8 có 12. Trong số này, ΔEH kỳ vọng tốt nhất của từng vòng là −0,019 và −0,056. Không đưa bản nào lên ba seed. Nhánh ép mở với K=1, d=4 có thời điểm trung vị t=10 và 152/208 hành động sau t=7, đạt 70,00% accuracy, 9,576% recall, ΔEH +0,186. Ở cùng K khi d tăng lên 6, trung vị t=13, accuracy còn 67,92%, recall 7,359% và ΔEH −0,032. Trong khi đó K=8, d=12 cũng có trung vị t=13 nhưng đạt 70,83%, 9,157% và +0,171. Vậy chỉ báo cáo trung vị thời điểm sẽ bỏ qua việc câu nào thực sự được can thiệp và thời điểm riêng của từng câu. Các nhánh này chỉ dùng thăm dò và chưa qua toàn bộ tiêu chí.

Ở τ, đặt z₀ = B min(1,[M−λD]₊/c). Xét hai đại lượng r có cách kiểm chứng trực tiếp.

1. **Độ trôi** r = D. So sánh hai phân phối chung trên quyết định từ chối hoặc token được lấy. Cả hai từ chối với xác suất 1−z, nhánh còn lại lấy từ p_t hoặc p_{t−1}. Khoảng cách TV bằng chính xác zD do phần từ chối trùng nhau và phần còn lại được nhân z. Điều này giữ z cố định giữa hai luật, không phải cận TV của toàn bộ decoder khi đổi đầu vào.
2. **Độ phân tán quanh mode** r = 1−peak. Peak lấy từ softmax trước nucleus ở vị trí 0, cùng nhiệt độ 0,6. Nucleus giữ token có xác suất cao nhất và chuẩn hóa lại, nên xác suất sau nucleus của token này ít nhất bằng peak. Với nhiễu vị trí độc lập nhiễu lấy token, xác suất vừa can thiệp vừa rút token khác mode không vượt z(1−peak). Đây không phải cận xác suất trả lời sai.

Với ngân sách ε, luật cứng chỉ chấp nhận mức đề xuất z₀ nếu z₀ r ≤ ε, nếu vượt thì bỏ qua. Luật mềm chiếu z₀ lên khoảng khả thi, z = min(z₀, ε/r) với r=0 giữ z₀. Cả hai thỏa zr ≤ ε. Vế cứng là lựa chọn lớn nhất trong tập {0,z₀} thỏa ràng buộc, vế mềm là lựa chọn lớn nhất trong [0,z₀]. Ràng buộc này chỉ kiểm soát rủi ro cục bộ đã định nghĩa. Chưa có định lý chứng minh nó bảo toàn accuracy hoặc tăng số nhóm đúng.

Tìm kiếm trên bốn cặp (K,d) được chọn từ vòng 7 và 8, gồm (1,4), (1,8), (8,8), (8,12). Trong 9.216 cấu hình, 153 vượt tiêu chí quan sát, 112 qua kiểm tra bổ sung, có 91 luật khác nhau trên mẫu. Xếp hạng bằng 2.048 lần thay nhiễu vị trí cho 48 bản rút gọn. Bốn bản dưới đây dùng luật cứng và B=0,9. Mỗi cặp đại diện có thêm một biến thể để kiểm tra độ nhạy. Mọi ngưỡng đều là siêu tham số tìm trên DEV.

| Tên | K | d | r | ε | c | λ | Acc 404 % | Recall 404 % | ΔEH 404 | Tỷ lệ qua khi đổi nhiễu vị trí |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| EOSPeak | 8 | 12 | 1−peak | 0,60 | 0,10 | 0 | 72,50 | 8,651 | +0,085 | 91,80% |
| EOSPeakTV | 8 | 12 | 1−peak | 0,60 | 0,10 | 1 | 72,92 | 8,651 | +0,073 | 90,63% |
| EOSDrift | 1 | 4 | D | 0,04 | 0,10 | 0 | 72,08 | 9,174 | +0,029 | 81,98% |
| EOSDriftWide | 1 | 4 | D | 0,05 | 0,25 | 0 | 72,50 | 9,255 | +0,047 | 81,15% |

**Phép tách tác động trên 404.** Dùng cùng quy tắc xác định τ, sau đó đối chiếu ba lựa chọn tại τ gồm bỏ ràng buộc, chiếu mềm và xác suất hằng khớp tổng số can thiệp kỳ vọng. EOSDriftWide tăng accuracy kỳ vọng 1,875 điểm so với bỏ ràng buộc, đồng thời giảm 0,115 điểm recall và 0,083 nhóm equal-hit. Trên các nhánh đã lưu, nó chặn kỳ vọng 4,5 lượt mất đúng và 9 lượt chuyển giữa hai nhóm đúng. So với xác suất hằng, nó tăng 1,902 điểm accuracy, 0,508 điểm recall và 0,029 nhóm equal-hit. Khoảng bootstrap của chênh lệch equal-hit là [−0,063, 0,112]. Chặn rủi ro là cơ chế bảo vệ accuracy đáng kiểm tra, còn lợi ích equal-hit của việc ưu tiên đúng câu vẫn chưa chắc chắn.

### Xác nhận trực tiếp trên ba seed

[So sánh ghép cặp](eos_comparisons.csv) · [Tần suất can thiệp](eos_effects.csv) · [Xác suất theo câu](admission.csv) · [Phân rã số nhóm và recall](decomposition.csv)

Toàn bộ 960 lượt sinh lại trên 404 của vòng 9 khớp với nhánh đã lưu, bao gồm thời điểm, thứ tự, token, văn bản và nhóm. Trên hai seed bổ sung có 1.920 lượt. Mỗi nhánh dùng đúng tám hàng cho một lần forward vật lý, có thể tái sử dụng logits cho đầu vào giống hệt nhau. Mỗi quỹ đạo có 32 bước denoise. Không dùng thời gian chạy gộp để tuyên bố tăng tốc thuật toán.

| Bản | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall vs TLC10 | ΔEH vs EGI | ΔEH vs RCD-05 | ΔEH vs v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| EOSPeak | 71,94 | 7,561 | −2,50 | −0,653 | −0,206 | −0,032 | +0,027 |
| EOSPeakTV | 72,22 | 7,534 | −2,08 | −0,680 | −0,216 | −0,042 | +0,015 |
| EOSDrift | 71,11 | 7,733 | −1,53 | −0,481 | −0,222 | −0,060 | −0,007 |
| EOSDriftWide | 71,39 | 7,787 | −2,08 | −0,427 | −0,214 | −0,042 | +0,010 |

Bốn bản đều đạt A3 trên ba seed gộp. Chỉ EOSDrift đạt A3 trên cả ba seed khi xét từng seed riêng. Không bản nào hơn EGI về equal-hit hoặc hơn TLC10 về recall trên 505 hay 606. Vì thế chưa có cơ sở chạy sáu seed.

| EOSDriftWide | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall vs TLC10 | ΔEH vs EGI |
|---|---:|---:|---:|---:|---:|
| 404 | 72,50 | 9,255 | −1,67 | +1,148 | +0,047 |
| 505 | 70,00 | 6,810 | −3,33 | −1,632 | −0,394 |
| 606 | 71,67 | 7,298 | −2,08 | −0,797 | −0,297 |
| 505, 606 | 70,83 | 7,054 | −2,29 | −1,215 | −0,345 |

So với Det trên ba seed, EOSDriftWide tăng 0,83 điểm accuracy [−2,08, 3,89], 2,033 điểm recall [1,034, 3,106] và 0,331 nhóm equal-hit [0,146, 0,545]. So với RCD-05, accuracy tăng 2,50 điểm, recall giảm 0,014 điểm và equal-hit giảm 0,042 nhóm. So với v2, ba chênh lệch là +4,31 điểm, +0,252 điểm và +0,010 nhóm. Khoảng ΔEH so với v2 [−0,122, 0,144] chưa cho phép khẳng định thắng. So với EGI, ΔEH là −0,214 [−0,416, −0,041]. So với TLC10, ΔRecall là −0,427 [−1,560, 0,548]. Không thể gộp hai đối chứng cuối thành một đường chuẩn duy nhất.

**Thích nghi giữa câu và thích nghi giữa lượt.** Với mỗi bản trong bốn bản ở vòng 9, mỗi câu đều có cùng xác suất chấp nhận cuối cùng ở cả 8 lượt × 3 seed, sai số tối đa cho phép 10⁻⁸. Đây là tính chất đo trên DEV. Số đều để quyết định có can thiệp vẫn riêng cho từng lượt. EOSDriftWide can thiệp 406/720 lượt từ t=6 đến t=30, trong đó chỉ 68 lần ở t=7. Phụ thuộc mốc 7 đã được loại bỏ, nhưng bản thân việc đổi thời điểm giữa các câu chưa đủ đa dạng hóa trong từng câu.

**Phân rã equal-hit.** Với số nhóm đúng G, số hit H và số nhóm chuẩn N, đặt m=min(H_A,H_B). Nếu một nhóm g có n_g hit thì U(m) là tổng trên các nhóm của 1−C(H−n_g,m)/C(H,m) với giá trị 0 khi m=0. Đẳng thức từng câu là

$$
\Delta G=[U_A(m)-U_B(m)]+[(G_A-U_A(m))-(G_B-U_B(m))].
$$

Chia từng vế cho N trước khi lấy trung bình để phân rã recall. Hai hạng là chênh lệch khi khớp số hit và phần còn lại do giảm số hit để so sánh. Đây là đẳng thức kế toán trên kết quả quan sát. Cả hai hạng phải dùng chung một đối chứng. Trên ba seed, ASMass hơn EGI 0,893 điểm recall, gồm +1,557 điểm liên quan đến phần hit chênh lệch và −0,664 điểm khi khớp hit. EOSDriftWide kém EGI 0,264 điểm, gồm +0,691 và −0,955. Các bản tăng accuracy có thể tìm thêm nhóm nhờ nhiều lượt đúng, ngay cả khi mức lặp trong những lượt đúng còn cao.

## Vòng 10. Phân tán thời điểm giữa các lượt của cùng câu

Mỗi lượt dùng một đồng hồ A duy nhất và các mức a_j đã sắp tăng dần. Đặt w_j tỉ lệ với exp(βj) trên các mức còn xét và chuẩn hóa tổng bằng 1. Khi vượt mức j, tăng C thêm w_j q_j, trong đó q_j là mức chấp nhận dựa trên hỗ trợ và điều kiện rủi ro lúc đó. Dùng xác suất có điều kiện trong Bổ đề 2. Tổng khối lượng không vượt B vì q_j ≤ B và mỗi mức chỉ vượt một lần. Lượt không đủ điều kiện không vay ngân sách của mức sau. Với mỗi cơ hội, xác suất điều kiện không vượt q_j vì 1−C trước đó ít nhất bằng tổng trọng số còn lại. Bởi vậy cận rủi ro cục bộ vẫn đúng. Quy tắc không đụng đến nhiệt độ, luật token hoặc các lượt khác.

Trong 4.200 cấu hình, 77 qua tiêu chí quan sát, 4 còn qua tiêu chí kỳ vọng và độ tập trung. Cả bốn dùng K=8, từ mức 8 đến 12 và 16. Hai bản có β=−1, hai bản β=−0,5. Bản không chặn dùng B=0,90, bản chặn theo TV dùng B=0,98 và ε=0,10. Do khác cả B, không dùng chênh lệch giữa chúng để quy kết hiệu ứng riêng của TV. Tỷ lệ qua trên 2.048 lần đổi nhiễu vị trí chỉ 3,86–4,44%. Vẫn xác nhận bốn bản theo quy tắc sàng lọc như các vòng trước. Xem [dữ liệu sàng lọc](spread_screen.csv).

### Mệnh đề về độ phủ khi phân tán thời điểm

Giữ cố định câu hỏi. Ký hiệu T là thời điểm thực sự mở vị trí 0 do chính sách can thiệp, thêm một giá trị rỗng nếu không có hành động. Với một lượt, cho π_t = Pr(T=t) và p_{tg}=Pr(đúng nhóm g | T=t). Chỉ cần xét các t có π_t>0. Phân biệt hai cách ghép xác suất trong phép phân tích.

- Decoder thực dùng 8 lượt độc lập. Xác suất biên của nhóm g là p̄_g = Σ_t π_t p_{tg}.
- Đối chứng toán học dùng một thời điểm có cùng phân phối π rồi lấy 8 đáp án độc lập có điều kiện trên thời điểm đó. Đối chứng này tạo phụ thuộc giữa các lượt, nên chỉ dùng để tách cơ chế, không xếp vào bảng benchmark hay triển khai.

Hai cách có cùng phân phối một lượt nên cùng accuracy kỳ vọng. Với f(x)=1−(1−x)^8 thì

$$
E[G_{\mathrm{ind}}]-E[G_{\mathrm{sync}}]
=\sum_g\left[f(\bar p_g)-\sum_t\pi_t f(p_{tg})\right]\ge 0.
$$

Từng nhóm đóng góp xác suất nó xuất hiện ít nhất một lần. Bất đẳng thức Jensen áp dụng vì f″(x)=−56(1−x)^6≤0. Cận chặt hơn của độ tăng là tổng trên g của 28(1−max_t p_{tg})^6 Var_π(p_{Tg}), từ cận dưới của −f″ trên bao lồi các p_{tg}. Chia cho số nhóm chuẩn nhận kết quả tương ứng cho recall. Dấu dương nghiêm ngặt khi có nhóm với xác suất thay đổi theo thời điểm trên miền xác suất dương. Nếu mọi thời điểm đều dẫn đến cùng phân phối nhóm, việc đổi thời điểm không giúp ích.

Mệnh đề không bảo đảm hơn thời điểm cố định tốt nhất, không bảo đảm hơn Det, EGI hoặc TLC10. Với equal-hit, nếu xác suất trả lời đúng h_t khác nhau thì trọng số thời điểm trong các lượt đúng thay đổi theo số hit. Không thể chuyển nguyên kết luận Jensen sang ΔEH. Trường hợp h_t = h > 0 không đổi thì với m hit ấn định, ta áp dụng cùng lập luận cho 1−(1−x)^m và p_{tg}/h. Không giả định điều kiện này đúng trên LLaDA.

**Kiểm tra hữu hạn trên 404.** Dùng [mã tích phân](../leftloop/adaptive_clock_control.py) để so hai cách rút thời điểm trên cùng các nhánh token đã lưu. Kiểm tra đủ 240 luật dừng cho từng bản. Phân phối thời điểm của tám lượt khớp trong cả 30 câu ở cả bốn bản. Ở đối chứng đồng bộ, chia [0,1] tại mọi điểm nhảy của CDF và tính chính xác kết quả từng khoảng khi dùng cùng một số đều. Ở bản độc lập, tích phân theo xác suất nhánh riêng của từng lượt. Mỗi lượt vẫn giữ nguyên xác suất biên cho từng nhánh. Đây là phép tính có điều kiện trên nhiễu token đã lưu. Do các lượt trên băng nhiễu cố định không còn đồng phân phối, bất đẳng thức quần thể không mặc nhiên đúng trên băng này.

| Bản | Xác suất hai lượt trùng thời điểm kể cả cùng không đổi | Tăng Recall (điểm %) | Thay đổi của ΔEH vs EGI |
|---|---:|---:|---:|
| Spread | 0,464 | +0,446 [0,152, 0,908] | +0,035 [0,009, 0,065] |
| SpreadDrift | 0,525 | +0,422 [0,112, 0,874] | +0,028 [−0,0004, 0,058] |
| SpreadFlat | 0,377 | +0,486 [0,163, 0,972] | +0,040 [0,011, 0,071] |
| SpreadFlatDrift | 0,421 | +0,541 [0,172, 1,051] | +0,034 [−0,00002, 0,069] |

[Chi tiết số liệu](spread_clock.csv). Cột EH là chênh lệch giữa hai giá trị ΔEH cùng tham chiếu EGI, không phải ΔEH ghép cặp trực tiếp giữa hai cách rút thời điểm. Sai số chênh lệch accuracy kỳ vọng dưới 10⁻¹² điểm. Mọi cấu hình đều từng được chọn trên 404. Các khoảng mô tả độ nhạy theo câu, không phải kiểm định hậu chọn.

### Xác nhận vòng 10 và lựa chọn cuối

[So sánh ghép cặp](spread_comparisons.csv) · [Hành động theo thời điểm](spread_effects.csv)

| Bản | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall vs TLC10 | ΔEH vs EGI | ΔEH vs RCD-05 | ΔEH vs v2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Spread | 69,44 | 8,457 | −5,56 | +0,242 | −0,057 | +0,200 | +0,262 |
| SpreadDrift | 70,00 | 8,268 | −5,00 | +0,053 | −0,112 | +0,078 | +0,154 |
| SpreadFlat | 70,00 | 8,370 | −5,70 | +0,155 | −0,065 | +0,173 | +0,239 |
| SpreadFlatDrift | 70,42 | 8,552 | −4,44 | +0,337 | −0,091 | +0,131 | +0,187 |

| SpreadFlatDrift | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall vs TLC10 | ΔEH vs EGI |
|---|---:|---:|---:|---:|---:|
| 404 | 71,67 | 9,107 | −2,92 | +1,000 | +0,028 |
| 505 | 68,33 | 7,999 | −7,08 | −0,443 | −0,226 |
| 606 | 71,25 | 8,549 | −5,42 | +0,454 | −0,075 |
| 505 và 606 | 69,79 | 8,274 | −6,04 | +0,006 | −0,151 |

**Tại sao giữ bản này.** Trong bốn bản vòng 10, chỉ SpreadFlatDrift hơn cả RCD-05 và v2 ở cả ba chỉ số trung bình khi loại 404. Với 505 và 606, nó nhỉnh hơn RCD-05 lần lượt 1,46 điểm accuracy, 0,358 điểm recall và 0,116 nhóm equal-hit, hơn v2 tương ứng 3,33 điểm, 0,536 điểm và 0,127 nhóm. Trên 505 riêng, cả ba chênh lệch so với RCD-05 đều âm. Đây là ứng viên tiếp tục phát triển, chưa phải bằng chứng thắng ổn định.

**Công thức triển khai.** Khi tiền tố đã mở chỉ toàn token kết thúc, cộng 1−(1−M)⁸ vào đồng hồ ở mỗi bước hợp lệ. Tại lần vượt mỗi mức 8, 12, 16, đặt q = 0,98 min(1,M/0,10). Nếu qD > 0,10 thì bỏ qua cơ hội. Nếu hợp lệ, cộng w_j q vào C, với w tỉ lệ với (1, exp(−0,5), exp(−1)). Rút theo xác suất có điều kiện của Bổ đề 2. Lần đầu chấp nhận thì giữ vị trí dẫn đầu, thay vị trí thứ hai bằng vị trí 0 và từ đó tiếp tục theo Det. Nếu không chấp nhận lần nào, đường sinh khớp Det. Ba con số 8, 12, 16 là mức bằng chứng tích lũy. Chúng được chọn trên DEV, không phải các bước denoise cố định hoặc hằng số tối ưu lý thuyết. Trong 720 lượt, có 572 lần đổi, rải từ t=9 đến t=27, không có lần nào ở t=7.

**Đánh đổi so với các đối chứng.** So với Det, SpreadFlatDrift thêm 30 lượt đúng, mất 31 lượt đúng và đổi nhóm ở 160 lượt vẫn đúng. Số nhóm trung bình tăng từ 1,211 lên 1,811. Tỷ lệ có từ hai hit nhưng chỉ một nhóm giảm từ 42,22% xuống 23,33%, còn EGI đạt 18,89%. ΔAcc so Det là −0,139 điểm [−4,444, 4,583], nên cận dưới còn thiếu 1,444 điểm để đạt A3. ΔRecall so TLC10 là +0,337 [−0,735, 1,415] điểm, ΔEH so EGI là −0,091 [−0,231, 0,049] nhóm. So với RCD-05, ΔEH +0,131 [−0,027, 0,314]. So với v2, ΔEH +0,187 [0,022, 0,389]. Các khoảng chưa hiệu chỉnh lựa chọn. Trên hai seed bổ sung, +0,006 điểm recall so TLC10 gần như hòa. Không có đủ bằng chứng để tuyên bố qua cả ba mục tiêu.

**Điểm có thể viết.** Phân tích riêng ba yếu tố. Đầu tiên là trạng thái chung khi dLLM liên tục mở token kết thúc. Thứ hai là lợi ích phủ nhóm của việc phân tán thời điểm khi giữ luật biên cố định. Thứ ba là chênh lệch giữa tăng số nhóm nhờ nhiều hit và giảm lặp trong các hit. Thí nghiệm hiện tại hỗ trợ nghiên cứu cơ chế trên CoverageQA DEV với một mô hình, một chiều dài và một lịch mở mask. Chưa có chứng nhận tính mới, chưa kiểm tra dữ liệu chưa dùng, chưa có cơ sở suy rộng ra mọi dLLM. Một kiểm tra quan trọng tiếp theo là giữ cố định luật, đổi chiều dài hoặc lịch mở mask, đo tỷ lệ chỉ có EOS trước khi hành động, đối chiếu đồng hồ thích nghi với đối chứng khớp phân phối thời điểm trên các câu chưa dùng để chọn ngưỡng.

## Tái lập và kiểm tra

Tệp [cấu hình 1](adaptive1_locked.json), [cấu hình 2](adaptive2_locked.json), [cấu hình 3](adaptive3_locked.json) ghi lại chính xác các bản chuyển lên ba seed. Các bước sau dùng cùng môi trường Colab đã phục hồi dữ liệu nhánh, checkpoint mô hình, dữ liệu DEV và đối chứng trong /content/pac18. Không chạy các lệnh sinh trong một thư mục đã có kết quả dùng phiên bản mã khác. Chương trình kiểm tra phiên bản và dừng khi không khớp.

- [Quy tắc tích lũy](../leftloop/adaptive.py), [ngưỡng EOS](../leftloop/adaptive_eos.py), [nhiều ngưỡng](../leftloop/adaptive_records.py) và [phân tán thời điểm](../leftloop/adaptive_spread.py) định nghĩa chính sách. [Trình chạy A100](../leftloop/adaptive_gpu.py) nhận tên giai đoạn và cấu hình. [Tối ưu forward](../leftloop/adaptive_compact.py) dùng batch vật lý 8 cho bản cuối.
- Vòng 1–6 dùng scripts/adaptive_screen.sh, adaptive_rank.sh và adaptive_lock.sh. Vòng 7–8 dùng scripts/adaptive_confirm.sh eos404 rồi scripts/adaptive_eos.sh. Vòng 9 dùng scripts/adaptive_guard.sh và vòng 10 dùng scripts/adaptive_spread.sh. Chỉ số cấu hình khi khóa vòng 9 cộng 100000, vòng 10 cộng 200000 để phân biệt các bảng.
- [Kiểm tra ghép cặp](../leftloop/audit.py) và [tính lại bảng từ dữ liệu gốc](../leftloop/adaptive_report.py) đối chiếu 25 phương pháp × 5 cách gộp seed. scripts/adaptive_report.sh tải bảng về. Nhãn current là 505 và 606. Nhãn three gồm cả 404. Các cột accuracy và recall dùng %, chênh lệch dùng điểm phần trăm, các cột dEH dùng số nhóm đúng kỳ vọng.
