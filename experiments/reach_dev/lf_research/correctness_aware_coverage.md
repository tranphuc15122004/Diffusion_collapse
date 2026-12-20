# Correctness-aware Expected Distinct Coverage trên LLaDA

**Kết quả chính.** GuardFloor là bản duy nhất trong 22 bản đạt cả ba ngưỡng trên ba seed. Trên sáu seed, ΔEH với EGI +0,037 nhóm và ΔRecall với TLC10 +0,040 điểm phần trăm. Cận dưới ΔAccuracy với Det −4,167 điểm nên trượt A3. Bỏ seed chọn cấu hình, hai lợi thế đầu đều đổi dấu. Xem [kết quả sáu seed](ca_six_results.csv) và phần 7 trước khi dùng các số liệu thăm dò.

## Câu hỏi và cách kiểm tra

[EDC trước đó](expected_distinct_coverage.md) dùng độ phủ token làm đại diện cho độ phủ nhóm đáp án. Trên ba seed, cả 21 bản đều thua EGI về equal-hit. Vòng này hỏi liệu có thể dành nhiều xác suất hơn cho **những token có khả năng dẫn đến một nhóm đúng chưa được phủ**, với cùng chi phí sinh.

Giữ nguyên LLaDA-8B-Instruct BF16 trên Colab A100, revision 08b83a6feb34df1a6011b80c3c00c7563e963b07. CoverageQA DEV gồm 30 câu đã dùng, 8 lượt độc lập mỗi câu và seed, 64 vị trí, 32 bước, nhiệt độ 0,6 và top-p 0,95. Chỉ được thay vị trí mở thứ hai bằng vị trí 0 tối đa một lần. Mỗi lượt dùng một luật duy nhất và lịch sử của chính nó. Luật không xem token sắp rút, đáp án hay các lượt khác. Các lần chạy dùng chung nhiễu để so sánh ghép cặp. Việc gộp các hàng đầu vào giống nhau trong một batch chỉ tiết kiệm lượt tính, sau đó khôi phục chỉ mục trước khi chọn vị trí và lấy mẫu token.

- A3 đòi hỏi cận dưới 95% của chênh lệch accuracy so với Det đạt ít nhất −3 điểm phần trăm và recall cao hơn Det.
- Hai tiêu chí còn lại là recall cao hơn TLC10 và equal-hit cao hơn EGI. Đều so bằng ước lượng điểm. Khoảng tin cậy cho biết độ bất định.
- Khóa cấu hình trên 404. Đối chiếu trực tiếp lại toàn bộ 404 trước khi sinh 505 và 606. Khi phân tích, lấy trung bình các seed trong từng câu rồi bootstrap ghép cặp 5.000 lần trên 30 câu. Báo riêng 505 và 606 gộp để thấy ảnh hưởng của chọn trên 404. Các seed này từng được dùng trong dự án. Kết quả chỉ có ý nghĩa thăm dò trên DEV.

## 1. Hai phân phối phải tách riêng

Với lịch sử trước lúc chọn vị trí, đặt $p_t(v)$ là xác suất token đầu $v$ khi can thiệp ở $t$, $r_t(v)$ là xác suất cuối cùng trả lời đúng nếu đã mở $v$ ở bước đó và $K_t(g\mid v,\mathrm{hit})$ là xác suất thuộc nhóm đúng $g$ khi đã đúng. Theo quy tắc xác suất toàn phần,

$$
q_t^*(g)=\sum_v p_t(v)r_t(v)K_t(g\mid v,\mathrm{hit}),\qquad
h_t^*=\sum_g q_t^*(g),\qquad \pi_t^*=q_t^*/h_t^*.
$$

Với $m$ lượt i.i.d., tổng xác suất xuất hiện của từng nhóm cho ta

$$
U_m(q)=\sum_g[1-(1-q_g)^m],\qquad F_m(q)=U_m(q)/m.
$$

Dùng $q$ cho $m$ lượt thử kể cả thất bại. Dùng $\pi$ cho $m$ lượt đã đúng nếu $h>0$. Với các lượt có phân phối khác nhau nhưng độc lập, thay $(1-q_g)^m$ bằng $\prod_i(1-q_{ig})$. Đây là lý do công thức trên cho một dự báo chung chỉ là mục tiêu thay thế khi phân phối khác nhau. Với $q=h\pi$, đạo hàm của $F_m$ theo $h$ là $\sum_g\pi_g(1-h\pi_g)^{m-1}\ge 0$. Do đó độ phủ chung có thể tăng hoàn toàn nhờ tăng xác suất đúng, dù độ đa dạng trong các hit giữ nguyên.

Trên kết quả quan sát, với $H$ hit, số hit của nhóm $g$ là $c_g$, rút đều không hoàn lại $k=\min(H,H_{\rm ref})$ hit của mỗi bên. Hiệu giữa hai giá trị

$$
D(k)=\sum_{g:c_g>0}\left[1-\binom{H-c_g}{k}/\binom{H}{k}\right]
$$

là ΔEH. Quy ước $D(0)=0$. Mỗi cặp có $k$ riêng. Chênh lệch hai biên ΔEH so với EGI không thể dùng thay so sánh trực tiếp giữa hai phương pháp.

### Tín hiệu quan sát được

Dùng tối đa 32 ID lexical sau nucleus tại vị trí 0, căn theo ID qua các bước. Bỏ khối lượng thiếu khỏi điểm phủ. Chuẩn hóa xuống nếu sai số số học làm tổng vượt 1. Xấp xỉ bằng $\hat q_t(v)=p_t(v)s_t(v)^\gamma$, với $\gamma$ thuộc 0,25, 0,5 hoặc 1. Các chỉ số $s$ gồm xác suất hiện tại, min với bước trước (persist), min với trung bình lịch sử (floor), và trung bình nhân của hai xác suất tương đối so với đỉnh của từng dự báo hiện tại và lịch sử (consensus). Tại bước 0 dùng chính phân phối đầu. Không có mô hình phụ đã huấn luyện. $s^\gamma$ chưa được hiệu chuẩn thành xác suất đúng. ID cũng có thể tách hoặc gộp sai nhóm.

[Đo trên 7.136 nhánh hợp lệ của 404](ca_probe.csv) cho tỷ lệ đúng 69,31% và không có token đầu đã lấy mẫu nằm ngoài 32 ID được lưu trên những nhánh đó. AUC tính theo từng phân tầng có đủ cả hai nhãn rồi lấy trung bình. Cột thời điểm dùng $\sum_v p_t(v)s_t(v)$ để xếp các bước trong cùng câu và cùng chuỗi nhiễu. Các cột token đo điểm của token thực sự được rút, chỉ quan sát được sau quyết định. Brier dùng 5 fold tách theo câu, chia thập phân vị trên phần huấn luyện, làm trơn mỗi ô bằng 20 quan sát theo tỷ lệ nền. Giá trị nền 0,2436. Phép hiệu chuẩn này chỉ dùng cho chẩn đoán.

| Tín hiệu | AUC trong câu | AUC cùng câu và bước | AUC thời điểm | Brier ngoài fold |
|---|---:|---:|---:|---:|
| Xác suất | 0,750 | 0,681 | 0,555 | 0,2322 |
| Persist | 0,747 | 0,677 | 0,554 | 0,2281 |
| Floor | 0,725 | 0,649 | 0,536 | 0,2289 |
| Consensus | 0,696 | 0,651 | 0,559 | 0,2326 |

**Điểm yếu xuất hiện trước khi tối ưu.** Token đã được lấy mẫu mang thông tin về tính đúng. Trước khi rút token, khả năng xếp đúng thứ tự hai thời điểm chỉ nhỉnh hơn ngẫu nhiên. Các nhánh dùng chung câu và nhiễu nên 7.136 không phải số quan sát độc lập.

## 2. Luật mở vị trí và bảo đảm toán học

### Bài toán trên khối lượng đúng

Khi vị trí 0 đang bị che, nằm ngoài hai vị trí Det sắp mở và trước đó chỉ mở token kết thúc, từ $t=1$ cộng $1-(1-M_t)^8$ vào đồng hồ. $M_t$ là tổng min theo ID giữa xác suất hiện tại và bước trước trên hạng lexical 2 đến 32 hiện tại. Đây là thước đo cơ hội quan sát được tín hiệu khác đỉnh trong tám phép rút độc lập giả định. Không lấy mẫu thêm. Xét quyết định khi đồng hồ vượt một mức, chẳng hạn 6, 12, 20. Các mức, trọng số và ngân sách là siêu tham số DEV.

Trên quỹ đạo chưa can thiệp, gọi $x_s$ là xác suất biên cấp cho các cơ hội trước đó, $C=\sum_{s<t}x_s$. Lần đầu khóa $L=B\min(1,M_t/0.1)$, $B<1$. Đặt $R=L-C$, $a=w_j/\sum_{k\ge j}w_k$, $x_0=Ra$, $\alpha=\eta x_0(1-a)$. $A$ là dự báo lúc đầu hoặc trung bình các dự báo trước $t$. Dùng $q_s=\hat q_s$.

$$
Q(x)=\sum_{s<t}x_s q_s+(1-C-x)A+xq_t,\qquad
d=q_t-A,\quad b=\mathbf 1^\top d,\quad H(x)=\mathbf 1^\top Q(x).
$$

Khi $\alpha>0$ tối ưu

$$
J(x)=F_m(Q(x))+\lambda H(x)-\beta D_t x-\frac{(x-x_0)^2}{2\alpha},
\quad 0\le x\le R,\quad b(x-x_0)\ge-\delta.
$$

$D_t$ là TV giữa hai dự báo đầy đủ sau nucleus ở hai bước liền nhau. $\lambda$ là giá thưởng cho khối lượng dự báo đúng. $\delta$ là mức giảm cho phép so với lịch gốc tại cùng trạng thái. Thử riêng cơ chế thưởng mềm và giới hạn cứng. Nếu $\alpha=0$ dùng $x_0$. Trên cơ hội cuối, $a=1$ nên chi hết phần còn lại. Nếu quỹ đạo mất điều kiện sớm, phần dư thuộc quyết định không can thiệp.

Vì $\partial F_m/\partial Q_v=(1-Q_v)^{m-1}$ và Hessian chéo có phần tử $-(m-1)(1-Q_v)^{m-2}$, ta có

$$
-\big((m-1)\|d\|_2^2+1/\alpha\big)\le J''(x)\le-1/\alpha<0 .
$$

Miền khả thi $I$ là đoạn chứa $x_0$. Nghiệm duy nhất có thể tìm bằng 35 lần chia đôi đạo hàm đơn điệu rồi chiếu vào $I$. Bản nhanh lấy cực đại của cận dưới bậc hai tiếp xúc tại $x_0$,

$$
g=\langle (1-Q(x_0))^{m-1},d\rangle+\lambda b-\beta D_t,\qquad
x_{\rm MM}=\Pi_I\left[x_0+\frac{\alpha g}{1+\alpha(m-1)\|d\|_2^2}\right].
$$

Tích phân cận dưới của đạo hàm bậc hai cho $J(x)\ge J(x_0)+g(x-x_0)-[(m-1)\|d\|^2+1/\alpha]\,(x-x_0)^2/2$. Vì $x_0$ khả thi, $J(x_{\rm MM})\ge J(x_0)$. Dùng xác suất dừng có điều kiện $x/(1-C)$. Theo quy nạp xác suất sống sót giảm từ $1-C$ xuống $1-C-x$. Như vậy toàn bộ lịch nhất quán với một lần can thiệp, không lấy mẫu giữa các decoder.

**Phạm vi bảo đảm.** Nếu sai số tuyệt đối của từng dự báo khối lượng đúng hiện tại và chờ đều không quá $\epsilon$, sai số của $b$ không quá $2\epsilon$. Thay đổi khối lượng đúng thật trong phép so sánh cục bộ đó ít nhất $-\delta-2\epsilon|x-x_0|$. Chưa có cận $\epsilon$ thực nghiệm. Phương án chờ cũng có thể dự báo sai các cơ hội về sau. Không suy ra A3 so với Det, không bảo đảm EH hay tối ưu toàn quỹ đạo.

### Chuẩn hóa sau khi gộp xác suất dừng

Hai đối chứng tách $\hat q_t=\hat h_t\hat\pi_t$ thành (i) chỉ dùng $\hat\pi_t$ và (ii) chỉ dùng $\hat h_t$ nhân với phân phối lexical gốc đã chuẩn hóa. Khi $\hat h_t=0$, dùng phân phối lexical gốc cho đối chứng hình dạng nếu có khối lượng lexical. Chuẩn hóa trước khi gộp bỏ qua việc các thời điểm có xác suất đúng khác nhau. Để xử lý điểm này, xét tối ưu trực tiếp $F_m(Q(x)/H(x))$ với cùng giới hạn khối lượng.

Đặt $u=x-x_0$, $h_0=H(x_0)$, $\pi_0=Q(x_0)/h_0$. Khi $H$ dương trên $I$,

$$
z=\frac{u h_0}{h_0+bu},\qquad
\frac{dz}{dx}=\frac{h_0^2}{H(x)^2}>0,\qquad
\frac{Q(x)}{H(x)}=\pi_0+z\,\frac{d-b\pi_0}{h_0}.
$$

Biến đổi cả hai đầu mút $I$. Trong tọa độ $z$ dùng chi phí $\beta D_t z+z^2/(2\alpha)$, có cùng đạo hàm tại tâm với chi phí trong $x$ vì $z'(x_0)=1$. Đây là lựa chọn hàm phạt trong tọa độ mới. Không khẳng định hai hàm phạt giống nhau ngoài tâm. Thay $d$ bằng $(d-b\pi_0)/h_0$ trong chứng minh độ lõm rồi đổi ngược $x=x_0+z/(1-zb/h_0)$. Nếu khối lượng nhỏ nhất ở hai đầu đoạn không quá $10^{-9}$ thì giữ $x_0$. Luật này tối ưu độ phủ có điều kiện của **dự báo đã gộp** cho một số hit giả định cố định. Phép rarefaction trong đánh giá vẫn dùng số hit thực tế của từng cặp.

[Kiểm tra số](ca_review38_checks.json) trên 500 bài toán ngẫu nhiên cho mỗi mục tiêu, mỗi bài có 1.001 điểm lưới trong biến $x$. Ưu thế lớn nhất của lưới so với nghiệm chia đôi dưới $1,1\times10^{-11}$. Mức tăng nhỏ nhất của bản MM bằng 0. Các kiểm tra cũng xác nhận ràng buộc khối lượng, phép đổi biến và phân tích nhân tử trên hàng xác suất rỗng.

## 3. Sàng lọc trên một seed

Dùng ngân hàng nhánh A100 đã lưu của 404. Phát lại luật dừng với nhiễu đã ghi. Với cùng token noise, có thể tích phân chính xác nhiễu chọn vị trí. Mỗi lượt có 32 khả năng gồm giữ nguyên hoặc can thiệp ở một trong 31 bước. Với mỗi nhóm, quy hoạch động cộng xác suất số hit và số cách rút một tập hit bỏ sót nhóm đó. [Hàm exact](../leftloop/fused_metrics.py) tính cả trường hợp số hit ngẫu nhiên. Không lấy công thức độ phủ xấp xỉ làm điểm đánh giá.

Bộ lọc chung yêu cầu đạt cả ba tiêu chí quan sát trên 404, recall kỳ vọng hơn Det và TLC10, ΔEH kỳ vọng dương, tỷ trọng cao nhất của một thời điểm không quá 80%. Khử trùng luật theo phân phối thời điểm trong từng vòng. Yêu cầu thêm cận dưới của chênh lệch accuracy kỳ vọng so với Det ít nhất −3 điểm, hai biên recall với TLC10 và EH với EGI còn dương khi bỏ từng câu. Kỳ vọng ở đây đều điều kiện trên cùng 8 chuỗi nhiễu token của 404.

| Vòng | Thiết kế | Đã xét | Đạt quan sát | Qua bộ lọc chung |
|---|---|---:|---:|---:|
| 32 | Khối lượng chung, xác suất | 2.160 | 730 | 276 |
| 33 | Persist | 2.160 | 830 | 371 |
| 34 | Floor | 2.160 | 856 | 356 |
| 35 | Consensus | 2.160 | 675 | 339 |
| 36 | Giới hạn mức giảm, MM | 2.592 | 625 | 375 |
| 37 | Giới hạn mức giảm, chia đôi | 2.592 | 678 | 426 |
| 38 | Chỉ hình dạng có điều kiện | 1.944 | 327 | 251 |
| 39 | Chỉ khối lượng | 1.944 | 461 | 304 |
| 40 | Chuẩn hóa sau gộp, MM | 1.944 | 289 | 209 |
| 41 | Chuẩn hóa sau gộp, chia đôi | 1.944 | 427 | 330 |

[Thống kê từng vòng](ca_grid_counts.json). Tổng 21.600 cấu hình. Nhiều cấu hình rất giống nhau hoặc cho cùng quỹ đạo. Không diễn giải các tỷ lệ này như xác suất thành công trên dữ liệu mới.

**Đợt đầu.** Trong mỗi vòng 32–37, lấy 22 luật đứng đầu theo biên EH kỳ vọng xấu nhất khi bỏ một câu, rồi đến recall và cận accuracy. Lặp 2.048 bộ nhiễu chọn vị trí. Đánh giá bỏ cùng chỉ số lượt ở từng câu, lặp cả tám cách, kiểm tra lại cận accuracy và hai biên EH, recall với TLC10. Đối chứng bỏ tín hiệu đúng giữ nguyên ngân sách, lịch, hệ số phạt và bộ giải. Đo tác dụng bằng hiệu giữa các giá trị kỳ vọng, trong đó cột rawE là hiệu hai biên so với EGI. [132 đối chứng](ca_review32_contrast.csv), [tổng hợp](ca_review32_summary.csv).

Ở 32 và 33, 41/44 bản tăng recall kỳ vọng so với bỏ tín hiệu đúng nhưng chỉ 2/44 tăng biên EH. Ở 35, 12/22 tăng cả ba, nhưng không bản nào vượt cả tám kiểm tra bỏ lượt. Chọn 14 bản bao gồm hai bản persist có cả ba tác dụng dương, các bản bền với bỏ lượt, consensus và hai cách giải cùng ràng buộc. [Cấu hình](ca10_locked.json) và [điểm lựa chọn](ca10_selection.json).

**Đợt bổ sung.** Trong 22 bản đứng đầu vòng 38, cả 22 tăng biên EH so với bỏ trọng số đúng, nhưng tốt nhất chỉ đạt 5/8 kiểm tra bỏ lượt. Vòng 39 chỉ có 2/22 tăng biên EH. Vì xếp theo EH đơn lẻ có thể loại sớm cấu hình cân bằng hơn, kiểm tra toàn bộ 1.094 luật qua bộ lọc chung của vòng 38–41. Khóa yêu cầu bổ sung trước khi xem kết quả hai seed tiếp theo. Cần cả 8/8 lần bỏ lượt đạt yêu cầu và cả ba tác dụng kỳ vọng dương so với bỏ trọng số đúng.

| Vòng | Qua bộ lọc chung | Tăng cả ba | Bền 8/8 | Đạt cả hai |
|---|---:|---:|---:|---:|
| 38 | 251 | 63 | 49 | 13 |
| 39 | 304 | 17 | 96 | 10 |
| 40 | 209 | 18 | 38 | 1 |
| 41 | 330 | 101 | 92 | 41 |

[Toàn bộ đối chứng](ca_sweep38_contrast.csv) và [tổng hợp](ca_sweep38_summary.csv). Tối đa 8 bản mỗi vòng theo ΔEH xấu nhất khi bỏ lượt được chấm lại với 2.048 bộ nhiễu vị trí. [Khóa 8 bản](ca11_choices.json) gồm cặp ShapeOnly và MassOnly cùng cấu hình nền, CondMM, và năm bản giải chính xác phân biệt lịch, loại tín hiệu, giới hạn khối lượng và số hit mục tiêu. Chỉ số 138–141 trong hồ sơ khóa là kho lưu riêng của vòng 38–41 sau bộ lọc bổ sung.

## 4. Chẩn đoán dự báo trùng nhóm

Khả năng dự báo hit chưa đủ để tối ưu EH. Kiểm tra trực tiếp trên 404 xem điểm $\langle\hat\pi_{i,t},\hat\pi_{j,s}\rangle$ có xếp đúng cặp thời điểm dễ trả về cùng một nhóm hay không. Chỉ dùng các cặp thuộc hai lượt khác nhau của cùng câu, cả hai kết quả đúng. Cố định cặp lượt, thay đổi hai thời điểm hợp lệ và tính AUC dự báo cùng nhóm. Lấy trung bình trong câu rồi trung bình trên câu. Có 549 phân tầng có đủ hai lớp, thuộc 20 câu. Chỉ phép đo ngoại tuyến mới nhìn hai lượt cùng lúc.

| Điểm dự báo | AUC | ΔAUC với lexical gốc | Khoảng 95% ghép cặp của Δ |
|---|---:|---:|---:|
| Lexical gốc | 0,5505 | 0 | — |
| Xác suất | 0,5414 | −0,0090 | [−0,0158, −0,0035] |
| Persist | 0,5409 | −0,0095 | [−0,0169, −0,0035] |
| Floor | 0,5398 | −0,0107 | [−0,0206, −0,0033] |
| Consensus | 0,5412 | −0,0093 | [−0,0167, −0,0032] |
| Cùng ID thực tế, chỉ biết sau khi rút | 0,9965 | +0,4460 | [+0,4231, +0,4687] |

[Phép đo](../leftloop/adaptive_ca_collision.py) dùng $\gamma=0,5$ cho cả bốn tín hiệu. [Kết quả](ca_collision_summary.csv) và [từng câu](ca_collision_prompts.csv). Bootstrap lấy mẫu lại theo câu, bỏ qua câu không có AUC xác định. Những cặp thời điểm dùng chung chuỗi nhiễu, do đó không coi từng cặp là một quan sát độc lập. Tín hiệu thật sau khi rút token gần như nhận ra được trùng nhóm trên các nhánh hit này. Tuy nhiên, dự báo trước khi lấy mẫu còn yếu. Tăng trọng số tự tin làm giảm AUC cho phép đo này ở cả bốn tín hiệu. Đây là phép đo xếp hạng trùng cặp trên một seed, chưa bao quát các nhóm lặp từ ba lần trở lên.

## 5. Đợt đầu trên A100

14/14 bản đã đối chiếu khớp trực tiếp trên 404. [Đối chiếu 3.360 lượt](ca10_checks.json) và kiểm tra 672 quỹ đạo trực tuyến trên sáu câu cho sai số lớn nhất của xác suất dừng bằng 0. [Kết quả từng seed](ca_summary10_arms.csv), [so sánh với partner](ca_summary10_partners.csv), [khoảng tin cậy theo từng đối chứng](ca10_pairs.csv).

| Cấu hình | Acc % | Recall % | Cận dưới ΔAcc với Det | ΔRecall với TLC10 | ΔEH với EGI |
|---|---:|---:|---:|---:|---:|
| ProbFlat | 71,81 | 8,239 | −2,639 | +0,024 | −0,026 |
| ProbSoft | 71,25 | 8,291 | −3,194 | +0,077 | −0,071 |
| PersistMild | 71,67 | 8,342 | −2,917 | +0,127 | −0,019 |
| PersistFull | 71,25 | 8,267 | −3,333 | +0,052 | −0,060 |
| PersistTail | 71,25 | 8,828 | −3,333 | +0,613 | +0,042 |
| PastFloor | 71,11 | 8,617 | −3,056 | +0,402 | −0,028 |
| ConsensusFlat | 71,39 | 8,046 | −3,056 | −0,169 | −0,071 |
| ConsensusLate | 71,11 | 7,965 | −3,472 | −0,249 | −0,108 |
| ConsensusSoft | 71,11 | 8,441 | −2,917 | +0,226 | −0,061 |
| **GuardFloor** | **71,39** | **8,601** | **−2,917** | **+0,386** | **+0,006** |
| GuardAgree | 70,97 | 8,489 | −3,750 | +0,275 | −0,044 |
| ExactAgree | 71,25 | 8,361 | −3,472 | +0,146 | −0,063 |
| ExactWide | 71,53 | 8,290 | −3,333 | +0,076 | −0,038 |
| ExactPersist | 71,25 | 8,263 | −3,194 | +0,048 | −0,025 |

**GuardFloor là bản duy nhất của đợt đầu đạt cả ba ngưỡng.** Cấu hình dùng $s_t(v)=\min(p_t(v),\bar p_{<t}(v))$, $\gamma=0,5$, dự báo chờ là trung bình các $\hat q$ trước đó, $m=6$, $B=0,98$, $\eta=64$, $\beta=0,5$, $\lambda=0$, $\delta=0$. Ba mức 6, 12, 20 có trọng số 2, 6, 4. Dùng MM. Số 6 trong $m$ là số lượt giả định trong hàm lợi ích. Thuật toán không bắt buộc can thiệp tại bước 6. Khi $b>0$ ràng buộc cấm giảm xác suất so với $x_0$. Khi $b<0$ ràng buộc cấm tăng xác suất. Đây là cách bảo vệ xác suất đúng dự báo tại từng cơ hội.

| Seed GuardFloor | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI |
|---|---:|---:|---:|---:|---:|
| 404 | 72,50 | 9,507 | −2,917 | +1,401 | +0,302 |
| 505 | 70,00 | 7,911 | −2,917 | −0,531 | −0,218 |
| 606 | 71,67 | 8,383 | −5,833 | +0,288 | −0,066 |
| 505 và 606 | 70,83 | 8,147 | −3,750 | −0,121 | −0,142 |
| Cả ba | 71,39 | 8,601 | −2,917 | +0,386 | +0,006 |

1. So với Det, ΔAcc +0,833 [−2,917, +5,139] điểm và ΔRecall +2,846 [+1,545, +4,325] điểm. So với TLC10, ΔRecall +0,386 [−0,907, +1,606] điểm. So với EGI, ΔEH +0,0061 [−0,155, +0,165] nhóm. [Bỏ từng câu](ca10_diagnostics.csv) làm ΔEH dao động từ −0,028 đến +0,041. Trên 90 khối, 26 khối không thể phân biệt vì số hit chung dưới 2. Các khối 2–4 hit đóng góp −0,0224 nhóm và khối ≥5 hit đóng góp +0,0285 nhóm vào trung bình.
2. [624 lần can thiệp trên 720 lượt](ca10_effects.csv) cứu 35 lượt, làm mất 29 lượt và đổi nhóm ở 185 lượt vẫn đúng. [Sau cân bằng hit](ca10_duplicates.csv), lợi thế giảm cặp trùng +0,1062 bị hiệu chỉnh bậc cao −0,1001. [Đo theo ID đầu](ca10_tokens.csv) cho ΔEH −0,1030, đổi sang nhóm đúng cộng +0,1092. Chỉ 8/90 khối đóng góp chênh lệch do cách định danh này. Hai phép phân rã độc lập đều cho thấy mức thắng sát ngưỡng.
3. So trực tiếp với RCD-05, GuardFloor hơn +2,50 điểm accuracy, +0,800 điểm recall và +0,231 nhóm EH. Với RCD v2 các số lần lượt là +4,306, +1,065 và +0,288. So với SpreadFlatDrift, các số là +0,972, +0,049 và +0,097. Cả ba khoảng đối với SpreadFlatDrift đều chứa 0. 14/14 bản hơn cả hai bản partner trên cả ba ước lượng điểm khi gộp 3 seed, còn 7/14 khi bỏ 404.
4. [Ablation 404](ca_review32_contrast.csv), vòng 36, chỉ số 1701. Đặt giới hạn cứng thay vì bỏ nó tăng kỳ vọng accuracy 0,022 điểm, recall 0,277 điểm và biên EH 0,026 nhóm. Giữ giới hạn nhưng thêm trọng số đúng so với lexical gốc làm accuracy tăng 0,363 điểm, recall giảm 0,155 điểm và biên EH giảm 0,047 nhóm. So với $m=2$, [dùng $m=6$](ca10_ablation.csv) tăng biên EH 0,017 [−0,003, +0,045] và giảm accuracy 0,383 điểm. Có bằng chứng gợi ý giá trị của giới hạn cục bộ trên 404. Chưa thể quy lợi thế ba seed cho tín hiệu đúng.
5. **PersistTail** có recall và biên EH lớn hơn nhưng trượt A3 đúng 0,333 điểm. Cả hai seed bổ sung đều thua EGI. Không nới ngưỡng để chọn bản này.

### Kiểm tra nguồn gốc chênh lệch giữa các seed

Đặt $G(i,j)$ là ΔEH khi dùng kết quả của ứng viên ở seed $i$ và EGI ở seed $j$ cho cùng câu. Với $a=404$ và $b$ lần lượt là 505, 606, phần do thay kết quả ứng viên được tính bằng

$$
\tfrac12[G(b,a)-G(a,a)+G(b,b)-G(a,b)] .
$$

Phần do thay EGI là phần còn lại, tương ứng lấy trung bình theo hai thứ tự thay. Tổng đúng bằng $G(b,b)-G(a,a)$ kể cả khi số hit chung thay đổi. Các cặp khác seed chỉ phục vụ chẩn đoán. Phân rã mang tính mô tả, không nhận dạng tác động nhân quả.

[Trung bình 14 bản](ca_summary10_seed_gap.csv), ΔEH giảm 0,392 nhóm từ 404 sang hai seed kia. Thay kết quả ứng viên đóng góp −0,226, thay EGI đóng góp −0,167. Với GuardFloor, tổng −0,444 gồm −0,284 và −0,160. [Tương quan hạng](ca_summary10_replication.csv) của ΔEH 404 với ΔEH hai seed bổ sung là −0,073. Tỷ lệ qua 2.048 lần đổi nhiễu vị trí cũng chỉ tương quan 0,279 với ΔEH sau sàng lọc. Các cấu hình có quan hệ chặt với nhau, không xem chúng là các thí nghiệm độc lập.

## 6. Đợt bổ sung trên A100

[Luật đã khóa](ca11_locked.json), [điểm chọn trên 404](ca11_selection.json), [kiểm tra phát lại](ca11_checks.json). Tái tạo 1.920 lượt và kiểm tra 384 quỹ đạo trực tuyến, sai số lớn nhất của xác suất dừng bằng 0. Đợt bổ sung cũng dùng toàn bộ 30 câu của 404, 505, 606.

| Cấu hình | Acc % | Recall % | Cận dưới ΔAcc | ΔRecall với TLC10 | ΔEH với EGI |
|---|---:|---:|---:|---:|---:|
| ShapeOnly | 70,97 | 8,030 | −2,361 | −0,185 | −0,116 |
| MassOnly | 71,25 | 8,032 | −2,083 | −0,183 | −0,111 |
| CondMM | 70,14 | 8,225 | −4,306 | +0,010 | −0,086 |
| CondLate | 71,67 | 8,335 | −2,500 | +0,120 | −0,031 |
| CondFlat | 70,83 | 8,309 | −3,333 | +0,094 | −0,038 |
| CondAgree | 71,39 | 8,282 | −2,500 | +0,067 | −0,046 |
| CondGuard | 71,25 | 8,349 | −3,194 | +0,134 | −0,064 |
| CondLight | 70,83 | 8,111 | −2,639 | −0,103 | −0,079 |

ShapeOnly và MassOnly dùng cùng tham số nền. Đổi vai trò của trọng số đúng chỉ làm hai biên EH với EGI chênh nhau 0,005 nhóm. Cả hai đạt A3 và hụt recall. Kết quả củng cố lý do phải kiểm tra đồng thời khối lượng đúng và phân bố các nhóm đúng.

CondLate dùng persist, $\gamma=0,5$, $B=0,9$, $m=8$, trọng số 2, 6, 4, chia đôi trong tọa độ $z$ và không có giới hạn khối lượng hữu hiệu. Trên ba seed, ΔEH −0,031 [−0,227, +0,175]. Bỏ 404, ΔEH −0,183 và ΔRecall −0,490. Số bản qua bộ lọc chặt trên 404 cao hơn với nghiệm chính xác, nhưng không suy ra hiệu quả ngoài 404. CondMM và CondLate khác siêu tham số nên không dùng hai điểm đó để ước lượng riêng tác dụng của bộ giải.

### Tổng hợp 22 bản

| Seed | Đạt A3 | Recall hơn TLC10 | EH hơn EGI | Hơn cả hai bản partner ở cả ba điểm | Đủ ba mục tiêu |
|---|---:|---:|---:|---:|---:|
| 404 | 22 | 22 | 22 | 22 | 22 |
| 505 | 7 | 0 | 0 | 0 | 0 |
| 606 | 1 | 13 | 0 | 21 | 0 |
| 505 và 606 | 1 | 2 | 0 | 7 | 0 |
| Cả ba | 9 | 17 | 2 | 22 | 1 |

[Bảng 22 bản theo seed](ca_summary11_arms.csv), [đối chứng partner](ca_summary11_partners.csv), [đếm theo tiêu chí](ca_summary11_counts.csv), [đối chiếu với các bản cũ và baseline](ca11_three.csv). Đã sinh trực tiếp $22\times 30\times 3\times 8=15.840$ lượt ứng viên trên A100, không tính nhánh cũ và các lần kiểm tra Det. Mọi phép chấm chạy trên Colab.

[ΔEH trung bình](ca_summary11_seed_gap.csv) từ +0,218 trên 404 xuống −0,187 trên 505 và 606 gộp. Mức giảm 0,404 gồm 0,238 từ phía ứng viên và 0,167 từ phía EGI, làm tròn riêng. [Tương quan hạng](ca_summary11_replication.csv) giữa tỷ lệ qua kiểm tra nhiễu vị trí và ΔEH ngoài 404 chỉ 0,157. Không có bản nào giữ được ưu thế EH khi bỏ seed sàng lọc. Hạn chế chính của việc chọn kết quả thí nghiệm là tái sử dụng cùng nhiễu token và cùng tập câu.

## 7. Xác nhận sáu seed cho GuardFloor

Khóa [cấu hình duy nhất qua vòng ba seed](ca_six_locked.json), chạy thêm 101, 202 và 707 trên cùng A100. Các seed này bổ sung cho ứng viên đã khóa, trên cùng 30 câu DEV. RCD v2 còn thiếu ở 707 được chạy lại bằng mã hiện có sau khi đối chiếu khớp câu đầu 606. Đã lưu 90 khối bổ sung, kiểm tra 30 khối RCD v2 707 và tính lại các điểm từ toàn bộ 1.440 lượt GuardFloor. [Bảng độc lập](ca_six_results.csv) khớp [kết quả ghép cặp của dự án](ca_six_pairs.csv).

| Tập seed | Acc % | Recall % | Cận dưới ΔAcc với Det | ΔRecall với TLC10 | ΔEH với EGI | Đạt đủ |
|---|---:|---:|---:|---:|---:|---|
| 404, 505, 606 | 71,39 | 8,601 | −2,917 | +0,386 | +0,006 | Có |
| 101 | 70,00 | 8,521 | −6,667 | −0,159 | +0,076 | Không |
| 202 | 70,42 | 8,655 | −4,583 | +1,009 | +0,130 | Không |
| 707 | 67,92 | 7,242 | −9,583 | −1,766 | −0,001 | Không |
| 101, 202, 707 | 69,44 | 8,140 | −5,972 | −0,305 | +0,068 | Không |
| Sáu seed | 70,42 | 8,370 | −4,167 | +0,040 | +0,037 | Không |
| Năm seed bỏ 404 | 70,00 | 8,143 | −4,750 | −0,232 | −0,016 | Không |

Cận dưới A3 thiếu 1,167 điểm trên sáu seed. Accuracy trung bình chỉ giảm 0,347 điểm, nhưng ΔAcc có khoảng 95% [−4,167, +3,819]. Recall hơn Det 2,778 [1,612, 4,051] điểm. Hai tiêu chí còn lại dương theo ước lượng điểm với ΔRecall so với TLC10 +0,040 [−1,194, +1,163] điểm và ΔEH so với EGI +0,037 [−0,090, +0,168] nhóm. Mỗi biên chỉ dương ở ba trong sáu seed. Bỏ từng câu vẫn cho ΔEH từ +0,004 đến +0,073 nhưng bỏ 404 thì ΔEH âm. Độ nhạy với câu và độ nhạy với nhiễu sinh là hai vấn đề khác nhau.

| Đối chứng, sáu seed | Acc % | Recall % | ΔAcc của GuardFloor | ΔRecall của GuardFloor | ΔEH trực tiếp |
|---|---:|---:|---:|---:|---:|
| Det | 70,764 | 5,592 | −0,347 | +2,778 | +0,566 |
| EGI | 53,889 | 7,433 | +16,528 | +0,937 | +0,037 |
| TLC10 | 66,389 | 8,330 | +4,028 | +0,040 | +0,191 |
| RCD-05 | 69,028 | 8,007 | +1,389 | +0,363 | +0,179 |
| RCD v2 | 68,333 | 7,574 | +2,083 | +0,796 | +0,266 |

[Điểm tuyệt đối](ca_six_summary.csv) và [so sánh với partner](ca_six_partners.csv). Khi bỏ 404, GuardFloor vẫn hơn RCD-05 về ước lượng điểm accuracy, recall và EH lần lượt +1,167, +0,048, +0,121. Với RCD v2 là +1,667, +0,479, +0,201. Đây là kết quả so với hai phương pháp của partner. Không suy ra đạt ba tiêu chí đối với các baseline độc lập.

### Vì sao trượt A3

[Đếm thay đổi](ca_six_effects.csv) cho thấy trong 1.440 lượt, có 1.246 lần can thiệp, 65 lần cứu một lượt trước đó sai, 70 lần đánh mất một lượt trước đó đúng và 360 lần đổi nhóm mà vẫn đúng. Trên 707 có 7 lần cứu và 17 lần mất. Mất ròng 5 hit trên sáu seed chưa phản ánh mức biến thiên giữa các câu. [So với Det](ca_six_prompts.csv), 8 câu giảm accuracy, 15 câu không đổi, 7 câu tăng. Các mức chênh lệch lớn giải thích khoảng bootstrap rộng.

| Câu | ΔAcc điểm | Cứu | Mất | ΔEH với EGI |
|---|---:|---:|---:|---:|
| covqa_096 | −29,17 | 0 | 14 | −0,423 |
| covqa_048 | −20,83 | 4 | 14 | −0,229 |
| covqa_109 | −18,75 | 0 | 9 | +0,006 |
| covqa_138 | +39,58 | 21 | 2 | +1,000 |

[Chi tiết từng lượt theo câu và seed](ca_six_actions.csv). Ở covqa_109, seed 707, Det trả về cùng một nhóm đúng 8 lần. GuardFloor thay ba lần thành Stephen Hawking, đều bị chấm sai. Ở covqa_138, Det chỉ có một hit và bảy lần Stephen Hawking. GuardFloor có hai nhóm đúng, Steven Weinberg và Richard Feynman. Cùng một hành động mở sớm có thể phá một dự đoán lặp đúng hoặc giúp thoát khỏi một dự đoán lặp sai. Dựa vào độ tập trung hay độ ổn định đơn thuần chưa phân biệt được hai tình huống.

### Độ nhạy với quy tắc chấm

[Dữ liệu đóng băng](../../../data/frozen/coverageqa.jsonl) và [bộ chấm](../../../src/metrics/knowledge.py) có hai trường hợp cần lưu ý. Với covqa_048, danh sách có UK nhưng chuỗi United Kingdom không được khớp, xảy ra ba lần với GuardFloor ở 707. Với covqa_096, Michael Johnson được khớp vào Ben Johnson do trùng họ. Không tự ý sửa đáp án hay loại câu.

[Thử hậu kiểm](ca_matcher_results.csv) chỉ thay cách khớp vận động viên từ trùng họ sang quy tắc khớp bí danh thông thường. Giữ nguyên các loại câu khác và áp dụng đồng đều cho GuardFloor, Det, EGI, TLC10, RCD-05 và RCD v2. Có [27 nhãn thay đổi](ca_matcher_changes.csv). Trên sáu seed, ΔEH +0,047, ΔRecall +0,091 điểm, cận accuracy vẫn −4,167. Ở ba seed đầu, cận giảm xuống −3,198 nên trượt A3. Kiểm tra này không giải quyết mọi lỗi định danh, không thay kết quả chính thức và không được dùng để chọn lại phương pháp.

## 8. Quyết định nghiên cứu

**Giữ GuardFloor làm ứng viên nghiên cứu. Chưa dùng làm bằng chứng vượt đủ ba baseline.** Có tín hiệu tốt hơn hai bản partner và bằng chứng rằng tách khối lượng đúng khỏi phân phối trong nhóm đúng hữu ích cho chẩn đoán. Chưa có bằng chứng rằng trọng số đúng tự nó cải thiện EH khi đổi seed. Cả ba seed bổ sung gộp có EH dương nhưng hụt recall và A3.

Ưu tiên tiếp theo là kiểm tra trước khi sinh xem một tín hiệu nhân quả có xếp được **nguy cơ mất hit so với chờ** hay không. Trên các nhánh đã lưu có thể định nghĩa nhãn cặp bằng hiệu chỉ báo đúng của can thiệp và Det với cùng nhiễu. Tách trường hợp cứu, mất và không đổi. So dự báo ngoài mẫu theo câu với tín hiệu hiện tại, đặc biệt ở nhóm có dự báo ban đầu tập trung. Nếu không xếp được rủi ro mất hit thì không nên chi thêm GPU chỉ để tinh chỉnh thời điểm. Khi có tín hiệu đủ tốt, có thể giảm ngân sách ngay trong luật dừng theo cận rủi ro thay vì chỉ giới hạn khối lượng so với lịch gốc. Đây là giả thuyết chưa thử. Cần giữ câu mới cho đánh giá cuối và không đưa ID câu hay nhãn đúng vào decoder.

[Hướng dẫn tái lập](ca_reproduction.md) · [Phương pháp](../leftloop/adaptive_opt_ca.py) · [Bộ giải](../leftloop/adaptive_opt_coverage.py) · [Chấm sáu seed](../leftloop/adaptive_ca_six.py) · [Hậu kiểm bộ chấm](../leftloop/adaptive_ca_matcher.py)
