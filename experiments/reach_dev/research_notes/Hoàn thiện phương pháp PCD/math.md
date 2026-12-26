# Bảo vệ thứ tự ghi ở cả hai trường hợp

## 1. Mở rộng PCD thế nào mà vẫn giữ đúng phép đối chứng?

### Takeaway

Đề xuất **PCD 0.2** để phản biện. Giữ nguyên sàn và nhánh trì hoãn của 0.1 khi chọn trái. Thêm một dịch chuyển khi vị trí trái chưa được chọn, chuyển bớt xác suất từ ghi riêng phải sang giữ mở cả cặp. Với lịch hai token mỗi bước, chứng minh được ưu thế về thứ tự ghi của một cặp từ cùng trạng thái, kể cả khi tín hiệu lịch sử sai. Chưa có bằng chứng tăng độ đúng hoặc số nhóm đáp án.

### Cited Findings

- [Đặc tả của partner, §§3–6, 8–12](../../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md) chỉ thay xác suất ghi phải trong nhánh đã chọn trái. §8.3 ghi rõ việc bỏ qua nhóm còn lại. §9 cho thấy đổi luật đồng hành làm đổi đại lượng phản thực. §12 cho phép so theo chính sách tiếp diễn khi các lịch sử đã tách.
- [Kim và cộng sự, ICML 2026, DAPD](https://proceedings.mlr.press/v306/kim26t.html) dùng attention và tập độc lập để tránh ghi chung cặp phụ thuộc. Không nên nhận tính mới cho ý tưởng tránh ghi chung. [Berrayana và cộng sự, bản thảo v2](https://arxiv.org/abs/2611.33823) quan sát lợi thế của một số luật phụ thuộc có thể trùng với thứ tự trái sang phải. Nghiên cứu đó xét thay đổi top prediction. Không suy rộng thành bất biến khi lấy mẫu nucleus.
- Nền tảng KL, SVD và sai số số học thuộc các chương [2](https://www.deeplearningbook.org/contents/linear_algebra.html), [3](https://www.deeplearningbook.org/contents/prob.html), [4](https://www.deeplearningbook.org/contents/numerical.html) của Goodfellow, Bengio và Courville. Cuốn sách năm 2016 không trình bày giải mã dLLM hay các định lý PCD dưới đây. Tài liệu cập nhật tới năm 2026 kèm theo sách chỉ dùng để xác định phạm vi.

### Inferences

**Suy dẫn mới từ §§3, 8 và 12 của [PCD 0.1](../../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md), chưa được thử nghiệm.** Mục tiêu là tăng cơ hội một lựa chọn lexical ở trái trở thành ngữ cảnh trước khi phải ghi token kề phải, giữ nguồn nhiễu riêng mỗi lượt, hai vị trí mỗi bước, cùng NFE, cùng luật token. Không dùng nhãn, attention, xác suất từ lượt khác hay mô hình phụ. Chỉ có một luật chọn tập. Việc phân nhóm để lấy mẫu đúng không phải chọn một decoder cho từng lượt.

**Bốn biến cố.** Tại cùng lịch sử $H$, gọi $L$ là MASK trái nhất trước STOP và $R=L+1$ còn mở trước STOP. Giữ nguyên luật $P$ sau sàn của 0.1. Viết $G_{ir}$ cho tập hành động có chỉ báo chọn $L$ bằng $i$ và chỉ báo chọn $R$ bằng $r$. Do ghi $k=2$, hành động 00 ghi hai vị trí khác, 01 ghi phải với một vị trí khác, 10 ghi trái với một vị trí khác, 11 ghi cả cặp. Ký hiệu $\pi_1=p$, $\pi_0=1-p$, $\rho_i=P(R\in S\mid \mathbf1_{L\in S}=i)$, $D_{ir}=E_P[D(S)\mid G_{ir}]$. Đặt $P_{ir}=P(\cdot\mid G_{ir})$. Bỏ nhóm rỗng.

- Cơ hội trái không đổi so với sau sàn tại cùng $H$. Cả bốn luật trong nhóm được giữ nguyên. Do đó luật đồng hành trong $G_{10}$ dùng định nghĩa $q_x$ ở §4 còn nguyên, kể cả khi dịch chuyển 01→00 dương. Luật đồng hành khi chờ ở 00 là một đối tượng khác.
- Dùng đúng điểm $w$ và $\theta=\beta w$ của 0.1. Giữ chính xác mọi kiểm tra của 0.1 về cặp, lịch sử và độ tin cậy, tách riêng kiểm tra STOP cho hai nhánh. Không lấy việc tắt vì $D_{10}>D_{11}$ làm lý do tắt luôn nhánh 0.
- Nghiệm đề xuất là luật duy nhất trên không gian các hành động
$$Q=\sum_{i=0}^1\pi_i[(1-z_i)P_{i0}+z_iP_{i1}],\qquad
z_i=\begin{cases}
\sigma(\operatorname{logit}\rho_i-\theta)& \text{khi cho phép},\\
\rho_i & \text{các trường hợp khác}.
\end{cases}$$
Cho phép khi $0<\rho_i<1$, $\pi_i>0$, còn cơ hội ghi sau và $D_{i0}\le D_{i1}$. Với $i=0$ yêu cầu thêm $M\ge6$ theo lịch chuẩn $M$ chẵn, giảm 2 mỗi bước. Nếu $M=4$, giữ cả hai mở sẽ buộc ghi cùng ở bước cuối, không thể tăng cơ hội trái trước bằng 01→00. Điều kiện $M\ge6$ không áp dụng cho nhánh $i=1$. Ở lịch không chuẩn, chỉ cho phép 01→00 nếu sau 00 vẫn có thể chọn riêng trái ở một bước trước hạn trên cùng khối. Phần chứng minh nghiêm ngặt dưới đây dùng lịch chuẩn. Với biên không hợp lệ, thiếu lịch sử hoặc $w=0$, giữ $P$. Hỗ trợ rỗng được bỏ, không tính logit ở 0 hoặc 1.
- Diễn giải thống nhất. Ở thời điểm dự đoán hiện tại, cả 11 và 01 đều ghi phải trước khi mô hình có thể dùng danh tính trái. Phạt cả hai cùng hệ số để tránh thêm tham số. Đó là lựa chọn thiết kế, không phải kết quả suy ra từ phương sai phản thực. Nếu chỉ tắt nhánh 0, khôi phục PCD 0.1.

**Tối ưu.** Trong họ luật trên, tối thiểu hóa $\mathrm{KL}(Q\Vert P)+\theta Q(R\in S)$ với $z_i\le\rho_i$ và ràng buộc **riêng từng nhánh** $(\rho_i-z_i)(D_{i0}-D_{i1})\le0$. Khóa $z_i=\rho_i$ ở các trường hợp cấm. Hàm mục tiêu là $\sum_i\pi_i[\mathrm{kl}(z_i\Vert\rho_i)+\theta z_i]$. Đạo hàm theo $z_i$ chia cho $\pi_i$ bằng $\operatorname{logit}(z_i)-\operatorname{logit}(\rho_i)+\theta$, tăng nghiêm ngặt. Nếu rủi ro cấm, miền khả thi chỉ có $\rho_i$. Nếu cho phép, nghiệm tự do ở trên đúng miền. Đây là chứng minh cho họ có điều kiện, không tuyên bố tối ưu trên simplex của §9. Tách hai guard tránh dùng mức giảm rủi ro ở 11→10 để bù mức tăng ở 01→00.

**Đại lượng kiểm soát được.** Gọi $B$ là policy PCD 0.1, đặt $d_i=\pi_i(\rho_i-z_i)$. Ở cùng $H$,
$$Q-P=d_1(P_{10}-P_{11})+d_0(P_{00}-P_{01}),\quad Q-B=d_0(P_{00}-P_{01}).$$
Vì hỗ trợ rời nhau, $\mathrm{TV}(Q,P)=d_0+d_1\le P(R\in S)$, $\mathrm{TV}(Q,B)=d_0$. Ta có $E_QD-E_BD=d_0(D_{00}-D_{01})\le0$ và $E_BD\le E_PD$. Không có bảo đảm so với prior trước sàn hoặc với rủi ro tích lũy trên quỹ đạo. $\mathrm{KL}(Q\Vert B)=\pi_0\mathrm{kl}(z_0\Vert\rho_0)\le\pi_0\theta^2/8$ và $\mathrm{KL}(Q\Vert P)\le\theta^2/8$ theo tích phân §8.4. Chi phí tối đa so với sau sàn tăng từ $p\theta^2/8$ của 0.1 lên $\theta^2/8$. Không tuyên bố cùng KL. Luật token có điều kiện không đổi vì rút tập trước khi xem token. Lượng xác suất ghi $L$ ở bước hiện tại và lượng ghi LEX tại $L$ giống hệt 0.1. Ở cùng trạng thái, 0.2 chỉ tăng xác suất giữ cả hai mở và giảm lượng ghi riêng phải. Đổi thứ tự không đồng nghĩa ghi trái sớm hơn.

### Gaps

- $w$ trong 0.1 dự báo độ nhạy ở $R$ nếu đã ghi $L$. Trong 00, chưa ghi $L$. Diễn giải $w$ như giá trị của việc giữ lựa chọn mở là giả thuyết cần thử riêng. Đổi $P_{10}$ bị loại ở đây vì sẽ đổi luôn $q_x$. Không có bảo đảm thống kê từ việc giữ nguyên $P_{10}$.
- Không dùng ký hiệu $B$ cho policy 0.1 trong bản thảo nếu $B$ đã dùng cho biên STOP. Có thể viết $Q^{(1)}$ thay $B$ ở toàn bộ suy dẫn.

## 2. Chứng minh gì về thứ tự thực tế và khi nào không có lợi?

### Takeaway

Từ cùng lịch sử có một cặp kề còn mở và $L$ là MASK trái nhất, 0.2 không làm giảm xác suất ghi trái trước phải so với 0.1. Nghiêm ngặt khi có một lịch sử còn cả hai mở với $d_0>0$ có xác suất dương và sau khi giữ cả hai mở còn khả năng ghi trái trước. Không suy ra tăng accuracy, giảm lặp hay tăng equal-hit.

### Cited Findings

- [PCD 0.1, §§12–14](../../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md) nêu đồng nhất thức đổi policy, cách cân bằng số hit, phản ví dụ về tăng accuracy thiếu tăng độ phủ và thiết kế fork phản thực.
- [Tổng hợp thực nghiệm, §§2–5](../../../../docs/v3.4.3_sw_vcd_acl2027/13_BIENKIEU_LLADA_DEV_SEARCH_SYNTHESIS.md) cho thấy chênh lệch equal-hit so với EGI trên DEV sáu seed của LFstart2 là −0,096 nhóm, GuardFloor +0,037 nhóm. Cả hai trượt cận dưới accuracy. Không coi đây là phép đo của PCD.

### Inferences

**Định lý thứ tự, suy dẫn mới.** Cố định cặp tọa độ $(L,R)$ từ một lịch sử $H_*$ chung. Trong lúc cả cặp còn MASK, chúng tiếp tục là hai tọa độ mở đầu tiên trước STOP, vì mọi vị trí khác có thể ghi đều sau $R$, MASK không tái mở, lịch ghi tiếp tục và không cắt sớm. Gọi $\sigma$ là bước đầu tiên ghi ít nhất một trong hai. Luật tham chiếu $B$ và luật mới $Q$ giống nhau về tập hành động được phép. Cho $h_B(H)$ là xác suất $L$ được ghi nghiêm ngặt trước $R$ khi dùng $B$ từ lịch sử còn mở $H$, mở rộng tới sau $\sigma$ bằng chỉ báo thành công. Khi $G_{10},G_{11},G_{01}$ đã xảy ra, chỉ báo lần lượt là 1,0,0. Với $G_{00}$ giá trị là $h_B(H')\in[0,1]$ tại lịch sử kế tiếp. Khi cả hai còn MASK,
$$
E_Q[h_B(H')\mid H]-h_B(H)=d_0(H)E_{P_{00},\,Y}[h_B(H')\mid H].
$$
Cộng các gia số tới và gồm $\sigma$ dưới $Q$, sử dụng chân trời hữu hạn, cho
$$
\Pr_Q(T_L<T_R\mid H_*)-\Pr_B(T_L<T_R\mid H_*)
= E_Q\!\sum_{t\le\sigma} d_{0,t} E_{P_{00},\,Y}[h_B(H_{t+1})\mid H_t]\ \ge0 .
$$
Quy ước tích bằng 0 nếu không có 00. Chứng minh không yêu cầu cùng điểm $w$ trên hai quỹ đạo khác nhau. Chỉ cần ở từng lịch sử so cùng hai luật. Khi $M\ge6$ và hỗ trợ gốc dương, sau 00 còn ít nhất bốn vị trí, nên $P_{10}$ có khối lượng dương ở bước sau và $h_B(H')>0$. Bất cứ cơ hội $d_0>0$ được thăm với xác suất dương trước khi cặp đóng đều cho tăng nghiêm ngặt. Dưới các giả thiết nêu trên, có thể thay chỉ báo thành công bằng $\mathbf1\{T_L<T_R, Y_L\in\mathrm{LEX}\}$. Hai luật bằng nhau trên 10 và giữ luật token. Khi đó muốn nghiêm ngặt phải có xác suất dương sinh LEX ở trái trước phải trong tiếp diễn. Không có định lý cho điều kiện phụ thuộc đầu ra cuối hoặc cho tỷ trọng gộp trên mọi cặp do các policy tự chọn.

**Cận có thể kiểm tra.** $d_0=0$ trừ khi 01 có thể được chuyển sang 00. Ở cùng lịch sử, sinh từ $B$, chỉ khi 01 xuất hiện mới thay bằng 00 với xác suất $d_0/(\pi_0\rho_0)$ nếu mẫu số dương. Khi còn trùng lịch sử, tiếp tục ghép theo cách này. Sau khi tách, tiếp tục theo đúng từng luật. Suy ra $|\mathrm{Acc}(Q)-\mathrm{Acc}(B)|\le \Pr_B(\exists t: G_{01,t}, d_{0,t}>0)\le1$, cũng có cận $\sum_t E_B d_{0,t}$. Khi so $Q$ với $P$, dùng cả 01 và 11. Từ lịch ghi và ID của $P$ có thể lập cận thô bằng cách bỏ kiểm tra $w$ và STOP, chỉ đếm quỹ đạo có ít nhất một lần chọn $R$ khi $L,R$ còn mở trước biên, đủ 5 hàng và số MASK cho nhánh tương ứng. Không dùng lịch của $P$ để gọi đó là cận của $Q$ so với $B$.

**Cầu nối equal-hit, suy dẫn mới.** Cố định tám mẫu EGI của một câu và seed. Thay đúng một mẫu của ứng viên làm thay đổi chênh lệch equal-hit nhiều nhất một nhóm. Nếu số hit chung $m$ cố định, ghép tập con ngẫu nhiên bằng cách xếp thứ tự ngẫu nhiên các hit rồi lấy $m$ phần tử đầu. Thêm, bỏ hoặc đổi một hit làm hai tập con khác tối đa một phần tử. Khi $m$ tăng một, ứng viên ban đầu là phía hạn chế, nên lấy toàn bộ hit ứng viên cả trước và sau. Số nhóm ứng viên tăng 0 hoặc 1. Số nhóm kỳ vọng phía EGI tăng trong $[0,1]$ theo cùng phép ghép, do đó hiệu đổi tối đa 1. Trường hợp giảm là đảo chiều. Với tám lượt ghép cặp, độ lớn chênh lệch của hai hiệu so EGI bị chặn bởi số lượt thay đổi, kỳ vọng tối đa $8b$ nếu xác suất tách trung bình mỗi lượt bị chặn bởi $b$. Đây là cận cho thay đổi của thống kê cùng đối chứng, không lấy hai hiệu để tính EH trực tiếp giữa hai ứng viên. Với [ΔEH gốc −0,09576](../../lf_research/ca_six_pairs.csv), 180 cặp câu và seed, cần tối thiểu 18 lượt thay đổi trên 1.440 lượt nếu ghép đúng **mẫu LFstart2 đã đóng băng**, để vượt EGI trên mẫu này. Không phải ngưỡng xác nhận tổng thể, không dùng nếu chưa tái tạo đúng luật sau sàn và ghép với cùng EGI.

**Ví dụ bằng tay, số giả định.** $M=6$, $k=2$, prior đều, không STOP, sàn không ràng buộc, lấy $\theta=\log 2$ tại bước này, bước sau trở về đều. Khi đó $p=1/3$, $\rho_1=1/5$, $\rho_0=2/5$, $z_1=1/9$, $z_0=1/4$. 0.1 chuyển $d_1=4/135\approx0,02963$. 0.2 chuyển thêm $d_0=0,10$. Sau 00, $M'=4$, chọn riêng trái ở bước kế tiếp có xác suất $2/6=1/3$ và nếu lại 00 thì cuối cùng buộc ghi chung. Mức tăng xác suất trái trước so với 0.1 là $0,10/3=3,33$ điểm phần trăm. Lượng 0,10 không thể được gọi là tăng 10 điểm accuracy.

**Phản ví dụ.** Nếu kết quả đúng tất định sau mọi 01 nhưng luôn sai sau 00, vì vị trí đồng hành thay thế làm hỏng mẫu trả lời chẳng hạn, thì dù xác suất đúng thứ tự tăng nghiêm ngặt, ΔAccuracy một bước với tiếp diễn chung bằng $-d_0$. Có thể tạo ngược lại bằng đảo nhãn. Nếu mọi nhánh luôn dẫn cùng một nhóm đúng thì ΔEH bằng 0 dù $d_0>0$. Chính xác hơn, với cùng tiếp diễn $\pi$ và xác suất đến nhóm $g$ sau từng hành động, tác động thêm là $d_0(K^\pi_{g,00}-K^\pi_{g,01})$. Với nhiều bước thay $h_B$ trong phép cộng gia số bằng giá trị cuối theo $B$ và cộng hết lịch. Dấu chưa biết. Không có lý do để lấy $dw$ làm cận Brier của nhánh mới.

### Gaps

- Đích tới của định lý là thứ tự vật lý của một cặp cố định được khởi tạo từ cùng trạng thái. Thứ tự trung bình của mọi cặp, thời gian tuyệt đối ghi trái, sự đổi nhóm đúng và độ trễ thực thi đều cần đo riêng.

## 3. Điều kiện khả thi, cách triển khai và cách bác bỏ

### Takeaway

Với $k=2$, có công thức trực tiếp cho dấu của hai ràng buộc STOP. Có thể kiểm tra cơ hội hành động, đo độ nhạy phản thực và tách hiệu ứng thứ tự trước khi mở rộng đánh giá.

### Cited Findings

- [Đặc tả gốc, §§10–11,14–15](../../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md) quy định ngưỡng ước lượng, lấy mẫu và fork. [Khóa Phase II, §§2–6](../../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md) quy định A3, B1 và C2, đối chứng ngẫu nhiên khớp KL và exposure, DEV 101/202 và fork 303.
- [How Much Dependency Can a Marginal Rule See?](https://arxiv.org/abs/2611.31990) cảnh báo về chỉ mục đọc logit giữa Dream và LLaDA và tách dự đoán mức phụ thuộc của một tập cố định khỏi lợi ích của decoder.
- [Đặc tả sàn đã dùng](../../leftloop/policy.py), [prior và exposure trong mã](../../../../src/rcd_sampler.py) và [bảng LFstart2](../../lf_research/ca_six_summary.csv) cho phép kiểm tra đối chiếu hành vi trước khẳng định cùng luật.

### Inferences

**Dấu của ràng buộc.** Đặt $J$ là các vị trí ngoài $L,R$ với xác suất đơn tỷ lệ $\omega_j$, $\bar b=\sum_j\omega_j b_j/\sum_j\omega_j$, $B_2$ là kỳ vọng $D$ khi chọn hai vị trí khác nhau trong $J$ với trọng số tích. Vì $L,R$ đứng trước mọi vị trí trong $J$,
$$D_{11}=b_L+(1-e_L)b_R,\quad D_{10}=b_L+(1-e_L)\bar b,\quad D_{01}=b_R+(1-e_R)\bar b,\quad D_{00}=B_2.$$
Nhánh 1 cho phép khi $(1-e_L)(\bar b-b_R)\le0$. Nhánh 0 cho phép khi $B_2-\bar b\le b_R-e_R\bar b$. Điều kiện này có thể chặt khi $R$ hầu như chắc chắn là nội dung mà hai vị trí thay thế dễ STOP. Khi mọi $b_i=0$, hai guard bằng nhau và được phép. Nếu $e_R=0$ và ít nhất hai $b_j$ khác nhau, $B_2>\bar b$ nên nhánh mới tắt. Chứng minh cho $i<j$ có $D(\{i,j\})=b_i+(1-e_i)b_j\ge\max(b_i,b_j)$ vì $b_i\ge e_i b_j$. Lấy hai mẫu i.i.d. theo trọng số đơn rồi điều kiện chúng khác ID. Với ngưỡng bất kỳ, khối lượng nhóm thấp là $l$, nhóm cao là $h=1-l$, tổng bình phương xác suất từng nhóm là $u,v$. Xác suất cả cặp thuộc nhóm thấp bằng $(l^2-u)/(1-u-v)\le l$ do $lh+hu-lv\ge lh-lh^2\ge0$, nghiêm khi $lh>0$. Do đó kỳ vọng cực đại ít nhất $\bar b$, nghiêm nếu các $b_j$ không đồng nhất. **Rủi ro chính** là nhánh 0 chỉ hoạt động mạnh ở vùng STOP hoặc tất cả rủi ro bằng 0. Phải phân tầng theo $e_R=0$, $e_R>0$, $B_2-\bar b$, dấu hai guard và vị trí sau biên. Không tự nới guard khi thấy kết quả.

**Thuật toán đủ để hiện thực.** Tại mỗi bước thực hiện một forward cùng phân phối rank và lấy token của 0.1. Lưu tối đa 8 hàng xác suất nucleus của riêng lượt sinh. Tính $p=\max(p_0,\eta_t\ell_L)$ với $\eta=0$ ở t=0,1, sau đó 0,05. Giữ $\tau=0,15$, $\lambda=18$, $\delta=0,02$, $\beta=4$ để cô lập thay đổi. Dùng $u_s=(p_L^s(a)-p_L^s(b))/2$ với hai ID lexical được chọn ở bước hiện tại, $Z=[1,m_s,s-\bar s]$, $Y_s=p_R^s$, $r=(I-ZZ^\dagger)u$, $\gamma=\|r\|$, $\widehat\Delta=Y^\top r/\gamma^2$ và $w$ đúng §6. Dùng SVD FP64 khi đối chiếu, nhận hạng ở $\max(n,3)\epsilon_{mach}\sigma_{max}$. Tắt nếu có dưới 5 hàng hợp lệ, không đủ hai chiều dư sau khi loại $Z$, $\gamma/\sqrt n<0,01$, phần dư lớn hơn $0,02\sqrt n$, chuẩn ước lượng vượt $\sqrt2+0,02\sqrt n/\gamma$ hoặc không xác định chắc. Giữ trên hợp toàn bộ hỗ trợ sau nucleus. Dùng dấu STOP chính xác nếu chứng minh được bằng 0 về cấu trúc, nếu dấu không thể xác định do làm tròn thì giữ nguyên nhánh đó. Có thể dùng bảng W,T của §11 bốn lần ép/bỏ L,R, hoặc dùng duy nhất một bảng hậu tố trên $J$ để lấy $W_1, W_2, \bar b,B_2$. Tổng trọng số bốn nhóm trước sàn là $\omega_L\omega_R,\omega_L W_1,\omega_R W_1,W_2$ theo thứ tự 11,10,01,00. Tính log tổng và logit bằng hiệu log trọng số, tránh trừ xác suất gần 1. Khi $L,R$ không hợp lệ giữ đúng nhánh sàn hoặc prior của 0.1. Chọn một nhóm theo bốn khối lượng đã cho, rút tập đúng luật trong nhóm, rồi rút token độc lập theo vị trí. Chi phí thêm trên luật 0.1 là hằng số số nhóm, hậu tố $O(kM)$, cùng số forward. Cần đo thời gian thật và bộ nhớ.

**Thử bác bỏ trước khi tối ưu.** So prior, sàn riêng, 0.1, 0.2 và đối chứng đổi điểm thành hằng sao cho khớp liều dịch chuyển trên tập hiệu chỉnh độc lập. Không dùng khớp liều để thay đối chứng KL/exposure chính thức. Báo tần suất 01 và 11 đủ điều kiện, $d_0,d_1$, tỷ lệ quỹ đạo tách, xác suất 00 dẫn tới 10 trước khi cặp đóng, tỷ lệ 00 cuối cùng dẫn tới 11, khoảng cách đến thứ tự trái sang phải. Với fork tại cùng lịch sử so 00 với 01, hai nhánh có thể ghép cùng một vị trí đồng hành bằng lấy cặp rồi ghép theo phân phối biên thích hợp nếu chứng minh đúng biên. Mặc định lấy đúng hai luật bằng cùng nguồn số ngẫu nhiên, không ép chung một vị trí tùy tiện. Báo hiệu ứng ép lẫn hiệu ứng nhân $d_0$, tuyệt đối tránh thay fork chính thức. Kiểm tra $w$ ngoài mẫu bằng hai đồng hành độc lập từ 10 và U-statistic §14, đồng thời kiểm tra chênh lệch tiếp diễn 00−01 có thuận chiều với $w$ trên cùng tầng cường độ hay không. Nếu tăng thứ tự nhưng không cải thiện nhóm hợp lệ, giữ kết luận ở mức thứ tự. Nếu dịch chuyển chỉ nhờ STOP hoặc nếu đối chứng trái sang phải khớp liều cho kết quả tương đương, thu hẹp đóng góp về nhận diện dependency.

### Gaps

- Chưa chạy thí nghiệm, không có kết quả về liều tác động, khả năng hiệu chuẩn hoặc độ phủ của PCD. Chưa xác nhận tính mới tuyệt đối. Không chuyển ví dụ tính tay thành dự báo cho LLaDA hay Dream.
