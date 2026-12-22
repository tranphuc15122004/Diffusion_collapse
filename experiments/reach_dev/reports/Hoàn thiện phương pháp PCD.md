# PCD giữ cơ hội ghi trước

**Đề xuất PCD 0.2 bổ sung một quyết định còn thiếu trong PCD 0.1.** Khi mô hình sắp ghi riêng vị trí phải $R$ trong lúc vị trí trái $L$ còn bị che, decoder có thể giữ mở cả hai và ghi hai vị trí khác. Tại cùng trạng thái, quy tắc này giữ xác suất ghi $L$, giữ luật lấy token và không tăng rủi ro che nội dung do STOP so với 0.1. Với lịch ghi hai vị trí mỗi bước, có thể chứng minh xác suất $L$ đi trước $R$ của một cặp đã xác định không giảm, kể cả khi tín hiệu phụ thuộc dự báo sai. **Câu hỏi quyết định cho bài báo là liệu cơ hội này có giúp hoàn thiện thêm nhóm đáp án đúng khi cân bằng số lượt đúng.** Các kết quả dưới đây gồm suy dẫn toán học, ví dụ giả định và số liệu của các phương pháp cũ. PCD 0.2 chưa được triển khai hay đánh giá. Nên kiểm tra trần tác động bằng lịch ghi đã lưu đầu tiên.

## 1. Một cặp token có thể mất ngữ cảnh theo hai cách

Trên 30 câu CoverageQA DEV của LLaDA, LFstart2 đạt **9,435% Recall@8**, cao hơn TLC10 1,105 điểm phần trăm. Khi lấy cùng số lượt đúng với EGI theo từng câu và seed, LFstart2 lại thu được ít hơn 0,096 nhóm. GuardFloor hơn EGI 0,037 nhóm, song khi bỏ seed 404 đã dùng để chọn ứng viên, chênh lệch còn −0,016 nhóm. Cận dưới 95% của chênh lệch accuracy so với Det lần lượt là −5,97 và −4,17 điểm trên sáu seed, đều dưới ngưỡng −3. Đây là động cơ bảo vệ cơ hội khám phá của LFstart2 rồi đo riêng khả năng hoàn thiện đáp án ([so sánh ghép cặp](../lf_research/ca_six_pairs.csv), [kiểm tra khi bỏ 404](../lf_research/ca_six_results.csv)).

Gọi $L$ là MASK trái nhất trước STOP đầu tiên đã ghi và $R=L+1$ còn MASK trước cùng biên. Mỗi bước chọn hai vị trí. Nếu ghi đồng thời cả hai, phân phối dùng để rút token phải chưa thể phụ thuộc vào **giá trị vừa rút** bên trái. Nếu ghi riêng phải trước, cơ hội đó cũng mất vì vị trí đã ghi không mở lại. [PCD 0.1, §8](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md#L334) xử lý tình huống đầu. Bản 0.2 xử lý cả hai với cùng điểm số và hai phép kiểm tra rủi ro riêng.

| Nhóm | Ghi ở bước hiện tại | Điều xảy ra với cặp |
|---|---|---|
| $11$ | $L,R$ | Ghi cùng bước |
| $10$ | $L$ và một vị trí khác | $L$ đi trước, $R$ có thể dùng token vừa ghi ở bước sau |
| $01$ | $R$ và một vị trí khác | $R$ đi trước |
| $00$ | Hai vị trí khác | Cả hai còn mở, thứ tự chưa xác định |

**Đóng góp đủ hẹp để kiểm chứng** là tách hai chuyển đổi $11\to10$ và $01\to00$, giữ xác suất ghi trái tại cùng lịch sử, rồi đo tác động từng chuyển đổi lên số nhóm đúng. Đã có nhiều tiền lệ cho việc tách vị trí và khai thác lịch sử. Bảng sau nêu đối chiếu cần thiết để tránh gán lợi ích của một lịch đơn giản cho bộ dự báo phụ thuộc.

| Nghiên cứu gần nhất | Cơ chế đã có | Cách phân biệt khi kiểm chứng PCD |
|---|---|---|
| [ParallelBench, Hình 1](https://arxiv.org/html/2510.04767), [DUS](https://arxiv.org/html/2506.19037) | Ghép sai các phần của một thực thể khi ghi song song, lịch chọn vị trí cách nhau | So với giãn cách cố định. Ví dụ ghép hai tên thành phố đã có tiền lệ |
| [DAPD](https://proceedings.mlr.press/v306/kim26t.html), [CAPDEC](https://arxiv.org/html/2612.08309) | Dùng đồ thị attention hoặc tương đồng trạng thái ẩn để tách cặp phụ thuộc | Khớp số vị trí mỗi bước, báo chi phí lấy đặc trưng. So riêng với hành động chỉ tránh ghi chung |
| [SWD](https://arxiv.org/html/2604.17068), [DEMASK](https://arxiv.org/html/2604.02560) | Dùng biến động dự báo theo thời gian hoặc học ảnh hưởng giữa các vị trí | Kiểm tra tương phản hai ID tại $L$ có thêm thông tin ngoài độ ổn định riêng của $R$ hay không |
| [DOS](https://arxiv.org/html/2603.15340), [phân tích lại DOS](https://arxiv.org/html/2611.33823) | Ưu tiên vị trí đã có ngữ cảnh. Một phần lợi thế có thể trùng với thứ tự trái sang phải và cách xử lý EOS | So với trái sang phải, cùng STOP và lịch ghi. Đo khoảng cách thứ tự của từng luật với đối chứng này |
| [EGI](https://arxiv.org/html/2609.34509), [TLC](https://arxiv.org/html/2604.09921) | Thay lựa chọn ban đầu hoặc nhiệt độ chọn vị trí | Kiểm tra bao nhiêu lợi thế còn lại khi cơ hội chọn $L$ và cường độ thay đổi được kiểm soát |

Các bản thảo trên arXiv được dùng theo nội dung tác giả công bố. Chưa có cơ sở khẳng định tính mới tuyệt đối. Các phép chiếu, KL và điều kiện số sử dụng nền tảng trong *Deep Learning* của Goodfellow, Bengio và Courville ([chương 2](https://www.deeplearningbook.org/contents/linear_algebra.html), [3](https://www.deeplearningbook.org/contents/prob.html), [4](https://www.deeplearningbook.org/contents/numerical.html)). Cách tách mục tiêu, dữ liệu chọn tham số và chẩn đoán dựa theo [chương 5](https://www.deeplearningbook.org/contents/ml.html) và [11](https://www.deeplearningbook.org/contents/guidelines.html). Giải mã dLLM và các mệnh đề về PCD nằm ngoài phạm vi sách năm 2016.

## 2. Một luật chọn tập giữ nguyên cơ hội ghi trái

### Từ xác suất token đến mức sàn

Đặt $H_t$ là toàn bộ lịch sử riêng của một lượt, bao gồm dự báo hiện tại. Dùng Dream-v0-Instruct-7B và LLaDA-8B-Instruct BF16, tám lượt độc lập mỗi prompt, lịch toàn chuỗi $k=2$ vị trí chưa ghi mỗi bước, không mở lại. CoverageQA và bộ ngắn dùng 64 vị trí, 32 bước. InfChat dùng 128 vị trí, 64 bước. Mỗi bước có một forward. Dùng nhiệt độ 0,6, loại MASK, lấy confidence $s_j$ bằng xác suất lớn nhất trước nucleus, lấy token theo $p_j$ sau top-$p=0{,}95$. Giữ quy ước căn chỉnh logits từng mô hình và phân vai STOP, FMT, LEX của dự án. LEX có thể chứa mảnh từ hoặc dấu câu ([đặc tả 0.1, §§3 và 10](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md#L77), [cảnh báo căn chỉnh Dream và LLaDA](https://arxiv.org/html/2611.31990)).

Gọi $\mathcal M$ là tập MASK còn lại, $M=|\mathcal M|$, $B$ là vị trí STOP đã ghi sớm nhất hoặc độ dài chuỗi nếu chưa có. Lấy $e_j=p_j(\mathrm{STOP})$, $\ell_j=p_j(\mathrm{LEX})$. Với $j<B$, $a_j$ bằng 1 cho LEX đã ghi, 0 cho FMT đã ghi và $\ell_j$ nếu còn MASK. Đặt

$$
b_i=\frac{\mathbf1\{i<B\}e_i\sum_{i<j<B}a_j}{\max(1,\sum_{j<B}a_j)},\qquad
D(S)=\sum_{i\in S}b_i\prod_{h\in S,\ h<i}(1-e_h).
$$

Tích phía sau $b_i$ đòi hỏi các vị trí đã chọn ở bên trái $i$ đều không tạo STOP mới. Do lấy token độc lập trong một bước, $D$ là phần khối lượng LEX dự báo hiện tại bị STOP mới đầu tiên che khuất theo kỳ vọng. Phép đo này không biết vị trí nào chứa đáp án đúng.

Dùng prior $P_0(S)\propto\prod_{j\in S}\omega_j$ trên tập con hai phần tử không thứ tự, với $\omega_j=\exp(s_j/0{,}15-18b_j)$. Đây là CP15 + Risk18. Tìm $L=\min\{j\in\mathcal M:j<B\}$. Nếu không có $L$, giữ $P_0$. Nếu có, gọi $p_0=P_0(L\in S)$, đặt $\eta_t=0$ khi $t=0,1$ và $0{,}05$ từ $t=2$. Luật sau sàn $P$ có

$$
p=P(L\in S)=\max(p_0,\eta_t\ell_L).
$$

Giữ nguyên luật trong hai nhóm có và không có $L$. Đây là nghiệm KL tối thiểu do phân rã KL thành KL nhị phân của biến cố và KL điều kiện. Trong [LFstart2](../leftloop/policy.py#L9), sàn bình phương chỉ áp cho MASK trái nhất, nên ràng buộc $p\ell_L\ge\eta_t\ell_L^2$ cho cùng nghiệm khi $\ell_L>0$. Với $\ell_L=0$ sàn vô hiệu ([mã giải sàn](../../../src/rcd_sampler.py#L526)). Tương đương về luật đòi hỏi cùng prior, nhiệt độ, mặt nạ, biên và tokenizer. Muốn khớp từng mẫu còn phải khớp nguồn ngẫu nhiên và thứ tự tiêu thụ của chúng. Nếu $R$ đã ghi hoặc $R\ge B$, giữ $P$.

### Dùng lịch sử để ước lượng độ nhạy và biết khi nào phải tắt

Khi cặp hợp lệ, chọn hai ID LEX có xác suất dương lớn nhất tại $L$, phá hòa bằng ID tăng dần. Gọi chúng là $a,b$ với xác suất hiện tại $p_a,p_b$ và $c=p_ap_b/(p_a+p_b)$. Dùng tối đa tám hàng liên tiếp kết thúc ở $t$ mà đúng hai tọa độ này còn MASK trước biên. Ở các hàng trước $L$ có thể chưa là MASK trái nhất. Dùng cùng hai ID đã chọn tại $t$, xác suất bằng 0 nếu ngoài nucleus của hàng cũ. Đặt

$$
m_s=p_L^{(s)}(a)+p_L^{(s)}(b),\quad
u_s=\tfrac12[p_L^{(s)}(a)-p_L^{(s)}(b)],\quad
Y_{s,:}=p_R^{(s)\top},
$$
$$
Z=[\mathbf1,m,s-\bar s],\quad \Pi=I-ZZ^\dagger,\quad
r=\Pi u,\quad \gamma=\|r\|_2,\quad
\widehat\Delta=Y^\top r/\gamma^2.
$$

Hồi quy loại mức nền, khối lượng của cặp và xu hướng tuyến tính theo thời gian. Giữ toàn bộ hợp các ID trong hỗ trợ nucleus của $R$, kể cả STOP. Với $n$ hàng, $\epsilon=0{,}02\sqrt n$ và $[x]_+=\max(x,0)$, đặt

$$
w=c\min\left(2,\left[\|\widehat\Delta\|_2-\epsilon/\gamma\right]_+^2\right),\qquad
\theta=4w\in[0,2].
$$

**Đặt $w=0$** khi thiếu hai ID dương, $n<5$, $n-\operatorname{rank}(Z)<2$, $\gamma/\sqrt n<0{,}01$, phép tính bất ổn, $\|\Pi Y-r\widehat\Delta^\top\|_F>\epsilon$ hoặc $\|\widehat\Delta\|_2>\sqrt2+\epsilon/\gamma$. Kiểm tra trước khi chia. Mốc 0,02 là giả định dự kiến cho DEV. Tại $\gamma/\sqrt n=0{,}01$, bán kính sai số đã là 2, nên qua kiểm tra hạng vẫn chưa đủ để tin điểm.

**Phạm vi của điểm.** Gọi $q_x$ là dự báo trung bình tại $R$ sau khi ép $x$ tại $L$ và rút vị trí cùng token đồng hành theo luật của nhóm $10$. Đặt $\Delta=q_a-q_b$. Nếu $Y=ZA+u\Delta^\top+E$ và $\|E^\top r\|\le\epsilon\gamma$, thì $\widehat\Delta-\Delta=E^\top r/\gamma^2$ và $w\le V_{ab}=c\|\Delta\|^2$. Đó là phần phương sai do hai lựa chọn bên trái. Một biến ngữ cảnh chung có thể làm $Y$ biến thiên đúng theo $u$ dù $\Delta=0$, khiến phần dư khớp bằng 0 mà dự báo sai. Hai kiểm tra tương thích ở trên chỉ là điều kiện cần dưới giả thiết mạnh hơn $\|E\|_F\le\epsilon$. Đặc biệt, $V_{ab}$ mô tả bước **đã ghi trái**. Trong $00$ cả hai còn mở. Dùng cùng $\theta$ cho $01\to00$ là giả thuyết thiết kế tiết kiệm tham số, chưa có cận Brier cho nhánh mới ([suy dẫn gốc, §§4–6 và 8.6](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md#L144)).

### Nghiệm tối ưu trong bốn nhóm

Gọi $G_{ir}$ là biến cố hai chỉ báo chọn $L,R$ lần lượt bằng $i,r\in\{0,1\}$. Viết $P_{ir}=P(\cdot\mid G_{ir})$, $D_{ir}=\mathbb E_{P_{ir}}D(S)$, $\pi_1=p$, $\pi_0=1-p$ và $\rho_i=P(R\in S\mid\mathbf1_{\{L\in S\}}=i)$. Mỗi nhóm có trọng số bằng 0 được bỏ qua. Tìm một luật duy nhất

$$
Q=\sum_{i=0}^1\pi_i[(1-z_i)P_{i0}+z_iP_{i1}]
$$

để tối thiểu hóa $\mathrm{KL}(Q\Vert P)+\theta Q(R\in S)$ với $0\le z_i\le \rho_i$ và $(\rho_i-z_i)(D_{i0}-D_{i1})\le0$ **riêng cho từng $i$**. Khóa $z_i=\rho_i$ nếu một nhóm không khả thi, không còn bước sau, $w=0$ hoặc $i=0$ và $M<6$. Vì luật trong nhóm giữ nguyên, mục tiêu là tổng $\sum_i\pi_i[\mathrm{kl}(z_i\Vert\rho_i)+\theta z_i]$. Đạo hàm từng hạng chia cho $\pi_i>0$ là $\operatorname{logit}z_i-\operatorname{logit}\rho_i+\theta$, tăng nghiêm ngặt. Nghiệm duy nhất trên họ luật này là

$$
z_i=
\begin{cases}
\dfrac{\rho_i e^{-\theta}}{1-\rho_i+\rho_i e^{-\theta}},
&0<\rho_i<1,\ D_{i0}\le D_{i1},\ \text{nhánh được mở},\\
\rho_i,&\text{trường hợp còn lại}.
\end{cases}
$$

Đặt $d_i=\pi_i(\rho_i-z_i)$ và gọi $Q^{(1)}$ là PCD 0.1, tương ứng với việc khóa $z_0=\rho_0$. Tại **cùng** $H_t$,

$$
Q-P=d_1(P_{10}-P_{11})+d_0(P_{00}-P_{01}),\qquad
Q-Q^{(1)}=d_0(P_{00}-P_{01}).
$$

Hỗ trợ các nhóm rời nhau nên $\mathrm{TV}(Q,P)=d_0+d_1$ và $\mathrm{TV}(Q,Q^{(1)})=d_0$. Chênh lệch rủi ro với 0.1 là $d_0(D_{00}-D_{01})\le0$, dẫn đến $\mathbb E_QD\le\mathbb E_{Q^{(1)}}D\le\mathbb E_PD$. Sàn có thể đã tăng rủi ro so với $P_0$. Những bất đẳng thức một bước chưa kiểm soát rủi ro tích lũy hoặc độ đúng của đầu ra. Vì mẫu vị trí được rút trước khi xem mẫu token, xác suất cùng chọn $L$ và ghi LEX tại đó vẫn là $p\ell_L$.

Với $z(t)=\sigma(\operatorname{logit}\rho-t)$, đạo hàm theo $t$ của $\mathrm{kl}(z(t)\Vert\rho)$ bằng $t z(t)(1-z(t))\le t/4$. Tích phân cho $\mathrm{KL}(Q\Vert P)\le\theta^2/8$ và $\mathrm{KL}(Q\Vert Q^{(1)})\le(1-p)\theta^2/8$. Bản 0.1 có trần $p\theta^2/8$ so với $P$. **Cùng số forward vẫn cho phép 0.2 đổi thứ tự mạnh hơn**. Đây là lý do cần đối chứng có cường độ dịch chuyển tương đương.

## 3. Xác suất trái đi trước tăng có điều kiện, độ phủ vẫn có thể giảm

### Định lý cho chính cặp đang mở

Bắt đầu từ cùng một lịch sử $H_*$ và cố định cặp tọa độ $L,R$ hợp lệ ở đó. Giả sử mọi bước ghi hai MASK, số MASK chẵn, tiếp tục đến hết lịch, không đổi khối, không tái che và prior có hỗ trợ đầy đủ. Ký hiệu $T_L,T_R$ là thời điểm ghi thật, $\sigma=\min(T_L,T_R)$. Khi đó

$$
\boxed{\Pr_Q(T_L<T_R\mid H_*)\ge
\Pr_{Q^{(1)}}(T_L<T_R\mid H_*).}
$$

**Chứng minh.** Khi cặp còn mở, mọi MASK khác đều nằm sau $R$, nên một STOP mới trong nhóm $00$ không thể che cặp. Gọi $h(H)$ là xác suất trái đi trước nếu tiếp tục bằng 0.1, lấy bằng chỉ báo thành công khi thứ tự đã xác định. Sau $10,11,01$, giá trị lần lượt là $1,0,0$. Sau $00$, giá trị là $h(H')\in[0,1]$. Hai luật chỉ khác nhau ở chuyển đổi $01\to00$, vì vậy $\mathbb E_Q[h(H')\mid H]-h(H)=d_0(H)\mathbb E_{00}[h(H')\mid H]$. Kỳ vọng trong $00$ bao gồm cả lấy token. Cộng các gia số đến và gồm $\sigma$ theo quỹ đạo $Q$ cho đẳng thức

$$
\Pr_Q(T_L<T_R\mid H_*)-\Pr_{Q^{(1)}}(T_L<T_R\mid H_*)
=
\mathbb E_Q\!\left[\sum_{t\le\sigma}d_{0,t}\,
\mathbb E_{00}[h(H_{t+1})\mid H_t]\ \middle|\ H_*\right]\ge0.
$$

Nếu $M\ge6$, sau $00$ còn ít nhất bốn MASK nên bước sau có xác suất dương chọn $10$. Do đó mức tăng là nghiêm ngặt nếu xác suất gặp $d_0>0$ trước khi cặp đóng là dương. Với $M=4$, sau $00$ buộc ghi chung ở bước cuối, giải thích điều kiện tắt. Chứng minh vẫn cho bất đẳng thức yếu khi yêu cầu thêm token $L$ thuộc LEX. Muốn tăng nghiêm ngặt ở biến thể này cần xác suất dương ghi LEX trước $R$ trong tiếp diễn. Không suy ra phát biểu về các cặp được từng luật tự chọn sau khi lịch sử đã phân kỳ.

**Ví dụ tính tay.** Cho sáu MASK có trọng số bằng nhau, không STOP, sàn không ràng buộc, $\theta=\log 2$ ở bước này và các bước sau lấy đều. Ta có $p=1/3$, $\rho_1=1/5$, $\rho_0=2/5$, $z_1=1/9$, $z_0=1/4$. Bản 0.1 chuyển $d_1=4/135$. Bản 0.2 chuyển thêm $d_0=0{,}10$. Sau $00$ có hai trong sáu tập chọn riêng trái ở bước kế tiếp, nên mức tăng xác suất trái đi trước là $0{,}10/3$, tức **3,33 điểm phần trăm**. Đây là mức tăng của biến cố thứ tự.

### Khi kiểm tra STOP chặn hoàn toàn nhánh mới

Gọi $\mathcal J=\mathcal M\setminus\{L,R\}$, $\bar b$ là trung bình $b_j$ theo trọng số $\omega_j$ trong $\mathcal J$, và $B_2$ là kỳ vọng $D$ của cặp khác nhau lấy theo trọng số tích trong $\mathcal J$. Vì các vị trí này đều sau $R$,

$$
\begin{array}{ll}
D_{11}=b_L+(1-e_L)b_R,& D_{10}=b_L+(1-e_L)\bar b,\\
D_{01}=b_R+(1-e_R)\bar b,& D_{00}=B_2.
\end{array}
$$

**Điều kiện chuyển $01\to00$ là $B_2-\bar b\le b_R-e_R\bar b$.** Khi $e_R=0$ và các $b_j$ không đồng nhất, điều kiện này luôn thất bại. Thật vậy, với $i<j$ thì $b_i\ge e_i b_j$ theo tổng khối lượng bên phải, nên $D(\{i,j\})\ge\max(b_i,b_j)$. Có thể rút hai vị trí độc lập theo trọng số đơn rồi điều kiện chúng khác nhau để được luật cặp. Với một ngưỡng chi phí, gọi $l,h$ là xác suất đơn thuộc nhóm thấp, cao và $u,v$ là tổng bình phương các xác suất đơn tương ứng. Xác suất cả cặp đều thấp là $(l^2-u)/(1-u-v)\le l$ vì $lh+hu-lv\ge lh-lh^2\ge0$, nghiêm khi $lh>0$. Do đó $B_2\ge\bar b$, nghiêm nếu có hai mức chi phí khác nhau.

Khi tất cả $b_i=0$, cả hai phép kiểm tra rủi ro đều cho phép trì hoãn. Cần báo riêng trường hợp này, trường hợp $e_R>0$ và trường hợp $e_R=0$ nhưng $b_j$ có biến thiên. Nếu hiệu ứng chỉ xuất hiện khi STOP chi phối, kết luận khoa học cần giới hạn ở việc xử lý dừng.

### Phản ví dụ cho cầu nối từ nhạy cảm đến giảm collapse

Ví dụ giải tích có hai nhóm đúng $AA,BB$. Token trái chọn đều $A,B$. Trên trục $A,B,C$, sau khi biết trái, cho $q_A=(0.5,0.4,0.1)$ và $q_B=(0,0.1,0.9)$. Biên phải đúng bằng trung bình $(0.25,0.25,0.5)$. Giả sử vị trí đồng hành không ảnh hưởng. Khi ghi chung độc lập, xác suất hai nhóm đúng là $(0.125,0.125)$. Khi ghi trái trước, chúng thành $(0.25,0.05)$. Dù $V_{ab}=0{,}245$ và accuracy tăng từ 25% lên 30%, số nhóm kỳ vọng với hai hit độc lập giảm từ 1,5 xuống $1+2(5/6)(1/6)\approx1{,}278$. Recall@8 kỳ vọng cũng giảm từ $1-0.875^8\approx65{,}64\%$ xuống $1-(0.75^8+0.95^8)/2\approx61{,}82\%$ theo [công thức độ phủ](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md#L622). Trong nhánh mới, nếu $00$ làm hỏng định dạng còn $01$ luôn đúng, riêng việc chuyển khối lượng còn có thể làm accuracy giảm $d_0$. Do đó cả tín hiệu lẫn phép đổi thứ tự đều cần kiểm chứng bằng đáp án cuối.

## 4. Có thể loại một cấu hình yếu trước khi sinh thêm

### Lấy mẫu đúng và ghi lại điều cần kiểm tra

Với $k=2$, đặt $W_l$ là tổng trọng số tích của các tập $l$ vị trí trong $\mathcal J$. Bốn khối lượng trước chuẩn hóa của $P_0$ theo thứ tự $11,10,01,00$ là $(\omega_L\omega_R,\omega_LW_1,\omega_RW_1,W_2)$. Chuẩn hóa để lấy $p_0$ và $\rho_i$. Sàn chỉ đổi $\pi_i$. Dùng bảng hậu tố $W_{j,l}$ và tổng trọng số nhân rủi ro $T_{j,l}$, với dấu phẩy trên biểu thị hàng sau $j$,

$$
W_{j,l}=W'_l+\omega_j W'_{l-1},\qquad
T_{j,l}=T'_l+\omega_j[b_jW'_{l-1}+(1-e_j)T'_{l-1}].
$$

Khởi tạo ở cuối $W_{\mathrm{end},0}=1$, các ô khác bằng 0 và bỏ chỉ số âm. Hàng đầu cho $\bar b=T_1/W_1$ và $B_2=T_2/W_2$ khi mẫu số dương. Rút $j$ với xác suất $\omega_jW'_{l-1}/W_{j,l}$ khi còn cần $l$ vị trí. Phân hoạch theo chọn hay bỏ $j$ chứng minh truy hồi, tích các tỷ số dọc đường cho đúng luật trọng số. Khi chỉ có sàn, dùng cùng cách tính cho tập bỏ $L$ rồi rút điều kiện chọn $L$ ([quy hoạch động 0.1](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md#L517)).

~~~text
Mỗi lượt độc lập đặt mọi vị trí ở MASK
Với t từ 0 đến T−1
    Tính dự báo một lần, cập nhật lịch sử tối đa 8 hàng
    Tính B, M, trọng số và luật P0
    Nếu chỉ còn 2 MASK, lấy cả hai
    Nếu còn nhiều hơn 2 MASK và không có L, rút từ P0
    Nếu còn nhiều hơn 2 MASK và có L
        Tính p và luật P sau sàn
        Nếu cặp không hợp lệ hoặc w bằng 0, rút từ P
        Nếu cặp hợp lệ và w dương
            Tính bảng hậu tố trên các MASK ngoài cặp và bốn D
            Giải z1, z0 riêng, khóa z0 ở rho0 nếu M < 6
            Rút i theo Bernoulli(p), rồi rút r theo Bernoulli(zi)
            Chọn L khi i = 1, chọn R khi r = 1
            Rút 2−i−r vị trí còn lại bằng bảng hậu tố
    Rút token độc lập tại hai vị trí đã chọn rồi ghi cùng bước
    Lưu chỉ số thời gian, nhóm, điều kiện tắt, p, rho, z, D, w, d0, d1
Kết thúc lịch, cắt ở STOP đầu tiên và chấm bằng evaluator đã khóa
~~~

Các trường không xác định phải ghi là thiếu. Tách nguồn ngẫu nhiên lấy vị trí và token. Dùng log-sum-exp, logit từ hiệu log khối lượng, kiểm tra bằng SVD FP64 với ngưỡng hạng $\max(n,3)\epsilon_{\rm máy}\sigma_{\max}$. Nếu dấu chênh lệch rủi ro không xác định ổn định thì giữ nguyên nhánh. Khi mọi chi phí bằng 0 theo cấu trúc, cho phép bằng nhau. So với liệt kê mọi tập ở $M=2,4,6,8$ để kiểm tra chuẩn hóa, sàn, hai guard, KL, TV, luật token và tái lập 0.1 lúc khóa $z_0$. Mỗi bước thêm $O(kM)$ cho bảng và $O(n|\mathcal V|)$ cho hồi quy với số cột nhiễu cố định. Lưu dày toàn lịch sử cần $O(nN|\mathcal V|)$ cho mỗi lượt. Có thể lưu thưa toàn hỗ trợ nucleus. Đo bộ nhớ đỉnh và độ trễ thực tế bên cạnh số forward.

### Trần cơ hội từ các lượt LFstart2 đã lưu

Chỉ dùng phép kiểm này nếu đã đối chiếu được luật sàn, vị trí, tokenizer, checkpoint và bảng EGI cùng câu, seed, bộ chấm. [Lịch ghi](../../../src/llada_sampler.py#L544) đánh số từ 1. Trước bước $t$ tính từ 0, khôi phục MASK bằng `order > t`, lấy STOP đầu tiên trong các ID đã ghi ở `order ≤ t` và tập ghi bằng `order = t + 1`. Không nhìn ID tương lai khi dựng biên. Với 64 vị trí và hai vị trí mỗi bước, kiểm tra cặp còn mở, đủ năm hàng kể cả hiện tại. Tìm các lần $11$ ở $4\le t\le30$ và $01$ ở $4\le t\le29$. Đếm **lượt sinh phân biệt** có ít nhất một cơ hội. [Dữ liệu cũ](../rollout.py#L93) thiếu chuỗi phân phối để biết $w$, $d_i$ và rủi ro theo nhóm. Đây là trần cấu trúc, chưa có số đếm thực tế.

Để thấy lý do, trên lịch sử còn trùng nhau lấy tập theo $P$. Chỉ nếu gặp $i1$ mới chuyển sang tập theo $P_{i0}$ với xác suất $u_t=d_i/(\pi_i\rho_i)$, bằng 0 nếu không hợp lệ. Phép ghép này có đúng hai luật biên. Với đồng xu chuyển độc lập, điều kiện trên đường $P$ đã lưu, xác suất tách bằng $1-\prod_t(1-u_t)$. Nếu có $n_*$ cơ hội cấu trúc, $u_t\le1-e^{-\theta}\le1-e^{-2}$ nên xác suất tách tối đa $1-e^{-2n_*}$. Khi so 0.2 riêng với 0.1, phải đếm $01$ trên đường **0.1**. Không suy ra trần đó từ đường LFstart2.

Với bộ tám mẫu ứng viên $y$, tám mẫu EGI cố định $r$, số hit $h_y,h_r$, đặt $m=\min(h_y,h_r)$ và $f(y,r)=U_y(m)-U_r(m)$. Khi có $h$ hit và $h_g$ hit thuộc nhóm $g$, công thức lấy mẫu không hoàn lại cho

$$
U(m)=\sum_g\left[1-\binom{h-h_g}{m}/\binom hm\right],\qquad U(0)=0.
$$

Quy ước tổ hợp không đủ phần tử bằng 0 ([Hurlbert, 1971](https://ricottalab.com/wp-content/uploads/2015/10/hurlbert-1971.pdf), [mã tính trong dự án](../leftloop/fused_metrics.py#L8)). Đổi một kết quả trong $y$ làm $f$ đổi nhiều nhất một nhóm. Khi $m$ cố định, ghép bằng thứ tự ngẫu nhiên chung của các hit rồi lấy $m$ phần tử đầu, khác tối đa một phần tử. Khi $m$ tăng một, phía ứng viên dùng toàn bộ hit và tăng 0 hoặc 1 nhóm, phía EGI cũng tăng từ 0 đến 1 theo kỳ vọng. Đảo chiều cho trường hợp giảm.

Trên [đúng 180 ô câu–seed của LFstart2](../lf_research/ca_six_pairs.csv), khoảng thiếu $0{,}09576\times180\approx17{,}24$ đòi hỏi **ít nhất 18 lượt đổi nhãn** để hơn EGI trên mẫu ghép này. Các ô EGI có dưới hai hit luôn cho hiệu 0. Giữ cả ô LFstart2 ban đầu dưới hai hit nếu EGI đủ hit. Con số 18 là điều kiện cần cho mẫu cố định, chưa phải ước lượng hiệu quả hay ngưỡng tổng thể.

Có thể siết trần mà không thêm lượt sinh. Trong mỗi ô chỉ cho phép đổi tập lượt $A$ có cơ hội. Giữ histogram của phần ngoài $A$. Thử từng số hit mới $j=0,\ldots,|A|$ và gán từng hit mới cho nhóm chuẩn hiện có ít hit nhất, kể cả nhóm chưa thấy. Với $h,m$ đã cố định và $m>0$, lợi ích tăng tần số một nhóm từ $c$ lên $c+1$ là $\binom{h-c-1}{m-1}/\binom hm$, giảm dần theo $c$, nên cách gán này tối ưu trong bài toán cho phép mọi nhãn. Trừ $U_r(m)$ rồi lấy cực đại theo $j$. Nếu trung bình các cực đại vẫn không dương thì có thể dừng mục tiêu vượt EGI trên mẫu ghép đó. Nếu trần cao thì cần đo tiếp. Không dùng nhãn trong decoder.

## 5. Hai phép thử tách dự báo đúng khỏi tác động đúng

### Ép token để kiểm tra giả thiết nhận diện

Tại cùng $H$, rút một đồng hành $U$ gồm vị trí và token theo nhóm $10$, ép lần lượt $a,b$ ở trái với cùng $U$, đọc lại phân phối phải ở forward kế tiếp. Gọi $D_U=q_a^U-q_b^U$. Lặp bằng $U'$ độc lập. Khi đó $\mathbb E[c\langle D_U,D_{U'}\rangle]=V_{ab}$ do kỳ vọng của tích vô hướng giữa hai mẫu độc lập bằng bình phương chuẩn kỳ vọng. Giữ cả giá trị ước lượng âm. Đo điểm tắt, thấp và cao khi cặp có hai ứng viên, tách prompt hiệu chỉnh khỏi prompt kiểm tra. Đánh giá hướng của $\widehat\Delta$ và tần suất vi phạm $\gamma\|\widehat\Delta-\Delta\|/\sqrt n\le0{,}02$ với bất định từ nhiều đồng hành. Nếu điểm không dự báo ngoài mẫu tốt hơn Gini, biến động riêng của $R$ hoặc điểm hoán vị cùng tầng rủi ro, bỏ diễn giải nhận diện phụ thuộc. Các forward này là chi phí chẩn đoán riêng ([thiết kế fork 0.1](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md#L683)).

### Ép hành động để đo lợi ích trực tiếp trên equal-hit

**Đề xuất dùng bảy mẫu làm nền cho một vị trí thay thế trong bộ tám.** Ở cùng câu, cố định bảy đầu ra $Z_7$ độc lập từ $P$ và tám đầu ra đối chứng $r$ độc lập với việc chọn lịch sử hay hành động ép. Chấm một tiếp diễn $Y$ bằng $J(Y)=f(Z_7\cup\{Y\},r)$, hiểu phép hợp là thêm một phần tử có tính lặp. Chỉ bộ chấm sau sinh nhìn thấy những mẫu này. Tại $H$ đã chọn trước khi rút hành động, ép từng nhóm theo đúng luật nội nhóm, ghép nguồn ngẫu nhiên theo bước và tọa độ, dùng cùng tiếp diễn $P$. Không buộc hai nhánh giữ cùng một vị trí đồng hành nếu việc đó làm sai phân phối. Từ hiệu luật ở mục 2 suy ra

$$
\Delta_H\mathbb E J
=d_1\,\mathbb E[J(Y_{10})-J(Y_{11})]
+d_0\,\mathbb E[J(Y_{00})-J(Y_{01})].
$$

Đây là tác động của **một lần đổi hành động trên một lượt trong bộ tám**. Muốn đo riêng phần bổ sung của 0.2 so với 0.1, dùng nền và tiếp diễn 0.1, chỉ giữ hạng $d_0$. Báo cả chênh lệch khi ép và chênh lệch nhân trọng số tự nhiên. Với Recall@8, thay $J$ bằng chỉ báo $Y$ đúng và thuộc nhóm còn thiếu trong $Z_7$ chia cho số nhóm chuẩn. Với accuracy, dùng chỉ báo hit. Ghi thêm tỷ lệ cứu hit, mất hit, đổi nhóm, và sau $00$ có bao nhiêu lần ghi LEX bên trái trước khi ghi vị trí phải.

Không nhân một fork thuận lợi với tám để suy toàn bộ hiệu ứng. Có thể thay lần lượt từng lượt trong bộ tám, giữ những lượt trước theo luật mới và những lượt sau theo luật cũ. Trong từng lượt, cộng các chênh lệch một bước với tiền tố luật mới và tiếp diễn luật cũ theo [đồng nhất thức quỹ đạo](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md#L559). Cách phân rã này yêu cầu đúng phân phối lịch sử. Bảng rollout đầy đủ vẫn là kết quả chính.

### Quyết định trước khi dùng ngân sách cho xác nhận

| Phép kiểm | Tiêu chí đọc và hành động |
|---|---|
| Cơ hội can thiệp | Tách tỷ lệ đủ điều kiện, $w>0$, qua guard, $d_0,d_1$, xác suất tách thật. Nếu $d_0=0$ trên mọi trạng thái đã quan sát, báo không có bằng chứng cho lợi ích bổ sung của 0.2 trên các trạng thái đó |
| Tác dụng của nhánh mới | So ở cùng sàn bốn bản tắt cả hai, chỉ $11\to10$, chỉ $01\to00$, và cả hai. Thêm hai bản không sàn tắt/bật cả hai. Nếu $d_0$ có ý nghĩa thực tế mà hiệu ứng $00-01$ lên nhóm đúng âm rõ, bỏ nhánh mới ở vòng thiết kế kế tiếp |
| Giải thích cạnh tranh | So với hoãn điểm hằng và điểm hoán vị khớp cường độ, trái sang phải cùng STOP, thay confidence hoặc margin riêng của $R$. Nếu cách đơn giản tái tạo kết quả trong biên tương đương đã đặt trước, thu hẹp đóng góp về điểm phụ thuộc. CI rộng chỉ cho kết luận bất định |
| Đối chứng nhiễu chính thức | Hiệu chỉnh mới $Q_{\rm ctrl}$ theo KL so CP15 và exposure cộng $\sum_{i\in S}b_i$ trên cùng trạng thái cho từng mô hình và tác vụ. Dung sai là $\max(0.1|\mu|,\epsilon)$ với $\epsilon=0.001$ nat và $0.00001$ exposure tương ứng. Kiểm tra lại theo pha và trên quỹ đạo tự sinh. Báo cả $D$ chính xác |
| Fork bắt buộc | Seed 303, tiền tố Strict Det, lịch sử đủ điều kiện đầu tiên, một hành động ứng viên so với risk-only cùng prior, tám tiếp diễn mỗi nhánh, rút lại hành động và tiếp tục bằng Det. Tách các ca chỉ bật sàn và các ca $d_i>0$, ghi số câu đủ điều kiện và $m\ge2$ |

Theo [khóa Phase II, §§2–6](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md), DEV dùng seed 101 và 202, mỗi tác vụ chính 30 prompt, bộ ngắn 24 câu. Một seed có thể dùng để phát hiện lỗi trước khi mở rộng. Trên CoverageQA, **A3** yêu cầu Recall@8 tăng so với Det và cận dưới CI 95% ghép cặp của ΔAccuracy ít nhất −3 điểm phần trăm. **B1** yêu cầu tăng equal-hit, giữ cùng ngưỡng accuracy với từng đối chứng CP15 + Risk18 và $Q_{\rm ctrl}$, có fork hỗ trợ. **C2** yêu cầu A3 và Recall@8 cao hơn từng đối thủ EGI, TLC10, PL15, M3 và RCD-05. Vượt EGI về equal-hit là mục tiêu bổ sung. Giữ bộ chấm chính, tách kiểm tra nhạy cảm với alias. Đối chiếu prompt thực tế vì [cấu hình official](../../../configs/official_baselines_b200.yaml#L13) có mặc định QA khác [F3](../../../scripts/run_stage2f_b200.py#L523) và [LFstart2](../rollout.py#L94).

Mỗi mô hình phải đạt riêng. Trên InfChat, kiểm tra SVP và Distinct-K-Valid so với Det, SVP so với M3 sau Holm và thứ hạng SVP trước EGI, TLC10, PL15, RCD-05. So độ khác biệt ngữ nghĩa có điều kiện với M3 và $Q_{\rm ctrl}$ trên hỗ trợ chung, tách đóng góp của tỷ lệ cặp hợp lệ. Compliance bộ ngắn phải đạt 85%, Rep4 trung bình dưới 2% riêng cho InfChat và bộ ngắn. Lấy trung bình seed trong prompt, bootstrap theo prompt 5.000 lần, đổi dấu ghép cặp hai phía 10.000 lần, seed thống kê 42. Hiệu chỉnh Holm riêng theo họ A2 hai phép, B mười phép và C mười tám phép nếu tuyên bố thắng thống kê. Việc thêm seed trên DEV không tạo tập xác nhận độc lập. Khóa prompt mới ngoài Phase C và toàn bộ cấu hình trước xác nhận. Giữ nguyên test niêm phong.

## Kết luận

Kết quả đáng tìm nhất là **nhánh $01\to00$ tăng phần đóng góp của những đáp án đúng còn thiếu trong bảy lượt kia** sau khi kiểm soát STOP, cơ hội chọn trái và cường độ thay đổi. Nếu xác suất trái đi trước tăng mà đóng góp này không tăng, nhóm tác giả có thể định vị chính xác chỗ giả thuyết đứt gãy giữa thứ tự ghi và khả năng tiếp cận đáp án. Khi ấy nên giữ 0.1 làm đối chứng cơ chế và tránh chuyển một kết quả về thứ tự thành tuyên bố phục hồi nhóm đáp án.
