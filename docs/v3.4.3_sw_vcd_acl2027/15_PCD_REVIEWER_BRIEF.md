# Precedence-Constrained Decoding

**Khi nào nên để một token chờ thêm một bước?**

Trong mô hình ngôn ngữ khuếch tán, nhiều vị trí có thể được điền cùng lúc. Một lựa chọn đúng ở đầu câu chỉ giúp hoàn thiện câu trả lời nếu mô hình còn cơ hội dùng nó làm ngữ cảnh. **PCD tạo cơ hội ghi nội dung ở bên trái. Sau đó, với cùng xác suất ghi bên trái, PCD có thể để vị trí kế bên chờ thêm ngữ cảnh.**

### Một ví dụ minh họa

Giả sử chỉ có hai đáp án đúng, *New York* và *San Diego*. Mỗi từ chiếm một vị trí. Khi cả hai vị trí còn trống, mỗi lựa chọn có xác suất $1/2$. Nếu biết từ đầu, giả sử mô hình dự đoán từ sau phù hợp với xác suất 0,9. Bảng ghi xác suất của **cả cặp**.

| Cách ghi | New York | New Diego | San York | San Diego | Tổng đúng |
|:--|--:|--:|--:|--:|--:|
| Cùng bước | 25% | 25% | 25% | 25% | **50%** |
| Trái trước | 45% | 5% | 5% | 45% | **90%** |

Ở cả hai hàng, *New* và *San* đều xuất hiện 50%. Khác biệt nằm ở cách ghép hai phần. Hai vị trí đều không dự đoán STOP, nên chỉ đo xác suất dừng sẽ bỏ sót trường hợp này. **Trong số câu đúng, hai thành phố vẫn chia đều 50–50.** Ví dụ này giải thích lợi ích tiềm năng cho accuracy và lý do cần kiểm tra riêng độ phủ.

### Ba quan sát dẫn đến thiết kế

**Độ phủ.** Khoảng cách về số nhóm đúng đã xuất hiện ở [mô hình nền](../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md). Gần hơn với câu hỏi về decoder, [trên cùng Dream](02_EVIDENCE_MAP.md), hai luật chọn vị trí có cùng 100 lượt đúng trên 160 lượt nhưng tiếp cận 31 và 37 nhóm. Cần đo cả độ đúng lẫn độ phủ theo từng câu.

**Dừng.** Trên [Dream InfChat](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md), cấm STOP đầu câu giảm tỷ lệ rỗng từ 10% về 0, trong khi SVP vẫn là 0,107. Cần bảo vệ nội dung có thể bị che và giữ khả năng dừng hợp lệ.

**Thứ tự.** Khi chọn vị trí độc lập với token vừa lấy, [đổi thứ tự ghi](02_EVIDENCE_MAP.md) đưa số nhóm từ 27 lên 37 trên Dream và 23 lên 29 trên LLaDA. Số lượt đúng cũng đổi. Kiểm định cân bằng hit còn bất định ($p=0.156$ và $0.375$).

### Đóng góp được đề xuất

[Jeon và cộng sự](https://arxiv.org/abs/2609.34509) phân tích việc lọc token qua luật chọn vị trí. [Kim và cộng sự](https://arxiv.org/abs/2603.12996) dùng attention để tránh ghi song song những vị trí phụ thuộc. PCD khai thác biến thiên của **hai ứng viên cụ thể** trong lịch sử dự đoán để quyết định khi nào nên tách một cặp vị trí. Decoder dùng lại các lượt tính sẵn có.

> **Giả thuyết cần kiểm tra.** Nếu hai lựa chọn trái dẫn đến hai dự đoán phải khác nhau, giữ vị trí phải mở có thể giúp hoàn thiện nhiều đáp án đúng hơn. Các kết quả trên là chẩn đoán trước phương pháp. PCD chưa được đánh giá.

## 1. Hai quyết định của decoder

Ghi một token nghĩa là cố định token đó đến cuối lượt sinh. Tại mỗi bước, gọi $H$ là lịch sử gồm cả các dự đoán hiện tại. Từ $M$ vị trí còn che bởi MASK, decoder chọn tập $S$ gồm đúng $k$ vị trí. $L$ là MASK hợp lệ trái nhất trước STOP đầu tiên đã ghi, $R=L+1$ nếu còn mở trước biên đó. Khi $k=2$, $J$ là một vị trí khác.

| Hành động | Ghi ở bước này | Điều mô hình có thể làm tiếp |
|:--|:--|:--|
| $C$ · Ghi chung | $L,R$ | Hai token đã cố định |
| $F$ · Ghi trái trước | $L,J$ | Dự đoán lại $R$ khi đã thấy $L$ |
| $A^c$ · Bỏ qua trái | Hai vị trí ngoài $L$ | Giữ nguyên luật sau bước đặt sàn |

Đặt $A=C\cup F=\{L\in S\}$. **Khám phá** điều chỉnh $\Pr(A)$. **Hoàn thiện** điều chỉnh $\Pr(C\mid A)$. Can thiệp thứ hai phải thay cả vị trí đồng hành vì $k$ cố định. Giữ $R$ mở chỉ cho phép mô hình dự đoán lại ở bước sau, không buộc nó ghi $R$ ngay lúc đó.

### Luật tham chiếu và rủi ro STOP

Chọn tập trước khi rút token. Gọi $p_i$ là phân phối lấy mẫu ở vị trí $i$, $e_i$ là xác suất gặp token kết thúc (STOP), $\ell_i$ là xác suất gặp token nội dung (LEX). Gọi $B$ là vị trí STOP đầu tiên đã ghi hoặc độ dài canvas nếu chưa có. Với $j<B$, đặt $v_j$ bằng 1 cho LEX đã ghi, 0 cho định dạng, và $\ell_j$ cho MASK. Đặt

$$
b_i=\frac{\mathbf1\{i<B\}\,e_i\sum_{i<j<B}v_j}{\max(1,\sum_{j<B}v_j)},\qquad
D(S)=\sum_{i\in S} b_i\prod_{h\in S,\,h<i}(1-e_h).
$$

**Vì sao có tích?** STOP tại $i$ chỉ là STOP mới đầu tiên khi mọi vị trí được chọn trước nó đều không dừng. Độc lập của các lần lấy token cho đúng tích trên. Cộng các trường hợp rời nhau cho phần khối lượng hiện tại dự kiến bị che, $0\le D\le1$.

Luật tham chiếu trên tập có $|S|=k$ là $P_0(S)\propto\prod_{i\in S}\omega_i$, với $\omega_i=\exp(s_i/\tau-\lambda b_i)$ và $s_i$ là xác suất lớn nhất trước nucleus. Luật này phạt tổng rủi ro của từng vị trí. Bước hoàn thiện dùng $D$ chính xác.

### Mệnh đề 1 · Bảo vệ cơ hội ghi nội dung

Đặt $p_0=P_0(A)$. Chọn $P$ gần $P_0$ nhất theo $\mathrm{KL}(P\|P_0)$ với $P(A)\ge\eta_t\ell_L$, $0\le\eta_t<1$. Nghiệm giữ luật bên trong $A,A^c$ và có

$$
\boxed{p=P(A)=\max(p_0,\eta_t\ell_L).}
$$

*Chứng minh.* Tách KL thành KL Bernoulli của khối lượng $A$ và hai KL có điều kiện. Hai số sau đạt cực tiểu 0 khi giữ nguyên luật trong nhóm. KL Bernoulli lồi nghiêm ngặt, nhỏ nhất tại $p_0$, nên lấy mức khả thi gần nhất. Vì $S$ độc lập với các token tiềm năng khi biết $H$, $\Pr(X_i=x\mid i\in S,H)=p_i(x)$ nếu xác suất chọn dương. Không có MASK nào trước $L$ có thể che nó ngay bước này. Cơ hội ghi LEX tại $L$ vì thế bằng $p\ell_L\ge\eta_t\ell_L^2$. $\square$

> **Ví dụ đặt sàn.** Với cơ hội ban đầu 2%, xác suất nội dung 80% và $\eta_t=0.05$, cơ hội chọn $L$ tăng lên 4%. Xác suất ghi nội dung ở đó tăng từ 1,6% lên 3,2%. Nếu $p_0$ đã vượt 4%, bước này giữ nguyên phân phối.

## 2. Đo giá trị của việc chờ

Ta muốn biết dự đoán bên phải sẽ thay đổi bao nhiêu **khi thay token bên trái**, sau khi giữ các quyết định còn lại giống nhau.

### Phép so sánh phản thực

Tại cùng $H$, xét hành động $F$. Rút các vị trí đồng hành và token của chúng theo $P(\cdot\mid F)$ và luật lấy token. Gọi chung chúng là $U$. Giữ cùng $U$ giữa hai nhánh, ép $X_L=x$ rồi đọc phân phối $q_x^U$ ở $R$ tại bước kế tiếp. Đặt $q_x=\mathbb E_U q_x^U$. Đây là đại lượng để định nghĩa và kiểm chứng. Decoder không chạy các nhánh này.

Với $X\sim p_L$ và $\bar q=\mathbb E q_X$, định nghĩa độ nhạy

$$
\boxed{V=\mathbb E\|q_X-\bar q\|_2^2
=G(\bar q)-\mathbb E G(q_X)},\qquad G(q)=1-\|q\|_2^2.
$$

*Chứng minh.* Khai triển bình phương cho $V=\mathbb E\|q_X\|^2-\|\bar q\|^2$. Thêm bớt $\bar q$ còn cho $\mathbb E\|q_X-p_R\|^2=V+\|\bar q-p_R\|^2$ vì tích chéo có kỳ vọng 0. Số hạng cuối là dịch chuyển chung, có thể lớn ngay cả khi mọi $q_x$ giống hệt nhau. $\square$

**Giá trị dự báo.** Nếu $Y$ là token giả định lấy từ $q_X$, mất mát Brier của dự đoán $v$ là $\|\mathbf e_Y-v\|^2$ với $\mathbf e_Y$ là vector đơn vị. Khai triển cho kỳ vọng $G(\bar q)+\|v-\bar q\|^2$. Khi biết $X$, mất mát tối thiểu trung bình là $\mathbb E G(q_X)$. Vậy $V$ là phần giảm của sai số dự báo tối thiểu khi biết $X$. Đối tượng dự báo là phản ứng của mô hình, chưa có nhãn đúng của câu hỏi.

### Mệnh đề 2 · Chỉ cần hai ứng viên để có một cận dưới

Chọn hai ID nội dung có xác suất dương lớn nhất tại $L$, gọi là $a,b$. Viết $p_a=p_L(a)$, $p_b=p_L(b)$, $\Delta=q_a-q_b$ và $c=p_ap_b/(p_a+p_b)$. Khi đó

$$
V\ge V_{ab}=c\|\Delta\|^2,\qquad 0\le V_{ab}\le 1/2 .
$$

*Chứng minh.* Đặt $q_{ab}=(p_a q_a+p_b q_b)/(p_a+p_b)$. Hai số hạng của $V$ ứng với $a,b$ cộng lại bằng $c\|\Delta\|^2+(p_a+p_b)\|q_{ab}-\bar q\|^2$. Bỏ các phần không âm. Cận trên dùng $c\le1/4$ và khoảng cách bình phương giữa hai phân phối không quá 2. $\square$

### Quay lại ví dụ hai thành phố

Theo thứ tự *(York, Diego)*, $q_{\rm New}=(0.9,0.1)$ và $q_{\rm San}=(0.1,0.9)$. Do đó $V=0.25(0.8^2+0.8^2)=0.32$. Nếu cả hai nhánh đều dự đoán $(0.5,0.5)$, ta có $V=0$. Hai thế giới có thể có cùng phân phối hiện tại ở cả $L$ và $R$.

> **Giới hạn nhận diện.** Chỉ nhìn confidence hay entropy hiện tại không thể phân biệt hai thế giới này. Lịch sử chỉ có ích nếu biến thiên đã quan sát mang thông tin về phản ứng khi ép token. Đó là giả thiết quan trọng nhất của PCD.

## 3. Ước lượng từ những dự đoán đã có

Giữ nguyên hai ID $a,b$ của bước hiện tại khi đọc lại $n$ bước gần nhất mà cả $L,R$ còn MASK. Ví dụ dưới đây dùng sáu hàng, với hai lựa chọn ở mỗi vị trí.

| Xác suất qua các bước | $t-5$ | $t-4$ | $t-3$ | $t-2$ | $t-1$ | $t$ |
|:--|--:|--:|--:|--:|--:|--:|
| $p_L(\text{New})$ | 0,60 | 0,30 | 0,60 | 0,50 | 0,50 | 0,50 |
| $p_R(\text{York})$ | 0,58 | 0,34 | 0,58 | 0,50 | 0,50 | 0,50 |

Khi *New* giảm 0,30, *York* giảm 0,24. Độ dốc là 0,8. Để tránh nhầm việc cả hai ứng viên cùng tăng xác suất với việc chúng đổi chỗ cho nhau, ta tách tổng và hiệu.

### Giả thiết duy nhất nối lịch sử với phản ứng tương lai

Ở hàng $s$, đặt $m_s=p_L^{(s)}(a)+p_L^{(s)}(b)$, $u_s=[p_L^{(s)}(a)-p_L^{(s)}(b)]/2$ và $Y_{s,:}=(p_R^{(s)})^\top$. Nếu các phản ứng với $a,b$ và nhóm còn lại ổn định cục bộ, ta kỳ vọng $p_R^{(s)}$ gần hỗn hợp của ba phản ứng. Thay hai trọng số đầu bằng $m_s/2\pm u_s$ cho hệ số của $u_s$ bằng $q_a-q_b$.

Cho phép thêm xu hướng thời gian. Với $Z=[\mathbf1,m,s-\bar s]$, giả sử tồn tại $C_Z$ sao cho

$$
Y=ZC_Z+u\Delta^\top+E,\qquad \|E\|_F\le\epsilon_n=\delta\sqrt n.
$$

### Định lý 3 · Từ độ dốc đến điểm trì hoãn

Loại các thành phần giải thích được bằng $Z$ qua phép chiếu $r=(I-ZZ^\dagger)u$, $\gamma=\|r\|_2$. Ký hiệu $Z^\dagger$ là nghịch đảo giả, $[x]_+=\max(0,x)$. Khi $\gamma>0$, ta có

$$
\widehat\Delta=\frac{Y^\top r}{\gamma^2},\qquad
\boxed{w=c\min\{2,[\|\widehat\Delta\|_2-\epsilon_n/\gamma]_+^2\}} .
$$

*Chứng minh.* Sau khi chiếu, bình phương tối thiểu là $\min_d\|(I-ZZ^\dagger)Y-rd^\top\|_F^2$, có nghiệm trên. Vì $Z^\top r=0$ và $u^\top r=\gamma^2$, sai số bằng $E^\top r/\gamma^2$, chuẩn không quá $\epsilon_n/\gamma$. Bất đẳng thức tam giác và Mệnh đề 2 cho $0\le w\le V_{ab}\le V$ dưới giả thiết. $\square$

Điểm lớn cần cả hai ứng viên có trọng lượng đáng kể và độ dốc lớn hơn sai số cho phép. Nếu xác suất của chúng chỉ thay đổi theo xu hướng chung thì $\gamma=0$ và ta bỏ qua can thiệp.

Trong ví dụ, $r=(0.1,-0.2,0.1,0,0,0)^\top$, $\gamma^2=0.06$, $\widehat\Delta=(0.8,-0.8)^\top$. Với $\delta=0.02$ minh họa, bán kính sai số là 0,2 và **$w\approx0.217$**.

> **Phản ví dụ.** Một yếu tố khác có thể gây ra chính bảng trên dù $\Delta=0$. Khi ấy hồi quy khớp hoàn hảo nhưng sai số nằm dọc theo $r$. Không thể dùng phần dư quan sát để tự chứng nhận $\delta$.

## 4. Từ điểm số đến một quyết định có kiểm soát

Đặt $\rho=P(C\mid A)$, $d_C=\mathbb E_P[D\mid C]$, $d_F=\mathbb E_P[D\mid F]$. Với $P_G=P(\cdot\mid G)$, chỉ đổi cách chia khối lượng $p$ giữa ghi chung và ghi trái trước,

$$
Q_z=pzP_C+p(1-z)P_F+(1-p)P_{A^c}.
$$

Nhờ vậy, mọi lựa chọn trong mỗi nhóm giữ nguyên tỷ lệ tương đối. Đặt $\theta=\beta w$, $\beta\ge0$. Tìm luật gần nhất với $P$ khi phạt ghi chung và giới hạn nội dung bị che,

$$
\min_{0\le z\le1}\ \mathrm{KL}(Q_z\|P)+\theta Q_z(C)
\quad\text{với}\quad\mathbb E_{Q_z}D\le\mathbb E_P D .
$$

### Định lý 4 · Nghiệm đóng trong họ trên

Khi $p>0$ và $0<\rho<1$, nghiệm duy nhất là

$$
\boxed{z_*=
\begin{cases}
\rho e^{-\theta}/(1-\rho+\rho e^{-\theta}), & d_F\le d_C,\\
\rho,&d_F>d_C .
\end{cases}}
$$

*Chứng minh.* Mục tiêu chia cho $p$ là $\mathrm{kl}(z\|\rho)+\theta z$ với $\mathrm{kl}$ là KL Bernoulli. Đạo hàm là $\operatorname{logit}(z)-\operatorname{logit}(\rho)+\theta$, tăng nghiêm ngặt. Nghiệm tự do không vượt $\rho$. Thay đổi rủi ro bằng $p(\rho-z)(d_F-d_C)$. Khi $d_F>d_C$, ràng buộc buộc $z\ge\rho$ nên nghiệm là $\rho$. $\square$

**Điều được bảo toàn.** Đặt $Q=Q_{z_*}$ và $d=p(\rho-z_*)$. Vì $Q-P=d(P_F-P_C)$, xác suất ghi trái trước tăng đúng $d=\mathrm{TV}(Q,P)$. Xác suất ghi LEX ở trái vẫn là $p\ell_L$, còn xác suất vừa ghi LEX ở trái vừa giữ mở phải tăng $d\ell_L$. Mọi tập hợp lệ vẫn có xác suất dương với $\beta$ hữu hạn. Rủi ro được so với $P$ sau sàn. Bước nâng sàn tự nó có thể tăng rủi ro so với $P_0$.

**Chi phí dự báo khi ghi chung.** Đặt $\mathcal B(\pi)=\pi(C)\mathbb E\|q_X-p_R\|^2$ cho một luật chọn tập $\pi$. Vì luật đồng hành trong $F$ được giữ nguyên, theo §§2–3, $\mathcal B(P)-\mathcal B(Q)=d[V+\|\bar q-p_R\|^2]\ge dw$ dưới giả thiết hồi quy. Cận chỉ tính phần bỏ lỡ khi ghi chung, chưa trừ chi phí của vị trí thay thế.

**Mức can thiệp.** $\mathrm{KL}(Q\|P)=p\,\mathrm{kl}(z_*\|\rho)\le p\theta^2/8$. Thật vậy, khi bật, đặt $g(t)=\log(1-\rho+\rho e^{-t})$. KL Bernoulli bằng $\theta g'(\theta)-g(\theta)$, có đạo hàm $\theta g''(\theta)\le\theta/4$ và bằng 0 tại 0. Tích phân cho cận trên.

### Ví dụ · Xác suất chuyển đi đâu?

Chọn hai trong bốn vị trí có trọng số bằng nhau. Khi ấy $p=1/2$, $\rho=1/3$. Với $w=0.217$, $\beta=4$ và $d_F\le d_C$, ta được $z_*\approx0.174$. Bảng ghi xác suất trên toàn bộ hành động.

| Luật chọn | Ghi chung $C$ | Trái trước $F$ | Bỏ qua trái | Tổng chọn trái |
|:--|--:|--:|--:|--:|
| Trước | 16,7% | 33,3% | 50% | **50%** |
| Sau | 8,7% | 41,3% | 50% | **50%** |

## 5. Từ một bước tới độ phủ đáp án

### Một phép đổi thứ tự có thể giúp bao nhiêu?

Với cùng lịch sử và cùng luật tiếp diễn, gọi $K_{g,F}$ và $K_{g,C}$ là xác suất kết thúc ở nhóm đúng $g$ sau khi chọn từng loại hành động. Từ $Q-P=d(P_F-P_C)$, xác suất toàn phần cho

$$
\boxed{\Delta p_g(H)=d\,[K_{g,F}(H)-K_{g,C}(H)].}
$$

Trong ví dụ hai thành phố, nếu xác suất đúng của hai nhánh thật sự là 90% và 50%, với $d\approx0.08$ thì lợi ích một bước là $0.08(0.90-0.50)=0.032$, tức **3,2 điểm phần trăm**. Hiệu ứng khi ép hai hành động và hiệu ứng khi đổi policy khác nhau.

Nếu can thiệp nhiều bước, lấy tổng các vế phải theo $t$, trung bình trên lịch sử do $Q$ sinh, với $K$ dùng tiếp diễn $P$. Để thấy điều này, đặt $v_t^P(H_t)$ là xác suất tới $g$ nếu tiếp tục theo $P$. Lấy kỳ vọng dưới $Q$ của tổng $v_{t+1}^P-v_t^P$. Các số hạng giữa triệt tiêu. Điều kiện từng hiệu theo $H_t$ cho công thức đóng khung.

### Độ phủ ở cùng số lượt đúng

Với $m$ lượt đúng độc lập và xác suất nhóm khi đúng là $\pi_g$, số nhóm kỳ vọng là $\sum_g[1-(1-\pi_g)^m]$ vì xác suất bỏ lỡ $g$ bằng $(1-\pi_g)^m$. Khi $m\ge2$, chuyển khối lượng từ nhóm phổ biến sang nhóm hiếm tới trước khi hai nhóm bằng nhau làm tổng tăng. Đạo hàm $m(1-x)^{m-1}$ lớn hơn ở nhóm hiếm. PCD chưa bảo đảm hướng chuyển này.

Nếu xác suất đúng là $\alpha$ và có $G_*$ nhóm chuẩn, xác suất chạm nhóm $g$ trong một lượt là $\alpha\pi_g$. Cùng lập luận cho

$$
\mathbb E\,\mathrm{Recall@8}=\frac{1}{G_*}\sum_g[1-(1-\alpha\pi_g)^8].
$$

Ví dụ hai thành phố có thể tăng Recall@8 nhờ tăng $\alpha$. Với cùng $m$ lượt đúng, cả hai hàng vẫn có kỳ vọng $2(1-2^{-m})$ nhóm. Đây là lý do tách hai phép đo.

Trên mẫu hữu hạn có $h$ hit và $h_g$ hit thuộc nhóm $g$, lấy $m$ bằng số hit nhỏ hơn của hai decoder trên từng câu và seed. Đếm số tập con tránh $g$ cho công thức chính xác $U(m)=\sum_g[1-\binom{h-h_g}{m}/\binom hm]$. Quy ước $U(0)=0$.

### Hai phép thử quyết định

1. **Điểm có đúng không?** Tại cùng $H$, ép $a,b$ với cùng đồng hành $U$. Dùng hai lần rút độc lập $U,U'$ và đặt $D_U=q_a^U-q_b^U$. Khi đó $c\langle D_U,D_{U'}\rangle$ có kỳ vọng $V_{ab}$ do độc lập. Đo cả ở cửa sổ điểm thấp. Các lượt tính thêm chỉ phục vụ chẩn đoán.
2. **Trì hoãn có ích không?** So bốn điều kiện bật/tắt sàn và trì hoãn, thêm đối chứng ngẫu nhiên khớp KL và rủi ro. Kiểm tra $d$, equal-hit, Recall@8 và accuracy trên CoverageQA. Với InfChat, tách số cặp hợp lệ khỏi khoảng cách ngữ nghĩa trong SVP. Báo riêng mức tuân thủ câu ngắn và lặp từ.

**Kết luận.** PCD kiểm soát được lượng xác suất chuyển ở từng trạng thái. Lợi ích cuối cùng cần cả tín hiệu đáng tin và khác biệt thực giữa các nhánh tiếp diễn.

## Phụ lục · Đặc tả đủ để kiểm tra thuật toán

### Một lượt sinh

1. Đề xuất cho Dream và LLaDA, tám lượt sinh độc lập mỗi câu, hai vị trí mỗi bước. Giữ nguyên checkpoint, lịch và phân vai token. Mỗi bước dùng cùng một forward để xếp hạng trước nucleus và lấy mẫu sau nucleus, cùng nhiệt độ 0,6, top-$p=0.95$, bỏ MASK. Lưu lịch sử của riêng lượt hiện tại.
2. Tính $P_0$ với $\tau=0.15,\lambda=18$. Đặt $\eta_t=0$ trong hai bước đầu, sau đó 0,05. Nếu không có $L$ hoặc $k=0$, bỏ sàn. Với $k=M$, chọn toàn bộ tập.
3. Xét trì hoãn khi $2\le k<M$, $R$ còn mở trước biên, có bước sau và hai nhóm $C,F$ đều khả thi. Dùng tối đa tám hàng liên tiếp có cùng hai tọa độ đang mở. Cần hai ID LEX dương tại $L$, $n\ge5$, $n-\mathrm{rank}(Z)\ge2$ và $\gamma/\sqrt n\ge0.01$.
4. Với $\Pi=I-ZZ^\dagger$, kiểm tra $\|\Pi Y-r\widehat\Delta^\top\|_F\le\epsilon_n$ và $\|\widehat\Delta\|\le\sqrt2+\epsilon_n/\gamma$. Đây là điều kiện cần theo giả thiết ở §3, vì chiếu phần dư làm giảm chuẩn và $\|\Delta\|\le\sqrt2$. Nếu thiếu điều kiện, đặt $w=0$. Dùng $\delta=0.02,\beta=4$. Các giá trị này là đề xuất DEV, chưa hiệu chuẩn.
5. Rút nhóm với xác suất $(pz_*,p(1-z_*),1-p)$ rồi rút tập theo luật trong nhóm. Nếu tắt, rút từ $P$. Lấy độc lập token tại các vị trí đã chọn. Lặp đến hết lịch rồi cắt tại STOP đầu tiên. Không dùng dự đoán giữa các lượt sinh.

### Lấy mẫu chính xác trong mỗi nhóm

Với các vị trí tăng dần, $W_{i,l}$ là tổng trọng số tích của các tập hậu tố từ $i$ còn chọn $l$ vị trí. $T_{i,l}$ là tổng cùng trọng số nhân rủi ro của hậu tố. Đặt $a_0,a_1$ là chỉ báo nhóm cho phép bỏ hoặc chọn $i$. Viết $W'_l,T'_l$ cho hàng kế tiếp.

$$
\begin{aligned}
W_{i,l}&=a_0 W'_l+a_1\omega_i W'_{l-1},\\
T_{i,l}&=a_0 T'_l+a_1\omega_i[b_i W'_{l-1}+(1-e_i)T'_{l-1}].
\end{aligned}
$$

Ở cuối, chỉ $W_{\rm end,0}=1$, còn lại bằng 0. Bỏ mọi nhánh không khả thi. Chia tập theo bỏ/chọn $i$ cho dòng đầu. Khi chọn, rủi ro phía sau chỉ còn nếu $i$ không dừng, cho dòng hai. Tại gốc, chuẩn hóa các $W$ giữa các nhóm cho xác suất gốc, $T/W$ cho rủi ro nhóm. Rút chọn $i$ với xác suất $a_1\omega_i W'_{l-1}/W_{i,l}$. Nhân dọc đường, các mẫu số triệt tiêu, được đúng trọng số tập chia cho tổng nhóm.

**Chi phí.** Sau khi có phân phối và khối lượng hậu tố, ba bảng tốn $O(kM)$. Ước lượng tốn $O(n|\mathcal V|)$ với từ vựng $\mathcal V$. Lưu lịch sử dày cho $N$ vị trí tốn $O(nN|\mathcal V|)$. Không thêm forward cho decoder.

**Giới hạn thực tế.** Ở bước đầu chưa có lịch sử. Khi mọi hàng dự đoán STOP chắc chắn, độ dốc bằng 0 dù mô hình có thể thay đổi mạnh nếu thấy một token mới. Khi hai vị trí hiếm khi được ghi chung, $d\le p\rho$ giới hạn tác động ngay cả với ước lượng hoàn hảo. Xem [đặc tả đầy đủ](14_PCD_METHOD_SPEC.md) để đối chiếu cận toàn quỹ đạo, giả thiết sai số và ca biên.
