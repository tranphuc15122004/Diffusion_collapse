# RCD v2 · Chọn vị trí ghi sớm khi có nhiều phương án từ vựng

**Đặc tả ứng viên 0.1 · 17/12/2026 · Chỉ dành cho DEV.** Đây là phương án sau khi trao đổi hai vòng với Gemini 4 Neon XHigh qua agy. Chưa triển khai, chưa chạy thử, chưa có kết quả thắng baseline. [Khóa nghiên cứu 04](04_PHASE_II_RESEARCH_LOCK.md) giữ nguyên. [Quyết định II-E](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) vẫn giữ M3 RAC(3,18). Phase C còn đóng.

> **Đề xuất trong 30 giây.** RCD-05 coi hai vị trí chắc chắn ghi nội dung là ngang nhau về cơ hội lexical. RCD v2 phân biệt vị trí chỉ có một token khả dĩ với vị trí có nhiều token cạnh tranh. Trong phần đầu quỹ đạo, decoder được đổi xác suất chọn vị trí **tối đa một lần**, khi lợi ích dự kiến đủ lớn và các giới hạn về nội dung, confidence, rủi ro biên và KL đều thỏa. Sau đó decoder quay về CP15 + Risk18. Cách này cho phép viết chính xác hiệu ứng của can thiệp lên từng nhóm đáp án. Dấu của hiệu ứng phải được đo.

**Cách đọc.** §§1–3 giải thích giả thuyết và tín hiệu. §4 là đặc tả quyết định. §§5–6 trình bày chứng minh, đối ngẫu, cách lấy mẫu và chứng nhận sai số. §7 nối hành động với endpoint. §8 quy định đối chứng và cách bác bỏ. §9 ghi những thay đổi sau phản biện.

## 1. Quyết định khoa học sau Phase II-F

**Câu hỏi.** Với cùng checkpoint, cùng luật token và cùng số lần gọi mô hình, nếu chuyển một phần xác suất chọn vị trí sang những nơi có các phương án từ vựng cạnh tranh trước biên dừng, phân phối **nhóm đáp án đúng** có bớt tập trung ở cùng số lượt đúng hay không?

| Bằng chứng đã có | Hệ quả cho thiết kế |
|---|---|
| [RQ1, Dream PL20](02_EVIDENCE_MAP.md). Cùng 100 lượt đúng, LCR và Strict TPP tìm được 31 và 37 nhóm. Trên LLaDA, số nhóm tăng còn macro Recall@8 giảm. | Báo cả accuracy, macro Recall@8 và equal-hit theo prompt. Số nhóm cộng dồn có thể che mất thiệt hại ở câu ít đáp án. |
| [RQ2](01_PROBLEM_SCOPE_AND_PAPER_STORY.md). Xác suất được ghi có thể phụ thuộc token vừa lấy mẫu. | Tính toàn bộ luật vị trí trước khi lấy token thật. |
| RQ3a và RQ3b. Thứ tự còn ảnh hưởng sau Strict TPP. Trong phân rã LLaDA, 0,869 trên tổng displacement 0,899 đến từ stop. | Đo cơ hội ghi nội dung trước biên, rủi ro che nội dung và hiệu ứng lên đáp án hoàn chỉnh. |
| F0 DEV, RCD-05 so với CP15 + Risk18. Tỷ lệ sàn hoạt động từ 21,34% đến 64,92% qua bốn ô model × task. TV trung bình từng ô chỉ từ 0,00583 đến 0,02475. | Đo lượng xác suất thực sự được chuyển và thời điểm chuyển. Tỷ lệ kích hoạt riêng lẻ ít thông tin. |
| [F3 đã xem](04_PHASE_II_RESEARCH_LOCK.md). ΔSVP so với M3 bằng +0,0041 / +0,0046 trên Dream / LLaDA, cả hai p Holm bằng 1. Phần đóng góp của khoảng cách có điều kiện là −0,00832 / −0,00244. Cận dưới ΔAccuracy so với Det bằng −5,00 / −14,37 điểm phần trăm. | Giữ M3. Đánh giá riêng khả năng tạo phương án khác nhau trong câu hợp lệ và rủi ro làm sai câu trả lời. |

### Vì sao thay cách chọn hành động?

Trong các fork CoverageQA DEV, mỗi nhánh lấy tám continuation, ghép ngẫu nhiên theo vị trí và bước. Các đếm dưới đây mô tả cặp quan sát, đơn vị suy luận vẫn là prompt.

| Can thiệp ở một lịch sử | Model | Prompt | Cặp | Khác tập vị trí | Đổi nhóm khi cả hai đúng | Δequal-hit mỗi prompt |
|---|---|---:|---:|---:|---:|---:|
| RCD-05 với risk-only, lần đầu sàn hoạt động | Dream | 13 | 104 | 46 | 0/60 | 0,000 |
| Cùng phép so sánh | LLaDA | 29 | 232 | 165 | 3/161 | +0,069 |
| Cặp cố định ở bước đầu, cơ hội lexical cao với thấp | Dream | 30 | 240 | 240 | 28/121 | +0,035 |
| Cùng phép so sánh | LLaDA | 30 | 240 | 240 | 46/155 | +0,400 |

Hai hàng cuối còn khác tổng confidence trung bình khoảng −0,252 / −0,347 và exposure cộng khoảng +0,071 / +0,023. Chúng gợi ý thời điểm đáng thử, chưa cô lập được tác động của vai trò. Tần suất đổi nhóm phụ thuộc cách ghép ngẫu nhiên. Chuyển qua lại cân xứng giữa hai nhóm có thể giữ nguyên phân phối.

Nguồn kiểm tra là gói `results/rcd_stage2f_dev_results.tar.gz`, thư mục `dev/f0_replay` (trường `policies.rcd_sq_05`), `dev/f2_forks` (seed 303, `policy05/first_binding` và `opportunity_timing`) và `dev/STAGE2F_REPORT.md`. So sánh tập vị trí theo tập không thứ tự. Mẫu số đổi nhóm chỉ chứa cặp có hai nhãn đúng. Các số liệu này thuộc phương pháp cũ.

### Liên hệ với các phương pháp gần nhất

[EGI](https://arxiv.org/html/2609.34509v1) cho thấy giá trị của việc can thiệp ở đầu quá trình. Entropy cao có thể đến từ rất nhiều token xác suất thấp. [TLC](https://arxiv.org/html/2604.09921v2) tách mức ngẫu nhiên trong thứ tự ghi khỏi nhiệt độ lấy token. [SRD](https://arxiv.org/abs/2612.16437) đặt vấn đề điều tiết lịch ghi theo chiều dài. Ở đây, đối tượng cần giải thích là thay đổi xác suất của từng nhóm đúng sau khi đã bỏ lọc theo token. Các mốc EGI và TLC10 trong khóa là [biến thể của repo](../../scripts/run_stage2f_b200.py), không dùng để tuyên bố vượt cấu hình gốc.

## 2. Mô hình và luật tham chiếu

### 2.1. Những gì cố định

Tại bước $t=0,\ldots,T-1$, lịch sử $H_t$ chứa prompt, canvas $z_t$, các quyết định trước và lịch ghi. Có $M$ vị trí MASK đủ điều kiện $i_1<\cdots<i_M$ trên canvas đánh số từ 0 đến $L-1$. Lịch cho $k=k_t$ vị trí, $\mathcal S_k=\{S\subseteq\{i_1,\ldots,i_M\}:|S|=k\}$. $K=8$ là số lượt sinh độc lập cho một prompt. Trong §§2–6, mọi kỳ vọng một bước đều điều kiện trên $H_t$.

Áp dụng [phân vai theo tokenizer của RCD](RCD_METHOD_SPEC.md) theo thứ tự MASK, STOP, FMT, LEX. Loại MASK. STOP dùng chính xác danh sách ID đã khóa. FMT gồm token bị renderer bỏ qua, khoảng trắng và ký tự định dạng theo đặc tả gốc. LEX là phần còn lại, có thể gồm dấu câu, mảnh byte và token cú pháp. Với $D$ là tập STOP,

$$
B=\min\big(\{i:z_{t,i}\in D\}\cup\{L\}\big),\qquad
\Phi(z_T)=z_T[0:B_T].
$$

Các vị trí đã ghi là bất biến. $B$ chỉ có thể dịch sang trái. Một token còn nằm trước biên ở bước hiện tại vẫn có thể bị che ở bước sau.

Gọi $p_i^{\mathrm{rank}}$ là phân phối trước nucleus, $p_i$ là phân phối lấy mẫu thực sau nucleus. Cả hai dùng nhiệt độ $0.6$, top-$p$ của luật lấy mẫu là $0.95$. Đặt

$$
m_i=\max_v p_i^{\mathrm{rank}}(v),\qquad e_i=p_i(D),\qquad
\ell_i=\sum_{v\in\mathrm{LEX}}p_i(v),\qquad f_i=1-e_i-\ell_i .
$$

Mỗi vị trí có ít nhất một logit hữu hạn sau khi loại MASK. Cho trước $H_t$, nguồn ngẫu nhiên chọn vị trí độc lập với các token tiềm năng $Y_i\sim p_i$ độc lập giữa vị trí. Không dùng token đã rút ở bước hiện tại, nhãn, embedding của đáp án hay kết quả các lượt sinh khác để chọn $S$.

**Mệnh đề 1. Bảo toàn luật token.** Với xác suất chọn vị trí $i$ dương,

$$
\Pr(Y_i=v\mid i\in S,H_t)=p_i(v),\qquad
\Pr(Y_S=y_S\mid S,H_t)=\prod_{i\in S}p_i(y_i).
$$

*Chứng minh.* Đặt $a_i(v)=\Pr(i\in S\mid Y_i=v,H_t)$. Bayes cho phân phối khi ghi bằng $p_i(v)a_i(v)/\sum_w p_i(w)a_i(w)$. Độc lập cho $a_i(v)$ hằng trên support, nên hệ số chọn triệt tiêu. Áp dụng trực tiếp độc lập của cả vector với $S$ cho đẳng thức thứ hai. Kết quả áp dụng cả cho token hiếm. Điều kiện thêm rằng token còn hiện ở cuối có thể thay đổi phân phối. $\square$

### 2.2. Rủi ro biên và tham chiếu có phạt rủi ro

Với $j<B$, đặt $\tilde\ell_j$ bằng 1 cho LEX đã ghi, 0 cho FMT đã ghi, $\ell_j$ cho MASK. Gọi $D_\ell=\max(1,\sum_{j<B}\tilde\ell_j)$ và

$$
r_i=\frac{\mathbf{1}\{i<B\}e_i\sum_{i<j<B}\tilde\ell_j}{D_\ell},
\qquad
\bar R(S)=\sum_{i\in S}r_i,\qquad
R(S)=\sum_{i\in S}r_i\prod_{h\in S:h<i}(1-e_h).
$$

$R$ đo khối lượng lexical **tại trạng thái hiện tại** bị che do stop mới đầu tiên. Khối lượng tại MASK là dự báo tĩnh cho bước này. Chỉ khối lượng tại LEX đã ghi là đã quan sát.

**Mệnh đề 2. Sai số exposure.** Với $k\ge1$, $0\le R\le1$ và $R\le\bar R\le kR$.

*Chứng minh.* Nếu $N_j$ đếm stop mới bên trái $j$, điều kiện theo vị trí stop đầu tiên cho $R=\sum_{j<B}\tilde\ell_j\Pr(N_j\ge1)/D_\ell$. Đổi thứ tự tổng cho $\bar R=\sum_{j<B}\tilde\ell_j\mathbb E[N_j]/D_\ell$. Áp dụng $\mathbf{1}\{N_j\ge1\}\le N_j\le k\mathbf{1}\{N_j\ge1\}$. Khi $k$ stop chắc chắn cùng đứng trước một LEX đã ghi, $R=1$ và $\bar R=k$. Khi không có stop mới, cả hai bằng 0. $\square$

Giữ prior conditional Poisson CP15 $P_0$ và luật CP15 + Risk18 $P$,

$$
P_0(S)\propto\exp\!\left(\sum_{i\in S}m_i/\tau\right),\quad
P(S)=\frac{P_0(S)e^{-\lambda\bar R(S)}}{\mathbb E_{P_0}e^{-\lambda\bar R}},
\qquad \tau=0.15,\quad\lambda=18.
$$

Ở cùng lịch sử, $\partial_\lambda\mathbb E_P\bar R=-\mathrm{Var}_P(\bar R)\le0$ bằng đạo hàm trực tiếp. Đây là tính chất của $P$. Tăng $\lambda$ cũng thay đổi đầu vào của bước can thiệp nên không suy rộng dấu đạo hàm cho toàn bộ decoder.

Gọi $J=\min S$ khi $k>0$. Các vị trí có thể làm $J$ (gọi là *lead*, vị trí ngoài cùng bên trái trong tập mới) là $i_j$ với $j\le M-k+1$. Đặt $a_j=\mathbf{1}\{i_j<B\}\ell_{i_j}$ và $A(S)=a_j$ khi $J=i_j$. Vị trí đầu được ghi không thể bị một vị trí khác cùng bước che từ bên trái. Vì vậy $A$ là xác suất nó vừa là LEX vừa còn trước biên ngay sau bước. Xác suất có **ít nhất một** LEX nhìn thấy trong tập vị trí mới là

$$
A_{\mathrm{full}}(S)=\sum_{i\in S:i<B}\ell_i\prod_{h\in S:h<i} f_h .
$$

Điều kiện theo token đầu tiên khác FMT cho công thức trên và $0\le A_{\mathrm{full}}-A\le f_J$. Trường hợp $k=0$ quy ước các đại lượng của tập rỗng bằng 0.

## 3. Tín hiệu tại một vị trí có phương án cạnh tranh

### 3.1. Hai phương án cùng có khả năng lặp lại

Ý tưởng ban đầu là thưởng xác suất hai lượt rút trùng nhau và lượt thứ ba khác đi. Khi trao đổi, Gemini 4 Neon XHigh chỉ ra trường hợp một token có xác suất 0,7 và 30 token khác mỗi token 0,01. Điểm ba lượt $4\sum_v p_v^2(\ell-p_v)$ vẫn bằng $0.59988$. Một đuôi phân tán có thể đóng vai trò phương án thứ hai.

Thay vào đó, xét sự kiện **hai cặp cùng lặp lại**. Tại $i=i_j$, đặt $b_j=\mathbf{1}\{i<B\}$, $C_s(i)=\sum_{v\in\mathrm{LEX}}p_i(v)^s$. Đề xuất

$$
\boxed{
g_j=4 b_j\sqrt{\sum_{\substack{u<v\\u,v\in\mathrm{LEX}}}p_i(u)^2p_i(v)^2}
=b_j\sqrt{8\big(C_2(i)^2-C_4(i)\big)},\qquad
g(S)=g_j\ \text{khi }J=i_j.}
$$

Thứ tự $u<v$ chỉ để đếm mỗi cặp ID một lần. Trong bốn lượt rút độc lập giả định tại cùng vị trí, có sáu cách sắp hai bản sao của $u$ và hai bản sao của $v$. Do đó $3g_j^2/8$ là xác suất xảy ra đúng hai cặp LEX khác nhau tại vị trí trước biên. Tính tổng từ phân phối hiện có. Không rút thêm token, cũng không ghép các lượt sinh thật.

Neon đề xuất dùng trực tiếp $g^2$. Bản này lấy căn để khi giảm đồng đều khối lượng lexical còn tỷ lệ $s$, điểm giảm theo $s^2$ thay vì $s^4$. Trong câu nhiều đáp án, điều này cũng giảm mức phạt với phân phối rộng. Hai biến thể xếp hạng giống nhau nhưng cho lượng can thiệp khác nhau do khác chênh lệch điểm. Đây là lựa chọn thiết kế cần đối chứng trên DEV.

**Mệnh đề 3.** $0\le g_j\le a_j^2\le a_j\le1$. Trước biên, $g_j>0$ khi và chỉ khi có ít nhất hai token LEX xác suất dương. Với $a_j>0$, đẳng thức $g_j=a_j^2$ xảy ra đúng khi có hai token LEX chia đều khối lượng ấy.

*Chứng minh.* Bỏ chỉ số $i$. Khi không có hai phương án, tổng bằng 0. Nếu có ít nhất ba, gọi $x\ge y>0$ là hai khối lượng dương nhỏ nhất và $U$ là tổng bình phương các phần còn lại. Gộp $x,y$ thành $x+y$ làm $\sum_{u<v}p_u^2p_v^2$ tăng

$$
[(x+y)^2-x^2-y^2]U-x^2y^2=xy(2U-xy)>0
$$

vì $U\ge x^2$. Lặp đến khi còn hai khối lượng $x,\ell-x$ thì $4x(\ell-x)\le\ell^2$, bằng nhau đúng khi chia đều. Nhân chỉ báo trước biên cho kết quả. $\square$

**Hệ quả về nhiễu.** Nếu các xác suất LEX lớn nhất là $x_1\ge x_2$ và $U=\sum_{v\ne 1,\ v\in\mathrm{LEX}}p_v^2$, thì

$$
g_j^2\le16(x_1^2U+U^2/2)\le16\ell^2 U
\le16\ell^2(\ell-x_1)x_2.
$$

Bất đẳng thức đầu tách các cặp có token lớn nhất khỏi các cặp còn lại. Vậy ngay cả khi giữ nguyên tổng đuôi, $x_2\to0$ kéo điểm về 0. Với $n$ token LEX đồng xác suất tại vị trí trước biên, đếm $\binom n2$ cặp cho $g=\ell^2\sqrt{8(n-1)/n^3}$. Đây cũng là một giới hạn của phương pháp, vì $n$ đáp án đều đúng vẫn bị giảm điểm khi $n$ lớn.

| Luật token trước biên | $a$ | $g$ | Diễn giải |
|---|---:|---:|---|
| Chỉ có “The” | 1 | 0 | Không có phương án LEX thứ hai |
| Hai LEX xác suất 0,5 mỗi token | 1 | 1 | Hai khả năng cân bằng |
| Bốn tên thành phố xác suất 0,25 mỗi token | 1 | 0,61237 | Có cạnh tranh, dù confidence thấp |
| 100 LEX đồng xác suất | 1 | 0,02814 | Hỗ trợ rất rộng bị giảm trọng số |
| Một LEX 0,7 và 30 LEX mỗi token 0,01 | 1 | 0,15359 | Giảm ảnh hưởng của đuôi phân tán |
| Hai LEX xác suất 0,1 mỗi token, STOP 0,8 | 0,2 | 0,04 | Có hai phương án nhưng ít cơ hội ghi được LEX |
| Hai cách viết cùng địa danh xác suất 0,5 mỗi token | 1 | 1 | Không thể tách alias bằng tín hiệu này |

Hai token sai cũng có thể đạt điểm tối đa. Một câu mở đầu bằng cùng một cụm từ có thể phát triển thành nhiều ý nghĩa khác nhau ở phần sau. Cả hai ví dụ giới hạn cách diễn giải $g$.

### 3.2. Vì sao tối ưu riêng từng vị trí đầu?

Gọi $\pi_j=P(J=i_j)$ và $C(S)=\sum_{i\in S}m_i$. Trong §§3–6, $\pi$ ký hiệu phân phối vị trí đầu. Phần sau (*suffix*) gồm các vị trí đã chọn nằm bên phải lead trong cùng bước. Với mỗi $j$ khả thi, tính

$$
c_j=\mathbb E_P[C\mid J=i_j],\qquad
r^+_j=\mathbb E_P[\bar R\mid J=i_j],\qquad
r^0_j=\mathbb E_P[R\mid J=i_j].
$$

Với $k>1$, một lead muộn loại mọi vị trí bên trái khỏi tập ghi. Ba kỳ vọng trên vì thế phải bao gồm cả $k-1$ vị trí còn lại. Dùng $m_{i_j}$ thay $c_j$ có thể đánh giá sai chi phí của hành động.

Hai lựa chọn đã loại trong quá trình trao đổi với Neon có thể mô tả bằng phản ví dụ.

* **Khớp bằng tuyệt đối tổng confidence.** Nếu chỉ có hai lead với $c_1\ne c_2$, hai điều kiện $q_1+q_2=1$ và $q^\top c=\pi^\top c$ đã ép $q=\pi$. Luật mới cho phép giảm có giới hạn.
* **Chia theo một ngưỡng điểm.** Giả sử ba lead đều có xác suất dương, $g_1>g_2>g_3$, $a_1<a_2=a_3=1$. Tăng xác suất tập $\{1\}$ hoặc $\{1,2\}$ và giữ tỷ lệ nội bộ luôn làm giảm kỳ vọng $A$. Nếu buộc giữ nguyên $A$, cả hai hướng đều bị chặn. Chuyển một lượng nhỏ từ 3 sang 2 vẫn tăng $g$ mà giữ nguyên $A$. Với sàn mềm, một lead có rủi ro cao vẫn có thể tiêu hết ngân sách của cả nhóm. Vì vậy ta cho phép điều chỉnh từng $q_j$.

## 4. Bài toán tối ưu và quy tắc can thiệp

### 4.1. Chỉ thay phân phối vị trí đầu

Với vector xác suất $q$ trên các lead khả thi, đặt

$$
\boxed{Q_q(S)=P(S)\frac{q_j}{\pi_j}\quad\text{khi }J=i_j.}
$$

Luật này giữ nguyên phân phối $P$ của phần còn lại khi đã biết $J$. Đặt $\mu_x=\sum_j\pi_j x_j$ cho mỗi vector $x$. Ký hiệu $D(q)=D_{\mathrm{KL}}(q\Vert\pi)=\sum_j q_j\log(q_j/\pi_j)$, dùng log tự nhiên. Tại một lịch sử đang xét, giải

$$
\boxed{
\begin{aligned}
q^*&=\arg\max_{q\in\Delta}\ F(q),\qquad
F(q)=q^\top g-\beta^{-1}D(q),\\
q^\top a&\ge L_A=(1-\epsilon_A)\mu_a,\\
q^\top c&\ge \mu_c-\epsilon_C,\\
q^\top r^+&\le\mu_{r^+}+\epsilon_R,\qquad
q^\top r^0\le\mu_{r^0}+\epsilon_R,\\
D(q)&\le\kappa .
\end{aligned}}
$$

$\Delta$ là simplex xác suất. Đại lượng lớn nhất cần tìm là lợi ích ròng $V=F(q^*)-\mu_g$. Thành phần KL trong mục tiêu điều tiết thay đổi ngay cả khi chênh điểm nhỏ. Trần KL là giới hạn tuyệt đối cho bước có tín hiệu mạnh. Dùng cả $R$ và $\bar R$ vì thứ tự rủi ro của hai tập có thể đảo khi nhiều stop che cùng một token. Một vị trí STOP tự tin cao cũng có $m_i$ lớn. Giới hạn mất confidence có thể cản trở việc thoát khỏi chính những vị trí này.

**Thay đổi so với [RCD-05](RCD_METHOD_SPEC.md).** Bản cũ bắt buộc $\mathbb E A\ge0.05 A_*^2$ ở mọi bước, với $A_*=\max_j a_j$. Bản mới bảo vệ cơ hội đã có dưới $P$ và chỉ tăng điểm cho phương án cạnh tranh. Khi $\mu_a$ rất nhỏ, cận mới có thể thấp hơn sàn cũ. Nếu chỉ một token LEX có xác suất dương tại mỗi vị trí, $g$ bằng 0 khắp nơi, decoder giữ $P$. Cần đo riêng các trạng thái này. Không mang bảo đảm về thời gian ghi LEX lần đầu của RCD-05 sang đây.

### 4.2. Một cấu hình khởi đầu dùng chung

Đây là **đề xuất DEV 0.1** sau F3. Các tham số mới chưa qua thực nghiệm. Khóa 04 cố định mục tiêu, cho phép thay giả thuyết thuật toán trên DEV.

| Tham số | Giá trị | Lý do hoặc ý nghĩa |
|---|---:|---|
| $\tau,\lambda$ | 0,15 và 18 | Giữ CP15 + Risk18 để tách thay đổi can thiệp khỏi prior |
| $\beta$ | 8 | Giá KL là 0,125 trên thang điểm $[0,1]$. Cho phép bù bất lợi log-odds cỡ vài nat ở ví dụ §5 |
| $\kappa$ | 0,75 nat | Trần KL của lần can thiệp so với $P$ |
| $\epsilon_A$ | 0,05 | Bảo vệ ít nhất 95% kỳ vọng cơ hội lexical tham chiếu |
| $\epsilon_C$ | 0,15 | Mức giảm tối đa của kỳ vọng tổng confidence trên cả tập, theo đơn vị xác suất cộng dồn |
| $\epsilon_R$ | 0,01 | Mức tăng tối đa của từng kỳ vọng exposure đã chuẩn hóa |
| $\gamma$ | 0,005 | Lợi ích ròng tối thiểu để dùng lần can thiệp |
| Cửa sổ | $0\le t<\lceil T/4\rceil$ | Tối đa một lần trong 8 bước đầu QA hoặc 16 bước đầu InfChat ở lịch chuẩn |

Giá trị 8 là lựa chọn thử nghiệm có chủ ý. Với hệ số 1,5 được gợi ý ở vòng trao đổi đầu, log-odds tối đa được cộng 1,5 nếu các ràng buộc khác không hoạt động. Trong ví dụ §5, điều này chỉ đưa xác suất từ 0,67% tới khoảng 1,66%. Hệ số lớn hơn cho phép dịch chuyển rõ hơn, nhưng cũng có thể tăng nguy cơ khóa sớm một đáp án sai. Các ngân sách ở bảng trên không suy ra từ ngưỡng accuracy của paper.

### 4.3. Thời điểm kích hoạt

Xét bước đầu tiên $\sigma$ trong cửa sổ có $0<k<M$ và $V(H_t)\ge\gamma$. Chỉ dùng $Q_{q^*}$ tại $\sigma$. Mọi bước khác dùng $P$, cả trước và sau can thiệp. Nếu không có bước phù hợp, đặt $\sigma=\infty$. Lịch sử đầu tiên đủ điều kiện được xác định trước khi rút tập và token thật. Mỗi lượt trong $K$ có cờ riêng, đánh dấu đã dùng ngay khi chọn luật can thiệp, kể cả khi tập rút được không chứa token LEX. Không thử lại khi kết quả không như mong đợi.

Quy tắc này không nhìn trước. Một cơ hội vừa đủ có thể tiêu hết lượt can thiệp trước khi một phương án tốt hơn xuất hiện. Đổi lại, có thể tính chính xác đóng góp của bước đó vào phân phối quỹ đạo ở §7. Không có định lý rằng đây là thời điểm tối ưu.

## 5. Tính tối ưu và phạm vi bảo đảm

### Định lý 1. Tồn tại, duy nhất, hỗ trợ và KL tối thiểu

Với tham số §4, $P_0,P$ dương trên mọi tập đúng $k$ vị trí. Khi $0<k<M$, $q^*$ tồn tại duy nhất và dương trên mọi lead khả thi. Luật $Q_q$ thỏa

$$
D_{\mathrm{KL}}(Q_q\Vert P)=D(q),\qquad
\mathrm{TV}(Q_q,P)=\tfrac12\sum_j|q_j-\pi_j|.
$$

Ở cùng phân phối lead $q$, giữ nguyên suffix của $P$ có KL nhỏ nhất. Trong họ giữ suffix này và thỏa mọi ràng buộc, không có luật nào đạt ít nhất $q^{*\top}g$ với KL nhỏ hơn $D(q^*)$.

*Chứng minh.* Các trọng số tập là số mũ hữu hạn dương. $q=\pi$ khả thi. Đa diện ràng buộc tuyến tính giao quả cầu KL là tập compact lồi, $F$ liên tục và lõm nghiêm ngặt. Nếu nghiệm có thành phần 0, trộn với $\pi$ một lượng $s>0$ vẫn khả thi. Thành phần 0 đóng góp vào mức tăng $F$ một số hạng dương bậc $s\log(1/s)$, trong khi các thành phần dương và phần tuyến tính chỉ thay đổi $O(s)$. Mâu thuẫn khi $s$ đủ nhỏ.

Với luật bất kỳ $W$ có cùng phân phối lead $q$, tách tổng KL theo lead,

$$
D_{\mathrm{KL}}(W\Vert P)=D(q)+
\sum_j q_j D_{\mathrm{KL}}\!\big(W(\cdot\mid J=i_j)\Vert P(\cdot\mid J=i_j)\big).
$$

Phần sau nhỏ nhất bằng 0 khi giữ các luật điều kiện trên support. Cộng độ lệch tuyệt đối theo từng lead cho đẳng thức TV. Nếu một luật khả thi trong họ đạt điểm không thấp hơn với KL thấp hơn, nó có $F$ cao hơn nghiệm tối ưu, mâu thuẫn. $\square$

Kết luận tối ưu bị giới hạn bởi họ giữ suffix. Một luật thay cả thứ tự tương đối của các vị trí sau lead có thể có đánh đổi tốt hơn.

### Định lý 2. Khi nào xác suất chuyển theo hướng mong muốn?

Khi $g$ hằng, $q^*=\pi$. Khi $g$ không hằng và các ngân sách đều dương như §4, $V>0$, $\Delta_g=(q^*-\pi)^\top g>0$. Trên bước thực sự kích hoạt,

$$
\Delta_g\ge \gamma+\beta^{-1}D(q^*),\qquad
\mathbb E_{Q_{q^*}} A_{\mathrm{full}}\ge
\mathbb E_{Q_{q^*}} A\ge
\max\{(1-\epsilon_A)\mu_a,\ \mu_g+\gamma+\beta^{-1}D(q^*)\}.
$$

Tồn tại ít nhất một ngưỡng $c_0$ mà xác suất sự kiện $g(J)\ge c_0$ tăng nghiêm ngặt, với $g(J)$ là điểm của lead. Không nhất thiết mọi lead có điểm cao đều tăng.

*Chứng minh.* Nếu $g$ hằng thì tối đa $F$ tương đương tối thiểu KL, đạt duy nhất tại $\pi$. Nếu $g_i>g_j$, chuyển $s$ xác suất từ $j$ sang $i$ ở $\pi$. Khi đó $\mu_a>0$ vì $g_i>0$ và $\pi_i>0$, nên cả bốn ràng buộc tuyến tính đều còn dư tại $\pi$. Hướng này khả thi với $s>0$ đủ nhỏ. Lợi ích tuyến tính là $s(g_i-g_j)$, KL là $O(s^2)$ do đạo hàm theo hướng tổng bằng 0 tại $\pi$. Vậy $V>0$. Kích hoạt cần thêm $V\ge\gamma$. Thay định nghĩa $F$, dùng $g\le A\le A_{\mathrm{full}}$ và ràng buộc cơ hội cho các cận.

Gọi các mức điểm là $v_1<\dots<v_n$. Ta có $g=v_1+\sum_{h=2}^n(v_h-v_{h-1})\mathbf{1}\{g\ge v_h\}$. Nếu không sự kiện nào tăng xác suất, kỳ vọng không thể tăng. $\square$

**Độ lớn can thiệp.** Gọi $d=\mathrm{TV}(Q_{q^*},P)$ và $W_g=\max_j g_j-\min_j g_j$. Khi $W_g>0$ và đã kích hoạt,

$$
\frac{\gamma}{W_g}\le d\le
\min\left\{1,\sqrt{\kappa/2},\frac{\beta W_g}{4}\right\}.
$$

Thật vậy, $\Delta_g\le W_g d$ do chuyển đúng $d$ khối lượng. Điều kiện tối ưu bậc nhất theo hướng từ $q^*$ về $\pi$ cho

$$
D(q^*)+D_{\mathrm{KL}}(\pi\Vert q^*)=
\langle q^*-\pi,\log(q^*/\pi)\rangle\le\beta\Delta_g .
$$

Mỗi KL ít nhất $2d^2$. Để thấy điều này, gộp theo tập $\{j:q_j^*>\pi_j\}$ làm giảm KL theo phép tách của Định lý 1. KL Bernoulli có đạo hàm bậc hai theo đối số đầu bằng $1/[x(1-x)]\ge4$, và giá trị cùng đạo hàm đầu đều bằng 0 tại điểm hai xác suất bằng nhau. Thế vào bất đẳng thức và dùng trần KL cho cận trên. Khi $W_g\to0$, $d\to0$ ngay cả với nghiệm chưa xét kích hoạt. Nếu $\beta W_g^2/4<\gamma$, decoder dùng đúng $P$.

**Trường hợp hiếm.** Với một nhóm hành động có xác suất $p>0$ dưới $P$ và $q$ dưới luật mới, $\kappa\ge\operatorname{kl}(q\Vert p)\ge q\log(1/p)-\log2$ vì entropy Bernoulli không quá $\log2$. Vậy nhóm có $p\to0$ không thể được bảo đảm khối lượng cố định. Điều này đặc biệt đáng theo dõi với lead muộn khi $k$ lớn.

**Ví dụ “The” và bốn thành phố.** Xét $k=1$, hai vị trí đều có $\ell=1$, rủi ro bằng 0, $m=(1,0.25)$. $g=(0,\sqrt{3/8})$. Dưới $P$, vị trí thứ hai có $p=1/(1+\exp(5))=0.006693$. RCD-05 cho cùng xác suất vì sàn đã thỏa. Nghiệm chưa thêm ràng buộc có log-odds $-5+8\sqrt{3/8}$, xác suất khoảng 0,47477. Cận confidence cho $0.75(q-p)\le0.15$. Ở $q=p+0.20$, KL bằng $0.53064$ nat, nhỏ hơn $0.75$ và các cận khác đều thỏa. Theo tính lõm, nghiệm là **0,206693**. Lợi ích điểm $0.20\sqrt{3/8}\approx0.12247$, lợi ích ròng khoảng $0.05615$ vượt $\gamma$. Khi đã chọn vị trí này, xác suất từng tên vẫn là $0.25$. Nếu chỉ một tên đúng, accuracy cuối vẫn có thể giảm.

## 6. Tính và lấy mẫu chính xác cho mọi $k$

### 6.1. Quy hoạch động trên các vị trí đứng sau

Đặt $u_j=m_{i_j}/\tau-\lambda r_{i_j}$. Gọi $Z_{j,h}$ là tổng trọng số $\exp(\sum u)$ của các tập chọn $h$ trong $i_j,\ldots,i_M$. Dùng $Z_{j,0}=1$, $Z_{M+1,h>0}=0$, $Z=0$ cho chỉ số bất khả thi. Khi $1\le h\le M-j+1$,

$$
Z_{j,h}=Z_{j+1,h}+\exp(u_j)Z_{j+1,h-1},\qquad
s_{j,h}=\frac{\exp(u_j)Z_{j+1,h-1}}{Z_{j,h}},\qquad
\pi_j=P(J=i_j)=\frac{\exp(u_j)Z_{j+1,k-1}}{Z_{1,k}} .
$$

$\pi_j$ chỉ dùng cho $j\le M-k+1$. Tính $\log Z$ bằng log-sum-exp. $s_{j,h}$ là xác suất lấy $i_j$ nếu còn phải chọn $h$ vị trí từ đoạn này. Khi hết chỗ để bỏ qua, xác suất lấy bằng 1.

Với đại lượng cộng $X(S)=\sum_{i\in S}x_i$, $x_i=m_i$ hoặc $r_i$, dùng bảng kỳ vọng $F^x$ trên cùng đoạn, khởi tạo $F^x_{j,0}=0$,

$$
F^x_{j,h}=(1-s_{j,h})F^x_{j+1,h}
+s_{j,h}(x_{i_j}+F^x_{j+1,h-1}).
$$

Với rủi ro chính xác, dùng $F^R_{j,0}=0$ và

$$
F^R_{j,h}=(1-s_{j,h})F^R_{j+1,h}
+s_{j,h}\big[r_{i_j}+(1-e_{i_j})F^R_{j+1,h-1}\big].
$$

Bỏ hẳn nhánh có xác suất 0, không đọc ô bất khả thi. Tại lead $i_j$,

$$
\mathbb E_P[X\mid J=i_j]=x_{i_j}+F^x_{j+1,k-1},\qquad
\mathbb E_P[R\mid J=i_j]=r_{i_j}+(1-e_{i_j})F^R_{j+1,k-1}.
$$

Đối với $g,A$ dùng trực tiếp $g_j,a_j$. Như vậy hai đại lượng liên quan đến biên được tính trên cả tập chọn. Không cần liệt kê mọi cặp hay mọi thứ tự ghi.

### 6.2. Đối ngẫu năm biến và chứng nhận nghiệm

Đặt $\alpha=\beta^{-1}$. Viết các vi phạm tuyến tính theo từng lead thành vector

$$
h_j=(L_A-a_j,\ \mu_c-\epsilon_C-c_j,\
r^+_j-\mu_{r^+}-\epsilon_R,\
r^0_j-\mu_{r^0}-\epsilon_R).
$$

Các điều kiện là $\mathbb E_q h\le0$. Nếu $\mu_a=0$, mọi $a_j=g_j=0$ nên dùng $P$ ngay. Với $\mu_a>0$, đặt $s=-\mathbb E_\pi h=(\epsilon_A\mu_a,\epsilon_C,\epsilon_R,\epsilon_R)>0$.

**Định lý 3.** Với $u\in\mathbb R_+^4$ và $v\ge0$, đặt $w=\alpha+v$ và

$$
\begin{aligned}
Z(u,v)&=\sum_j\pi_j\exp\!\left((g_j-u^\top h_j)/w\right),\\
\Psi(u,v)&=v\kappa+w\log Z(u,v),\\
q_j(u,v)&=\frac{\pi_j\exp((g_j-u^\top h_j)/w)}{Z(u,v)} .
\end{aligned}
$$

Khi đó $\max F=\min_{u,v\ge0}\Psi(u,v)$ và $q^*=q(u^*,v^*)$. Nếu hai lead có cùng $h$ và $g_i>g_j$, odds $q_i^*/q_j^*$ tăng so với $\pi_i/\pi_j$ theo hệ số $\exp((g_i-g_j)/(\alpha+v^*))>1$. Nếu $h$ khác nhau, dấu thay đổi odds phụ thuộc thêm vào $u^{*\top}(h_i-h_j)$.

*Chứng minh.* Lagrangian cho bài toán cực đại là $F(q)-u^\top\mathbb E_q h+v(\kappa-D(q))$. Thay công thức $q(u,v)$ cho đúng $\Psi(u,v)-wD_{\mathrm{KL}}(q\Vert q(u,v))$. Cực đại trên simplex bằng $\Psi$. Tại $\pi$, mọi ràng buộc bất đẳng thức có khoảng dư dương và mọi thành phần dương. Điều kiện Slater cho đối ngẫu mạnh. Hơn nữa $\Psi(u,v)\ge\mu_g+u^\top s+v\kappa$ bằng cách thử $\pi$. Do đó nghiệm đối ngẫu hữu hạn, có thể tìm trên hộp $0\le u_j\le b/s_j,\ 0\le v\le b/\kappa$ với $b=\Psi(0,0)-\mu_g$. Lấy tỷ số hai nghiệm cho công thức odds. Nghiệm primal duy nhất ngay cả khi nhân tử không duy nhất. $\square$

**Quy tắc giải tham chiếu.** Khởi tạo $u=v=0$. Gradient đối ngẫu là $(-\mathbb E_{q(u,v)}h,\ \kappa-D(q(u,v)))$ theo vi phân trực tiếp. Tại điểm $x=(u,v)$, thử bước $t=1$ rồi giảm một nửa cho tới khi $x'$ là phép chiếu $x-t\nabla\Psi(x)$ lên hộp trên và thỏa

$$
\Psi(x')\le\Psi(x)+\nabla\Psi(x)^\top(x'-x)
+\|x'-x\|_2^2/(2t).
$$

Trên hộp compact với $w\ge\alpha>0$, Hessian liên tục bị chặn. Vì thế phép giảm bước kết thúc với bước có cận dưới dương cho lịch sử cố định. Điều kiện chiếu cho $\nabla\Psi(x)^\top(x'-x)\le-\|x'-x\|^2/t$, nên hàm giảm ít nhất $\|x'-x\|^2/(2t)$. Tổng các mức giảm hữu hạn, suy ra hiệu bước tiến về 0. Mọi điểm tụ thỏa điều kiện chiếu dừng và tối ưu vì $\Psi$ lồi, là supremum của các hàm affine theo nhân tử. Không giả định một số vòng cố định luôn đủ.

**Phục hồi nghiệm khả thi.** Một nghiệm đối ngẫu xấp xỉ có thể vi phạm ràng buộc primal. Với $z=q(u,v)$, chọn

$$
\omega=\min\left\{1,\frac{\kappa}{D(z)},
\min_{j:(\mathbb E_z h)_j>0}\frac{s_j}{s_j+(\mathbb E_z h)_j}\right\},
\qquad \widehat q=(1-\omega)\pi+\omega z .
$$

Bỏ tỷ số KL nếu $D(z)=0$ và bỏ min trong cùng nếu không có vi phạm. Các ràng buộc tuyến tính thỏa nhờ phép trộn và $D(\widehat q)\le\omega D(z)$ do tính lồi. Giữ nghiệm khả thi có $F$ tốt nhất, kể cả $\pi$, và cận trên nhỏ nhất đã gặp. Khi nghiệm đối ngẫu tiến đến tập tối ưu, $z\to q^*$ theo tính duy nhất của primal, $\omega\to1$ và khoảng cách hai cận về 0.

**Chứng nhận.** Với $U$ là cận trên tốt nhất và $L_F=F(\widehat q)$,

$$
L_F-\mu_g\le V\le U-\mu_g,\qquad
\mathrm{TV}(\widehat q,q^*)\le
\sqrt{\beta(U-L_F)/2}.
$$

Thật vậy, lấy Lagrangian tại nhân tử tối ưu và $\widehat q$ khả thi cho $F(q^*)-F(\widehat q)\ge(\alpha+v^*)D_{\mathrm{KL}}(\widehat q\Vert q^*)$. Dùng cận KL ở §5. Dừng với quyết định không kích hoạt ngay khi $U-\mu_g<\gamma$. Để kích hoạt, yêu cầu $L_F-\mu_g\ge\gamma$ và $U-L_F\le10^{-8}$, tức sai số TV tối đa $0.0002$ với $\beta=8$. Nếu không phân giải được do làm tròn, sát ngưỡng hoặc hết ngân sách giải, ghi lỗi và đánh dấu lần đánh giá **INCOMPLETE**. Không âm thầm dùng nghiệm vi phạm. Khoảng cách đối ngẫu trong số học thực chưa bao gồm sai số dấu phẩy động. Kiểm toán riêng bằng độ chính xác cao. Các mệnh đề về tối ưu và odds áp dụng cho nghiệm chính xác. Các cận tuyến tính và lợi ích tối thiểu vẫn đúng với nghiệm khả thi được chứng nhận.

### 6.3. Trình tự một bước và chi phí

1. Lấy logits theo lịch gốc. Nếu $k=0$, trả tập rỗng. Nếu $k=M$, ghi mọi vị trí bằng luật token gốc.
2. Tính $B,m,e,\ell,r$, bảng $\log Z_{j,h}$ và $\pi$. Nếu ngoài cửa sổ hoặc đã dùng lần can thiệp, đặt $q=\pi$ rồi tới bước 5.
3. Tính $g,a,c,r^+,r^0$ và các moment tham chiếu. Nếu điểm hằng hoặc cận trên §5 loại trừ kích hoạt, đặt $q=\pi$ rồi tới bước 5.
4. Giải §6.2. Nếu kích hoạt, đặt $q=\widehat q$ và đánh dấu đã dùng lượt can thiệp. Nếu không, đặt $q=\pi$.
5. Rút lead theo $q$. Duyệt các vị trí sau lead theo thứ tự canvas, lấy với xác suất $s_{j,h}$ và giảm $h$ mỗi khi lấy, bắt đầu với $h=k-1$.
6. Dùng nguồn ngẫu nhiên token riêng để rút $Y_i\sim p_i$ độc lập tại $i\in S$, ghi vào canvas và cập nhật biên. Giữ đúng lịch kể cả khi đã có stop.

**Chứng minh luật lấy mẫu.** Chia tập theo có hoặc không chứa $i_j$ cho truy hồi $Z_{j,h}$ và xác suất $s_{j,h}$. Chia theo phần tử nhỏ nhất cho $\pi_j$, các lớp này phân hoạch $\mathcal S_k$. Điều kiện theo hai nhánh cho truy hồi $F^x$. Với $R$, nếu lấy $i_j$, rủi ro của phần sau chỉ được tính khi chưa có stop ở $i_j$, xác suất $1-e_{i_j}$. Vì tỷ số $Q_q/P$ hằng với mọi phần sau của cùng lead, bước 5 cho đúng xác suất lead và đúng luật điều kiện của $k-1$ vị trí còn lại. Quy nạp theo số vị trí chưa xét cho kết quả. $\square$

**Chi phí.** Tính tín hiệu từ phân phối token bằng một lần quét hỗ trợ LEX, tối đa $O(M|\mathcal V|)$. Có thể cộng dồn $\sum_{u<v}p_u^2p_v^2$ bằng cách nhân $p_v^2$ với tổng bình phương đã thấy trước $v$, tránh trừ hai moment gần bằng nhau. Sau tính tín hiệu, quét biên mất $O(L)$, DP mất $O(kM)$, mỗi lần đánh giá đối ngẫu hoặc gradient mất $O(M)$ vì số nhân tử cố định. Với $I$ lần đánh giá **kể cả các lần thử giảm bước**, thời gian là $O(L+kM+IM)$, bộ nhớ phụ $O(kM+M)$ ngoài logits và canvas. Bậc theo $M,k$ tương tự RCD-05 nhưng số vòng và hằng số có thể cao hơn. Số forward thêm bằng 0 theo thiết kế. Thời gian và VRAM thực tế chưa đo.

**Trường hợp biên.** Toàn STOP, toàn FMT, không có LEX hoặc mọi lead đều sau biên cho $g=0$ và dùng $P$. Khi $B=0$ còn có $r_i=0$, nên $P=P_0$. Không có STOP cho $R=\bar R=0$. Với $k=1$ mọi bảng phần sau dùng $h=0$. Với confidence bằng nhau, prior đều trên tập con, còn $P$ có thể khác đều do rủi ro. Confidence rất lệch vẫn cho support dương trong số học thực. Với block, dùng tọa độ và biên cục bộ theo [đặc tả gốc](RCD_METHOD_SPEC.md), giữ một cờ và cửa sổ theo lịch **toàn lượt**, không đặt lại khi chuyển block. Bảo đảm exposure khi đó chỉ áp dụng trong block đang xử lý.

## 7. Từ lịch sử đến phân phối đáp án

### 7.1. Tác động chính xác khi chỉ can thiệp một lần

Với một prompt cố định, gọi $\sigma$ là bước đầu đủ điều kiện, $\sigma=\infty$ nếu không có. $P$ và decoder đề xuất có cùng luật đến ngay trước $\sigma$, vì điều kiện kích hoạt chỉ dùng lịch sử và chúng đều chạy $P$ trước đó. Trên quỹ đạo tham chiếu vẫn tính cờ đủ điều kiện theo cùng quy tắc, kể cả khi không thực thi can thiệp.

Với $H=H_\sigma$, gọi $K_y(S,H)$ là xác suất kết thúc trong biến cố $y$ nếu chọn tập $S$, rút token theo luật gốc và tiếp tục bằng $P$. $y$ có thể là một nhóm đúng cụ thể, sai, rỗng, hoặc một tập câu trả lời. Đặt $K_y(j,H)=\mathbb E_P[K_y(S,H)\mid J=i_j,H]$. Ở đây dùng $q,\pi$ cho luật lead tại $H$, với $q$ là luật thực sự lấy mẫu. Đặt $d(H)=\tfrac12\sum_j|q_j-\pi_j|$, bằng 0 trên quỹ đạo không kích hoạt. Khi $d>0$, chia các thay đổi thành phần được thêm và bị bớt,

$$
K_y^+(H)=\sum_j\frac{[q_j-\pi_j]_+}{d}K_y(j,H),\qquad
K_y^-(H)=\sum_j\frac{[\pi_j-q_j]_+}{d}K_y(j,H).
$$

Hai tổng trọng số đều bằng 1. Nếu $d=0$, đặt cả hai bằng 0. Đây là phép phân tích **sau** khi giải, không ràng buộc nhóm nào phải nhận khối lượng.

**Định lý 4.** Gọi $\mathbb P,\mathbb Q$ là luật quỹ đạo đầy đủ gồm cả các tập được chọn. Với $p_y,q_y$ là xác suất cuối tương ứng,

$$
\boxed{q_y-p_y=
\mathbb E_{\mathbb P}\big[
\mathbf{1}\{\sigma<\infty\}\,d(H)\,[K_y^+(H)-K_y^-(H)]
\big].}
$$

Ngoài ra,

$$
\begin{aligned}
D_{\mathrm{KL}}(\mathbb Q\Vert\mathbb P)
&=\mathbb E_{\mathbb P}[\mathbf{1}\{\sigma<\infty\}D(q)],\\
\mathrm{TV}(\mathbb Q,\mathbb P)
&=\mathbb E_{\mathbb P}[\mathbf{1}\{\sigma<\infty\}d],\\
|q_y-p_y|&\le \mathrm{TV}(\mathbb Q,\mathbb P).
\end{aligned}
$$

*Chứng minh.* Phân hoạch các quỹ đạo theo lịch sử đầu tiên kích hoạt, cộng thêm trường hợp không kích hoạt. Mỗi ô có cùng trọng số dưới hai luật. Trong ô hữu hạn, luật suffix khi biết lead trùng nhau. Vì thế hiệu xác suất cuối bằng $\sum_j(q_j-\pi_j)K_y(j,H)=d(K_y^+-K_y^-)$. Quy ước mọi số hạng của ô không kích hoạt bằng 0. Tỷ số xác suất quỹ đạo rút gọn còn tỷ số chọn tập tại $\sigma$, vì các kernel token và tiếp diễn sau cùng một lịch sử trùng nhau. Tính kỳ vọng log tỷ số và nửa kỳ vọng độ lệch tuyệt đối của tỷ số so với 1 trên từng ô cho hai đẳng thức tiếp theo. Gộp các quỹ đạo cho cùng đầu ra chỉ có thể làm giảm TV theo bất đẳng thức tam giác và giảm KL theo phân rã ở Định lý 1. Các đẳng thức về quỹ đạo do đó chỉ cho cận trên đối với đầu ra. $\square$

**Hệ quả thực hành.** Một mức TV rất nhỏ giới hạn cả hiệu ứng có thể xảy ra với accuracy. TV lớn cho phép cả lợi và hại. Nếu $K_y^+=K_y^-$ với mọi nhóm đúng, tín hiệu lexical tăng nghiêm ngặt mà phân phối nhóm giữ nguyên. Nếu hai nhánh luôn dùng hai alias của cùng một nhóm, ta có đúng phản ví dụ đó.

**Phạm vi của F2.** Fork theo [khóa 04](04_PHASE_II_RESEARCH_LOCK.md) dùng lịch sử và continuation Strict Det. Đồng nhất thức tại một $H$ vẫn đúng khi thay cả hai continuation bằng Det. Trung bình fork Det không ước lượng trực tiếp kỳ vọng trên quỹ đạo $P$ trong định lý. Một phép kiểm tra bổ sung có thể dùng prefix và continuation $P$ để kiểm tra đúng đẳng thức. Giữ riêng phép kiểm tra này với endpoint F2 đã khóa.

### 7.2. Khi nào tác động này cải thiện độ phủ?

Từ đây $\pi_y$ ký hiệu phân phối **nhóm đáp án khi đúng**, tách khỏi $\pi_j$ của vị trí. Giả sử matcher gán mỗi lượt đúng cho đúng một nhóm, mỗi lượt sai không thuộc nhóm nào. Viết $a=\sum_y p_y$ trên các nhóm đúng, $\pi_y=p_y/a$ nếu $a>0$. Đặt $\Delta_y=q_y-p_y$ và $\Delta a=\sum_y\Delta_y$. Nếu cả hai yield đều dương,

$$
\pi'_y-\pi_y=\frac{\Delta_y-\pi_y\Delta a}{a+\Delta a}.
$$

Tăng khối lượng đúng theo đúng tỷ lệ hiện tại, tức $\Delta_y=\pi_y\Delta a$ ở mọi nhóm, giữ nguyên toàn bộ phân phối có điều kiện. Khi đó độ phủ thô có thể tăng.

**Mệnh đề 5.** Với $K$ lượt độc lập, đặt $F_K(p)=\sum_y[1-(1-p_y)^K]$. Đây là kỳ vọng số nhóm đúng phân biệt. Với $K\ge2$,

$$
K\sum_y \Delta_y(1-q_y)^{K-1}
\;\le\;F_K(q)-F_K(p)\;\le\;
K\sum_y \Delta_y(1-p_y)^{K-1}.
$$

*Chứng minh.* Xác suất không gặp nhóm $y$ qua $K$ lượt là $(1-p_y)^K$. Cộng các chỉ báo đã gặp nhóm cho công thức kỳ vọng. Hàm $h(x)=1-(1-x)^K$ có đạo hàm $K(1-x)^{K-1}$ giảm nghiêm ngặt trên $[0,1]$. Hai tiếp tuyến tại $p_y$ và $q_y$ cho hai cận. $\square$

Cận trái dương là điều kiện đủ cho tăng độ phủ. Cận phải không dương loại trừ tăng độ phủ. Hai cận trái dấu thì cần tính trực tiếp. Ở cùng $a>0$, chuyển $\epsilon$ khối lượng có điều kiện từ nhóm $i$ thường gặp sang $j$ ít gặp hơn với $0<\epsilon\le(\pi_i-\pi_j)/2$ làm $F_K$ tăng nghiêm ngặt. Thật vậy, trong quá trình chuyển, tốc độ tăng bằng $a[h'(a(\pi_j+\epsilon))-h'(a(\pi_i-\epsilon))]$, dương tới lúc hai khối lượng bằng nhau. Chia $F_K$ cho số nhóm chuẩn của prompt cho expected recall. Với đúng $m$ lượt hợp lệ độc lập, dùng $F_m(\pi)$ thay thế. Trên mẫu quan sát, giữ rarefaction siêu bội theo từng cặp, tránh cắm tần suất mẫu vào công thức quần thể.

**Ví dụ tính tay.** Với $K=8$, $a=0.8$ và hai nhóm đúng, chuyển từ $\pi=(0.9,0.1)$ sang $(0.75,0.25)$ cho $F_8$ từ $2-0.28^8-0.92^8\approx1.487$ lên $2-0.40^8-0.80^8\approx1.832$. Chuyển ngược lại làm giảm đúng bằng mức trên. Để xác định chiều, cần quan sát continuation và nhóm đúng. Điểm $g$ không chứa nhãn nhóm.

### 7.3. Trường hợp câu trả lời mở

Cho $V(y)$ là chỉ báo câu hợp lệ và $D(y,y')$ là khoảng cách cosine theo evaluator. Đặt $h(y,y')=V(y)V(y')D(y,y')$. Với hai lượt độc lập có luật đầu ra $\mu$, $\mathrm{SVP}(\mu)=\iint h\,d\mu\,d\mu$. Nếu $\xi=\mu_Q-\mu_P$ thì tính đối xứng cho

$$
\Delta\mathrm{SVP}=2\iint h\,d\mu_P\,d\xi+\iint h\,d\xi\,d\xi.
$$

Đây là khai triển tích của hai bản sao độc lập. Ngay cả khi biến đổi phân phối một lượt là tuyến tính theo lượng chuyển $d$ tại cùng lịch sử, SVP chứa cả số hạng bậc hai. Báo riêng tỷ lệ cặp hợp lệ $f$ và khoảng cách có điều kiện $D_c$. Trên hỗ trợ chung, phân rã đúng theo prompt–seed là

$$
\Delta\mathrm{SVP}
=(f_Q-f_P)\frac{D_{c,Q}+D_{c,P}}2
+(D_{c,Q}-D_{c,P})\frac{f_Q+f_P}2 .
$$

Nếu một phía thiếu hai câu hợp lệ, SVP phía đó bằng 0, $D_c$ không xác định. Báo phần ngoài hỗ trợ chung riêng. Không suy ra dấu của thành phần thứ hai từ thành phần thứ nhất.

## 8. Cách kiểm chứng và điều kiện bác bỏ

### 8.1. Phép kiểm tra trước khi phân tích kết quả

| Hạng mục bàn giao | Phép kiểm tra cần có | Nếu thất bại |
|---|---|---|
| Luật tập con và DP | Với canvas nhỏ, liệt kê toàn bộ tập đúng $k$, đối chiếu $Z,\pi,c,r^+,r^0$, xác suất từng tập, tổng xác suất, KL, TV và histogram lấy mẫu. Kiểm tra $k=0,1,2,M$ và lịch có $k=4,8$. | Lỗi phương pháp hoặc triển khai, dừng diễn giải kết quả |
| Token | Với cùng lịch sử, kiểm tra phân phối token thường và hiếm sau chọn, nguồn ngẫu nhiên độc lập, không làm đổi top-$p$. Tắt can thiệp phải tái tạo $P$. | Chưa cô lập lựa chọn vị trí |
| Biên | Toàn STOP, không STOP, toàn FMT, nhiều STOP trước nội dung đã ghi, có sẵn biên, lead sau biên. Đối chiếu $R$ bằng tính xác suất stop đầu tiên. | Chưa chứng nhận bảo vệ biên |
| Điểm $g$ | So sánh tổng theo cặp, công thức moment và ví dụ §3. Kiểm tra trường hợp đồng điểm, alias, nhiễu, nhiều đáp án hợp lệ. | Sai số số học hoặc hạn chế của proxy cần tách riêng |
| Tối ưu | So với giải trực tiếp trên simplex nhỏ. Ghi vi phạm primal, khoảng cách đối ngẫu, số vòng, tỷ lệ dùng phép trộn, ngưỡng sát $\gamma$, dưới tràn, chi phí và VRAM. | Không dùng kết quả chưa chứng nhận để chọn ứng viên |
| Toàn quỹ đạo | Có tối đa một bước khác $P$ về **luật**. Đối chiếu hai vế §7 trên cây nhỏ có thể liệt kê chính xác. Đếm NFE và số lần ghi. | Không áp dụng Định lý 4 nếu có nhiều lần can thiệp |

Bộ kiểm thử và audit cũ chỉ xác nhận những thành phần của RCD-05 đã kiểm tra. Bảng này là danh sách công việc cho agent triển khai.

### 8.2. Đối chứng và các dự đoán có thể sai

**Ngân sách.** Dùng đúng Dream-v0-Instruct-7B và LLaDA-8B-Instruct, BF16, prompt, role map và evaluator đã khóa. CoverageQA và bộ ngắn $L=64,T=32$, InfChat $L=128,T=64$. Giữ lịch thật của từng model. Không đổi trọng số, không thêm forward, không rerank hoặc dùng thông tin giữa tám lượt độc lập. Bắt đầu bằng DEV 30 prompt mỗi task, 24 prompt ngắn, seed 101/202 và 303 cho fork. Low-NFE và block là phép chuyển giao riêng.

**Replay.** Tính tín hiệu trên cùng lịch sử Det/PL15, tách early/mid/late. Cờ đã dùng phải được dựng từ **toàn bộ prefix của lịch sử replay**, không khởi tạo lại ở từng hàng. Nếu chỉ lưu trạng thái rời rạc, có thể khảo sát nghiệm một bước nhưng chưa đo được luật có cờ và chưa đủ cho matching chính thức. Báo tỷ lệ kích hoạt, thời điểm, xác suất lead 0/1, $W_g$, $\Delta_g$, $V$, $d$, KL, $A,A_{\mathrm{full}},C,R,\bar R$, tỷ lệ từng ràng buộc sát cận và phần lợi ích còn lại sau hiệu chỉnh số học. Nếu không kích hoạt hoặc $d$ quá nhỏ để giải thích hiệu ứng quan sát, kiểm tra lại giả thuyết về mức can thiệp và tham chiếu trước khi diễn giải.

**Đối chứng đặc hiệu.** Risk-only chính là $P$. Dùng lại họ $Q_{\mathrm{ctrl}}(S)\propto\exp(C(S)/\tau'-\lambda'\bar R(S))$ và hiệu chỉnh mới trên DEV như [giao thức 03](03_EXPERIMENTAL_PROTOCOL.md). Cả hai phía đo KL so với **CP15** $P_0$, khác với trần $D(q)$ so với $P$. Đặt $Z_\lambda=\mathbb E_{P_0}\exp(-\lambda\bar R)$. Thay $Q_q/P_0=(Q_q/P)(P/P_0)$ vào định nghĩa KL cho

$
D_{\mathrm{KL}}(Q_q\Vert P_0)=D(q)-\lambda q^\top r^+-\log Z_\lambda .
$$

Khớp trung bình KL và $\bar R$ theo từng model × task, dung sai bằng giá trị lớn hơn giữa 10% trị tuyệt đối trung bình ứng viên và mức tối thiểu 0,001 nat hoặc 0,00001 exposure tương ứng. Báo thêm $R$, sai lệch từng pha và trên quỹ đạo tự sinh. Nếu không khớp, không kết luận đặc hiệu vai trò. Một đối chứng có cùng trung bình toàn quỹ đạo vẫn có thể tác động khác thời điểm.

**Fork chính.** Trên quỹ đạo Strict Det, lấy lịch sử đầu tiên đủ điều kiện thật sự. Một nhánh lấy tập theo $Q$, một nhánh theo $P$, sau đó tiếp tục cùng Strict Det. Lấy lại hành động mỗi lượt, tám continuation mỗi nhánh, ghép ngẫu nhiên theo vị trí và bước. Endpoint là $\Delta U(m)$ trên CoverageQA. Với mỗi prompt–seed, $m$ là số lượt đúng nhỏ hơn giữa hai nhánh, $h$ là số đúng của nhánh đang chấm và $h_y$ là số đúng nhóm $y$,

$$
U(m)=\sum_y\left[1-\frac{\binom{h-h_y}{m}}{\binom h m}\right]\quad(m>0),\qquad U(0)=0.
$$

Xác suất bỏ sót một nhóm là tỷ số số cách chọn $m$ lượt không có nhóm đó trên tổng số cách chọn. Giữ các cặp $m=0,1$ và công bố số có $m\ge2$. Nếu chỉ tăng tỷ lệ đúng mà không tăng equal-hit, chưa có bằng chứng phục hồi nhóm ở cùng số lượt đúng.

**Ablation ưu tiên, từng thay đổi một.** Giữ CP15 + Risk18, cùng giới hạn và số lần can thiệp. So $g$ với $g^2$, điểm ba lượt và $a$ để tách giá trị của tín hiệu. So quy tắc lần đầu đủ điều kiện với chỉ được xét ở bước 0 để kiểm tra timing. Báo đồng thời mức kích hoạt và KL của từng biến thể vì đổi thang điểm đổi cả mức can thiệp. Các phép này không thay thế $Q_{\mathrm{ctrl}}$. Nếu $g$ tăng nhưng phương án mới chỉ sinh alias, tăng sai ở câu ít đáp án hoặc chỉ làm tăng số câu sạch, thu hẹp kết luận tương ứng.

**Tách thứ tự ghi khỏi kiểm soát biên.** Ví dụ “The” và bốn thành phố có $R=\bar R=0$. Nó chứng minh thuật toán có thể hoạt động cả khi không có cạnh tranh với STOP. Vì thế, nếu kết quả B dương, vẫn cần phân biệt can thiệp vào thứ tự nói chung với lợi ích do kiểm soát exposure. Dùng một đối chứng DEV bổ sung theo thiết kế $2\times2$.

| | Tắt can thiệp sớm | Bật can thiệp sớm |
|---|---|---|
| Không phạt hoặc giới hạn exposure | $P_0$ | Giải §4 với $\pi$ tính từ $P_0$, bỏ hai cận $r^+,r^0$ |
| Có phạt và giới hạn exposure | $P$ | RCD v2 đầy đủ |

Giữ nguyên stop ID, renderer, biên thật, $a,g$, luật token và lịch ghi ở cả bốn ô. Hàng đầu chỉ bỏ phần kiểm soát exposure tường minh. Với chỉ số $Y$ trên cùng prompt, lấy hiệu ứng bật trừ tắt ở hàng dưới rồi trừ hiệu ứng tương ứng ở hàng trên. Khi dùng equal-hit cho tương tác thăm dò, lấy cùng $m$ nhỏ nhất trong cả bốn ô. Khi dùng khoảng cách có điều kiện, lấy hỗ trợ chung cả bốn. Báo thời điểm và TV vì hai hàng có thể kích hoạt ở các lịch sử khác nhau.

Nếu lợi ích tương tự ở cả hai hàng hoặc chỉ xuất hiện khi không có rủi ro, dữ liệu ủng hộ tác dụng của thứ tự ghi. Muốn quy thêm vai trò cho cạnh tranh với STOP cần có sự khác biệt phù hợp trên lịch sử có exposure, xem cả mức che nội dung và dịch chuyển nhóm đúng trong fork cùng trạng thái. Tương tác trên rollout gộp thay đổi của prior và hai cận rủi ro, chưa cô lập tác động nhân quả của một token STOP cụ thể. Giữ nguyên các phép so sánh từng cặp của B và họ kiểm định đã khóa.

### 8.3. Bảng quyết định giữ nguyên

Áp dụng độc lập trên **cả hai** model. [Khóa 04, §§2–6](04_PHASE_II_RESEARCH_LOCK.md) là nguồn quyết định khi có khác biệt.

| Mức | Mục tiêu |
|---|---|
| A · Điều kiện đề nghị thay M3 | InfChat vượt Det về SVP và Distinct-K-Valid, vượt M3 về SVP với p Holm < 0,05 trên hai model. CoverageQA vượt Det về macro Recall@8, cận dưới 95% ΔAccuracy ≥ −0,03. Compliance ngắn ≥ 0,85 và Rep4 < 0,02 riêng trên InfChat và bộ ngắn. |
| B · Bằng chứng cơ chế | Equal-hit tốt hơn $P$ và $Q_{\mathrm{ctrl}}$, cận dưới 95% ΔAccuracy ≥ −0,03 với từng đối chứng, fork đúng chiều. Conditional dissimilarity tốt hơn M3 và $Q_{\mathrm{ctrl}}$ trên hỗ trợ chung. Tất cả hiệu ứng dương và p Holm < 0,05 cho họ 10 kiểm định để kết luận mạnh trên hai task. |
| C · Mục tiêu cạnh tranh | SVP vượt từng EGI, TLC10, PL15, RCD-05. Macro Recall@8 vượt cả bốn và M3. Đây là so sánh điểm cùng prompt và ngân sách. Claim ưu thế thống kê cần họ 18 phép thử riêng. |

Mốc F3 lịch sử Dream / LLaDA lần lượt là SVP của EGI **0,17870 / 0,17380** và macro Recall@8 của TLC10 **10,157% / 8,220%**. Không dùng các số này làm ngưỡng tuyệt đối trên prompt mới. Chỉ lặp và lựa chọn trên DEV, lưu cả lần thất bại. F3 seed 404/505 đã xem. Muốn xác nhận cần tập độc lập đã khóa ngoài Phase C. Không tự động sửa freeze dù vượt bảng trên. Phase C còn có biên ΔClean ≥ −0,05 và các cam kết riêng.

## 9. Những quyết định sau hai vòng phản biện

| Vấn đề | Đề xuất hoặc phản biện từ Neon | Quyết định cho ứng viên 0.1 |
|---|---|---|
| Phương án cạnh tranh | Hai cặp LEX khác nhau cùng lặp, cho điểm $g^2$. Đuôi phân tán đánh lừa điểm ba lượt. | Dùng $g$ lấy căn và giữ $g^2$ làm đối chứng. |
| Không gian tối ưu | Vòng 1 đề xuất nghiêng phân phối từng lead bằng KL. Vòng 2 chỉ ra một vị trí rủi ro có thể chặn cả nhóm điểm cao nếu chỉ cho dịch chuyển hai lớp. | Giải trên toàn simplex lead, giữ suffix có điều kiện. Không phân lớp cứng. |
| Guardrail | Tránh ép confidence và exposure bằng nhau. Sàn $A$ bằng đúng kỳ vọng gốc có thể loại mọi hướng hữu ích. | Dùng khoảng dư một phía. Kiểm tra cả exposure chính xác và cộng. Chấp nhận rủi ro mất một phần cơ hội so với sàn cũ. |
| Thời điểm, KL và support hiếm | Phân biệt TV một bước, quỹ đạo và đầu ra. Trần KL hạn chế nhóm rất hiếm. Chọn lead có thể bỏ sót vị trí tốt ở phần sau. | Giữ một can thiệp có ngưỡng và cả trần KL. Báo tỷ lệ bị chặn. Chưa mở rộng sang mọi vị trí trong tập. |
| Mức can thiệp | Vòng 1 gợi ý $\beta=1.5$ và slack confidence theo độ lệch chuẩn. | Dùng $\beta=8$ và giới hạn tuyệt đối cho thử nghiệm đầu để tránh độ lệch chuẩn gần 0 siết chặt can thiệp. Đây là lựa chọn của bản tổng hợp, chưa được xác nhận trên mô hình. |

Hai vòng dùng agy với model `gemini-4-neon-xhigh`, chỉ trao đổi tóm tắt toán học. Vòng hai phản biện phương án trung gian. Các biến đổi sau đó, tham số, chứng minh và giao thức ở trên do người soạn tổng hợp. Chưa có đánh giá độc lập toàn bộ bản cuối.

**Kết luận được phép ở thời điểm này.** Đã có một luật hành động cụ thể và các tính chất có điều kiện có thể kiểm tra. Việc tiếp cận thêm nhóm đúng, duy trì accuracy, cải thiện SVP và thắng baseline đều là giả thuyết thực nghiệm còn mở.
