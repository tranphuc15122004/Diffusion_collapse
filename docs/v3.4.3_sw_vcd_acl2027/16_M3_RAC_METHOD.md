# M3 RAC(3,18) · Chọn vị trí ghi trong mô hình khuếch tán ngôn ngữ

**Reachability-Aware Commitment** · Tài liệu phương pháp 16 · Phiên bản khóa tại Stage II-E

Một câu trả lời có thể chứa từ đúng nhưng người đọc không bao giờ thấy từ đó. Giả sử mô hình đã ghi “York” ở vị trí 1. Vị trí 0 còn trống. Nếu bước tiếp theo điền STOP vào vị trí 0, phần văn bản được trả về sẽ rỗng. Nếu điền “New”, người đọc có thể nhận được “New York”. Mô hình có thể tránh một số kết thúc sớm bằng cách đợi thêm ngữ cảnh. Mặt khác, đợi quá lâu có thể khiến lựa chọn ban đầu thu hẹp vào một đáp án duy nhất.

**Câu hỏi của M3.** Khi chỉ được ghi thêm hai vị trí, ta nên lấy mẫu cặp nào để còn cơ hội tạo ra các nội dung khác nhau, đồng thời hạn chế việc một STOP che mất phần bên phải?

## Ý tưởng trong một công thức

Tại một trạng thái cố định, gọi $S$ là tập vị trí sẽ ghi. M3 bắt đầu từ phân phối chọn vị trí theo độ tự tin $Q_0$, rồi thay đổi xác suất của từng tập theo hai đại lượng tính được từ chính lượt dự đoán hiện tại.

$$
\boxed{\displaystyle
Q_{\rm M3}(S)=
\frac{Q_0(S)\exp\{3U(S)-18R(S)\}}
{\sum_{A}Q_0(A)\exp\{3U(A)-18R(A)\}}}
$$

- **$Q_0$ · Ưu tiên ban đầu.** Các vị trí có dự đoán tập trung thường được chọn sớm hơn. Mỗi cặp hợp lệ vẫn có xác suất dương.
- **$U$ · Lợi ích.** Thưởng cho vị trí có nhiều lựa chọn ngoài STOP, sau khi tính khả năng lựa chọn đó còn nằm trước biên dừng ngay sau bước ghi.
- **$R$ · Rủi ro.** Phạt lượng nội dung hiện có hoặc dự kiến bị che nếu cặp vừa chọn tạo ra biên dừng sớm hơn.

M3 chỉ thay đổi **vị trí** được ghi. Ở cùng trạng thái và vị trí đã chọn, token vẫn được rút theo phân phối của mô hình sau nhiệt độ và top-p. Trạng thái ở bước sau có thể khác, vì thế phân phối của cả câu có thể đổi.

> **Phạm vi của kết quả.** Ta chứng minh công thức trên là nghiệm duy nhất của một bài toán tối ưu cục bộ có điều chuẩn KL. Việc tăng số nhóm đáp án đúng, giữ accuracy và tăng đa dạng ngữ nghĩa là các giả thuyết thực nghiệm riêng. Hai hệ số 3 và 18 là lựa chọn thực nghiệm.

## Cách đọc

Mục 1–2 trình bày cơ sở thực nghiệm và giả thiết. Mục 3–6 suy ra các thành phần của công thức. Mục 7 tính tay một ví dụ. Mục 8 nối kết quả một bước với đầu ra cuối. Mục 9–12 dành cho triển khai, kiểm chứng và cách trình bày trong paper. Phụ lục có bản Method tiếng Anh dùng cho bản thảo. Tài liệu chỉ xét M3 đã khóa, theo mã tại `6b4e9a7`.

# 1. Từ quan sát đến câu hỏi thiết kế

## 1.1. Đúng nhiều lần và tìm được nhiều đáp án

Với một câu hỏi có $G$ nhóm đáp án đúng, gọi $h_g$ là số lượt khớp nhóm $g$ trong $K$ lượt, mỗi lượt được gán tối đa một nhóm. Đặt $h=\sum_g h_g$. Hai chỉ số đo hai khía cạnh khác nhau.

$$
\mathrm{Acc}=\frac{h}{K},\qquad
\mathrm{Recall}@K=\frac{1}{G}\sum_{g=1}^{G}\mathbf{1}\{h_g>0\}.
$$

Nếu có bốn nhóm và tám lượt, cả $(6,0,0,0)$ và $(2,2,1,1)$ đều có accuracy 75%. Recall lần lượt là 25% và 100%. Mục tiêu của dự án là làm cho nhiều đáp án đúng có thể xuất hiện trong ngân sách hữu hạn, đồng thời giữ tỷ lệ đúng. Macro Recall lấy trung bình chỉ số theo câu, nên thêm một nhóm có ảnh hưởng lớn hơn ở câu có ít nhóm chuẩn.

## 1.2. Ba quan sát định hướng thiết kế

**O1 · Chính sách chọn vị trí có thể lọc token.** Trong [B1-A](02_EVIDENCE_MAP.md), trên Dream với cùng PL20, đổi cách xếp hạng từ xác suất của token vừa rút sang độ tự tin của phân phối cho cùng 100 hit trên 160 lượt, nhưng tổng số nhóm theo câu tăng từ 31 lên 37. Kết quả này gợi ý tách quyết định chọn vị trí khỏi danh tính token vừa rút. Mục 3 chỉ ra cơ chế lọc bằng xác suất có điều kiện.

**O2 · Thứ tự ghi còn ảnh hưởng sau khi bỏ lọc.** Giữ nguyên luật token cục bộ (TPP) và thay Det bằng PL20, số nhóm tăng từ 27 lên 37 trên Dream và từ 23 lên 29 trên LLaDA. Chênh lệch sau cân bằng hit có $p$ hai phía 0,156 và 0,375. Do đó có lý do khảo sát thứ tự ghi, nhưng chưa thể quy mức tăng cho khả năng tiếp cận nhóm đúng ở cùng số hit.

**O3 · STOP có giá trị phụ thuộc vị trí.** Trong [Stage I](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md), cấm STOP ở vị trí 0 trên Dream InfChat đưa tỷ lệ rỗng từ 10% về 0, trong khi SVP vẫn bằng 0,105 ở độ chính xác báo cáo. Một can thiệp EOSER khác làm tỷ lệ tuân thủ câu ngắn giảm từ 0,948 xuống 0,792. Điều này thúc đẩy cách phạt theo phần có thể bị che. STOP ở cuối một đáp án ngắn có thể hoàn toàn hợp lý.

## 1.3. Quyết định mô hình hóa

M3 giữ ngẫu nhiên trong chọn vị trí, đo độ phân tán sau khi tách STOP và tính trực tiếp ảnh hưởng của STOP giữa các vị trí ghi cùng bước. Các quan sát trên thúc đẩy lựa chọn này. Chúng không xác định duy nhất hàm Gini, chuẩn hóa rủi ro hay hệ số phạt. B1-A và Stage II cũng khác quy ước xếp hạng trước hoặc sau top-p, nên các bảng được đọc riêng.

# 2. Trạng thái, giả thiết và điều kiện áp dụng

## 2.1. Một bước giải mã

Đánh số vị trí phần sinh từ $0$ đến $L-1$. Lịch sử $H_t$ gồm prompt, nội dung đã ghi, các MASK và dự đoán hiện tại. Để gọn, từ đây các xác suất một bước đều điều kiện theo $H_t$. Viết $\mathcal M$ cho tập MASK có thể ghi, $M=|\mathcal M|$ và $k=\min(k_t,M)$ cho số vị trí phải ghi. Trong một lượt sinh, chọn $S\subseteq\mathcal M$ có $|S|=k$. Ký hiệu $K$ viết hoa đếm số lượt sinh cho một câu. Ta xét lịch đơn điệu trên toàn vùng sinh, mỗi vị trí được ghi đúng một lần.

Gọi $\mathcal E$ là tập ID kết thúc. Biên cũ là vị trí STOP đã ghi đầu tiên, hoặc $L$ khi chưa có STOP.

$$
B=\min\big(\{j\notin\mathcal M:x_j\in\mathcal E\}\cup\{L\}\big).
$$

Công thức này xét toàn bộ vùng sinh đang giải mã. **Vị trí sau biên vẫn có thể được chọn** để đáp ứng lịch ghi. Chúng không trực tiếp tạo lợi ích hay làm mất thêm khối lượng trước biên. Khi vẫn là ngữ cảnh của mô hình, chúng có thể gián tiếp ảnh hưởng các bước sau.

## 2.2. Các giả thiết dùng trong chứng minh

| Ký hiệu | Điều kiện | Cần cho |
|---|---|---|
| A1 | Token đã ghi được giữ cố định. Phần hiển thị kết thúc ngay trước STOP đầu tiên. | Biên chỉ dịch sang trái hoặc giữ nguyên. |
| A2 | Biết $H_t$, các ứng viên $Y_i$ được rút độc lập theo $p_i$. | Tích xác suất không STOP và luật của cặp. |
| A3 | Biết $H_t$, lựa chọn $S$ độc lập với toàn bộ các giá trị $Y_i$ vừa rút. | Bảo toàn phân phối token cục bộ. |
| A4 | $Q_0$ có hỗ trợ đầy đủ trên các tập kích thước $k$ và điểm hữu hạn. | Nghiệm duy nhất và phép lấy log. |
| A5 | Các lượt sinh độc lập, cùng luật cho cùng prompt. | Công thức số nhóm kỳ vọng ở mục 8. |

A2 nói về phép rút của decoder tại một bước. Mô hình vẫn có thể dự đoán các vị trí phụ thuộc mạnh vào nhau sau khi thêm ngữ cảnh. A5 chỉ cần để diễn giải nhiều lượt. A3 ở bảng này là giả thiết độc lập, khác với tiêu chí bảo toàn accuracy thường được gọi là “gate A3” trong báo cáo.

## 2.3. Ba giả thuyết có thể sai

**H1.** Độ phân tán token còn nhìn thấy giúp phân tán nhóm đúng. **H2.** Giảm khối lượng bị che giúp giữ câu hợp lệ và đủ ý. **H3.** Mức thay đổi có ích đủ lớn để vượt độ dao động theo prompt và seed. Mục 10–11 nêu phép đối chiếu và bằng chứng trái chiều cho từng giả thuyết.

# 3. Phân phối tham chiếu và bảo toàn luật token

## 3.1. Hai phân phối lấy từ cùng logits

Với logits $z_i$ sau tiền xử lý của mô hình, Stage II-C dùng nhiệt độ 0,6. Gọi $N_i$ là tập [nucleus](https://arxiv.org/abs/1904.09751) giữ các token có xác suất cao đến ngưỡng tích lũy 0,95.

$$
r_i=\operatorname{softmax}(z_i/0.6),\qquad
m_i=\max_v r_i(v),\qquad
p_i(v)=\frac{r_i(v)\mathbf1\{v\in N_i\}}{\sum_{u\in N_i}r_i(u)} .
$$

Điểm $m_i$ lấy **trước** top-p. Các đại lượng liên quan đến token thực tế, bao gồm STOP và Gini, lấy từ $p_i$ **sau** top-p. Khi nucleus chỉ còn một token, $p_i$ trở thành phân phối tất định dù $m_i$ vẫn có thể nhỏ hơn 1.

## 3.2. Từ độ tự tin đến xác suất một cặp

Đặt $a_i=\exp(m_i/0.15)$ và $A=\sum_{j\in\mathcal M}a_j$. Số 0,15 là nhiệt độ chọn **vị trí**. Theo luật [Plackett–Luce](https://doi.org/10.2307/2346567), rút lần lượt không hoàn lại với trọng số $a_i$. Một cặp không thứ tự $\{i,j\}$ có hai đường tạo thành, nên

$$
Q_0(\{i,j\})=\frac{a_i}{A}\frac{a_j}{A-a_i}
+\frac{a_j}{A}\frac{a_i}{A-a_j}.
$$

Tổng xác suất bằng 1 vì mọi chuỗi hai lần rút thuộc đúng một cặp. Tích $a_i a_j$ riêng lẻ sẽ bỏ qua hai mẫu số khác nhau. Với $k=1$, $Q_0(i)=a_i/A$. Trên replay [II-A](../../results/stage2_phase2a/PHASE2A_REPORT.md), prior PL05 quá tập trung, còn midrank15 trên LLaDA CoverageQA cho `vis_tail` 0,00741 so với 0,02863 của PL15 trong cùng phép thử. Đây là căn cứ thực nghiệm để dùng PL15.

## 3.3. Mệnh đề 1 · TPP tại một trạng thái

Với $\pi_i=\Pr(i\in S\mid H_t)>0$, quy tắc Bayes cho

$$
\Pr(Y_i=v\mid i\in S,H_t)
=p_i(v)\frac{\Pr(i\in S\mid Y_i=v,H_t)}{\pi_i}=p_i(v).
$$

**Chứng minh.** Theo A3, tử số của tỷ lệ bằng $\pi_i$ trên hỗ trợ của $p_i$. Theo A2–A3, với mọi tập được chọn có xác suất dương, luật token đồng thời là $\prod_{i\in S}p_i(y_i)$. Mã có thể rút sẵn ứng viên ở mọi MASK, miễn bộ chọn không đọc danh tính của chúng.

Nếu xếp hạng bằng chính $r_i(Y_i)$, tỷ lệ trong công thức có thể lớn hơn 1 cho token thường gặp. Khi đó kết quả trên không còn được bảo đảm. Ngay cả khi TPP đúng, điều kiện “token xuất hiện trong câu cuối” còn phụ thuộc các STOP tương lai.

# 4. Suy ra lợi ích của nội dung còn nhìn thấy

## 4.1. Tách quyết định dừng khỏi lựa chọn token

Một phân phối đặt 50% vào STOP và 50% vào “Paris” có độ bất định cao. Nếu đã biết mô hình sẽ viết tiếp thì chỉ còn “Paris”. M3 tách hai câu hỏi này bằng các đại lượng

$$
e_i=\sum_{v\in\mathcal E}p_i(v),\qquad c_i=1-e_i,\qquad
p_i^C(v)=\frac{p_i(v)\mathbf1\{v\notin\mathcal E\}}{c_i}.
$$

Khi $c_i=0$ đặt $p_i^C=0$ và các điểm đa dạng bằng 0. Mã dùng ngưỡng $c_i\le10^{-8}$ cho nhánh này. Trong M3, “nội dung” bao gồm **mọi token ngoài STOP**, kể cả dấu câu và khoảng trắng. Đây là quy ước đo lường ở cấp token.

Với $c_i>0$, hai lần rút độc lập $V,V'$ từ $p_i^C$ trùng nhau với xác suất $\sum_v p_i^C(v)^2$. Do đó

$$
u_i=\Pr(V\ne V')=1-\sum_v p_i^C(v)^2,\qquad w_i=c_i u_i.
$$

Gini $u_i$ đo khả năng phân biệt hai lựa chọn khi đã tiếp tục. $w_i$ là kỳ vọng của điểm $1-p_i^C(Y_i)$ nếu token vừa rút là nội dung, bằng 0 nếu là STOP. Vì chỉ có **một** điều kiện rút được nội dung thực, hệ số là $c_i$. Xác suất hai lần rút từ $p_i$ đều cho nội dung khác nhau sẽ là $c_i^2u_i$, một đại lượng khác.

## 4.2. Mệnh đề 2 · Phần thưởng kỳ vọng ngay sau bước ghi

Một token mới ở $i$ chỉ có thể nhìn thấy khi $i<B$ và không vị trí được chọn nào ở bên trái sinh STOP. Cho tập $S$ cố định, đặt

$$
s_i(S)=\prod_{h\in S,\ h<i}(1-e_h),\qquad
\bar w_i=\mathbf1\{i<B\}w_i,\qquad
\boxed{U(S)=\frac1k\sum_{i\in S}s_i(S)\bar w_i}.
$$

**Chứng minh.** Với mỗi $i$, thưởng $1-p_i^C(Y_i)$ nếu $Y_i$ là nội dung còn nhìn thấy ngay sau bước này. Sự kiện không có STOP mới ở bên trái chỉ phụ thuộc các $Y_h$ với $h<i$. Theo A2–A3, nó có xác suất $s_i(S)$ và độc lập với $Y_i$ khi biết $H_t,S$. Kỳ vọng phần thưởng tại $i$ bằng $s_i(S)\bar w_i$. Cộng các kỳ vọng rồi chia cho số vị trí ghi $k$ cho công thức trên và $0\le U\le1$.

Với $i<j$, cặp nhận $U_{ij}=(\bar w_i+c_i\bar w_j)/2$. Vị trí $j$ phải “sống sót” qua quyết định tại $i$. Sắp chỉ số theo thứ tự văn bản ở đây không có nghĩa là dự đoán lại $j$ sau khi biết token tại $i$. Hai token dùng chung một lượt tính.

# 5. Suy ra rủi ro của biên dừng

## 5.1. Phần nào có thể bị che?

Trước khi chọn $S$, ta ghi nhận khối lượng hiện tại $d_j$ tại mọi vị trí. Một token ngoài STOP đã ghi được tính trọn một đơn vị. Với vị trí còn che, mô hình chỉ biết xác suất tiếp tục.

$$
d_j=\begin{cases}
0 & j\ge B,\\
1 & j<B,\ j\notin\mathcal M,\\
c_j & j<B,\ j\in\mathcal M .
\end{cases}
\qquad
D=\sum_{j=0}^{L-1}d_j,\qquad
\Lambda_i=\sum_{j>i}d_j .
$$

Đây là ý nghĩa của `risk_mode=all`. Nếu bên phải $i$ đã có ba token nội dung và không còn MASK trước biên thì $\Lambda_i=3$. Chỉ đếm MASK sẽ cho 0 dù một STOP ở $i$ có thể che cả ba token. Tổng lấy **nghiêm ngặt bên phải**, vì bản thân vị trí dừng không được tính là nội dung bị che.

## 5.2. Mệnh đề 3 · Rủi ro một bước không đếm trùng

Đặt $B'=\min(\{i\in S:Y_i\in\mathcal E\}\cup\{B\})$. Nếu $B'<B$, khối lượng bị che theo giá trị trước khi ghi là $\Lambda_{B'}$. Nếu biên không đổi, lượng mất bằng 0. Khi đó

$$
\begin{aligned}
C(S)&=\mathbb E[\mathbf1\{B'<B\}\Lambda_{B'}\mid H_t,S]\\
&=\sum_{i\in S,\,i<B}s_i(S)e_i\Lambda_i,\qquad
R(S)=\begin{cases}
C(S)/(D+10^{-6}) & D>10^{-8},\\
0 & D\le10^{-8}.
\end{cases}
\end{aligned}
$$

**Chứng minh.** Biến cố $B'=i<B$ đòi hỏi $Y_i$ là STOP và mọi vị trí đã chọn bên trái đều không dừng. Xác suất bằng $s_i(S)e_i$. Các biến cố theo $i$ loại trừ nhau. Do $0\le\Lambda_i\le D$, có $0\le C(S)\le D$ và $0\le R(S)\le1$.

Với $i<j$, $C_{ij}=e_i\Lambda_i+c_i e_j\Lambda_j$. Nếu cộng trực tiếp hai chi phí, ta đếm thừa $e_i e_j\Lambda_j$. Một STOP đã xuất hiện ở bên trái thì STOP bên phải không dịch biên thêm. Khi $j\ge B$, $\Lambda_j=0$.

## 5.3. Giới hạn của phép đo

$C$ là kỳ vọng chính xác của lượng mất **theo khối lượng cố định ở đầu bước**. Số token đã ghi bị che có thể tính riêng bằng cách thay $d_j$ bằng chỉ báo đã ghi trước biên. Phần dành cho MASK dùng $c_j$ hiện tại. Sau khi có ngữ cảnh mới, $c_j$ có thể tăng hoặc giảm. Vì vậy $R$ không dự báo chính xác độ dài cuối hay xác suất trả lời sai.

**Độ nhạy theo độ dài.** Với cùng lượng mất tuyệt đối, hệ số nhân của $C$ trong điểm M3 là $18/(D+10^{-6})$. Nó xấp xỉ 9 khi $D=2$ và 0,5 khi $D=36$. Như vậy, giữ nguyên tham số giữa các tác vụ vẫn có thể tạo lực phạt rất khác nhau. Đây là hệ quả của cách chuẩn hóa.

# 6. Từ hai đại lượng đến phân phối M3

## 6.1. Vì sao dùng hàm mũ?

Gọi $F(S)=3U(S)-18R(S)$. Lấy cặp có $F$ cao nhất ở mọi bước dễ làm mất các lựa chọn khác. M3 cho phép đổi phân phối tham chiếu nhưng tính chi phí cho mức thay đổi. Với $\mathcal S_k$ là các tập con kích thước $k$ của $\mathcal M$, xét

$$
\max_{Q\in\Delta(\mathcal S_k)}
\mathcal J(Q),\qquad
\mathcal J(Q)=\mathbb E_Q[F]-\mathrm{KL}(Q\|Q_0).
$$

Đây là một lựa chọn mô hình hóa. Đơn vị KL là nat. Hệ số điều chuẩn đã được hấp thụ vào 3 và 18. Hai giá trị này thuộc cấu hình M3 đã thử ở [II-B1](../../results/stage2_phase2b1/PHASE2B1_GATE1_REPORT.md) cùng các cấu hình M1 (6,6) và M2 (3,6). Vì $U$ lấy trung bình còn $R$ đã chuẩn hóa theo $D$, tỷ số 18/3 không có nghĩa mỗi token bị che luôn đáng giá sáu token mới.

## 6.2. Mệnh đề 4 · Nghiệm duy nhất

Đặt $Z=\sum_S Q_0(S)e^{F(S)}$ và $Q_*(S)=Q_0(S)e^{F(S)}/Z$. Với A4, $Z>0$. Thay $\log Q_*=\log Q_0+F-\log Z$ vào định nghĩa KL cho

$$
\mathrm{KL}(Q\|Q_*)=
\mathrm{KL}(Q\|Q_0)-\mathbb E_Q[F]+\log Z
=\log Z-\mathcal J(Q).
$$

KL không âm và chỉ bằng 0 khi hai phân phối bằng nhau. Suy ra $Q_*=Q_{\rm M3}$ là nghiệm duy nhất. Đây cũng là cách đo chính xác khoảng cách tới tối ưu của một phân phối ứng viên khác. Với $k=2$, $i<j$ và $D>10^{-8}$, thay các kết quả ở mục 4–5 vào cho

$$
\boxed{Q_*(\{i,j\})\propto Q_0(\{i,j\})
\exp\!\left[\tfrac32(\bar w_i+c_i\bar w_j)
-\frac{18(e_i\Lambda_i+c_i e_j\Lambda_j)}{D+10^{-6}}\right].}
$$

## 6.3. Hệ quả kiểm tra được

**Tỷ số xác suất.** Với hai lựa chọn $S,A$, mức thay đổi log tỷ số so với PL15 bằng $F(S)-F(A)$. Nếu $F$ như nhau trên mọi tập thì $Q_*=Q_0$. Khi mọi MASK ở sau biên, điều này xảy ra vì $U=R=0$.

**Điều được cải thiện.** Lấy kỳ vọng $\log(Q_*/Q_0)=F-\log Z$ lần lượt theo hai luật rồi trừ nhau cho

$$
\mathbb E_{Q_*}F-\mathbb E_{Q_0}F
=\mathrm{KL}(Q_*\|Q_0)+\mathrm{KL}(Q_0\|Q_*)\ge0.
$$

Bất đẳng thức là nghiêm khi $F$ không hằng. Kết quả áp dụng cho điểm tổng hợp tại cùng một lịch sử. Không thể suy riêng rằng $U$ tăng, $R$ giảm hoặc một chỉ số cuối câu được cải thiện.

**Độ nhạy.** Giữ cùng lịch sử, thay 18 bằng $\gamma$ và gọi luật mới là $Q_\gamma$. Lấy đạo hàm log xác suất cho $\partial_\gamma\log Q_\gamma(S)=-R(S)+\mathbb E_{Q_\gamma}R$. Nhân với $Q_\gamma(S)R(S)$ rồi cộng theo $S$ cho
$$
\frac{\mathrm d}{\mathrm d\gamma}\mathbb E_{Q_\gamma}R=-\operatorname{Var}_{Q_\gamma}(R)\le0.
$$
Tương tự, đạo hàm của kỳ vọng $U$ theo $\gamma$ là $-\operatorname{Cov}_{Q_\gamma}(U,R)$. Vì thế tăng phạt luôn làm rủi ro kỳ vọng giảm hoặc giữ nguyên tại cùng trạng thái, nhưng có thể làm lợi ích tăng hoặc giảm.

# 7. Tính tay một bước với ba cặp khả thi

Xét vùng sinh gồm bốn vị trí **[MASK] [đã ghi] [MASK] [MASK]**. Vị trí 1 chứa một token ngoài STOP. Chưa có biên, $B=4$, và phải ghi $k=2$. Ví dụ tự tạo có hai token nội dung A, B và một STOP. Chọn phân phối sao cho top-p giữ cả phần có xác suất dương.

| Vị trí | $p$(STOP) | $p$(A) | $p$(B) | $m_i$ | $w_i$ | $d_i$ | $\Lambda_i$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0,08 | 0,50 | 0,42 | 0,50 | 0,4565 | 0,92 | 2,10 |
| 1 | — | — | — | — | — | 1,00 | 1,10 |
| 2 | 0,10 | 0,55 | 0,35 | 0,55 | 0,4278 | 0,90 | 0,20 |
| 3 | 0,80 | 0,20 | 0,00 | 0,80 | 0 | 0,20 | 0 |

Tổng $D=3.02$. Tại vị trí 0, $w_0=0.92-(0.50^2+0.42^2)/0.92$. Vị trí 3 có độ tự tin cao nhất, nhưng chỉ có một lựa chọn nếu tiếp tục. Nó cũng không thể che thêm nội dung nào bên phải. Với cặp $\{0,2\}$, ta tính được

$$
U_{02}=\tfrac12(0.45652+0.92\times0.42778)\approx0.42504,
$$
$$
R_{02}=\frac{0.08\times2.10+0.92\times0.10\times0.20}{3.02+10^{-6}}
\approx0.06172 .
$$

| Cặp | $Q_0$ | $U$ | $R$ | $3U-18R$ | $Q_*$ |
|---|---:|---:|---:|---:|---:|
| {0, 2} | 3,32% | 0,4250 | 0,0617 | 0,1641 | 3,05% |
| {0, 3} | 40,12% | 0,2283 | 0,0556 | −0,3165 | 22,75% |
| {2, 3} | 56,56% | 0,2139 | 0,0066 | 0,5225 | 74,21% |

![](m3/pair_probabilities.png)

**Hình 1.** Bên trái so sánh hai luật. Bên phải chỉ thay hệ số phạt trên ví dụ này. Chấm màu là M3 tại $\gamma=18$. Điểm $\gamma=0$ vẫn giữ thưởng $3U$.

**Điều dễ bỏ sót.** M3 giảm kỳ vọng $R$ từ 0,02812 xuống 0,01945, đồng thời giảm cả $U$ từ 0,22667 xuống 0,22359. Phần giảm rủi ro đủ bù phần mất lợi ích. Dù cặp {0, 2} có điểm dương, xác suất vẫn giảm do chuẩn hóa với hai cặp còn lại. Các tỷ lệ được làm tròn riêng.

# 8. Từ quyết định một bước tới đáp án cuối

## 8.1. Điều kiện để một thay đổi có ích

Giữ lịch sử $H$ và cùng một luật giải mã cho các bước sau. Gọi $K_g(S)$ là xác suất cuối cùng đúng ở nhóm $g$ nếu chọn $S$ bây giờ, đã lấy trung bình trên các token và mọi lựa chọn tương lai. Đặt $P_Q(g\mid H)=\sum_S Q(S)K_g(S)$. Thay nghiệm mục 6 và tách tích hai kỳ vọng cho

$$
\boxed{
P_{Q_*}(g\mid H)-P_{Q_0}(g\mid H)
=\frac{\operatorname{Cov}_{Q_0}(e^{F(S)},K_g(S))}
{\mathbb E_{Q_0}e^{F(S)}}.}
$$

**Ý nghĩa.** M3 tăng xác suất một nhóm khi các tập có trọng số tương đối cao hơn thường dẫn tới nhóm đó. Nếu mọi $K_g(S)$ bằng nhau, thay đổi phân phối vị trí dù lớn cũng không giúp nhóm này. Thay $K_g$ bằng $\sum_g K_g$ cho điều kiện tương ứng về accuracy. Đây là đẳng thức cho một lần đổi luật, với cùng phần tiếp nối. Không được cộng các chênh lệch đo trên những lịch sử tùy ý để kết luận cho toàn quỹ đạo.

## 8.2. Vì sao cần nhiều nhóm ở cùng số lượt đúng?

Với một prompt, gọi $a$ là xác suất đúng và $\pi_g$ là xác suất thuộc nhóm $g$ khi đúng, giả sử $a>0$. Theo A5, xác suất bỏ lỡ nhóm $g$ trong $K$ lượt là $(1-a\pi_g)^K$. Tổng chỉ báo xuất hiện cho

$$
\mathbb E[N_K]=\sum_{g=1}^G[1-(1-a\pi_g)^K],
\qquad \mathbb E[\mathrm{Recall}@K]=\mathbb E[N_K]/G .
$$

Nếu $a=0$ thì cả hai bằng 0. Giữ $a>0$ và $K\ge2$. Hàm $f(x)=1-(1-ax)^K$ có đạo hàm $Ka(1-ax)^{K-1}$ giảm theo $x$. Chuyển $\epsilon$ từ nhóm lớn $i$ sang nhóm nhỏ $j$ làm tổng tăng vì $f'(\pi_j+\epsilon)-f'(\pi_i-\epsilon)>0$ trước khi hai nhóm bằng nhau. M3 không quan sát $\pi_g$. Hai token khác nhau có thể là hai bí danh của cùng đáp án, hoặc một token dẫn đến đáp án sai.

## 8.3. Vì sao lợi ích cục bộ không cộng dồn?

Gắn cho mỗi token nội dung đã ghi điểm $b_j=1-p_j^C(Y_j)$ tại thời điểm ghi. Gọi $\Phi$ là tổng điểm còn nhìn thấy. Sau một bước, điểm mới có kỳ vọng $kU$, nhưng nếu xuất hiện STOP sớm hơn thì các điểm cũ bên phải biến mất. Với $\mathcal O$ là tập token đã ghi trước $B$,

$$
\mathbb E[\Phi'-\Phi\mid H,S]
=kU(S)-\sum_{i\in S,\,i<B}s_i(S)e_i
\sum_{j\in\mathcal O,\,j>i}b_j.
$$

Số hạng cuối theo đúng phân hoạch ở mục 5. M3 phạt khối lượng $d_j$, khác với điểm cũ $b_j$. Vì vậy không thể coi tổng điểm M3 là độ đa dạng của văn bản cuối.

# 8 (tiếp). Khi nào cả quỹ đạo tăng độ phủ?

## 8.4. Mệnh đề 5 · Phân rã chính xác theo thời gian

So sánh hai decoder chạy từ cùng prompt. Ký hiệu $P$ là PL15 và $Q$ là M3, cùng lịch và luật rút token. Với $t=0,\ldots,T$, đặt $V_t^P(H)$ là xác suất cuối cùng thuộc nhóm đúng $g$ nếu từ trạng thái $H$ ở bước $t$ tiếp tục bằng $P$. Đặt

$$
K_{t,g}^P(H,S)=\mathbb E[V_{t+1}^P(H_{t+1})\mid H_t=H,S_t=S].
$$

Kỳ vọng dùng chung được vì khi cố định $H,S$, hai decoder có cùng luật cập nhật. Ký hiệu $p_g^Q,p_g^P$ là xác suất của nhóm $g$ từ đầu. Với các lịch dùng luật mũ chính xác ở mục 6,

$$
\boxed{p_g^Q-p_g^P=
\sum_{t=0}^{T-1}\mathbb E_{H_t\sim Q}\!
\left[\frac{\operatorname{Cov}_{S\sim P_t(\cdot\mid H_t)}
(\exp F_t(S),K_{t,g}^P(H_t,S))}{Z_t(H_t)}\right].}
$$

**Chứng minh.** Viết hiệu kỳ vọng của $V_T^P(H_T)$ và $V_0^P(H_0)$ trên quỹ đạo sinh bởi $Q$. Đầu cuối là chỉ báo nhóm $g$, đầu gốc là $p_g^P$. Chèn các giá trị trung gian để được tổng kỳ vọng của $V_{t+1}^P-V_t^P$. Biết $H_t$, số hạng đầu có kỳ vọng $\sum_S Q_t(S)K_{t,g}^P(H_t,S)$, còn số hạng sau bằng $\sum_S P_t(S)K_{t,g}^P(H_t,S)$. Áp dụng mục 8.1 tại từng trạng thái cho kết quả. Bước buộc ghi tất cả có hiệp phương sai bằng 0.

## 8.5. Hệ quả cho $K$ lượt độc lập

Đặt $\delta_g=p_g^Q-p_g^P$. Dùng phân tích hiệu hai lũy thừa trong công thức mục 8.2, ta thu được

$$
\mathbb E_Q[N_K]-\mathbb E_P[N_K]=\sum_g W_g\delta_g,\qquad
W_g=\sum_{\ell=0}^{K-1}(1-p_g^P)^{K-1-\ell}(1-p_g^Q)^\ell.
$$

Các trọng số không âm, giảm khi xác suất nhóm ở một trong hai luật tăng. Đổi xác suất của một nhóm rất hiếm có thể đóng góp gần $K$ lần mức đổi ấy cho kỳ vọng số nhóm. Ngược lại, một nhóm gần như luôn xuất hiện có ít dư địa. Chênh lệch accuracy chỉ là $\sum_g\delta_g$.

**Điều kiện có thể bác bỏ.** Muốn tăng độ phủ ở cùng accuracy cho một prompt, cần $\sum_g\delta_g=0$ và $\sum_g W_g\delta_g>0$. Điều kiện này áp dụng ở mức phân phối. Ví dụ, nếu mọi tập chỉ dẫn đến hai cách viết cùng một đáp án với xác suất đúng như nhau, tăng Gini token vẫn cho $\delta_g=0$ với mọi nhóm. M3 không tính $K_{t,g}^P$ khi chạy. Các đẳng thức giúp xác định phần cần kiểm chứng bằng thực nghiệm.

# 9. Quy trình giải mã và chi phí

## 9.1. Thuật toán cho một lượt sinh

**Đầu vào.** Prompt và checkpoint cố định, vùng sinh dài $L$, lịch ghi $k_t$, tập STOP, các tham số ở mục 3 và 6. Khởi tạo phần sinh bằng MASK. Mỗi lượt sử dụng nguồn ngẫu nhiên độc lập theo mô hình xác suất trong mục 2.

1. **Dự đoán.** Chạy mô hình một lần trên trạng thái hiện tại. Tính $r_i,m_i,p_i$ từ cùng logits. Xác định MASK, $B$ và số vị trí $k$ cần ghi.
2. **Xử lý biên.** Nếu $k=0$, bỏ qua bước ghi. Nếu $k=M$, tất cả MASK phải được ghi. Khi đó chỉ có một tập hợp lệ và có thể đi thẳng tới bước 5.
3. **Tính tín hiệu.** Từ $p_i$ tính $e_i,c_i,w_i$. Duyệt từ phải sang trái để có $\Lambda_i$ trước khi cộng $d_i$ vào tổng đang giữ. Tổng cuối cùng là $D$.
4. **Lấy mẫu vị trí.** Với $k=2$, liệt kê $i<j$ và tính $\ell_{ij}=\log Q_0(\{i,j\})+3U_{ij}-18R_{ij}$. Dùng log-softmax rồi rút một cặp. Với $k=1$, áp dụng cùng công thức cho từng vị trí với $U_i=\bar w_i$ và $C_i=e_i\Lambda_i$.
5. **Ghi đồng thời.** Tại $i\in S$ ghi ứng viên $Y_i\sim p_i$. Loại các vị trí đó khỏi tập MASK. Các dự đoán còn lại sẽ được tính lại ở bước sau.
6. **Kết thúc.** Sau lịch ghi, lấy phần văn bản trước STOP đầu tiên. Lặp độc lập $K=8$ lần để đánh giá. Không dùng đáp án chuẩn khi giải mã.

## 9.2. Chính xác ở lịch nào?

| Mô hình | Bước đầu | Bước giữa | Bước cuối |
|---|---:|---:|---:|
| LLaDA-8B-Instruct | 2 | 2 | 2 còn lại |
| Dream-v0-Instruct-7B | 1 | 2 | 3 còn lại |

Đã kiểm tra 2.048 quỹ đạo M3 ở II-C trên hai seed 101/202, gồm 640 lượt CoverageQA, 640 InfChat và 768 lượt sinh trên bộ câu ngắn. Bước cuối Dream có $k=M=3$, vì thế không cần xấp xỉ. Ở lịch khác có $2<k<M$, mã dùng 256 đề xuất [Gumbel-Top-k](https://proceedings.mlr.press/v97/kool19a.html) rồi lấy mẫu lại theo $e^F$. Phân phối hữu hạn đó chỉ xấp xỉ luật đích.

## 9.3. Chi phí ngoài mô hình

Cho từ vựng cỡ $V$, tính tín hiệu trên phân phối đã có tốn $O(LV)$ nếu xử lý toàn vùng, quét hậu tố $O(L)$, liệt kê và chuẩn hóa $\binom M2$ cặp tốn $O(M^2)$ thời gian và bộ nhớ trong bản hiện tại. Với 64 và 128 MASK có lần lượt 2.016 và 8.128 cặp. M3 không thêm lượt forward. Việc xử lý các cặp vẫn tốn thời gian và bộ nhớ thực.

# 10. Đối chiếu với thực nghiệm trên hai mô hình

## 10.1. Tách tác dụng của PL15 và của M3

[Stage II-C](../../results/stage2_phase2c/PHASE2C_REPORT.md) dùng 20 prompt validation mỗi tác vụ, $K=8$. Bảng chính dưới đây chỉ dùng seed 101 và 202. Seed 42 đã tham gia chọn cấu hình. Hai seed mới vẫn dùng cùng tập câu. Đơn vị thống kê là prompt, sau khi lấy trung bình seed trong từng prompt.

**InfChat.** Một câu sinh hợp lệ khi được bộ chấm đối xứng xếp là `substantive` và Rep4 dưới 5%. Đặt $v_a$ là chỉ báo hợp lệ và $z_a$ là embedding BGE-M3 chuẩn hóa. Chỉ số đa dạng cặp hợp lệ được tính trên tất cả cặp.

$$
\mathrm{SVP}(q)=\binom K2^{-1}\sum_{a<b}v_av_b(1-z_a^\top z_b).
$$

Với dưới hai câu hợp lệ, SVP bằng 0. Khi có đủ cặp, SVP bằng tỷ lệ cặp hợp lệ nhân độ khác biệt trung bình trong các cặp hợp lệ **của cùng prompt**. Vì vậy tăng SVP có thể đến từ tăng số câu hợp lệ, tăng độ khác biệt hoặc cả hai.

| Model | Đối chứng | SVP gốc | SVP M3 | Chênh lệch [CI 95%] | $p$ Holm |
|---|---|---:|---:|---:|---:|
| Dream | Det | 0,0976 | 0,1454 | +0,0477 [0,0232 đến 0,0765] | 0,0036 |
| LLaDA | Det | 0,1232 | 0,1641 | +0,0408 [0,0089 đến 0,0761] | 0,0282 |
| Dream | PL15 | 0,1331 | 0,1454 | +0,0122 [−0,0091 đến 0,0330] | 0,2920 |
| LLaDA | PL15 | 0,1494 | 0,1641 | +0,0146 [−0,0033 đến 0,0325] | 0,2908 |

Báo cáo dùng bootstrap ghép cặp 5.000 lần và kiểm định đổi dấu 10.000 lần theo prompt, có hiệu chỉnh Holm cho SVP. Chênh lệch được tính trước làm tròn. So với Det, M3 tăng SVP trên cả hai mô hình. So với PL15 cùng cách rút cặp, hai khoảng đều chứa 0. Việc chuyển từ Det sang PL15 đã làm SVP tăng trên cả hai mô hình trong bảng này. So với PL15, tỷ lệ câu hợp lệ tăng 6,25 điểm phần trăm trên Dream và 4,06 điểm trên LLaDA.

## 10.2. CoverageQA có kết luận khác

| Model | Đối chứng | Nhóm gốc → M3 | ΔRecall@8 | ΔAcc [CI 95%] |
|---|---|---:|---:|---:|
| Dream | Det | 22,5 → 30,0 | +1,44 | +2,19 [−5,63 đến 10,00] |
| LLaDA | Det | 22,0 → 28,5 | +0,96 | −1,56 [−9,06 đến 5,94] |
| Dream | PL15 | 32,0 → 30,0 | −1,08 | −0,94 [−4,69 đến 3,12] |
| LLaDA | PL15 | 25,0 → 28,5 | +0,64 | −0,63 [−2,50 đến 1,25] |

Nhóm là tổng số nhóm đúng theo câu, trung bình hai seed. Chênh lệch tính theo điểm phần trăm. So với Det, cả hai cận dưới accuracy đều thấp hơn −3 điểm. Chưa đủ bằng chứng về bảo toàn accuracy theo tiêu chí này. Quy tắc dùng cận dưới −3 điểm được áp dụng để đối chiếu với [khóa sau F3](04_PHASE_II_RESEARCH_LOCK.md), không phải tiêu chuẩn dùng để chọn M3 ban đầu.

# 11. Kiểm tra cơ chế và giới hạn kết luận

## 11.1. H1 · Có thêm nhóm sau khi cân bằng hit?

Với từng cặp phương pháp trên cùng câu và seed, chọn $m$ là số hit nhỏ hơn. Nếu một nhánh có $h$ hit và $h_g$ hit thuộc nhóm $g$, xác suất bỏ qua nhóm $g$ khi rút đều $m$ hit không hoàn lại là $\binom{h-h_g}{m}/\binom hm$. Vì thế số nhóm kỳ vọng sau cân bằng là

$$
E_m=\sum_{g=1}^{G}\left(1-\frac{\binom{h-h_g}{m}}{\binom{h}{m}}\right).
$$

Quy ước $E_0=0$. Ở II-C với seed 101/202, khi so với PL15, tổng theo prompt của M3 và PL15 lần lượt là **28,58 và 30,92 trên Dream**, **27,56 và 25,00 trên LLaDA**. Dấu thay đổi theo mô hình. Đối chứng khác làm $m$ thay đổi, nên không trừ hai kết quả đã cân bằng với hai đối chứng khác nhau.

## 11.2. H2 · Có bằng chứng nào về STOP?

Ở [II-B2](../../results/stage2_phase2b2/PHASE2B2_REPORT.md) seed 42, Dream có 10/160 lượt STOP tại vị trí 0 với PL15 và 5/160 với M3. Trên LLaDA, cả hai đều có 0/160. Tỷ lệ hợp lệ cải thiện ở cả hai mô hình, nên riêng chỉ số STOP đầu câu không giải thích được toàn bộ hiệu ứng. Trên bộ ngắn 24 câu, tỷ lệ tuân thủ trung bình ba seed của M3 đạt 93,6% và 96,5%, cao hơn ngưỡng 85%.

## 11.3. H3 · Phần nào của công thức tạo khác biệt?

Trong ablation `U_add` của II-C, thay $U_{ij}$ bằng $(\bar w_i+\bar w_j)/2$, **giữ nguyên $R_{ij}$**. Seed 101 cho chênh SVP của M3 so với biến thể này là +0,0003 trên Dream và −0,0006 trên LLaDA. Thí nghiệm này chưa tách được vai trò của hệ số $c_i$ trong rủi ro, cũng chưa chứng minh hai luật tương đương.

**Phân tích bổ sung từ quỹ đạo CoverageQA.** Đếm bước ghi hai vị trí đầu trên 20 câu, hai seed 101/202, tám lượt mỗi câu. Các bước tính từ 1.

| Mô hình | Bước ghi 0 trung bình | 0 trước 1 | Cùng bước | 1 trước 0 | Trong đó 1 là STOP |
|---|---:|---:|---:|---:|---:|
| Dream | 19,48 | 122 | 19 | 179 | 75/179 |
| LLaDA | 24,47 | 116 | 9 | 195 | 124/195 |

M3 thường ghi vị trí 1 trước vị trí 0. STOP ở vị trí 1 có thể là kết thúc đúng của đáp án một token. Thống kê này mô tả lịch ghi, chưa cho biết đổi thứ tự trên chính các lượt đó có cải thiện câu trả lời hay không. Không dùng STOP tương lai làm tín hiệu giải mã.

# 12. Đối chiếu mã nguồn và tái lập

## 12.1. Cấu hình M3 đã khóa

Dùng [Stage II-E](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) làm chuẩn nhận dạng phương pháp. Trọng số BF16 cố định, Strict TPP, nhiệt độ token và xếp hạng bằng 0,6, xếp hạng trước top-p, top-p 0,95. CoverageQA và bộ ngắn dùng $L=64,T=32$, InfChat dùng $L=128,T=64$. $T$ ở đây là số bước. Lấy tám lượt độc lập, không dùng chung thông tin giữa các lượt.

```text
--alg strict_tpp --temperature 0.6 --rank-temperature 0.6
--rank-pre-top-p --top-p 0.95 --rac-enable --rac-prior pl15
--rac-alpha 3 --rac-gamma 18 --rac-eta-h 0
--rac-risk-mode all --rac-u-mode visible
--rac-interaction-mode joint --rac-kl-cap 0
```

Đây là nhóm cờ cấu hình. Không giới hạn cửa sổ can thiệp, không sửa xác suất STOP bằng hazard. `kl_cap=0` tắt giới hạn KL bổ sung. Trong metadata II-C, `interaction_mode=None` cùng `u_mode=visible` được giải thành `joint`. STOP của Dream là 151643 và 151645, của LLaDA là 126081 và 126348.

| Phép tính | Nơi đối chiếu |
|---|---|
| Nhiệt độ, top-p, điểm xếp hạng | [llada_sampler.py](../../src/llada_sampler.py#L145), [model_loader.py](../../src/model_loader.py#L563) |
| $e,c,u,w$ và biên | [rac_sampler.py, dòng 34–134](../../src/rac_sampler.py#L34) |
| Khối lượng và hậu tố | [Dòng 135–192](../../src/rac_sampler.py#L135) |
| PL trên cặp, prior | [Dòng 220–264](../../src/rac_sampler.py#L220) |
| Điểm, KL và các trường hợp $k$ | [Dòng 535–640](../../src/rac_sampler.py#L535) |
| Hàm chọn vị trí trong rollout | [Dòng 1172 trở đi](../../src/rac_sampler.py#L1172) |

## 12.2. Kiểm chứng độc lập trên CPU

Chạy từ thư mục chứa tài liệu, trong môi trường có NumPy, SciPy và PyTorch.

```bash
python m3/verify_math.py
python m3/verify_math.py --trajectories --plot
```

Lệnh đầu liệt kê các thứ tự PL và kết quả token cho 288 trạng thái tổng hợp, kể cả STOP chắc chắn, toàn nội dung và biên đã đóng. Sai số tuyệt đối lớn nhất so với mã đang dùng là $1.49\times10^{-7}$ cho xác suất tập, $1.16\times10^{-7}$ cho kỳ vọng $U$ và $2.07\times10^{-8}$ cho kỳ vọng $R$ (làm tròn lên). Đẳng thức KL đối xứng có sai số dưới $2\times10^{-14}$. Mô phỏng 200.000 lượt cho ví dụ mục 7 kiểm tra thêm phân phối cặp và token. Trên 64 cây xác suất ba bước, sai số lớn nhất của hai đẳng thức ở mục 8.4–8.5 dưới $10^{-14}$.

Dựng PDF bằng lệnh `bash m3/build_pdf.sh` với Pandoc và XeLaTeX. Lệnh kiểm tra thứ hai cần Matplotlib và các tệp NPZ, metadata II-C cục bộ ngoài Git. Xem [mã kiểm tra](m3/verify_math.py), [kết quả lưu](m3/eq_verified_numbers.json) và [số liệu II-C](../../results/stage2_phase2c/phase2c_summary.json). Kiểm tra này không sinh lại đáp án của mô hình. Không dùng số liệu của các phương pháp khác trong báo cáo Phase C để suy ra hiệu quả M3.

# Phụ lục · Method for the manuscript

## Reachability-Aware Commitment

A diffusion decoder can assign high confidence to a stop token even when the positions to its right contain useful text. Committing that token early can remove those positions from the visible answer. We model this interaction when choosing which positions to commit. We leave the conditional token sampler unchanged and use one model evaluation per denoising step.

**Position selection.** Given the current history, let $\mathcal M$ denote the masked positions, $k$ the commit budget, and $B$ the first committed stop position, or the canvas length if no stop has been committed. We use a Plackett–Luce reference distribution $Q_0$ over size-$k$ subsets of $\mathcal M$, with weights $\exp(m_i/0.15)$, where $m_i$ is the maximum token probability before nucleus truncation. We compute all remaining signals from the sampling distribution $p_i$ after truncation.

**Visible token diversity.** Let $e_i$ be the stop probability and $c_i=1-e_i$. Conditional on a non-stop token, two independent samples from $p_i^C$ disagree with probability $1-\sum_v p_i^C(v)^2$. We weight this by $c_i$, setting the result $w_i$ to zero if $c_i=0$. For a selected set $S$, position $i<B$ remains visible upon committing a non-stop token only if no earlier position in $S$ emits a stop. Under independent token draws, this event has probability $s_i(S)=\prod_{h\in S,h<i}c_h$ conditional on the non-stop draw at $i$. Our utility is
$$
U(S)=k^{-1}\sum_{i\in S,\,i<B}s_i(S)w_i.
$$

**Boundary risk.** Before the current boundary, assign mass $d_j=1$ to committed positions and $d_j=c_j$ to masked positions. Set $d_j=0$ elsewhere. With $D=\sum_j d_j$, define
$$
R(S)=\frac{\sum_{i\in S,\,i<B}s_i(S)e_i\sum_{j>i}d_j}{D+10^{-6}}
$$
for $D>10^{-8}$, and zero otherwise. The events that $i$ is the earliest new stop are mutually exclusive. The numerator therefore gives the expected amount of pre-step mass occluded to the right of the new boundary.

**Sampling rule.** Maximizing $\mathbb E_Q[3U-18R]-\mathrm{KL}(Q\|Q_0)$ yields the unique distribution $Q(S)\propto Q_0(S)\exp(3U(S)-18R(S))$. We fix both coefficients across models and tasks. For $k=2$, we enumerate unordered pairs in $O(|\mathcal M|^2)$ time after a linear suffix scan. Because selection is independent of the sampled token identities conditional on the history, each selected token retains its local sampling law. Changes in subsequent context can still alter answer accuracy and group coverage. We evaluate these outcomes separately.
