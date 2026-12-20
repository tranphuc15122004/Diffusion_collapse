# Chọn một lần đổi vị trí bằng số lựa chọn từ vựng kỳ vọng

## Bài toán và điều cần chứng minh

Cùng K=8 lượt sinh độc lập, mỗi lượt 32 lần gọi LLaDA, mỗi bước ghi 2 vị trí. Giữ nguyên luật token và tách nguồn ngẫu nhiên chọn vị trí khỏi nguồn rút token. Không dùng nhãn, văn bản của lượt khác hay forward phụ. K trong công thức là hằng số của giao thức. Bài toán thực nghiệm có ba điều kiện là đạt A3, hơn EGI về equal-hit và hơn TLC10 về Recall. So với RCD-05 và RCD v2 theo từng cặp riêng.

[32 cấu hình trước](../LF_TARGETS_2026-12-19.md) cho thấy năm cấu hình vượt EGI về equal-hit đều trượt A3. Lợi thế của cả năm đổi dấu khi bỏ riêng một câu. Do đó cần tách ba đối tượng khác nhau là độ đa dạng của token có thể ghi, phân phối cặp token thực tế và số nhóm đáp án đúng sau sinh. Các mệnh đề sau là suy dẫn cho [cài đặt này](../leftloop/paired_action.py). Chưa có chứng nhận tính mới hay bảo đảm ngoài mẫu.

## 1. Hai hành động và một ngân sách trên toàn đường sinh

Ở lịch sử H trước khi ghi, D={a,b} là hai vị trí chưa ghi có confidence lớn nhất theo Strict TPP Det. a có confidence cao hơn. L là mask trái nhất. B={a,L} chỉ khả thi nếu L đứng trước STOP đã ghi, L không thuộc D, lịch còn cho phép và chưa đổi cặp lần nào. Gọi $p_i$ là phân phối token sau nucleus tại i, $m_i$ là xác suất lớn nhất trước nucleus ở nhiệt độ rank. Hành động chỉ phụ thuộc H, logits và ngẫu nhiên vị trí. Với xác suất z chọn B, còn lại chọn D. Sau khi đổi cặp, luôn theo Det trên lịch sử hiện tại. Mọi lựa chọn đều được thực hiện trước khi đọc kết quả rút token ở bước đó. Vì thế luật token có điều kiện trên cặp đã chọn vẫn là tích các $p_i$.

Cho ngân sách $0\le b_*<1$. Trên một đường sinh của Det, đặt $s_0=1$ và $s_{t+1}=s_t(1-z_t)$. Ở bước t, đặt

$$0\le z_t\le u_t=\min\{\eta,\ [1-(1-b_*)/s_t]_+\}.$$

Khi không khả thi, đặt $u_t=0$. Đây là ngân sách xác suất đổi cặp, không phải ngân sách lỗi chính xác.

**Mệnh đề 1.** Với P là luật Det, Q là luật mới trên quỹ đạo bao gồm cả vị trí và token,

$$TV(Q,P)=\Pr_Q(\text{đổi cặp})=1-\mathbb E_P[s_T]\le b_*.$$

**Chứng minh.** Quy nạp cho $s_t\ge 1-b_*$. Trên mọi quỹ đạo của Det, mật độ xác suất dưới Q bằng mật độ dưới P nhân $s_T$. Mọi quỹ đạo có đổi cặp đều nằm ngoài hỗ trợ Det vì có lần chọn B khác D ở cùng lịch sử. Do đó tổng khối lượng chung là $\mathbb E_P[s_T]$. Lấy một trừ giá trị này cho đẳng thức. Hệ quả là với mọi sự kiện cuối Y, kể cả trả lời đúng, $|Q(Y)-P(Y)|\le b_*$. Nếu đổi cặp có xác suất dương thì $KL(Q\Vert P)$ trên quỹ đạo là vô hạn. Không thể dùng KL hữu hạn so với một prior ngẫu nhiên khác để thay cận này.

Gọi $V_D(H,A)$ là xác suất đúng sau khi chọn cặp A rồi theo Det. Khi điều kiện hóa theo bước đổi cặp đầu tiên, thu được đồng nhất thức

$$\Delta Acc=\sum_t\mathbb E_P[s_t z_t(V_D(H_t,B)-V_D(H_t,D))].$$

Biểu thức này cho biết chính xác khi nào can thiệp làm giảm accuracy. Chẳng hạn, nếu có một cận thật $\delta_t(H)$ cho phần dương của $V_D(H,D)-V_D(H,B)$ thì tổn thất không quá $\sum_t E_P[s_tz_t\delta_t]$. Confidence và độ ổn định chưa được hiệu chuẩn thành $\delta_t$. Ngân sách thử 0,35–0,90 cho cận xấu nhất lớn hơn nhiều biên A3. Ngay cả $b_*=0,03$ chỉ khống chế kỳ vọng quần thể, không bảo đảm cận dưới bootstrap của một mẫu cụ thể.

## 2. Phụ thuộc trong cặp ghi

Đặt $G(p)=1-\sum_v p_v^2$. Nếu J là một phân phối chung bất kỳ có hai biên p và q thì

$$TV(J,p\otimes q)\le\min\{G(p),G(q)\}.$$

**Chứng minh.** Với $K_i$ là phân phối thành phần thứ hai khi thành phần đầu là i, ta có $q=\sum_jp_jK_j$. Suy ra

$$TV(J,p\otimes q)=\sum_i p_i TV(K_i,q)
\le\sum_{ij}p_ip_j TV(K_i,K_j)
\le\sum_{i\ne j}p_ip_j=G(p).$$

Đổi vai trò cho cận còn lại. Nếu hai biến bằng nhau gần như chắc chắn thì cận đạt dấu bằng. Nếu cả hai độc lập thì sai số bằng 0 kể cả khi cận lớn. Nếu biên đúng là p',q' khác biên mô hình, một cận hợp lệ là $\min(G(p'),G(q'))+TV(p',p)+TV(q',q)$, chặn trên bởi 1. Không có dữ liệu nhận diện hai số hạng hiệu chuẩn ở đây.

Do đó giữ một vị trí rất chắc chắn có thể giới hạn sai lệch do lấy mẫu song song trong trường hợp khớp biên. Đây là động cơ cho phí cục bộ

$$c=\alpha(m_b-m_L)_++\rho\min\{G(p_a),G(p_L)\}.$$

Vế thứ nhất bằng phần giảm tổng confidence của hai vị trí, vế thứ hai là cận cho cặp mới khi khớp biên. Tổng c là phí thiết kế. Nó không đo trực tiếp xác suất trả lời sai, cũng không phải chênh lệch phụ thuộc thật giữa D và B. [Zhang và cộng sự](sources/01_parallel_error.md), [kết quả ACL](sources/02_acl_parallelism.md) và [CAPDEC](sources/03_capdec.md) cho thấy cần phân biệt thứ tự với phụ thuộc khi ghi song song.

## 3. Số lựa chọn thay thế có cơ hội được ghi trong K lượt

Tại L, lấy tối đa 32 token lexical có xác suất hiện tại lớn nhất, bỏ token lexical đứng đầu. Với mỗi token còn lại, đặt $h_v=\min(p_{t,L}(v),p_{t-1,L}(v))$. Tại t=0 hay trong đối chứng không dùng quá khứ, đặt $h_v=p_{t,L}(v)$. Các token ngoài tập có $h_v=0$. L là cùng chỉ số tuyệt đối ở hai bước vì chỉ có thao tác bỏ mask. $h_v$ là khối lượng chung, không phải xác suất đúng. Tiêu chí hiện tại loại cả phương án đứng nhất và phần đuôi ngoài top 32.

Xét K bản sao độc lập **của cùng lịch sử H**. Để phân tích, mỗi khi đổi cặp và rút v ở L, đánh dấu v với xác suất $h_v/p_{t,L}(v)$ nếu mẫu số dương. Không thực hiện thao tác đánh dấu trong decoder. Xác suất đánh dấu v ở một bản sao là $zh_v$. Theo tuyến tính kỳ vọng, số loại dấu khác nhau kỳ vọng là

$$F_K(z)=\sum_v [1-(1-zh_v)^K].$$

Cách đặt này dùng số loại trong K lượt, khác điểm cạnh tranh theo cặp. Đó là số loại từ vựng thay thế có thể quy cho nhánh đổi, không phải mức tăng ròng so với đường Det. Det vẫn có thể sinh cùng token ở bước sau.

Giải bài toán một chiều với $\lambda>0$

$$\max_{0\le z\le u_t}J(z)=F_K(z)/K-cz-\lambda z^2/2.$$

$$J'(z)=\sum_v h_v(1-zh_v)^{K-1}-c-\lambda z,$$
$$J''(z)=-(K-1)\sum_v h_v^2(1-zh_v)^{K-2}-\lambda<0.$$

Nghiệm duy nhất bằng 0 nếu $\sum h_v\le c$, bằng $u_t$ nếu $J'(u_t)\ge0$, còn lại là nghiệm $J'=0$. Nếu $u_t=0$ nghiệm luôn bằng 0. Chia đôi 24 vòng cho khoảng sai số biến tối đa $u_t/2^{24}$ trong số học thực. Tính lõm còn cho chứng nhận hậu nghiệm
$$J(z^*)-J(z)\le\max\{(u_t-z)J'(z),-zJ'(z)\}.$$
Với cùng tổng h, chuyển một phần khối lượng từ token lớn sang token nhỏ làm tăng hoặc giữ $F_K(z)$ theo tính lõm, nhưng không bảo đảm z tối ưu tăng với mọi phân phối. Phần điều khiển không cập nhật trọng số mô hình. Cần đọc phân phối tại hai vị trí, lưu dự báo trước, chi phí ngoài forward cho mỗi lượt mỗi bước là $O(|V|+24\cdot31)$ khi dùng top 32 cố định, bộ nhớ bản tham chiếu giữ một tensor $O(L|V|)$ từ bước trước.

## 4. Từ cùng lịch sử tới các lượt thật

Các lượt thật chỉ có chung prompt. Mỗi lượt có thể đi qua lịch sử khác. Để tránh đếm nhầm cùng chuỗi với các tiền tố dài khác nhau, chỉ xét dấu ở vị trí tuyệt đối 0. Gọi
$$r_v=\sum_t E_P[s_t z_t\,\mathbf1\{L_t=0\}h_{t,v}].$$
Đây là xác suất dấu v trong một lượt thật theo Q, vì các thời điểm can thiệp loại trừ nhau. Khi sinh K lượt độc lập, số loại dấu kỳ vọng chính xác là $\sum_v[1-(1-r_v)^K]$. Không được cộng các $F_K(z_t)$ qua các bước rồi gọi đó là độ phủ cuối. Hàm mục tiêu ở mục 3 chỉ là đại lượng thay thế cục bộ.

**Cầu nối có điều kiện.** Giả sử mỗi nhóm đúng có tối đa d loại dấu đầu khác nhau và xác suất một lượt vừa đánh dấu vừa sai là $\epsilon$. Gọi M là số loại dấu khác nhau, W là số lượt đánh dấu sai, C là số nhóm đúng thu được. Theo từng mẫu $M\le W+dC$, nên
$$E[C]\ge [\sum_v(1-(1-r_v)^K)-K\epsilon]_+/d.$$
Nếu một nhóm có rất nhiều alias hoặc mọi dấu đều sai thì cận này có thể bằng 0. d và $\epsilon$ phải được kiểm tra bằng nhãn hậu nghiệm, không có trong thuật toán chọn vị trí. Chưa có cận cho chênh lệch giữa hai decoder nếu không kiểm soát cả đối chứng. Phản ví dụ đơn giản là mọi token khác nhau đều bắt đầu cùng một alias hoặc tiếp diễn đều sai.

## 5. Giao thức bác bỏ

Với h hit trong một câu, nhóm g có $n_g$ hit, kỳ vọng số nhóm trong m hit rút không hoàn lại là $U(m)=\sum_g[1-\binom{h-n_g}m/\binom hm]$ khi m>0 và bằng 0 khi m=0. Chọn m là số hit nhỏ hơn trong **từng cặp**. [Phân tích phản ví dụ](findings/F3_bounds.md) giải thích vì sao xác suất va chạm chỉ đủ ở m=2. Không thay equal-hit bằng entropy, dấu, Gini hay U từ một đối chứng khác.

- Khi ngân sách bằng 0, so từng ID token, thứ tự, text và nhãn nhóm với Det. Khi không phát sinh đổi cặp trong một lượt, yêu cầu quỹ đạo trùng Det với RNG ghép cặp.
- So H70 với Hflat cùng cap và ngân sách để kiểm tra chọn theo trạng thái. So với Hcurrent để kiểm tra vai trò của lịch sử. Hflat không tối ưu J. H35 và H90 thay đổi mức can thiệp, H90 đồng thời tăng cap. Hwait không cho đổi ở bước đầu.
- Báo cả tín hiệu trước và sau bỏ từng câu, số lần thực sự đổi cặp và sai số tối ưu. Nếu cơ chế chỉ tăng lượt đúng hoặc chỉ giúp một câu, không kết luận giảm collapse bền vững. Nếu cần xác nhận cơ chế, dùng fork ở cùng lịch sử và continuation Det theo khóa nghiên cứu.
- [Kiểm tra số đã chạy trên Colab](checks.json) gồm lưới 2.001 điểm cho 240 bài toán, liệt kê các dấu với K=8, 3.276 bảng xác suất 2×2, 10.000 lịch ngân sách và ví dụ cây đường sinh ba bước. Sai số quan sát chỉ là kiểm tra triển khai trên các trường hợp đó.

## 6. Vì sao có thể đánh giá lại trên chín nhánh

Cố định prompt, tám luồng rút token theo chỉ số lượt và bước, cùng luồng uniform dùng cho hành động. Đặt τ là bước đầu tiên mà uniform nhỏ hơn xác suất đổi cặp hợp lệ, hoặc −1 nếu không đổi. Chỉ cho phép đổi một lần trong t=0,…,7. Trước τ, quy nạp theo bước cho thấy mask, các token đã ghi, hai dự báo liên tiếp và cặp vị trí của chính sách trùng Det. Suy ra có thể tính τ từ duy nhất các đại lượng trước hành động trên nhánh Det cùng trạng thái ngân sách do chính sách tự cập nhật. Tại τ, nhánh ép đổi đúng bước đó cho cùng cặp vị trí và cùng token. Sau τ, hai bên cùng theo Det với cùng nhiễu. Quy nạp lần nữa cho thấy kết quả cuối trùng nhau. Phải chọn riêng nhánh cho từng lượt j và lấy đúng hàng j ở nhánh đó. Trường hợp −1 chọn hàng của Det.

Lập luận cần các lượt độc lập về trạng thái, nhiễu ghép theo chỉ số, cùng phép tính logits và cùng cách phá hòa. Số học BF16 có thể phụ thuộc kích thước batch. [Mã tạo nhánh](../leftloop/bank.py) kiểm tra cả bước đổi, ID token, thứ tự, văn bản và nhóm trên 16 cấu hình trực tiếp, 30 câu × 8 lượt mỗi cấu hình. [Mã chọn nhánh](../leftloop/replay.py) tách hàm quyết định khỏi đầu ra. Kiểm tra không bao phủ mọi tình huống có thể phát sinh. Cách này không áp dụng nguyên trạng cho việc đổi nhiều lần, dùng thông tin giữa lượt hoặc thay luật token. Chi phí tạo nhánh thuộc thực nghiệm phát triển. Khi triển khai chỉ sinh một đường với 32 NFE.
