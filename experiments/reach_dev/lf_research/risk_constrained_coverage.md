# Risk-constrained Expected Distinct Coverage trên LLaDA

## Câu hỏi

[GuardFloor](correctness_aware_coverage.md) đạt A3 trên ba seed đầu nhưng trượt trên sáu seed. So với Det, phương pháp cứu 65 hit và mất 70 hit trong 1.440 lượt. Mức thay đổi trung bình nhỏ che khuất những câu giảm mạnh. Vòng này kiểm tra giả thuyết rằng giới hạn tổng rủi ro của một lần đổi vị trí có thể làm giảm số hit mất mà vẫn giữ độ phủ nhóm đúng.

Đây là thử nghiệm DEV đã dùng lặp lại cùng 30 câu. Mỗi câu và seed có 8 lượt độc lập trên LLaDA-8B-Instruct BF16, 32 bước, 64 vị trí, nhiệt độ 0,6, top-p 0,95. Vẫn dùng token sampler gốc. Khi vị trí 0 còn che, nằm ngoài hai vị trí sắp mở và các token đã mở đều là token kết thúc, luật có thể thay vị trí ưu tiên thứ hai bằng vị trí 0 tối đa một lần. Mỗi lượt dùng cùng một chính sách, không truy cập nhãn, tương lai hoặc các lượt khác. Các bản được đánh giá với nhiễu ghép cặp để giảm nhiễu so sánh.

## 1. Từ mất hit đến ràng buộc có thể kiểm tra

Trên cùng câu và cùng chuỗi nhiễu lấy mẫu token, ký hiệu $Y_0\in\{0,1\}$ là chỉ báo đúng khi giữ Det và $Y_t$ là chỉ báo đúng khi thay vị trí ở bước hợp lệ $t\ge1$. Hai đại lượng cần tách là

$$
L_t=Y_0(1-Y_t),\qquad G_t=(1-Y_0)Y_t,\qquad Y_t-Y_0=G_t-L_t .
$$

Đây là xác suất mất và cứu hit dưới phép ghép cụ thể của thí nghiệm. Hai đại lượng riêng phụ thuộc cách ghép. Kỳ vọng hiệu $G_t-L_t$ chỉ phụ thuộc các phân phối biên. Đặt $\mathcal F_t$ là thông tin trên quỹ đạo Det trước khi rút token ở bước $t$, $r_t=\mathbb E[L_t\mid\mathcal F_t]$, $g_t=\mathbb E[G_t\mid\mathcal F_t]$. Trên quỹ đạo đó, $x_t$ là xác suất biên phân cho việc dừng đúng tại $t$. Luật sinh dùng nhiễu quyết định dừng độc lập với nhiễu token. Các $x_t$ đo được theo $\mathcal F_t$, không phụ thuộc token chưa rút.

Với $C_t=\sum_{s<t}x_s$ và $0\le x_t\le B-C_t$, $B<1$, xác suất dừng có điều kiện là $x_t/(1-C_t)$. Nhân các xác suất sống sót cho xác suất dừng đúng bằng $x_t$ trên từng đường Det. Nếu không dừng thì kết quả trùng Det. Lấy kỳ vọng lần lượt theo nhiễu dừng và nhiễu token cho

$$
\Delta\mathrm{Acc}=\mathbb E\sum_t x_t(g_t-r_t)
\ge -\mathbb E\sum_t x_t r_t .
$$

**Hệ quả.** Nếu $c_t\ge0$ là chi phí quan sát được và $\sum_t x_t c_t\le \tau$ trên mọi đường, ta có

$$
\Delta\mathrm{Acc}\ge-\tau-\mathbb E\sum_t x_t(r_t-c_t)_+ .
$$

Nếu $r_t\le c_t+\epsilon$ đồng đều thì vế phải ít nhất $-\tau-B\epsilon$. Không giả định chi phí token là xác suất đúng đã hiệu chuẩn. Ở đây chưa có cận $\epsilon$ hữu dụng. Bảo đảm vô điều kiện của thuật toán là giới hạn chi phí đại diện, không phải A3. Ngay cả một cận tốt cho kỳ vọng cũng không nhất thiết đảm bảo cận dưới bootstrap trên 30 câu.

## 2. Điểm rủi ro và tối ưu trực tuyến

Gọi $p_t$ là các xác suất của tối đa 32 token lexical sau nucleus tại vị trí 0, căn theo ID. Bỏ phần khối lượng chưa quan sát. Đặt $b_t=\max_v p_t(v)$, $a=b_0$ và $h_t=\max_v \bar p_{<t}(v)$. Trong mỗi luật chỉ dùng một chi phí cố định.

| Vòng | Chi phí $c_t$ | Giả thuyết |
|---|---|---|
| 42 | $1-\sum_v p_t(v)^2$ | Dự báo phân tán dễ làm mất hit |
| 43 | $1-b_t$ | Token đứng đầu có độ chắc thấp |
| 44 | $(1-a)(1-b_t)$ | Cả dự báo đầu và hiện tại đều thiếu chắc chắn |
| 45 | $h_t(1-b_t)$ | Lịch sử tập trung nhưng hiện tại thiếu chắc chắn |
| 46 | $1-a$ | Đối chứng rủi ro chỉ theo dự báo đầu |
| 47 | $1-\langle p_0,p_t\rangle$ | Hai dự báo ít trùng token |

Ở vòng 42 và 47, tích vô hướng là xác suất hai lần rút độc lập trùng một ID được theo dõi. Chi phí cũng tính phần bị bỏ sót là rủi ro. Các tích ở 44–45 là giả thuyết về đặc trưng. Không suy ra xác suất chung của hai biến cố đúng sai từ tích này.

### Sổ chi phí

Cộng $1-(1-M_t)^8$ ở mỗi bước hợp lệ, trong đó $M_t$ là tổng giao theo ID, lấy min của xác suất hiện tại và ngay trước đó trên các ID lexical hạng 2 đến 32 hiện tại. Chỉ cân nhắc dừng khi số tích lũy vượt một trong ba mức 6, 12, 20. Đây là mức bằng chứng, không phải số bước. Các trọng số lịch $w_j>0$ được chuẩn hóa về tổng 1. Khóa ngân sách hành động $L=B\min(1,M_{t_1}/0.1)$ khi vượt mức đầu.

Gọi $S_{j-1}$ là chi phí đã cấp trước cơ hội $j$. Đặt $\rho\in\{0,0.5,1\}$ và

$$
T_j=\tau\left(1-\rho\sum_{k>j}w_k\right),\qquad
U_j=\min\left(L-C_t,\frac{(T_j-S_{j-1})_+}{c_t}\right).
$$

Khi $c_t=0$ bỏ giới hạn thứ hai. $\rho=0$ cho phép sử dụng toàn bộ hạn mức ngay từ cơ hội đầu. $\rho=1$ cấp dần theo lịch, chuyển phần chưa dùng cho cơ hội tiếp theo. Chọn $0\le x_t\le U_j$, ghi $S_j=S_{j-1}+c_tx_t$. Vì $T_j$ không giảm, quy nạp cho $S_j\le T_j\le\tau$ và $\sum x_t\le L$. Nếu các cơ hội sau biến mất thì phần còn lại không bị ép sử dụng. Chi phí được cộng theo xác suất biên, không cộng các xác suất dừng có điều kiện.

### Bài toán độ phủ

Với $m$ lượt i.i.d. và khối lượng dự báo $q_v$ của từng nhóm, xác suất thấy nhóm $v$ ít nhất một lần là $1-(1-q_v)^m$. Dùng $F_m(q)=\sum_v [1-(1-q_v)^m]/m$. Thuật toán dùng ID đầu làm đại diện cho nhóm. $q_t(v)$ dùng $p_t(v)$ nhân căn bậc hai của min giữa xác suất hiện tại và trung bình lịch sử, hoặc min với bước trước. Đặt $A$ là dự báo chờ, $d=q_t-A$, $Q(x)=\sum_{s<t}x_s q_s+(1-C_t)A+xd$. Tâm khả thi và cường độ cập nhật là

$$
u=\frac{w_j}{\sum_{k\ge j}w_k},\qquad x_0=\min((L-C_t)u,U_j),\qquad
\alpha=64x_0(1-u).
$$

Với $\alpha>0$, tối ưu cục bộ $F_m(Q(x))-\beta D_t x-(x-x_0)^2/(2\alpha)$ trên đoạn khả thi. $D_t$ là TV giữa hai dự báo sau nucleus liên tiếp. Hessian của $F_m$ là ma trận chéo với phần tử $-(m-1)(1-q_v)^{m-2}$. Đạo hàm bậc hai của mục tiêu theo $x$ nằm giữa $-(m-1)\|d\|_2^2-1/\alpha$ và $-1/\alpha$. Do đó có duy nhất một cực đại. Với $g=\langle d,(1-Q(x_0))^{m-1}\rangle-\beta D_t$, cực đại của cận dưới bậc hai tiếp xúc là

$$
x=\Pi_I\left(x_0+\frac{\alpha g}{1+\alpha(m-1)\|d\|_2^2}\right).
$$

Tâm $x_0$ thuộc $I$, do đó cập nhật này không làm giảm mục tiêu cục bộ so với tâm. Nếu $\alpha=0$ giữ $x_0$. Nhánh joint dùng $I=[0,U_j]$. Nhánh guard giao thêm điều kiện $(x-x_0)\mathbf 1^\top d\ge0$. Cả hai dùng dự báo chờ trung bình lịch sử. Nhánh cond dùng dự báo chờ ban đầu, tối ưu phân phối đã chuẩn hóa $Q(x)/\sum Q(x)$ với phép đổi biến đơn điệu và chia đôi 35 lần như [chứng minh trước](correctness_aware_coverage.md). Đoạn khả thi mới được chuyển qua cùng phép đổi biến. Mỗi cấu hình là một luật duy nhất.

Việc tối ưu cục bộ không bảo đảm tối ưu toàn bộ lịch. Độ phủ của ID dự báo không đồng nhất với equal-hit thực tế. Khi chấm, với $H$ hit, mỗi nhóm có $n_g$ hit, đặt $k=\min(H,H_{\rm ref})$ riêng cho từng cặp. Số nhóm đúng kỳ vọng khi rút không hoàn lại là $\sum_g [1-\binom{H-n_g}{k}/\binom{H}{k}]$, bằng 0 khi $k=0$. Trừ giá trị của đối chứng sau khi cân bằng $k$ để được ΔEH.
