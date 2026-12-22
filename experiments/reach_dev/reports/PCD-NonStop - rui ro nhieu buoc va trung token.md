# PCD-NonStop · Rủi ro hoàn chỉnh đáp án và trùng token

**Kế hoạch trước thí nghiệm.** Cả sáu cấu hình đã được đánh giá trên L4 ở seed 101. Xem [báo cáo kết quả và đối chứng A30](<HeadStrat va sau bien the PCD-NonStop.md>). Các số dùng để thiết kế dưới đây thuộc [pilot trước, mục 6](<PCD 4 nhóm trên LLaDA seed 101.md#6-kết-quả-vòng-hai>).

NonStop đổi lịch 26/240 lượt, 21 lần ghi L trước R. Hai hit bị mất đều là tên bị cắt ngắn dù xác suất STOP ở R bằng 0 khi ra quyết định. Hai nhóm đúng hiếm bị thay bằng nhóm đã có. ΔRecall với partner là +0,389 điểm phần trăm nhưng ΔEH là −0,0619 nhóm/câu. Vì thế cần tách **khả năng giữ được phần còn lại của đáp án** và **khả năng tránh token phổ biến**.

Giữ [khóa nghiên cứu, mục 3](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md#L60) và [luật PCD](../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md). Tại mỗi bước chỉ dùng phân phối hiện tại, lịch sử cùng lượt và các vị trí đã ghi. K = 8 là hằng số của giao thức. Không đọc token tiềm năng vừa rút, lượt khác, nhãn hoặc STOP tương lai. Phân tầng token đầu trong [headstrat](../headstrat/PREREG.md) liên kết các lượt qua hoán vị chung. Đó là một thí nghiệm riêng, cần báo rõ khác biệt với giả định độc lập.

## 1. Xác suất chờ thành công và khoảng thời gian chịu rủi ro

Sau khi thay 01 bằng 00, L và R vẫn mở. Đặt $p=P(L)$ sau sàn, $\rho_i=P(R\mid 1_L=i)$ trước delay, $M$ là số MASK trước hành động. Với lịch ghi hai vị trí, còn $J=M/2-1$ bước. Chỉ thử khi $M\ge6$. Đóng băng bốn xác suất nhóm trong lúc chưa ghi L hay R. Đặt

$$
a=p(1-\rho_1),\qquad b=(1-p)(1-\rho_0),\qquad r=p\rho_1+(1-p)\rho_0.
$$

Gọi $E$ là biến cố L được ghi sớm hơn R. Xác suất ghi L riêng ở bước $i$ sau $i-1$ lần 00 là $ab^{i-1}$. Bước cuối bắt buộc ghi cả hai nếu cùng mở. Do đó

$$
g=P(E)=\sum_{i=1}^{J-1}ab^{i-1}.
$$

Sau khi L đi trước, xấp xỉ xác suất ghi R mỗi bước bằng $r$, và ép ghi ở bước $J$. Với $T_R$ là thời điểm ghi R tính từ sau 00,

$$
f_h=P(E,T_R=h)=\sum_{i=1}^{h-1} ab^{i-1}(1-r)^{h-i-1}
\begin{cases}r& h<J,\\1& h=J.\end{cases}
$$

Tổng $f_h$ bằng $g$ vì sau mỗi $i$, xác suất ghi R trước hoặc tại hạn cuối bằng 1. [Mã](../../../src/pcd_completion.py) dùng truy hồi hai trạng thái, thời gian $O(J)$ và bộ nhớ phụ $O(1)$ cho phần này. Đây là kết quả chính xác trong mô hình đóng băng. Khi logits đổi hoặc L đã ghi, $r$ thực có thể khác.

## 2. Rủi ro mất nội dung trong nhiều bước

Xét $j$ thuộc R và vị trí liền sau R còn MASK trước biên STOP đã biết. Bỏ qua vị trí thứ hai nếu đã ghi, ngoài canvas hoặc qua biên. Gọi $u_j$ là xác suất hiện tại không STOP. Lấy trung bình TV giữa các phân phối token hậu nucleus liên tiếp trên cửa sổ cùng cặp L,R, tối đa tám trạng thái,

$$
v_j=\frac{1}{n-1}\sum_{s=2}^n \mathrm{TV}(q_{j,s},q_{j,s-1}),\quad
\mathrm{TV}(q,q')=1-\sum_x\min(q_x,q'_x).
$$

Khi chỉ có một trạng thái, đặt $v_j=0$ và ghi riêng số trường hợp thiếu lịch sử. Đây là quy ước lạc quan. TV có thể cao do thay đổi giữa hai token nội dung mà không tăng STOP.

**Điều kiện của cận.** Giả sử trên từng đường tương lai, mỗi bước trước khi ghi có TV không vượt $v_j$. Ghép chỉ báo non-STOP hiện tại và tương lai bằng cùng một số đều cho mỗi vị trí, độc lập với lịch trong mô hình đóng băng. Theo bất đẳng thức tam giác, xác suất một vị trí đang có thể sinh nội dung bị chuyển sang STOP trong tối đa $h$ bước không quá $\min(u_j,hv_j)$. Thật vậy, mọi lần mất nội dung đều đòi hỏi số đều thuộc đoạn từ $\max(0,u_j-hv_j)$ tới $u_j$. Dùng cận hợp, điều kiện theo R hiện tại không STOP và lấy trung bình theo $T_R$ trên $E$ cho

$$
B=\frac{1}{g}\sum_{h=2}^J f_h
\min\left(1,\frac{\sum_j\min(u_j,hv_j)}{u_R}\right).
$$

Nếu $g=0$ hoặc $u_R=0$, điểm delay bằng 0. $B$ chỉ xét đến thời điểm ghi R, kể cả đe dọa ở vị trí kế tiếp trong khoảng đó. Không bao phủ mọi token của tên hay các thay đổi về sau. Trung bình lịch sử chưa được chứng minh là cận TV tương lai. **Trong thực nghiệm B là chỉ báo rủi ro**, không phải bảo đảm giữ hit.

## 3. Nguy cơ trùng khi các lượt độc lập

Với phân phối chuẩn hóa $q$ của một token, lấy $K$ mẫu giả định độc lập cùng luật. Xác suất token ở lượt đầu chưa xuất hiện ở $K-1$ lượt còn lại là

$$
N_K(q)=\sum_x q_x(1-q_x)^{K-1}.
$$

Đây cũng là gia số kỳ vọng số token khác nhau từ $K-1$ lên $K$, suy ra bằng cách trừ hai tổng $\sum_x[1-(1-q_x)^K]$. Tính $N_L$ trên token LEX tại L và $C_R=1-N_K(q_R)$ trên token không STOP ở R. Nếu miền tương ứng rỗng thì cho tín hiệu đó bằng 0. Giả thuyết là chờ có ích hơn khi L có nhiều lựa chọn chưa trùng, còn R dễ lặp. Các phân phối này đều thuộc **một lượt**. Những lượt thật có thể ở trạng thái khác. Trùng token khác với trùng nhóm đáp án chuẩn.

## 4. Một luật chọn vị trí và sáu cấu hình

Gọi $w_{NS}=\tfrac12\ell_L u_R g$. Cho $w_0=w_{NS}F$, $\theta_0=4G w_0$. Trong mỗi cấu hình, chỉ có một luật trên mọi lượt.

| Vòng | Tên | F | G | Mục đích |
|---|---|---|---:|---|
| 1 | safe | $1-B$ | 1 | Hiệu ứng kiểm soát mất nội dung |
| 1 | collision | $N_L C_R$ | 1 | Hiệu ứng tránh trùng |
| 1 | joint | $N_L C_R(1-B)$ | 1 | Tích ba điểm theo giả định phân tách |
| 2 | bound | $[N_L+C_R-1-B]_+$ | 1 | Cận hợp bảo thủ trong mô hình giả định |
| 2 | boost | như joint | 7 | Tăng cường độ theo $K-1$ để thử giới hạn của việc chỉ giảm delay |
| 2 | frontier | như joint | 1 | Đổi thêm sàn ghi L theo độ mới |

Với ba biến cố có xác suất $N_L,C_R,\ge1-B$ trên cùng không gian giả định, cận dưới cho xác suất giao là $[N_L+C_R-1-B]_+$ bằng cận hợp trên phần bù. Phép nhân trong joint cần giả định độc lập để diễn giải là xác suất giao. Cả hai chỉ là điểm ưu tiên trong sampler thật.

Frontier đặt $\eta'=\sigma(\operatorname{logit}\eta+(2N_L-1)\log 2)$ nếu $\eta>0$ và giữ 0 nếu sàn đang tắt. Odds sàn thay đổi tối đa hai lần theo mỗi chiều. Tính lại $p=\max(p_0,\eta'\ell_L)$ trước khi tính $g$ và $B$. Đây là ablation thay đổi cả sàn, kể cả lúc không có R. Hệ số hai và gain bảy là lựa chọn thăm dò, chưa có kết luận tối ưu.

**Phép chiếu KL.** Với lịch sử cố định, $z=P_Q(R\mid L\notin S)$ tối thiểu hóa

$$
\operatorname{kl}(z\|\rho_0)+\theta_0 z,\qquad
0\le z\le\rho_0,\quad (z-\rho_0)(D_{01}-D_{00})\le0.
$$

Đạo hàm là $\operatorname{logit}z-\operatorname{logit}\rho_0+\theta_0$ và đạo hàm hai dương trên $(0,1)$. Nếu dịch chuyển hợp lệ, nghiệm duy nhất là $z=\sigma(\operatorname{logit}\rho_0-\theta_0)$. Nếu tăng rủi ro, dấu mơ hồ theo dung sai của PCD hoặc nhóm không khả thi thì giữ $\rho_0$. Chuyển $d_0=(1-p)(\rho_0-z)$ từ 01 sang 00. Nhánh $d_1$ giữ luật partner. Tại cùng lịch sử, cùng sàn và cùng đồng xu, safe, collision, joint, bound chỉ có thể bỏ bớt lần chuyển của NonStop. Sau phân kỳ, giới hạn này không áp dụng cho toàn quỹ đạo. Boost và frontier kiểm tra khả năng mở rộng miền can thiệp.

## 5. Kế hoạch chạy thủ công

- [Sampler](../../../src/pcd_sampler.py) · [Kiểm thử CPU](../../../tests/test_pcd_completion.py) · [Runner Modal](../../../scripts/modal_pcd_dev.py) · [Điều phối](../../../scripts/pcd_completion.sh) · [Bộ chấm](../../../scripts/audit_pcd_completion.py).
- LLaDA-8B-Instruct BF16, L4, 64 vị trí, 32 NFE, nhiệt độ 0,6, top-p 0,95. DEV 30 câu. Không mở val hoặc test cho PCD. Khi chạy, boost được chuyển sang tài khoản chạy safe/bound để tránh tài khoản gần hết hạn mức. Tệp tải về nằm ở `results/modal_pcd_v3/<seed>/<arm>`. Bản chạy bổ sung trên A30 và NonStop cùng máy nằm riêng ở `results/a30_pcd/101`.
- Script không đối số chỉ in kế hoạch. Từng bước `run`, `fetch`, `audit` cần lệnh riêng. Khi gọi `run`, preflight CPU kiểm thử trước khi xin GPU. Chấm điểm bằng Modal CPU sau khi tải đủ. Không có lịch nền.
- Seed 101 phải đồng thời có ΔRecall@8 so với Det dương, cận dưới 95% ΔAccuracy so với Det ≥ −0,03, ΔEH với EGI dương và ΔRecall@8 với TLC10 dương. Bootstrap 5.000 lần, seed thống kê 42, ghép theo câu. Chỉ bản đạt đủ mới được mở 202 và 404. Báo cáo gộp lấy trung bình seed trong từng câu trước khi bootstrap. Seed 404 đã xem trước, chỉ dùng thăm dò. Seed 303 dành cho fork.
- So với partner, Wait, NonStop ghép trên L4 ở seed 101. Baseline lưu sẵn trên A100 dùng để sàng lọc, cần đối chứng cùng backend để xác nhận. Báo cả số lượt cứu/mất hit, số hit mất kèm STOP sớm hơn, nhóm thêm/mất, chi phí KL, NFE, thời gian và VRAM. Theo dõi tỷ lệ bị chặn, số lịch sử lạnh và mức giảm $w_0$ để phân biệt bản quá yếu với bản chọn sai thời điểm.
- Phân tích từng vòng trước khi quyết định chạy tiếp. Nếu nhiều bản có cùng đầu ra, chỉ cần mở rộng một bản theo tiêu chí đã nêu. Không trộn đầu ra theo lượt hoặc theo câu. Không dùng kết quả DEV này để tuyên bố ưu thế thống kê trên tập độc lập.
