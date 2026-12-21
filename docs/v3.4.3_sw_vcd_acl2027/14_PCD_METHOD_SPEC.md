# Precedence-Constrained Decoding

**Bảo vệ cơ hội phân nhánh và khả năng hoàn thiện đáp án trong mô hình ngôn ngữ khuếch tán**

Đặc tả toán học PCD · Bản đề xuất 0.1 · 21/12/2026

**Câu hỏi.** Cùng checkpoint, cùng luật lấy token và cùng ngân sách, decoder có thể tiếp cận thêm nhóm đáp án đúng ở cùng số lượt đúng bằng cách thay đổi thời điểm ghi những vị trí phụ thuộc nhau hay không?

**Ý tưởng.** Một lượt sinh có thể mất một phương án theo hai cách. Token mở đầu của phương án ấy có thể ít được chọn. Ngay cả khi được chọn, nó có thể đến quá muộn để ảnh hưởng đến phần còn lại. PCD can thiệp vào hai xác suất riêng. Đầu tiên, tạo một mức sàn cho cơ hội ghi vị trí trái nhất còn mở. Sau đó, giữ nguyên xác suất ấy và giảm khả năng ghi đồng thời vị trí bên phải nếu lịch sử gợi ý rằng hai lựa chọn bên trái sẽ dẫn tới hai dự đoán khác nhau bên phải.

**Đóng góp cần kiểm tra.** Trên mỗi quỹ đạo, sử dụng những lần dự đoán đã có để ước lượng độ nhạy của phân phối ở vị trí kế tiếp với danh tính token bên trái. Một phép can thiệp có đối chứng giữ cố định cơ hội ghi bên trái giúp tách hai nguồn thay đổi ở cùng trạng thái. Phép can thiệp này cũng phải trả giá bằng một vị trí đồng hành khác vì số token ghi mỗi bước là cố định.

**Phạm vi kết luận**

- **Chứng minh trực tiếp.** Bảo toàn luật token cục bộ, nghiệm KL của hai bước, cận cơ hội, kiểm soát rủi ro một bước so với luật sau sàn, điều kiện tăng nghiêm ngặt xác suất ghi trước, lấy mẫu đúng và các đồng nhất thức đến đầu ra.
- **Chứng minh có điều kiện.** Điểm tính từ lịch sử là cận dưới của một thành phần phương sai phản thực nếu sai số theo hướng nhận diện được khống chế. Giới hạn sai số cần kiểm tra riêng.
- **Câu hỏi thực nghiệm.** Độ nhạy ước lượng có phản ánh độ nhạy thật của mô hình không? Việc trì hoãn có cải thiện chất lượng và độ phủ trên cả hai mô hình không? Chưa có kết quả PCD để trả lời.

**Cách đọc**

**§§1–3** trình bày chẩn đoán, giả thiết và luật tham chiếu. **§§4–7** xác định đại lượng đích, cách ước lượng, chứng minh và phản ví dụ. **§§8–11** mô tả thuật toán, hai miền tối ưu và cách lấy mẫu. **§§12–15** nối can thiệp với đầu ra và quy định cách bác bỏ. **§16** tổng hợp tình huống biên và nguồn đối chiếu.

**Trạng thái.** Tài liệu thiết kế. Chưa triển khai hay đánh giá PCD. Giữ nguyên [khóa nghiên cứu Phase II](04_PHASE_II_RESEARCH_LOCK.md), đối chứng chính thức và tập kiểm thử niêm phong. Mọi con số về mô hình dưới đây thuộc các thí nghiệm chẩn đoán trước phương pháp. Ví dụ số tự tạo được đánh dấu riêng.

**Hai xác suất của PCD.** Gọi $S$ là tập vị trí sẽ ghi, $L$ là vị trí trái nhất còn mở trước biên dừng và $R=L+1$ còn mở. Tại một bước đủ điều kiện trì hoãn theo §8, hai quyết định là

$$
\begin{aligned}
\Pr(L\in S)&=\max\{p_0,\eta_t\ell_L\},\\
\operatorname{logit}\Pr(R\in S\mid L\in S)&=\operatorname{logit}\rho-\beta w.
\end{aligned}
$$

$p_0,\rho$ là các xác suất tham chiếu. $\ell_L$ là xác suất nội dung tại $L$. $w$ đo bằng chứng về độ nhạy của $R$ đối với hai token cạnh tranh tại $L$. Khi bằng chứng yếu, dòng thứ hai giữ nguyên xác suất tham chiếu.

## 1. Từ ba chẩn đoán đến một câu hỏi có thể bác bỏ

### D1. Khoảng cách độ phủ xuất hiện từ mô hình nền

Trên 20 câu CoverageQA, với 8 lượt mỗi câu và nhiệt độ 0,6, Dream Base tiếp cận tổng cộng 17 nhóm so với 43 của Qwen Base. LLaDA Base đạt 21 so với 44 của Llama Base. Ở nhiệt độ 1,0, hai cặp lần lượt là 23 so với 50 và 27 so với 56. Hai trong bốn so sánh đạt ngưỡng sau hiệu chỉnh Holm. Khác checkpoint giới hạn suy luận về nguyên nhân. Xem [đối chứng nhiệt độ](../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md) và [kiểm toán Phase I](09_STAGE1_PREMETHOD_CLOSURE_REPORT.md).

Bằng chứng gần hơn với câu hỏi nghiên cứu đến từ [đối chiếu cùng trọng số](02_EVIDENCE_MAP.md). Trên Dream, cùng tổng 100 lượt đúng trong 160 lượt, hai luật chọn vị trí đạt 31 và 37 nhóm. Tổng số hit bằng nhau vẫn có thể che khác biệt theo câu. Vì thế cần đánh giá số nhóm sau khi cân bằng hit **trong từng câu** và báo riêng độ chính xác.

### D2. Quyết định dừng có thể cần thiết hoặc quá sớm

Trên Dream InfChat, cấm STOP ở vị trí 0 làm tỷ lệ đầu ra rỗng giảm từ 10% xuống 0. Tỷ lệ sạch 0,831 và SVP 0,107 giữ nguyên ở độ chính xác báo cáo. Trong một đối chiếu riêng, hạn chế EOS rộng làm mức tuân thủ câu ngắn giảm từ 0,948 xuống 0,792. Xem [chẩn đoán STOP](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md) và [bản đồ bằng chứng](02_EVIDENCE_MAP.md).

Do đó, cần đo nội dung nào có thể bị STOP đầu tiên che khuất, giữ khả năng kết thúc hợp lệ và kiểm tra riêng câu ngắn. Giảm số lần ghi EOS tự nó chưa xác nhận lợi ích.

### D3. Confidence chi phối cả lựa chọn token và thứ tự ghi

Ngay sau khi loại bỏ lọc theo danh tính token, thay đổi thứ tự ghi đưa số nhóm từ 27 lên 37 trên Dream và từ 23 lên 29 trên LLaDA. Số hit thay đổi tương ứng $+3$ và $-5$. Kiểm định equal-hit thăm dò có $p$ thô 0,156 và 0,375. Trong một factorial riêng trên LLaDA, độ dịch chuyển tập vị trí 0,899 gồm 0,869 do STOP và 0,030 do nội dung. Xem [đối chiếu thứ tự](02_EVIDENCE_MAP.md) và [factorial trước nucleus](../../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md).

**Suy luận thiết kế.** Đo riêng xác suất ghi nội dung và xác suất giữ mở vị trí lân cận. Do thang confidence khác nhau giữa các kiến trúc, báo cả mức dịch chuyển xác suất thực tế trên từng mô hình. Ba chẩn đoán tạo động cơ cho phép thử. Chúng chưa xác định cặp nào cần trì hoãn.

## 2. Cơ chế đề xuất và giả thiết

### 2.1. Hai tác động cần tách

Các [fork cùng lịch sử trên CoverageQA](../../results/rcd_overnight/dev/STAGE2F_REPORT.md) ở bước đầu, seed 303, có tám tiếp diễn mỗi nhánh cho từng câu đủ điều kiện. Trên LLaDA, can thiệp vào thời điểm ghi nội dung cho chênh lệch equal-hit $+0{,}400$ nhóm, khoảng tin cậy 95% $[0{,}100,0{,}700]$, và chênh lệch accuracy $-2{,}92$ điểm phần trăm trên 30 câu. Chọn vị trí dễ STOP ở xa thay vì gần vùng nội dung cho chênh lệch accuracy $+8{,}15$ điểm, khoảng $[0{,}54,19{,}02]$, và equal-hit $-0{,}065$ nhóm trên 23 câu. Các khoảng tương ứng trên Dream chứa 0.

Các fork này ghép gần đúng rủi ro và giữ chung một vị trí đi kèm. Chúng thay đổi vị trí và ngữ cảnh theo nhiều cách. Không cộng hiệu ứng giữa các fork. Cần một phép thử mới để xem việc giữ mở đúng vị trí kế tiếp có giúp ích hay không.

### 2.2. Ví dụ tư duy

Giả sử đáp án hợp lệ chỉ có hai cặp token $(a,c)$ và $(b,d)$, xác suất biên mỗi lựa chọn bằng $1/2$. Ghi song song bằng tích hai biên tạo bốn cặp đồng xác suất, trong đó một nửa sai. Nếu mô hình sau khi thấy $a$ luôn chọn $c$ và sau $b$ luôn chọn $d$, ghi tuần tự giữ cả hai hướng và loại hai cặp sai. Nếu mô hình tiếp tục dự đoán đều trong cả hai trường hợp, không có lợi ích này.

Tín hiệu $\ell_L e_R$ là tích xác suất nội dung bên trái và STOP bên phải. Nó bằng 0 trong cả hai thế giới trên. Ngược lại, khi hai đáp án đều dài đúng một token và luôn dẫn tới STOP, tích này có thể bằng 1. Vì vậy PCD dùng riêng một đại lượng đo rủi ro biên và một đại lượng đo độ nhạy giữa hai lựa chọn.

### 2.3. Các giả thiết có vai trò khác nhau

- **A1 · Luật sinh.** Ghi bất biến, lấy mẫu độc lập giữa vị trí trong cùng bước, chọn tập trước khi quan sát mẫu. Lịch ghi luôn khả thi. Đây là điều kiện do decoder kiểm soát.
- **A2 · Đối tượng phản thực.** Tại cùng lịch sử, hai nhánh ép hai token khác nhau, dùng cùng luật vị trí và token đồng hành. Mô hình trả về một phân phối xác định cho mỗi trạng thái mới. §4 xác định rõ phạm vi một bước.
- **A3 · Ổn định cục bộ.** Sau khi loại biến đồng hành, biến thiên trong cửa sổ lịch sử xấp xỉ tương phản phản thực với sai số bị chặn theo §5. Giả thiết này có thể sai ngay khi hồi quy khớp hoàn hảo.
- **H1 · Cầu nối tới đáp án.** Chuyển xác suất sang hành động trì hoãn giúp bảo toàn xác suất đúng và phân bổ thêm xác suất cho các nhóm ít gặp. Đây là dự đoán thực nghiệm cần kiểm tra theo §13, không dùng để chứng minh A3.

## 3. Trạng thái, rủi ro STOP và luật tham chiếu

### 3.1. Ký hiệu và thông tin có sẵn

Tại bước $t=0,\ldots,T-1$, $H_t$ gồm prompt, canvas $z_t$ dài $N$, lịch sử quyết định và các phân phối đã tính đến bước hiện tại. $\mathcal M_t$ gồm $M$ vị trí MASK đủ điều kiện, đánh số theo tọa độ canvas từ 0. Lấy một tập $S$ từ $\mathcal S_k=\{S\subseteq\mathcal M_t:|S|=k\}$, $0\le k=k_t\le M$. Ký hiệu $K$ dành cho số lượt sinh độc lập. Các kỳ vọng một bước đều điều kiện trên $H_t$.

Vai trò theo thứ tự MASK, STOP, FMT, LEX như [đặc tả tokenizer](RCD_METHOD_SPEC.md). Loại MASK. Gọi $\mathcal D$ là tập STOP cố định. FMT gồm định dạng và khoảng trắng theo quy ước. LEX là phần dư, có cả dấu câu và mảnh từ. Đặt

$$
B=\min(\{i:z_{t,i}\in\mathcal D\}\cup\{N\}),\qquad
L=\min\{i\in\mathcal M_t:i<B\},\qquad R=L+1.
$$

Nếu tập định nghĩa $L$ rỗng thì bỏ cả hai can thiệp. Chỉ xét trì hoãn khi $R<B$ và $R\in\mathcal M_t$. Không nhảy qua một token đã ghi. Đầu ra cắt tại $B_T$. Dù $B$ chỉ giảm hoặc giữ nguyên, vị trí sau biên vẫn có thể ảnh hưởng qua attention.

Gọi $s_i=\max_v p_i^{\rm rank}(v)$ là confidence trước nucleus. $p_i$ là luật lấy token sau nucleus. Đặt $e_i=p_i(\mathcal D)$ và $\ell_i=p_i(\mathrm{LEX})$. Cả hai xác suất và mọi hồi quy sau đây dùng luật thực sau nucleus. Mỗi vị trí có ít nhất một token khả dụng.

### 3.2. Mệnh đề 1 · STOP mới đầu tiên

Với $j<B$, đặt $d_j=1$ cho LEX đã ghi, $0$ cho FMT đã ghi và $\ell_j$ cho MASK. Đặt $D_0=\max(1,\sum_{j<B}d_j)$, $c_i=1-e_i$ và

$$
b_i=\frac{\mathbf1\{i<B\}e_i}{D_0}\sum_{i<j<B}d_j,\qquad
D(S)=\sum_{i\in S} b_i\prod_{h\in S,\,h<i}c_h,\qquad
\bar D(S)=\sum_{i\in S}b_i.
$$

$D(S)$ bằng kỳ vọng phần khối lượng LEX hiện tại bị che bởi STOP mới đầu tiên. Với $k\ge1$, $0\le D(S)\le1$ và $D(S)\le\bar D(S)\le kD(S)$.

*Chứng minh.* Gọi $N_j$ là số STOP mới ở các vị trí nhỏ hơn $j$. Xác suất STOP mới đầu tiên tại $i$ bằng $e_i\prod_{h\in S,h<i}c_h$ theo A1. Tổng theo $j$ cho $D=\sum_{j<B}d_j\Pr(N_j\ge1)/D_0$. Thay xác suất bằng $\mathbb E N_j$ cho $\bar D$. Áp dụng $\mathbf1\{N_j\ge1\}\le N_j\le k\mathbf1\{N_j\ge1\}$. Với $k=0$ cả hai bằng 0. $\square$

Khối lượng MASK là dự báo tĩnh. Đại lượng này không đếm những token đúng mà mô hình sẽ thực sự sinh. Phần LEX đã ghi là quan sát trực tiếp.

### 3.3. Luật chọn tập và mức sàn khám phá

Chọn tham chiếu conditional Poisson có phạt rủi ro cộng, với $\tau>0,\lambda\ge0$ hữu hạn,

$$
\omega_i=\exp(s_i/\tau-\lambda b_i),\qquad
P_0(S)=\frac{\prod_{i\in S}\omega_i}{\sum_{U\in\mathcal S_k}\prod_{i\in U}\omega_i}.
$$

Đây là luật trên tập không thứ tự, có xác suất dương cho mọi tập hợp lệ. Đạo hàm trực tiếp cho $\partial_\lambda\mathbb E_{P_0}\bar D=-\operatorname{Var}_{P_0}(\bar D)$. Chỉ $\bar D$ xuất hiện trong prior. Bước trì hoãn sẽ dùng $D$ chính xác vì hai đại lượng có thể xếp hạng trái nhau.

Gọi $A=\{L\in S\}$, $p_0=P_0(A)$, $f=\eta_t\ell_L$, $0\le\eta_t<1$. Khi $k>0$ và có $L$, giải

$$
P=\arg\min_{U:U(A)\ge f}\mathrm{KL}(U\|P_0).
$$

**Định lý 1 · Mức sàn tối thiểu theo KL.** Với $0<p_0<1$, nghiệm duy nhất có $p=P(A)=\max(p_0,f)$ và giữ $P_0(\cdot\mid A)$ cùng $P_0(\cdot\mid A^c)$. Khi đó

$$
\mathrm{KL}(P\|P_0)=\mathrm{kl}(p\|p_0),\qquad
\mathrm{TV}(P,P_0)=p-p_0,
$$

trong đó $\mathrm{kl}(x\|y)=x\log(x/y)+(1-x)\log((1-x)/(1-y))$. Dùng log tự nhiên và giới hạn tại biên.

*Chứng minh.* Với $u=U(A)$, khai triển KL theo phân hoạch $\{A,A^c\}$ cho tổng của $\mathrm{kl}(u\|p_0)$ và hai KL có điều kiện trọng số $u,1-u$. Hai số hạng sau nhỏ nhất bằng 0 khi giữ nguyên luật trong nhóm có trọng số dương. Đạo hàm của số hạng đầu là $\operatorname{logit}(u)-\operatorname{logit}(p_0)$, tăng nghiêm ngặt. Chiếu lên $[f,1]$ cho nghiệm đã nêu. Hai nhóm rời nhau nên TV bằng độ lớn khối lượng chuyển. $\square$

Nếu $k=M>0$, $p_0=1$ và $P=P_0$. Nếu không có $L$ hoặc $k=0$, bỏ ràng buộc và dùng $P=P_0$. Trong mọi trường hợp $P$ giữ hỗ trợ của $P_0$. Nếu $0<k<M$ và $M>1$ thì có ít nhất hai tập có xác suất dương.

**Chi phí của mức sàn.** Với $D_1=\mathbb E_{P_0}[D\mid A]$, $D_0'=\mathbb E_{P_0}[D\mid A^c]$, thay đổi rủi ro bằng $(p-p_0)(D_1-D_0')$. Dấu có thể dương. Phải báo cả bước này khi so với $P_0$. Do luật có điều kiện trong $A$ được bảo toàn, nâng sàn cũng có thể tăng xác suất ghi chung $L,R$ trước khi áp dụng bước kế tiếp.

## 4. Đại lượng đích của quyết định trì hoãn

### 4.1. Giữ cố định điều gì trong hai nhánh?

Xét một trạng thái có thể chọn cả hai loại hành động $C=\{L,R\in S\}$ và $F=\{L\in S,R\notin S\}$. Khi lấy mẫu từ $P(\cdot\mid F)$, viết $S=\{L\}\cup J$. Gọi $U=(J,Y_J)$ gồm tập đồng hành và token của chúng. Luật $\nu_H$ của $U$ độc lập với token mới tại $L$ theo A1. Với $k=2$, $J$ chứa đúng một vị trí.

Ở mỗi nhánh, giữ nguyên $U$, điền $x$ tại $L$ và để $R$ còn MASK. Ký hiệu $q_x^U$ là phân phối tại $R$ ở forward kế tiếp theo đúng luật lấy mẫu, trên cùng từ vựng và cùng trục ID. Đặt

$$
q_x=\mathbb E_{U\sim\nu_H}q_x^U,\qquad
\bar q=\sum_x p_L(x)q_x,\qquad
V=\sum_x p_L(x)\|q_x-\bar q\|_2^2.
$$

Đây là phản ứng của mô hình **sau một bước** dưới một luật đồng hành xác định. Phân phối tại bước sau chưa chắc là phân phối token sẽ được ghi ở $R$. Nếu $x$ là STOP, $R$ có thể bị che. Định nghĩa dùng phân phối dự đoán trên canvas đầy đủ trước khi cắt. Hai nhánh chính ở §5 đều chọn LEX, nên với $R=L+1$ chúng vẫn nằm trước biên sau bước này. Các giá trị phản thực chỉ dùng để định nghĩa mục tiêu và thiết kế kiểm chứng, tuyệt đối không được truy vấn trong decoder.

### 4.2. Mệnh đề 2 · Hai đồng nhất thức và một phân rã

Với $G(v)=1-\|v\|_2^2$ và $X,X'$ độc lập cùng luật $p_L$,

$$
\begin{aligned}
V&=G(\bar q)-\mathbb E G(q_X)
  =\tfrac12\mathbb E\|q_X-q_{X'}\|_2^2,\\
\mathbb E\|q_X-p_R\|_2^2&=V+\|\bar q-p_R\|_2^2.
\end{aligned}
$$

*Chứng minh.* Khai triển bình phương cho $V=\mathbb E\|q_X\|^2-\|\bar q\|^2$. Dùng độc lập để thay $\mathbb E\langle q_X,q_{X'}\rangle$ bằng $\|\bar q\|^2$. Trong đẳng thức cuối, tích chéo triệt tiêu vì $\mathbb E(q_X-\bar q)=0$. $\square$

Số hạng thứ hai ở dòng cuối là dịch chuyển chung. Mọi lựa chọn có thể làm $R$ đổi cùng một hướng, khi đó $V=0$. Không giả sử $p_R=\bar q$. Đẳng thức giảm Gini dùng $\bar q$. Gini ở trạng thái hiện tại có thể rất khác, đặc biệt khi hỗ trợ top-$p$ đổi đột ngột.

### 4.3. Mệnh đề 3 · Ý nghĩa dự báo và giới hạn nhận diện

Xét phép thử giả định $X\sim p_L$, $Y\mid X=x\sim q_x$ và mất mát Brier $\|\mathbf e_Y-v\|^2$ với $\mathbf e_Y$ là vector đơn vị. Đối với mọi dự đoán $v$ cố định,

$$
\mathbb E\|\mathbf e_Y-v\|^2
=G(\bar q)+\|v-\bar q\|^2.
$$

*Chứng minh.* $\|\mathbf e_Y\|^2=1$ và $\mathbb E\mathbf e_Y=\bar q$. Khai triển cho đẳng thức trên. Tối ưu trước khi biết $X$ cho $v=\bar q$. Khi đã biết $X=x$, áp dụng cùng lập luận cho $q_x$. Chênh lệch rủi ro tối thiểu là $V$. $\square$

Diễn giải này dùng một token được sinh từ phản ứng của chính mô hình. Không có nhãn đúng trong mất mát này. $V$ có đơn vị phương sai xác suất, không phải mutual information tính bằng nat hay mức tăng accuracy.

**Bất khả nhận diện từ hai biên.** Cùng $p_L=p_R=(1/2,1/2)$, nếu $q_a=q_b=(1/2,1/2)$ thì $V=0$. Nếu $q_a=(1,0)$ và $q_b=(0,1)$ thì $V=1/2$. Hai thế giới còn có chung $\bar q=p_R$. Mọi hàm chỉ nhận hai biên hiện tại phải trả cùng giá trị. Với lịch sử hữu hạn, hai mô hình cũng có thể trùng trên mọi trạng thái đã đi qua và khác trên trạng thái ép token chưa từng thấy. Muốn suy ra tương phản từ lịch sử cần một giả thiết bổ sung.

### 4.4. Định lý 2 · Phần đóng góp của cặp ứng viên

Chọn $a,b$ là hai ID LEX khác nhau có xác suất dương lớn nhất tại $L$ ở bước $t$. Phá hòa bằng ID tăng dần. Viết $p_a=p_L(a)$, $p_b=p_L(b)$, $m=p_a+p_b$ và $\Delta=q_a-q_b$. Khi $m>0$,

$$
V\ \ge\ V_{ab}:=\frac{p_a p_b}{m}\|\Delta\|_2^2,\qquad
0\le V_{ab}\le m/2\le1/2.
$$

*Chứng minh.* Đặt $q_{ab}=(p_a q_a+p_b q_b)/m$. Thêm bớt $q_{ab}$ trong hai số hạng của $V$ tương ứng $a,b$. Tổng tích chéo bằng 0 và tổng hai số hạng bằng $V_{ab}+m\|q_{ab}-\bar q\|^2$. Các số hạng còn lại không âm. Dùng $p_ap_b\le m^2/4$ và $\|q_a-q_b\|^2\le2$ cho cận trên. $\square$

Nếu chỉ có hai lựa chọn, $V_{ab}=V$. Với nhiều lựa chọn, cặp đứng đầu có thể bỏ sót toàn bộ độ nhạy của đuôi. Khi $\Delta=0$, phương pháp chấp nhận bỏ qua trường hợp ấy. Đổi nhãn $a,b$ đổi dấu $\Delta$ và giữ nguyên $V_{ab}$.

## 5. Ước lượng từ lịch sử của một lượt sinh

### 5.1. Thiết kế ma trận quan sát

Dùng tối đa $h$ bước liên tiếp gần nhất đến và gồm $t$ mà cùng tọa độ $L,R$ còn MASK, đủ điều kiện trong cùng khối và nằm trước biên. Không yêu cầu $L$ đã là vị trí trái nhất ở các bước trước. Gọi $n$ là số hàng. Chọn $a,b$ **một lần tại $t$**, tra đúng hai ID ấy ở từng hàng $s$. Xác suất ngoài hỗ trợ top-$p$ bằng 0. Đặt

$$
m_s=p_L^{(s)}(a)+p_L^{(s)}(b),\quad
u_s=\tfrac12[p_L^{(s)}(a)-p_L^{(s)}(b)],\quad
Y_{s,:}=(p_R^{(s)})^\top .
$$

$Y$ có $n$ hàng và $|\mathcal V|$ cột gồm cả STOP. Mỗi hàng tổng bằng 1. $m_s$ là khối lượng cặp ở thời điểm $s$. Khi hai ứng viên đổi hạng, giữ nguyên thứ tự ID đã chọn ở $t$ để $u_s$ phản ánh đúng sự đổi dấu.

Đặt $\xi_s=s-\bar s$, với $\bar s$ là trung bình chỉ số thời gian trong cửa sổ. Gọi $Z=[\mathbf1,m,\xi]$, $\Pi=I-ZZ^\dagger$, $r=\Pi u$ và $\gamma=\|r\|_2$. Dấu $\dagger$ là nghịch đảo Moore–Penrose. $\Pi$ chiếu trực giao lên phần bù của không gian cột $Z$. Khi $m$ hằng, cột thừa tự bị loại.

### 5.2. Giả thiết A3 và ý nghĩa của hệ số

Nếu phản ứng với $a,b$ và nhóm còn lại ổn định, một mô hình hỗn hợp tham chiếu cho hàng $s$ là

$$
p_R^{(s)}\approx q_o+
m_s\left(\frac{q_a+q_b}{2}-q_o\right)
+u_s(q_a-q_b)+\xi_s g.
$$

Công thức xuất phát từ $p_L^{(s)}(a)=m_s/2+u_s$ và $p_L^{(s)}(b)=m_s/2-u_s$. $q_o$ đại diện cho các lựa chọn ngoài cặp, $g$ hấp thụ một xu hướng tuyến tính. Không cần ước lượng riêng $q_o$ hay $g$.

**A3 đầy đủ.** Với $\Delta$ đúng của §4 tại $t$, tồn tại ma trận $C_Z$ sao cho

$$
Y=ZC_Z+u\Delta^\top+E,\qquad \|E\|_F\le\epsilon_n .
$$

A3 là giả thiết về quan hệ giữa lịch sử quan sát và kết quả khi ép token ở một trạng thái mới. Mô hình denoising có thể thiếu tính nhất quán giữa các tập mask. Thay đồng hành, thay hỗ trợ nucleus, thay phân phối các token ngoài cặp và các biến ngữ cảnh chưa quan sát đều nằm trong $E$. Đẳng thức xác suất toàn phần đơn thuần không cho A3.

### 5.3. Định lý 3 · Nhận diện theo một hướng

Với $\gamma>0$, nghiệm bình phương tối thiểu theo hệ số của $u$ là duy nhất, ngay cả khi hệ số của $Z$ không duy nhất. Nghiệm và sai số chính xác là

$$
\widehat\Delta=\frac{Y^\top r}{\gamma^2},\qquad
\widehat\Delta-\Delta=\frac{E^\top r}{\gamma^2}.
$$

*Chứng minh.* Với hệ số ứng viên $d$, cực tiểu theo $C_Z$ của $\|Y-ZC_Z-ud^\top\|_F^2$ bằng $\|\Pi Y-rd^\top\|_F^2$. Khai triển được hằng số cộng $\gamma^2\|d\|^2-2d^\top Y^\top r$. Vì $\gamma^2>0$, đặt gradient bằng 0 cho nghiệm duy nhất. Thay mô hình A3 vào tử, dùng $Z^\top r=0$ và $u^\top r=\gamma^2$, ta được đẳng thức sai số. $\square$

**A3 theo hướng.** Để có cận sai số, chỉ cần $\|E^\top r\|_2\le\gamma\epsilon_n$. A3 đầy đủ kéo theo điều kiện này bởi Cauchy–Schwarz. Khi một trong hai phiên bản đúng,

$$
\|\widehat\Delta-\Delta\|_2\le\epsilon_n/\gamma .
$$

Đây là cận tất định ở một trạng thái. Tỷ số có thể rất lớn nếu hai ứng viên cùng tăng hoặc chỉ đổi chỗ theo một xu hướng tuyến tính. Khi $r=0$, mọi $d$ đều cho cùng mục tiêu sau khi chiếu và không thể nhận diện tương phản từ cửa sổ này.

### 5.4. Kiểm tra tính tương thích của giả thiết

Đặt $E_{\rm fit}=\Pi Y-r\widehat\Delta^\top$. Hai số hạng trực giao theo trục hàng, do đó

$$
\|\Pi Y-r\Delta^\top\|_F^2
=\|E_{\rm fit}\|_F^2+\gamma^2\|\widehat\Delta-\Delta\|_2^2.
$$

Nếu A3 đầy đủ đúng thì vế trái không vượt $\epsilon_n^2$. Suy ra hai điều kiện cần là $\|E_{\rm fit}\|_F\le\epsilon_n$ và $\|\widehat\Delta\|_2\le\sqrt2+\epsilon_n/\gamma$. Điều kiện thứ hai dùng khoảng cách lớn nhất giữa hai vector xác suất. Bản 0.1 tắt trì hoãn nếu một trong hai điều kiện cần thất bại.

**Bẫy nhận diện.** Chọn một vector $d$ đủ nhỏ có tổng tọa độ bằng 0, đặt $Y=\mathbf1 b^\top+ud^\top$ với $b$ ở trong simplex và $\Delta=0$. Khi đó $\widehat\Delta=d$ và $E_{\rm fit}=0$, dù hai nhánh thật giống nhau. Sai số nằm đúng theo $r$. Không được đặt $\epsilon_n=\|E_{\rm fit}\|_F$ để công bố một chứng nhận.

## 6. Điểm can thiệp và phạm vi bảo đảm

### 6.1. Định lý 4 · Cận cho phần phương sai của cặp

Đặt $[z]_+=\max(0,z)$, $c_{ab}=p_ap_b/(p_a+p_b)$ và $\epsilon_n=\delta\sqrt n$. $\delta$ là dung sai theo căn trung bình bình phương chuẩn hàng, cùng đơn vị với chuẩn Euclid của vector xác suất. Ở cửa sổ đủ điều kiện, lấy

$$
\boxed{\quad
w=c_{ab}\min\left\{2,\left[\|\widehat\Delta\|_2-
\epsilon_n/\gamma\right]_+^2\right\}.
\quad}
$$

Nếu không đủ điều kiện ở §10, lấy $w=0$. Luôn có $0\le w\le1/2$. Dưới A3 theo hướng, tại trạng thái xét,

$$
w\le V_{ab}\le V,\qquad
V_{ab}\le c_{ab}\min\{2,(\|\widehat\Delta\|_2+\epsilon_n/\gamma)^2\}
$$

với cận trên chỉ dùng khi $\gamma>0$ và có ước lượng.

*Chứng minh.* Từ Định lý 3 và bất đẳng thức tam giác, $[\|\widehat\Delta\|-\epsilon_n/\gamma]_+\le\|\Delta\|\le\|\widehat\Delta\|+\epsilon_n/\gamma$. Bình phương và dùng $0\le\|\Delta\|^2\le2$. Nhân với $c_{ab}$ rồi áp dụng Định lý 2. Khi tắt, cận dưới 0 vẫn đúng. Không cần A3 để suy ra $w\le2c_{ab}\le1/2$. $\square$

### 6.2. Hệ quả thiết kế

- **Không chia cho một tín hiệu yếu.** Khi $\gamma>0$, điều kiện $w>0$ trước các bộ lọc khác tương đương $\|Y^\top r\|_2>\epsilon_n\gamma$ nếu cả hai token có xác suất dương. Có thể kiểm tra trước khi chia.
- **Đổi nhãn.** Hoán vị $a,b$ giữ $m,Z$ và đổi dấu $u,r,\widehat\Delta$. Điểm và luật chọn tập giữ nguyên.
- **Chuẩn hóa.** Nhân đôi số hàng bằng bản sao giống hệt, giữ nguyên cả tọa độ thời gian của từng bản sao, nhân $\gamma$ và $\epsilon_n$ với $\sqrt2$. Điểm không đổi. Thêm thời điểm thật có thể thay đổi điểm.
- **Cái giá của A3.** Mọi tuyên bố cận dưới có điều kiện cần một dung sai ngoại sinh. Tăng $\delta$ làm giảm phần dương trong công thức nhưng có thể cho thêm cửa sổ vượt kiểm tra tương thích. Tỷ lệ kích hoạt tổng thể chưa chắc đơn điệu.

Nếu A3 đầy đủ đúng, §5.4 còn cho bán kính chặt hơn $\sqrt{\epsilon_n^2-\|E_{\rm fit}\|_F^2}/\gamma$. Bản 0.1 dùng bán kính rộng hơn để giữ định lý dưới giả thiết theo hướng. Không thay bán kính sau khi xem kết quả.

## 7. Ví dụ tính tay và phản ví dụ

### 7.1. Một cửa sổ có tín hiệu sau khi loại xu hướng

Đây là ví dụ đại số với sáu hàng và hai token ở mỗi vị trí. Các giá trị được chọn để có thể kiểm tra bằng tay.

$$
\begin{aligned}
p_L^{(s)}(a)&=(0.6,0.3,0.6,0.5,0.5,0.5)_s,\\
p_L^{(s)}(b)&=1-p_L^{(s)}(a),\\
q_a&=(0.9,0.1),\qquad q_b=(0.1,0.9),\\
p_R^{(s)}&=p_L^{(s)}(a)q_a+p_L^{(s)}(b)q_b.
\end{aligned}
$$

Khi đó $m_s=1$, $u=(0.1,-0.2,0.1,0,0,0)^\top$. Tổng các phần tử và tổng có trọng số thời gian đều bằng 0 nên $r=u$, $\gamma^2=0.06$. Hàng đầu của $Y$ là $(0.58,0.42)$, hàng thứ hai là $(0.34,0.66)$. Tử số bằng $(0.048,-0.048)^\top$, từ đó

$$
\widehat\Delta=(0.8,-0.8)^\top,\qquad
V=V_{ab}=0.25(0.8^2+0.8^2)=0.32.
$$

Với $\delta=0.02$ minh họa, $\epsilon_6/\gamma=0.2$, $E_{\rm fit}=0$ và $w=(\sqrt{1.28}-0.2)^2/4\approx0.2169$. Nếu mọi hàng của $Y$ đều là $(0.5,0.5)$ thì $w=0$ dù biên hiện tại giống hệt. Nếu $u$ tuyến tính theo thời gian, $\gamma=0$ và luật cũng tắt.

### 7.2. Khi nào phương pháp sẽ bỏ sót hoặc chọn sai?

1. **Chưa có lịch sử.** Một thực thể có thể phụ thuộc mạnh ngay bước 0. Bộ ước lượng chưa quan sát được độ nhạy. Lúc đó chỉ có luật tham chiếu hoặc mức sàn theo lịch.
2. **Bão hòa.** Nếu $R$ luôn là STOP sau top-$p$ trong cửa sổ, $Y^\top r=0$ trong số học chính xác. Mô hình vẫn có thể đổi dự đoán mạnh sau khi thấy $a$. Đây là âm tính giả thật sự có thể xảy ra.
3. **Nguyên nhân chung.** Một vị trí xa làm cả hai phía đổi đồng thời. Phản ví dụ §5.4 cho thấy tương quan hoàn hảo vẫn có thể đi cùng tương phản thật bằng 0.
4. **Độ nhạy không mang lại đáp án đúng.** Hai token có thể dẫn đến hai cách viết cùng một đáp án, hai câu sai, hoặc một nhánh đúng và một nhánh sai. Ngay cả khi biết chính xác $V$, dấu của thay đổi Recall và accuracy vẫn chưa xác định.

## 8. Phép can thiệp vào thứ tự ghi

### 8.1. Miền hành động có đối chứng

Tiếp tục với luật sau sàn $P$. Ba biến cố $C,F,A^c$ ở §§3–4 là một phân hoạch. Ký hiệu $\rho=P(C\mid A)$, $P_C=P(\cdot\mid C)$, $P_F=P(\cdot\mid F)$ và $P_-=P(\cdot\mid A^c)$. Thành phần trọng số 0 được bỏ. Chỉ xét $p>0$, $0<\rho<1$. Đặt

$$
Q_z=p z P_C+p(1-z)P_F+(1-p)P_-,\qquad 0\le z\le1.
$$

Chỉ một xác suất được thay đổi. Khả năng chọn $L$ bằng $p$ ở mọi $z$. Các hành động bỏ qua $L$ giữ nguyên cả xác suất tuyệt đối. Nếu $k=2$, $C$ chứa duy nhất cặp $\{L,R\}$. Trong $F$, vị trí đồng hành được lấy lại từ luật tham chiếu có điều kiện. Bước này có thể làm đổi vị trí khác ngoài $R$.

Gọi $d_C=\mathbb E_{P_C}D$, $d_F=\mathbb E_{P_F}D$. Khi đó

$$
\mathbb E_{Q_z}D-\mathbb E_P D=p(\rho-z)(d_F-d_C).
$$

Đặt $\theta=\beta w$ với $\beta\ge0$ hữu hạn. Bản 0.1 giải bài toán

$$
\boxed{
\min_{0\le z\le1}\ \mathrm{KL}(Q_z\|P)+\theta Q_z(C)
\quad\text{với}\quad \mathbb E_{Q_z}D\le\mathbb E_P D .
}
$$

### 8.2. Định lý 5 · Nghiệm duy nhất

$$
z_*=
\begin{cases}
\displaystyle\frac{\rho e^{-\theta}}{1-\rho+\rho e^{-\theta}},
   & d_F\le d_C,\\[6pt]
\rho,& d_F>d_C.
\end{cases}
\qquad Q=Q_{z_*}.
$$

*Chứng minh.* Luật trong nhóm trùng nhau nên hàm mục tiêu bằng $p[\mathrm{kl}(z\|\rho)+\theta z]$. Đạo hàm chia cho $p$ là $\operatorname{logit}(z)-\operatorname{logit}(\rho)+\theta$, đạo hàm lần hai sau khi chia cho $p$ bằng $1/[z(1-z)]>0$. Nghiệm tự do nằm trong $(0,\rho]$. Nếu $d_F\le d_C$, nghiệm thỏa ràng buộc. Nếu $d_F>d_C$, miền khả thi đòi $z\ge\rho$ và nghiệm tại biên $\rho$. $\square$

Khi nhóm cần thiết không tồn tại, đặt $Q=P$. Cách xử lý này không gán một luật đồng hành giả cho biến cố xác suất 0.

### 8.3. Định lý 6 · Độ dịch chuyển, cơ hội và luật token

Đặt $d=p(\rho-z_*)$. Khi $d_F\le d_C$,

$$
d=\frac{p\rho(1-\rho)(1-e^{-\theta})}{1-\rho+\rho e^{-\theta}}.
$$

Với trạng thái đủ điều kiện, $d>0$ đúng khi $p>0$, $0<\rho<1$, $d_F\le d_C$ và $\beta w>0$. Trong các trường hợp còn lại $d=0$. Vì $z_*\in(0,1)$ trong nhánh không suy biến, mọi tập được $P$ gán xác suất dương vẫn có xác suất dương dưới $Q$. Số vị trí được chọn luôn đúng $k$.

Với mọi $S$ có xác suất dương, theo A1,

$$
\Pr_Q(Y_S=y_S\mid S,H_t)=\prod_{i\in S}p_i(y_i),\qquad
\Pr_Q(Y_i=v\mid i\in S,H_t)=p_i(v).
$$

*Chứng minh.* Phép chọn tập là hàm của lịch sử, các phân phối và nguồn ngẫu nhiên vị trí độc lập với vector token tiềm năng. Điều kiện theo $S$ giữ nguyên luật tích. Lấy biên rồi trung bình trên các tập chứa $i$ cho đẳng thức thứ hai. Công thức $d$ được suy ra bằng trừ hai phân số ở §8.2. $\square$

Do không có vị trí đủ điều kiện trước $L$ trong cùng bước, một LEX mới ở $L$ còn nhìn thấy ngay sau bước. Với $L$ tồn tại và $k>0$,

$$
\begin{aligned}
\Pr_Q(L\in S,Y_L\in\mathrm{LEX}\mid H_t)&=p\ell_L\ge\eta_t\ell_L^2,\\
\Delta_{Q-P}\Pr(F,Y_L\in\mathrm{LEX}\mid H_t)&=d\ell_L,\\
\Delta_{Q-P}\Pr(R\in S,Y_R\in\mathcal D\mid H_t)&=-d e_R.
\end{aligned}
$$

Dòng đầu dùng Định lý 1. Hai dòng sau dùng $Q(F)-P(F)=d$ và $Q(C)-P(C)=-d$ trong khi nhóm $A^c$ bất biến. Nếu $Y_L$ phải là LEX trong cả sự kiện STOP ở $R$, chênh lệch tương ứng bằng $-d\ell_L e_R$.

**Giới hạn.** Các đẳng thức này ở cùng $H_t$. Trên quỹ đạo mới, phân phối lịch sử và thời điểm ghi $L$ có thể thay đổi. Cận rủi ro so với $P$ không tự chuyển thành cận so với $P_0$. Rủi ro đã được kiểm soát là $D$, còn chiều dài, lặp từ và độ chính xác cần đo. Đặc biệt, khi $R$ thường được ghi trước $L$ trong $A^c$, phép chuyển khối lượng này không xử lý trực tiếp các hành động đó.

### 8.4. Định lý 7 · KL, TV và cường độ thực

Với $Q$ ở §8.2 và log tự nhiên,

$$
\begin{aligned}
\mathrm{TV}(Q,P)&=d\le p\rho,\\
\mathrm{KL}(Q\|P)&=p\,\mathrm{kl}(z_*\|\rho)\le p\theta^2/8,\\
\mathrm{KL}(Q\|P_0)&=\mathrm{kl}(p\|p_0)+p\,\mathrm{kl}(z_*\|\rho).
\end{aligned}
$$

*Chứng minh.* $Q-P=d(P_F-P_C)$ với hai hỗ trợ rời nhau. Điều kiện theo $A$ và sau đó theo $C,F$ cho hai đẳng thức KL vì bước sàn không đổi luật trong $A$. Để chứng minh cận, đặt $g(t)=\log(1-\rho+\rho e^{-t})$, $z_t=-g'(t)$. Khi dùng nghiệm tự do, KL Bernoulli bằng $t g'(t)-g(t)$. Đạo hàm là $t g''(t)=t z_t(1-z_t)\le t/4$. Tích phân từ 0 đến $\theta$ cho cận. Nếu tắt do rủi ro, KL bằng 0. $\square$

Ngoài ra $d\le p\theta/4$ do $-z_t'=z_t(1-z_t)\le1/4$. Khi $\theta$ nhỏ, $d=p\rho(1-\rho)\theta+O(p\theta^2)$ trong nhánh cho phép. Hai trường hợp $\rho$ rất nhỏ và $\rho$ rất gần 1 đều có thể làm can thiệp yếu dù $w$ lớn. Không có trần KL cứng toàn quỹ đạo trong 0.1. Cận vừa chứng minh áp dụng cho thành phần trì hoãn, chưa bao gồm giá của sàn.

### 8.5. Ví dụ tính tay về phân bổ xác suất

Giả sử $p_0=0.02$, $\eta_t=0.05$, $\ell_L=0.8$, $\rho=0.6$. Khi đó $p=0.04$. Đặt $\theta=\log 2$, $d_F=0.10$ và $d_C=0.35$. Nghiệm $z_*=3/7$ cho

$$
\begin{aligned}
(P(C),P(F),P(A^c))&=(0.024,0.016,0.96),\\
(Q(C),Q(F),Q(A^c))&\approx(0.01714,0.02286,0.96).
\end{aligned}
$$

TV xấp xỉ 0,00686. Xác suất ghi LEX ở $L$ vẫn bằng 0,032, trong đó phần giữ mở $R$ tăng xấp xỉ 0,00549. Rủi ro giảm xấp xỉ 0,00171 so với $P$. Nếu đảo $d_F,d_C$, luật 0.1 giữ nguyên $P$. Đây là ví dụ số giả định, độc lập với §7.

### 8.6. Hệ quả · Chi phí cục bộ của ghi đồng thời

Xét một thước đo hẹp tại $H$ cố định. Mỗi lần ghi chung, ta tính phần tăng của mất mát Brier khi dùng $p_R$ so với dùng $q_X$ để dự đoán một token giả định lấy từ $q_X$. Các hành động khác có chi phí ghi chung bằng 0 theo định nghĩa. Với luật chọn tập $U$, chi phí kỳ vọng là $\mathcal B_H(U)=U(C)\mathbb E_X\|q_X-p_R\|^2$. Dưới A3 theo hướng,

$$
\mathcal B_H(P)-\mathcal B_H(Q)
=d\big[V+\|\bar q-p_R\|^2\big]\ \ge\ d w .
$$

*Chứng minh.* Hiệu hai xác suất của $C$ là $d$. Luật đồng hành trong $F$ giữ nguyên nên hai vế dùng cùng $q_X$. Áp dụng §§4.2 và 6.1. $\square$

Đây là cận cho một chi phí cơ hội theo mô hình phản thực. Nó không tính tổn thất do ghi vị trí thay thế hoặc do tiếp diễn sau đó. Chính vì thế §12 cần một phép phân rã khác cho đầu ra thật.

## 9. Phân biệt nghiệm có điều kiện và nghiệm trên toàn simplex

### 9.1. Vì sao cần giới hạn miền tối ưu?

Xét mục tiêu rộng hơn từng được đặt ra cho PCD,

$$
\min_U\ \mathrm{KL}(U\|P)+\theta U(C),\qquad
U(A)=p,\quad \mathbb E_U D\le \mathbb E_P D .
$$

Ở đây $U$ có thể thay cả cơ cấu hành động trong $F,C,A^c$. Nếu nghiệm tự do của §8 thỏa rủi ro, nó cũng tối ưu trên miền rộng do phân rã KL. Nếu ràng buộc hoạt động, kết quả có thể khác. Việc thay luật trong $F$ còn thay phân phối đồng hành dùng để xác định $q_x$ ở §4.

### 9.2. Mệnh đề 4 · Nghiệm của bài toán rộng

Ký hiệu $A_1=A,A_0=A^c$, $\pi_1=p,\pi_0=1-p$ và $g(S)=\mathbf1_C(S)$. Với mỗi nhóm có $\pi_j>0$, đặt

$$
U_\alpha(S\mid A_j)=
\frac{P(S\mid A_j)\exp[-\theta g(S)-\alpha D(S)]}
{\mathbb E_P[\exp(-\theta g-\alpha D)\mid A_j]},\qquad
U_\alpha(A_j)=\pi_j.
$$

Nếu $\mathbb E_{U_0}D\le\mathbb E_P D$, lấy $\alpha=0$. Nếu không, có một $\alpha>0$ hữu hạn duy nhất cho $\mathbb E_{U_\alpha}D=\mathbb E_P D$. $U_\alpha$ là nghiệm duy nhất.

*Chứng minh.* Cố định $\alpha\ge0$, cộng $\alpha(\mathbb E_U D-\mathbb E_P D)$ vào mục tiêu. Tách từng nhóm, hoàn thành KL với $U_\alpha(\cdot\mid A_j)$ cho cực tiểu duy nhất. Đạo hàm của kỳ vọng rủi ro theo $\alpha$ là $-\sum_j\pi_j\operatorname{Var}_{U_\alpha}(D\mid A_j)$. Nếu vi phạm tại 0, $D$ phải biến thiên trong ít nhất một nhóm có trọng số dương, nên đạo hàm âm tại mọi $\alpha$ hữu hạn. Giới hạn khi $\alpha$ tiến ra vô cực là tổng có trọng số các cực tiểu nhóm, nhỏ hơn $\mathbb E_P D$ do hỗ trợ đầy đủ. Tính liên tục cho nghiệm. Bù trừ bổ sung và bất đẳng thức cực tiểu của Lagrangian cho tối ưu khả thi. Tính lồi nghiêm ngặt của KL cho duy nhất. $\square$

**Phản ví dụ cho quy tắc tắt trên miền rộng.** Trong $A$, giả sử ba hành động đồng xác suất gồm một $C$ rủi ro $0.3$ và hai $F$ rủi ro $0.1,0.9$. Khi đó $d_F=0.5>d_C$. Chuyển lượng nhỏ từ $C$ sang riêng hành động $F$ rủi ro $0.1$ vừa giảm rủi ro vừa giảm số hạng tuyến tính bậc một khi $\theta>0$, trong khi KL tăng bậc hai. §8 tắt đúng trong họ $Q_z$. §9 cho phép bước dịch chuyển này. Đây là ví dụ tối ưu hữu hạn trừu tượng.

## 10. Đặc tả quyết định cho một lượt sinh

### 10.1. Cấu hình tham chiếu để có thể tái lập

Dùng Dream-v0-Instruct-7B và LLaDA-8B-Instruct, BF16, cùng prompt, tokenizer, ID dừng, quy tắc dịch logits và evaluator của [giao thức](03_EXPERIMENTAL_PROTOCOL.md). Nhiệt độ rank và lấy mẫu đều 0,6. Rank trước nucleus, lấy mẫu top-$p=0.95$ sau khi loại MASK. $K=8$ lượt độc lập mỗi câu. CoverageQA và bộ ngắn dùng $N=64,T=32$. InfChat dùng $N=128,T=64$. Lịch ghi token mỗi bước giữ đồng nhất hoàn toàn với các baseline F3 (`LLaDA`: $k=2$ đều ở mọi bước; `Dream`: lịch phân bổ theo lưới thời gian tuyến tính `torch.linspace(1.0, 1e-3, steps + 1)` và quy tắc ngân sách tỷ lệ `k_t = floor(M_t * (1 - t_{i+1}/t_i))`, cho ngân sách `1, 2, ..., 2, 3` tổng bằng $N$, cùng dùng `compute_v2_step_budget`).

**Lựa chọn đề xuất cho DEV.** Các giá trị sau xác định một ứng viên để phản biện, dùng chung mọi mô hình và tác vụ. Chưa có kết quả chọn tham số PCD.

- $\tau=0.15,\lambda=18$ giữ cố định tham chiếu theo confidence và rủi ro của §3.3. Mức sàn $\eta_t=0$ ở $t=0,1$ và $0.05$ từ $t=2$. Đây là lựa chọn thiết kế dựa trên thăm dò DEV, không có kết luận tối ưu về thời điểm.
- $h=8$ hàng, yêu cầu $n\ge5$ và $n-\mathrm{rank}(Z)\ge2$ để còn ít nhất một chiều ngoài hệ số cần ước lượng. Lấy $\gamma/\sqrt n\ge0.01$ để tránh tín hiệu gần suy biến.
- $\delta=0.02$ là dung sai giả định để đánh giá độ nhạy. Với $\gamma/\sqrt n=0.05$, bán kính sai số bằng 0,4. Với tỷ lệ 0,01, bán kính bằng 2, lớn hơn $\sqrt2$. Một cửa sổ vừa qua ngưỡng $\gamma$ vẫn có thể cho điểm 0. **Không diễn giải 0,02 như sai số đo được.**
- $\beta=4$ cho $\theta\le2$ và KL trì hoãn mỗi bước không vượt $p/2$ nat. Ở điểm lớn nhất, odds ghi chung trong $A$ được nhân với $e^{-2}$ nếu rủi ro cho phép. Không suy từ đó ra mức thay đổi accuracy.

### 10.2. Điều kiện kích hoạt

Xét lại ở mỗi bước với cặp $L,R$ hiện tại. Chỉ cho phép trì hoãn khi có bước dự đoán tiếp theo, cặp hợp lệ, $2\le k<M$, cả $C,F$ có xác suất dương, đủ hai ID LEX ở $L$ và đủ lịch sử. Tắt nếu cùng một hàng bị thiếu, số học không hữu hạn, chiếu không ổn định, hoặc một trong hai kiểm tra cần ở §5.4 thất bại. Nếu không có đủ các hàng đầu của lượt sinh, dùng số hàng liên tiếp sẵn có miễn đủ điều kiện. Không nội suy qua hàng thiếu.

Không dùng lại lịch sử khác prompt hay khác lượt. Tắt trì hoãn trả về $P$. Tắt cả sàn và trì hoãn trả về $P_0$. Các kiểm tra cục bộ được áp dụng trước khi rút tập. Việc quan sát token vừa rút không được dùng để chọn lại.

### 10.3. Trình tự một bước

1. Từ forward theo lịch, đọc phân phối rank và lấy mẫu. Tính $B,L,R$, vai trò và khối lượng hậu tố trước $B$. Lưu hàng lịch sử các vị trí còn MASK theo cùng tọa độ.
2. Tính các trọng số $\omega_i$, xác suất $p_0$ và luật sau sàn $P$. Nếu $k=0$ dùng tập rỗng, nếu $k=M$ ghi tất cả. Nếu không thể trì hoãn, lấy mẫu từ $P$.
3. Nếu đủ điều kiện, cố định danh tính $a,b$, dựng $Z,r,Y$, tính $w$. Nếu $w=0$ thì dùng $P$. Nếu $w>0$, tính $\rho,d_C,d_F$ và giải §8.2. Không cần tính $q_x$ thật.
4. Chọn nhóm $C,F,A^c$ với xác suất $p z_*,p(1-z_*),1-p$. Lấy đúng một tập từ luật gốc trong nhóm tương ứng theo §11. Lấy độc lập một token cho mỗi vị trí trong tập rồi ghi đồng thời.
5. Cập nhật canvas và biên. Khi hoàn tất lịch, cắt ở STOP đầu tiên và dùng renderer đã khóa. Không thay đổi cách chọn mẫu giữa tám lượt.

### 10.4. Những gì được giữ và những gì thay đổi

Giữ nguyên phân phối lấy token ở từng vị trí được chọn khi biết lịch sử. Thay đổi xác suất chọn vị trí, do đó có thể thay đổi luật của những lịch sử sau này. Giữ $\Pr(A)$ từ $P$ sang $Q$ tại cùng trạng thái. Không yêu cầu $\Pr(A)$ bằng nhau trên hai quỹ đạo đã tách. Vị trí thay thế $R$ trong $F$ vẫn đóng góp ngữ cảnh, kể cả khi nằm sau biên. Không coi nó là một thao tác rỗng.

Khi áp dụng cho lịch theo khối, $S,L,R$ chỉ xét trong khối đang được phép ghi, nhưng $B$ và khối lượng có thể bị che xét trên toàn canvas nếu có các dự đoán cần thiết. Nếu hệ thống chỉ trả phân phối cho khối hiện tại, phải định nghĩa và báo rủi ro cục bộ riêng. Toàn bộ bảo đảm về $D$ ở đây dùng đủ dữ liệu cho các vị trí trước $B$.

**Thông tin được phép.** Các phân phối lịch sử, vị trí MASK, token đã ghi và bộ sinh số ngẫu nhiên của chính lượt hiện tại. Bộ ước lượng không cần attention map, gradient, nhãn đáp án, embedding đáp án, mô hình phụ hay forward bổ sung. Các fork phản thực ở §14 là thí nghiệm độc lập, không tham gia suy luận.

## 11. Lấy mẫu chính xác và chi phí

### 11.1. Định lý 8 · Quy hoạch động theo nhóm

Sắp $i_1<\cdots<i_M$. Với mỗi nhóm $G\in\{C,F,A^c\}$, áp đặt trạng thái từng vị trí bằng một trong ba điều kiện bắt buộc chọn, bắt buộc bỏ hoặc tự do. Trong $C$ chọn cả $L,R$. Trong $F$ chọn $L$, bỏ $R$. Trong $A^c$ bỏ $L$, để $R$ tự do. Ký hiệu $a_j^0,a_j^1\in\{0,1\}$ là chỉ báo cho phép bỏ và chọn $i_j$ trong nhóm đang xét.

Gọi $W_{j,l}$ là tổng trọng số tích trên các tập hậu tố từ $i_j$ chọn đúng $l$ vị trí thỏa điều kiện. $T_{j,l}$ là tổng cùng trọng số nhân rủi ro STOP đầu tiên **trong hậu tố**, dùng các $b_i$ toàn canvas. Khởi tạo $W_{M+1,0}=1$, các $W_{M+1,l}$ khác và mọi $T_{M+1,l}$ bằng 0. Chỉ số bất khả thi nhận 0. Đặt $i=i_j$. Khi quét ngược,

$$
\begin{aligned}
W_{j,l}&=a_j^0W_{j+1,l}+a_j^1\omega_i W_{j+1,l-1},\\
T_{j,l}&=a_j^0T_{j+1,l}\\
&\quad+a_j^1\omega_i\big[b_i W_{j+1,l-1}+c_i T_{j+1,l-1}\big].
\end{aligned}
$$

*Chứng minh.* Chia tập hậu tố thành hai họ rời nhau. Khi bỏ $i$ mọi trọng số và rủi ro được kế thừa. Khi chọn $i$, trọng số nhân $\omega_i$. Rủi ro có dạng $b_i+c_iD(\text{phần còn lại})$ do STOP tại $i$ che mọi STOP muộn hơn. Nhân, cộng theo hai họ rồi quy nạp lùi cho hai công thức. $\square$

Đặt $W_G=W_{1,k}$ và $T_G=T_{1,k}$ theo nhóm. Khi các mẫu số dương,

$$
p_0=\frac{W_C+W_F}{W_C+W_F+W_{A^c}},\quad
\rho=\frac{W_C}{W_C+W_F},\quad
d_G=\frac{T_G}{W_G}.
$$

Trong nhóm đã rút, ở trạng thái $(j,l)$ có $W_{j,l}>0$, chọn $i$ với xác suất $a_j^1\omega_i W_{j+1,l-1}/W_{j,l}$, rồi trừ một khỏi $l$ nếu chọn. Tích các tỷ số dọc đường triệt tiêu các $W$ trung gian, còn $\prod_{i\in S}\omega_i/W_G$. Đó là đúng luật có điều kiện vì cả sàn và trì hoãn chỉ thay khối lượng nhóm. Khi thiếu $R$, dùng hai nhóm $A,A^c$. Khi thiếu $L$, dùng một bảng tự do.

### 11.2. Chi phí và ổn định số

Gọi $V_0=|\mathcal V|$, $n\le h$ và chiều của $Z$ tối đa 3. Một lượt quét logits hiện tại tốn $O(MV_0)$ khi các phân phối rank và nucleus đã sẵn có. Nếu tính nucleus bằng sắp đầy đủ, cộng chi phí $O(MV_0\log V_0)$ chung của decoder. Quét hậu tố tốn $O(N)$. Chiếu bằng QR hoặc SVD mỏng và tính $Y^\top r$ cùng phần dư tốn $O(nV_0+n)$, không cần tạo ma trận chiếu $n\times n$.

Ba bảng hậu tố tốn tổng $O(kM)$ thời gian và bộ nhớ vì số nhóm là hằng. Lấy tập tốn $O(M)$. Độ phức tạp thêm sau khi có phân phối và tín hiệu là $O(N+kM)$ cho bản §8. Bài toán rộng ở §9 không có tuyên bố về chi phí này.

**Bộ nhớ lịch sử.** Có thể giữ vòng đệm dày $O(hNV_0)$ để tra mọi ID khi vị trí trái thay đổi. Ví dụ, $h=8,N=128,V_0=150000$ ở 2 byte mỗi phần tử cần 307,2 MB theo hệ thập phân cho một lượt, chưa gồm chỉ mục, batch và logits. Đây là phép tính kích thước, không phải VRAM đã đo. Có thể lưu thưa mọi phần tử dương sau nucleus, kèm ID, tái dựng hàng trên hợp hỗ trợ khi tính chuẩn. Chỉ giữ top-2 của từng hàng sẽ làm mất ID cần truy xuất. Bất kỳ cắt bớt hỗ trợ nào cũng cần một phân tích sai số mới.

**Số học.** Tính $\log W$ bằng log-sum-exp và dùng kỳ vọng $T/W$ với trọng số nhánh đã chuẩn hóa. Với $W=0$ bỏ nhánh. Dùng log-odds cho $z_*$, không tính $1-\rho$ bằng phép trừ khi hai tổng đã có riêng. Nếu không xác định chắc dấu $d_F-d_C$ trong dung sai tính toán thì giữ $P$. Không coi underflow là xác suất 0 toán học.

Với phép chiếu, dùng SVD ở độ chính xác cao cho kiểm toán. Ngưỡng nhận hạng số đề xuất bằng $\max(n,3)$ nhân epsilon máy và giá trị kỳ dị lớn nhất. Trường hợp sát ngưỡng cần đối chiếu độ chính xác cao hơn hoặc tắt. Các chứng minh dùng số thực. Sai số lượng tử lịch sử, ngưỡng hạng và sai biệt BF16 cần được theo dõi riêng khi đánh giá A3.

**Đối chiếu độc lập có thể làm sau.** Với $k=2$, liệt kê toàn bộ $\binom M2$ tập cho một chuẩn xác suất trực tiếp. Đối chiếu cả $W_G$, $d_G$, $p$, $\rho$, $z_*$ và xác suất từng tập. Nếu kiểm tra lấy mẫu, phân biệt sai số tần suất hữu hạn với sai lệch công thức. Chưa thực hiện các kiểm tra số này.

## 12. Từ một bước đến toàn bộ quỹ đạo

### 12.1. Định lý 9 · Tác động tại cùng lịch sử

Với cùng luật tiếp diễn $\pi$ sau hành động đầu, đặt $K_g^\pi(H,S)$ là xác suất kết thúc ở nhóm đúng $g$ khi chọn $S$ tại $H$, lấy token theo luật gốc rồi tiếp tục theo $\pi$. Đặt $K_{g,G}^\pi=\mathbb E_{S\sim P_G}K_g^\pi(H,S)$. Từ $Q-P=d(P_F-P_C)$,

$$
\Delta_g(H;\pi)
=\sum_S[Q(S)-P(S)]K_g^\pi(H,S)
=d\big(K_{g,F}^\pi-K_{g,C}^\pi\big).
$$

*Chứng minh.* Điều kiện theo tập ở bước đầu, lấy hiệu hai công thức xác suất toàn phần. Hai nhóm đã cố định luật có điều kiện nên chỉ còn hiệu hai trung bình nhân $d$. $\square$

Khi $d=0$, đặt toàn bộ tích bằng 0, kể cả khi một nhóm không tồn tại. Khi $K_{g,F}^\pi=K_{g,C}^\pi$ với mọi $g$, cải thiện điểm cục bộ không ảnh hưởng tới phân phối nhóm. Phép thử này đo cả việc thay đổi vị trí đồng hành khi giữ $R$ mở.

### 12.2. Định lý 10 · Nhiều lần can thiệp

Gọi $\mathbb P,\mathbb Q$ là luật toàn lịch sử khi dùng tương ứng $P_t,Q_t$ ở mọi bước. Lịch sử chứa cả các tập đã ghi. Giữ cùng prompt và phân phối trạng thái đầu. Đặt $v_t^P(H)$ là xác suất thành công ở nhóm $g$ nếu đi theo $P$ từ $H$ đến hết. Khi đó

$$
p_Q(g)-p_P(g)=
\sum_{t=0}^{T-1}\mathbb E_{\mathbb Q}\!
\left[d_t\big(K_{g,F,t}^{P}-K_{g,C,t}^{P}\big)\right].
$$

*Chứng minh.* $v_T^P$ là chỉ báo nhóm ở đầu ra. Lấy kỳ vọng dưới $\mathbb Q$ của tổng $v_{t+1}^P(H_{t+1})-v_t^P(H_t)$. Tổng triệt tiêu còn xác suất nhóm dưới $\mathbb Q$ trừ giá trị đầu dưới $\mathbb P$. Điều kiện theo $H_t$, số hạng thứ nhất dùng một hành động $Q_t$ rồi định giá với $P$ và số hạng thứ hai dùng $P_t$ rồi $P$. Áp dụng Định lý 9. $\square$

Có dạng đối xứng dùng lịch sử dưới $\mathbb P$ và tiếp diễn $Q$. Chỉ việc đổi cả hai cùng lúc mới hợp lệ. Các fork bắt đầu từ lịch sử tất định và tiếp diễn tất định có giá trị chẩn đoán riêng. Không dùng trực tiếp trung bình fork đó để thay vế phải.

### 12.3. Hệ quả · Trần tác động có thể đạt được

Quy tắc chuỗi cho xác suất quỹ đạo và luật token giống nhau ở cùng lịch sử cho

$$
\mathrm{KL}(\mathbb Q\|\mathbb P)
=\sum_t\mathbb E_{\mathbb Q}
  [p_t\,\mathrm{kl}(z_{*,t}\|\rho_t)]
\le\frac18\sum_t\mathbb E_{\mathbb Q}[p_t\theta_t^2].
$$

*Chứng minh.* Tỷ số xác suất của một lịch sử có hỗ trợ dương bằng tích các tỷ số $Q_t(S_t\mid H_t)/P_t(S_t\mid H_t)$ vì thừa số token triệt tiêu. Lấy log, lấy kỳ vọng và áp dụng Định lý 7. Với luật gốc $P_0$ thay cho $P$, cộng thêm $\sum_t\mathbb E_{\mathbb Q}\mathrm{kl}(p_t\|p_{0,t})$ ở các bước có sàn. $\square$

Đặt $\mathcal E$ là biến cố trên quỹ đạo $\mathbb P$ có ít nhất một bước $d_t>0$ và $S_t\in C_t$. Với $\mu_P,\mu_Q$ là luật đầu ra sau renderer,

$$
\begin{aligned}
|\Delta\mathrm{Acc}|
&\le\mathrm{TV}(\mu_Q,\mu_P)
\le\mathrm{TV}(\mathbb Q,\mathbb P)\\
&\le\min\left\{
\mathbb P(\mathcal E),\
\sum_t\mathbb E_{\mathbb P}d_t,\
\sum_t\mathbb E_{\mathbb Q}d_t,\
\sqrt{\mathrm{KL}(\mathbb Q\|\mathbb P)/2}
\right\}.
\end{aligned}
$$

*Chứng minh.* Trên hai lịch sử trùng nhau, rút tập theo $P$. Chỉ khi rút $C$ mới chuyển sang một tập độc lập trong $F$ với xác suất $d/(p\rho)$ nếu $d>0$. Phần còn lại giữ cùng tập và cùng token. Biên mới đúng bằng $Q$ và xác suất tách ở trạng thái đó là $d$. Sau khi tách, tiếp tục đúng từng luật. Lần tách đầu chỉ có thể xảy ra trên $\mathcal E$. Xác suất tách tại $t$ bằng kỳ vọng của $d_t$ nhân chỉ báo hai lịch sử chưa tách, bị chặn bởi kỳ vọng theo từng luật biên. Lấy tổng rồi dùng bất đẳng thức ghép cặp. Hai cận đầu theo định nghĩa TV và phép lấy ảnh của luật. Cận cuối theo Pinsker. $\square$

**Ý nghĩa.** Nếu chỉ 0,5% quỹ đạo sau sàn có cơ hội bị thay đổi, riêng bước trì hoãn không thể làm accuracy tăng quá 0,5 điểm phần trăm. Đây là ví dụ giả định, không phải tần suất đo được. Cận cho một lượt không tự động áp dụng cho cả bộ tám lượt. Với khoảng cách TV một lượt $\le b$, ghép độc lập $K$ cặp cho cận $1-(1-b)^K$ cho mọi thống kê có giá trị trong $[0,1]$ của $K$ lượt.

## 13. Từ phân phối đầu ra đến chỉ số của paper

### 13.1. Định lý 11 · Độ phủ kỳ vọng

Xét một câu có $G_*$ nhóm chuẩn rời nhau theo evaluator. Đặt $p_g$ là xác suất vô điều kiện sinh đúng nhóm $g$, $a=\sum_g p_g$ và $\pi_g=p_g/a$ nếu $a>0$. Với $K$ lượt độc lập, đặt $f_K(x)=1-(1-x)^K$. Khi đó

$$
\mathbb E N_K=\sum_g f_K(p_g),\qquad
\mathbb E\mathrm{Recall@}K=\frac1{G_*}\sum_g f_K(p_g).
$$

*Chứng minh.* Xác suất không chạm $g$ trong $K$ lượt là $(1-p_g)^K$. Cộng các xác suất nhóm xuất hiện rồi chuẩn hóa theo câu. Không cần các chỉ báo nhóm độc lập với nhau. $\square$

Với thay đổi $\Delta_g=p_Q(g)-p_P(g)$, $K\ge2$ và $p_g=p_P(g)$,

$$
\Delta\mathbb E N_K\ge
K\sum_g(1-p_g)^{K-1}\Delta_g
-\frac{K(K-1)}{2}\sum_g\Delta_g^2.
$$

*Chứng minh.* $f_K'(x)=K(1-x)^{K-1}$ và $f_K''(x)=-K(K-1)(1-x)^{K-2}\ge-K(K-1)$ trên đoạn đơn vị, với trường hợp $K=2$ có đạo hàm hai hằng. Áp dụng Taylor có phần dư từng tọa độ và cộng. $\square$

**Điều kiện đủ dễ hiểu.** Nếu giữ $a>0$ cố định và chuyển $\varepsilon$ từ nhóm $i$ sang $j$ với $p_i>p_j$ và $0<\varepsilon\le(p_i-p_j)/2$, tổng tăng nghiêm ngặt. Đạo hàm theo lượng chuyển là $f_K'(p_j+\varepsilon)-f_K'(p_i-\varepsilon)$, dương cho tới khi cân bằng. Cùng lập luận áp dụng cho $\pi$ ở đúng $m\ge2$ hit độc lập. Với một hit, số nhóm luôn là 1.

Điều kiện này có thể thất bại ngay khi $V$ rất lớn. Nếu hai cặp token đi tới cùng một nhóm đúng, $K_g$ có thể giữ nguyên. Nếu trì hoãn làm một nhánh sai trở nên chắc chắn, $a$ có thể giảm. Vì vậy, một định lý về nhận diện độ nhạy chưa thể chứng minh H1.

### 13.2. Equal-hit trên mẫu hữu hạn

Với một prompt và seed, mỗi decoder đạt $h$ hit, trong đó $h_g$ thuộc nhóm $g$. Để so từng cặp decoder, lấy $m=\min(h_1,h_2)$. Số nhóm kỳ vọng khi rút $m$ hit không hoàn lại từ một phía là

$$
U(m)=\sum_g\left[1-\frac{\binom{h-h_g}{m}}{\binom{h}{m}}\right].
$$

*Chứng minh.* Có $\binom hm$ tập con đồng xác suất. Trong đó $\binom{h-h_g}{m}$ tập tránh hoàn toàn nhóm $g$. Lấy tổng kỳ vọng chỉ báo. Quy ước tử bằng 0 khi không đủ phần tử và $U(0)=0$. $\square$

Giữ cả cặp có $m=0,1$ trong trung bình và báo riêng số câu có $m\ge2$. Không lấy hiệu hai chênh lệch so với một đối chứng thứ ba để suy ra chênh lệch trực tiếp vì $m$ có thể đổi. Số nhóm thô có trọng số khác macro Recall. Xác suất hai hit khác nhau chỉ đo $m=2$, không xác định $U(m)$ cho mọi $m$.

### 13.3. InfChat và phân rã chất lượng

Gọi $I(y)$ là chỉ báo hợp lệ và $z(y)$ là embedding chuẩn hóa của câu hợp lệ. Đặt $I z=0$ khi câu không hợp lệ. Với hai lượt độc lập $Y,Y'$ cùng luật, $a_v=\Pr(I=1)$ và $\mu=\mathbb E[I z]$,

$$
\mathrm{SVP}
=\mathbb E\big[I(Y)I(Y')(1-z(Y)^\top z(Y'))\big]
=a_v^2-\|\mu\|^2 .
$$

*Chứng minh.* Độc lập cho kỳ vọng tích hai chỉ báo bằng $a_v^2$ và kỳ vọng tích vô hướng bằng tích vô hướng hai trung bình. $\square$

Trên một bộ lượt thực tế, gọi $f$ là tỷ lệ cặp hợp lệ, $d_c$ là khoảng cách cosine trung bình trong các cặp đó. Với chỉ số 0 và 1 chỉ hai decoder, trên hỗ trợ chung,

$$
\Delta\mathrm{SVP}
=(f_1-f_0)\frac{d_{c,1}+d_{c,0}}2
+(d_{c,1}-d_{c,0})\frac{f_1+f_0}2 .
$$

Khai triển hai tích cho $f_1d_{c,1}-f_0d_{c,0}$. Nếu một phía thiếu hai câu hợp lệ, SVP phía đó bằng 0, $d_c$ không xác định. Báo phần ngoài hỗ trợ chung riêng. Phân rã ở cấp prompt–seed, rồi mới lấy trung bình. Không lấy tích hai trung bình toàn tập.

## 14. Thiết kế kiểm chứng độ nhạy có điều kiện

### 14.1. Đo đúng đối tượng bằng fork ghép cặp

Đây là phép kiểm tra của nghiên cứu, tách khỏi lịch sinh chính. Chọn trước tập trạng thái DEV theo mô hình, tác vụ, pha thời gian, mức bão hòa STOP và luật sinh lịch sử. Lấy cả cửa sổ $w=0$ có hai ứng viên hợp lệ. Báo tỷ lệ thiếu lịch sử, tỷ lệ không có hai LEX, tỷ lệ $\gamma$ quá nhỏ và tỷ lệ không có hành động thay thế. Chỉ chọn các trạng thái điểm cao sẽ làm mất thông tin về âm tính giả.

Tại một $H$ cố định, lấy $J$ từ $P(\cdot\mid F)$ sau khi bỏ $L$ và rút $Y_J$ một lần cho cả cặp. Nhánh thứ nhất ép $a$, nhánh thứ hai ép $b$. Giữ mọi yếu tố khác giống nhau, kể cả bước lịch. Đọc $q_a^U,q_b^U$ tại $R$ ở lượt dự đoán sau. Mọi xác suất dùng cùng phép loại MASK, nhiệt độ và nucleus. Đặt $D_U=q_a^U-q_b^U$.

**Một cặp là chưa đủ cho bình phương chuẩn trung bình.** Nếu đồng hành là ngẫu nhiên,

$$
\mathbb E\|D_U\|^2=\|\Delta\|^2+\mathbb E\|D_U-\Delta\|^2.
$$

Sai lệch không âm có thể lớn dù $\Delta=0$. Với $J_0\ge2$ lần rút $U_j$ độc lập tại cùng $H$, dùng

$$
\widetilde V_{ab}
=\frac{c_{ab}}{J_0(J_0-1)}
\sum_{j\ne l}\langle D_{U_j},D_{U_l}\rangle,\qquad
\widetilde\Delta=\frac1{J_0}\sum_j D_{U_j}.
$$

**Mệnh đề 5.** Hai ước lượng trên không chệch có điều kiện theo $H$ cho $V_{ab},\Delta$. Kỳ vọng mỗi tích vô hướng giữa hai mẫu độc lập là $\|\mathbb E D_U\|^2=\|\Delta\|^2$. Kỳ vọng trung bình là $\Delta$. $\square$

Giá trị $\widetilde V_{ab}$ hữu hạn mẫu có thể âm. Giữ nguyên khi tổng hợp. Nếu chỉ có một đồng hành khả dĩ với token xác định thì có thể tính đúng trực tiếp. Khi cố định một $U$ bất kỳ, phải ghi rõ đang đo $c_{ab}\|D_U\|^2$, một đại lượng khác. Các forward này được báo riêng như chi phí chẩn đoán.

### 14.2. Cách đánh giá bộ ước lượng

**Khả năng dự báo.** So sánh $w$ với $\widetilde V_{ab}$ theo các khoảng điểm xác định trước. Báo độ nhạy quan sát ở nhóm tắt, ở điểm thấp và ở điểm cao. Kiểm tra cả hướng bằng $\langle\widehat\Delta,\widetilde\Delta\rangle$. Ước lượng sai số bình phương của vector mà không cộng phương sai lấy mẫu bằng

$$
\widehat{\mathcal L}
=\|\widehat\Delta\|^2-2\langle\widehat\Delta,\widetilde\Delta\rangle
+\widetilde V_{ab}/c_{ab},\qquad c_{ab}>0 .
$$

Lấy kỳ vọng theo các fork độc lập với việc chọn điểm ở cùng $H$ cho $\|\widehat\Delta-\Delta\|^2$ theo Mệnh đề 5. Các hàng lịch sử của cùng một câu không phải quan sát độc lập. Khi lập khoảng tin cậy, lấy mẫu lại theo prompt và giữ cấu trúc lồng bên trong.

**Hiệu chuẩn A3.** Đại lượng cần so với $\delta$ là $\gamma\|\widehat\Delta-\Delta\|/\sqrt n$. Khi đánh giá giả thiết đầy đủ, thêm $\|E_{\rm fit}\|_F^2$ vào bình phương tử theo §5.4. Dùng nhiều đồng hành để định lượng bất định của $\Delta$. Phải tách prompt dùng chọn dung sai và prompt kiểm tra. Báo tỷ lệ vi phạm theo mô hình, tác vụ và pha, cùng sai số lấy mẫu. Một phân vị trên DEV chỉ mô tả mức bao phủ thực nghiệm trong phân phối ấy. Nó không chứng minh cận đồng thời cho mọi trạng thái mới.

**Đối chứng âm và đối chứng cạnh tranh.**

- Giữ nguyên từng lịch sử riêng, phá ghép thời gian giữa hai vị trí hoặc hoán vị hàng sau khi đã loại xu hướng. So với cặp xa có độ bất định và mức STOP tương tự. Nếu điểm vẫn dự báo tốt như trước, cách giải thích bằng đồng biến cục bộ yếu đi.
- So với $\ell_Le_R$, $c_{ab}$, Gini, độ biến động riêng của $R$, trì hoãn mọi cặp kề và trì hoãn theo thứ tự trái sang phải. Tách ích lợi của việc có hai ứng viên khỏi ích lợi riêng của tương phản ước lượng.
- Đánh giá trường hợp token bên phải bão hòa, top-2 đổi hạng, hai mảnh cùng thực thể và định dạng. Báo cả trên vị trí không phải đầu câu để phát hiện hiệu ứng do mẫu mở đầu lặp lại.

Nếu điểm không dự báo được $V_{ab}$ ngoài tập chọn tham số, không gọi nó là ước lượng đã xác nhận của dependency. Nếu chỉ hữu ích trên một mô hình, giới hạn kết luận theo mô hình ấy.

## 15. Kiểm chứng thuật toán và tiêu chuẩn bác bỏ

### 15.1. Đối chứng cơ chế

**Thiết kế chéo.** Giữ nguyên prior, so bốn trường hợp $(\eta,\beta)$ lần lượt là $(0,0)$, $(\eta,0)$, $(0,\beta)$ và $(\eta,\beta)$. Trên cùng lịch sử, đối chiếu có và không trì hoãn ở cùng $\eta$ giữ đúng $p$. Trên quỹ đạo tự sinh, ghi lại sai lệch của $p$, thời điểm và pha. Một tương tác dương trên trung bình hai tác vụ không thay thế việc kiểm tra từng mô hình và tác vụ.

**Đối chứng riêng cho trì hoãn.** Trên trạng thái đã ghép, so $P$ với $Q$ bằng cùng phép ghép ở §12.3. Có thể thêm đối chiếu ép $C$ so với ép $F$ rồi dùng cùng luật tiếp diễn để đo $K_{g,F}-K_{g,C}$. Báo hiệu ứng ép và hiệu ứng có trọng số $d$ riêng. Không dùng độ lớn của phép ép để mô tả tác động tự nhiên của policy. Phép thử ép thay cả một vị trí đồng hành. Để kiểm tra độ nhạy với đồng hành, phân tầng theo khoảng cách, vai trò, confidence và rủi ro của vị trí thay thế.

**Fork chính thức.** Theo [khóa Phase II, §4](04_PHASE_II_RESEARCH_LOCK.md), lấy lịch sử đủ điều kiện đầu tiên trên quỹ đạo tất định, so một hành động ứng viên với luật chỉ phạt rủi ro cùng prior, rồi cùng tiếp diễn tất định về thứ tự. Mỗi nhánh dùng 8 lượt, ghép nguồn ngẫu nhiên theo bước và vị trí, rút lại hành động cho từng lượt. Endpoint là chênh lệch $U(m)$. Tách số fork chỉ bật sàn khỏi số fork thực sự có $d>0$. Không có lịch sử đủ điều kiện thì chưa xác nhận cơ chế.

**Đối chứng nhiễu.** Khớp KL và exposure cộng $\bar D$ trên cùng trạng thái DEV theo từng mô hình và tác vụ. Dung sai cho từng trung bình là mức lớn hơn giữa 10% độ lớn trung bình của ứng viên và ngưỡng tuyệt đối tương ứng 0,001 nat hoặc 0,00001 exposure. Dùng chung mốc so KL là prior confidence chưa phạt rủi ro cho đối chứng chính thức, đồng thời báo $D$ chính xác và KL so với $P_0$ và $P$. Kiểm tra lại trên quỹ đạo tự sinh theo pha. Nếu khớp thất bại, không quy riêng hiệu ứng cho vai trò token.

### 15.2. Tiêu chuẩn kết luận

Đối chiếu đầy đủ tên đối thủ, thứ hạng và ngưỡng trong [bảng quyết định A, B, C](04_PHASE_II_RESEARCH_LOCK.md). Mỗi mô hình phải tự đạt. Đề xuất mới không thay phiên bản đã khóa. Đặc biệt, phân biệt ba cấp bằng chứng.

- **A · Chất lượng.** InfChat tăng SVP và Distinct-K-valid so với thứ tự tất định, tăng SVP so với mốc nội bộ đã khóa với Holm $p<0.05$. CoverageQA tăng macro Recall@8 so với tất định, cận dưới CI ghép cặp 95% của chênh lệch accuracy ít nhất $-0.03$. Tuân thủ bộ ngắn ít nhất 0,85. Rep4 trung bình dưới 0,02 riêng InfChat và bộ ngắn.
- **B · Cơ chế.** Tăng equal-hit so với từng đối chứng chỉ phạt rủi ro và đối chứng nhiễu, giữ tiêu chuẩn accuracy với từng đối chứng, có fork hỗ trợ. Tăng khoảng cách ngữ nghĩa có điều kiện trên hỗ trợ chung so với mốc đã khóa và đối chứng nhiễu. Tách phần tăng do số câu hợp lệ. Họ kiểm định gồm 10 phép so sánh cho kết luận mạnh.
- **C · Cạnh tranh.** Vượt từng đối thủ trong danh sách đã khóa ở SVP và Recall@8, giữ A3 của giao thức accuracy. Nếu tuyên bố ưu thế thống kê dùng họ 18 kiểm định riêng theo khóa. Ký hiệu A3 của giao thức đánh giá khác giả thiết ổn định A3 trong tài liệu này.

Đánh giá theo prompt, trung bình seed bên trong prompt. Áp dụng bootstrap ghép cặp 5.000 lần, kiểm định đổi dấu hai phía 10.000 lần và hiệu chỉnh Holm theo từng họ quy định. Ngoài các cổng này, báo bảng thay đổi từng metric so với các phiên bản đã có trên cùng giao thức. Cận không thua kém 3 điểm phần trăm vẫn cho phép giảm điểm. Nếu yêu cầu giữ mọi metric theo ước lượng điểm, đánh dấu riêng mọi chiều giảm, kể cả khi đạt A.

### 15.3. Khi nào cần từ bỏ cách giải thích?

- Nếu $w$ thường dương nhưng $d$ gần 0 hoặc $\mathbb P(\mathcal E)$ quá nhỏ, lịch ghi không có đủ cơ hội để biến độ nhạy thành thay đổi đầu ra.
- Nếu $\widetilde V_{ab}$ tăng theo điểm nhưng $K_{g,F}$ và $K_{g,C}$ gần nhau, thay đổi dự đoán token chưa chuyển thành thay đổi nhóm.
- Nếu chỉ tăng số lượt đúng hoặc số câu hợp lệ, giới hạn kết luận ở tỷ lệ thành công. Nếu chỉ tăng phân nhánh bằng cách mất accuracy, chưa đạt yêu cầu.
- Nếu đối chứng ngẫu nhiên ghép cường độ hoặc thứ tự trái sang phải đạt cùng hiệu ứng, cần thu hẹp đóng góp về độ nhạy. Kết quả thiếu lực thống kê được báo là bất định.

Các câu DEV từng dùng để thiết kế không còn là xác nhận độc lập. Trước xác nhận cần khóa prompt mới ngoài Phase C, cấu hình chung, seed và phân tích. Không thay đổi tập kiểm thử hoặc đưa kết quả chưa có vào bài.

## 16. Phạm vi áp dụng và tài liệu đối chiếu

### 16.1. Các trường hợp biên phải kiểm tra

- **Hết vị trí hoặc $k=0$.** Tập rỗng, rủi ro bằng 0. Với $k=1$ chỉ sàn có thể hoạt động. Với $k=M$ tập duy nhất có xác suất 1.
- **Biên ở đầu hoặc toàn STOP.** Nếu $B=0$ thì không có cặp. Nếu $\ell_L=0$ thì sàn không nâng xác suất và không có hai ứng viên LEX. Các vị trí sau biên vẫn được xử lý theo lịch.
- **Không có STOP.** $D=\bar D=0$ trên mọi tập nếu mọi $e_i=0$. Thành phần trì hoãn vẫn có thể hoạt động. Phải kiểm tra riêng tác dụng khi có và khi không có cạnh tranh STOP.
- **Không có thay thế hoặc không có tín hiệu.** Nếu $C$ hay $F$ rỗng, $w=0$, $\beta=0$ hoặc $d_F>d_C$, trả về $P$. Khi $\eta=0$ và không trì hoãn, trả về chính xác $P_0$.
- **Cửa sổ suy biến.** Thứ tự ID đổi, cột hằng, xác suất bằng 0, hạng không đủ và $u$ gần xu hướng đều phải được xử lý như §§5–10. Không suy ra độc lập khi máy ước lượng tắt.

### 16.2. Vị trí trong nghiên cứu liên quan

[Jeon và cộng sự](https://arxiv.org/abs/2609.34509) phân tích thiên lệch khi chọn theo token vừa lấy. [Olausson và cộng sự](https://arxiv.org/abs/2604.09921) nghiên cứu làm mềm thứ tự theo confidence. Đây là động cơ cho chọn tập độc lập với mẫu và cho đối chứng có cùng cường độ ngẫu nhiên.

[Azangulov và cộng sự](https://openreview.net/pdf?id=XjcHRIu0iF) nghiên cứu kiểm tra độc lập có điều kiện khi sinh song song. [Kim và cộng sự](https://arxiv.org/abs/2603.12996) suy ra đồ thị phụ thuộc bằng attention. [Wu và Huang](https://arxiv.org/abs/2604.17068) dùng biến động dự đoán của từng vị trí theo thời gian. [Berrayana và cộng sự](https://arxiv.org/abs/2611.33823) nêu nguy cơ nhầm lợi ích của kiểm soát phụ thuộc với việc quay lại thứ tự trái sang phải.

Ở đây, câu hỏi cụ thể là liệu biến thiên **tương đối của hai ID ở một vị trí** dự báo được **tương phản phản thực tại một vị trí khác** và liệu dùng tín hiệu đó để đổi xác suất ghi chung có cải thiện độ phủ ở cùng số lượt đúng. Phạm vi này cần đối chứng trực tiếp trước khi khẳng định tính mới hoặc ưu thế.

### 16.3. Kết luận ở giai đoạn thiết kế

PCD cung cấp một phép can thiệp có thể phân tích được tại mỗi lịch sử. Chứng minh mạnh nhất về thuật toán là xác suất ghi trước tăng đúng $d$, cơ hội nội dung tại $L$ giữ nguyên qua bước trì hoãn và rủi ro một bước không tăng so với luật sau sàn. Câu hỏi khoa học quyết định là A3 có đúng đủ thường xuyên tại các lịch sử mà $d$ đáng kể hay không, và các lịch sử đó có dẫn đến thêm nhóm đúng ở cùng số hit hay không.
