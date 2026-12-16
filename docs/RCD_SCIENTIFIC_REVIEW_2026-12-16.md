# RCD có khôi phục được sự đa dạng giữa các đáp án đúng?

**Đánh giá ngày 16/12/2026** · Manuscript v3.4.3 · Commit `8eeab16` · Trước Stage II-F và Phase C

**Tóm tắt quyết định**

**Giữ RCD ở phiên bản hiện tại để kiểm chứng giả thuyết. Ưu tiên sửa và chạy thử F2 trước khi triển khai toàn bộ Stage II-F.** Giữ RAC(3,18) theo [quyết định Stage II-E](../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) và tiếp tục đóng tập test.

Phân tích lại CoverageQA cho thấy trên Dream, ngay cả khi đã loại bỏ việc lọc theo token vừa lấy mẫu, thay đổi thứ tự ghi vẫn có thể làm tăng sự đa dạng giữa các đáp án đúng. Tín hiệu yếu hơn trên LLaDA. Chưa có bằng chứng đủ mạnh để quy hiệu ứng này cho sự cạnh tranh giữa token nội dung và token kết thúc.

Ba việc cần làm trước khi diễn giải kết quả mới:

1. **Sửa lỗi chấm CoverageQA.** F2 đọc sai trường đáp án, khiến mọi câu trả lời đều bị chấm sai.
2. **Kiểm tra hai nhánh thực sự khác nhau về cơ hội ghi nội dung.** Với nhiều vị trí được ghi cùng lúc, hai nhánh hiện có thể có cùng giá trị A₁.
3. **Đo riêng tỷ lệ đúng và độ đa dạng giữa các đáp án đúng.** Chạy lại đối chứng chỉ phạt rủi ro và đối chứng đã hiệu chỉnh trên các seed mới.

## 1. Đánh giá độc lập và hướng nghiên cứu

> Sau khi loại bỏ thiên lệch do chọn vị trí dựa trên token vừa lấy mẫu, trong điều kiện nào thứ tự ghi vẫn hạn chế khả năng tiếp cận các đáp án đúng? Can thiệp theo vai trò token có khôi phục thêm nhóm đáp án mà vẫn bảo toàn độ chính xác không?

Giữ tiêu đề *Which Answers Remain Reachable? Confidence-Role Entanglement in Diffusion Language Models*. Đặt cơ chế ở trung tâm và dùng RCD để kiểm tra lời giải thích khoa học của Phase I.

### 1.1. Paper đã đủ mạnh cho ACL Main chưa?

**Chưa đủ bằng chứng để đánh giá ở mức Clear Accept.** Câu hỏi có giá trị nền tảng vì cùng một checkpoint có thể biểu đạt những tập đáp án khác nhau dưới các thuật toán suy luận khác nhau. Giá trị của nghiên cứu phụ thuộc vào khả năng giải thích tại sao một đáp án đúng trở nên khó tiếp cận trong ngân sách hữu hạn.

Bảng dưới ghi lại đánh giá định tính ban đầu của tác giả để đối chiếu với kết quả tương lai. Đây là nhận định chủ quan trước II-F và Phase C.

| Tiêu chí | Đánh giá ban đầu |
|---|---|
| Ý nghĩa vấn đề | 8,5/10 |
| Phát hiện thực nghiệm Phase I | 8/10 |
| Chiều sâu giải thích khoa học | 8/10 |
| Thiết kế toán học RCD | 8/10 |
| Tính mới phương pháp | 6,5/10 |
| Mức liên kết giữa vấn đề và phương pháp | 6/10 |
| Bằng chứng RCD giải quyết vấn đề gốc | Chưa đủ |

### 1.2. Phase I tạo nền tảng nào?

| Khám phá | Bằng chứng và giới hạn |
|---|---|
| D1 — Restricted Reachability | So sánh Base/Instruct ở cùng nhiệt độ cho thấy chênh lệch độ phủ đã xuất hiện ở Base. Khác biệt checkpoint vẫn là yếu tố gây nhiễu. |
| D2 — Stopping Trade-off | Can thiệp EOS có thể giảm câu rỗng nhưng làm hỏng câu trả lời ngắn. Loại EOS ở vị trí 0 vẫn để lại nguy cơ kết thúc ở các vị trí kế tiếp. |
| D3 — Confidence-Role Entanglement | Replay trên cùng canvas giúp tách lọc token khỏi thứ tự chọn vị trí. Tăng tỷ lệ ghi token xác suất thấp chưa xác nhận token đó dẫn đến đáp án đúng. |

### 1.3. Mục tiêu đã dịch chuyển ở đâu?

RAC kết hợp Gini ở cấp token với rủi ro biên. Gini cao cũng có thể đến từ biến thể cú pháp hoặc đáp án sai. Giai đoạn [SW-VCD](v3.4.3_sw_vcd_acl2027/SW_VCD_DRAFT_ARCHIVED.md) tập trung vào điều kiện để nội dung còn hiển thị. RCD bỏ utility Gini và đặt sàn cho cơ hội ghi lexical ở vị trí được chọn ngoài cùng bên trái. Mỗi bước làm rõ đại lượng mà policy kiểm soát, song khoảng cách tới danh tính đáp án cuối cùng vẫn còn.

Một thay đổi riêng ở cấp đánh giá là chuyển trọng tâm xác nhận sang INFINITY-CHAT SVP sau khi quan sát kết quả phát triển. Cần công khai lịch sử thay đổi, thời điểm khóa trước test và vai trò thứ cấp của CoverageQA. Tránh chọn lại tiêu chí theo kết quả thuận lợi.

| Thành phần | Quyết định đề xuất |
|---|---|
| Câu hỏi và Phase I | Giữ, giới hạn ngôn ngữ nhân quả theo thiết kế |
| Objective, solver và bốn định lý RCD | Tạm đóng băng, chưa thêm utility hay định lý mới |
| Stage II-F | Sửa chấm điểm, thiết kế fork và đối chứng trước khi chạy toàn bộ |
| RAC(3,18) và Phase C | Giữ incumbent, chưa mở test hoặc sửa đăng ký |

## 2. Phân tích lại Stage II-C

### 2.1. Hai câu trả lời đúng có thuộc hai nhóm khác nhau?

Dùng raw predictions từ [Stage II-C](../results/stage2_phase2c/PHASE2C_REPORT.md), 20 prompt CoverageQA validation trên mỗi model, hai seed 101 và 202, mỗi seed 8 lần sinh. Ba policy đều chọn vị trí độc lập với danh tính token vừa lấy mẫu.

Với mỗi prompt, gọi $n_g$ là số lần trả lời đúng thuộc nhóm $g$ và $n$ là tổng số lần đúng. Xác suất ước lượng để hai lượt đúng khác nhóm là

$$
\widehat D=1-\frac{\sum_g n_g(n_g-1)}{n(n-1)}.
$$

Gộp 16 lượt sinh rồi lấy trung bình theo prompt. Chỉ giữ prompt có ít nhất hai lượt đúng ở cả ba policy trong từng model.

| Model | Prompt đủ điều kiện | Strict TPP tất định | PL15 | RAC(3,18) |
|---|---:|---:|---:|---:|
| Dream | 14/20 | 19,74% | **35,91%** | 34,13% |
| LLaDA | 14/20 | 19,22% | 21,84% | **22,34%** |

Chênh lệch tính theo điểm phần trăm. Khoảng tin cậy 95% dùng bootstrap ghép cặp theo prompt, 20.000 lần lấy mẫu lại.

| Model | So sánh | Chênh lệch | Khoảng tin cậy 95% |
|---|---|---:|---:|
| Dream | PL15 − Strict TPP | +16,17 | [+3,74, +30,57] |
| Dream | RAC − Strict TPP | +14,39 | [+3,83, +27,23] |
| Dream | RAC − PL15 | −1,78 | [−5,74, +1,79] |
| LLaDA | PL15 − Strict TPP | +2,62 | [−3,79, +8,95] |
| LLaDA | RAC − Strict TPP | +3,12 | [−3,55, +10,15] |
| LLaDA | RAC − PL15 | +0,50 | [−2,67, +3,43] |

Khi tính riêng từng seed rồi giữ các prompt đủ điều kiện ở cả hai seed, Dream còn 12 prompt. PL15 vẫn cao hơn Strict TPP 13,49 điểm phần trăm, khoảng tin cậy [+0,62, +29,70].

**Giới hạn.** Đây là phân tích thăm dò trên validation nhỏ, chưa hiệu chỉnh nhiều phép so sánh. Điều kiện đủ hai lượt đúng phụ thuộc vào kết quả từng policy. Các con số chỉ mô tả tập prompt đủ điều kiện. Chưa có kết quả RCD trong bảng này.

### 2.2. Độ phủ ở cùng số lượt đúng

[Equal-Hit Rarefaction của Stage II-C](../results/stage2_phase2c/PHASE2C_REPORT.md#L59) lấy số lượt đúng nhỏ hơn của hai policy theo từng prompt và seed, rồi tính kỳ vọng số nhóm khác nhau bằng phân phối siêu bội. Bảng ghi tổng kỳ vọng trên các prompt, trung bình qua hai seed.

| Model | RAC | PL15 | RAC − PL15 |
|---|---:|---:|---:|
| Dream | 28,58 | 30,92 | −2,34 |
| LLaDA | 27,56 | 25,00 | +2,56 |

Trên LLaDA, RAC có thể tiếp cận thêm nhóm hiếm khi có nhiều lượt đúng dù xác suất hai lượt đúng khác nhóm thay đổi ít. Cần kiểm tra trực tiếp các nhóm được khôi phục trước khi kết luận. Hai bảng dùng ngân sách và tập prompt khác nhau.

### 2.3. Đọc kết quả theo từng model

Trên Dream, lợi ích quan sát rõ nhất xuất hiện khi chuyển từ thứ tự tất định sang PL15. Trên LLaDA, khoảng tin cậy rộng và các thước đo nhạy với những phần khác nhau của phân phối. Chưa thể kết luận hiệu ứng đồng nhất giữa hai model hoặc RAC tương đương PL15.

Ba cấu hình tương ứng với `b0_det`, `pair_pl15` và `m3_rac318` trong [launcher II-C](../scripts/run_phase2c_colab.py#L31). Để tái lập, ghép prediction theo ID prompt, dùng [matcher](../src/metrics/knowledge.py#L142) với trường answers và category, loại kết quả không khớp khi tính D, rồi bootstrap chênh lệch theo prompt với seed 42. Giữ cả các lượt sai khi tính accuracy và Recall@8 theo từng seed.

## 3. Vì sao lexical opportunity chưa đủ để giải thích mode recovery?

### 3.1. Hai vị trí có cùng lexical mass có thể mang lượng thông tin khác nhau

Một vị trí luôn sinh “The”. Vị trí còn lại sinh đều bốn tên thành phố. Cả hai đều có lexical mass bằng 1. Nếu chỉ ghi một vị trí, rủi ro bằng nhau và nhiệt độ xếp hạng là 0,15, prior ưu tiên vị trí đầu theo tỷ lệ $e^{(1-0.25)/0.15} \approx 148.4$. Ràng buộc cơ hội ghi đã được thỏa mãn.

Ví dụ này cho thấy giới hạn của bảo đảm toán học. Nó chưa dự đoán kết quả trên mô hình thật.

### 3.2. Thiếu cơ hội ghi và thời điểm RCD thực sự can thiệp

[Đặc tả H2](v3.4.3_sw_vcd_acl2027/RCD_METHOD_SPEC.md#L84) xét khoảng cách $A_*-\mathbb E_{P_\lambda}[A_1]$. [Solver](../src/rcd_sampler.py#L528) chỉ thay đổi policy khi

$$
\mathbb E_{P_\lambda}[A_1] < \eta A_*^2.
$$

Với $A_*=0.9$ và kỳ vọng ban đầu bằng 0,10, khoảng cách là 0,80. Mức sàn RCD-02 chỉ bằng 0,0162 và RCD-05 bằng 0,0405. Cả hai đều giữ nguyên policy CP15 + Risk.

Trong F0, báo cáo riêng khoảng cách tới cơ hội tối đa, phần thiếu so với mức sàn và độ lệch thực tế giữa RCD với CP15 + Risk. Đặc biệt cần biết bao nhiêu quỹ đạo từng kích hoạt ràng buộc và lần đầu kích hoạt xảy ra lúc nào. Nếu can thiệp quá yếu, kết quả âm chưa bác bỏ được cơ chế giả định.

### 3.3. RCD kiểm soát điều gì?

Với lịch sử cố định, $S$ là tập $k$ vị trí sẽ ghi, $m_i$ là độ tin cậy cao nhất tại vị trí $i$, $\ell_i$ là xác suất lexical và $B$ là biên kết thúc hiện tại. Đặt $A_1(S)=\mathbf 1\{\min S<B\}\ell_{\min S}$ và $A_*=\max_S A_1(S)$. Với $\bar R$ là xấp xỉ cộng của rủi ro mất nội dung bên phải, [bài toán RCD](v3.4.3_sw_vcd_acl2027/RCD_METHOD_SPEC.md#L94) là

$$
\min_Q D_{\rm KL}(Q\Vert P_\tau)+\lambda\mathbb E_Q[\bar R(S)]
\quad \text{s.t.}\quad \mathbb E_Q[A_1]\ge\eta A_*^2.
$$

$$
P_\tau(S)\propto\exp\left(\sum_{i\in S}m_i/\tau\right),\qquad
Q^*(S)\propto P_\tau(S)\exp[-\lambda\bar R(S)+\nu A_1(S)].
$$

Trong phản ví dụ ở §3.1, A có entropy 0 bit, B có entropy 2 bit. Với hai lựa chọn duy nhất, $P(A)=148.4/149.4\approx99.33\%$ và $P(B)\approx0.67\%$. Cả hai đều có $A_1=A_*=1$, nên $\nu=0$. Objective không phân biệt token cú pháp với token quyết định danh tính đáp án, đáp án phổ biến với đáp án hiếm, hay đúng với sai.

### 3.4. Giả định về tác động của ghi sớm

Ghi nội dung sớm có thể tránh câu rỗng, giảm trì hoãn do filler và giữ chỗ cho phương án khác. Ngược lại, token sớm cũng có thể khóa quỹ đạo vào đáp án phổ biến hoặc gây sai khi thiếu ngữ cảnh. Hiệu ứng có thể đổi dấu theo thời điểm và loại prompt.

Với $P_\lambda$ là CP15 + Risk, cần đo ba đại lượng riêng trên cùng lịch sử.

$$
D_t=A_*-\mathbb E_{P_\lambda}[A_1],\quad
b_t=[\eta A_*^2-\mathbb E_{P_\lambda}[A_1]]_+,\quad
I_t=\mathrm{TV}(Q^*,P_\lambda).
$$

$D_t$ đo khoảng cách tới mức tối đa, $b_t$ đo phần thiếu so với sàn và $I_t$ đo mức thay đổi phân phối hành động. Nếu $D_t$ lớn nhưng $I_t$ gần 0, phép thử có ít khả năng phân biệt tác động của sàn.

## 4. Các vấn đề cần xử lý trong Stage II-F

| Vấn đề | Hệ quả | Hành động đề xuất |
|---|---|---|
| [F2 đọc `answer_groups`](../scripts/run_stage2f_b200.py#L987) trong khi dữ liệu dùng `answers` | Mọi lượt CoverageQA bị chấm invalid | Đọc `answers`, báo lỗi nếu thiếu và kiểm thử bằng đáp án đúng đã biết |
| [F2 thêm vị trí chung](../src/phase2f_replay.py#L554) sau khi chọn cặp | Vị trí chung bên trái có thể triệt tiêu chênh lệch A₁ | Tính A₁ và exposure trên tập vị trí hoàn chỉnh |
| [F2 chỉ can thiệp ở bước đầu](../src/phase2f_replay.py#L478) | Có thể bỏ qua thời điểm RCD kích hoạt | Lấy thêm trạng thái kích hoạt lần đầu và trạng thái đối chứng không kích hoạt |
| [F2 chọn lại cặp theo draw](../src/phase2f_replay.py#L529) | Ước lượng hiệu ứng trung bình của nhiều hành động, khó suy ra phân phối cho một cặp cố định | Cố định history và cặp hành động, lấy nhiều continuation độc lập |
| [F3 mặc định](../scripts/run_stage2f_b200.py#L121) thiếu CP15 + Risk và Q_ctrl | Có thể vượt tiêu chí thay RAC mà chưa chứng minh H2c | Bổ sung hai đối chứng vào đánh giá cơ chế trên seed mới |

**Kiểm tra lỗi chấm điểm.** Cả 30 prompt dev và 20 prompt validation đều có `answers`, không có `answer_groups`. Với `covqa_012`, “Oxygen” khớp nhóm 4 qua `answers` nhưng trả về `None` qua đường chấm hiện tại. Colab và B200 dùng chung hàm. Nếu đã chạy và lưu text, có thể chấm lại.

**Ví dụ về vị trí chung.** Với hai tập vị trí {2, 10} và {2, 30} cùng nằm trước boundary, A₁ ở cả hai nhánh đều bằng lexical mass tại vị trí 2. Khác biệt giữa vị trí 10 và 30 không tạo ra khác biệt về A₁.

**Chi tiết kiểm tra trước khi chạy.** Bản sửa chấm điểm ở lần review trước mới qua kiểm tra cú pháp và khả năng áp dụng patch. Cần kiểm thử đường chấm thực tế với một đáp án đúng, một đáp án sai và một record thiếu nhãn. Khi thiếu nhãn phải báo lỗi thay vì gán sai.

Trong fork cơ hội ghi, [bộ chọn cặp](../src/phase2f_replay.py#L504) lọc $\ell_+>0.25$, $\ell_-<0.10$ và $|r_+-r_-|\le0.15$. Với LLaDA ghi hai vị trí ngay bước đầu, cần lưu toàn bộ tập vị trí, độ lệch A₁, rủi ro và confidence sau khi thêm vị trí chung. Đếm riêng các cặp có chênh lệch bằng 0 hoặc đảo dấu.

Chọn lại cặp mỗi lượt vẫn cho phép ước lượng hiệu ứng trung bình của quy tắc chọn cặp. Để ước lượng phân phối cho hành động cụ thể, cần nhiều lần tiếp diễn từ chính cặp đó. Đây là hai câu hỏi khác nhau.

## 5. Hai cơ chế hạn chế khả năng tiếp cận đáp án

**Bottleneck I — Token-selection distortion.** LCR lấy mẫu ứng viên rồi ưu tiên vị trí có token vừa lấy mẫu đạt xác suất cao. Ở cùng lịch sử, cơ chế này có thể loại token hiếm. Strict TPP chọn vị trí dựa trên phân phối dự đoán, độc lập với token vừa lấy mẫu.

**Bottleneck II — Role-dependent reachability restriction.** Ngay cả với Strict TPP, nhiều vị trí có EOS xác suất cao có thể chiếm ngân sách ghi, trì hoãn nội dung hoặc làm nội dung bên phải biến mất khỏi đầu ra. Hệ quả lên nhóm đáp án cuối cùng vẫn là giả thuyết.

| Giả thuyết | Bằng chứng hiện tại |
|---|---|
| H1. Xếp hạng theo token vừa lấy mẫu làm biến dạng phân phối token được ghi | Có bằng chứng mạnh từ [matched-state replay](v3.4.3_sw_vcd_acl2027/09_STAGE1_PREMETHOD_CLOSURE_REPORT.md#L49) |
| H2a. Sau Strict TPP, thứ tự ghi vẫn ảnh hưởng đến mức tập trung của các đáp án đúng | Có tín hiệu trên Dream |
| H2b. Cạnh tranh giữa nội dung và token kết thúc góp phần gây ra mức tập trung còn lại | Chưa xác lập |
| H2c. Can thiệp vào cạnh tranh này khôi phục thêm nhóm đáp án ở cùng số lượt đúng | Chưa xác lập |
| H3. Kiểm soát rủi ro kết thúc sớm giúp tăng tỷ lệ đầu ra có nội dung | Có tín hiệu từ RAC, cần kiểm tra riêng RCD |

H2b và H2c là hai bước còn thiếu. Mỗi bước cần bằng chứng riêng.

H1 không suy ra H2a. H2a có thể xuất phát từ phụ thuộc ngữ cảnh giữa các token lexical, kể cả khi không có EOS. H2b cũng chưa bảo đảm sàn hiện tại đủ mạnh để đạt H2c. Tách các giả thuyết giúp phân biệt sai cơ chế, can thiệp quá yếu và thiếu độ chính xác thống kê.

## 6. Liên kết hành động ghi với nhóm đáp án cuối cùng

### 6.1. Yield và mode recovery

Với tỷ lệ đúng $a$ và phân phối nhóm có điều kiện $\pi(g)$, số nhóm đúng khác nhau kỳ vọng sau $K$ lượt độc lập trên một prompt là

$$
\mathbb E[N(K)] = \sum_g [1-(1-a\pi(g))^K].
$$

Cả tỷ lệ đúng lẫn phân phối giữa các nhóm đúng đều có thể làm tăng độ phủ. Trên INFINITY-CHAT, SVP cũng có thể tăng chỉ nhờ xác suất cả hai đầu ra hợp lệ tăng. Tính tích theo từng prompt trước khi lấy trung bình. Chất lượng đầu ra theo bộ lọc InfChat và độ đúng factual của CoverageQA là hai khái niệm riêng.

Cụ thể, $a=P(V=1)$, $\pi(g)=P(G=g\mid V=1)$ và $p_g=a\pi(g)$. Xác suất gặp nhóm $g$ ít nhất một lần bằng $1-(1-p_g)^K$. Cộng các chỉ báo theo nhóm cho công thức trên. Ví dụ giả định với 5 nhóm, $a=0.7$, $\pi=(0.65,0.0875,0.0875,0.0875,0.0875)$ và $K=8$ cho khoảng 2,58 nhóm. Nếu giữ nguyên tỷ lệ đúng và phân bố đều, kỳ vọng đạt khoảng 3,50 nhóm.

Với mỗi prompt $q$ trên InfChat, đặt $b_q=P(V=V'=1)$ và $d_q=\mathbb E[d(Y,Y')\mid V=V'=1]$. Khi cả hai đại lượng có thể ước lượng, $\mathrm{SVP}_q=b_qd_q$.

| Ví dụ giả định | Cặp hợp lệ | Độ khác biệt có điều kiện | SVP |
|---|---:|---:|---:|
| Baseline | 0,70 | 0,20 | 0,14 |
| Policy mới | 0,80 | 0,20 | 0,16 |

Toàn bộ mức tăng 0,02 ở đây đến từ yield. Trong [II-C trên Dream](../results/stage2_phase2c/PHASE2C_REPORT.md#L29), gộp ba seed kể cả seed chọn cấu hình, RAC so với PL15 tăng Clean khoảng 5,4 điểm phần trăm, trong khi conditional dissimilarity giảm từ 0,2071 xuống 0,1964. Các trung bình này có thể dựa trên tập prompt đủ điều kiện khác nhau. Không nhân hai trung bình toàn bộ tập để phân rã SVP.

### 6.2. Giá trị của một hành động đối với đáp án mới

Cố định prompt, lịch sử $H_t$, policy tiếp diễn và tập nhóm đã gặp $\mathcal G_{\rm ref}$ từ các lượt tham chiếu độc lập. Đặt $V=1$ khi trả lời đúng và $G$ là nhóm tương ứng. Với hai tập vị trí $S^+$ và $S^-$, định nghĩa

$$
U_{\rm new}(H_t,S)=P(V=1,G\notin\mathcal G_{\rm ref}\mid H_t,S),
$$

$$
a_S=P(V=1\mid H_t,S),\qquad
U_{\rm cond}(H_t,S)=P(G\notin\mathcal G_{\rm ref}\mid V=1,H_t,S).
$$

Khi $a_S>0$, ta có $U_{\rm new}=a_S U_{\rm cond}$. Lấy hiệu nhánh cộng trừ nhánh trừ cho từng đại lượng.

$$
\Delta U_{\rm new}=U_{\rm new}^+-U_{\rm new}^-,\quad
\Delta a=a_+-a_-,\quad
\Delta U_{\rm cond}=U_{\rm cond}^+-U_{\rm cond}^-.
$$

Khóa trước policy và ngân sách tham chiếu. Dùng cùng tập tham chiếu cho hai nhánh. Có thể chia dữ liệu thành các phần luân phiên làm tham chiếu và đánh giá, tránh dùng chính mẫu đang chấm làm tham chiếu. Nhãn đúng chỉ dùng lúc đánh giá. Một nhóm mới so với tập tham chiếu hữu hạn vẫn có thể là nhóm phổ biến mà tập đó tình cờ bỏ sót.

### 6.3. Cách đọc kết quả fork

Giả sử đã xác nhận $\Delta A_1>0$. Dấu ≈ chỉ dùng khi sai số đủ nhỏ so với ngưỡng thực tiễn định trước. Nếu khoảng tin cậy rộng, ghi chưa kết luận.

| Δ tỷ lệ đúng | Δ novelty trong đáp án đúng | Diễn giải |
|---|---|---|
| Tăng | Tăng | Hỗ trợ cả yield và mode recovery |
| Tăng | ≈ 0 | Lợi ích chủ yếu từ yield |
| ≈ 0 | Tăng | Bằng chứng trực tiếp hơn cho mode recovery |
| Tăng | Giảm | Đúng nhiều hơn nhưng ít vượt ra ngoài tập tham chiếu |
| Giảm | Tăng | Đánh đổi exploration và độ chính xác, kiểm tra ΔU_new |
| ≈ 0 | ≈ 0 | Proxy có thể yếu tại các trạng thái đã thử |

Điều kiện đúng phụ thuộc vào can thiệp nên thành phần các lượt đúng có thể thay đổi giữa nhánh. Báo cáo cả ΔU_new vô điều kiện. Khi không có lượt đúng, U_cond không xác định. Khi có dưới hai lượt đúng, không ước lượng D. Đối chiếu thêm rarefaction và độ phủ@K trước khi kết luận về toàn bộ phân phối.

## 7. Định vị trước các nghiên cứu liên quan

- [Low-Confidence Remasking Traps Flexibility](https://arxiv.org/abs/2609.34509) đã phân tích LCR filtering, TPP và EGI.
- [Who Gets Unmasked?](https://arxiv.org/abs/2610.24795) đã tách niềm tin mô hình khỏi thiên lệch do sampler.
- [A Tale of Two Temperatures](https://arxiv.org/abs/2604.09921) đã nghiên cứu thứ tự chọn vị trí và mức độ khám phá.
- [Lost in the Canvas](https://arxiv.org/abs/2612.16437) đã phân tích kết thúc sớm và lặp nội dung ở global và block diffusion.

Khoảng trống đáng theo đuổi là xác định **khi nào cạnh tranh giữa nội dung và biên kết thúc làm mất nhóm đáp án đúng sau khi đã loại bỏ token filtering**. Bốn công trình trên chưa tạo thành một khảo sát novelty toàn diện.

### 7.1. Giá trị toán học và tính mới khoa học

| Thành phần | Giá trị và giới hạn của đóng góp |
|---|---|
| Conditional-Poisson prior | Hỗ trợ lấy mẫu tập có kích thước cố định. Bản thân phân phối đã quen thuộc. |
| Ordinary-KL projection và exponential tilting | Cho nghiệm can thiệp tối thiểu theo mục tiêu đã chọn. Không bảo đảm tối ưu độ phủ ngữ nghĩa. |
| Suffix dynamic programming | Giải hiệu quả cho nhiều giá trị k. Cần báo cáo độ chính xác số và thời gian thực. |
| Sàn bình phương | Giảm can thiệp khi cơ hội tối đa nhỏ. Cần so với sàn tuyến tính và đo tỷ lệ kích hoạt. |
| Rủi ro biên và ràng buộc vai trò | Có tiềm năng khác biệt nếu giải thích được phần mất nhóm đáp án còn lại sau TPP và vượt đối chứng. |

Điểm giao với TPP quan trọng nhất là kết quả khôi phục diversity trong setting của họ. Paper nên xác định điều kiện mà TPP còn hạn chế ở bài toán nhiều đáp án đúng. Với SRD, đối chiếu hiệu quả khi kiểm soát độ dài canvas và ngân sách suy luận. Cần đánh giá lần lượt token được ghi, vai trò được ưu tiên, nội dung còn hiển thị và nhóm đáp án cuối cùng. Bốn định lý cùng hỗ trợ một đóng góp phương pháp.

## 8. Thực nghiệm ưu tiên

### 8.1. F0 — Đo mức can thiệp thực tế

Replay Dream và LLaDA trên cùng logits và lịch ghi. So sánh RCD-02 và RCD-05 theo tỷ lệ bước và tỷ lệ quỹ đạo kích hoạt, thời điểm đầu tiên, D, b, TV, sai số exposure cộng so với chính xác và chênh lệch giữa cơ hội ghi bất kỳ với A₁. Phân tầng theo task, giai đoạn, số vị trí còn hiển thị và kích thước tập đáp án. Dùng thời điểm token quyết định đáp án được ghi như chỉ báo hậu kiểm, tránh chọn mẫu theo kết quả sau can thiệp.

Nếu hai cấu hình gần trùng risk-only, báo cáo mức phân tách thực tế trước khi chi ngân sách lớn. Không dùng kết quả âm của phép thử yếu để bác bỏ H2b.

### 8.2. F1 — Phân tích đóng góp từng thành phần

Giữ các so sánh LCR → Strict TPP → PL15 → CP15 → CP15 + Risk → RCD. Đo riêng đóng góp của thứ tự ngẫu nhiên, thay đổi prior, phạt rủi ro và mức sàn cơ hội ghi. So sánh thêm với RAC và Q_ctrl. Báo cáo sai lệch còn lại sau khi hiệu chỉnh KL và exposure trên dev.

| So sánh | Câu hỏi |
|---|---|
| LCR → Strict TPP tất định | Loại lọc theo token có cải thiện độ phủ? |
| Strict TPP → PL15 | Thứ tự ngẫu nhiên còn giúp sau khi bỏ lọc? |
| PL15 → CP15 | Đổi họ phân phối chọn vị trí ảnh hưởng bao nhiêu? |
| CP15 → CP15 + Risk | Phạt rủi ro biên cải thiện yield hay cả độ phủ? |
| CP15 + Risk → RCD | Sàn cơ hội ghi có lợi ích tăng thêm? |
| Q_ctrl → RCD | Ràng buộc vai trò còn tác dụng khi mức thay đổi và exposure tương đương? |
| RAC → RCD | Có lý do thay incumbent? |
| EGI, TLC, SRD so với RCD | So sánh chất lượng, độ phủ, độ dài, lặp và chi phí |

LCR và SRD là đối chứng đề xuất nếu chưa có cấu hình tương thích. Det trong F1 là Strict TPP tất định. Giữ cố định trọng số, cách lấy mẫu token, canvas, lịch ghi và số lần forward khi có thể. Công khai sai khác ngân sách nếu baseline cần cấu hình riêng.

Theo [đặc tả đối chứng](v3.4.3_sw_vcd_acl2027/RCD_METHOD_SPEC.md#L213),

$
Q_{\rm ctrl}(S)\propto\exp\left(\frac{\sum_{i\in S}m_i}{\tau'}-\lambda'\bar R(S)\right).
$

Chọn hai tham số trên dev để khớp trung bình KL so với CP15 và kỳ vọng exposure của RCD, rồi khóa trước đánh giá. Báo cáo mất cân bằng còn lại cả toàn cục lẫn ở trạng thái kích hoạt. Khớp hai trung bình không loại được mọi khác biệt về thứ tự và vị trí.

### 8.3. F2 — Kiểm tra tác động lên nhóm đáp án

1. Lấy cùng một lịch sử sinh tại thời điểm ràng buộc kích hoạt lần đầu. Bổ sung trạng thái không kích hoạt để đối chứng.
2. So trực tiếp RCD với CP15 + Risk. Với các cặp hành động ép buộc, giữ cùng ngân sách ghi và ghép gần nhất có thể về exposure, confidence và vị trí. Ghi lại chênh lệch thực tế.
3. Cố định từng cặp hành động. Sinh nhiều continuation độc lập với cùng policy tiếp diễn. Có thể dùng chung nguồn ngẫu nhiên giữa hai nhánh trong mỗi lần lặp.
4. Đo tỷ lệ đúng, xác suất hai đáp án đúng khác nhóm và xác suất sinh đáp án đúng ngoài tập nhóm tham chiếu. Dùng cùng tập tham chiếu độc lập cho cả hai nhánh.
5. Báo cáo số prompt đủ điều kiện. Để trống đại lượng có điều kiện khi thiếu lượt đúng. Lấy prompt làm đơn vị suy luận.

Can thiệp ngẫu nhiên cho phép đánh giá tác động của hành động. Việc quy toàn bộ tác động cho lexical opportunity còn phụ thuộc vào mức cân bằng của các yếu tố cùng thay đổi.

| Lịch sử lấy mẫu | Mục tiêu |
|---|---|
| Canvas ban đầu | Tách hiệu ứng khởi tạo |
| Trước biên đầu tiên | Quan sát cạnh tranh sớm |
| Lần đầu sàn kích hoạt | Đo can thiệp mà RCD thực sự thực hiện |
| Đã có biên nhưng còn mask hiển thị | Đo khả năng khôi phục sau khi có biên |
| Trạng thái tương đồng không kích hoạt | Đối chứng âm cho hiệu ứng của sàn |

Khi ngân sách hạn chế, ưu tiên hai nhóm kích hoạt lần đầu và đối chứng âm. Phân biệt thử nghiệm chọn hành động theo hai policy với thử nghiệm ép cặp hành động. Ở đối chứng âm, RCD và risk-only phải cho cùng phân phối trên cùng lịch sử. Các fork về hàng xóm trái và EOS xa vẫn là chẩn đoán bổ trợ.

### 8.4. F3 — Kiểm tra độ ổn định trên seed mới

Ưu tiên CoverageQA trên Dream và LLaDA với hai đối chứng còn thiếu. Seed mới giúp đánh giá biến động lấy mẫu trên các prompt đã dùng. Xác nhận trên prompt độc lập vẫn thuộc Phase C.

Dùng seed 404 và 505 theo mặc định. Giữ đánh giá chuyển giao block trên SDAR và LLaDA2.0-mini, kiểm tra độ dài gần bội số 32, EOS theo block và chi phí khi giảm NFE với k xấp xỉ 4 hoặc 8. Xếp các phép thử mở rộng sau đối chứng cơ chế nếu thiếu tài nguyên.

| Bốn thực nghiệm P0 | Nơi thực hiện | Kết quả quyết định |
|---|---|---|
| Residual collapse | F1 | Độ tập trung còn thay đổi sau Strict TPP |
| Role starvation và answer modes | F0, F2 | Tác động lên đáp án đúng ngoài tập tham chiếu |
| Yield và mode recovery | F1–F3 | Accuracy, D, rarefaction, SVP và thành phần của SVP |
| Mechanism-matched control | Hiệu chỉnh F0, kiểm tra F1 và F3 | So với risk-only và Q_ctrl sau khi khóa |

## 9. Hai quyết định cần tách riêng

### 9.1. Gate A — Có thay RAC trong Phase C?

Theo [analyzer F3](../scripts/analyze_stage2f.py#L471), cần đủ dữ liệu cho Dream và LLaDA, các seed dự kiến và K=8 ở hai task chính. Thiếu dữ liệu được ghi INCOMPLETE. Kiểm tra trên từng họ model sau khi lấy trung bình các seed theo prompt.

- InfChat có SVP và số cụm hợp lệ cao hơn Det. SVP cao hơn M3 với kiểm định hoán vị ghép cặp và hiệu chỉnh Holm ở mức 0,05.
- CoverageQA có Recall@8 cao hơn Det, cận dưới khoảng tin cậy 95% của chênh lệch accuracy đạt ít nhất −0,03. Báo cáo riêng các prompt có tối đa 5, từ 6 đến 15 và trên 15 nhóm đúng.
- Short32 compliance đạt ít nhất 0,85. Rep4 dưới 2% trên InfChat và bộ câu ngắn.

Clean Rate vẫn cần báo cáo. Biên −0,05 của Clean thuộc [đăng ký Phase C cho M3](../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md), không phải điều kiện độc lập trong hàm xét F3 hiện tại. Phase C dự kiến 50 prompt InfChat chính, 95 CoverageQA thứ cấp và 30 câu ngắn kiểm tra tuân thủ. Đạt F3 cho phép xem xét sửa freeze theo thủ tục.

### 9.2. Gate B — Có đủ căn cứ nói RCD khôi phục nhóm đáp án?

Đây là đề xuất khoa học. Trước khi xem dữ liệu mới, xác định contrast chính, mức hiệu ứng có ý nghĩa, sai lệch matching chấp nhận được, cách xử lý thiếu hit và hiệu chỉnh nhiều phép thử.

1. Tái lập phần tập trung còn lại sau TPP trên từng model.
2. Xác nhận policy thay đổi tại thời điểm có thể tác động lên câu trả lời.
3. Kiểm tra kết quả fork ở cấp nhóm đáp án và báo cáo cả tỷ lệ đúng.
4. So với risk-only và Q_ctrl trên độ phủ cùng số lượt đúng, kiểm tra mức cân bằng và độ chính xác.
5. Giới hạn kết luận theo model và task nếu bằng chứng không đồng nhất. Kết quả thiếu lực thống kê không chứng minh tương đương.

**Quyết định thay RAC** tiếp tục theo [tiêu chí đã khóa](v3.4.3_sw_vcd_acl2027/RCD_METHOD_SPEC.md#L229). **Quyết định về mức độ khẳng định khoa học** cần dựa thêm vào kết quả fork, độ phủ ở cùng số lượt đúng và hai đối chứng cơ chế. Chốt cách diễn giải trước khi xem kết quả mới.

| Đủ tiêu chí thay RAC | Đủ bằng chứng cơ chế | Cách trình bày |
|---|---|---|
| Có | Có | RCD là can thiệp được hỗ trợ bởi bằng chứng về cơ chế |
| Có | Chưa | Báo cáo lợi ích sử dụng, giới hạn kết luận về khôi phục nhóm đáp án |
| Không | Có | Dùng RCD như công cụ kiểm tra cơ chế, giữ RAC theo freeze |
| Không | Chưa | Giữ RAC, thu hẹp H2 và phân biệt thiếu bằng chứng với bằng chứng bác bỏ |

## 10. Điều chỉnh manuscript và dự kiến phản biện

Trong [manuscript](v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.2_DRAFT.md#L16), dùng so sánh Base/Instruct để mô tả hiện tượng trước post-training. Dùng can thiệp giữ nguyên trọng số để đánh giá phần thay đổi do decoder. Entropy token cao chưa đủ chứng minh mô hình có nhiều đáp án đúng tiềm ẩn.

### 10.1. Bố cục đề xuất

| Phần | Nội dung chính |
|---|---|
| §1 Introduction | Vì sao bất định dự đoán chưa bảo đảm đa dạng đáp án thực tế? |
| §2 Related Work | Lọc token, thứ tự ghi, stopping và homogenization |
| §3 Formalization | Commitment kernel, tỷ lệ đúng, phân phối nhóm và ngân sách K |
| §4 Mechanistic Discoveries | D1–D3, phần còn lại sau TPP và các giả thuyết cạnh tranh |
| §5 RCD | Can thiệp tối thiểu, phạm vi bốn định lý và phản ví dụ |
| §6 Experiments | Fork, độ phủ, đối chứng cơ chế và baseline ngoài |
| §7 Discussion | Trường hợp thất bại, giới hạn giữa các model và khả năng khái quát |

- **C1 — Hiện tượng.** Đo khả năng tiếp cận các nhóm đáp án đúng trong ngân sách cố định trên từng checkpoint.
- **C2 — Cơ chế.** Tách biến dạng do lọc token khỏi hạn chế còn lại sau khi bỏ lọc. Chỉ quy nguyên nhân cho cạnh tranh vai trò ở nơi có bằng chứng.
- **C3 — Can thiệp.** Thiết kế RCD để kiểm tra và giảm hạn chế đó. Báo cáo cả trường hợp sàn không kích hoạt hoặc chỉ cải thiện yield.

Có thể cân nhắc *Beyond Token Sampling: How Commitment Policies Restrict Answer Reachability in Diffusion Language Models* nếu F2 xác nhận cơ chế. Chủ đề phù hợp để thảo luận trong [Special Theme của ACL 2027](https://2027.aclweb.org/calls/main/).

### 10.2. Simulated ACL Review

Các điểm sau ghi lại kịch bản do tác giả đưa ra để nhận diện rủi ro trước II-F. Đây là mô phỏng chủ quan, không đại diện cho điểm reviewer, thang chấm chính thức hoặc xác suất được nhận.

| Ý nghĩa | Tính mới | Độ vững bằng chứng | Phương pháp | Mức hấp dẫn | Tổng thể |
|---|---|---|---|---|---|
| 4,5/5 | 3,5/5 | 3/5 | 4/5 | 3,5/5 | 3/5 — Borderline / Findings potential |

| Phản biện | Cách trả lời bằng bằng chứng |
|---|---|
| W1. Trùng lặp với công trình đồng thời | Chỉ ra điều kiện giới hạn của TPP và kiểm tra với EGI, TLC, SRD |
| **W2. Khoảng cách giữa lexical opportunity và valid modes** | Ưu tiên fork trên cùng history, kiểm tra ΔA₁ và ΔU_new, đối chiếu risk-only và Q_ctrl |
| W3. SVP tăng do ít đầu ra hỏng | Báo cáo từng thành phần theo prompt, độ phủ cùng số hit và conditional diversity |

| Kịch bản giả định sau II-F và Phase C | Khoảng điểm mô phỏng |
|---|---:|
| Chỉ cải thiện Clean và chiều dài | 2,5–3 |
| Tăng SVP nhưng conditional diversity không tăng | 3–3,5 |
| Tăng factual reachability và conditional diversity, giữ accuracy | 3,5–4 |
| Có bằng chứng nhân quả và vượt đối chứng đã ghép cùng baseline ngoài | 4–4,5 |

## 11. Trạng thái bằng chứng

### CONFIRMED — Đã kiểm tra

M3 RAC(3,18) vẫn được khóa. Đã tái hiện lỗi schema F2, kiểm tra hai đối chứng thiếu trong F3 mặc định và tái lập bảng rarefaction II-C. Chưa có kết luận xác nhận RCD vượt baseline.

### EXPLORATORY — Thăm dò

Dream có tín hiệu về thứ tự ghi sau Strict TPP. LLaDA có kết quả khác nhau giữa rarefaction và diversity theo cặp. Chưa thấy lợi ích nhất quán của RAC so với PL15 ở thước đo theo cặp.

### FAILED / INCOMPLETE — Chưa hoàn tất

Tại thời điểm review, thư mục Stage II-F trong workspace chưa có kết quả. Đánh giá RCD mới ở mức kiểm tra giao thức và một phần implementation (R0–R1). Các số liệu ở mục 2 thuộc Stage II-C. Chưa có kết quả xác nhận trên tập test.

### HIGHEST VERIFIED RUNG — Mức kiểm tra cao nhất

Review này đối chiếu giao thức và kiểm tra tĩnh một phần ở mức R0–R1. Chưa xác minh chạy thử launcher thực R4, pilot dữ liệu thật R5 hay nghiên cứu đầy đủ R6 cho RCD. Thiếu kết quả khác với thất bại khoa học.

### EVIDENCE GAPS — Khoảng trống

Chưa biết sàn tác động lên bao nhiêu history liên quan, liệu tác động có lan tới nhóm đáp án cuối cùng và liệu lợi ích có còn sau đối chứng. Không suy rộng từ Dream sang các kiến trúc khác.

### RECOMMENDED NEXT — Ưu tiên

**Bước tiếp theo có giá trị nhất là chạy pilot F2 sau khi sửa chấm điểm và kiểm tra chênh lệch A₁ thực tế.** Nếu F2 chỉ cải thiện tỷ lệ hợp lệ, giới hạn kết luận ở hiệu ứng đó. Nếu F2 khôi phục thêm nhóm đúng với độ chính xác được bảo toàn, đưa so sánh với CP15 + Risk và Q_ctrl vào kết quả chính. Mục tiêu là R5 sau khi kiểm tra đường chạy thực tế và nhãn chấm.

## 12. Kết luận và phân bổ công việc

Từ mốc đánh giá 16/12/2026 đến [hạn ARR 04/01/2027](https://2027.aclweb.org/) còn 19 ngày theo lịch. Tỷ trọng dưới đây là đề xuất phân bổ công sức, chưa quy đổi thành GPU giờ.

| Công việc | Tỷ trọng | Sản phẩm cần có |
|---|---:|---|
| Xác minh cơ chế và bằng chứng nhân quả | 40% | F0 và F2 có kiểm tra treatment, nhãn và kết quả cấp nhóm |
| RCD và đối chứng | 25% | Risk-only, Q_ctrl, sai lệch còn lại và độ phủ |
| Đánh giá xác nhận | 20% | Chỉ chạy khi đã khóa phương pháp và giao thức |
| Viết paper | 10% | C1–C3, kết quả âm và giới hạn |
| Phát triển toán học | 5% | Kiểm tra giả định và bảo đảm hiện có |

**Quyết định của đồng tác giả.** Chưa bắt đầu RAC v2 hay RCD v2. Nếu cơ chế được xác nhận nhưng RCD không đạt tiêu chí thay thế, giữ RAC và trình bày RCD như phép thử chẩn đoán. Nếu chỉ tăng yield, báo cáo đúng lợi ích đó. Nếu bằng chứng cho thấy sàn thực sự khôi phục nhóm đáp án đúng và vượt đối chứng, RCD trở thành hệ quả tự nhiên của câu chuyện khoa học.

Giả thuyết trung tâm cần kiểm chứng là ngay cả khi đã bỏ lọc theo token vừa lấy mẫu, cạnh tranh giữa tiến trình ghi nội dung và biên kết thúc vẫn có thể hạn chế tập đáp án đúng tiếp cận được trong ngân sách hữu hạn.

**Đối chiếu 11 nhóm concern ban đầu**

| Concern | Mục trong tài liệu |
|---|---|
| 1. Đánh giá tổng quan | §1, §10 |
| 2. Câu chuyện khoa học và Phase I | §1, §5 |
| 3. Áp lực từ related work | §7 |
| 4. Dịch chuyển mục tiêu và primary endpoint | §1, §3, §6, §9 |
| 5. Novelty của RCD và giới hạn định lý | §3, §7 |
| 6. Hai bottleneck | §5 |
| 7. Bốn thực nghiệm quyết định | §2, §4, §6, §8 |
| 8. Bố cục, đóng góp và tiêu đề | §1, §10 |
| 9. Reviewer giả lập và W1–W3 | §10 |
| 10. Thời gian, nguồn lực và quy tắc quyết định | §9, §12 |
| 11. Kết luận và giới hạn bằng chứng | §11–§12 |
