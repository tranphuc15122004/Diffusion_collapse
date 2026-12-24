# OpenFirst · Cách hoàn thiện sau phản biện với Claude Research

Ngày 24/12/2026. Tài liệu ghi nhận trao đổi trực tiếp với phiên Research trong dự án Diffusion_collapse. Đối chiếu mã mới trong [openfirst.py](../pool/lfcode/openfirst.py), [run_first.py](../pool/lfcode/run_first.py) và [first_check.py](../pool/lfcode/first_check.py). Các suy luận toán và ví dụ kiểm tra do Codex bổ sung.

**Phân biệt kết quả.** [Bảng DEV50 trước](Phản%20biện%20OpenFirst%20với%20Opus%205.6.md) dùng FTL với tối đa 8 ứng viên, một cách tự chấm và số mũ 1,5. Nó là bằng chứng để chọn hướng. Bản mới có bảng xác định trước khi sinh, tới 16 ứng viên, ba cách tự chấm và lịch sinh thay đổi theo chi phí. Phải đánh giá bản này riêng.

## Kết luận khi đối chiếu mã

**Giữ đúng khóa gốc.** LFstart2 là mốc để phát triển tiếp trong nhánh chỉ đổi thứ tự. M3 vẫn là mốc đóng băng. Chưa có bằng chứng để thay nó. Đọc [phương án thử và bằng chứng](#phương-án-giữ-nguyên-khóa-phase-ii) bên dưới. Các phương pháp nhìn danh tính token vừa rút khi chọn ô, kể cả kiểu chọn theo xác suất token mẫu của DAEDAL, chỉ phù hợp làm đối chứng bên ngoài khóa này.

**Giữ OpenFirst cho phạm vi mở rộng.** Từ phản biện tới mã triển khai, hai bên đã cùng xử lý bốn điểm sau.

1. Lập bảng từ prompt trước tám bản nháp. Mỗi bản nháp dùng một biến ngẫu nhiên riêng. Không lấy phản hồi từ bản nháp khác để quyết định chấm tiếp.
2. Giữ token STOP nếu luật tham chiếu tại ô 0 đã rút STOP. Chỉ thay nội dung khi không dừng. Xác suất STOP tức thời được giữ trên cùng canvas giải mã. Xác suất độ dài câu và STOP về sau vẫn có thể thay đổi. Khi có bảng, runner kiểm tra vị trí 0 được ghi ngay bước đầu và trùng token đã log. Ưu tiên +32 vẫn là luật mềm, nên nếu có vi phạm phải báo lỗi thay vì lọc lượt đó.
3. Dùng `beta0` để cô lập hiệu ứng điểm tự chấm. Với nhánh đóng, phiên bản đang xét dùng T=4, β=2,5, các log-odds được chặn trong [−6,9, 6,9]. Với nhánh mở, giữ tám lựa chọn, mặc định T=1 và không dùng điểm Yes. Đây là tham số thăm dò, chưa chứng minh tối ưu.
4. Đếm số lần gọi, số hàng và số token bằng hook trong [runner](../pool/lfcode/run_first.py#L90). [Bảng paper mới](../pool/lfcode/paper_tables.py#L73) tính EH theo giao các seed cùng câu. Kiểm tra đủ tập seed bắt buộc là bước riêng vì giao không rỗng vẫn có thể bị thiếu seed. [Hàm báo cáo cũ](../pool/lfcode/final_report.py#L34) còn ghép chéo nếu gọi trực tiếp.

Bản mở rộng giữ tám lượt độc lập về thiết kế và giữ trần số hàng. Phần tự chấm, lịch sinh ngắn hơn và luật nội dung đầu tiên khác khóa cũ. Cho phép đổi riêng nhiệt độ ô đầu cũng chưa đủ để hợp thức hóa ba thay đổi này. Không được dùng kết quả của OpenFirst để tuyên bố thắng dưới khóa gốc.

**Tiêu chí phát triển.** Kiểm tra một seed trước khi mở ba seed. So riêng từng model. Trên CoverageQA, A3 yêu cầu Recall@8 tăng và cận dưới CI 95% của ΔAcc so với Strict TPP Det ≥ −3 điểm phần trăm. Theo mục tiêu cạnh tranh, còn phải kiểm tra recall so với từng baseline C2, equal-hit so với EGI và Acc so với DAEDAL. Ghi riêng giao thức B1/B2 với đối chứng, fork và hiệu chỉnh nhiều phép thử. Dùng đúng các seed theo khóa cho kết luận chính. Không suy rộng sang InfChat khi chưa có kiểm tra SVP, Distinct-K-Valid, Rep4 và bộ ngắn.

### Mức đồng thuận và kiểm tra đã có

Bản dự thảo kế hoạch của Claude trong phiên Research và phần soát mã của Codex cùng xác định LFstart2 là phương án giữ khóa cũ, OpenFirst là ứng viên của giao thức mở rộng. Claude đã đưa thay đổi vào mã. Tại thời điểm đối chiếu, danh sách hằng số chưa khóa hết và bản chiếu xác suất ở cuối tài liệu vẫn là đề xuất riêng của Codex. Đây là ghi nhận trong lúc phát triển, không phải bản đăng ký trước của dự án.

**Lưu ý về điểm dự báo.** Một câu hoàn tất tham lam từ mỗi token mở đầu chỉ cung cấp một đại diện. Dùng nhãn của đại diện đó để tính recall kỳ vọng giả định hậu tố thực luôn dẫn đến cùng nhóm. Công thức kỳ vọng ở phần dưới dùng phân phối hậu tố thật. Vì vậy các ước lượng trên bảng ứng viên chỉ dùng sàng lọc. Cần đo lại bằng tám lượt giải mã độc lập trước khi báo kết quả.

Đã đọc các tệp `first_check/*_swap.json` do Claude chạy trên A30 ở cấu hình LLaDA. Chạy hai lần cho mỗi prompt, giữ nhiễu của bản nháp 1 và thay nhiễu của bảy bản còn lại. Chi phí là bộ đếm cho một lần sinh tám bản, lấy từ lượt chạy đầu.

| ID DEV | Bản 1 giữ nguyên | Bản khác đổi / 7 | Lần gọi model | Hàng | Token qua model |
|---|---|---:|---:|---:|---:|
| covqa_049 | Có | 4 | 35 | 255 | 21.934 |
| covqa_000 | Có | 5 | 39 | 255 | 22.492 |
| covqa_108 | Có | 7 | 40 | 251 | 19.632 |
| covqa_044 | Có | 6 | 38 | 255 | 22.253 |
| infchat_056 | Có | 7 | 76 | 507 | 67.543 |

Các lần thử giữ được bản nháp 1 ở 5/5 prompt. Đây là kiểm tra hồi quy nhỏ cho LLaDA, chưa kiểm chứng mọi hoán vị, mọi prompt hoặc Dream. Prompt InfChat vẫn có thể đi vào nhánh tự chấm, vì thuật toán nhìn độ dài hoàn tất tạm. Không gán chi phí của nhánh mở cho tất cả InfChat. Cả năm prompt đều trong trần số hàng và vượt số lần gọi 32 hoặc 64. Chưa dùng các lần thử này để tính accuracy, recall hay equal-hit.

## Các đối chứng cần phân biệt

| So sánh với OpenFirst | Có thể kết luận | Giới hạn |
|---|---|---|
| `beta0` | Hiệu ứng dùng điểm tự chấm để đổi trọng số | Vẫn tạo bảng và chạy bộ chấm để giữ nguyên chi phí. Ở câu bị gate loại tự chấm, kỳ vọng hai nhánh trùng nhau khi cùng nhiễu |
| `nocheck` | Hiệu quả thực dụng khi bỏ công đoạn kiểm tra | Đổi nhiệt độ, có thể đổi hỗ trợ, gate và số bước còn lại |
| `lead` | Mức cải thiện của toàn bộ cơ chế mở đầu so với chỉ đổi thứ tự | Khác cả lịch sinh |
| `opendet` | So sánh với cách ghi theo độ tin cậy sau cùng một bảng | Kiểm tra cả thứ tự, cách xếp hạng và cách xử lý hòa điểm. Không cô lập riêng tác dụng của 16 vị trí đầu |
| LFstart2, M3, Det, EGI, TLC10, PL15, RCD-05, DAEDAL | Đối chiếu với các mốc dự án và baseline ngoài | Không thay Det trước top-p bằng Det sau top-p hay thay TLC10 bằng TLC khác mà không ghi rõ |

Để kiểm tra riêng vai trò của thứ tự dLLM, so sánh hai lịch có cùng bảng, cùng gate, lịch bước, rank và token đầu. Một lịch dùng vùng đầu 16 ô, lịch kia quay lại LFstart2 ngay sau bước đầu. Có thể kiểm tra tương tác bằng cách lặp lại với `beta0`. Đây là đề nghị chẩn đoán bổ sung. Cần tín hiệu thực nghiệm trước khi kết luận phần tăng đến từ thứ tự.

## Vì sao cần chốt ngay tại bước đầu

Ở bản có giới hạn 24 hàng dùng chung trong First.odds, giả sử bước đầu chỉ có một lựa chọn nội dung. Hai bản nháp cùng ghi token đó nhưng có thể ghi hai ô đồng hành khác nhau, nên dLLM có thể đưa ra hai tập ứng viên khác nhau cho ô tiếp theo, dù phần tiền tố giống hệt. Ví dụ A có năm ứng viên, B có năm và giao nhau một. Chấm A trước tốn 15 hàng. B cần thêm 12, vượt 24 nên bị từ chối. Đảo A và B thì B được chấm. Đây là phản ví dụ cho tính độc lập của thuật toán có trần dùng chung, chưa có bằng chứng tình huống này đã xảy ra trên DEV50.

Cách loại bỏ phụ thuộc là cố định một bảng điểm từ prompt và trạng thái ban đầu, trước khi nhận bất cứ thông tin ngẫu nhiên nào từ tám lượt. Với prompt \(x\) cố định, bảng \(H=h(x)\) xác định, dãy nhiễu độc lập \(Z_i\) và cùng quy tắc \(Y_i=F(x,H,Z_i)\), ta có

\[
P(Y_1\in B_1,\ldots,Y_8\in B_8\mid x)=\prod_{i=1}^8P(Y_i\in B_i\mid x).
\]

Tính độc lập dựa trên việc \(H\) là hàm xác định của prompt. Dùng chung một bảng được ước lượng ngẫu nhiên chỉ bảo đảm độc lập khi đã điều kiện hóa theo bảng. Cần tắt dropout, tránh random tie-breaking chung và kiểm tra sai khác số học do chia batch. Thử giữ lần lượt hàng 0 và hàng 7, thay nhiễu các hàng khác, rồi hoán vị hàng cùng nhiễu. Đối chiếu cả phân phối, vị trí ghi và token cuối. Kiểm tra một mình hàng 0 dễ bỏ sót hiệu ứng ưu tiên hàng chạy trước.

## Luật lấy mẫu và giới hạn của lập luận

Gọi \(V\) là tập ứng viên nội dung đã cố định, \(p_v\) là xác suất mô hình, \(s_v\) là log-odds đã chặn của đánh giá Yes, và \(b_T(v)\propto p_v^{1/T}\) trên \(V\). Khi không tự chấm, đặt \(s_v=0\) và dùng nhiệt độ đã quy định cho nhánh này. Với \(b_T(v)>0\), phân phối

\[
q_\beta(v)=\frac{b_T(v)\exp(\beta s_v)}{\sum_{u\in V}b_T(u)\exp(\beta s_u)}
\]

là nghiệm duy nhất của \(\max_{r\in\Delta(V)} \beta E_r[s]-D_{\mathrm{KL}}(r\Vert b_T)\). Thay \(q_\beta\) vào biểu thức mục tiêu thu được \(\log Z-D_{\mathrm{KL}}(r\Vert q_\beta)\). Đây là diễn giải chính xác cho bước tái phân bổ khối lượng nội dung. Nó không chứng minh điểm Yes là xác suất đúng đã hiệu chuẩn.

Giữ xác suất STOP \(\rho\), tập ứng viên, gate, nhiệt độ và luật sinh tiếp theo cố định. Giả sử ô đầu chắc chắn được ghi, hoặc xét có điều kiện trên sự kiện đó. Gọi \(a_{vg}\) là xác suất kết thúc ở nhóm đúng \(g\) sau khi mở bằng \(v\), đã tích phân qua lựa chọn ô đồng hành. Với STOP đầu coi là sai, \(a_v=\sum_g a_{vg}\) và \(\pi_g=(1-\rho)\sum_v q_\beta(v)a_{vg}\). Khi đó

\[
\frac{d\mathrm{Acc}}{d\beta}=(1-\rho)\operatorname{Cov}_{q_\beta}(a_v,s_v),
\qquad
E[R@8]=\frac1G\sum_{g=1}^{G}\{1-(1-\pi_g)^8\}.
\]

Đạo hàm của kỳ vọng recall bằng

\[
\frac{8(1-\rho)}G\operatorname{Cov}_{q_\beta}
\left(\sum_g (1-\pi_g)^7a_{vg},s_v\right).
\]

Kết quả dùng giả thiết tám lượt độc lập và cùng phân phối. Verifier có thể giúp accuracy nhưng làm giảm recall nếu tăng xác suất của nhóm đã có nhiều khả năng xuất hiện. Đặc biệt, điểm tự chấm cao cho một câu hoàn tất tham lam không đảm bảo hậu tố lấy mẫu thật sẽ đúng. Hai đạo hàm này giải thích vì sao phải đo cả hai chỉ số. Chúng không cho phép suy ra giá trị tối ưu của nhiệt độ hoặc số mũ từ lý thuyết.

## Kiểm định và đơn vị chi phí

- Giữ cố định thứ tự, độ dài, lịch, luật STOP, tập ứng viên và nhiệt độ khi bỏ trọng số tự chấm. Nếu nhiệt độ dự phòng khác nhiệt độ chính, giữ nguyên kết quả gate trong đối chứng này. Tách phép đo đóng góp chất lượng của điểm số khỏi phép đo chi phí khi bỏ toàn bộ bước tự chấm.
- Đối chứng thứ tự cần cùng luật token. Khi thay cả luật token lẫn thứ tự chỉ được mô tả hiệu ứng của toàn bộ thay đổi. Nhánh chỉ thay thứ tự với lịch gốc cần được báo riêng theo [khóa Phase II](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md#L60).
- Equal-hit lấy \(m\) nhỏ hơn theo từng cặp cùng model, prompt và seed, giữ cả m=0 và m=1. Trung bình seed trong từng câu rồi mới bootstrap câu. Ví dụ seed 404 có hit A=[a,b], B=[a,a], seed 505 có A=B=[a]. Chênh lệch đúng là 0,50, còn tích Descartes của hai bộ seed cho 0,25. Thiếu seed yêu cầu thì đánh dấu thiếu cho đối chiếu đó.

### Chi phí của OpenFirst mới

Đặt \(S\in\{32,64\}\) là số bước gốc, \(R\) là số hàng đã dùng để lập bảng, \(d=\lceil R/8\rceil\). Nếu giữ hai ô mỗi bước và trừ đúng \(d\) bước thì
\[
S'=S-d,\quad L'=2S',\quad R+8S'=8S-(8d-R)\leq 8S.
\]
Độ dài câu hỏi, độ dài câu trả lời tạm và độ dài danh sách khác nhau. Vì vậy cần báo cả số lần gọi model, số hàng, tổng số token đầu vào và thời gian. Cùng trần số hàng không đảm bảo cùng FLOPs, độ trễ hay NFE.

| Trường hợp của bảng | R | Bước trừ | Số bước còn lại nếu S=32 / 64 | Tổng số hàng |
|---|---:|---:|---:|---:|
| Ít hơn hai ứng viên, chỉ thăm dò | 1 | 1 | 31 / 63 | 249 / 505 |
| Gate mở, 8 ứng viên | 1 + 2×8 = 17 | 3 | 29 / 61 | 249 / 505 |
| Gate đóng, 8 ứng viên | 1 + 4×8 + 2 = 35 | 5 | 27 / 59 | 251 / 507 |
| Gate đóng, 16 ứng viên | 1 + 4×16 + 2 = 67 | 9 | 23 / 55 | 251 / 507 |

Hai hàng danh sách là hai thứ tự thuận và ngược. Hai câu hỏi riêng cho từng ứng viên cộng với hai lần hoàn tất tham lam tạo 4 hàng mỗi ứng viên được chấm. Với 16 ứng viên, nếu chia cụm tối đa 8 và nhóm theo độ dài, bảng có 1 lần thăm dò, 4 lần hoàn tất, 4–32 lần chấm từng ứng viên và 2 lần chấm danh sách. Cộng 23 bước giải mã ra 34–62 lần gọi cho bài đóng. Các con số này dựa trên cấu trúc mã, cần xác nhận bằng bộ đếm khi chạy. Không được dùng chi phí hay metric của bản FTL cũ cho bản mới.

## Phương án giữ nguyên khóa Phase II

Đánh giá riêng với [khóa §1, §4 và §5](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md). Giữ LFstart2 làm mốc nghiên cứu order-only và M3 làm mốc đóng băng hiện hành. Sau đây là **đề xuất của Codex để sàng lọc**, chưa có kết quả rollout. Không ghép ngẫu nhiên hai decoder theo từng lượt.

### Bằng chứng chọn đích can thiệp

[Script tính lại từ dữ liệu DEV đã lưu](../../../scripts/audit_openfirst_wall_dev.py) đọc hai thư mục `night_log` và `night_log_dream` trên máy chủ.

Trên 50 câu DEV chat, seed 1, đọc lại các trạng thái đã lưu ở A30. LFstart2 ghi ô 0 ngay bước đầu ở 1/400 lượt LLaDA và 0/400 lượt Dream. Trước bước ghi ô 0, có STOP ở vị trí 1 đến 4 trong 231/400 và 277/400 lượt tương ứng. Trong đó 172 và 216 lượt chưa ghi token nào khác ngoài STOP. Đây là tần suất có cơ hội can thiệp, không phải tỷ lệ đáp án có thể cứu.

Trên cùng câu, [thử đặt tay một STOP](../pool/lfcode/run_night.py#L56) trên canvas còn lại toàn mask cho các tỷ số sau. Mỗi ô là trung bình nhân của số lựa chọn hiệu dụng \(\exp H\) trên các token không phải STOP ở vị trí 0 so với canvas trống, đo từ xác suất thô T=1. CI bootstrap theo câu 5.000 lần, seed 42.

| Khoảng cách | LLaDA | Dream |
|---|---:|---:|
| 1 | 4,24 [3,09, 5,76] | 0,98 [0,47, 2,13] |
| 4 | 0,56 [0,46, 0,68] | 0,61 [0,51, 0,72] |
| 8 | 0,79 [0,73, 0,85] | 0,40 [0,31, 0,52] |
| 16 | 0,84 [0,79, 0,89] | 0,38 [0,30, 0,48] |

Không có quy luật đơn điệu chung theo khoảng cách. Một STOP sát đầu có thể làm mô hình phân vân hơn mà không tăng số nhóm đúng. [Kết quả âm của M3](../pool/METHODS.md#L20) cũng cho thấy đẩy STOP ra xa có thể làm giảm accuracy. Vì vậy không tối ưu entropy thô và không phạt cố định mọi STOP gần đầu.

### Một luật đổi thứ tự có thể bác bỏ

Chỉ đánh giá lúc ô đầu vẫn bị mask, trước STOP đã ghi sớm nhất \(B\) (nếu chưa có thì \(B=n\)). Gọi \(L=0\), \(P\) là luật chọn tập của LFstart2 ở trạng thái hiện tại, \(e_i,\ell_i\) là xác suất STOP và lexical sau nucleus. Với trọng số \(\tilde\ell_h\) là \(\ell_h\) nếu còn mask hoặc chỉ báo lexical nếu đã ghi, đặt \(D=\max(1,\sum_{h<B}\tilde\ell_h)\). Với \(S=\{i<j\}\), đặt

\[
R(S)=\frac{e_i\sum_{i<h<B}\tilde\ell_h+
(1-e_i)e_j\sum_{j<h<B}\tilde\ell_h}{D}.
\]

Đây là kỳ vọng phần khối lượng lexical **hiện tại** nằm bên phải STOP mới đầu tiên, chuẩn hóa theo \(D\). Hai sự kiện là STOP ở i và không STOP ở i nhưng STOP ở j. Khối lượng rỗng bằng 0, ô sau biên không tạo thêm mất mát. Công thức tính cả lexical đã ghi và dùng tính độc lập của hai mẫu token tại trạng thái cố định. Không diễn giải đại lượng này thành xác suất câu thiếu ý hay mất đáp án đúng.

Lấy \(A\) là các cặp chứa L, có ô đồng hành nằm sau ô trống kế tiếp còn trước B, và thỏa \(R(S)\le E_P R\). Nếu ô 0 đã ghi, không có ô trống kế tiếp trước B, hoặc \(\ell_L=0\), giữ P. Gọi \(p=P(A)\) và \(w\) là xác suất theo P của sự kiện không ghi L và tạo một STOP mới trước B. Tính \(w\) bằng cách cộng \(P(S)[1-\prod_{j\in S,j<B}(1-e_j)]\) trên các tập không chứa L. Với \(0<p<1\), chọn

\[
p'=p+(1-p)\frac{\ell_L w}{1+\ell_L w},\qquad
Q(S)=P(S)\begin{cases}p'/p&S\in A\\ (1-p')/(1-p)&S\notin A.\end{cases}
\]

Nếu \(p=0,1\) hoặc \(w=0\) thì \(Q=P\). Có thể giới hạn \(p'\) thêm bằng nghiệm lớn nhất của \(\mathrm{kl}(p'\Vert p)\le\epsilon\) trên đoạn từ p tới giá trị đề xuất. Cần chốt \(\epsilon\) trước khi chạy. Dạng bão hòa trên là lựa chọn thiết kế để không triệt tiêu hỗ trợ, không phải hệ quả của một định lý về accuracy.

- Với mục tiêu xác suất \(Q(A)=p'\), quy tắc là phép chiếu KL duy nhất do phân rã KL theo biến chỉ báo A. Hỗ trợ giữ nguyên, TV bằng \(p'-p\), KL bằng KL Bernoulli tương ứng. Nếu áp trần KL thì TV còn bị chặn bởi \(\sqrt{\epsilon/2}\).
- Vì \(E_P[R|A]\le E_P R\), \(E_QR\le E_PR\). Cơ hội ghi lexical ở L tăng đúng \(\ell_L(p'-p)P(L\notin S\mid A^c)\), dương khi cả ba nhân tử dương. Đại lượng này không tính sự hoàn thiện các token sau L.
- Luật chỉ đọc phân phối, vai trò và canvas cũ. Lấy mẫu vị trí bằng RNG tách khỏi ứng viên token, nên \(P(Y_i=v\mid i\in S,H)=q_i(v\mid H)\) với xác suất chọn dương. Nếu k khác 2 hoặc chỉ còn một tập hợp hợp lệ, giữ luật tham chiếu. Cách liệt kê trực tiếp có chi phí \(O(M^2)\) với k=2 sau khi cộng dồn suffix. Đây là chi phí bổ sung khi đã có prior trên từng cặp, chưa tính việc xuất prior từ solver LFstart2. Không thêm forward, không tuyên bố nhanh ngang solver cũ.
- Tại một lịch sử chung và cùng hậu tố giải mã, thay đổi xác suất nhóm đúng g bằng \((p'-p)(E_P[K_g|A]-E_P[K_g|A^c])\). Nếu hai vế điều kiện bằng nhau thì dù thay đổi vị trí mạnh cũng không được lợi. Đây là lý do phải thử fork cùng lịch sử, báo tỷ lệ kích hoạt, TV, KL, exposure, accuracy và equal-hit thay vì coi giảm rủi ro là thành công.

**Phép loại sớm.** Nếu A hiếm, trần KL khiến mức chuyển nhỏ, hoặc các fork không cho thấy thêm nhóm đúng ở cùng hit, dừng hướng này. Giữ nguyên T=0,6, top-p 0,95, rank trước nucleus, K=8 độc lập, 64/32 và 128/64, không chia quota hay nhìn token vừa lấy. Chỉ nâng từ pilot một seed khi qua tiêu chí DEV. Các kết luận theo giao thức còn cần đầy đủ seed, đối chứng và dữ liệu xác nhận quy định, kể cả kiểm tra trên InfChat và bộ ngắn.

[Kiểm tra tham chiếu](../../../scripts/check_openfirst_order_projection.py) trên CPU máy chủ, không dùng model. 2.340 trạng thái tổng hợp với 2–8 ô đã qua kiểm tra chuẩn hóa, hỗ trợ, KL, TV, công thức rủi ro đối chiếu liệt kê bốn kết quả STOP và tính đơn điệu của cơ hội ghi L. Có 131 trạng thái đổi phân phối trên ngưỡng số học. Tỷ lệ này không ước lượng tần suất trên dữ liệu thật vì bộ kiểm tra cố tình tạo nhiều trường hợp suy biến. Giá trị 0,05 nat chỉ dùng kiểm tra số học. Mã tham chiếu chưa gắn vào sampler và chưa có kết quả trên LLaDA hoặc Dream.
