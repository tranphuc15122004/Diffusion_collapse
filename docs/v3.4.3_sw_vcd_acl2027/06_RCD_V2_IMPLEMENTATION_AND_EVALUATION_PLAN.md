# 06. Kế hoạch triển khai và đánh giá RCD v2 trên DEV

**17/12/2026 · Bàn giao thiết kế, chưa triển khai.** [Đặc tả 05](05_RCD_V2_METHOD_SPEC.md) định nghĩa decoder. [Khóa 04](04_PHASE_II_RESEARCH_LOCK.md) quyết định tiêu chí thắng. Tài liệu này đề xuất thứ tự công việc và quy mô thử nghiệm. Các con số về lượt chạy là dự toán, chưa có kết quả v2.

**Mục tiêu của vòng đầu** là tìm ra việc đổi thứ tự một lần có tạo thêm nhóm đúng ở cùng số lượt đúng hay không. Làm trước bộ giải tham chiếu, replay và fork trên CoverageQA. Chỉ cần tích hợp toàn bộ pipeline sinh câu khi đã biết cách đo và kiểm tra tác động đó. Giữ nguyên Phase I, RCD-05, kết quả F3 và quyết định giữ M3. Không cần chạy lại Phase I.

## 1. Sáu phần cần bàn giao cho agent triển khai

| Thứ tự | Phần việc | Tái sử dụng được | Phần cần bổ sung và điều kiện nghiệm thu |
|---|---|---|---|
| 1 | Tín hiệu và quy hoạch động | [Role map, biên, exposure và CP](../../src/rcd_sampler.py) | Từ xác suất sau top-p tính moment LEX bậc 2, 3, 4, điểm $g$ và các điểm ablation. Trước top-p lấy $m$. Tính phân phối lead $\pi$ và các kỳ vọng có điều kiện $a,c,r^+,r^0$ cho toàn tập đúng $k$ vị trí. Đối chiếu liệt kê trên canvas nhỏ. |
| 2 | Bộ giải v2 riêng | Cấu trúc kiểm toán trong [audit v1](check_rcd_audit.py) và [test v1](../../tests/test_rcd_sampler.py) | Bản tham chiếu độ chính xác cao, nghiệm độc lập trên simplex nhỏ, rồi bản batched B200. Giải đối ngẫu năm biến, trộn về $\pi$ để khôi phục tính khả thi, trả cả cận dưới và trên, kiểm tra KL, TV, vi phạm và lý do bỏ qua. Không tái diễn giải tham số eta của v1 thành tham số v2. |
| 3 | Replay và điều khiển một lần | [Accumulator F0](../../src/phase2f_replay.py), [vòng lặp F0](../../scripts/run_stage2f_b200.py) | Một quy tắc quyết định chung cho replay, fork và rollout. Phân biệt điểm tiềm năng từng bước với bước đầu thỏa điều kiện của cả quỹ đạo. Gắn ID lượt sinh và cờ đã can thiệp. Xuất dữ liệu đủ để thử lại cấu hình trên cùng lịch sử. |
| 4 | Fork và chấm nhóm đúng | [Fork theo vị trí và bước](../../src/phase2f_replay.py), [chấm nhóm](../../scripts/run_stage2f_b200.py) | Thay tiêu chí chọn lịch sử của nhánh v2 bằng lần đầu đủ điều kiện theo 05. Lấy lại hành động mỗi lượt. Cùng continuation Strict Det, nhãn nhóm và rarefaction như khóa. Có đối chứng tắt can thiệp. |
| 5 | Sinh câu và quản lý lượt chạy | [Dream](../../src/model_loader.py), [LLaDA](../../src/llada_sampler.py), [benchmark](../../scripts/run_benchmark.py), [runner B200](../../scripts/run_stage2f_b200.py) | Tách cấu hình v2, seed, version và hash trong metadata, kiểm tra khi resume. Cờ một lần riêng từng hàng. Bảo toàn lịch thật, cách dịch logits riêng của Dream, số forward và token law. Tách kết quả smoke, DEV và từng cấu hình. |
| 6 | Đối chứng và báo cáo | [Hiệu chỉnh CP](../../src/rcd_sampler.py), [analyzer](../../scripts/analyze_stage2f.py) | Hiệu chỉnh lại $Q_{\mathrm{ctrl}}$, kiểm tra matching từng model × task. Bổ sung so sánh B1, B2, họ 10 kiểm định, bảng C và phân rã SVP. Chấm từ prompt–seed chưa làm tròn. Báo thiếu ô, lỗi số học, kiểm tra split và trạng thái INCOMPLETE. |

**Có thể làm song song** phần chấm điểm với phần 1–4. Dùng đầu ra v1 đã lưu để kiểm tra hồi quy metric. Chỉ cần bản tham chiếu số học, bộ lấy mẫu và đường gọi model trong replay/fork cho đợt kiểm tra cơ chế đầu tiên. Tối ưu GPU và tích hợp tất cả arm sau khi đối chiếu bản tham chiếu.

### Những chỗ không thể dùng nguyên trạng

- **F0.** Gói DEV hiện có bốn báo cáo replay, báo cáo chi phí và file hiệu chỉnh. Không có chuỗi moment LEX theo bước để dựng $g$. Các trạng thái chọn lọc phục vụ hiệu chỉnh cũ chủ yếu chứa $m,r,k$ và đích v1. Cần lấy lại tín hiệu trên DEV một lần. Nếu đổi checkpoint, tokenizer, prompt, nhiệt độ, top-p hoặc lịch ghi thì cache cũ hết hiệu lực.
- **F2.** Luồng hiện tại dùng eta 0,02/0,05 và sự kiện sàn v1 hoạt động. Một lịch sử như vậy có thể đến sau cửa sổ v2. Không gắn lại nhãn cho fork đã chạy.
- **F1 và analyzer.** Danh sách arm DEV được liệt kê sẵn và seed mặc định là 101. Cần có cả v2, đối chứng mới, EGI, TLC10, seed 202 và các ablation trong kế hoạch lẫn bộ chấm. Kiểm tra số ô dự kiến với số ô thực sự có kết quả. Không để bước chấm bỏ qua arm lạ.
- **Khả năng tái lập.** Cả hai đường sinh hiện có thể tạo trước token ứng viên. Nếu vẫn làm vậy, luật vị trí v2 chỉ nhận thống kê phân phối và nguồn ngẫu nhiên riêng. Thay các token ứng viên đã lấy trong cùng lịch sử phải giữ nguyên phân phối vị trí. Với cùng nguồn ngẫu nhiên vị trí, tập chọn cũng phải trùng.

## 2. Đợt đầu tiên nên chạy

### 2.1. Kiểm toán toán học, chưa cần model

1. Liệt kê tất cả tập trên canvas nhỏ, ví dụ $M\le8$ với mọi $k$. So sánh $Z,\pi$, năm tín hiệu theo lead, xác suất từng tập, tổng xác suất, $R$ và $\bar R$. Tách ca không có lựa chọn, đồng điểm, toàn STOP, toàn FMT, lead sau biên, nhiều STOP trước một LEX đã ghi, xác suất lead cực nhỏ.
2. Kiểm tra điểm bằng tổng trực tiếp theo cặp và công thức moment. Ví dụ “The” với bốn thành phố phải cho xác suất chọn vị trí thứ hai khoảng 0,006693 dưới $P$ và 0,206693 dưới v2 ở cấu hình 0.1. Khi đã chọn vị trí này, bốn token vẫn đồng xác suất. Kiểm tra cả alias và đuôi nhiễu.
3. So nghiệm với tối ưu trực tiếp trên simplex nhỏ. Theo §6.2 của 05, khi bật cần cận dưới lợi ích ròng ít nhất 0,005 và khoảng cách đối ngẫu tối đa $10^{-8}$. Khi bỏ qua dựa vào solver cần cận trên dưới 0,005. Kiểm tra trường hợp sát ngưỡng, cả lúc bật và tắt. BF16 của model không quyết định độ chính xác của solver. Đo riêng sai số số học và độ chênh CPU/GPU.
4. Trên cây sinh nhỏ liệt kê được, so đẳng thức quỹ đạo và xác suất đầu ra của §7. Kiểm tra tối đa một lần đổi luật, cùng số forward, kể cả khi hành động lấy được trùng hành động tham chiếu. Nếu không chứng nhận được một quyết định, đánh dấu thiếu và lưu trạng thái để tái hiện.

### 2.2. Smoke trên B200

Đề xuất hai prompt mỗi model × task chính, mỗi prompt tám lượt và một prompt ngắn mỗi model. Chạy $P$ và v2, thử thêm chế độ tắt can thiệp tại cùng RNG. Dùng một ca tổng hợp chắc chắn kích hoạt nếu smoke thật không kích hoạt. Kiểm tra cờ theo hàng trong batch trộn, prefix, bước kích hoạt, tập đã chọn, NFE thực, định dạng dự đoán, chấm điểm BGE-M3, ghi log, chạy tiếp sau gián đoạn và từ chối metadata sai. Smoke chỉ xác nhận đường chạy, không dùng để hiệu chỉnh hoặc kết luận.

### 2.3. F0 trên mô hình thật

Dùng Dream và LLaDA, CoverageQA và InfChat, 30 prompt DEV mỗi task. Giữ hai quỹ đạo tham chiếu Strict Det và PL15 để so cùng lịch sử, phân tầng early/mid/late theo 04. Đề xuất ghi lại thêm quỹ đạo **CP15 + Risk18** trong các lượt baseline DEV. Đây là luật $P$ trước lần can thiệp, cần để biết ứng viên thực sự có cơ hội tác động bao nhiêu lần. Tách tập này khỏi tập hiệu chỉnh Det/PL15.

Lưu theo model, task, seed, prompt, luật tham chiếu, ID lượt và bước. Mỗi trạng thái cần danh sách vị trí hợp lệ, $k,B,m,e,\ell,r$, moment LEX 2/3/4, thông tin canvas cần để kiểm tra lại biên và hash cấu hình. Không cần lưu toàn bộ logits để tính lại các biến thể đã nêu. Đánh dấu cờ theo từng prefix **trước** khi lấy mẫu trạng thái phân tầng. Khi đổi tham số, dựng lại cờ từ đầu. Cache cho phép so sánh quyết định trên prefix cũ. Sau một hành động khác, phần sinh tiếp theo cần gọi model thật.

**Sàng lọc rẻ trước khi giải đầy đủ.** Từ đối ngẫu 05 tại các nhân tử bằng 0,

$$
0\le V\le V_{\mathrm{free}}=
\frac1\beta\log\sum_j\pi_j\exp\{\beta(g_j-\mu_g)\}.
$$

Bỏ các ràng buộc chỉ có thể tăng cực đại. Nghiệm tự do tỷ lệ với $\pi_j\exp(\beta g_j)$ cho công thức trên. Nếu $V_{\mathrm{free}}<\gamma$, mọi nghiệm có ràng buộc đều không thể kích hoạt ở bước đó. Khi sát ngưỡng cần kiểm tra sai số. Đây là cận trên cùng thuật toán, không phải một tiêu chí lựa chọn mới.

| Câu hỏi trên F0 | Báo cáo riêng cho bốn ô model × task |
|---|---|
| Tín hiệu có đủ mạnh? | Phân phối $V_{\mathrm{free}}$, tỷ lệ quỹ đạo có ít nhất một bước tiềm năng trong cửa sổ. |
| Ràng buộc nào chi phối? | $V$, tỷ lệ kích hoạt thật, bước đầu, slack và nhân tử từng cận, khoảng cách đối ngẫu, tỷ lệ không chứng nhận được. |
| Đã chuyển bao nhiêu xác suất? | TV khi bật, KL so với $P$ và CP15, thay đổi $g,A,C,R,\bar R$, tỷ lệ lead 0/1. Báo cả phân phối theo prompt. |
| Ảnh hưởng tối đa có thể đến đâu? | Trên prefix $P$, lấy trung bình TV tại lần kích hoạt đầu, ghi 0 cho quỹ đạo không bật. Theo §7 của 05, đây là ước lượng cận trên cho thay đổi xác suất một biến cố đầu ra so với $P$. Không áp thẳng cận này cho SVP hoặc chênh lệch với M3. |

Nếu mọi bước trong cửa sổ trên các prefix đã khảo sát đều bị loại bởi cận tự do, ưu tiên xem lại tín hiệu, prior hoặc thời điểm trên DEV. Nếu cận tự do cao mà nghiệm khả thi hầu như không đổi, kiểm tra các ràng buộc rồi mới cân nhắc sửa thuật toán. Không lấy tỷ lệ kích hoạt thay cho bằng chứng về đáp án.

### 2.4. F2 trước khi mở rộng rollout

Đây là phép thử gần nhất với câu hỏi của Phase I. Dùng CoverageQA DEV, 30 prompt mỗi model, seed 303. Trên một quỹ đạo Strict Det mỗi prompt, tìm lịch sử đầu tiên đủ điều kiện theo v2. Nếu không có, ghi rõ prompt không đủ điều kiện. Không thay bằng bước có điểm cao nhất.

- Nhánh A dùng v2 một bước. Nhánh B dùng $P$ một bước. Mỗi nhánh lấy lại hành động và sinh tám continuation độc lập, ghép nguồn ngẫu nhiên giữa nhánh theo draw, vị trí và bước. Từ bước tiếp theo cả hai dùng Strict Det. Nếu đo nhóm mới theo 03, dùng thêm tám lượt tham chiếu độc lập riêng.
- Tối đa 60 lịch sử, 480 cặp và 960 continuation chính. Ngân hàng tham chiếu bổ sung tối đa 480 lượt. Không tính từng continuation như một prompt độc lập.
- Endpoint là chênh lệch equal-hit theo prompt. Công bố số lịch sử đủ điều kiện, số có $m\ge2$, tỷ lệ đúng, số nhóm, xác suất khác nhóm trong câu đúng, số đổi tập, số đổi văn bản, số đổi nhóm khi cả hai đúng. Ghép cặp có thể làm thay đổi số lần đổi nhóm quan sát được. Chỉ số này không đo trực tiếp TV.
- Đối chứng âm dùng $P$ ở cả hai nhánh với nguồn ngẫu nhiên trùng nhau. Tập chọn, văn bản và nhãn phải khớp. Phép thử bổ sung dùng prefix và continuation $P$ nếu cần kiểm tra cùng luật với Định lý 4. Không gộp phép thử này vào fork Det.

Nếu quá ít cặp có hai lượt đúng trở lên, kết luận là thiếu thông tin. Nếu thay tập nhiều lần nhưng không đổi nhóm, ưu tiên kiểm tra vị trí được ưu tiên có quyết định đáp án hay chỉ là cú pháp. Nếu fork dương nhưng accuracy giảm, điều tra nhóm câu ít đáp án và chi phí của quyết định sớm. Trên DEV dùng chiều hiệu ứng, mức thay đổi và bất định để chẩn đoán, không chọn cấu hình theo p-value.

## 3. Rollout DEV, đối chứng và ablation

**Thiết lập cố định.** Cùng checkpoint, BF16, role map, prompt, renderer, thứ tự lịch ghi, rank trước nucleus và lấy mẫu sau nucleus. Hai nhiệt độ 0,6, top-p 0,95, loại MASK. Mỗi prompt $K=8$ lượt độc lập. QA và bộ ngắn $L=64,T=32$, InfChat $L=128,T=64$. Dùng một cấu hình v2 0.1 từ §4 của 05 chung cả hai model và các task. Seed 101 và 202 cho rollout. Không đưa nhãn, embedding hoặc lịch sử lượt khác vào decoder.

**Hiệu chỉnh trước so sánh.** Dùng F0 DEV để khớp lại $Q_{\mathrm{ctrl}}$ cho đúng cấu hình ứng viên theo 03–05. Đo KL của cả hai phía so với CP15 và exposure cộng trên cùng trạng thái. Với từng model × task, yêu cầu sai lệch tuyệt đối không quá $\max(0.1|\mu|,\delta)$ với $\mu$ là trung bình ứng viên và $\delta$ lần lượt là 0,001 nat và 0,00001 exposure. Lưu tham số và hash trước rollout đối chứng. Báo sai lệch theo pha, trên quỹ đạo tự sinh và exposure chính xác. Khớp tốt khi gộp hai task chưa đủ. Nếu không đạt, giữ kết quả hiệu năng và không quy tác động riêng cho vai trò.

### Ma trận chính đề xuất

Một ô chạy tương ứng một model × một task × một seed × một policy trên toàn bộ prompt của task. Các hàng dưới đây cộng dồn, không đếm trùng. Dùng thư mục kết quả mới.

| Đợt | Policy | Phạm vi | Số ô |
|---|---|---|---:|
| F1 cơ bản | v2, CP15 + Risk18, Det, M3, RCD-05 | 2 model × 2 task chính × 2 seed × 5 | 40 |
| Bộ ngắn | v2, CP15 + Risk18, Det, M3 | 2 model × 24 prompt × 2 seed, 4 policy | 16 |
| Đối chứng và cạnh tranh | $Q_{\mathrm{ctrl}}$ mới, PL15, EGI, TLC10 | 2 model × 2 task chính × 2 seed × 4 | 32 |
| **Tổng** | **9 policy chính, 4 trên bộ ngắn** | **Không tính replay, fork, smoke và ablation** | **88** |

Tương đương $72\times30\times8+16\times24\times8=20\,352$ lượt sinh nếu chạy mới toàn bộ. Gói DEV cũ có một số baseline seed 101. Chỉ tái sử dụng khi khớp ID, tám lượt, checkpoint, tokenizer, prompt, sampling, lịch, phiên bản policy, seed và evaluator. Nếu metadata không đủ để đối chiếu, chạy mới. Đầu ra cũ không thể thay trace $P$ nếu thiếu thống kê theo bước. Không tái dùng $Q_{\mathrm{ctrl}}$ của RCD-05.

### Ablation có thứ tự ưu tiên

1. **Điểm cạnh tranh có giá trị riêng không?** Thay $g$ lần lượt bằng $a$, $g^2$ và điểm ba lượt $4\sum_{v\in\mathrm{LEX}}p_v^2(\ell-p_v)$ trước biên, bằng 0 phía sau biên. Giữ solver, ngân sách và cửa sổ. Báo kèm tỷ lệ bật và KL vì các thang điểm khác nhau.
2. **Có cần chọn thời điểm theo lịch sử?** Chỉ cho xét bước 0 với cùng điều kiện kích hoạt. Nếu đa số quỹ đạo đã bật ở bước 0, báo rõ hai biến thể gần trùng nhau.
3. **Có bằng chứng về cạnh tranh STOP với nội dung?** Hoàn thành thiết kế $2\times2$ ở §8.2 của 05. Hai ô đã có là $P$ và v2. Thêm CP15 và v2 dùng CP15, bỏ cả hai cận exposure. Giữ STOP và cách hiển thị. Báo tương tác theo prompt, cùng số hit tối thiểu của cả bốn nhánh hoặc cùng hỗ trợ hợp lệ. Tương tác này chưa tách riêng tác động của một token STOP.

Sáu policy bổ sung tương ứng tối đa 48 ô trên hai task chính nếu hoàn thành cả hai seed, chưa tính các biến thể đã có kết quả hợp lệ. Thử từng thay đổi trên DEV. Tạm để low-NFE, block transfer và các quét tham số rộng sau khi biết hướng tác động.

## 4. Báo cáo ra quyết định

Bảng kết quả cần có từng model, từng policy, chênh lệch ghép cặp theo prompt, khoảng tin cậy, số prompt đủ điều kiện, thời gian, VRAM và NFE. Cột A/B/C dưới đây dẫn chiếu [khóa 04](04_PHASE_II_RESEARCH_LOCK.md), không đặt thêm gate.

| Quyết định | Chỉ số và đối chiếu |
|---|---|
| A · Thay incumbent | InfChat tăng SVP và Distinct-K-Valid so với Det, SVP tăng so với M3 qua Holm trên hai model. CoverageQA tăng macro Recall@8 so với Det, cận dưới 95% ΔAccuracy ≥ −0,03. Compliance ≥ 0,85 và Rep4 < 0,02 riêng trên InfChat và bộ ngắn. |
| B1 · Nhóm đúng | Equal-hit và guardrail accuracy so với từng đối chứng $P$ và $Q_{\mathrm{ctrl}}$, cùng fork chính. Báo thêm các tầng số nhóm chuẩn ≤5, 6–15, >15. |
| B2 · Đa dạng trong câu hợp lệ | Conditional dissimilarity trên hỗ trợ chung so với M3 và $Q_{\mathrm{ctrl}}$. Phân rã ΔSVP thành đóng góp của tỷ lệ cặp hợp lệ, khoảng cách trong cặp hợp lệ và phần ngoài hỗ trợ chung. |
| C · Cạnh tranh | So SVP với EGI, TLC10, PL15, RCD-05. So macro Recall@8 với bốn baseline trên và M3. Dùng cùng prompt, seed và ngân sách. |

Trung bình seed trong prompt, giữ chênh lệch chưa làm tròn. Theo 04, bootstrap 5.000 lần, đổi dấu hai phía 10.000 lần, seed thống kê 42. Họ A có hai phép thử SVP so với M3. Họ B có tám đối chiếu rollout và hai fork, Holm 0,05 cho kết luận mạnh. C xếp hạng bằng ước lượng điểm, muốn tuyên bố ưu thế thống kê cần họ 18 đối chiếu riêng. Trên DEV chỉ lựa chọn theo quy tắc §6 của 04. Không dùng kết quả đã xem ở F3 làm tập xác nhận mới.

**Điểm kết thúc của đợt này.** Giao báo cáo audit, trace F0, hiệu chỉnh đối chứng, bảng fork, bảng chính A/B/C, bảng ablation và danh sách cấu hình thất bại. Nếu chỉ tăng SVP nhờ yield, giới hạn kết luận ở chất lượng đầu ra. Nếu tăng nhóm đúng nhưng không bảo toàn accuracy, chưa đủ điều kiện đề nghị thay M3. Nếu đạt tiêu chí phát triển, khóa một ứng viên trước khi xác nhận trên tập prompt độc lập ngoài Phase C. Không mở test đã niêm phong trong đợt này.
