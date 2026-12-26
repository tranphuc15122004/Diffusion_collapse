# PCD trong nghiên cứu giải mã dLLM

## Những công trình nào đã làm phần tương tự?

### Takeaway

Đã có phương pháp tách vị trí kề, chọn tập theo mức phụ thuộc, ước lượng thay đổi sau khi mở token và khai thác lịch sử logits. Hướng cần bảo vệ cho PCD là **một phép can thiệp thứ tự có xác suất định lượng được ở cùng trạng thái và một kiểm tra độc lập xem phân phối nhóm đúng có thay đổi ở cùng số hit**. Các nguồn arXiv dưới đây là bản tác giả công bố. Không suy diễn tình trạng phản biện từ mã arXiv.

### Cited Findings

- Kang và cộng sự dùng chính ví dụ ghép nhầm *New York* và *Mexico City* thành *New City* để minh họa lỗi lấy mẫu song song. Các tác giả phân tích giới hạn của giả định độc lập trên bài toán danh sách tổng hợp và xây dựng ParallelBench. Phải ghi nguồn nếu giữ ví dụ hai thành phố. [ParallelBench, §1, Hình 1](https://arxiv.org/html/2510.04767)
- Luxembourg và cộng sự đã đề xuất DUS, phân hoạch khối thành các nhóm vị trí cách nhau theo một lịch giãn, có thể dùng như bộ lọc cho sampler khác. Lịch xác định số bước theo khối. Điểm khác của PCD là có hướng, có điều kiện theo lịch sử và xác suất theo nhóm thay vì khoảng cách cố định. [Plan for Speed, tóm tắt và phần 1](https://arxiv.org/html/2506.19037) và [mã tác giả](https://github.com/omerlux/DUS)
- Kim và cộng sự dùng self-attention để lập đồ thị giữa các MASK, rồi tìm tập độc lập cho mỗi lần ghi song song trên LLaDA và Dream. DAPD không cần huấn luyện thêm, nhưng số vị trí được chọn có thể thay đổi. Cần phân biệt chi phí lấy attention và chi phí forward. [DAPD, phần 1 và phương pháp](https://arxiv.org/html/2603.12996)
- Alperovich và cộng sự tối ưu đồng thời confidence và phạt phụ thuộc theo độ giống hidden state. CAPDEC không cần huấn luyện hoặc forward bổ sung, bảng 1 dùng bốn token mỗi bước. Đây là đối thủ sát với ý tưởng phạt cặp tại ngân sách cố định. Không so trực tiếp điểm ở k=4 với PCD k=2. [Training-Free Correlation-Aware Parallel Decoding, 4/12/2026, Hình 1 và Bảng 1](https://arxiv.org/html/2612.08309)
- Wu và Huang dùng KL giữa hai phân phối dự đoán liên tiếp tại một vị trí để điều tiết điểm chọn token. SWD cho thấy dùng thông tin thời gian làm tín hiệu trì hoãn đã có tiền lệ. Phần khác cần đo của PCD là tương phản hai ID tại L dự báo thay đổi ở R sau khi ép token. [Stability-Weighted Decoding, §4](https://arxiv.org/html/2604.17068)
- Ringel, Ali và Romano huấn luyện bộ dự đoán ảnh hưởng từng cặp trên hidden state cuối. DEMASK chọn tham lam tập có tổng phụ thuộc được giới hạn trong một lần chạy mô hình nền. Cận TV cần giả thiết dưới cộng. [Dependency-Guided Parallel Decoding, §1 và phương pháp](https://arxiv.org/html/2604.02560)
- Fruytier và cộng sự huấn luyện mô hình phụ dự báo sai khác với tiếp diễn tuần tự, rồi trì hoãn các token rủi ro khi lỗi tích lũy vượt ngưỡng. PIG dùng một forward mô hình nền mỗi vòng với số token linh hoạt. Bài toán dự báo ảnh hưởng của một token lên các vị trí khác đã được nghiên cứu. [Parallel Inconsistency Guidance, Hình 1 và §1](https://arxiv.org/html/2610.17375)
- Azangulov và cộng sự kiểm tra độc lập tại mẫu đã lấy bằng phân chia nhóm neo và nhóm thử. PUNT tốn O(log m) lần gọi mô hình cho một bước kiểm tra với m MASK. Đây là đối chứng chẩn đoán hữu ích, nhưng ngân sách khác PCD. [Parallel Sampling from Masked Diffusion Models via Conditional Independence Testing, §1 và §3](https://arxiv.org/html/2510.21961)
- Zhou, Hu và Huang dùng attention từ các lớp transformer để ưu tiên các vị trí có quan hệ mạnh với phần đã mở. Đây là tiền lệ cho câu hỏi khi nào một token đã có đủ ngữ cảnh. [DOS, §1](https://arxiv.org/html/2603.15340) Còn DSB giữ biên trái của khối cho tới khi các vị trí gần biên được giải quyết và cho phép mở rộng về phải trước đó. [Dynamic Sliding Block Scheduling, Hình 1 và §1](https://arxiv.org/html/2602.05992)
- Berrayana và cộng sự tái triển khai DOS trên LLaDA và Dream. Trong phần lớn trường hợp DOS có ưu thế, thứ tự của nó gần trái sang phải. Khi xử lý EOS khớp hơn, lợi thế trước confidence giảm hoặc biến mất. Nhóm này còn phân tích maximum-margin như một chỉ báo khác về độ sẵn sàng. [Pitfalls of Dependency-Ready Decoding, §1, §5.3](https://arxiv.org/html/2611.33823)
- ReasonOrderQA đảo vị trí lời giải và kết quả để phân biệt thứ tự văn bản với thứ tự phụ thuộc trong phép tính. Một số cấu hình Dream và LLaDA theo thứ tự phụ thuộc ngay cả khi nó trái với thứ tự văn bản. [Ready, Fire, Aim, §1 và §3](https://arxiv.org/html/2601.22035)

### Inferences

- Không dùng claim “đầu tiên tránh ghi đồng thời các token phụ thuộc”, “đầu tiên dùng quỹ đạo” hay “đầu tiên không tăng NFE”. Đề xuất kiểm tra hẹp hơn là giảm riêng hai kiểu hành động ghi R trước khi nó có điều kiện nhận thông tin từ L, giữ xác suất ghi L, giữ luật lấy token tại cùng lịch sử và đo chuyển dịch khối lượng của từng kiểu. Trì hoãn R khi cả L,R định được ghi và trì hoãn R khi chỉ R định được ghi có diễn giải khác nhau.
- Tại cùng H, so PCD 0.1 chỉ chuyển C→L-only, chỉ chuyển R-only→neither và bản chung với cùng sàn. Nhánh thứ hai không cho L làm ngữ cảnh ngay. Đo riêng xác suất L thực sự đi trước R ở các bước sau, xác suất đi trước khi cả hai vẫn trước STOP và kết quả cuối. Cận Brier của hành động C không áp được cho hành động R-only. Tách thay đổi vị trí đồng hành qua ghép chung một vị trí khi có thể.
- Đối chứng chi phí thấp nên gồm (i) hoãn cặp kề với điểm cố định và cùng kiểm tra STOP, (ii) cùng phép đổi xác suất với tín hiệu biên của R như margin, Gini, độ biến động thời gian, (iii) trái sang phải k=2 cùng renderer/STOP, (iv) tín hiệu được hoán vị trên trạng thái có xác suất và rủi ro tương đồng. Với độ dài cho phép, thêm CAPDEC hoặc DAPD trong bảng ngoài. Nếu sửa thành k=2 hoặc thay tín hiệu, ghi rõ biến thể. Không gán nhãn DUS hay SWD gốc cho đối chứng giản lược. So wall time, bộ nhớ và số forward thực tế.
- Một bộ chẩn đoán tổng hợp nên có ba ca, phụ thuộc thuận, vô hướng do biến chung và phụ thuộc ngược. Dùng cả trường hợp L dự báo R nhưng can thiệp làm nhóm hiếm chuyển sang nhóm phổ biến. Thay ví dụ thành phố bằng ví dụ này giúp tách cơ chế của PCD khỏi minh họa ParallelBench.

### Gaps

- Trong các nguồn đã rà, chưa xác nhận được công trình tái tạo đồng thời phép hồi quy tương phản hai ID qua lịch sử một lượt, hai phép dịch có điều kiện giữ nguyên xác suất L và đánh giá equal-hit. Không đủ cơ sở tuyên bố tính mới tuyệt đối. Cũng chưa thấy định lý chứng minh rằng với điều kiện R-only, hoãn cả hai chắc chắn có lợi. Không có số latency, NFE đo được hay kết quả cho PCD mới.

## Độ nhạy có kéo theo khả năng tiếp cận nhóm đúng?

### Takeaway

Có thể thay đổi số câu hợp lệ và xác suất đúng mà giữ nguyên phân phối nhóm khi đúng. Việc đo được độ nhạy mô hình mới là kiểm tra trung gian.

### Cited Findings

- Jeon và cộng sự phân biệt lọc token đã lấy mẫu trong LCR với TPP chọn vị trí trước khi lấy mẫu. EGI chỉ đổi vị trí đầu tiên theo entropy rồi tiếp tục TPP, đánh giá đa dạng rollout và Pass@k trên LLaDA và LLaDA-1.5. [Low-Confidence Remasking Traps Flexibility, §1](https://arxiv.org/html/2609.34509)
- Olausson và cộng sự tách nhiệt độ chọn vị trí và nhiệt độ token. TLC làm mềm ưu tiên confidence và TCT dùng ngưỡng thích nghi, đánh giá Pass@k theo chi phí. [A Tale of Two Temperatures, §3–4](https://arxiv.org/html/2604.09921)
- Asadov và cộng sự phân biệt dự báo total correlation của một tập vị trí cố định với lợi ích của policy. Nhóm báo cáo sai căn chỉnh chỉ số logit giữa Dream và LLaDA có thể làm một phép đo bất nhất tăng 14–41 lần trong thí nghiệm của họ. [How Much Dependency Can a Marginal Rule See?, tóm tắt và các kiểm tra phương pháp](https://arxiv.org/html/2611.31990)
- PCD 0.1 đã tách dự báo phản thực từ token ép ở L, phép thử cặp token, chuyển khối lượng cục bộ và xác suất nhóm đúng. Mẫu hai thành phố giữ chia đều nhóm khi đúng nên tăng accuracy mà không tăng equal-hit. [Đặc tả §4, §12–15](../../../../docs/v3.4.3_sw_vcd_acl2027/14_PCD_METHOD_SPEC.md) và [bản đọc nhanh](../../../../docs/v3.4.3_sw_vcd_acl2027/15_PCD_REVIEWER_BRIEF.md)
- B1 của dự án yêu cầu so với risk-only cùng prior và Q_ctrl được hiệu chỉnh, kiểm tra accuracy và fork, còn C2 dùng năm đối thủ về macro Recall@8 và A3. [Khóa Phase II, §2 và §4](../../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md)

### Inferences

- Đo từng hướng ảnh hưởng bằng fork ép hành động có cùng tiếp diễn, sau đó nhân với khối lượng dịch tự nhiên. Kiểm tra hồi quy bằng hai đồng hành độc lập như §14. Không dùng một tương quan cao với V_ab làm bằng chứng cho việc phục hồi mode.
- **Phản ví dụ ngay cả khi các biên nhất quán.** Có hai nhóm đúng AA, BB. L nhận A hoặc B với xác suất 0,5 mỗi loại. Với R trên ba token A, B, C, đặt q_A=(0,5, 0,4, 0,1) và q_B=(0, 0,1, 0,9), viết các tọa độ theo thứ tự A, B, C. Khi chưa thấy L, dùng đúng biên là trung bình hai phân phối, tức (0,25, 0,25, 0,5). Ghi chung bằng tích hai biên cho xác suất đúng 0,25 và chia đều hai nhóm khi đúng. Ghi L trước rồi lấy R theo q cho xác suất đúng 0,30 gồm 0,25 ở AA và 0,05 ở BB. Độ nhạy thực V_ab = (0,5² + 0,3² + 0,8²)/4 = 0,245. Dù accuracy tăng, số nhóm kỳ vọng với hai hit độc lập giảm từ 1,5 xuống 1 + 2 × (5/6) × (1/6) ≈ 1,278. Đây là ví dụ giải tích với vị trí đồng hành vô ảnh hưởng, không phải dữ liệu đo. Nếu cần kiểm tra Recall@8, xác suất trúng nhóm ròng là (0,125, 0,125) và (0,25, 0,05), thay vào công thức §13. Tín hiệu lớn và dự báo hoàn toàn nhất quán vẫn không bảo đảm độ phủ.
- Chẩn đoán ưu tiên là xác nhận căn chỉnh logits Dream/LLaDA, đo tỷ lệ từng loại hành động, rồi kiểm tra phía trái thật sự được dùng làm ngữ cảnh và mức dịch sang nhóm hiếm. Dùng ngẫu nhiên ghép cặp theo vị trí, bước, lượt. Khoảng tin cậy phải lấy mẫu theo câu.

### Gaps

- Các bài trên chưa chứng minh thắng equal-hit theo cặp trên CoverageQA ở cùng ngân sách với pipeline của dự án. Những số về tốc độ, Pass@k, accuracy, total correlation hay cấu trúc sinh trên bài khác không thay được các đối chứng Phase II, đặc biệt trên câu mới ngoài DEV.
