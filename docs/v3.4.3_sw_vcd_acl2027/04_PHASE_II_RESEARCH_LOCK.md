# 04. Khóa mục tiêu nghiên cứu và tiêu chí thắng của Phase II

**Phiên bản 1.0 · 17/12/2026 · LOCKED FOR DEVELOPMENT · sau F3.** Áp dụng từ ứng viên tiếp theo. Phạm vi là thiết kế, kiểm chứng và lựa chọn phương pháp. [Freeze II-E](../../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) vẫn giữ M3 RAC(3,18). RCD-05 đã trượt F3. Phase C còn đóng.

## 1. Một hướng nghiên cứu duy nhất

**Ở cùng trọng số, phân phối lấy mẫu token và ngân sách, sau khi loại lọc theo danh tính token, có thể thay đổi thời điểm và vị trí ghi nội dung trong cạnh tranh với stop để tiếp cận thêm nhóm đáp án đúng ở cùng số lượt đúng, đồng thời bảo toàn accuracy hay không?**

Hướng đã chọn là điều khiển thứ tự ghi theo trạng thái trên canvas có biên hấp thụ. Ưu tiên kiểm tra những quyết định sớm có thể làm mất phương án trước khi ngữ cảnh cố định câu trả lời. Ứng viên phải nêu rõ khi nào can thiệp, can thiệp vào hành động nào, khi nào trở về policy tham chiếu. Giữ nguyên bài toán nếu giả thuyết can thiệp sớm thất bại.

| Cơ sở từ [Phase I](01_PROBLEM_SCOPE_AND_PAPER_STORY.md) | Cam kết cho Phase II |
|---|---|
| RQ1, D1. Độ phủ phụ thuộc decoder ở ngân sách hữu hạn | Tách tỷ lệ đúng, độ phủ và mức tập trung trong các đáp án đúng. Không suy diễn về toàn bộ tri thức trong trọng số. |
| RQ2, D3. Lọc theo token được lấy mẫu | Chọn vị trí độc lập với danh tính token vừa lấy. LCR và TPP là đối chiếu cơ chế lịch sử. |
| RQ3a, D3. Thứ tự vẫn có ảnh hưởng sau TPP | Giữ khả năng khám phá thứ tự. Phân biệt lợi ích của prior mềm với lợi ích của can thiệp theo vai trò. |
| RQ3b, D2 và D3. Stop và nội dung cạnh tranh | Đo cả nội dung bị che, đáp án hoàn chỉnh và tuân thủ câu ngắn. Dùng fork để phân biệt thay đổi yield với thay đổi nhóm đúng. |

Giữ ba đóng góp **hiện tượng → cơ chế → can thiệp**. Phase I và các kết quả âm giữ nguyên. H2b và H2c trong [đặc tả](RCD_METHOD_SPEC.md) vẫn là giả thuyết.

## 2. Ba quyết định độc lập

**A** là gate thay incumbent đã có. **B** cụ thể hóa tiêu chuẩn khoa học cho thế hệ tiếp theo. **C** là mục tiêu cạnh tranh nội bộ mới. B và C được đặt sau khi xem F3, không được trình bày như tiêu chí đăng ký trước của F3. C ở đây là cột quyết định, khác với tập test Phase C.

| Mức | Đối thủ phải vượt | Điều kiện trên từng model Dream và LLaDA |
|---|---|---|
| A1 · InfChat | Strict TPP Det | SVP và Distinct-K-Valid đều tăng. |
| A2 · InfChat | M3 RAC(3,18) | ΔSVP > 0 và p sau Holm < 0,05 trên cả hai model. |
| A3 · CoverageQA | Strict TPP Det | Macro Recall@8 tăng. Cận dưới CI 95% ghép cặp của ΔAccuracy ≥ −0,03. |
| A4 · Chất lượng | Ngưỡng cố định | Compliance bộ ngắn ≥ 0,85. Rep4 trung bình < 0,02 riêng trên InfChat và bộ ngắn. |
| B1 · Nhóm đúng | Risk-only và Q_ctrl | Equal-hit tăng với **từng** đối chứng ở accuracy được bảo toàn. Cần fork cùng lịch sử hỗ trợ đúng chiều. |
| B2 · Đa dạng trong câu hợp lệ | M3 và Q_ctrl | Conditional dissimilarity tăng trên hỗ trợ chung với từng đối chứng. Công bố riêng phần đóng góp của yield. |
| C1 · Cạnh tranh InfChat | EGI, TLC10, PL15, RCD-05 | SVP cao hơn từng baseline ở cùng ngân sách. |
| C2 · Cạnh tranh CoverageQA | EGI, TLC10, PL15, M3, RCD-05 | Macro Recall@8 cao hơn từng baseline ở cùng ngân sách, vẫn đạt A3. |

**Đích phát triển đầy đủ là A + B + C và các nghĩa vụ chứng minh ở §5.** Không cho phép model này bù model kia, hoặc lấy tăng SVP bù suy giảm accuracy. A đủ để đề nghị xem xét sửa freeze theo [giao thức cũ](03_EXPERIMENTAL_PROTOCOL.md#6-hai-quyết-định-độc-lập). Chưa đạt B thì chưa kết luận phục hồi modes trên cả hai task. Nếu chỉ B1 đạt, giới hạn kết luận ở factual. Chỉ đạt B2 không xác nhận factual recovery. Trượt C thì báo cáo rõ khoảng cách với baseline ngoài. Không thay đổi kết quả A vì C. Thiếu dữ liệu bắt buộc ghi INCOMPLETE.

## 3. Bảng điểm tham chiếu đã khóa

Nguồn là **rcd_stage2f_validation.tar.gz**, tệp **validation_0.05/stage2f_summary.json**, phần **f3_primary.runs**, trung bình hai seed 404/505. Mỗi cột ghi **Dream / LLaDA**. Các giá trị dưới đây làm tròn từ summary. Dùng dữ liệu theo prompt chưa làm tròn khi quyết định.

| Policy | SVP ↑ | Conditional dissimilarity ↑ | Recall@8 (%) ↑ | Accuracy (%) ↑ |
|---|---:|---:|---:|---:|
| Strict TPP Det | 0,10545 / 0,13760 | 0,15095 / 0,17610 | 7,851 / 6,546 | 59,38 / 64,69 |
| PL15 | 0,12480 / 0,14940 | 0,18505 / 0,19560 | 8,216 / 7,053 | 60,31 / 60,31 |
| M3 RAC(3,18) | 0,14690 / 0,15430 | 0,20235 / 0,18695 | 9,237 / 6,635 | 60,63 / 60,32 |
| CP15 + Risk18 | 0,13020 / 0,15370 | 0,19735 / 0,18815 | 8,954 / 7,490 | 61,25 / 62,82 |
| Q_ctrl của RCD-05 | 0,14140 / 0,17010 | 0,20910 / 0,19155 | 9,371 / 7,511 | 64,06 / 61,88 |
| RCD-05 | 0,15100 / 0,15890 | 0,19485 / 0,18315 | 9,338 / 7,750 | 62,19 / 59,69 |
| EGI theo F3 | **0,17870 / 0,17380** | 0,20350 / 0,21360 | 8,148 / 7,325 | 50,32 / 46,25 |
| TLC10 theo F3 | 0,16135 / 0,17015 | 0,21050 / 0,19165 | **10,157 / 8,220** | 61,88 / 54,69 |

**Mốc kỹ thuật trên bảng cũ** là vượt 0,17870 / 0,17380 SVP và 10,157% / 8,220% Recall@8 cùng lúc. Số cụm hợp lệ của Det là 2,125 / 2,950. Không dùng một ngưỡng accuracy tuyệt đối thay CI. Equal-hit phụ thuộc cặp và số hit của chính ứng viên nên luôn tính lại. Các mốc F3 không thể chuyển thành ngưỡng tuyệt đối trên prompt mới.

EGI và TLC10 ở đây là các biến thể trong repo. Ghi riêng bản tái lập nguyên tác nếu bổ sung. Giữ thiết lập lịch ghi và nhiệt độ của [runner F3](../../scripts/run_stage2f_b200.py). Khi prior thay đổi, vẫn báo cáo CP15 + Risk18, đồng thời dùng phiên bản bỏ thành phần mới trên **chính prior của ứng viên** làm risk-only cho B1. Tái hiệu chỉnh Q_ctrl cho từng ứng viên trên DEV, dùng cùng prior tham chiếu để đo KL. Không dùng tham số Q_ctrl của RCD-05 cho thuật toán khác.

**Tình trạng ban đầu.** RCD-05 có ΔSVP so với M3 là +0,0041 / +0,0046 nhưng p Holm bằng 1,0 ở cả hai. Cận dưới ΔAccuracy là −5,00 / −14,37 điểm phần trăm. Phân rã đối xứng SVP hậu nghiệm so với M3 trên 40 cặp prompt–seed mỗi model cho yield +0,01240 / +0,00703 và phần khoảng cách có điều kiện −0,00832 / −0,00244. Đây là các thành phần của ΔSVP. Chúng khác với chênh lệch thô giữa hai trung bình conditional dissimilarity.

## 4. Cách đo và bác bỏ giả thuyết

**Ngân sách.** Dream-v0-Instruct-7B và LLaDA-8B-Instruct, BF16, cùng checkpoint, tokenizer, prompt, stop IDs, role map, evaluator và lịch ghi. Rank trước nucleus, nhiệt độ rank và sample 0,6, top-p 0,95, loại MASK. K=8 lượt độc lập. CoverageQA và bộ ngắn L=64, T=32. InfChat L=128, T=64. Một cấu hình cho tất cả model và task. Giữ trọng số, không dùng nhãn trong decoder, không rerank, không chia sẻ thông tin giữa lượt sinh, không thêm forward. Báo thời gian, VRAM và NFE thực. Low-NFE k≈4/8 và block transfer là các kiểm tra riêng. Tách k vị trí ghi khỏi K lượt sinh.

**A.** Sao lưu đúng quy tắc của [analyzer](../../scripts/analyze_stage2f.py#L474). Trung bình seed trong từng prompt, kiểm định đổi dấu ghép cặp hai phía 10.000 lần cho hai đối chiếu SVP với M3, Holm 0,05. Bootstrap ghép cặp 5.000 lần cho CI 95%, seed thống kê 42. Bộ ngắn F3 có 24 prompt, chấm compliance theo ràng buộc từng câu. Giữ cách gọi Short32 lịch sử. Distinct-K-Valid dùng greedy BGE-M3, cosine ≥0,85. Báo cả connected components như kiểm tra độ nhạy.

**B1.** Mỗi prompt và seed lấy m bằng số hit nhỏ hơn giữa hai nhánh. Với h hit và tần số nhóm h_g, tính chính xác

$$U(m)=\sum_g\left[1-\binom{h-h_g}{m}/\binom{h}{m}\right].$$

Đặt U(0)=0. Khi m=1 cả hai nhánh cho 1. Giữ các cặp này trong trung bình và công bố số prompt có m≥2. Báo thêm số nhóm, xác suất hai lượt đúng khác nhóm trên hỗ trợ chung, Recall@8, accuracy và ba tầng số nhóm chuẩn ≤5, 6–15, >15. So với từng đối chứng B1, yêu cầu thêm cận dưới 95% ΔAccuracy ≥−0,03. Đây là tiêu chuẩn khoa học bổ sung.

**B2.** Câu hợp lệ theo filter substantive và Rep4 từng câu <0,05. Dùng BGE-M3 như F3. Với f là tỷ lệ cặp hợp lệ và d là khoảng cách cosine trung bình trên các cặp đó, SVP=fd theo prompt. Khi có dưới hai câu hợp lệ, SVP=0 và d không xác định. So sánh d trên các cặp prompt–seed đủ điều kiện ở cả hai nhánh, trung bình các seed đủ điều kiện trong từng prompt. Công bố số bị loại. Phân rã ΔSVP trên hỗ trợ chung thành Δf·(d₁+d₀)/2 và Δd·(f₁+f₀)/2. Giữ riêng phần ngoài hỗ trợ chung. Không nhân hai trung bình toàn dataset.

**Kiểm định B mới.** Với kết luận phục hồi trên cả hai task, khóa một họ gồm 8 đối chiếu rollout (2 model × 2 đối chứng × 2 endpoint B1/B2) và 2 đối chiếu fork (mỗi model một). Yêu cầu hiệu ứng dương và p Holm <0,05 trên họ 10 phép thử, cùng quy tắc đổi dấu và CI theo prompt như A. Không bỏ ô thiếu hoặc chọn seed đẹp. Báo kích thước hiệu ứng và CI. Không tuyên bố hiệu ứng lớn chỉ vì p nhỏ. Đây là yêu cầu cho claim mạnh, không áp ngược lên F3. C1/C2 chấm thứ hạng bằng ước lượng điểm. Muốn claim ưu thế thống kê ngoài paper phải kiểm định riêng cả 18 đối chiếu C bằng Holm, cùng đơn vị prompt.

**Fork và đối chứng.** Tại lịch sử đầu tiên trên quỹ đạo Strict Det mà luật mới kích hoạt và còn lựa chọn thực sự, so một hành động của ứng viên với risk-only cùng prior, sau đó cùng Strict Det. Dùng 8 continuation mỗi nhánh, ghép RNG theo vị trí và bước, resample action mỗi lượt. Endpoint fork là ΔU(m) trên CoverageQA. Công bố tỷ lệ prompt đủ điều kiện và số có m≥2. Không có lịch sử đủ điều kiện thì chưa xác nhận được cơ chế. Đối chứng âm khi tắt can thiệp phải tái tạo luật tham chiếu. Ghi TV, KL, exposure, confidence, lexical opportunity, vị trí và thời điểm. Một cặp đổi token hay đổi nhóm chưa chứng minh phân phối bớt tập trung.

**Matching mới.** Dùng cùng trạng thái DEV phân tầng Det/PL15 và early/mid/late. Khóa Q_ctrl trước đánh giá. Trên replay cùng lịch sử, yêu cầu từng model × task có sai lệch tuyệt đối của trung bình KL và exposure không vượt 10% trị tuyệt đối trung bình ứng viên, với dung sai tối thiểu tương ứng 0,001 nat và 0,00001 exposure. Báo cả sai lệch trên quỹ đạo tự sinh và theo pha. Nếu thất bại matching, ghi rõ giới hạn nhận dạng và không công bố B như bằng chứng đặc hiệu theo vai trò. Dung sai là quy ước nghiên cứu mới, không phải định lý về tương đương. Matching trung bình không cô lập hoàn toàn cơ chế.

## 5. Nghĩa vụ chứng minh trước khi giao implementation

| Thuộc tính khóa | Chứng minh bắt buộc cho từng phương pháp | Kiểm tra phản ví dụ |
|---|---|---|
| Bảo toàn luật token cục bộ | Với S độc lập token vừa lấy khi biết H, chứng minh P(Yᵢ=v \| i∈S,H)=pᵢ(v\|H) khi xác suất chọn dương. | Hai token cùng vị trí, một phổ biến và một hiếm. |
| Khám phá thứ tự | Luật xác suất chuẩn hóa trên tập đúng k vị trí, full support của prior, mô tả support sau can thiệp và điều kiện không suy biến. | k=0, k=1, k=M, confidence bằng nhau hoặc rất lệch. |
| Bảo vệ nội dung trước biên | Định nghĩa rủi ro theo stop đầu tiên, tính cả phần đã ghi. Nếu dùng xấp xỉ, chứng minh chiều và sai số. | Stop ở đầu, toàn stop, không stop, nhiều stop, canvas đã có biên. |
| Cơ hội ghi nội dung | Nêu đại lượng được bảo vệ, chứng minh tính khả thi và cận dưới tại từng trạng thái, nêu rõ phạm vi nhìn thấy. | Không có lexical mass, sàn không hoạt động, vị trí đã bị che. |
| Giới hạn can thiệp | Chứng minh nghiệm tối ưu hoặc cận sai số, quay về tham chiếu khi tín hiệu biến mất và cận KL/TV thực sự sử dụng. | Hai vị trí đều lexical nhưng chỉ một có nhiều token cạnh tranh. |
| Thuộc tính bổ sung của thế hệ mới | Chỉ rõ điều kiện khiến xác suất hành động mong muốn tăng nghiêm ngặt, yếu tố nào giữ cố định, trường hợp không có hướng khả thi. | Entropy cao do nhiễu, hai alias cùng nghĩa, alternative sai, content sớm khóa sai hướng. |
| Khả năng thực thi | Chứng minh luật lấy mẫu đúng, chi phí thời gian/bộ nhớ theo M,k và số vòng giải, không thêm NFE. Nếu tuyên bố tương đương solver cũ phải đạt hoặc giải thích chênh lệch với O(kM+IM) sau tính tín hiệu. | Đối chiếu liệt kê đầy đủ trên canvas nhỏ, kiểm tra số học và phân phối. |

**Cầu nối cần chứng minh.** Với lịch sử H cố định và cùng continuation, gọi K_g(S) là xác suất kết thúc đúng ở nhóm g sau hành động S. Khi đổi P thành Q trong một bước,

$$p_Q(g)-p_P(g)=\sum_S[Q(S)-P(S)]K_g(S).$$

Đây là luật xác suất toàn phần. Nếu các hành động trao đổi xác suất có cùng K_g cho mọi g, mọi mức tăng proxy đều vô hiệu ở cấp nhóm. Với a là tỷ lệ đúng và π là phân phối nhóm khi đúng, ở cùng a>0 và K≥2, chuyển khối lượng ε từ nhóm i sang j với 0<ε≤(πᵢ−πⱼ)/2 làm tăng

$$\mathbb E[N(K)]=\sum_g[1-(1-a\pi_g)^K].$$

Thật vậy, đạo hàm của mỗi số hạng theo π_g là Ka(1−aπ_g)^{K−1}, giảm nghiêm ngặt theo π_g. Trong quá trình chuyển, đạo hàm theo ε dương cho đến khi hai khối lượng bằng nhau. **Điều kiện chuyển khối lượng cần bằng chứng riêng.** Token entropy, confidence, TV hay sàn lexical không tự suy ra điều kiện đó. Mọi định lý cũ phải được kiểm lại nếu đổi prior, score, support hoặc constraint.

## 6. Quy tắc phát triển và dừng

1. **Lặp trên DEV.** Giữ 30 prompt mỗi task và 24 câu ngắn. Dùng seed 101/202 cho tất cả arm và seed 303 cho fork DEV. Bổ sung baseline còn thiếu trên cùng prompt và seed. Lưu cả lần thất bại. Thử từng thay đổi có đối chứng. Prior, thời điểm, tín hiệu và dạng constraint có thể đổi. Mục tiêu, evaluator và guardrail giữ nguyên.
2. **Chọn một ứng viên.** Yêu cầu các chiều hiệu ứng A/B/C trên DEV, guardrail dạng điểm và bằng chứng can thiệp trước khi chuyển tiếp. Không tối ưu p-value. Nếu nhiều ứng viên cùng đạt, ưu tiên SVP thấp nhất giữa hai model cao hơn, tiếp theo là Recall@8 thấp nhất cao hơn, rồi chi phí thấp hơn.
3. **Xác nhận độc lập.** F3 404/505 đã được xem. Chỉ dùng để mô tả lịch sử. Trước lượt xác nhận mới, cần khóa một tập prompt độc lập ngoài Phase C, ID/hash, cỡ mẫu theo độ chính xác cần thiết, seed và toàn bộ cấu hình ứng viên cùng baseline. Chưa có tập này thì dừng ở kết luận DEV. Thêm seed trên cùng prompt không tạo tập độc lập. Mỗi tập xác nhận dùng một lần. Không chạy lặp đến khi p đạt.
4. **Phase C.** Chỉ sửa freeze bằng quyết định riêng. Giữ primary InfChat 50 prompt, secondary CoverageQA 95, short sealed 30, Clean margin −0,05 và các cam kết transfer trong II-E. Không lấy test làm tín hiệu thiết kế. Không dùng kết quả low-NFE hay block để thay ô chính thất bại.

Thay đổi khóa này cần phiên bản mới, lý do và thời điểm trước dữ liệu đánh giá tiếp theo. Không sửa ngược tiêu chí để đổi kết luận cũ. Tài liệu không giao triển khai thuật toán cụ thể.
