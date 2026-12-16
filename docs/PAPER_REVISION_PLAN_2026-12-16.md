# 01. Định hướng điều chỉnh paper

**Which Answers Remain Reachable? Confidence-Role Entanglement in Diffusion Language Models**

Đề xuất biên tập và kiểm chứng ngày 16/12/2026 · Workspace v3.4.3 · Mốc mã nguồn `8eeab16`

## Quyết định trọng tâm

Giữ một câu hỏi xuyên suốt nghiên cứu. **Với cùng trọng số và cùng số lần sinh, quy tắc chọn vị trí ghi làm thay đổi khả năng tiếp cận những đáp án đúng nào, và vì sao?**

Hãy mở bài bằng một quan sát trên Dream. Với cùng 160 lượt sinh, hai decoder cùng trả lời đúng 100 lần. Một decoder tìm được 31 nhóm đáp án đúng, decoder kia tìm được 37. Khi cân bằng số lượt đúng trong từng câu hỏi, chênh lệch vẫn còn khoảng 4,60 nhóm. Đó là lý do cần đo cả số lần trả lời đúng lẫn những đáp án đúng mà người dùng thực sự nhận được.

Đây là ví dụ trên validation. LLaDA cho thấy một giới hạn quan trọng. Số nhóm tăng trong khi độ phủ trung bình theo câu hỏi giảm nhẹ. Cả hai kết quả cần xuất hiện cạnh nhau.

## Ba đóng góp cần giữ

1. **Hiện tượng.** Đo khả năng tiếp cận đáp án trong ngân sách hữu hạn. Tách mất độ phủ do ít lượt đúng khỏi sự tập trung giữa những lượt đúng.
2. **Cơ chế.** Giải thích cách lọc theo token vừa lấy mẫu làm méo phân phối cục bộ. Kiểm tra phần hạn chế còn lại khi thứ tự ghi chi phối cạnh tranh giữa nội dung và token kết thúc.
3. **Can thiệp.** Dùng Role-Constrained Decoding (RCD) để thử giả thuyết cạnh tranh vai trò. Đánh giá bằng nhóm đáp án cuối cùng, đồng thời kiểm tra độ chính xác, chất lượng và chi phí.

**Ranh giới bằng chứng.** Phase I đã cho thấy sự khác biệt giữa các decoder. Tác động nhân quả của cạnh tranh vai trò lên nhóm đáp án vẫn là câu hỏi mở. Chưa có kết quả Stage II-F trong workspace tại mốc rà soát. [M3 RAC(3,18)](../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) vẫn là phương pháp đã khóa cho Phase C.

## Vị trí trong nghiên cứu liên quan

[LCR và TPP](https://arxiv.org/abs/2609.34509) đã đặt vấn đề lọc token. [A Tale of Two Temperatures](https://arxiv.org/abs/2604.09921) phân tích thứ tự lấy mẫu. [Who Gets Unmasked?](https://arxiv.org/abs/2610.24795) chỉ ra thiên lệch do sampler, còn [Lost in the Canvas](https://arxiv.org/abs/2612.16437) nghiên cứu suy giảm chất lượng theo chiều dài. Điểm cần chứng minh thêm là điều kiện mà cạnh tranh với quyết định kết thúc làm mất nhóm đáp án đúng sau khi đã bỏ lọc theo token.

## Cách dùng tài liệu

Mục 02–04 hướng dẫn viết lại Phase I và nối sang phương pháp. Mục 05–06 quy định rõ các phép thử đề xuất và giới hạn kết luận. Mục 07–08 cung cấp bố cục, đoạn văn mẫu và danh sách việc cần hoàn thành. Đề xuất này giữ nguyên đăng ký thực nghiệm.

# 02. Ba câu hỏi dẫn dắt Phase I

## RQ1. Khi giữ nguyên mô hình, ta còn thay đổi được độ phủ không?

So sánh hai decoder trên cùng checkpoint, prompt, nhiệt độ lấy mẫu, lịch ghi và ngân sách. Đưa số lượt đúng, số nhóm, Recall@8 và độ phủ sau cân bằng lượt đúng vào cùng bảng. Giới thiệu trường hợp Dream rồi đối chiếu ngay với LLaDA.

Dùng [so sánh Base ở cùng nhiệt độ](../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md) để đặt bối cảnh. Khoảng cách số nhóm đã xuất hiện ở các checkpoint Base. Hai trong bốn đối chiếu Base đạt ý nghĩa sau Holm trên **Recall@8**. Do checkpoint và quá trình huấn luyện khác nhau, so sánh này chưa cô lập được tác động của decoder. Tránh gắn p-value của Recall cho tổng số nhóm.

## RQ2. Quy tắc ghi làm thay đổi phân phối token như thế nào?

Ở lịch sử $H_t$, đặt $a_t(i,v)$ là xác suất vị trí $i$ được chọn khi token ứng viên tại đó là $v$. Với vị trí có xác suất được chọn dương,

$$
p_{\mathrm{commit}}(v\mid i,H_t)=
\frac{p_{\mathrm{sample}}(v\mid i,H_t)a_t(i,v)}
{\sum_u p_{\mathrm{sample}}(u\mid i,H_t)a_t(i,u)}.
$$

LCR ưu tiên vị trí có token vừa lấy mẫu đạt xác suất cao. Strict TPP xếp hạng theo xác suất tối đa của vị trí, độc lập với token vừa lấy mẫu. Khi $a_t(i,v)$ không phụ thuộc $v$, phân phối tại vị trí được chọn bằng phân phối lấy mẫu. Bảo đảm này có phạm vi cục bộ. Nó không cố định vị trí được chọn hoặc phân phối ở bước tiếp theo.

Trình bày kernel, replay chung trạng thái rồi đối chiếu đầu ra. Phân biệt token xác suất thấp với đáp án đúng hiếm. Hai đại lượng cần hai phép đo khác nhau.

## RQ3. Bỏ lọc theo danh tính token đã đủ chưa?

**Bước A.** Giữ Strict TPP, đổi thứ tự từ tất định sang ngẫu nhiên. Nếu phân phối đáp án đúng thay đổi, còn một hiệu ứng của thứ tự cần giải thích.

**Bước B.** Kiểm tra hai lời giải thích cạnh tranh. EOS có thể chiếm lượt ghi hoặc che nội dung. Mặt khác, ghi một token nội dung sớm có thể thay đổi ngữ cảnh và khóa hướng trả lời ngay cả khi không có EOS. Hai hiện tượng có thể cùng xảy ra.

Kết thúc Phase I bằng một dự đoán có thể bác bỏ. Nếu cơ hội ghi nội dung bị thiếu góp phần làm mất nhóm đáp án, can thiệp tại đúng trạng thái thiếu cơ hội phải tạo ra thay đổi đo được ở đáp án cuối cùng.

# 03. Bằng chứng nào vào bài chính?

## Một bảng cho sáu đối chiếu

[Gate B1-A](../results/phase_b_gate_b1/GATE_B1_REPORT.md) · CoverageQA validation · 20 prompt × 8 lượt · seed 42 · nhiệt độ 0,6. TPP dưới đây là Strict TPP. Det chọn thứ tự tất định, PL20 dùng Plackett–Luce ở 0,20. Mỗi dòng thay một yếu tố. Sáu dòng dùng lại tám cấu hình.

| Model | Đối chiếu | Lượt đúng | Nhóm | Recall@8 (%) | Equal-hit |
|:------|:------------------------|:---------:|:------:|:-------------:|:-------------:|
| Dream | LCR → TPP, Det | 94 → 97 | 25 → 27 | 7,84 → 8,25 | 25,00 → 26,79 |
| Dream | LCR → TPP, PL20 | 100 → 100 | 31 → 37 | 8,60 → 9,80 | 30,88 → 35,48 |
| Dream | Det → PL20, TPP | 97 → 100 | 27 → 37 | 8,25 → 9,80 | 26,88 → 33,78 |
| LLaDA | LCR → TPP, Det | 99 → 101 | 22 → 23 | 8,13 → 8,44 | 22,00 → 22,00 |
| LLaDA | LCR → TPP, PL20 | 99 → 96 | 22 → 29 | 8,19 → 8,04 | 21,00 → 27,00 |
| LLaDA | Det → PL20, TPP | 101 → 96 | 23 → 29 | 8,44 → 8,04 | 21,75 → 26,00 |

**Cách đọc.** Nhóm là tổng số nhóm đúng khác nhau đếm riêng trong từng prompt. Recall là trung bình tỷ lệ nhóm được tìm thấy trên số nhóm chuẩn của từng prompt. Equal-hit lấy ngân sách đúng nhỏ hơn trong từng cặp rồi cộng kỳ vọng siêu bội. Chỉ so sánh trong cùng dòng. [Dữ liệu theo prompt](PHASE_I_B1A_CONTRASTS.csv) và [quy trình tính](PHASE_I_SCIENTIFIC_STORY.md) được lưu riêng.

Trên LLaDA với PL20, TPP thêm 8 nhóm ở các câu có hơn 15 đáp án chuẩn nhưng mất 1 nhóm ở câu chỉ có 3 đáp án. Riêng tổn thất đó kéo macro Recall xuống 1,67 điểm phần trăm. Giữ ví dụ này trong bài để giải thích vì sao cần phân tầng theo số đáp án chuẩn.

## Ba giới hạn cần nói ngay cạnh kết quả

- **Độ chắc chắn.** Đây là phân tích mô tả. [C6](v3.4.3_sw_vcd_acl2027/09_STAGE1_PREMETHOD_CLOSURE_REPORT.md#L101) có 0/4 đối chiếu đạt đồng thời tiêu chí chính. Không suy ra tính ưu việt chung từ một dòng thuận lợi.
- **Replay.** Ở PL20, tỷ lệ ghi token đuôi tăng 3,74 lần trên [Dream](../results/stage1_premethod/matched_state_replay/matched_state_replay_dream.json) và 7,52 lần trên [LLaDA](../results/stage1_premethod/matched_state_replay/matched_state_replay_llada.json) ở CoverageQA. [Replay hiện tại](../src/matched_state_replay.py#L115) tính điểm trước và sau top-p khác nhau. Cần đồng nhất quy ước để quy riêng hiệu ứng cho việc lọc token.
- **Nguồn số liệu.** Với Dream PL20, kỳ vọng chính xác là 35,48. [Draft](v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.2_DRAFT.md#L158) ghi 35,51. Tái tạo kiểm định theo cùng estimator trước khi xuất bản. Tỷ số 31–115 lần trong draft gộp thay đổi cả thứ tự và cách chọn token.

# 04. Từ giới hạn của TPP đến thiết kế RCD

## Kết quả âm dẫn đường cho phương pháp

Khi cấm EOS ở vị trí đầu, [Dream với Strict TPP Det](../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md#L5) giảm đầu ra rỗng từ 10% xuống 0%. Clean vẫn là 0,831 và SVP vẫn là 0,107 ở độ chính xác báo cáo. Ngược lại, hạ điểm EOS trên diện rộng với EOSER trong đối chiếu C00 → C10 làm Short32 của Dream giảm từ 0,948 xuống 0,792. Hai quan sát này đặt ra yêu cầu giữ được câu trả lời ngắn hợp lệ khi xử lý kết thúc quá sớm.

[II-C](../results/stage2_phase2c/PHASE2C_REPORT.md) cũng cho thấy giới hạn của RAC. So với PL15 trên Dream qua ba seed kể cả seed chọn cấu hình, Clean tăng khoảng 5,4 điểm phần trăm nhưng độ khác biệt giữa đầu ra hợp lệ giảm từ 0,2071 xuống 0,1964. Cần kiểm tra trực tiếp giá trị của việc tạo thêm cơ hội ghi nội dung.

## RCD can thiệp ở đâu?

Với tập $S$ gồm $k$ vị trí sẽ ghi, $P_\tau$ ưu tiên vị trí có độ tin cậy cao. $\bar R$ xấp xỉ rủi ro nội dung bên phải bị che bởi biên kết thúc. $A_1$ là xác suất vị trí trái nhất trong $S$ ghi token lexical trước biên hiện tại. $A_*$ là giá trị khả thi lớn nhất của $A_1$.

$$
\min_Q D_{\mathrm{KL}}(Q\Vert P_\tau)+\lambda\mathbb E_Q[\bar R(S)]
\quad\text{với}\quad \mathbb E_Q[A_1(S)]\geq\eta A_*^2.
$$

Giữ [đặc tả RCD](v3.4.3_sw_vcd_acl2027/RCD_METHOD_SPEC.md#L94) với $\tau=0.15$, $\lambda=18$ và hai mức $\eta$ là 0,02 và 0,05 để sàng lọc. Bài chính cần mục tiêu, trực giác, điều kiện kích hoạt và chi phí. Chuyển chứng minh, quy hoạch động và kiểm định số sang phụ lục.

## Hai giới hạn của can thiệp

**Sàn không tác động.** Với $A_*=0.9$ và kỳ vọng ban đầu 0,10 sau khi phạt rủi ro, khoảng cách tới tối đa là 0,80. Hai sàn 0,0162 và 0,0405 đều đã thỏa. RCD giữ nguyên policy chỉ phạt rủi ro. Cần đo tỷ lệ kích hoạt và mức thay đổi hành động trước khi diễn giải kết quả âm.

**Sàn tác động nhưng không giúp chọn đáp án.** Vị trí luôn ghi “The” và vị trí chia đều xác suất cho bốn thành phố đều có lexical mass bằng 1. Với $k=1$ và cùng rủi ro, prior ưu tiên vị trí đầu khoảng 148 lần. Sàn không phân biệt hai vị trí. Các định lý về cơ hội ghi chưa bảo đảm độ phủ nhóm đáp án.

# 05. Phép thử quyết định của Phase II

## F0 và F1 — Tìm đúng trạng thái, chọn đúng đối chứng

Trên 30 prompt dev mỗi tác vụ, đối chiếu chính sách trên cùng logits và lịch ghi. Đếm tỷ lệ quỹ đạo từng kích hoạt sàn, thời điểm đầu tiên, mức tăng kỳ vọng $A_1$ và khoảng cách biến thiên toàn phần so với policy chỉ phạt rủi ro. Báo cáo theo model và task. Trạng thái hiếm cần được ghi nhận cả tần suất lẫn độ lớn tác động.

| Đối chiếu | Điều có thể suy ra |
|:-----------------------------|:--------------------------------------------------|
| Strict Det → PL15 → CP15 | Tách tác động của thứ tự ngẫu nhiên và họ phân phối chọn tập vị trí. |
| CP15 → CP15 + Risk | Phạt rủi ro biên có giúp đầu ra hợp lệ hoặc tăng độ phủ? |
| CP15 + Risk → RCD | Khi giữ prior và hệ số phạt, sàn lexical đóng góp thêm bao nhiêu? |
| Đối chứng $Q_{\rm ctrl}$ → RCD | Sau khi khớp KL trung bình so với CP15 và exposure trung bình trên dev, can thiệp theo vai trò còn có lợi ích riêng không? |
| RAC → RCD, EGI và TLC | Đánh giá giá trị thực dụng và chi phí. Chỉ thêm SRD khi có cấu hình so sánh phù hợp. |

Khóa tham số đối chứng trước đánh giá. Báo cáo sai lệch còn lại, nhất là ở trạng thái kích hoạt. Hai trung bình bằng nhau chưa bảo đảm hai policy phân bố hành động giống nhau.

## F2 — Từ cùng lịch sử, đáp án cuối có thay đổi không?

1. **Sửa đường chấm trước.** [Runner](../scripts/run_stage2f_b200.py#L987) đọc `answer_groups` thay cho `answers`. Kiểm tra “Oxygen” trên `covqa_012` phải khớp nhóm 4, thêm ca sai và ca thiếu nhãn. Nếu đã có văn bản đầu ra, chấm lại trước khi cân nhắc sinh lại.
2. **Lấy lịch sử trước can thiệp.** Từ một policy tham chiếu cố định, chọn lần đầu sàn kích hoạt và lấy thêm trạng thái không kích hoạt làm đối chứng âm. Giữ cả bước đầu nếu đủ điều kiện. Ghi số prompt được xét, đủ điều kiện và bị loại. [II-A3](../results/stage2_phase2a/PHASE2A_REPORT.md#L174) từng không thu được fork CoverageQA nào.
3. **Phân biệt hai phép thử.** So RCD với CP15 + Risk ở một bước để đo hiệu ứng policy. Với cặp hành động ép buộc, ghép ngân sách, vị trí, confidence và exposure. Tính lại $A_1(S^+)-A_1(S^-)$ sau khi thêm [vị trí chung](../src/phase2f_replay.py#L554). Tách các cặp bằng 0 hoặc đảo dấu.
4. **Giữ cố định lịch sử và cặp hành động.** Sinh nhiều continuation độc lập theo cùng quy tắc tiếp diễn. Lưu nhóm đúng của từng lượt. Ghép theo prompt khi suy luận, tránh coi các nhánh từ cùng câu hỏi là các quan sát độc lập.

# 06. Đo hiệu quả và quyết định mức kết luận

## Tách tỷ lệ đúng khỏi độ đa dạng giữa các đáp án đúng

Với một prompt, gọi $a$ là xác suất đúng mỗi lượt và $\pi(g)$ là xác suất nhóm $g$ trong các lượt đúng. Sau $K$ lượt độc lập, xác suất thấy nhóm $g$ ít nhất một lần là $1-(1-a\pi(g))^K$. Cộng theo nhóm cho số nhóm đúng kỳ vọng. Cả $a$ lẫn $\pi$ đều có thể làm kết quả tăng.

**CoverageQA.** Báo cáo Recall@8, accuracy, tổng nhóm và equal-hit. Bổ sung xác suất hai lượt đúng khác nhóm $1-\sum_g\pi(g)^2$ khi có ít nhất hai lượt đúng. Báo cáo số prompt đủ điều kiện. Không gán 0 cho độ đa dạng chưa ước lượng được.

**F2.** Khóa một tập nhóm tham chiếu $G_0$ lấy từ lượt sinh độc lập, chung cho cả hai nhánh. So xác suất có đáp án đúng ngoài $G_0$ và xác suất ngoài $G_0$ khi đã trả lời đúng. Báo cáo chênh lệch giữa các nhánh cùng tỷ lệ đúng của từng nhánh. Tập lượt đúng có thể thay đổi giữa nhánh. Một nhóm chưa thấy trong mẫu tham chiếu vẫn có thể là nhóm phổ biến.

**INFINITY-CHAT.** Tính SVP theo từng prompt bằng xác suất cặp hợp lệ nhân độ khác biệt trung bình trong cặp hợp lệ, rồi lấy trung bình qua prompt. Báo cáo riêng cả hai thành phần. Đầu ra có nội dung chưa bảo đảm đúng factual.

## F3 và Phase C — Hai quyết định độc lập

**A. Có đủ căn cứ đề nghị thay RAC?** Theo [tiêu chí F3](../scripts/analyze_stage2f.py#L471), trên cả hai model, SVP và số cụm hợp lệ phải tăng so với Det, SVP phải tăng so với M3 qua kiểm định ghép cặp và Holm. Recall@8 phải tăng so với Det, cận dưới 95% của chênh lệch accuracy đạt ít nhất −0,03, Short32 đạt ít nhất 0,85 và Rep4 dưới 2%. Báo cáo các tầng ≤5, 6–15 và >15 đáp án. Đạt F3 cho phép xem xét sửa freeze.

**B. Có thể quy hiệu ứng cho cơ chế?** Đề xuất bổ sung CP15 + Risk và $Q_{\rm ctrl}$ vào [F3 mặc định](../scripts/run_stage2f_b200.py#L121) ở seed 404 và 505. Cần xác nhận can thiệp đủ mạnh, có tín hiệu nhất quán từ fork tới độ phủ cùng số hit, bảo toàn accuracy và kiểm tra mất cân bằng đối chứng. Chốt thước đo, ngưỡng thực tiễn, xử lý thiếu hit và họ kiểm định trước khi đọc kết quả mới.

**Giao thức giữ nguyên.** Seed mới trên 20 prompt validation mỗi task kiểm tra độ ổn định lấy mẫu. [Phase C](../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) giữ 50 prompt InfChat làm đánh giá chính, 95 CoverageQA thứ cấp và 30 câu ngắn kiểm tra tuân thủ. Công khai việc đổi endpoint trong giai đoạn phát triển. Không dùng thứ tự kể chuyện để thay đổi thứ tự xác nhận.

# 07. Bố cục bản thảo và hình chính

## Sửa theo từng phần của manuscript

| Phần | Tỷ trọng | Việc cần làm |
|:---------------------|:--------:|:---------------------------------------------------------|
| Introduction | 12% | Mở bằng hai decoder trên Dream. Nêu ngay giới hạn trên LLaDA. Kết thúc bằng một câu hỏi và ba đóng góp ở mục 01. |
| Related Work | 8% | Tách nghiên cứu về lọc token, thứ tự và kết thúc. Nêu câu hỏi về độ phủ sau khi đã bỏ lọc. |
| Formulation | 10% | Định nghĩa một lượt đúng, nhóm đáp án, ngân sách K, phân phối lấy mẫu và phân phối sau ghi. |
| Analysis | 30% | Thay thứ tự D1–D3 bằng RQ1–RQ3. Mỗi phần có một đối chiếu chính, một giới hạn và một câu dẫn sang phần kế. |
| Method | 15% | Dẫn từ dự đoán ở RQ3 sang risk và sàn. Giải thích khi nào policy không thay đổi. |
| Experiments | 20% | Ưu tiên đối chứng, fork và độ phủ ở cùng yield. Tách validation với test, đối chiếu chất lượng và chi phí. |
| Discussion | 5% | Công bố trường hợp thất bại, ảnh hưởng của kích thước tập đáp án và giới hạn suy luận về tri thức tiềm ẩn. |

Tỷ trọng dùng để cân đối nội dung. Khi rút gọn, giữ các kết quả âm có thể thay đổi cách diễn giải.

## Mỗi hình trả lời một câu hỏi

1. **Quyết định nào làm mất phương án?** Vẽ cùng một bước ghi có hai đường tác động lặp theo thời gian. Dùng nét đứt cho quan hệ giữa cạnh tranh vai trò và mất nhóm đúng còn chờ kiểm chứng.
2. **Cùng số lượt đúng có cùng độ phủ?** Ghép Dream với LLaDA, hiện số hit, nhóm và equal-hit. Base/AR chỉ cần một ô nhỏ hoặc một câu.
3. **Token nào được ghi?** Kernel và matched-state replay, tách Det với PL20. Dẫn lại bảng đầu ra, tránh đếm cùng dữ liệu hai lần.
4. **Sau TPP còn vấn đề gì?** Hiệu ứng thứ tự, thử nghiệm cấm EOS đầu và kết quả fork nếu đủ mẫu. Phân biệt chỉ số trung gian với đáp án cuối.
5. **Sàn đóng góp bao nhiêu?** Vẽ chênh lệch ghép cặp với hai đối chứng, kèm accuracy và bất định. Nếu dữ liệu chưa đủ, dùng bảng giới hạn bằng chứng.

**Phụ lục.** TAPS, nhiệt độ và K, LockIn, thứ tự, phân rã displacement chi tiết, hiệu chuẩn evaluator, quét tham số, chứng minh, block transfer và runtime. **Lưu nội bộ.** Nhật ký phát triển RAC → SW-VCD → RCD và debug. Giữ công khai đối chứng RAC, tiêu chí chọn cấu hình, kết quả bất lợi và lịch sử sửa giao thức.

# 08. Văn bản mẫu và kế hoạch hoàn tất

## Đoạn mở bài tiếng Anh trước Phase II-F

> How many different correct answers can a user obtain from a fixed language model? In a CoverageQA validation comparison, two decoding policies for Dream each produced 100 correct responses across 160 draws. One reached 31 distinct answer groups and the other reached 37. The gap persisted after matching the number of correct draws within each prompt. On LLaDA, reaching more groups coincided with a small decline in mean recall across prompts. These observations motivate a distinction between how often a model answers correctly and which correct answers its decoder makes accessible.

## Đoạn chuyển từ phân tích sang RCD

> A position selector can preserve the token distribution at every selected position and still change which answers emerge. Each write changes the context for later predictions, and an early stop can hide content to its right. We therefore ask whether competition for write opportunities contributes to the remaining concentration of valid answers. Role-Constrained Decoding lets us test this hypothesis by controlling boundary exposure and placing a lower bound on the probability of a lexical write at the leftmost selected position.

## Chọn kết luận theo bằng chứng

| Kết quả quan sát | Cách viết và quyết định |
|:--------------------------------|:-------------------------------------------------|
| Đạt A và B | Đề nghị sửa freeze theo thủ tục. Chỉ khẳng định phục hồi trên model và tác vụ được bằng chứng hỗ trợ. |
| Đạt A, chưa đủ B | Nêu lợi ích đầu ra sử dụng được. Nếu chỉ yield tăng, nói rõ phần đa dạng có điều kiện chưa tăng. |
| Chưa đạt A, có bằng chứng cho B | Giữ RAC. Trình bày RCD như phép thử giới hạn ở trạng thái và model đã khảo sát. |
| Chưa đạt cả hai | Giữ phát hiện Phase I. Phân biệt sàn hiếm kích hoạt, thiếu mẫu và can thiệp đủ mạnh nhưng hiệu ứng nhỏ. |

## Thứ tự thực hiện

1. **Biên tập ngay.** Thay bốn đóng góp trong [draft](v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.2_DRAFT.md#L36) bằng ba đóng góp. Chốt bảng nguồn, kiểm tra top-p và số liệu rarefaction. Tận dụng lại Phase I.
2. **Trước pilot.** Sửa scoring, xác minh chênh lệch thật của hai nhánh, khóa phân tích F2 và điều kiện chọn một cấu hình RCD. Ưu tiên phép thử này trước khi mở rộng benchmark.
3. **Trước test.** Ghi riêng quyết định A và B, kiểm tra split, phương pháp, endpoint và đối chứng. Đưa cả kết quả âm vào bản thảo.

Đọc sâu thêm trong [bản đồ bằng chứng Phase I](PHASE_I_SCIENTIFIC_STORY.md) và [đánh giá RCD cùng audit Stage II-F](RCD_SCIENTIFIC_REVIEW_2026-12-16.md).
