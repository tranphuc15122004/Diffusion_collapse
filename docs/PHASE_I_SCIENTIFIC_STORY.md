# Phase I — Từ lựa chọn token đến khả năng tiếp cận đáp án đúng

**Đề xuất biên tập ngày 16/12/2026, dựa trên commit `8eeab16`.** Tài liệu này tổ chức lại [bản thảo](v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.2_DRAFT.md) và bằng chứng validation. Kết quả đã khóa, giao thức Phase C và lựa chọn phương pháp hiện hành được giữ nguyên.

## Điều reviewer nên nhớ

> Choosing positions independently of sampled token identities removes a local source of selection bias. It leaves open a second question. Which valid answers remain reachable when content and stopping decisions compete for the same write budget?

Ở cùng checkpoint và ngân sách, thay quy tắc ghi có thể thay đổi tập đáp án đúng thu được. Tại một vị trí được chọn với xác suất dương, việc chọn vị trí độc lập với token vừa lấy mẫu bảo toàn phân phối token cục bộ. Thứ tự ghi vẫn có thể thay đổi trạng thái mà mô hình nhìn thấy ở bước sau. RCD cho phép kiểm tra liệu cạnh tranh giữa nội dung và kết thúc có giải thích một phần hiệu ứng đó hay không.

**Điểm cần sửa trong sơ đồ.** Hai cơ chế cùng tác động trong một bước và lặp qua nhiều bước. Vẽ một nhánh cho ảnh hưởng của danh tính token lên quyết định chọn vị trí, một nhánh cho ảnh hưởng của vị trí được chọn lên nội dung còn hiển thị và trạng thái kế tiếp. Nét đứt cho liên hệ từ cạnh tranh vai trò tới mất nhóm đáp án. Ghi rõ RCD kiểm tra liên hệ này. Tránh vẽ hai bộ lọc độc lập nối tiếp hoặc đánh đồng entropy token với tri thức đúng.

## Ba câu hỏi, ba phép đối chiếu

| Câu hỏi | Đối chiếu chính | Kết luận có thể bảo vệ | Giới hạn |
|---|---|---|---|
| RQ1. Giữ trọng số và K cố định, decoder có thay đổi nhóm đáp án đúng thu được? | CoverageQA theo từng prompt. Đọc số nhóm cùng accuracy, macro Recall@8 và độ phủ ở cùng số lượt đúng. | Có các cấu hình cho tập đáp án quan sát được khác nhau ngay cả khi tổng số lượt đúng bằng nhau. | Base dLLM so với AR đặt bối cảnh trước alignment. Khác checkpoint nên chưa tách được ảnh hưởng decoder. |
| RQ2. Xếp hạng theo token vừa lấy mẫu làm thay đổi xác suất ghi như thế nào? | Kernel và replay ở cùng trạng thái. So LCR với Strict TPP riêng trong Det và PL20. | Khi xác suất được chọn phụ thuộc danh tính token, phân phối token đã ghi có thể bị méo. | Token xác suất thấp có thể sai. Tỷ lệ được ghi cao hơn chưa đồng nghĩa độ phủ đúng cao hơn. |
| RQ3a. Sau Strict TPP, thứ tự còn quan trọng đến đâu? | Strict TPP Det so với Strict TPP PL20 trong cùng panel. Dùng PL15 của II-C như đối chiếu bổ sung riêng. | Có tín hiệu thay đổi độ phủ, khác nhau giữa hai model. | Chưa có cơ sở nói mọi policy identity-blind đều bị collapse. |
| RQ3b. Phần thay đổi đó đến từ cạnh tranh với EOS hay phụ thuộc ngữ cảnh giữa các token nội dung? | Kiểm tra can thiệp EOS đã có và fork chung lịch sử. So sánh RCD với risk-only và đối chứng đã hiệu chỉnh. | Đây là điểm chuyển tiếp từ Phase I sang Phase II. | Cần quan sát thay đổi nhóm đáp án đúng sau can thiệp. Độ dài, EOS và lexical opportunity chỉ là biến trung gian. |

RQ3a và RQ3b là hai bước của cùng một câu hỏi. Nếu thứ tự có tác động mà can thiệp vào vai trò không cải thiện độ phủ, giữ phát hiện về thứ tự và giới hạn kết luận về EOS.

## Bảng chính đề xuất cho Phase I

[Gate B1-A](../results/phase_b_gate_b1/GATE_B1_REPORT.md#L3), CoverageQA validation, 20 prompt, 8 lượt mỗi prompt, seed 42, BF16, nhiệt độ 0,6 và top-p 0,95. Mỗi dòng giữ một yếu tố cố định. Các dòng dùng lại cùng dữ liệu, không phải các lần tái lập độc lập.

| Model | Thay đổi | Đúng / 160 | Nhóm | Macro Recall@8 | Nhóm sau equal-hit | Prompt có ≥2 hit ở cả hai |
|---|---|---:|---:|---:|---:|---:|
| Dream | LCR → TPP, Det | 94 → 97 | 25 → 27 | 7,84 → 8,25% | 25,00 → 26,79 | 13 |
| Dream | LCR → TPP, PL20 | 100 → 100 | 31 → 37 | 8,60 → 9,80% | 30,88 → 35,48 | 15 |
| Dream | Det → PL20, TPP | 97 → 100 | 27 → 37 | 8,25 → 9,80% | 26,88 → 33,78 | 13 |
| LLaDA | LCR → TPP, Det | 99 → 101 | 22 → 23 | 8,13 → 8,44% | 22,00 → 22,00 | 14 |
| LLaDA | LCR → TPP, PL20 | 99 → 96 | 22 → 29 | 8,19 → 8,04% | 21,00 → 27,00 | 13 |
| LLaDA | Det → PL20, TPP | 101 → 96 | 23 → 29 | 8,44 → 8,04% | 21,75 → 26,00 | 13 |

**Ví dụ mở bài.** Trên Dream ở PL20, tổng số lượt đúng bằng nhau nhưng phân bổ theo prompt khác nhau. Sau khi cân bằng số lượt đúng trong từng prompt, chênh lệch còn khoảng 4,60 nhóm. Giữ cả dòng Det để người đọc thấy độ lớn hiệu ứng phụ thuộc cấu hình.

**Ví dụ giới hạn.** Trên LLaDA ở PL20, thêm 8 nhóm ở các câu có trên 15 đáp án chuẩn nhưng mất 1 nhóm ở câu chỉ có 3 đáp án (`covqa_112`, 2 lượt đúng xuống 0). Mất nhóm đó làm macro Recall@8 giảm 1/3 ÷ 20, tức 1,67 điểm phần trăm, lớn hơn tổng phần tăng ở các câu rộng. Giữ câu này trong phân tích. Đưa một dòng về kích thước tập đáp án vào RQ1 thay vì chờ tới phần đánh giá phương pháp.

**Cách tái lập.** [CSV theo prompt](PHASE_I_B1A_CONTRASTS.csv) chứa 6 cặp × 20 prompt. Dùng [predictions B1-A](../results/phase_b_gate_b1/val_unseen/panel_b1_a), ghép ID validation, [matcher](../scripts/analyze_b0_closure.py#L34) và [kỳ vọng siêu bội chính xác](../src/metrics/stats.py#L288) tại số lượt đúng nhỏ hơn của mỗi cặp trong từng prompt. Cộng số nhóm theo prompt và lấy trung bình recall qua 20 prompt. Không so trực tiếp rarefaction giữa hai dòng vì ngân sách ghép thay đổi. Đây là tái phân tích mô tả. [C6](v3.4.3_sw_vcd_acl2027/09_STAGE1_PREMETHOD_CLOSURE_REPORT.md#L101) vẫn có 0/4 đối chiếu đạt đồng thời các điều kiện chính.

## Ba điểm cần rà trước khi đưa số vào bản thảo

1. **Tách hiệu ứng.** Tỷ số 31–115× trong [Table 4b](v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.2_DRAFT.md#L149) đổi cả LCR/TPP và Det/PL20, lại chia các tỷ lệ đã làm tròn. Với cùng PL20, số token đuôi được ghi trên cùng tập ứng viên CoverageQA là [791 → 2.958 ở Dream](../results/stage1_premethod/matched_state_replay/matched_state_replay_dream.json) và [31 → 233 ở LLaDA](../results/stage1_premethod/matched_state_replay/matched_state_replay_llada.json), tương ứng 3,74× và 7,52×. Đây là tỷ lệ cục bộ, không phải mức tăng số đáp án.
2. **Đồng nhất cách xếp hạng.** [Replay](../src/matched_state_replay.py#L115) dùng điểm LCR sau top-p và Strict TPP trước top-p. Metadata B1-A ghi rank_apply_top_p=True cho cả hai. Để tách riêng ảnh hưởng danh tính token, ưu tiên replay nhỏ với cùng top-p ở cả hai nhánh, giữ cùng logits, ứng viên và lịch ghi. Nếu chưa có, trình bày đối chiếu replay hiện tại như hiệu ứng của hai cấu hình hoàn chỉnh.
3. **Đồng nhất estimator.** [Dòng 158 của draft](v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.2_DRAFT.md#L158) ghi rarefaction Dream 35,51 so với 30,88. Tính lại theo công thức chính xác cho 35,48 so với 30,88. Ghi rõ estimator và tái tạo cả kiểm định trước khi trích p-value. Không chuyển p-value của Recall sang Groups hoặc rarefaction.

## Sắp xếp nội dung theo vai trò

| Vị trí | Bằng chứng |
|---|---|
| Main — Fig. 1 | Bài toán K lượt, hai đường tác động lên commitment và câu hỏi còn mở. |
| Main — Fig. 2 | So sánh giữ trọng số, số lượt đúng, số nhóm và equal-hit. Base/AR chỉ cần một câu bối cảnh hoặc ô nhỏ. |
| Main — Fig. 3 | Kernel và replay. Tách Det khỏi PL20. Dẫn lại bảng B1-A thay vì đếm thêm một bằng chứng độc lập. |
| Main — Fig. 4 | Phần còn lại sau TPP và phép thử giải thích bằng EOS. [Dream Strict Det](../results/stage1_premethod/STAGE1_PREMETHOD_REPORT.md#L5) giảm rỗng 10% xuống 0 khi cấm EOS đầu, Clean vẫn 0,831 và SVP 0,107 ở độ chính xác báo cáo. Một dòng về displacement và chi phí EOSER là đủ. |
| Main — Fig. 5 hoặc bảng | Hiệu ứng tăng thêm của sàn so với CP15 + Risk và Q_ctrl, accuracy và độ phủ. Chỉ điền sau khi kiểm chứng. Nếu thiếu dữ liệu, dùng bảng giới hạn bằng chứng và bỏ hình tổng kết thành công. |
| Appendix | TAPS, toàn bộ Base/Instruct, nhiệt độ và K, LockIn, order entropy, factorial, Option A, quét tham số, chứng minh solver, runtime và kết quả đầy đủ theo support. |
| Archive nội bộ | Diễn tiến RAC → SW-VCD → RCD, lịch sử debug, log vận hành. Giữ công khai baseline RAC cuối, lý do chọn cấu hình, kết quả âm liên quan và lịch sử đổi endpoint. |

**Ba lớp metric.** CoverageQA dùng Recall@8, accuracy và equal-hit để đọc kết quả. InfChat dùng SVP cùng xác suất cặp hợp lệ và độ khác biệt có điều kiện. Tail acceptance, exposure, A₁ và displacement chỉ giải thích cơ chế. Clean, Rep4, Short32, độ bền evaluator, GeoPPL và chi phí kiểm tra tác dụng phụ. Thứ tự trình bày không thay đổi [primary endpoint Phase C](../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md).

## Quyết định trước khi mở rộng

[II-A3](../results/stage2_phase2a/PHASE2A_REPORT.md#L174) không thu được fork CoverageQA ở cả hai model. [WS-3/E7](v3.4.3_sw_vcd_acl2027/09_STAGE1_PREMETHOD_CLOSURE_REPORT.md#L41) chỉ xét các trường hợp có phân nhánh EOS. Giữ các kết quả này đúng phạm vi. Ưu tiên [sửa F2](RCD_SCIENTIFIC_REVIEW_2026-12-16.md#L161), xác nhận hai nhánh có A₁ khác nhau và đo nhóm đáp án sau nhiều continuation ở cùng lịch sử. Không chạy lại toàn bộ Phase I.

Bản thảo có thể giữ ba đóng góp ngay cả khi RCD cho kết quả âm. C1 đo sự phụ thuộc của độ phủ vào decoder. C2 xác lập méo phân phối cục bộ và kiểm tra giới hạn của việc bỏ lọc token. C3 dùng RCD để kiểm tra giả thuyết cạnh tranh vai trò. Chỉ thêm kết luận khôi phục nhóm đáp án khi kết quả thực tế hỗ trợ.
