# Phạm vi thực nghiệm của paper V3.3

Bản đề xuất để rà soát trước khi chỉnh manuscript và triển khai Phase B. Tài liệu dựa trên [bản thảo V3.3](PAPER_MANUSCRIPT_DRAFT_V3.3.md), [đặc tả scope](PROBLEM_SCOPE_V3.3_FINAL.md), [kết quả Phase A](PHASE_A_FINAL_REPORT.md) và được khóa thống nhất trong [Kế hoạch Thực nghiệm Bổ sung](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md).

## 1. Câu hỏi nghiên cứu

Khi truy vấn một masked diffusion LLM nhiều lần trên cùng một prompt, **quy tắc dừng và thứ tự mở khóa token làm thay đổi bao nhiêu đáp án hợp lệ có thể quan sát được?** Phép so sánh chính giữ nguyên trọng số, prompt và ngân sách suy luận của từng checkpoint. Mỗi lượt sinh độc lập.

Bài tập trung vào hai hiện tượng ở thời điểm giải mã.

1. **Giảm tỷ lệ phản hồi dùng được (*usable yield*).** EOS quá sớm có thể tạo câu rỗng hoặc cụt. Chặn EOS quá mạnh có thể gây sinh quá dài hay lặp. Phase A quan sát lỗi EOS ở vị trí đầu khi bật TAPS trên Dream.
2. **Tập trung trong các phản hồi hợp lệ (*within-valid concentration*).** Decoder có thể sinh đủ lượt hợp lệ nhưng lặp quanh ít đáp án hoặc ý tưởng. Phase A quan sát dấu hiệu này trên LLaDA, kể cả sau khi cân bằng số lượt trả lời đúng theo prompt.

Trong paper, *reachability* chỉ độ phủ quan sát được với một decoder và số lượt lấy mẫu hữu hạn. Phạm vi chính là masked diffusion trên toàn bộ khung đáp án (*full-canvas*). Các câu hỏi về ảo giác khi nén bước, suy giảm tri thức đuôi dài, huấn luyện lại và lấy mẫu có phối hợp giữa các lượt nằm ngoài phạm vi phép thử chính. [Bằng chứng và giới hạn của Phase A](PROBLEM_SCOPE_V3.3_FINAL.md)

## 2. Model và vai trò đối chứng

| Nhóm | Checkpoint | Vai trò |
| --- | --- | --- |
| Masked dLLM full-canvas, khởi tạo từ AR | **Dream-v0-Instruct-7B**, kèm Dream-v0-Base-7B | Instruct vào bảng method chính. Base là đối chứng chẩn đoán. Dream khởi tạo từ Qwen2.5 và là ca chính để khảo sát lỗi dừng sớm. [Paper Dream](https://arxiv.org/html/2508.15487v1) |
| Masked dLLM full-canvas, huấn luyện từ đầu | **LLaDA-8B-Instruct**, kèm LLaDA-8B-Base | Instruct vào bảng method chính. Base là đối chứng chẩn đoán. LLaDA là ca chính để khảo sát sự tập trung vào ít đáp án đúng. [Paper LLaDA](https://arxiv.org/abs/2502.09992) |
| AR tham chiếu | **Qwen2.5-7B-Instruct** cho Dream và **Llama-3.1-8B-Instruct** cho LLaDA, kèm các bản Base tương ứng | Tham chiếu chất lượng và độ phủ ở quy mô gần nhau. So sánh Base/Instruct dùng cho phân tích chẩn đoán. [Thiết lập V3.3](PAPER_MANUSCRIPT_DRAFT_V3.3.md) |
| Block diffusion, kiểm tra chuyển giao & lặp lại | **SDAR-8B-Chat-b32** và **LLaDA2.0-mini** *(tùy chọn `LLaDA2.0-flash`)* | Chạy đối chứng thuần thứ tự mở khóa ở `CovQA K=32` trước (Card 2, [Runbook](PHASE_B_ORDER_CONTROL_RUNBOOK.md)). Nếu tín hiệu rõ, mở rộng thêm `INFINITY-CHAT` và `short_suite` trước khi khóa Chặng 2. [Paper SDAR](https://aclanthology.org/2026.findings-acl.1110/) · [Paper LLaDA2.0](https://arxiv.org/abs/2512.15745) |

Dream và LLaDA đại diện cho hai nguồn khởi tạo trong cùng chế độ giải mã full-canvas. Kết quả có thể cho thấy tính nhất quán hoặc khác biệt giữa hai họ. Việc quy khác biệt cho nguồn khởi tạo đòi hỏi đối chứng huấn luyện riêng. Đối chứng chính để xác định tác động của decoder là các cấu hình giải mã chạy trên **cùng checkpoint**.

## 3. Dataset, split và ngân sách

| Dataset | Validation | Test | Mục đích |
| --- | ---: | ---: | --- |
| **CoverageQA** | 20 câu | 95 câu | Độ phủ factual trên câu hỏi có nhiều đáp án đúng. Yêu cầu một đáp án mỗi lượt. [SimpleStrat/CoverageQA](https://proceedings.nips.cc/paper_files/paper/2025/hash/a99cbe298888dc87029faa80eb10d2b9-Abstract-Conference.html) |
| **INFINITY-CHAT100** | 20 câu | 50 câu | Đa dạng ngữ nghĩa giữa các phản hồi dùng được cho cùng một prompt mở. [Artificial Hivemind](https://arxiv.org/abs/2510.22954) |
| **Short-answer suite** | 24 câu đã dùng để chẩn đoán | Lát cắt mới cần khóa trước | Kiểm tra tuân thủ yêu cầu ngắn, đúng định dạng và tránh sinh quá dài. [Gate B](PROBLEM_SCOPE_V3.3_FINAL.md#4-locked-phase-b-handoff--pre-committed-gate-b-ready-to-execute) |

- **Split.** Dùng `val_unseen` cho Phase B và giữ 145 câu `test_unseen` cho Phase C. Toàn bộ PopQA trong manifest đã được dùng cho phát triển và nằm ngoài bảng chính. [Split manifest](SPLIT_MANIFEST.json)
- **Số mẫu.** Bảng chính dùng $K=8$. Phân tích độ phủ CoverageQA dùng $K=8,16,24,32$. Giữ cùng tập prompt và khóa trước cách lấy mẫu cho các đối chứng. [Phân tích K-scaling Phase A](PHASE_A_FINAL_REPORT.md)
- **Ngân sách & Nhiệt độ đề xuất.** Giữ native BF16 và cấu hình đã chạy cho C10 (`CoverageQA`: $L=64, T=32$; `INFINITY-CHAT100`: $L=128, T=64$; kiểm tra độ nhạy ở $T=L$ với cùng $L$). Vì Phase A chạy dLLM ở $T=0.6$ nhưng AR ở $T=1.0$, **Card 1** ([Kế hoạch Thực nghiệm Bổ sung](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md)) bổ sung đối chứng đồng nhiệt độ ở **cả $T=0.6$ và $T=1.0$** trước khi khóa mốc AR cho Chặng 2. So sánh decoder trên cùng checkpoint ở cùng ngân sách và báo NFE thực tế. [Protocol đã chạy](../../configs/r6_protocol.yaml)

## 4. Metric cho bảng kết quả chính

Đề xuất lấy **coverage recall** từ SimpleStrat cho CoverageQA và **cosine trung bình theo cặp** từ Artificial Hivemind cho INFINITY-CHAT. Ở mỗi tác vụ, báo cạnh metric đa dạng một tỷ lệ chất lượng có mẫu số là **toàn bộ lượt sinh**. Như vậy có thể đọc riêng độ phủ hoặc mức đồng nhất và tỷ lệ phản hồi đúng hoặc dùng được.

| Dataset | Cột kết quả chính | Định nghĩa và ý nghĩa |
| --- | --- | --- |
| **CoverageQA** | **Coverage Recall@8 ↑**, Per-draw Accuracy ↑, Empty Rate ↓ | Recall theo SimpleStrat là **số nhóm đáp án đúng phân biệt quan sát được trong 8 lượt / tổng số nhóm đúng tham chiếu**. Dùng cùng matcher và gộp bí danh về cùng nhóm. Accuracy là **số lượt khớp đáp án đúng / 8**, tính cả các đáp án đúng lặp lại. Lượt rỗng và lượt sai đều có mặt trong mẫu số của accuracy. [SimpleStrat §5.2 và phụ lục B](https://arxiv.org/html/2410.09038) · [Matcher CoverageQA](../../src/metrics/knowledge.py) |
| **INFINITY-CHAT** | **Mean Pairwise Cosine (clean outputs) ↓**, Clean Response Rate ↑, Empty Rate ↓ | Với từng prompt, tính cosine của embedding giữa mọi cặp phản hồi khác chỉ số cùng qua bộ lọc, rồi lấy trung bình. Cosine thấp hơn biểu thị phản hồi ít giống nhau hơn theo embedder. Clean Response Rate là **số lượt qua lọc / 8**. Cách đo cosine theo cặp có tiền lệ; điều kiện lọc và lựa chọn embedder là phần của protocol này. [Artificial Hivemind §3](https://arxiv.org/html/2510.22954v2#S3) · [Quality-filtered diversity, Karouzos và cộng sự §3.3](https://arxiv.org/html/2604.16027#S3.SS3) |
| **Short-answer suite** | **Strict Compliance ↑** | Tỷ lệ lượt sinh thỏa tất cả ràng buộc kiểm chứng được của prompt, gồm định dạng, độ dài và đáp án kỳ vọng khi có. Áp dụng nguyên tắc chấm strict của IFEval trên bộ câu hỏi riêng của dự án. [IFEval](https://arxiv.org/abs/2311.07911) · [Mã chấm short-answer](../../src/metrics/short_answer.py) |

### Quy tắc tính và diễn giải

1. **Dùng prompt làm đơn vị thống kê.** Tính từng metric theo prompt rồi lấy trung bình các prompt. Dùng bootstrap ghép cặp theo prompt để báo chênh lệch method với C10 và CI 95%, riêng Dream và LLaDA. Với các tỷ lệ theo lượt, mẫu số trên mỗi prompt luôn là 8. `Empty Rate` là tỷ lệ chuỗi văn bản rỗng sau khi bỏ ký hiệu đặc biệt theo quy tắc trích xuất đã khóa và cắt khoảng trắng.
2. **Tách tỷ lệ qua lọc khỏi cosine có điều kiện.** Dùng cùng bộ lọc văn bản và cùng phiên bản BGE-M3 cho mọi decoder. Bộ lọc clean hiện hành yêu cầu ít nhất ba từ, qua kiểm tra chuỗi từ chối và có `Rep4 < 5%` trên từng phản hồi. Đây là bộ lọc tự động; mức liên quan, độ hoàn chỉnh và số ý hợp lệ cần đối chiếu bằng audit mù hai người chấm ở Phase C. Dùng cosine trực tiếp với vector chuẩn hóa L2. Nếu một prompt có dưới hai mẫu clean, cosine của prompt đó không xác định. Khi so với C10, lấy cùng những prompt có ít nhất hai mẫu clean ở **cả hai phía** và báo số prompt đó. Clean Response Rate luôn được báo trên toàn bộ prompt. [Bộ lọc Phase A](../../scripts/analyze_phase_a_complete_s4.py) · [Định nghĩa nhãn](../../src/metrics/knowledge.py) · [Rubric audit](MASTER_EXECUTION_ROADMAP.md)
3. **Đọc kết quả theo claim.** Recall tăng và accuracy giữ được hỗ trợ claim mở rộng độ phủ factual. Cosine có điều kiện giảm và clean rate giữ được hỗ trợ claim giảm đồng nhất trong các phản hồi qua lọc. Audit Phase C kiểm tra xem khác biệt embedding có tương ứng với nhiều ý hợp lệ hơn hay không. Nếu cosine giảm trong khi clean rate giảm, báo rõ đánh đổi. Mức giảm cosine tự nó chỉ mô tả những phản hồi còn qua lọc.
4. **Giữ chất lượng và chi phí dễ kiểm tra.** Báo `Rep-4 = 1 − số 4-gram từ phân biệt / tổng số 4-gram từ` trên từng phản hồi, lấy trung bình theo prompt, và báo kèm tỷ lệ rỗng để diễn giải. Báo NFE thực tế cho mỗi decoder trên cùng checkpoint. [Su và cộng sự, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/871cae8f599cb8bbfcb0f58fe1af95ad-Paper-Conference.pdf) · [Plan, Verify and Fill](https://arxiv.org/abs/2601.12247)

### Metric chẩn đoán và liên hệ với Phase A

| Phân tích phụ | Vai trò |
| --- | --- |
| **Distinct Groups theo $K$ và equal-hit rarefaction** | Dùng hình độ phủ theo $K$ để kiểm tra tốc độ tìm nhóm mới. Rarefaction cân bằng số lượt đúng giữa hai decoder trên từng prompt để kiểm tra chênh lệch về số nhóm ở cùng ngân sách lượt đúng. Báo cả số prompt có lượt đúng ở hai phía. [Hurlbert, 1971](https://doi.org/10.2307/1934145) · [Mã rarefaction](../../scripts/analyze_b0_closure.py) |
| **`NR@8` và `SymValidPair`** | Giữ trong phân tích nối với Phase A. `NR@8` dùng mẫu số $\min(8,G_q)$ và `SymValidPair` gộp tỷ lệ cặp qua lọc với độ khác biệt trong các cặp. Hai chỉ số có định nghĩa riêng trong protocol V3.3. [Scope V3.3](PROBLEM_SCOPE_V3.3_FINAL.md) · [Mã các chỉ số](../../src/metrics/h1_h2.py) |
| **Từ chối, câu cụt và quá dài** | Báo ở bảng chẩn đoán theo nhãn tự động và kiểm tra trên lát cắt đã chấm tay. Dùng các nhãn để giải thích thay đổi của tỷ lệ phản hồi dùng được. [Thiết kế audit](MASTER_EXECUTION_ROADMAP.md) |

Khi báo lại `SymValidPair`, chấm C10 và ứng viên bằng cùng evaluator. Script S4 dùng $1-\cos$ trực tiếp, còn hàm dùng chung chặn vào $[0,1]$. Khi so với trị số công bố ở bài khác, kiểm tra cả split, số lượt sinh, matcher, bộ lọc và embedder. [Script S4](../../scripts/analyze_phase_a_complete_s4.py) · [Hàm dùng chung](../../src/metrics/h1_h2.py)

### Bố cục bảng

- **Bảng kết quả chính.** Hai panel riêng cho Dream và LLaDA. Các dòng cốt lõi gồm `C00` (decoder gốc trong protocol), **`C10` (EOSER đơn lẻ, tắt TAPS)**, `SAS+COE` và AR tham chiếu tương ứng.
- **Bảng ablation.** `C10`, `SAS-only`, `COE-only` và `SAS+COE`. Báo chênh lệch ghép cặp theo prompt và khoảng tin cậy, riêng cho từng model. `SAS-only` thay quy tắc dừng, `COE-only` thay quy tắc chọn vị trí, và cấu hình kết hợp dùng để đo tương tác.
- **Hình phân tích cơ chế.** Đường độ phủ theo $K$ và kết quả cân bằng số lượt đúng theo prompt, kèm số prompt có dữ liệu ở cả hai phía.

### Quan hệ với Gate B

Đây là đề xuất cho **bảng chính của paper**. Gate B đã khóa trong V3.3 vẫn được ghi nhận theo `SymValidPair`, `NR@8` và các ngưỡng chất lượng hiện hành. Nếu chuyển Gate B sang bộ metric trên, cần khóa lại tiêu chí trên validation trước khi mở test. Biên −0,025 của `NR@8` gắn với mẫu số cũ; Coverage Recall@8 cần biên riêng nếu dùng cho kiểm định non-inferiority. [Gate B trong V3.3](PROBLEM_SCOPE_V3.3_FINAL.md)

## 5. Hai điểm cần chốt khi sửa manuscript

1. **Đồng bộ kích thước canvas với lượt chạy thực tế.** V3.3 ghi INFINITY-CHAT $L=256$. Tệp quỹ đạo C10 của cả Dream và LLaDA ghi $L=128,T=64$, khớp runner và protocol. Đề xuất mô tả $L=128$ cho kết quả đã chạy và dùng $L=256$ như kiểm tra độ nhạy nếu triển khai. [Bản thảo V3.3](PAPER_MANUSCRIPT_DRAFT_V3.3.md) · [Runner B0](../../scripts/run_phase_b0_colab.py) · [Protocol](../../configs/r6_protocol.yaml)
2. **Giới hạn cách diễn giải mốc 22 so với 45 nhóm của LLaDA ở $K=32$.** Hai cấu hình `C11` và `const05` khác cả chính sách EOS, cách chọn vị trí và ngân sách thực tế (32 so với 64 NFE). Kết quả cho thấy độ phủ có thể thay đổi trên cùng trọng số. Để quy hiệu ứng riêng cho thứ tự mở khóa, so **`COE-only` với `C10`** ở cùng chính sách dừng và NFE. [Metadata C11](../../results/phase_b0/b0_s3_llada_phuclk30/b0_e58_llada_c11_k32/run_meta.json) · [Metadata const05](../../results/phase_b0/b0_s3_llada_phuclk30/b0_e58_llada_const05_k32/run_meta.json)

Đóng góp hiện có là chẩn đoán sự suy giảm độ phủ tại lúc giải mã trên Dream và LLaDA. Đóng góp phương pháp sẽ dựa vào kết quả Phase B và xác nhận trên tập giữ kín ở Phase C.
