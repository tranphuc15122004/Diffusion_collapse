# Lập trường Vòng 1 — Claude Opus 5.5

## 1. Chẩn đoán vòng lặp

**Có, quy trình đang luẩn quẩn.** Vòng 2 thêm 11 file, 5 hình, 12 refs mà ARR vẫn đứng `2.5`, còn Clarity giảm `-0.7`. Đây không phải lỗi thiếu thí nghiệm mà là lỗi định vị bài báo. Có 3 nguyên nhân gốc:

| # | Nguyên nhân gốc | Bằng chứng trong brief |
|---|---|---|
| R1 | **Bài đang tự kiện chính nó.** Bài bán `SCOUT` như một method, nên mọi thí nghiệm mới trở thành một phép thử xem method có thắng không. Và method thua trên mọi held-out. | QAMPARI: `SCOUT` `0.839` thua `TLC` `1.130`, `DAEDAL` `1.005`, `EGI` `0.849`. 63 câu held-out: `-0.41 [-0.64,-0.18]`. `EGI-16` hơn `+0.47/+0.29` ở cùng wall-clock. `List-only` nhanh gấp 7× và Acc cao hơn. `Prompt-5` cũng hơn. |
| R2 | **Vá theo phản biện chứ không vá theo luận điểm.** Mỗi nhận xét đẻ ra một control mới (Fork-First, Replay, LLM-judge, top-p…), và mỗi control lại mở thêm một mặt trận bị chém. | Ghost baselines `M3`/`LFstart2`, độ trễ lệch 3×, `Eq.(3)` sai, mô tả độ trễ mâu thuẫn. Tất cả là lỗi sinh ra trong lúc vá. |
| R3 | **Phân tích và method đứt mạch.** §4 nói về `branch point b`, nhưng method luôn dùng vị trí 1, còn số đo tự nhiên thì `Branch − First ≈ 0`. Reviewer không biết bài muốn dạy điều gì. | `method.tex:4`, `natural.tex`, self-check tắt ở 88%/98% prompt. |

**Kết luận:** thêm thí nghiệm để cứu một method đang thua thì không bao giờ hội tụ. Phải đổi câu hỏi mà bài báo trả lời.

## 2. Chốt bản sắc: **Option A — Mechanistic Analysis-First, nộp `2027-01-04`**

**Luận điểm trung tâm mới:** *"Trong MDLM, đáp án bị 'chốt' rất sớm, tại token nội dung đầu tiên. Đa dạng đáp án bị quyết định bởi lần commit đầu. Một probe tối giản (`List-only`/`SCOUT`) đủ để khai thác điều này trên short-QA, nhưng không phải là một decoder phổ quát."*

**Tại sao chọn A:**
- Biến các kết quả âm hiện có thành bằng chứng. Ví dụ, `List-only` ≈ `SCOUT` và nhanh 7× chính là bằng chứng rằng "đáp án nằm ở commit đầu". Tính trung thực vốn là điểm mạnh 3/3 biên đều công nhận, nên A khai thác đúng thế mạnh đó.
- Không cần thắng `EGI-16`, nên đóng được Kill-Shot 3 bằng cách trình bày trung thực thay vì bằng GPU.
- Khối lượng việc vừa 7 ngày trên `1× B200`: chủ yếu sửa bug, chạy lại, viết lại narrative.

**Tại sao bác B:** cả 4 điều kiện của B (thắng Pareto trước `EGI-16`, `AR+SCOUT`, tự định vị `b`, thắng held-out) đều đang ngược dấu theo dữ liệu hiện có. Muốn đảo ngược phải có method mới, tức là một bài khác. Xác suất làm xong trong 7 ngày gần bằng 0.

**Tại sao bác C:** dời sang chu kỳ sau thì mất ACL 2027 mà không có lý do kỹ thuật, vì phần việc của A làm được trong 7 ngày. Thu hẹp xuống Findings ngay từ đầu cũng không cần thiết: ARR cho phép AC đề xuất Findings, nên cứ nộp Main với framing A, Findings là sàn tự nhiên.

**Kỳ vọng thực tế (nói thẳng):** Clear Accept Main trong 7 ngày là **không thực tế**. Mục tiêu đúng là ARR `3.0–3.5`: Findings chắc chắn, Main có cơ hội. Ai hứa "Clear Accept Main" là đang tiếp tục vòng lặp.

## 3. Thực nghiệm BẮT BUỘC (5 mục)

| # | Thí nghiệm (thiết kế tối giản) | Đóng Kill-Shot | GPU | PASS / PIVOT / STOP |
|---|---|---|---|---|
| E1 | **Vệ sinh và chạy lại số.** Sửa alias round-trip trong `knowledge.py` (106 alias). Bỏ ép `rank_chunk_size=1`, đo lại độ trễ cùng phần cứng. Sửa `Eq.(3)` thành Bayes `σ(s(v))`. Tính lại mọi bảng bị ảnh hưởng. | KS5, KS3 | ~4–6h B200 (chủ yếu chạy lại metric và đo thời gian) | **PASS:** 0 mâu thuẫn số giữa text và bảng. Mọi metric `#Ans`/Acc lệch ≤ 0.05 so với bản cũ, hoặc được cập nhật đồng bộ. **PIVOT:** kết luận §4 đổi dấu thì viết lại claim tương ứng. |
| E2 | **Kiểm định causal sạch cho §4.2.** `rewritten` dùng **seed mới** (≥3 seeds). `hidden` giữ **nguyên schedule vị trí**. Thêm arm **commit 1 token/bước** để tách lỗi parallel commit khỏi cú rơi `31→32`. | KS4 | ~8–10h B200 | **PASS:** hiệu ứng first-token vẫn có CI không chứa 0 trên ≥1 model và cùng dấu trên model còn lại. **PIVOT:** nếu chỉ sống trên LLaDA thì claim thu về "LLaDA-specific". **STOP claim:** chứa 0 trên cả hai model thì xoá §4.2 causal. |
| E3 | **Prefix-free branch test cho §4.1.** Rút từ tập hiện có ≥40 câu **không có tiền tố bắt buộc trong prompt**. Đo phân phối vị trí `b` và cú collapse. | KS4 (confound 18/19) | ~3h B200 | **PASS:** tỉ lệ đáp án được quyết định tại token nội dung đầu tiên ≥70% trên cả 2 model. **PIVOT:** nếu `b` phân tán thì claim đổi thành "collapse do prompt-prefix gây ra". Đây vẫn là một phát hiện, cứ báo cáo trung thực. |
| E4 | **Đối chứng AR (trả lời câu hỏi "tại sao phải dùng diffusion").** Một model AR cỡ tương đương (8B instruct). Chạy `Det`, sampling, `List-only`-style trên CoverageQA + 63 câu held-out. Đo `#Ans` và collapse rate. | KS2 | ~4h (3090/A4000 chạy được với 4-bit, hoặc B200) | **PASS:** báo cáo được collapse của MDLM so với AR là **đặc thù** hay **chung**. Cả hai kết quả đều hợp lệ trong bài phân tích. **FAIL** chỉ khi không chạy. Không đặt điều kiện thắng. |
| E5 | **Bảng Pareto công bằng, trình bày trung thực.** Áp `top-p=0.95` đồng loạt cho cả 5 baseline. Chọn `β` bằng tiêu chí nội tại (không tham chiếu `EGI`). Đưa `EGI-16`, `Prompt-5`, `List-only` vào **chính bảng chính**. | KS3, KS1 | ~6h B200 | **PASS:** bảng đầy đủ, text nói thẳng "`SCOUT` không thắng `EGI-16`/`Prompt-5`". Không có claim SOTA nào sót lại. |

**Tổng:** ~25–30h GPU, xong trước `01-01`. Còn 3 ngày để viết lại.

## 4. HARD KILL LIST

| # | Cắt / Cấm | Xử lý |
|---|---|---|
| K1 | Mọi claim "SCOUT là decoder tốt hơn / SOTA / Pareto-dominant" | **Xoá khỏi** abstract, intro, kết luận |
| K2 | `Infinity-Chat` + `SVP` + self-check + semantic distance (self-check tắt ở 88%/98%, Δ n.s.) | **Xoá khỏi main**. Giữ tối đa một đoạn ngắn trong appendix là negative result |
| K3 | Heuristic `Eq.(5)` (khoá tiền tố + phạt `<eos>`) trình bày như một contribution | **Cắt**, hoặc ghi rõ là engineering trick |
| K4 | Narrative chọn từ "122 cấu hình" | Thu về 1 dòng công khai adaptive reuse trong Limitations |
| K5 | QAMPARI-500 (sát sàn, 3.4% Acc) | **Appendix**, ghi là negative transfer |
| K6 | Fork-First, Replay, LLM-judge, ghost `M3`/`LFstart2` | **Xoá** (ghost baselines) hoặc chuyển appendix |
| K7 | **CẤM** tự định vị `b`, method mới, model thứ 3 của MDLM, dataset mới ngoài E3/E4 | Cấm chạy trong 7 ngày |
| K8 | **CẤM** mở thêm vòng phản biện mù "mở rộng scope" sau khi đạt cổng mục 5 | Chỉ được phép kiểm tra vệ sinh |
| K9 | Số hình `11 → ≤6`, `25 → ≤8` trang main | Gom phần còn lại xuống appendix |
| K10 | Ref "ICLR 2027 To appear" cho arXiv 12/2026, link `momo4382/QAMPARI` | Sửa thành arXiv / ẩn danh hoá |

## 5. Hợp đồng nộp & Cổng DỪNG (8 tiêu chí nhị phân)

| # | Tiêu chí | PASS khi |
|---|---|---|
| G1 | Abstract và intro nêu một luận điểm phân tích duy nhất, không còn chữ "outperforms" nào về `SCOUT` | Có / Không |
| G2 | E1 xong: alias bug, `rank_chunk_size`, `Eq.(3)` đã sửa; độ trễ thống nhất một nguồn | Có / Không |
| G3 | E2 + E3 có kết quả, và claim §4 được viết **đúng mức** theo nhánh PASS/PIVOT | Có / Không |
| G4 | E4 (AR) có mặt trong main | Có / Không |
| G5 | Bảng chính chứa `EGI-16`, `Prompt-5`, `List-only` với top-p đồng nhất | Có / Không |
| G6 | Mục Limitations công khai: adaptive reuse, overlap 91%/83%, thua held-out | Có / Không |
| G7 | 0 ghost baseline, 0 mâu thuẫn số giữa text và bảng (script grep chéo), refs và ẩn danh sạch | Có / Không |
| G8 | Main ≤8 trang, Clarity được 1 người đọc nguội tóm đúng luận điểm trong ≤2 câu | Có / Không |

**Đạt 8/8 thì nộp ngay.** Không có ngoại lệ "thêm một thí nghiệm nữa".

## 6. Hai điểm dự kiến bất đồng

1. **Nộp ngày 04/01 hay dời (A so với C).** Tôi dự đoán ít nhất một biên sẽ đòi Option C vì cho rằng 7 ngày không đủ để làm sạch, và nộp vội thì "đốt" một lượt review. Lập trường của tôi: phần việc của A chủ yếu là **sửa bug và viết lại**, không phải nghiên cứu mới. Dời chu kỳ thì gần như chắc chắn mất ACL 2027, trong khi review ARR tháng 1 vẫn cho feedback hữu ích. Tôi chỉ chấp nhận C nếu E1 làm **đổi dấu** kết luận §4.
2. **Có giữ tên và vai trò `SCOUT` không, và E4 (AR) có bắt buộc không.** Có thể một biên muốn hạ `SCOUT` hẳn thành "List-only probe" và bỏ tên, hoặc ngược lại muốn giữ framing method nhẹ (B-lite). Một biên khác có thể coi E4 là ROI thấp. Lập trường của tôi: giữ `SCOUT` như **operational probe** có tên (để tham chiếu được), nhưng E4 là **bắt buộc**. Câu hỏi "tại sao phải dùng diffusion" là phản biện 3/3 biên đều nêu, và với bài phân tích, kết quả AR theo hướng nào cũng là một phát hiện, nên không có rủi ro thua.
