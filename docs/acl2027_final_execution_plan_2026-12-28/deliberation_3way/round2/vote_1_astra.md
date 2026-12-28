# VÒNG 2 — ASTRA 6.3 | FINAL BINDING VOTE

**Phán quyết: Option A, đúng hạn, tối đa 5 thực nghiệm, một lượt Verification Gate rồi nộp. Tôi nhượng bộ về AR baseline và quy mô validation. Tôi giữ quyền VETO mọi đề xuất biến tuần cuối thành một chu kỳ nghiên cứu mới.**

## 1. Đồng thuận khóa cứng ngay — Lock Immediately

- **Option A — Mechanistic Analysis-First.** `SCOUT` là operational probe, `List-only` là đối chứng trung tâm. Xóa toàn bộ claim universal decoder, SOTA và Pareto superiority.
- **Nộp ARR `2027-01-04 AoE`, nhắm ACL 2027 Main.** Bác Option B và Option C. Không kéo dài thêm một chu kỳ để cứu method.
- **Ưu tiên causal validity và reproducibility.** Sửa alias, `rank_chunk_size`, RNG reuse, schedule confound, parallel terminal commit và latency trước khi diễn giải kết quả.
- **Cắt khỏi main** `Infinity-Chat`, `SVP`, self-check, `Eq. (5)`, `Fork-First`, Replay. Xóa sạch `M3`/`LFstart2`. Cấm tuning `β`, hyperparameter sweep, block-diffusion, predictor `b̂` và backbone MDLM thứ ba.
- **Thu gọn main xuống ≤8 trang, ≤5 hình.** Công khai adaptive reuse từ `122` configurations, overlap và giới hạn generalization.

## 2. Phản biện trực tiếp — Challenge / Veto

### (a) AR baseline — Claude thắng, Neon vượt ngân sách

**CHẠY đúng một AR model, HARD CAP 4 GPU-giờ.**

Tôi rút lệnh cấm tuyệt đối của Astra Vòng 1. Claude đúng ở điểm một đối chứng AR nhỏ có giá trị giải thích ngay cả khi MDLM không thắng.

Chọn `Qwen2.5-7B-Instruct` đối chiếu `Dream-7B`, chạy `Det`, sampling và `List-only`-style trên CoverageQA đã sửa scorer. Báo cáo `#Ans`, Acc và collapse rate với cùng `K=8` khi áp dụng được.

**VETO Neon E5** với hai AR model, thêm `Prompt-5` và held-out mới. Một cặp đủ cung cấp contextual baseline. Một cặp cũng chưa đủ chứng minh tính diffusion-exclusive, nên cấm claim này bất kể kết quả.

### (b) Eq. (3) — Giữ phương án Astra

**GIỮ heuristic đúng như implementation, XÓA mọi claim Bayes-optimality.**

- **VETO Claude** sửa thành `σ(s(v))`. Nếu implementation đang dùng phép biến đổi khác, sửa công thức sẽ tạo bất nhất giữa manuscript và code hoặc buộc chạy lại method mới.
- **VETO Neon** xóa trắng công thức trong khi heuristic vẫn quyết định cách chọn token. Reviewer phải tái lập được probe.

Mô tả chính xác scoring function đang chạy, ghi rõ đây là heuristic, chuyển derivation không hợp lệ ra khỏi bài. Không đổi một dòng thuật toán để cứu diễn giải toán học.

### (c) Held-out 150–200 câu — Claude thắng tuyệt đối

**VETO Astra #3 của chính tôi và Neon E4. Chốt 40 câu prefix-free có sẵn, kiểm chứng tay toàn bộ.**

Neon tính GPU-hours nhưng bỏ sót chi phí annotation, reference completeness, alias normalization, template deduplication và kiểm tra tokenizer. Sau lỗi `106/3,150` alias, mở thêm 200 câu trong bảy ngày là quyết định sai về quản trị chất lượng.

Đặc biệt, lọc theo `Det Acc ≥30%` như Neon đề xuất còn tạo selection bias theo năng lực model.

Khóa danh sách 40 câu trước khi chạy, loại required opening, kiểm tra reference và alias thủ công, công khai nguồn và overlap. Không tuyển câu theo kết quả decoding.

**Giá phải trả:** đây là robustness check trên dữ liệu tái sử dụng. Không được gọi là independent held-out validation. Nếu thiếu mẫu `b≥2`, bỏ general branch-point claim.

### (d) Kết quả âm — VETO Neon

**Cả bốn kết quả âm phải xuất hiện trong main text.**

| Kết quả | Cách trình bày bắt buộc |
|---|---|
| `63-Claude` | Một dòng negative transfer, gồm effect size và CI đã kiểm toán. |
| `QAMPARI-500` | Một dòng nêu thất bại và floor effect. |
| `EGI-16` | Trong bảng chính, đối chiếu cùng wall-clock. |
| `Prompt-5` | Trong bảng chính, công khai kết quả vượt probe nếu vẫn đúng sau rerun. |

Appendix chứa protocol và bảng chi tiết. Tôi cũng bác phần Claude K5 nếu việc chuyển QAMPARI xuống Appendix khiến main không còn đề cập thất bại.

`List-only` giữ gần nguyên `#Ans` là bằng chứng gợi ý cho discovery. **VETO suy luận của Neon** rằng riêng kết quả này đã chứng minh quan hệ nhân quả tại branch point.

### (e) Kỳ vọng — Claude thắng về mức điểm

**Chốt ARR `3.0–3.5`. Findings khả thi, Main có cơ hội.**

VETO mục tiêu bắt buộc Clear Accept `≥3.8–4.0` của Neon. Từ `2.5` hiện tại, bảy ngày đủ để sửa validity và clarity, chưa đủ để bảo đảm novelty hoặc independent generalization.

Tôi cũng bác chữ “chắc chắn” trong dự báo Findings của Claude. Không có reviewer score nào được bảo đảm trước.

## 3. Nhượng bộ — Concessions

1. **Nhượng Claude về AR.** Tôi đã đánh giá thấp giá trị giải thích của một contextual baseline chi phí thấp. Chấp nhận thêm một model với ngân sách khóa cứng.
2. **Nhượng Claude về validation.** Tôi rút yêu cầu 150 câu mới và điều kiện independent replication bắt buộc trước khi nộp. Đổi lại, manuscript phải hạ mức generalization tương ứng.
3. **Nhượng Neon về causal control.** Chấp nhận đưa `k=1` thành control bắt buộc để trực tiếp kiểm tra giả thuyết parallel commit gây ra cú rơi `31→32`.

## 4. FINAL BINDING VOTE — KHÓA CUỐI CÙNG

### Bản sắc bài báo

*First Token, Last Choice?* nghiên cứu vị trí và thời điểm token commitment làm thu hẹp tập đáp án đúng trong masked diffusion trên short-QA, sử dụng `List-only` và `SCOUT` để đo hệ quả thực dụng của hiện tượng này.

### Kỳ vọng và lịch nộp

| Thời gian | Công việc khóa cứng |
|---|---|
| `28–29/12` | Sửa bug, audit 40 câu, khóa protocol và endpoint. |
| `30/12–01/01` | Hoàn tất đúng năm thực nghiệm. |
| `02/01` | Freeze số liệu, thu hẹp claim theo kết quả. |
| `03/01` | Một lượt Verification Gate, đóng PDF. |
| `04/01 AoE` | Nộp ARR, nhắm Main với kỳ vọng `3.0–3.5`. |

### Hạng mục #0 — Sửa bug, **0 thực nghiệm mới**

Dự toán `4–6h B200` cho rerun cần thiết. Alias round-trip đạt `3,150/3,150`, sửa `rank_chunk_size`, tính lại metric bị ảnh hưởng, thống nhất latency, sửa `Eq. (3)`, citation status và anonymity. Không giữ số cũ nếu scorer mới làm thay đổi kết luận.

### Danh sách thực nghiệm FINAL — HARD CAP 5/5

Khóa `K=8`, paired bootstrap theo question, `95% CI`, Holm correction cho primary tests. `D(j)` là chênh lệch `#Ans` giữa các trajectory lấy token độc lập và dùng chung token tại vị trí `j`, cùng marginal distribution.

| # | Thực nghiệm | GPU dự toán | PASS / STOP |
|---|---|---:|---|
| **#1** | Controlled first-token intervention, so `D(1)−D(2)` trên nhóm `b=1`, hai MDLM, matched schedule. | `6–10h B200` | **PASS** nếu `Δ≥0.10`, CI dưới `>0` cả hai. **STOP** claim tổng quát nếu không đạt. |
| **#2** | Clean timing intervention, visibility `1/16/31`, frozen schedule, fresh RNG, control `k=1`. | `10–16h B200` | **PASS** nếu `D_early−D_late≥0.10`, CI dưới `>0` cả hai. **STOP** timing claim trên model thất bại. |
| **#3** | Prefix-free robustness trên đúng 40 câu đã audit. Đo phân phối `b` và collapse theo vị trí. | `3–5h B200` | **PASS** nếu first-content-token chiếm `≥70%` cả hai và hiệu ứng cùng chiều #1. **STOP** khái quát hóa nếu thất bại. |
| **#4** | AR contextual baseline, duy nhất `Qwen2.5-7B-Instruct`. | `≤4h 3090/B200` | **PASS** khi có đối chiếu hợp lệ, bất kể thắng thua. **STOP** khi chạm trần giờ, không thêm model. |
| **#5** | Fair comparison, `top-p=0.95` thống nhất cho sampling arms, giữ `β` cố định, gồm `EGI-16`, `Prompt-5`, `List-only`, `SCOUT`. | `4–6h B200` | **PASS** khi cùng protocol, chi phí và metric minh bạch. **STOP** mọi nỗ lực tối ưu để đảo thứ hạng. |

**Tổng trần 41 GPU-giờ thực nghiệm, 47 GPU-giờ gồm sửa lỗi.** Đây là dự toán kế hoạch. Nếu chỉ một MDLM vượt causal test, thu hẹp claim về model đó.

### Danh sách ĐỎ — CẮT BỎ & CẤM LÀM THÊM

- Dataset mới, 150–200 câu mới, AR thứ hai, MDLM thứ ba.
- `AR+SCOUT`, `EGI-32/64`, predictor `b̂`, block-diffusion.
- `β` sweep, temperature sweep, cấu hình thứ 123.
- `Infinity-Chat`, self-check, LLM-judge, `Eq. (5)`.
- Bayes derivation mới, decoder mới, leaderboard mới.
- Vòng phản biện mở rộng hoặc thực nghiệm cứu kết quả âm.

### Stop-Loop Rule — Có hiệu lực tuyệt đối

Hoàn tất `#1 → #5`, thực hiện **DUY NHẤT MỘT Verification Gate** kiểm tra scorer, RNG, schedule, text–table–figure consistency, reproducibility từ raw predictions, citation, anonymity và mức độ tương xứng giữa claim với bằng chứng.

Kết quả âm dẫn đến xóa hoặc thu hẹp claim. Lỗi vệ sinh dẫn đến sửa lỗi. Không trường hợp nào được sinh `#6`.

**Khóa số liệu ngày `02/01`. Khóa PDF ngày `03/01`. Nộp ngày `2027-01-04 AoE`. Không Vòng 3.**