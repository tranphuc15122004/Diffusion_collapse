# Vòng 1 — Lập trường độc lập

**Chốt Option A. Giữ deadline ARR tháng 1, nhắm ACL Main bằng đóng góp mechanistic analysis. Chấm dứt cuộc đua chứng minh `SCOUT` là decoder vượt trội.**

## 1. Anti-Loop Diagnosis

**Có. Quy trình hiện tại đang luẩn quẩn, và Vòng 2 là bằng chứng định lượng.** Soundness tăng `0.3`, Clarity giảm `0.7`, Reproducibility đứng yên, ARR vẫn `2.5/5`.

Ba nguyên nhân gốc:

| Nguyên nhân | Bằng chứng | Hệ quả |
|---|---|---|
| **Sai thứ tự ưu tiên đóng góp** | Analysis phát hiện `branch point b`, nhưng `SCOUT` luôn chọn vị trí 1. `List-only` giữ gần 99% `#Ans`, nhanh hơn khoảng 7×. | Reviewer có thể bác method mà không cần tranh luận về discovery. |
| **Thêm bằng chứng cho giả thuyết đang thất bại** | QAMPARI-500, 63 câu generated, required opening, `EGI-16` đều làm suy yếu tuyên bố superiority. | Mỗi experimental extension tạo thêm một nghĩa vụ giải thích, trong khi novelty không tăng. |
| **Mở rộng scope trước khi khóa validity** | Adaptive selection từ 122 cấu hình, alias bug ảnh hưởng 40/95 câu, RNG reuse, schedule confound, latency mâu thuẫn 3×. | Reviewer càng đọc kỹ càng tự tin với quyết định Reject. Confidence tăng `4.0 → 4.3` là tín hiệu đáng ngại. |

**Sai lầm chiến lược lớn nhất:** coi mọi reviewer objection là yêu cầu bổ sung thí nghiệm. Nhiều objection phải được giải quyết bằng cách **xóa claim**.

---

## 2. Chốt duy nhất Option A — Mechanistic Analysis-First

### Bản sắc bài báo

Câu hỏi trung tâm:

> Khi nào và tại vị trí nào việc cố định một token trong masked diffusion làm thu hẹp tập đáp án đúng mà mô hình có thể sinh ra?

Ba đóng góp, theo thứ tự:

1. **Localization:** xác định quan hệ giữa first token, answer branch point và answer collapse.
2. **Intervention:** kiểm tra tác động của token commitment và thời điểm token trở nên visible.
3. **Operational implication:** dùng `List-only` và `SCOUT` để định lượng phần lợi ích có thể thu được từ phân phối token ban đầu trên short QA.

Giữ tiêu đề *First Token, Last Choice?*. Đưa tên `SCOUT` xuống đóng góp thứ ba.

### Tại sao bác hai phương án còn lại?

| Option | Phán quyết |
|---|---|
| **A** | **CHỌN.** Tận dụng discovery hiện có, tập trung B200 vào causal controls và independent validation. Có đường đạt Main nếu hiệu ứng tồn tại sau kiểm soát confound. |
| **B** | **BÁC.** Phải đồng thời giải quyết `EGI-16`, `AR+SCOUT`, reference-free localization, transfer và compute fairness. Bốn bài toán nghiên cứu trong 7 ngày. Kết quả hiện tại còn đi ngược giả thuyết superiority. |
| **C** | **BÁC.** Findings ngay vẫn chịu alias bug và causal confound. Dời Main có nguy cơ mất commitment `2027-03-15`. Chưa có lý do từ bỏ cửa Main trước khi kiểm tra trực tiếp discovery cốt lõi. |

**Kỳ vọng thực tế:** bản hiện tại chưa đạt Clear Accept. Option A là phương án duy nhất tôi chọn để theo đuổi Main trong tuần này. Không cam kết điểm bằng số lượng thí nghiệm.

---

## 3. Ba thực nghiệm bắt buộc tối thiểu

Khóa trước protocol, seed, endpoint và ngưỡng quyết định. Dùng `K=8`, hai backbone, paired bootstrap theo question, `95% CI`, Holm correction cho các kiểm định primary.

Định nghĩa `D(j)` là chênh lệch `#Ans` giữa tám trajectory lấy mẫu token độc lập và tám trajectory dùng chung một token tại vị trí `j`. Token chung được lấy từ cùng marginal distribution. Giữ nguyên schedule và ghép cặp randomness ở các vị trí còn lại.

| # | Thí nghiệm tối giản | Đóng Kill-Shot | GPU ước tính | PASS / PIVOT / STOP |
|---|---|---|---|---|
| **1** | **Controlled first-token intervention.** Trên CoverageQA đã sửa scorer, so `D(1)` với `D(2)` ở nhóm `b=1`. Probe hai vị trí từ cùng trạng thái, commitment schedule giống nhau giữa các arm. | First-token effect có thực sự đặc biệt, hay chỉ vì ép các trajectory giống nhau? | `6–10h` B200 | **PASS:** `D(1)−D(2) ≥ 0.10`, CI dưới `>0` cả hai model. **PIVOT:** chỉ một model đạt, thu hẹp claim. **STOP:** cả hai không đạt. |
| **2** | **Clean timing intervention.** Cùng token đã chọn, cùng final commitment, chỉ thay đổi visibility tại step `1/16/31`. Khóa schedule các vị trí khác, RNG streams riêng, loại parallel terminal commit. | `hidden`, `rewritten`, cú rơi `31→32` đều có confound. | `10–16h` B200 | **PASS:** `D_early−D_late ≥ 0.10`, CI dưới `>0` cả hai model. **PIVOT:** một model đạt, bỏ claim phổ quát. **STOP:** cả hai không đạt, xóa timing khỏi đóng góp chính. |
| **3** | **Independent natural validation.** Khóa trước 150 câu mới, không template overlap, không required opening, tối thiểu 50 câu `b≥2` mỗi tokenizer. Lặp intervention #1 tại `1`, `b` và vị trí đối chứng. Dùng reference chỉ để phân tầng và xác định oracle `b`. | Adaptive reuse, overlap `91%/83%`, prefix artifact, natural transfer. | `12–22h` B200 | **PASS:** nhóm `b=1` tái lập #1 và nhóm `b≥2` có `D(b)−D(1) ≥ 0.10`, CI dưới `>0` cả hai model. **PIVOT:** chỉ tái lập first-token effect, bỏ general branch claim. **STOP:** không tái lập first-token effect trên cả hai. |

**Tổng dự toán `28–48 B200-hours`**, chưa bao gồm sửa lỗi và chạy lại số liệu bị ảnh hưởng. Đây là ngân sách kế hoạch, chưa phải runtime đo thực tế. Dùng 3090/A4000 cho scorer, preprocessing, smoke test và kiểm tra reproducibility.

Ngưỡng `0.10` là mức hiệu ứng thực dụng tôi đề xuất khóa trước. Không điều chỉnh sau khi thấy kết quả. Báo cáo thêm Acc và tỷ lệ câu có hit để phát hiện floor effect.

**Không có thí nghiệm thứ tư.** Ba thí nghiệm tương ứng ba câu hỏi khoa học độc lập.

---

## 4. Hard Kill List

| # | Hạng mục | Quyết định |
|---|---|---|
| 1 | Universal SOTA decoder, Pareto superiority | **Xóa** toàn bộ claim. |
| 2 | `AR+SCOUT`, AR benchmark suite | **Cấm chạy.** Đồng thời bỏ claim diffusion-exclusive. |
| 3 | Reference-free predictor cho `b` | **Cấm phát triển** trong chu kỳ này. Oracle `b` chỉ phục vụ analysis. |
| 4 | `EGI-32/64`, thêm latency sweep, tối ưu kernel | **Cấm chạy.** Giữ kết quả bất lợi `EGI-16` và sửa timing sai. |
| 5 | Infinity-Chat, SVP, LLM-judge, self-check | **Đưa xuống Appendix.** Công khai activation `6/50` và `1/50`. |
| 6 | QAMPARI mở rộng, PopQA mở rộng, generated QA bổ sung tùy hứng | **Dừng.** Giữ kết quả âm hiện có trong một bảng limitations. |
| 7 | `β` sweep, temperature sweep, top-p sweep, cấu hình thứ 123 | **Cấm tuyệt đối.** |
| 8 | Fork-First, Replay variants, thêm heuristic decoding | **Thu gọn Appendix.** `List-only` giữ ở main vì trực tiếp thay đổi cách diễn giải. |
| 9 | Bayes-optimality của Eq. (3) | **Xóa claim.** Mô tả đúng heuristic đang chạy, không âm thầm đổi thuật toán. |
| 10 | Thêm backbone, benchmark, citation, figure để tăng cảm giác đầy đủ | **Cấm.** Giảm số hình chính xuống khoảng 4–5. |

`Prompt-5`, `EGI-16` và thất bại transfer **phải được nhắc rõ trong main text**. Thu gọn scope không cho phép chôn bằng chứng bất lợi.

---

## 5. Hợp đồng Clear Accept và cổng dừng

**Điều kiện tiên quyết — sửa vệ sinh trước khi xét gate:** alias round-trip đạt `3,150/3,150`, chạy lại mọi metric bị ảnh hưởng, sửa `rank_chunk_size`, thống nhất latency, xử lý `M3/LFstart2`, Eq. (3), `EGI 0.849`, citation status và anonymity. Không tính những việc này thành nghiên cứu mới.

| Gate | Điều kiện PASS nhị phân |
|---|---|
| G1 | Abstract, Introduction, Conclusion thống nhất một mechanistic contribution. Không còn superiority claim. |
| G2 | Thí nghiệm #1 đạt PASS trên cả hai backbone. |
| G3 | Thí nghiệm #2 đạt PASS trên cả hai backbone, schedule và RNG được kiểm chứng. |
| G4 | Thí nghiệm #3 đạt PASS trên cả hai backbone, không adaptive selection. |
| G5 | Mọi primary result có effect size, paired CI, số câu và correction được khóa trước. |
| G6 | Công khai overlap, 122 configurations, `List-only`, `Prompt-5`, `EGI-16` và negative transfer. |
| G7 | Một lần chạy tái lập từ raw predictions sinh lại toàn bộ bảng chính, không sai lệch ngoài rounding. |
| G8 | Main text trả lời được ba câu hỏi localization, intervention, implication mà không cần đọc Appendix. |

**Quy tắc quyết định:**

- **8/8 PASS → đóng băng và nộp ARR ngay**, mục tiêu ACL Main.
- **G3 hoặc phần branch của G4 thất bại → thu hẹp đúng claim thất bại, nộp với kỳ vọng Findings.**
- **First-token effect không tái lập độc lập → STOP Main.** Không tìm dataset khác để cứu kết quả.

Đây là hợp đồng dừng nội bộ, không phải bảo đảm reviewer sẽ cho Clear Accept.

**Lịch cứng:** `28–29/12` sửa lỗi và khóa protocol, `30/12–01/01` chạy ba thí nghiệm, `02/01` khóa số liệu, `03/01` kiểm tra tái lập và đóng PDF, `04/01 AoE` nộp. Sau ngày `02/01` cấm mở experimental scope.

---

## 6. Hai điểm dự kiến bất đồng mạnh nhất

1. **Tôi phản đối việc coi `AR+SCOUT` và thắng `EGI-16` là điều kiện bắt buộc.** Hai yêu cầu này hợp lý với Option B. Với Option A, chúng tiêu tốn ngân sách nhưng không giải quyết causal validity. Tôi chấp nhận từ bỏ hoàn toàn tuyên bố diffusion-exclusive để loại nghĩa vụ đó.

2. **Tôi phản đối việc hạ mục tiêu xuống Findings ngay từ hôm nay.** Điểm `2.5/5` phản ánh phiên bản đang mang hai bản sắc mâu thuẫn. Chỉ nên hạ mục tiêu sau khi independent intervention thất bại. Ngược lại, tôi cũng không chấp nhận dùng thêm sáu tuần để tiếp tục vá method nếu discovery không đứng vững.

**Phán quyết cuối cùng: cứu discovery, hạ vai trò decoder, khóa ba thí nghiệm, quyết định bằng kết quả và kết thúc vòng lặp.**