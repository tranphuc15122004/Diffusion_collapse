# Kế hoạch khoá trước, đợt 3: OpenFirst, tám bản nháp độc lập

Viết ngày 24/12/2026, trước khi phương pháp này chạm vào câu test nào.

**Điều phải nói thẳng trong bài.** Hai tập test (CoverageQA test 95 câu, InfChat test 50 prompt) đã được mở trước đó cho các bản khác (LFstart2, `open`, `budget`, HNR) và cho các baseline. Tôi biết điểm trung bình của các bản đó trên tập test. Mọi hằng số dưới đây chọn trên câu dev, theo quy tắc ghi ở phần 2; không có con số nào của tập test được dùng để chọn. Phương pháp này chạy trên tập test đúng một lần.

## 1. Phương pháp
Tám bản nháp độc lập: mỗi bản có số ngẫu nhiên riêng, không bản nào đọc bản khác, không chấm lại, không chọn lại.

1. **Bảng cho token đầu**, lập một lần trước khi giải mã, chỉ từ câu hỏi, nên giống nhau cho cả tám bản:
   - *Lựa chọn*: các token có nội dung khả dĩ nhất ở ô đầu của canvas trống (nhiệt độ 1, top-p 0,95), tối đa 16.
   - *Viết nốt*: mỗi lựa chọn được model viết tiếp bằng hai lượt tham lam trên 16 ô, 8 lựa chọn khả dĩ nhất trước. Nếu chưa tới nửa trong số 8 đó kết thúc trong 12 token thì đây là yêu cầu mở, chưa có câu trả lời để chấm: bỏ phần chấm, bảng chỉ còn p^(1/4) trên 8 lựa chọn đó, tức nhiệt độ 4.
   - *Tự chấm*: model trả lời Yes/No cho từng câu trả lời theo ba cách hỏi: có đủ mọi điều kiện của câu hỏi không; câu trả lời của chính nó trong hội thoại có đúng không; và trong danh sách tất cả các câu trả lời (đọc cả hai chiều), câu nào đúng. Chỉ dùng chính model, không nhãn, không model khác.
   - *Trọng số*: p^(1/4) × (trung bình nhân của ba odds)^2,5. Đây là nghiệm của: tối đa 2,5·E_q[log-odds] − KL(q ‖ p^(1/4) chuẩn hoá).
2. **Bước 1 ghi token đầu của mọi bản nháp**, rút từ bảng, bất kể rút trúng gì. Bản nào mà luật gốc rút trúng token kết thúc ở ô đó thì giữ nguyên token kết thúc, nên bảng không đổi xác suất kết thúc.
3. **Thứ tự.** Tới khi văn bản kết thúc, 16 ô đầu được viết lần lượt từ trái sang; ô thứ hai của mỗi bước lấy từ phía sau, chọn theo LFstart2. Ô được chọn mà không nhìn token vừa rút cho nó. Sau đó là LFstart2 nguyên bản.
4. **Mọi token còn lại**: nhiệt độ 0,6, top-p 0,95, như baseline.
5. **Chi phí.** Mỗi câu gửi tối đa 256 (câu hỏi đóng) hoặc 512 (văn bản mở) chuỗi qua model, như baseline. Số chuỗi dùng để lập bảng được trừ vào số bước giải mã, làm tròn lên theo cả bước tám bản nháp: với 16 lựa chọn là 67 chuỗi, còn 23 bước và 46 ô; với văn bản mở là 17 chuỗi, còn 61 bước và 122 ô. Số lần gọi model thì nhiều hơn 32 và 64 vì phần tự chấm chạy theo lô nhỏ; bài báo cáo cả hai số, đo trực tiếp trên model.

Một cấu hình cho cả hai mô hình và cả hai loại câu hỏi.

**Các chỗ khác khoá của partner (`04_PHASE_II_RESEARCH_LOCK.md`), phải ghi trong bài:**
(a) luật của token đầu không phải luật tham chiếu; (b) thứ tự của 16 ô đầu gần như tất định, không còn là thiên hướng mềm; (c) có thêm lượt chạy để tự chấm, dù nằm trong cùng tổng số chuỗi; (d) canvas ngắn hơn (46 thay cho 64 ô, 122 thay cho 128 ô).
Bản đúng khoá là LFstart2. `lead` giữ nguyên luật của mọi token, canvas và số bước, chỉ vướng (b).

## 2. Chọn hằng số thế nào
Chỉ dùng câu dev đã mở: 50 câu dev của CoverageQA và 120 câu tự soạn `newq2`, mỗi mô hình một lượt đo (`check_probe.py`, 170 câu mỗi mô hình). Từ các số đo đó tính được Acc và Recall@8 kỳ vọng của tám bản nháp độc lập cho mọi công thức.

- *Quy tắc cho độ sắc*: lấy số mũ lớn nhất trên lưới (1; 1,5; 1,75; 2; 2,25; 2,5; 3) mà Recall@8 kỳ vọng vẫn không thấp hơn Recall@8 của EGI ở cả bốn nhóm (hai bộ câu × hai mô hình). Kết quả: 2,5.
- *Độ phẳng 1/4*: giữ giá trị đã dùng từ đầu. Ở cùng Recall@8, các giá trị từ 0 tới 0,4 cho Acc lệch so với 1/4 nhiều nhất 1,1 điểm; từ 0,6 trở lên thì kém đi (tới 3 điểm).
- *16 lựa chọn và ba cách hỏi* so với 8 lựa chọn và một câu hỏi: ở cùng Recall@8, Acc cao hơn trung bình 2,3 điểm [0,8; 3,9] trên bốn nhóm (LLaDA +4,9 và +0,1; Dream +1,2 và +3,1). Cách này được chọn vì cho mức tăng cao nhất trong chín cách đã thử, nên con số đó có phần lạc quan.
- *Nhiệt độ cho yêu cầu mở*: đo trên 30 prompt InfChat dev, seed 101; lấy giá trị có SVP trung bình hai mô hình cao hơn, với điều kiện lặp từ dưới 0,02 và tỷ lệ cặp hợp lệ không thấp hơn quá 0,02. Nhiệt độ 4 so với 1: LLaDA 0,207 và 0,162, hiệu +0,045 [0,023; 0,072]; Dream 0,214 và 0,193, hiệu +0,021 [−0,003; 0,043] (đo bằng bản trước `ftl`, cùng luật cho yêu cầu mở). Lặp từ 0,004 và 0,006; cặp hợp lệ 0,94 so với 0,88 và 0,90 so với 0,92. Chọn 4, trùng với độ phẳng 1/4 ở trên.

Chạy thật trên 50 câu dev, seed 1 (Acc / Recall@8 / số đáp án đúng khác nhau): 

| 50 câu dev, seed 1 | LLaDA | Dream |
|---|---|---|
| **Bản này** | **68,5 / 12,2 / 2,18** | **74,0 / 12,2 / 2,44** |
| Ước tính trước khi chạy | 71,4 / 12,2 / 2,22 | 75,7 / 12,1 / 2,34 |
| Bản trước (`ftl`) | 69,2 / 12,2 / 2,28 | 73,0 / 11,0 / 2,12 |
| LFstart2 | 63,2 / 8,5 / 1,50 | 64,0 / 8,6 / 1,60 |
| DAEDAL | 59,2 / 6,2 / 1,14 | 65,8 / 7,7 / 1,42 |
| Det | 56,2 / 6,2 / 1,04 | 45,0 / 5,1 / 0,86 |

Trên LLaDA, bản này chưa hơn bản trước khi chạy thật; vẫn giữ bản này vì quy tắc chọn dùng cả 170 câu của hai mô hình.
Phiên Codex chạy thêm EGI, TLC10 và Det bằng cùng chương trình trên 30 câu dev mà partner báo cáo (Acc / Recall@8). Dream, 3 seed: bản này 77,2 / 11,6; EGI 57,5 / 8,9; TLC10 65,1 / 8,4; Det 43,9 / 4,5. LLaDA, 1 seed: bản này 68,8 / 9,6; EGI 57,5 / 8,2; TLC10 66,2 / 8,1; Det 63,8 / 4,8, hiệu Acc với Det +5,0 [−7,1; 17,1], chưa kết luận được với 30 câu. EGI của partner trên 30 câu đó có Recall@8 10,1 (LLaDA), cao hơn bản này.
Văn bản mở, 30 prompt dev, LLaDA: SVP bản này 0,207; EGI 0,165; TLC10 0,164; LFstart2 0,159; M3 0,157.

## 3. Chạy gì trên tập test
| Tập | Bản | Seed |
|---|---|---|
| CoverageQA test, 95 câu | `openfirst` (bản chính) | 404, 505 |
| InfChat test, 50 prompt | `openfirst` | 404, 505 |
| CoverageQA test | DAEDAL chạy lại, để có hiệu theo cặp | 404, 505 |
| CoverageQA test | bốn bản đối chứng: `beta0` (cùng bảng, bỏ phần tự chấm, giữ nguyên lựa chọn, độ phẳng, canvas, số bước, thứ tự, nhánh mở/đóng); `nocheck` (không bảng, token đầu ở nhiệt độ 1); `lead` (chỉ đổi thứ tự); `opendet` (cùng bảng, phần còn lại theo thứ tự của Det) | 404, 505 |
| InfChat test | LFstart2 (ô còn thiếu của bảng chính) | 404, 505 |
| CoverageQA test | đo cơ chế token đầu dưới Det (phần C của `PREREG_FINAL.md`, khoá từ trước, chưa chạy) | 1 |

LLaDA và Dream, tám bản nháp. Khoảng tin cậy 95% từ 20.000 lần bootstrap theo câu, lấy trung bình qua các seed trong từng câu trước. So "ở cùng số lượt đúng" thì ghép đúng câu và seed trước, rồi mới trung bình. **LLaDA và Dream báo riêng**; số gộp chỉ là phụ.

## 4. Tiêu chí, viết trước khi chạy
Từng mô hình một:

| Mã | Tiêu chí | Đạt nếu |
|---|---|---|
| T1 | Acc cao hơn mọi baseline | trung bình cao hơn baseline cao nhất trong Det, EGI, TLC, TCT, TAPS, EOSER, SRD, DAEDAL, M3 |
| T2 | Recall@8 cao hơn mọi baseline | như trên |
| T3 | SVP trên InfChat cao hơn mọi baseline | như trên |
| T4 | Recall@8 hơn EGI, M3, Det | cận dưới của hiệu theo cặp > 0 |
| T5 | Không mất Acc so với Det | cận dưới của hiệu theo cặp ≥ −3 điểm |
| T6 | Không lặp | Rep4 trung bình < 0,02 |
| T7 | Nhiều đáp án đúng hơn M3 và Det ở cùng số lượt đúng | cận dưới của hiệu theo cặp > 0 |

Với các baseline chỉ có số trung bình của partner (SRD, TCT, TAPS, EOSER; TLC trên Dream) không có hiệu theo cặp, nên T1–T3 chỉ là so trung bình, phải ghi "cao hơn về trung bình", không ghi "hơn có ý nghĩa thống kê". Baseline có cả số của partner lẫn số chạy lại thì lấy số cao hơn.
Tiêu chí nào không đạt trên mô hình nào thì bài ghi đúng như vậy cho mô hình đó. Không sửa phương pháp sau khi đọc kết quả.

Bảng bỏ từng phần, đọc riêng từng mô hình; một phần được coi là có đóng góp nếu khoảng tin cậy của hiệu không chứa 0:
- tự chấm: `openfirst` − `beta0`, đọc trên Acc;
- luật riêng của token đầu: `openfirst` − `lead`, đọc trên Recall@8;
- thứ tự của phần còn lại: `openfirst` − `opendet`, đọc trên Acc.

## 5. Đo cơ chế: khác biệt giữa các bản nháp gắn với token đầu tới đâu
Mã `share_first.py`, không chạy thêm model, chỉ là mô tả. Tám bản nháp độc lập và `lead` ghi token đầu ở bước 1, nên hai bản tình cờ trùng token đầu có đúng phân phối như hai bản bị buộc dùng chung token đầu. Mỗi câu hỏi một trọng số.
- *Ít nhất*: dùng mọi bản nháp; bản không có bạn cùng token đầu bị tính là khác hoàn toàn (mức tối đa 1). Đây là cận dưới thô. Với 1 − cosine không có mức tối đa hữu ích nên không tính.
- *Trên các token lặp lại*: chỉ các bản có bạn cùng token đầu, nên không nói gì về token hiếm; kèm tỷ lệ bản nháp có bạn.

Dùng `lead` vì ở đó mọi token giữ luật gốc; bản chính đã làm phẳng luật của token đầu nên tự nâng con số này.

| Đo gì, từng mô hình | Ngưỡng | Số trên câu dev (LLaDA; Dream) |
|---|---|---|
| **M5.** Câu trả lời ngắn, `lead`, CoverageQA test, seed 404 và 505, khác câu trả lời, số "ít nhất" | cận dưới của khoảng tin cậy > 50% | 53% [43; 64]; 47% [37; 58] (8 bản mỗi câu; trên test là 16) |
| Như trên, "trên các token lặp lại" | không đặt ngưỡng | 85% [74; 95]; 70% [57; 83] |
| Văn bản mở, `openfirst`, InfChat test, 1 − cosine, "trên các token lặp lại" | không đặt ngưỡng | 22% [13; 31]; 25% [16; 34] (Dream đo bằng `ftl`) |

Mô hình nào không đạt M5 thì không viết "với câu trả lời ngắn, phần lớn khác biệt giữa các bản nháp gắn với token đầu" cho mô hình đó. Với văn bản mở, số dev đã cho thấy phần gắn với token đầu là nhỏ, nên bài không viết câu đó cho văn bản mở. Phép đo này nói khác biệt nằm ở đâu khi token đầu được ghi trước; nó không giải thích vì sao Det nghèo đáp án.

## 6. Khoá
Khoá lúc 16:31, 24/12/2026 (giờ Việt Nam), trước khi có ô nào của `first_test` và `first_test_dream`. SHA-256 (16 ký tự đầu) của các file quyết định kết quả:

| File | SHA-256 |
|---|---|
| `openfirst.py` | `df6fdbbe1c7f4dae` |
| `first.py` | `55b73554412f538c` |
| `opening.py` | `81f817ca00170956` |
| `budget.py` | `5049d2410cb4b67b` |
| `repulse.py` | `6059c477bf3bfadc` |
| `run_parts.py` | `77b9ebbf7541442f` |
| `run_first.py` | `a192336a179d38d5` |
| `run_night.py` | `d2b4f8b03d315528` |
| `run_open.py` | `8b889995488b361c` |
| `run_open_dream.py` | `e2e5ca21c2108f8d` |
| `paper_tables.py` | `9145360ceccb7e2d` |
| `final_report.py` | `f127cd00173dae97` |
| `share_first.py` | `f3773ad516cec448` |
