# OpenFirst có giảm collapse nhờ token đầu không?

Ngày 24/12/2026 · Codex đối chiếu phiên Research của Diffusion_collapse với các lượt phản biện độc lập bằng Claude CLI, `claude-opus-5-6`, effort `high`. Không ghi vào phiên Research đang chạy. Các nhận định dưới đây do Codex kiểm lại trên mã và dữ liệu. Đây là phân tích thăm dò trên DEV.

**Quyết định.** Giữ `ftl` làm mốc chất lượng có tự chấm. Ưu tiên kiểm tra liệu chỉ thay nhiệt độ vị trí 0 có tái tạo được lợi ích này và liệu hiệu quả phụ thuộc thứ tự ghi của dLLM. Với khóa gốc chỉ cho đổi thứ tự, `lead` qua ngưỡng số học A3 trên DEV ở cả hai model, nhưng chưa đủ bằng chứng để chọn nó thay LFstart2. Loại `budget` vì phân bổ lựa chọn giữa tám lượt trái với yêu cầu độc lập.

## Dữ liệu và cách đọc

Đọc kết quả có sẵn từ `first_dev{,_dream}` và `night_log{,_dream}` trên A30. Chỉ nhận nhánh đủ 50/50 câu CoverageQA, cùng chat template, seed 1, tám bản nháp. Kiểm tra ID, số nhóm chuẩn, split, model và backend. Dùng nhãn nhóm đã lưu. [run_night.py](../pool/lfcode/run_night.py#L131) ghi thêm log cho Det và LFstart2. Det ở đây xếp hạng trước top-p, khác `det_post`. Hai runner có cách chia batch khác nhau, nên ghép theo câu và seed không đồng nghĩa các lượt dùng cùng chuỗi số ngẫu nhiên.

DEV50 gồm 30 câu dev_touched và 20 câu có tên val_unseen đã được xem trong quá trình phát triển. Đây không phải xác nhận trên câu mới. Bootstrap ghép cặp theo câu 5.000 lần, seed thống kê 42, CI percentile 95%, chưa hiệu chỉnh chọn biến thể hay nhiều phép thử. Một seed chưa đo được độ ổn định theo seed.

| Model | Nhánh | Acc % | Recall@8 % | Nhóm đúng khác nhau | Token đầu khác nhau |
|---|---|---:|---:|---:|---:|
| LLaDA | Det | 56,25 | 6,18 | 1,04 | 1,84 |
| | DAEDAL | 59,25 | 6,20 | 1,14 | 2,28 |
| | DAEDAL free | 58,75 | 7,50 | 1,34 | 2,76 |
| | LFstart2 | 63,25 | 8,52 | 1,50 | 2,90 |
| | lead | 62,00 | 9,03 | 1,54 | 3,48 |
| | first | 60,75 | 11,39 | 2,04 | 3,80 |
| | first_ask | 64,75 | 11,25 | 2,10 | 3,76 |
| | **ftl** | **69,25** | **12,21** | **2,28** | 3,72 |
| Dream | Det | 45,00 | 5,10 | 0,86 | 2,22 |
| | DAEDAL | 65,75 | 7,70 | 1,42 | 2,28 |
| | LFstart2 | 64,00 | 8,62 | 1,60 | 2,80 |
| | lead | 63,00 | 9,33 | 1,74 | 2,92 |
| | ftf | 72,75 | 11,26 | 2,14 | 3,30 |
| | **ftl** | **73,00** | **10,99** | **2,12** | 3,30 |

Hai cột cuối là trung bình trên câu. Token đầu tính trên mọi lượt, kể cả lượt sai. ΔAcc và ΔRecall theo điểm phần trăm. Equal-hit (EH) đo chênh lệch số nhóm đúng sau lấy mẫu không hoàn lại ở cùng số hit. Với mỗi câu và seed, đặt m bằng số hit nhỏ hơn. Nếu có h hit với tần số h_g thì kỳ vọng là Σ_g [1 − C(h−h_g,m)/C(h,m)]. Giữ cả m=0 và m=1 với chênh lệch bằng 0. Cột n đếm câu có m≥2.

| Model | Hiệu | ΔAcc [95%] | ΔRecall [95%] | ΔEH [95%] | n |
|---|---|---:|---:|---:|---:|
| LLaDA | ftl − DAEDAL | +10,00 [1,50, 19,50] | +6,01 [3,87, 8,67] | +0,775 [0,512, 1,055] | 32 |
| | ftl − Det | +13,00 [4,00, 22,25] | +6,03 [4,49, 7,86] | +0,794 [0,511, 1,113] | 28 |
| | ftl − LFstart2 | +6,00 [−1,25, 13,75] | +3,68 [2,04, 5,56] | +0,581 [0,324, 0,856] | 35 |
| | ftl − lead | +7,25 [0,50, 14,75] | +3,18 [1,13, 5,32] | +0,597 [0,321, 0,904] | 35 |
| | lead − Det | +5,75 [0,25, 11,75] | +2,85 [1,26, 4,73] | +0,249 [0,047, 0,460] | 29 |
| | lead − LFstart2 | −1,25 [−4,25, 1,75] | +0,51 [−0,79, 2,09] | +0,029 [−0,171, 0,227] | 35 |
| Dream | ftl − Det | +28,00 [15,25, 40,75] | +5,90 [3,36, 8,41] | +0,533 [0,263, 0,840] | 28 |
| | ftl − DAEDAL | +7,25 [−5,00, 20,25] | +3,29 [1,91, 4,77] | +0,503 [0,259, 0,783] | 32 |
| | ftl − LFstart2 | +9,00 [−2,00, 20,75] | +2,38 [0,65, 4,22] | +0,335 [0,006, 0,677] | 34 |
| | ftl − lead | +10,00 [0,00, 21,00] | +1,66 [−0,27, 3,50] | +0,199 [−0,099, 0,508] | 36 |
| | ftl − ftf | +0,25 [−2,75, 3,50] | −0,27 [−0,93, 0,20] | +0,004 [−0,060, 0,073] | 42 |
| | lead − Det | +18,00 [9,75, 26,00] | +4,24 [2,30, 6,46] | +0,216 [0,069, 0,381] | 29 |
| | lead − LFstart2 | −1,00 [−5,75, 3,75] | +0,71 [−0,83, 2,39] | +0,063 [−0,171, 0,293] | 35 |

**A3.** So với Det, cả hai model có ΔRecall dương và cận dưới ΔAcc ≥ −3 điểm cho `lead` và `ftl`. Chỉ `lead` trong hai nhánh này giữ lịch và luật token gốc. Chưa có đối chứng EGI cùng cấu hình và seed ở các thư mục trên. Không dùng seed lịch sử để tuyên bố thắng EGI, TLC10, PL15, M3 hay RCD-05. Chưa đủ để kết luận C2 hoặc phục hồi trên cả hai task theo [khóa Phase II](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md#L28).

## Tín hiệu về cơ chế

Trên từng câu có ít nhất hai lượt đúng ở cả hai nhánh, lấy đều một cặp trong các lượt đúng của mỗi nhánh. Gọi D là biến cố khác nhóm đúng, F là khác token đầu. Đẳng thức P(D) = P(D ∩ F) + P(D ∩ Fᶜ) tách đúng hai phần trên cùng mẫu số. Tính hiệu `ftl − lead` rồi trung bình đều theo câu. Đây là phân tích cặp đúng, tách biệt với EH.

| Model | Số câu | ΔP(D) | ΔP(D ∩ F) | ΔP(D ∩ Fᶜ) |
|---|---:|---:|---:|---:|
| LLaDA | 35 | +20,36 [9,52, 31,10] | +20,56 [9,56, 31,25] | −0,20 [−0,92, 0,31] |
| Dream | 36 | +3,18 [−9,02, 14,78] | +4,54 [−7,06, 15,46] | −1,36 [−5,36, 1,20] |

Đơn vị là điểm phần trăm. Trên LLaDA, phần tăng tập trung ở cặp đúng có token đầu khác nhau. Trên Dream, CI còn rộng và ΔEH của `ftl − lead` trên 20 câu val_unseen chỉ +0,022, so với +0,317 trên 30 câu dev_touched. Mức tăng tương ứng của LLaDA là +0,511 và +0,654. Việc nhiều đáp án khác nhau vốn đã bắt đầu khác nhau và việc tự chấm thay đổi thành phần các lượt đúng đều có thể tạo mẫu hình này. Không suy ra quan hệ nhân quả từ phân rã.

Opus đề nghị tách thêm hai xác suất. Tôi bổ sung kết quả vô điều kiện trên đủ 50 câu để kiểm tra ảnh hưởng của việc chỉ giữ câu có hai lượt đúng. Mỗi hàng dùng các câu mà đại lượng xác định được ở cả hai nhánh. Không nhân hai trung bình có mẫu số khác nhau.

| Sự kiện, ftl − lead | LLaDA, điểm % [95%] | Dream, điểm % [95%] |
|---|---:|---:|
| Khác token đầu khi cả hai đúng | +18,50 [6,91, 29,87] · n=35 | +9,68 [−3,29, 21,81] · n=36 |
| Khác nhóm khi cả hai đúng và khác token đầu | +5,90 [−1,32, 15,51] · n=26 | −2,20 [−8,88, 4,17] · n=21 |
| Hai lượt đều đúng và khác nhóm, trên mọi cặp | +10,21 [3,71, 17,43] · n=50 | +11,86 [4,29, 19,36] · n=50 |

**Điểm có thể viết.** Xác suất lấy ngẫu nhiên hai lượt trong tám lượt và nhận được hai đáp án đúng khác nhau tăng từ 22,00% lên 32,21% trên LLaDA và từ 19,50% lên 31,36% trên Dream. Đây là lợi ích thực dụng gồm cả độ đúng và độ đa dạng. Bằng chứng về đa dạng sau khi cân bằng số hit mạnh hơn trên LLaDA. Chưa thấy bằng chứng rõ rằng một cặp đã đúng và đã mở đầu khác nhau sẽ chuyển thành hai nhóm khác nhau thường xuyên hơn.

## Những điểm cần sửa trước khi viết bài

1. [Cấu hình thật](../pool/lfcode/run_first.py#L13) cho thấy `first` và `first_ask` đều thiếu `lead=16`. Tôi đã đính chính giả định này ở vòng cuối với Opus. So sánh hai nhánh đó đổi đồng thời nhiệt độ, tự chấm và lịch sinh. `firstl` vẫn giữ top-8 và khối lượng STOP cũ. `ftl` và `ftf` trên Dream có 400/400 token đầu trùng nhau, nhưng thay cả `lead` và `ends`. Không quy chênh lệch nhỏ cho riêng một tham số.
2. [First](../pool/lfcode/first.py) tăng 32 cho mask trái nhất và trừ 32 cho mask khác trong vùng đầu khi còn đủ điều kiện. Đây là ưu tiên mềm. [Opening](../pool/lfcode/opening.py) có thể đi qua vị trí chỉ có một lựa chọn. Trên dữ liệu `ftl` này, cả hai model đều ghi vị trí 0 ở bước 1 trong 400/400 lượt và chỉ chấm tiền tố rỗng. Trên ứng viên nội dung của nucleus T=1 giới hạn tám token, trọng số tỉ lệ với p^(1/4) × odds(Yes)^1,5 khi bật chấm, với ngoại lệ bỏ trọng số tự chấm theo `ends`. Khối lượng STOP lấy từ luật gốc. Đây là nhiều thay đổi cùng lúc.
3. [Look](../pool/lfcode/budget.py#L100) chạy hai forward điền mỗi cụm tối đa hai ứng viên, rồi [judge_all](../pool/lf2plus/probe.py#L19) chạy ít nhất một forward với câu không rỗng và có thể tách theo độ dài. Với 29 bước sinh, trung bình số lần gọi model ít nhất 29 + 3 × 3,88 = **40,64** cho LLaDA và **41** cho Dream. Tổng số hàng xử lý trung bình là 232 + 23,1 và 232 + 24. Số hàng, số lần gọi, FLOPs và độ trễ là các thước đo riêng. DAEDAL ghi NFE trung vị 8 và 7. Cần sửa mô tả cùng số lần gọi trong [paper_tables.py](../pool/lfcode/paper_tables.py#L88) và đo NFE trực tiếp. Kiểm tra thêm tính bất biến khi đổi thứ tự bạn cùng batch đối với cache điểm tự chấm.
4. [final_report.diff](../pool/lfcode/final_report.py#L34) ghép mọi cặp seed khi tính EH. Theo [B1](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md#L64), phải ghép cùng câu và seed trước, rồi trung bình theo câu. Với seed lệch, cần báo thiếu và chạy bù trước claim xác nhận. Lỗi này không tác động đến phép tính một seed ở đây.
5. DAEDAL trừ daedal_free trên LLaDA cho ΔAcc +0,50 [−3,00, 3,50], ΔRecall −1,31 [−2,61, −0,39], ΔEH −0,120 [−0,237, −0,025]. Việc thay gather theo token mẫu bằng max vẫn giữ ngưỡng và fallback. Không đủ căn cứ gán lợi thế accuracy cho gather. Dream có xử lý dịch logit qua wrapper, nên không suy lỗi từ tên kiến trúc trong lời gọi chung.

## Thí nghiệm quyết định

Tôi giữ ý tưởng tương tác 2×2 của Opus và bỏ hai yếu tố gây nhiễu là mốc trì hoãn 16 vị trí và cắt top-8 ở đối chứng.

- **Thứ tự** dùng LFstart2 gốc hoặc LFstart2 buộc ghi vị trí vật lý 0 ở bước đầu, lấy vị trí đồng hành theo luật chọn cặp gốc có điều kiện chứa 0 khi có hỗ trợ. Các bước sau cùng chính sách. Ghi xác suất 0 vốn đã nằm trong cặp đầu. Nếu gần 1 thì can thiệp yếu, phải báo rõ.
- **Nhiệt độ** dùng 0,6 hoặc 1,0 riêng tại vị trí 0 khi được ghi, sau đó giữ 0,6. Tính lại nucleus 0,95 từ nhiệt độ đã chọn, giữ rank gốc, không top-8, không verifier, không xem token vừa rút để chọn vị trí. Giữ 64/32, tám lượt độc lập, cùng prompt, backend, seed. Chỉ hai ô T=0,6 thuộc khóa order-only.
- **Kiểm định** đặt Y là Recall@8 hoặc xác suất hai lượt đều đúng khác nhóm trên đủ câu. Đo [Y(sớm,1) − Y(sớm,0,6)] − [Y(gốc,1) − Y(gốc,0,6)] theo câu. Với EH, dùng cùng m nhỏ nhất của bốn nhánh cho phân tích tương tác, còn bảng B1 giữ m theo từng cặp. Báo số câu m≥2. Nếu chỉ có hiệu ứng nhiệt độ, hạ tuyên bố về vai trò thứ tự. Nếu muốn tách verifier, thêm `ftl_noask_matched` giữ nguyên lead, heat, support, STOP và 58/29, chỉ đặt hệ số odds bằng 1.
- **Điều kiện đi tiếp** thử một seed cùng Det, EGI, TLC10 và DAEDAL trên DEV. Chỉ mở ba seed khi qua A3, EH và recall vượt EGI, recall vượt TLC10 và Acc vượt DAEDAL theo ước lượng điểm. Tách nhánh cho phép thay nhiệt độ khỏi khóa cũ. Cần đủ đối chứng C2 và tập mới trước claim xác nhận.

[Script đọc dữ liệu](../../../scripts/audit_first_dev50.py) · [Kết quả từng câu và CI](../../../results/research_exchange_20261224/dev50.json) · [Phản biện Opus về toán](../../../results/research_exchange_20261224/round3.json) · [Phản biện cuối](../../../results/research_exchange_20261224/round5.json). Các phản biện là gợi ý để kiểm tra. Bản này sửa nhận định của Opus rằng `ftl` và `lead` chỉ khác luật token đầu, vì `ftl` còn đổi 64/32 thành 58/29.
