# Kế hoạch khoá trước: baseline có phối hợp bản nháp, hỏi danh sách, và bỏ từng phần của `budget`

Khoá ngày 24/12/2026, sau khi thử trên một câu dev và trước khi sinh ô nào của kế hoạch. Mã băm và giờ khoá ở cuối file.
Người dùng duyệt chạy lúc 10h15 cùng ngày, gồm cả việc chạy thêm baseline trên tập test đã mở. `budget` không chạy lại và không sửa.

## Vì sao cần
Ba lỗ hổng của bài (đầu file `../STORY_UPGRADE.md`): cả tám baseline trong bảng chính đều sinh từng bản nháp riêng rẽ; chưa so với cách hỏi thẳng 8 đáp án trên tập test; và chưa đo từng phần của chính `budget`.

## A. CoverageQA test, 95 câu, prompt chat, LLaDA và Dream
Cùng 64 token, 32 bước, nhiệt độ 0,6, top-p 0,95, 8 bản nháp, seed 404 và 505 như mọi phương pháp trong bảng chính.

| Nhánh | Nội dung |
|---|---|
| `sr` | Self-Repulsion đúng như bài gốc ([Helcig và Jaggi](https://arxiv.org/abs/2609.39560), Algorithm 1 và Table 10): cường độ 64, đếm token các bản nháp khác đã ghi, ghi lần lượt trong từng bước, phạt trong 3/4 số bước đầu của mỗi khối. Vị trí xếp theo xác suất chưa phạt của token vừa rút. LLaDA giải mã theo khối 32 như tác giả khuyên; Dream không có khối nên dùng cả khung |
| `sr_x` | Như `sr` nhưng không đếm token kết thúc, bản thứ hai có trong chính bài gốc (phụ lục D.9) |
| `sr_lf64` | Cùng phép phạt, cường độ 64, đặt trên thứ tự của LFstart2, không đếm token kết thúc |
| `sr_lf16` | Như trên, cường độ 16 |
| `list8` | Hỏi thẳng 8 đáp án khác nhau trong một lần sinh. Kết quả tất định nên chỉ cần một seed |

Vì sao có bốn nhánh: câu trả lời ngắn thì phần lớn khung là token kết thúc.
- Đếm token kết thúc (`sr`) thì các bản nháp bị đẩy khỏi chỗ dừng.
- Không đếm (`sr_x`) thì phép phạt có thể tắt trước khi token đầu được ghi. Chính bài gốc nêu điều này ở phụ lục D.1.
- Đặt lên LFstart2 (`sr_lf*`) thì token đầu được ghi sớm hơn. Đây là cho Self-Repulsion điều kiện tốt hơn bản gốc.

Lượt thử một câu dev đã thấy cả hai điều đầu: `sr` ghi token đầu khi phép phạt còn bật nhưng sinh chữ hỏng; ở `sr_x`, token đầu được ghi ở bước 14–16 trên 16 (LLaDA) và 31–32 trên 32 (Dream), không lần rút nào bị phạt.
Đo thêm trên 95 câu: tỉ lệ bản nháp ghi token đầu khi phép phạt còn bật. Chỉ được viết "phép phạt hầu như không chạm tới token đầu" cho nhánh nào có tỉ lệ này dưới 10% trên cả hai mô hình.

Khác bài gốc: top-p 0,95 áp sau khi phạt, vì mọi phương pháp trong bảng đều dùng top-p; 8 bản nháp thay vì 10, giữ cường độ như bài khuyên.
Khác lượt chạy cũ (`headstrat/srep.py`): lượt cũ xếp vị trí theo xác suất cao nhất ở vị trí đó, và trên LFstart2 không có phần "ghi lần lượt trong từng bước". Bản này làm đúng cả hai, và dừng nếu lượt ghi thật khác lượt ghi đã tính.

**Câu được viết, quyết định trước theo kết quả.** Xét hiệu `budget` − nhánh, bootstrap 20.000 lần theo câu, khoảng 95%.

| Kết quả | Câu được viết |
|---|---|
| Mọi nhánh `sr*` có Recall@8 thấp hơn `budget`, cận dưới của hiệu > 0 trên cả hai mô hình | "Recall cao hơn cả phương pháp phối hợp các bản nháp" |
| Có nhánh Recall cao hơn hoặc chưa tách được, nhưng Acc của nhánh đó thấp hơn `budget` (cận dưới của hiệu > 0) | "Self-Repulsion đổi độ chính xác lấy độ phủ; `budget` giữ độ chính xác". Không viết "Recall cao nhất" |
| Có nhánh mà trung bình cả Acc và Recall đều bằng hoặc hơn `budget` trên một mô hình | Ghi rõ `budget` bị vượt trên mô hình đó |

`list8` đọc theo đúng bảng này, thêm số lượt tính của mỗi bên. Không thêm nhánh nào sau khi xem kết quả.

## B. 120 câu dev đã mở (`newq2`), prompt chat, seed 1, LLaDA và Dream

| Nhánh | Phần bị bỏ | Phần đó được coi là có đóng góp nếu |
|---|---|---|
| `budget_indep` | Phối hợp: mỗi bản nháp rút mã riêng. Luật của từng bản nháp giữ nguyên | Recall@8 giảm, khoảng tin cậy không chứa 0 |
| `budget_nocheck` | Tự chấm: chỉ còn log xác suất. Trọng số của nó khớp lại một mình trên đúng các câu dev và cách khớp của `budget_weights.json` (0,5644), khoảng cách 1,2 giữ nguyên | Acc giảm, khoảng tin cậy không chứa 0 |
| `budget_det` | Thứ tự của LFstart2: sau phần mở đầu, ghi theo độ tự tin như Det | Recall@8 giảm, khoảng tin cậy không chứa 0 |
| `budget_nolook` | Nhìn trước đáp án. LLaDA đã có, chỉ chạy Dream | Acc giảm, khoảng tin cậy không chứa 0 |

**Kiểm tra luận điểm "mỗi bên khoảng một nửa".** Bốn nhánh Det, LFstart2, `budget_det`, `budget` tạo thành bảng 2 × 2 (thứ tự × mở đầu). Báo cáo: mức tăng Recall@8 của thứ tự khi không có và khi có phần mở đầu, mức tăng của phần mở đầu trên mỗi thứ tự, và phần chồng nhau của hai bên.
Nếu khi đã có phần mở đầu mà thứ tự không còn thêm được Recall (khoảng tin cậy chứa 0) trên một mô hình, thì **không được viết hai nguyên nhân tách rời nhau** trên mô hình đó; phải viết là phần mở đầu bao luôn tác dụng của thứ tự.

Đây là phép đo để hiểu, không phải để chọn: dù nhánh nào tốt hơn, `budget` vẫn giữ nguyên bản đã khoá. Các câu này đã dùng để khớp trọng số nên số tuyệt đối của `budget` ở đây có thể lạc quan.

## Kiểm tra trước khi khoá (một câu dev, hai mô hình)

| Kiểm tra | Kết quả |
|---|---|
| Self-Repulsion cường độ 0 trên LFstart2 cho đúng 8 bản nháp của LFstart2 | Đúng 8/8 trên LLaDA và Dream, cả thứ tự ghi; luật rút lại trùng luật gốc |
| `budget_det` khi tắt phần mở đầu cho đúng 8 bản nháp của Det | Đúng 8/8 về nội dung trên cả hai. Mọi vị trí là chữ được ghi cùng bước; thứ tự chỉ khác ở các vị trí là token kết thúc |
| `budget` và `list8` chạy lại trùng ô đêm qua | Trùng từng token trên cả hai |
| Với `sr*`: token trên khung ở mỗi bước đúng với lượt ghi đã tính | Đúng, không lệch token nào. Chương trình dừng ô đó nếu lệch |
| Cách phạt cho đúng nghiệm tối ưu ở Proposition 2 của bài gốc | Đúng cả 40 trường hợp ngẫu nhiên |

## Khoá
Khoá lần đầu lúc 10:32 ngày 24/12/2026. Mở lại khi chưa sinh ô nào để thêm `sr_x`, bảng đo bước ghi token đầu và lý do của bốn nhánh. **Khoá lại lúc 10:35**. Mã băm (12 ký tự đầu của md5):

| File | md5 |
|---|---|
| `repulse.py` | b381a36c2707 |
| `run_parts.py` | 59bea3181a84 |
| `parts_report.py` | f93c43e8725b |
| `budget.py` | e2e13387094f |
| `budget_weights.json` | 325e283926e1 |
| `opening.py` | 598bd4f69a42 |
| `run_night.py` | d572a493ac92 |
