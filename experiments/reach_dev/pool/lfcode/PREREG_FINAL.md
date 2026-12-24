# Kế hoạch khoá trước, đợt 2: chỉ hai tập test sẽ báo cáo trong bài

Viết ngày 24/12/2026, thay bản khoá lúc 10:50 (giữ ở `PREREG_FINAL_v1.md`). **Lý do đổi: người dùng yêu cầu chỉ chạy các tập sẽ báo cáo trong bài.** Lúc đổi, bản cũ chưa sinh ô nào và chưa có kết quả nào của đợt 1 được đọc.
Hai tập: CoverageQA test (95 câu) và InfChat test (50 prompt). Bỏ: 63 câu `newq2` còn lại, 120 câu dev, PopQA, độ nhạy khoảng cách 0,6/2,4, và nhánh `sr_lf64` trên văn bản mở.
Phần B của `PREREG_PARTS.md` (bỏ từng phần của `budget` trên câu dev) cũng được thay bằng phần B dưới đây.

`budget` giữ nguyên bản đã khoá, **không chạy lại**, và không đổi gì sau khi đọc các số này. Đợt này không chọn method, chỉ đo.
Chung: LLaDA và Dream, prompt chat, 8 bản nháp, nhiệt độ 0,6, top-p 0,95. Khoảng tin cậy 95% từ 20.000 lần bootstrap theo câu; trung bình qua các seed trong từng câu trước. "Gộp" là trung bình hiệu của hai mô hình trên từng câu rồi mới bootstrap.

## A. Văn bản mở cho baseline có phối hợp
InfChat test, 128 token, 64 bước, seed 404 và 505. Nhánh `sr` (Self-Repulsion như bài gốc) và LFstart2. `budget`, M3, EGI đã có số từ đêm qua.

| Kết quả | Câu được viết |
|---|---|
| `budget` hơn `sr` về SVP, cận dưới > 0 trên cả hai mô hình | "Văn bản mở đa dạng hơn cả Self-Repulsion" |
| `sr` cao hơn hoặc chưa tách được | Ghi đúng như vậy, kèm chất lượng và tỉ lệ lặp |

## B. Bỏ từng phần của `budget`
CoverageQA test, seed 404 và 505, so với `budget` đã chạy đêm qua ở cùng câu, cùng seed. Đây là bảng ablation của bài, không dùng để sửa method.

| Bản bỏ | Đọc trên | Có đóng góp nếu |
|---|---|---|
| `budget_indep`: các bản nháp mở đầu độc lập | Recall@8 | `budget` trừ bản đó có cận dưới > 0 |
| `budget_det`: phần sau ghi theo thứ tự của Det | Recall@8 | như trên |
| `budget_nocheck`: bỏ phần tự kiểm tra | Acc | như trên |
| `budget_nolook`: bỏ phần nhìn trước câu trả lời | Acc | như trên |

Phần nào khoảng tin cậy chứa 0 trên một mô hình thì ghi là chưa chứng minh được đóng góp trên mô hình đó. Cộng thêm LFstart2 và Det thành bảng 2×2 (thứ tự × phần mở đầu). Nếu đã có phần mở đầu mà thứ tự không thêm Recall@8 (khoảng tin cậy chứa 0) thì không viết "hai nguyên nhân tách được" cho mô hình đó.

## C. Đo lại cơ chế token đầu
Cơ chế được tìm ra trên 50 câu dev sau khi đã thấy kết quả; ở đây đo lại trên 95 câu test, seed 1. Mã `mech_report.py`, đã thử trên 50 câu cũ và cho lại đúng các số cũ.

| Kiểm tra, từng mô hình | Ngưỡng | Số trên 50 câu cũ (LLaDA / Dream) |
|---|---|---|
| **M1.** Det ghi token đầu rất muộn | cận dưới của bước trung bình ≥ 28 trên 32 | 31,5 / 31,9 |
| **M2.** Lúc đó token đầu đã mất lựa chọn so với canvas trống | cận trên < 80% | 49% / 60% |
| **M3.** Riêng dấu kết thúc đủ gây ra mức mất đó | tỉ số giải mã thật / đặt tay nằm trọn trong [0,80; 1,25] | 1,01 / 1,04 |
| **M4.** Phần mất chủ yếu là lựa chọn sai | phần từ mở đầu đúng còn lại trừ phần lựa chọn còn lại, cận dưới > 0 | +0,40 / +0,35 |

Ý nào không đạt trên một mô hình thì không được viết cho mô hình đó.

## D. Chất lượng văn bản mở
50 prompt InfChat test, hai mô hình, bốn phương pháp (`budget`, M3, EGI, `sr`), mỗi ô một bản nháp chọn ngẫu nhiên trong 8 bản của seed 404 (hạt giống 20261224). Tổng 400 văn bản, trộn trong từng prompt, giấu tên phương pháp và mô hình tới khi chấm xong.
Thang 1–5: 1 hỏng hoặc sai yêu cầu, 2 kém, 3 tạm được, 4 tốt, 5 rất tốt; văn bản bị cắt vì hết 128 token không bị trừ điểm vì bị cắt. Người chấm là Claude; nếu còn hạn mức thì thêm GPT (Codex) chấm độc lập cùng bộ, và báo độ đồng thuận.

| Kết quả gộp hai mô hình | Câu được viết |
|---|---|
| `budget` − M3 có cận dưới ≥ −0,3 | "Chất lượng không kém M3 quá 0,3 điểm" |
| Không đạt | "Chưa loại được khả năng giảm chất lượng", kèm con số |

## Các ý mất đi khi bỏ tập phụ
- Không có bộ câu thứ hai để xác nhận. Câu "thứ tự và phần mở đầu mỗi bên khoảng một nửa" chỉ dựa trên tập test và được nghĩ ra sau khi thấy số, bài phải ghi rõ.
- Khoảng cách 1,2 là con số chọn bằng tay và không có phép đo độ nhạy; ghi vào phần hạn chế.

## Thứ tự chạy
Các ô còn thiếu của đợt 1 trên tập test, A seed 404, B seed 404, C, A seed 505, B seed 505. Trước đó mỗi mô hình chạy một câu dev cho phép đo cơ chế và một prompt dev cho Self-Repulsion; cường độ 0 phải cho đúng 8 bản nháp của LFstart2, nếu không thì dừng.
Kết quả giữa chừng không dùng để dừng sớm hay thêm nhánh.

## Khoá
**Khoá lúc 12:11 ngày 24/12/2026.** Mã băm (12 ký tự đầu của md5):

| File | md5 |
|---|---|
| `run_final.py` | 87978ddb87fd |
| `final_report.py` | 09cf61444a49 |
| `mech_report.py` | 40cb76a84ebe |
| `stop_kind.py` | 1bbe54ed13e8 |
| `run_parts.py` | 59bea3181a84 |
| `repulse.py` | b381a36c2707 |
| `budget.py` | e2e13387094f |
| `budget_weights.json` | 325e283926e1 |
| `opening.py` | 598bd4f69a42 |
| `run_night.py` | d572a493ac92 |
| `night/go_final.sh` | f4a8adb691e7 |
| `night/final_check.py` | 17ac131e63a5 |
