# Self-Repulsion trên LLaDA/CoverageQA (khóa 2026-12-22, trước khi sinh)

Phương pháp: Self-Repulsion (Helcig & Jaggi, arXiv 2609.39560), cài lại theo bài (`srep.py`): λ = 64, g = λ/(K−1),
K = 8, phạt trừ vào logit gốc trước nhiệt độ, đếm token đã chốt ở các lượt khác (kể cả lượt đứng trước trong cùng bước),
thứ tự mở vị trí theo xác suất chưa phạt, phạt bật trong 3/4 số bước đầu. Khác bài: giữ top-p 0,95 của protocol;
tập chốt trong bước được dự đoán (top-2 điểm chọn) và tỉ lệ dự đoán đúng được ghi (`sr_pred_match`).
Không chỉnh hằng số nào.

Nhánh trong cùng job (Modal L4, tài khoản modal-account-2): `sr_prefix17` (SR trên lịch prefix17), `prefix17`,
`sr_det` (SR trên Det), `det`, `tlc10`, `egi`. 50 câu (30 DEV + 20 val_unseen), seed 1414 và 1515. Không mở test_unseen.
Phân tích bằng `analyze.py` (gộp seed trong câu, bootstrap 5.000 lần theo câu).

Câu hỏi: (S1) SR có vượt TLC10 về Recall@8 và EGI về equal-hit không, và A3 (cận dưới ΔAcc − Det ≥ −3)?
(S2) prefix17 có làm accuracy tốt hơn LFstart2 (so trong lượt log A30, cùng seed) không? (S3) SR so với phân tầng:
nếu SR thắng, nó là baseline bắt buộc và method của mình phải vượt nó. Báo cáo mọi kết quả.
Ngân sách: dưới 5 USD trên tài khoản modal-account-2 (đã dùng 3,03 USD trong tháng 12).
