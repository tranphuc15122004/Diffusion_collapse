# HNR trên PopQA: cái giá khi chỉ có một đáp án đúng (khóa 2026-12-22 10:37, trước khi sinh)

Lý do: PopQA mỗi câu chỉ có một thực thể đúng, nên đẩy các lượt ra xa nhau chỉ có thể gây hại. Đây là trường hợp xấu nhất của HNR.
Dữ liệu: 100 câu PopQA dev_touched, 100 câu đầu theo sha256(id). Seed 3030. 8 lượt mỗi câu, prompt và cách giải mã như CoverageQA, chấm bằng
`match_popqa`. Nhánh cùng job: lf_hnr, det, lfstart2, tlc10, sr_det. Modal L4, modal-account-2, ước tính ~2,5 USD.
Chỉ số: Acc (tỉ lệ lượt đúng), any@8 (ít nhất một lượt đúng). Bootstrap 5.000 lần theo câu. Chỉ xem khi đủ 500 ô.
Đây là phép ĐO, không có ngưỡng đạt/trượt. Dự đoán: lf_hnr mất nhiều Acc so với lfstart2 hơn so với trên CoverageQA (−2,7), nhưng mất
ít hơn sr_det; any@8 không giảm.

Ghi chú (10:39, trước lượt chính): chạy thử 1 câu (tail, "What genre is The Hare Census?") cho 0/8 lượt đúng ở các nhánh đã xem, vì bộ chấm không
nhận "Comedy" cho "comedy film". Giữ nguyên bộ chấm của dự án; Acc tuyệt đối vì vậy hơi thấp, nhưng mọi nhánh chịu cùng cách chấm.
