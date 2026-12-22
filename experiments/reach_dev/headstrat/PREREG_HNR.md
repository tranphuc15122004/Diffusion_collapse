# Head-only nucleus repulsion (HNR): xác nhận trên seed mới (khóa 2026-12-22 07:50, trước khi sinh)

Chọn từ phát lại offline trên log seed 1414/1515 (`replay_sr.txt`): phạt chỉ ở token đầu và chỉ trong nucleus của luật gốc giữ
được phần lớn accuracy mà Self-Repulsion gốc làm mất (Det: 64,5 % / 1,64 nhóm so với SR gốc 40,3 % / 3,00). Seed 1414/1515 là
dữ liệu chọn, không dùng để xác nhận.

Method (`hnr.py`): token đầu của mỗi lượt lấy từ luật gốc (T=0,6, top-p 0,95) giới hạn trong nucleus và nghiêng khỏi token đầu
mà các lượt khác đã giữ, q' ∝ q·exp(−g·c/T), g = 64/7 (hằng số của Self-Repulsion), có phạt dây chuyền trong bước khi tập chốt
dự đoán được (strict_tpp). Vị trí ≥ 1 giữ nguyên. Hai biến thể khóa trước: `det_hnr` (trên Det, ứng viên chính cho A3) và
`lf_hnr` (trên LFstart2, ứng viên cho độ đa dạng).

Nhánh trong cùng job: det_hnr, lf_hnr, det, lfstart2, tlc10, egi, sr_det (Self-Repulsion gốc trên Det).
Dữ liệu: 50 câu (30 DEV + 20 val_unseen), seed 1616, 1717 (A30 GPU0) và 1818, 1919 (A30 GPU2). test_unseen không mở.
Phân tích: `analyze.py` (gộp seed trong câu, bootstrap 5.000 lần theo câu), chạy trên server, chỉ kéo bảng về.

Giả thuyết cho mỗi biến thể HNR: H1 Recall@8 − TLC10 > 0 (cận dưới > 0); H2 ΔEH − EGI > 0 (cận dưới > 0);
H3 (A3) cận dưới ΔAcc − Det ≥ −3; thêm so với sr_det (Acc) và với nền của nó (det, lfstart2). Báo cáo mọi kết quả, riêng val.

Bổ sung (07:57, trước khi có phân tích hay số tổng hợp nào; xem Đính chính): thêm seed 2020 và 2121 trên Modal L4 với cùng 7 nhánh trong cùng job
(`hnr_job.py`). Kết quả chính là A30 (4 seed); Modal báo cáo riêng như lần lặp trên phần cứng khác, và gộp 6 seed (so cặp luôn trong
cùng job). Không thêm seed nào nữa cho PREREG này sau khi đã xem kết quả.

Đính chính (08:00): bản đầu ghi giờ khóa 08:10 và ghi phần bổ sung là "trước khi xem kết quả nào". Cả hai đều sai. Theo giờ của file,
prereg khóa lúc 07:50 và ô chính đầu tiên sinh lúc 07:52. Khi thêm seed 2020/2121, tôi đã thấy số trúng và số nhóm của
một câu (covqa_049, seed 1616, 6 nhánh) và của lần chạy thử Modal (1 câu, seed 2020, 7 nhánh). Hai câu này vẫn nằm trong mẫu.
Phân tích chính vẫn là 4 seed A30 như đã khóa; hai seed Modal là lần lặp bổ sung.
