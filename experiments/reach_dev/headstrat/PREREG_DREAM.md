# HNR trên mô hình thứ hai: Dream-v0-Instruct-7B (khóa 2026-12-22 12:44, trước lượt chính)

Method đã chốt trên LLaDA, chuyển nguyên sang Dream: không chỉnh hằng số nào (g = 64/7, T = 0,6, top-p 0,95, LFstart2 start = 2, eta 0,05).
Mô hình: revision 05334cb9, BF16 (tránh lỗi NaN fp16 trước đây). Cùng 50 câu (30 DEV + 20 val_unseen), prompt, bộ chấm, 8 lượt, 64 token, 32 bước.
Khác so với code Dream mặc định: chốt đúng 2 token mỗi bước cho MỌI nhánh, như LLaDA (công thức gốc của Dream làm tròn xuống và dồn token về bước cuối).
Nhánh cùng job: lf_hnr, lfstart2, det, tlc10, egi, sr_det. Seed 3131, 3232. Modal L4, modal-account-2, 600 ô, ước tính ~3 USD.
Chỉ xem khi đủ ô. `analyze.py`, bootstrap theo câu, gộp 2 seed. test_unseen không mở.

D1: Recall lf_hnr − TLC10, cận dưới > 0. D2: ΔEH lf_hnr − EGI, cận dưới > 0. D3 (A3): cận dưới ΔAcc − Det ≥ −3.
D4: Recall lf_hnr − LFstart2, cận dưới > 0. Báo cáo thêm so với Self-Repulsion.
Đã thấy trước lượt chính: các ô chạy thử của seed 9001 (câu 1 đủ 6 nhánh, câu 2 hai nhánh), không thuộc lượt chính. Thiết kế không đổi sau khi thấy chúng.
