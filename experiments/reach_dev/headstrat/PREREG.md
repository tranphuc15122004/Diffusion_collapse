# LFstart2 + phân tầng token đầu (khóa 2026-12-22, trước khi sinh)

**Method (`lf_strat`)**: LFstart2 (sàn LEX cho MASK trái nhất từ bước 2, CP15 + Risk18, η = 0,05), và token tại vị trí 0
dùng một số ngẫu nhiên phân tầng qua 8 lượt: u_i = (π(i) + v_i)/8, π hoán vị ngẫu nhiên, v_i ~ U(0,1).
Mọi số ngẫu nhiên khác giữ độc lập. Không có hằng số mới; LFstart2 được chọn trên DEV trước đây.

**Định lý (đã kiểm bằng mô phỏng, `../strat/test_local.py`)**: mỗi lượt giữ đúng luật của bộ lấy mẫu, nên accuracy kỳ vọng
bằng `lf_iid`. Với mọi biến cố A trên đầu ra cuối, P(có lượt thuộc A) ≥ 1 − (1 − p_A)^8, nên số nhóm đúng khác nhau kỳ vọng
không thấp hơn `lf_iid`.

**Nhánh** (mỗi câu × seed, 8 lượt, LLaDA-8B-Instruct BF16, 32 bước, 64 token, cùng một job L4):
`lf_iid` (cùng hạt nhiễu, không phân tầng), `lf_strat`, `det`, `tlc10`, `egi` (bộ lấy mẫu gốc).

**Dữ liệu**: CoverageQA DEV (30) và val_unseen (20); seed mới 808, 909. test_unseen không mở.

**Giả thuyết** (gộp seed trong câu, bootstrap 5.000 lần theo câu, báo riêng val và DEV+val):
- H1 cơ chế: lf_strat − lf_iid có Recall@8 và số nhóm đúng ≥ 0; ΔAcc ≈ 0.
- H2: lf_strat Recall@8 > TLC10.
- H3: lf_strat equal-hit > EGI (ΔEH > 0).
- H4 (báo cáo, không phải điều kiện): cận dưới ΔAcc so với Det.
Mọi kết quả đều báo cáo. Giới hạn chi phí: 4 USD Modal.

**Bổ sung 22/12/2026, sau khi xem kết quả 808/909, trước khi sinh**: thêm seed 1212 và 1313, cùng nhánh, cùng phân tích; báo cáo cả 4 seed gộp và riêng 2 seed mới.
