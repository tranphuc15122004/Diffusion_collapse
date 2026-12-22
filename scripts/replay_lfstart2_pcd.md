# Replay LFstart2 cho PCD bốn nhóm

Chế độ `four_group` dùng lịch LLaDA cố định hai vị trí mỗi bước. Thứ tự bit là chọn L rồi chọn R, với R là MASK ngay sát bên phải L và nằm trước STOP đã ghi đầu tiên. Mặc định của partner vẫn là `conditional_qz`. Để dùng bốn nhóm trong benchmark, thêm `--alg strict_tpp --pcd-enable --pcd-solver-mode four_group --max-new-tokens 64 --steps 32` vào lệnh LLaDA phù hợp. F2 của partner chỉ ghép cặp cho nhánh 11 nên chưa hỗ trợ chế độ này.

Mỗi nhánh giữ nguyên xác suất chọn L sau khi áp sàn. Với xác suất tầng πᵢ, tỷ lệ chọn R ban đầu ρᵢ và sau can thiệp zᵢ, khối lượng chuyển là dᵢ = πᵢ(ρᵢ − zᵢ). Cả hai dùng cùng θ = βw. Nhánh 1 chuyển 11 → 10. Nhánh 0 chuyển 01 → 00 khi còn ít nhất 6 MASK và ít nhất hai bước sau bước hiện tại. Rủi ro STOP kiểm tra riêng cho từng nhánh. Khi cả hai chi phí bằng 0, cho phép chuyển. Khi hai chi phí dương bằng nhau hoặc chênh lệch nhỏ hơn ngưỡng số học, giữ nguyên nhánh. Với cấu hình mặc định, kỳ vọng tổn thất STOP sau delay không vượt kỳ vọng sau sàn tại cùng lịch sử.

## Khi có GPU

Cần thư mục LF19 gốc có các tệp `{refine,replicate,fresh}/cells/<seed>_<index>_LFstart2.json`. Các tệp này không đi kèm bản clone Git. Dùng đường dẫn trên máy GPU và thư mục đầu ra mới. Từ thư mục gốc dự án, có thể thử một câu trước bằng lệnh sau.

```bash
python scripts/replay_lfstart2_pcd.py --archive /content/lf19 --seeds 101 --limit 1 --out /content/pcd4_check
```

Bỏ `--limit 1` để dùng cả 30 câu của seed 101. Có thể truyền nhiều seed sau `--seeds`. Mỗi câu tốn 32 forward BF16 với batch 8. Script khôi phục prompt DEV và model theo revision của LFstart2. Bước t tính xác suất trên các token có order ≤ t, sau đó ghi đúng hai token có order = t+1. Bước trong trace đếm từ 0. Mỗi câu có bộ nhớ lịch sử riêng cho từng draw. Kết quả chấm đúng sai chỉ dùng khi ghi báo cáo.

## Cách đọc kết quả

- Xem `fidelity.csv` trước. Đối chiếu số hàng chạm sàn, KL, TV và xác suất chọn vị trí tuyệt đối 0 với `lf_trace`. Cột `written_outside_nucleus` đếm token đã ghi nhưng nằm ngoài nucleus dựng lại. Nếu có sai lệch, cần kiểm tra phiên bản model, tokenizer, phần cứng và độ chính xác số trước khi diễn giải. Các số trung bình khớp nhau cũng chưa chứng minh toàn bộ logits giống hệt.
- `summary.csv` tách seed, tổng gộp, từng nhánh và hai tập quan sát. `histories` gồm các lịch sử đủ điều kiện cấu trúc và đủ số bước cho lịch sử tối thiểu, kể cả w = 0. Một lịch sử có thể thuộc cả hai nhánh. `observed_sources` chỉ giữ các lần LFstart2 thật sự chọn nhóm nguồn tương ứng. Dựa trên kiểm kê lịch cũ, với đủ 30 câu seed 101 kỳ vọng 143 sự kiện 01 và 7 sự kiện 11 trước khi lọc theo w. Đây là mốc đối chiếu đầu vào.
- `attempts` đếm cơ hội hợp lệ với θ > 0. `stop_block_rate` là số lần rủi ro tăng rõ ràng chia cho attempts. `guard_reject_rate` tính thêm trường hợp dấu chưa chắc chắn. `rejected_mass_rate` tính theo khối lượng đề xuất. Mẫu số bằng 0 cho kết quả trống. `observed_R_stop_rate` là tần suất token R thật sự là STOP trên nhóm nguồn đã quan sát, đo riêng với quyết định của guard.
- Mỗi `*.jsonl.gz` lưu từng draw và bước. `rho, z_star, d_C, d_F` là ρ₁, z₁, D₁₁, D₁₀. `rho0, z0, D01, D00` mô tả nhánh 0. `proposed_d0, proposed_d1` là khối lượng trước guard. `d0, d1` là khối lượng thực chuyển. Trường cũ `d` giữ nghĩa d₁. TV so với luật sau sàn là `tv_delay = d0 + d1`.
- `draws.csv` ghi tổng d theo từng nhánh và xác suất tách khỏi quỹ đạo tham chiếu dưới phép ghép cực đại từng bước. Trên hành động nguồn i1, xác suất tách có điều kiện là uᵢ = dᵢ/(πᵢρᵢ). Trên các hành động khác, u = 0. Theo cả lượt, `switch_prob` bằng 1 − ∏(1 − u). Cách diễn giải này giả định luật LFstart2 dựng lại đúng. Replay chưa đo accuracy, equal-hit hay A3 của phương pháp mới.
