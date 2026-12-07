# Phase B · Đối chứng thứ tự mở khóa khi tắt TAPS

**Câu hỏi.** Trên cùng checkpoint, đổi thứ tự mở khóa có tìm được nhiều nhóm đáp án đúng hơn khi TAPS đã tắt, ngân sách giải mã và quy tắc dừng giữ nguyên?

Phase A ghi nhận LLaDA C10 thu được khoảng 17–18 nhóm ở $K=8$ dù gần như không có câu rỗng. So sánh mạnh nhất ở $K=32$ là 22 nhóm của C11 và 45 nhóm của `const05`, nhưng hai cấu hình thay đổi đồng thời TAPS, xử lý EOS, thứ tự vị trí và số bước. Phép thử mới thay đúng một thành phần trên mỗi checkpoint để xác định phần thiếu trong lập luận đó. [Báo cáo Phase A](PHASE_A_FINAL_REPORT.md)

## Model và vai trò

| Kiểu giải mã | Checkpoint | Vai trò |
| --- | --- | --- |
| Masked diffusion full-canvas | Dream-v0-Instruct-7B và LLaDA-8B-Instruct | Nối trực tiếp với Phase A. Dream khởi tạo từ AR, LLaDA huấn luyện diffusion từ đầu. [Dream](https://arxiv.org/abs/2508.15487) · [LLaDA](https://arxiv.org/abs/2502.09992) |
| Block diffusion | SDAR-8B-Chat-b32 và LLaDA2.0-mini | Kiểm tra hiệu ứng khi chỉ mở khóa bên trong từng block, trên một model dense và một MoE 16B tổng tham số. [SDAR](https://aclanthology.org/2026.findings-acl.1110/) · [Checkpoint SDAR b32](https://huggingface.co/JetLM/SDAR-8B-Chat-b32) · [LLaDA2.0](https://arxiv.org/abs/2512.15745) |
| Block diffusion, kiểm tra thêm ở quy mô lớn | LLaDA2.0-flash | Cùng cặp đối chứng trên MoE 100B tổng tham số khi có GPU đủ bộ nhớ. [Checkpoint LLaDA2.0-flash](https://huggingface.co/inclusionAI/LLaDA2.0-flash/tree/744c3f8c6c8317d2377d6d16d8a3d4be2caef563) |

Bốn checkpoint đầu là ma trận chính. Cặp Dream và LLaDA kiểm tra bằng chứng Phase A có lặp lại ở hai checkpoint đã nghiên cứu hay không. SDAR và LLaDA2.0-mini kiểm tra khả năng lặp lại dưới block diffusion. Nếu chạy thêm flash, đọc nó như một lần lặp trên checkpoint lớn hơn. So sánh giữa hai MoE xác định phạm vi quan sát theo checkpoint. Để quy khác biệt cho quy mô tham số, cần một đối chứng huấn luyện riêng.

## Hai nhánh trên mỗi checkpoint

1. **Đối chứng.** Chọn vị trí theo xác suất của token đã lấy mẫu. Dream và LLaDA dùng C10 với EOSER tuyến tính, gamma tối thiểu 0,4. SDAR và LLaDA2.0 dùng xếp hạng confidence trong mỗi block, với hai token được mở khóa ở mỗi bước và quy tắc cắt đầu ra tại EOS. TAPS bằng 0 trong toàn bộ ma trận. [Định nghĩa C10](PROBLEM_SCOPE_V3.3_FINAL.md)
2. **Can thiệp.** Tại từng trạng thái, giữ các vị trí EOS mà nhánh đối chứng sẽ chọn ở trạng thái đó. Lấy mẫu các vị trí còn lại từ các vị trí không mang token dừng, theo softmax của cùng điểm confidence với nhiệt độ vị trí cố định 0,20. Bộ sinh số ngẫu nhiên của vị trí tách riêng khỏi bộ lấy mẫu token.

Trong mỗi cặp, giữ nguyên checkpoint và revision, prompt few-shot, matcher, BF16, nhiệt độ token 0,6, top-p 0,95, seed và batch 8. Mỗi lượt dùng canvas 64 token và 32 lần forward khử nhiễu. Với block diffusion, canvas gồm hai block 32 token, mỗi block chạy 16 bước. Dừng văn bản ở EOS vẫn theo quy tắc chung của cặp. Thời điểm EOS có thể thay đổi sau khi hai quỹ đạo sinh đã khác nhau. Ngân sách forward được ghép cặp trong từng checkpoint, còn chi phí mỗi forward phụ thuộc kiến trúc.

## Dataset, bảng và diễn giải

Chạy cả bốn checkpoint trên cùng **20 câu CoverageQA validation** để kiểm tra pipeline và đọc hiệu ứng sơ bộ. Sau khi khóa protocol Phase C, lặp lại trên **95 câu giữ kín**. CoverageQA có các nhóm đáp án đúng tham chiếu và yêu cầu một đáp án mỗi lượt. Nhờ vậy có thể đọc riêng số lượt đúng và số nhóm khác nhau trong các lượt đúng. [SimpleStrat §5.2 và phụ lục B](https://arxiv.org/html/2410.09038) · [Split manifest](../../configs/split_manifest.json)

Bảng chẩn đoán có một dòng cho mỗi checkpoint. Báo chênh lệch theo chiều **can thiệp trừ đối chứng** và CI bootstrap 95% ghép cặp theo prompt. Với bốn kiểm định Recall@8 trên ma trận chính, báo thêm $p$ hiệu chỉnh Holm.

| Cột | Cách đọc |
| --- | --- |
| **Coverage Recall@8** | Số nhóm đúng phân biệt trong 8 lượt chia cho tổng số nhóm đúng tham chiếu của prompt. Đây là endpoint chính theo định nghĩa recall của SimpleStrat. |
| Per-draw Accuracy và Empty Rate | Tỷ lệ đúng và tỷ lệ rỗng trên 8 lượt. Hai tỷ lệ này cho biết độ phủ thay đổi cùng chất lượng đầu ra như thế nào. |
| Chênh lệch số nhóm ở cùng số lượt đúng | Cân bằng số lượt đúng giữa hai nhánh theo từng prompt bằng rarefaction. Kèm số prompt có lượt đúng ở cả hai phía. |
| NFE | Số lần forward thực tế để kiểm tra ngân sách. |

Sinh 32 lượt mỗi prompt để xem độ phủ tại $K=8,16,24,32$. Tỷ lệ vị trí đổi bước mở khóa là kiểm tra can thiệp đã có tác động lên quỹ đạo. Nếu Recall@8 và số nhóm sau khi cân bằng lượt đúng cùng tăng, kết quả hỗ trợ lập luận rằng baseline tập trung quanh ít đáp án đúng hơn. Nếu chỉ Recall@8 tăng, đọc cùng thay đổi về accuracy và tỷ lệ rỗng. Báo độ lớn và khoảng tin cậy theo từng checkpoint. Giới hạn claim ở các kiểu giải mã và checkpoint có bằng chứng.

## Chạy và kiểm tra

```bash
python scripts/run_order_control.py --dry-run
python scripts/run_order_control.py
python scripts/run_order_control.py --evaluate-only
python scripts/analyze_stage1_trajectories.py --split val_unseen
# Dự phòng nếu alg_temp=0.20 thay đổi quá ít vị trí trên LLaDA (lưu thư mục riêng, không đè run_plan):
python scripts/run_order_control.py --models llada --order-temp 0.50 --out-root results/phase_b_order_control_t050
```

Kết quả validation nằm ở `results/phase_b_order_control/val_unseen/`. Có thể chia công việc bằng `--models dream llada` hoặc `--models sdar llada2`, sau đó chấm lại cả ma trận bằng `--evaluate-only`. Giữ mỗi cặp trên cùng GPU và môi trường phần mềm. Lệnh sinh cần GPU hỗ trợ BF16; riêng **`SDAR-8B-Chat-b32`** yêu cầu **`transformers==4.52.4`** (vì `modeling_sdar.py` import `LossKwargs` đã gỡ ở `4.57.6`) cùng `flash_attn`, còn **`LLaDA2.0-mini`**, `Dream` và `LLaDA` dùng **`transformers==4.57.6`**. Khi chạy tự động trên Colab A100 qua [scripts/launch_colab_stage1.sh](../../scripts/launch_colab_stage1.sh) và [scripts/run_phase_b_stage1_colab.py](../../scripts/run_phase_b_stage1_colab.py) (xem tổng thể tại [PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md](PHASE_B_SUPPLEMENTARY_EXPERIMENT_PLAN.md)), việc cài prebuilt wheel `flash_attn` và chuyển phiên bản `transformers` cho từng model đã được tự động hóa. Riêng `--models llada2_flash` dùng cùng protocol trên một GPU chứa được khoảng 206 GB trọng số và phần bộ nhớ suy luận. Chọn `--split test_unseen` chỉ sau khi khóa protocol Chặng 2. Mỗi split có thư mục riêng. [Dung lượng trọng số LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini/tree/dad945cac317da394b390f82c7b40691d8a881ed) · [Dung lượng trọng số LLaDA2.0-flash](https://huggingface.co/inclusionAI/LLaDA2.0-flash/tree/744c3f8c6c8317d2377d6d16d8a3d4be2caef563)

Runner lưu revision, cấu hình, checksum, môi trường, dự đoán và trajectory. Trước khi chấm, runner đối chiếu ID, số lượt sinh, metadata và kích thước trajectory. Bản tổng hợp `order_control_report.json` của bốn checkpoint chính có điểm từng nhánh, chênh lệch ghép cặp, `first_eos_step_shift`, `p-value` hiệu chỉnh `(b + 1) / (B + 1)` và kiểm tra can thiệp. Phân tích cơ chế sâu hơn (`Order Lock-in`, `Branching Step`) chạy trên CPU (`0 CU`) qua [scripts/analyze_stage1_trajectories.py](../../scripts/analyze_stage1_trajectories.py). [Runner](../../scripts/run_order_control.py)
