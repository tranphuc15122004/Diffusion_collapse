# SCOUT bổ sung block diffusion trên một B200

Gói độc lập. Dùng Linux, Python 3.10–3.12 có pip, PyTorch CUDA hỗ trợ B200 BF16 (khuyến nghị torch 2.9.1 cu128), khoảng 55 GB trống nếu chưa có model. Chạy trong tmux để không mất phiên khi ngắt SSH.

    tar -xzf scout_block_b200.tar.gz
    bash scout_block_b200/run_all.sh

Nếu máy đã có model, chỉ định thư mục cha bằng MODELS_DIR hoặc từng đường dẫn bằng SDAR_DIR, MINI_DIR, BGE_DIR. Mặc định tìm trong các thư mục model của các lượt chạy trước và cache Hugging Face, sau đó tải checkpoint còn thiếu. Đặt NO_DOWNLOAD=1 để chỉ dùng model cục bộ. Script dùng hai thư mục thư viện cục bộ riêng cho Transformers 4.52.4 và 4.57.6, giữ nguyên PyTorch hệ thống. Đặt NO_INSTALL=1 để tắt cài đặt. Không cần clone repo. Dùng GPU=0 hoặc chỉ định một card khác. PYTHON là đường dẫn trình thông dịch.

    bash scout_block_b200/run_all.sh check
    bash scout_block_b200/run_all.sh test
    WORKERS=1 bash scout_block_b200/run_all.sh

Lệnh check kiểm checksum và lịch chạy bằng Python. Lệnh test dùng model giả trên CPU, cần sẵn thư viện. Lệnh cuối dùng một worker nếu thiếu bộ nhớ. Mặc định dùng hai worker khi còn ít nhất 110 GiB VRAM và một worker nếu ít hơn. Thời gian có tính cả chờ khi chia GPU, không dùng làm benchmark tốc độ.

## Phạm vi

| Checkpoint | CoverageQA | Infinity-Chat | Số ô mới |
|---|---:|---:|---:|
| JetLM/SDAR-8B-Chat-b32 | 95 | 50 | 870 |
| inclusionAI/LLaDA2.0-mini | đã chạy | 50 | 300 |

Mỗi prompt chạy Det, Ord20 (ngẫu nhiên theo confidence với nhiệt độ vị trí 0,2) và SCOUT cố định ở token đầu. Hai seed 404 và 505, mỗi ô có tám bản nháp. Tổng 1.170 ô, 9.360 bản nháp. Dùng đúng split test trong manifest. Không gộp pilot vào test. Không chạy lại 570 ô CoverageQA Mini đã có từ RTX và A100.

Block 32, 64 vị trí với 32 bước cho CoverageQA, 128 vị trí với 64 bước cho Infinity-Chat. Nhiệt độ token 0,6 và top-p 0,95. Với SCOUT, bước kiểm tra cộng ngoài chi phí sinh như Bảng A17. Lưu chi phí, văn bản, ID token, danh sách ứng viên và thứ tự ghi của SDAR. Mini dùng nguyên hàm từ gói A100 trước. SDAR dùng attention boolean riêng, loại padding, xử lý cả hai stop token và dùng chung độ tin cậy token đã lấy mẫu cho ba nhánh. Mini giữ quy tắc xếp hạng của bản port cũ (max cho phần tiếp của SCOUT, xác suất token lấy mẫu cho Det và Ord20). Đối chiếu từng model riêng.

## Theo dõi và lấy kết quả

Trong thư mục scout_block_b200, xem ket_qua_block/workers.log. Mỗi ô ghi nguyên tử thành một tệp. Khi bị ngắt, gõ lại lệnh chạy để tiếp tục, không cần giải nén lại. Nếu đổi checkpoint, code hay GPU, dùng OUT mới. Có thể chọn sdar hoặc mini sau run_all.sh để chạy riêng từng model. Lệnh mặc định chạy lần lượt SDAR, Mini, BGE-M3 và báo cáo. Nếu chỉ cần tính lại báo cáo sau khi đã đủ hai model, dùng report. Dừng bằng Ctrl+C. Để gom một lần chạy dở đã dừng, dùng pack.

    bash scout_block_b200/run_all.sh pack

Gửi lại **scout_block_b200/ket_qua_block/ket_qua_block.tar.gz**. Gói có cells.jsonl, trạng thái và danh sách ô thiếu, cấu hình, log, kết quả CoverageQA khi xong SDAR, cùng sims.json, summary.json và BANG.md sau khi chấm đủ. Không có trọng số model trong gói.

## Đọc kết quả

So sánh chính trên SDAR là SCOUT trừ Det ở cùng số bản đúng (MatchedAns), kèm Acc, R@8, số đáp án khác nhau và chi phí. Đối chứng thứ hai là Ord20. Trên Infinity-Chat đọc SVP cùng tỷ lệ bản hỏng, cặp hợp lệ, số cụm và lặp 4-gram. Dùng BGE-M3 và hàm chấm của lượt B200 trước. Ghép cùng câu, cùng seed, trung bình qua hai seed rồi bootstrap 20.000 lần theo câu/prompt. Khoảng 95% chưa hiệu chỉnh đa so sánh. Không coi 8 bản nháp là 8 câu độc lập. Kết quả chỉ có sau khi chạy với trọng số thật.
