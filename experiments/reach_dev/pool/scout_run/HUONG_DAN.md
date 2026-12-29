# b200_1card: một card, một lệnh

Gói này thay cho scout_b200 và b200_goi1, và không cần thư mục nào của các gói cũ: mã, câu hỏi và lịch chạy đều nằm trong gói.

    [ -d b200_1card ] || tar -xzf b200_1card.tar.gz; bash b200_1card/run_all.sh

Gõ lại đúng lệnh `bash b200_1card/run_all.sh` để xem log hoặc chạy tiếp sau khi dừng. Ctrl+C chỉ thoát màn hình log.

    bash b200_1card/run_all.sh stop     dừng hẳn và gói phần đã chạy
    bash b200_1card/run_all.sh check    kiểm mã nguồn và lịch chạy, không cần GPU

## Gửi lại một tệp

    b200_1card/ket_qua_1card/ket_qua_1card.tar.gz

Tệp được làm mới sau mỗi chặng, nên dừng giữa chừng vẫn gửi được. `ket_qua_1card/BANG.md` là bảng tạm tính để xem nhanh.

## Chạy gì, theo thứ tự

1. Mỗi nhánh một ô. Sau vài phút log có dòng TỰ KIỂM cho biết nhánh nào hỏng.
2. SCOUT tự tìm chỗ trên CoverageQA, Infinity-Chat, câu "One example is", 40 câu chẩn đoán, và nhánh giấu token mở đầu. Chỉ những câu SCOUT chuyển chỗ mới sinh lại bản nháp; câu còn lại dùng bản đã lưu.
3. E1: 201 cặp câu QAMPARI kèm đoạn văn, seed 1201. Đây là phần dài nhất.
4. T (đo sớm hay muộn trên cùng lịch) và PopQA. Sau bước này log ghi PHẦN CHÍNH XONG: các câu hỏi chính của bài đã có số.
5. E2: 201 cặp câu với seed 1301, để hẹp khoảng tin cậy. Dừng trước bước này vẫn dùng được kết quả.

Lý do của từng khối và cách đọc nằm trong `experiments/reach_dev/pool/scout_run/PREREG_SCOUT.md`.

## Cần gì trên máy

Linux, một card NVIDIA, Python đã dùng ở các lượt trước (tự tìm; không thấy thì tự tạo .venv). Mô hình LLaDA-8B-Instruct và Dream-v0-Instruct-7B: tìm bản có sẵn, thiếu mới tải. Tuỳ chọn, đặt trước lệnh: GPUS=0  WORKERS=6  MODELS_DIR=/thư/mục  PYTHON=/đường/dẫn/python  NO_DOWNLOAD=1  MPS=0

## Nếu có lỗi

Gửi `b200_1card/scout.log` cùng tệp kết quả (trong đó có failed.json và workers.log).
