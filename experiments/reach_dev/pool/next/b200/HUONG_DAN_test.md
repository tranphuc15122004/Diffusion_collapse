# b200_test: một card, một lệnh

    [ -d b200_test ] || tar -xzf b200_test.tar.gz; bash b200_test/run_all.sh

Gõ lại `bash b200_test/run_all.sh` để xem log hoặc chạy tiếp sau khi dừng. Ctrl+C chỉ thoát màn hình log.

    bash b200_test/run_all.sh stop     dừng hẳn và gói phần đã chạy
    bash b200_test/run_all.sh check    kiểm mã nguồn và lịch chạy, không cần GPU

Gửi lại một tệp: `b200_test/ket_qua_test/ket_qua_test.tar.gz`. Xong mỗi khối tệp này lại được cập nhật, nên có thể gửi sớm rồi cứ để máy chạy tiếp. Nếu có lỗi, gửi kèm `b200_test/scout.log`.

Gói chạy bản đã chọn trên câu hỏi của CoverageQA (95), Infinity-Chat (50) và 95 câu có mở đầu "One example is", trên LLaDA-8B-Instruct và Dream-v0-Instruct-7B. Trong gói không có đáp án.
