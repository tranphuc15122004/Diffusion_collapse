# b200_gop3: một card, một lệnh

    [ -d b200_gop3 ] || tar -xzf b200_gop3.tar.gz; bash b200_gop3/run_all.sh

Gõ lại `bash b200_gop3/run_all.sh` để xem log hoặc chạy tiếp sau khi dừng. Ctrl+C chỉ thoát màn hình log.

    bash b200_gop3/run_all.sh stop     dừng hẳn và gói phần đã chạy
    bash b200_gop3/run_all.sh check    kiểm mã nguồn và lịch chạy, không cần GPU

Gửi lại một tệp: `b200_gop3/ket_qua_gop3/ket_qua_gop3.tar.gz`. Xong mỗi khối tệp này lại được cập nhật, nên có thể gửi sớm rồi cứ để máy chạy tiếp. Nếu có lỗi, gửi kèm `b200_gop3/scout.log`.

Gói chạy 626 câu phát triển của QAMPARI và 30 câu mở, trên LLaDA-8B-Instruct và Dream-v0-Instruct-7B. Trong gói chỉ có câu hỏi, không có đáp án và không có câu test nào, nên máy không in điểm.
