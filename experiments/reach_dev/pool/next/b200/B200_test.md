# X16 và SCOUT trên B200

Gói đã cố định X16 theo kết quả QAMPARI dev. Không chạy lại gop3. Dùng máy Linux có Python từ 3.10 và CUDA. Giải nén cạnh b200_gop3 để dùng lại thư mục models.

    tar -xzf b200_branch_test.tar.gz
    bash b200_branch_test/run_all.sh check
    bash b200_branch_test/run_all.sh full

Có thể chạy thẳng full. Các lệnh dưới đây chạy tập con của cùng lịch và lưu kết quả vào cùng checkpoint. Đợi lệnh kết thúc hoặc stop trước khi chuyển chế độ.

    bash b200_branch_test/run_all.sh smoke
    bash b200_branch_test/run_all.sh fast
    bash b200_branch_test/run_all.sh full

- Smoke chạy 6 ô, mỗi cặp model và tập dữ liệu một ô.
- Fast chạy 50 ô. Mỗi model có 10 câu CoverageQA, 5 prompt Infinity-Chat và cùng 10 câu CoverageQA đổi cách hỏi. Chọn theo hash ID, giữ đủ seed. Chỉ dùng để kiểm tra tiến độ, thời gian và lỗi.
- Full chạy đủ 480 ô, trừ đi các ô đã lưu. Mỗi model có 95 câu CoverageQA và 50 Infinity-Chat với 5 seed, 95 câu đổi cách hỏi với 2 seed. Mỗi seed có 8 mẫu cho mỗi phương pháp. Đo thời gian trọn vẹn của seed đầu, SCOUT trước rồi X16 trên cùng worker. Tính cosine bằng BGE-M3 khi sinh xong toàn bộ. Không có đáp án trong gói. Chỉ chấm trên Mac khi đủ kết quả.

    bash b200_branch_test/run_all.sh status
    bash b200_branch_test/run_all.sh stop
    bash b200_branch_test/run_all.sh pack

Ctrl+C chỉ rời màn hình log. Stop dừng cả nhóm và đóng gói. Gõ lại full để tiếp tục kể cả khi chỉ thiếu bước nhúng. Khi đã chạy, gõ lại cùng lệnh để theo dõi. Xem scout.log và ket_qua_branch_test/workers.log nếu lỗi.

Dùng GPUS=0, WORKERS=2, MODELS_DIR=/đường/dẫn, PYTHON=/đường/dẫn/python, NO_DOWNLOAD=1 hoặc MPS=0 trước lệnh nếu cần. Mặc định tự chọn số worker theo VRAM, tối đa 6. Gói cần LLaDA-8B-Instruct, Dream-v0-Instruct-7B và BAAI/bge-m3. Thiếu model thì tải tự động trừ khi bật NO_DOWNLOAD. Nếu thiếu thư viện, gói tạo .venv cục bộ.

Khi status.json báo full_complete=true, gửi lại b200_branch_test/ket_qua_branch_test/ket_qua_branch_test.tar.gz.
