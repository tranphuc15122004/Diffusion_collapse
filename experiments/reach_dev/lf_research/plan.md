# Kế hoạch kiểm tra lựa chọn vị trí với LLaDA

Mục tiêu là vượt EGI về equal-hit và TLC10 về Recall trong khi đạt A3 trên 30 câu DEV, đồng thời so từng cặp với RCD-05 và RCD v2. Đã có các báo cáo LF_TARGETS, LEFTFLOOR_LOOP, tài liệu khóa Phase II và mã của dự án. Các vòng mới không thay đổi ngân sách sinh.

- H1. Giảm can thiệp khi phân phối ở cùng một vị trí thay đổi mạnh cải thiện cận dưới ΔAcc so với F24 mà không mất hai lợi thế. Đối chứng đảo chiều và tắt điều kiện.
- H2. Phân biệt cơ hội sinh thêm nhóm đúng và rủi ro làm mất hit bằng một cận dưới cho hiệu quả của việc ghi sớm. Đối chiếu cận với trường hợp phân phối sai và ví dụ nhiều token cùng một nhóm.
- H3. Một quy tắc theo trạng thái có thể đạt đồng thời ba tiêu chí trên 404 và tiếp tục đạt trên 404, 505, 606. Chỉ thêm hai seed khi sàng lọc đạt cả ba.
- H4. Mức tăng equal-hit không phụ thuộc một câu. Báo cáo độ nhạy bỏ từng câu và tầng có trên 15 nhóm chuẩn.

Dùng công cụ tìm bài và web, tài liệu gốc, mã công khai và dữ liệu repo. Kiểm tra cả công trình phản bác về độ tin cậy, lệ thuộc thứ tự và đa dạng giả tạo. Ghi riêng lập luận tự chứng minh, bằng chứng quan sát và nguồn đối chiếu. Với thiếu nguồn độc lập, không kết luận tính mới. Dừng mở thêm seed cho cấu hình trượt. Giữ A100 kết nối. Rủi ro chính gồm chọn theo DEV, chênh lệch giữa token và nhóm, không đồng nhất thứ tự, nhiễu seed, nhiều so sánh và chi phí GPU.
