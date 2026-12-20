# Cập nhật sau mỗi đợt chạy

- Xác minh phiên bản SWD, LESS, RPD, CORD, SAFE, EGI, TLC và CAPDEC từ [chỉ mục](sources.csv). Thêm nguồn vào tệp mới khi tác giả công bố mã chạy trọn vẹn hoặc thay đổi giả định. Điểm trong chỉ mục do nhóm tổng hợp chấm để xếp độ ưu tiên kiểm chứng, 5 là cao nhất trên từng thang.
- Tìm tiếp công trình về xác suất thay đổi một quyết định ghi, kỳ vọng số token khác nhau, điều khiển rủi ro khi ghi hai vị trí, semantic rarefaction trong masked diffusion. Không dùng kết quả tìm kiếm âm làm bằng chứng ưu tiên phát minh.
- Sau mỗi vòng, giữ cấu hình và SHA, đối chiếu với Det, EGI, TLC10, RCD-05, RCD v2 trên cùng câu và seed. Xem xét câu nào ảnh hưởng nhiều nhất và độ nhạy theo số nhóm chuẩn. Kiểm tra lại cận khi đổi sang k khác 2.
- Bất kỳ bản nào qua đủ ba tiêu chí một seed mới được chạy 505 và 606. Chỉ khi đạt ở tổng ba seed mới mở rộng. Dùng dữ liệu mới, hai model và fork cùng lịch sử trước khi nâng kết luận từ thăm dò sang khẳng định.
