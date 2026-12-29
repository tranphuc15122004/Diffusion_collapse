# LLaDA2.0-mini: chạy nốt phần chưa có (chốt ngày 29/12/2026, trước khi chạy)

**Chạy gì.** Partner đã đăng ký khối C2b trong `supplement_3090/plan_3090.py`: LLaDA2.0-mini, 95 câu test của CoverageQA, ba bản (`llada2_det`, `llada2_ord20`, `llada2_openfirst`), seed 404 và 505, tổng 570 ô. Máy RTX 3090 đã chạy 282 ô: 94 câu ở seed 404. Ở đây chạy đúng phần còn lại:

- seed 505, đủ 95 câu: 285 ô;
- câu cuối của seed 404: 3 ô. Lượt trước đi lần lượt từng câu và dừng sau 94 câu nên câu thiếu được suy ra là câu cuối danh sách. Khi có tệp từng câu của partner thì đối chiếu lại.

**Mã và model.** Mã của partner ở commit `d3a80d0`, không sửa. Model `inclusionAI/LLaDA2.0-mini`, phiên bản `dad945c`, bf16, `transformers` 4.57.6. Khác lượt trước ở card: một card A100 thay cho RTX 3090 ghép A4000.

**Đã biết gì trước khi chạy.** Trung bình của seed 404 trong báo cáo của partner (Acc / Recall@8 / số đáp án đúng khác nhau): Det 66,89 / 7,08 / 0,83; ord20 67,02 / 8,70 / 0,99; OpenFirst 67,15 / 8,94 / 1,34. Chưa ai chạy seed 505.

**Đọc kết quả thế nào.** So chính: OpenFirst trừ Det, số đáp án khác nhau tại cùng số bản đúng, kèm chênh lệch Acc. So phụ: OpenFirst trừ ord20. Khoảng 95% lấy mẫu lại theo câu hỏi. Chỉ viết "mức tăng giữ được trên LLaDA2.0-mini" khi cận dưới của số đáp án lớn hơn 0 và cận dưới của Acc lớn hơn −3 điểm. Nếu không đạt thì báo đúng số đo được.

**Báo cáo.** Chưa có tệp từng câu của seed 404 thì hai seed báo riêng thành hai lượt chạy, không gộp. Ghi kèm chi phí: OpenFirst dùng khoảng 287 chuỗi mỗi câu, hai bản kia 256.

**Không làm.** Không thêm câu, seed hay bản nào. Không chỉnh hằng số nào theo kết quả này.
