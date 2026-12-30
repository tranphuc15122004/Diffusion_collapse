# Cách chấm, chốt trước khi có điểm nào (30/12/2026)

**Câu hỏi.** Câu trả lời dài của TWIG đa dạng hơn. Chất lượng từng bản nháp có giảm không?

**Dữ liệu.** 50 đề Infinity-Chat của bảng chính, LLaDA và Dream, 9 phương pháp, năm seed (SRD một seed vì không lấy mẫu), tám bản nháp. Mọi bản nháp đã có từ trước, không viết lại, không chọn lọc.

**Người chấm.** Prometheus 2 7B, thang 1 đến 5 (EMNLP 2024), và Skywork-Reward-V2-Llama-3.1-8B, một điểm thưởng (ICLR 2026). Câu hỏi, thang điểm và cách đọc điểm là của tác giả hai mô hình. Người chấm chỉ thấy đề và một văn bản.

**Số chính, cho từng mô hình viết và từng người chấm.** Điểm trung bình của tám bản nháp, rồi trung bình theo seed, rồi theo đề. TWIG trừ từng phương pháp, khoảng 95% bootstrap theo đề, 10.000 lần. Bản nháp rỗng: Prometheus tính 1 điểm; Skywork chấm như văn bản rỗng.

**Số phụ.**
1. Tỉ lệ thắng: với một đề, bốc một bản nháp của TWIG và một của phương pháp kia, TWIG được điểm cao hơn bao nhiêu phần trăm (hoà tính một nửa).
2. Tỉ lệ thắng chỉ trên các cặp có độ dài gần nhau (số từ của bản ngắn ít nhất bằng 80% bản dài). Lý do: trước khi chấm đã biết bản nháp của TWIG ngắn hơn (LLaDA 36 từ, DAEDAL 51, TCT 59), và người chấm thường thích bài dài. Kèm số đề có cặp như vậy.
3. Điểm trung bình chỉ trên bản nháp dùng được (định nghĩa của SVP).

**Đọc kết quả.** "Không thấy giảm" chỉ được viết khi khoảng 95% của số chính chứa 0 hoặc nằm trên 0, và luôn kèm khoảng đó. Khoảng nằm dưới 0 thì viết là chất lượng thấp hơn, kể cả khi số phụ thuận lợi. Hai người chấm khác nhau thì báo cả hai. Không thêm người chấm, không đổi thang điểm sau khi thấy số.

**Phần QAMPARI.** Seed 1010 cho EOSER, TAPS, TCT chỉ để có hai seed như các phương pháp khác. Bảng chính sẽ dùng trung bình hai seed dù lên hay xuống. Không chạy thêm seed nào nữa vì một giá trị p.
