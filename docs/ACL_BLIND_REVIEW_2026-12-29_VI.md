# Phản biện mô phỏng ACL Rolling Review

**Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models**

Bản nháp nội bộ cho nhóm tác giả, ngày 29/12/2026. Tôi đọc bản ẩn danh biên dịch từ [main.tex](../overleaf_paper/main.tex), gồm 25 trang, phần kết luận ở trang 8 và phụ lục A–G. Tôi chỉ dùng bằng chứng có trong bản nộp để chấm điểm. Tôi không đọc phản biện cũ, nhật ký nghiên cứu hay mã thí nghiệm, không chạy lại mô hình. Tôi đối chiếu một số công trình gần nhất trong tài liệu công khai. Các cặp số dưới đây luôn theo thứ tự LLaDA rồi Dream, trừ khi có ghi chú.

## Đánh giá chung

**3/5 · Findings.** Điều đáng công bố nhất là thí nghiệm cho thấy vị trí mà việc lấy mẫu rộng hơn mang lại thêm đáp án đúng thay đổi theo cấu trúc tập đáp án. Thí nghiệm phát lại lịch giải mã giúp giải thích thêm vì sao quyết định muộn có thể gây tổn thất. Hai kết quả này đủ giá trị ngay cả khi người đọc quyết định dùng một bộ giải mã khác.

Tôi chưa chọn mức 4 vì bài chưa tách rõ lợi ích của việc chọn đúng vị trí khỏi lợi ích của việc kiểm tra ứng viên. Trên dữ liệu có tên riêng dài, vị trí phân nhánh và chất lượng câu trả lời tạm thời cùng thay đổi. Trên dữ liệu thuận lợi nhất, một phương án đơn giản hơn nhiều đã gần đạt kết quả của toàn bộ thuật toán.

| Hạng mục theo [biểu mẫu ARR](https://aclrollingreview.org/reviewform) | Điểm | Cơ sở |
|---|---|---|
| Soundness | 3.5/5 | Can thiệp có đối chứng, kiểm tra độ nhạy tốt. Một số diễn giải cơ chế cần giới hạn phạm vi. |
| Excitement | 3.5/5 | Thí nghiệm đổi vị trí và phát lại lịch gợi ra những phép thử hữu ích cho các nghiên cứu sau. |
| Reproducibility | 3/5 | Có công thức, cấu hình, seed và prompt. Khó tái lập chính xác cách chia dữ liệu, chọn tham số và tạo câu trả lời tạm thời. |
| Confidence | 4/5 | Đã kiểm tra các lập luận chính, phép tính và đối chứng trong phụ lục. Chưa kiểm chứng dữ liệu từng mẫu hay toàn bộ tài liệu liên quan. |

## Tóm tắt và tính mới

Bài hỏi vì sao một mô hình thường xuyên trả lời đúng nhưng cứ lặp lại cùng một đáp án. Tác giả xác định vị trí phân nhánh bằng cách lấy vị trí khác nhau đầu tiên phổ biến nhất giữa các cặp đáp án tham chiếu. Sau đó, tác giả thay đổi vị trí được lấy mẫu rộng, thời điểm chọn token mở đầu và thời điểm để các token khác quan sát nó. SCOUT áp dụng trực giác này bằng cách kiểm tra các câu trả lời tạm thời rồi lấy mẫu token đầu tiên. Bản chuẩn luôn tác động lên vị trí 1. Chỉ các thí nghiệm chẩn đoán mới biết vị trí từ đáp án tham chiếu.

[Ni và cộng sự](https://proceedings.mlr.press/v306/ni26e.html) đã nêu vấn đề trì hoãn token bất định. [Jeon và cộng sự](https://arxiv.org/abs/2609.34509) phân tích thiên lệch do chọn vị trí dựa trên token vừa lấy mẫu và đề xuất EGI. [Che và cộng sự](https://arxiv.org/abs/2610.24795) nghiên cứu thiên lệch tại những lựa chọn có thể định vị trước. Bài này có đóng góp riêng khi đo sự lặp lại **giữa các đáp án đúng**, kiểm tra sự dịch chuyển vị trí trên câu hỏi tự nhiên và tách hai thao tác chọn token và cho phép quan sát token. Tôi xem công thức phân phối ở (2) và phép đạo hàm ở (4) là công cụ giải thích. Giá trị khoa học nằm chủ yếu ở các dự đoán có thể kiểm tra được.

## Điểm mạnh

1. **Đối chứng vị trí có sức thuyết phục.** Việc thêm cụm mở đầu bắt buộc ở §3.3 có thể khiến token 1 gần như tất định. Tác giả xử lý đúng phản biện này bằng 201 cặp QAMPARI có đoạn dẫn, ghép theo mẫu câu hỏi và kích thước tập đáp án. Khi đổi bên trong cặp, vị trí có lợi cũng đổi theo. Tổng lợi thế sau khi cân bằng số lượt đúng là 0.34 [0.24, 0.44] và 0.53 [0.42, 0.64] đáp án **mỗi cặp**. Đây là kết quả mạnh nhất của bài.
2. **Thước đo phù hợp câu hỏi nghiên cứu.** Công thức (1) đúng với các lượt độc lập có cùng phân phối. Phép lấy trung bình trên mọi tập con ở phụ lục C loại bỏ nhiễu do chỉ bốc một tập con. Tác giả gộp seed trước khi bootstrap theo câu hỏi và báo cáo cả trường hợp ghép cùng seed. Kết quả so với Det ổn định ở cả hai cách ghép.
3. **Các kết quả bất lợi được công khai.** Bảng A7 cho biết tiêu chí nào không đạt. Phụ lục G công khai cả trường hợp kết luận thay đổi sát ngưỡng khi tăng số lần bootstrap. Ở §5.5, tác giả phân biệt tỷ lệ cặp dùng được với khoảng cách ngữ nghĩa. Đây là những lựa chọn làm tăng độ tin cậy.

## Những vấn đề ảnh hưởng đến điểm

### 1. SCOUT cải thiện điều gì so với đối thủ gần nhất?

Ở §5.2, tám lượt SCOUT vượt 40 lượt Det là kết quả đúng trong thiết lập được báo cáo. Tuy nhiên, độc giả cần thấy ngay ở phần tóm tắt rằng kết luận về giảm lặp phụ thuộc vào đối chứng. Bảng A8 cho thấy điều này rõ hơn Bảng 1.

| SCOUT trừ đối chứng trên CoverageQA | LLaDA | Dream |
|---|---:|---:|
| Số đáp án khác nhau sau khi cân bằng lượt đúng, so với Det | +0.59 [0.42, 0.77] | +0.79 [0.59, 0.99] |
| Cùng thước đo, so với EGI | +0.02 [−0.11, 0.14] | +0.08 [−0.03, 0.19] |
| Độ chính xác so với EGI, điểm phần trăm | +9.58 [4.53, 14.76] | +20.95 [16.24, 25.95] |

Các khoảng ở hàng thứ hai chưa chứng minh hai phương pháp tương đương. Chúng cũng chưa xác lập ưu thế của SCOUT. Trên Dream, R@8 vẫn tăng 2.62 [1.13, 4.00] điểm so với EGI. Hai kết quả tương thích vì R@8 còn phụ thuộc vào số lượt đúng. Trên LLaDA, mức tăng R@8 chỉ là 0.37 [−1.42, 2.27] điểm.

**Đề nghị** đưa đối chứng EGI vào abstract và phân biệt hai tác dụng trong kết luận. Bảng 3 cho thấy khi bỏ kiểm tra, số đáp án tăng từ 1.87 lên 2.41 và từ 2.27 lên 2.73, trong khi độ chính xác giảm 14.8 và 18.3 điểm. Kiểm tra ứng viên giúp phục hồi độ chính xác với một cái giá đo được về độ phủ.

### 2. Bằng chứng về vị trí mạnh hơn bằng chứng về nguyên nhân SCOUT thất bại

Ở §3.3 và Bảng A3, tác giả thay đổi vị trí lấy mẫu trong bộ giải mã từ trái sang phải. So sánh đó xác định được tác dụng của vị trí trong điều kiện này. Sang §5.4 và §6, tác giả giải thích thất bại của SCOUT bằng việc bỏ lỡ vị trí phân nhánh. Có hai quan sát khiến tôi thận trọng.

- Trên nhóm tên có phần đầu chung, với token đầu do bộ lấy mẫu tuần tự chọn, câu trả lời tạm đúng 10.5% và 23.3%, trong khi câu đầy đủ đúng 42.8% và 57.4% (B.1). Kiểm tra một tên chưa hoàn chỉnh có thể làm hỏng lựa chọn tốt ngay từ đầu.
- Ngay cả trên nhóm ghép cặp có vị trí phân nhánh bằng 1, SCOUT trên LLaDA vẫn mất 7.0 [2.9, 11.2] điểm chính xác so với Det. Trên Dream lại tăng 9.1 [5.0, 13.3] điểm. Việc đặt đúng vị trí chưa bảo đảm hiệu quả.

**Phép thử phân biệt hai cách giải thích** là so sánh SCOUT tại token 1 với SCOUT được cung cấp vị trí tham chiếu trên cùng 201 câu, giữ quy tắc tạo ứng viên, kiểm tra và ngân sách giống nhau. Cần mô tả cách sinh phần đầu trước vị trí đó và tránh cung cấp nội dung đáp án vàng. Nếu chưa thực hiện, có thể giới hạn kết luận ở hiệu quả của can thiệp vị trí trong §3.3 và ghi nhận hai nguyên nhân khả dĩ ở §5.4. Tôi không yêu cầu một thuật toán tự tìm vị trí mới.

### 3. Dữ liệu replay gợi ý tương tác giữa thời điểm chọn và thời điểm hiển thị

Các so sánh ở §3.4, dòng 278–296, có giá trị riêng khi giữ một yếu tố cố định. Phụ lục C, dòng 1319–1323, còn cho phép tính một kết quả đáng chú ý. Bảng dưới lấy hiệu từ các trung bình #Ans đã làm tròn, **chưa cân bằng lượt đúng**.

| Lợi thế của chọn sớm so với chọn muộn | LLaDA | Dream |
|---|---:|---:|
| Token mở đầu hiển thị ngay | 1.49 − 1.17 = +0.32 | 1.54 − 1.31 = +0.23 |
| Token mở đầu bị ẩn | 1.11 − 1.03 = +0.08 | 0.89 − 0.97 = −0.08 |
| Hiệu giữa hai hiệu | +0.24 | +0.31 |

Trên Dream, chiều của hiệu thay đổi theo điều kiện hiển thị. Các trung bình này chưa đủ để kết luận tương tác có ý nghĩa thống kê. Chúng cho thấy vì sao không nên cộng hai chi phí riêng lẻ để giải thích toàn bộ tổn thất.

**Đề nghị** báo cáo khoảng bootstrap ghép cặp theo câu hỏi cho tương tác trên #Ans và độ chính xác, dùng chính bốn điều kiện đã có. Nếu làm thêm cho matched #Ans, dùng chung số lượt đúng nhỏ nhất của cả bốn ô và báo số mẫu còn thông tin. Hiệu giữa hai phép so sánh có hai mức ghép khác nhau rất khó diễn giải. Nêu rõ biến ngẫu nhiên nào được dùng chung giữa lần ghi lịch ban đầu và các lần phát lại. Lịch lấy từ nhánh quyết định muộn giới hạn phạm vi suy luận.

### 4. Lợi ích thực tế của bước sinh lại còn nhỏ trên CoverageQA

Bảng 3 cho phép trả lời trực tiếp câu hỏi của người muốn dùng phương pháp. Nếu trả luôn đáp án tạm của token đã chọn, độ chính xác đạt 64.08% và 68.61%, số đáp án đạt 1.85 và 2.24. Khi sinh lại đầy đủ, các con số tương ứng là 63.50%, 67.84%, 1.87 và 2.27. Phụ lục G cho chênh lệch độ phủ +0.015 [−0.013, 0.046] và +0.029 [−0.006, 0.069]. Phụ lục E báo lấy mẫu trực tiếp từ danh sách nhanh hơn 7.2 và 6.6 lần trên 12 câu development.

Kết quả này củng cố luận điểm rằng token đầu quyết định nhiều điều trên CoverageQA. Nó cũng đặt ra câu hỏi vì sao người dùng cần bước cuối của SCOUT cho chính tác vụ này. Đề nghị đưa tốc độ và độ chính xác của phương án trả trực tiếp vào §5.4. Làm rõ chi phí có tính bước tạo danh sách và xử lý trường hợp không đủ ứng viên hay không. Nêu riêng trường hợp cần sinh tiếp, chẳng hạn khi câu tạm bị cắt ngắn.

Việc giới hạn số lần đánh giá chuỗi là hợp lý cho thiết kế thực nghiệm. Độ dài chuỗi, số lượt gọi và mức song song vẫn khác nhau. Bảng A6 đo 4.1/4.0 giây cho SCOUT và 2.3/2.4 giây cho EGI. Hình A3 còn cho thấy 16 lượt EGI vượt 8 lượt SCOUT về số đáp án. Do chưa có số đo thời gian trực tiếp cho 16 lượt EGI, tôi không suy ra thứ hạng ở cùng độ trễ.

### 5. Mức độ khái quát và khả năng tái lập lựa chọn tham số

Theo §5.2 và phụ lục D, 46/95 câu có độ trùng đáp án cao với tập phát triển đóng góp 90% và 83% mức tăng matched #Ans so với Det. Trong đó 39 câu hỏi về quốc gia. Nhóm còn lại có tập đáp án nhỏ hơn nhiều, trung vị 8 so với 26. Cấu trúc này có thể làm giảm cả số lượt đúng lẫn số lựa chọn có thể thu hồi. **Không đủ căn cứ để kết luận rò rỉ dữ liệu.**

Điều tôi muốn biết là kết quả có phụ thuộc vào một họ câu hỏi hay không. Từ kết quả sẵn có, hãy thử loại toàn bộ câu về quốc gia rồi báo cáo chênh lệch với Det và EGI, khoảng tin cậy và tỷ lệ cặp có ít nhất hai lượt đúng ở cả hai bên. Một phân tích theo nhóm chủ đề sẽ bổ sung thông tin mà bootstrap từng câu chưa cung cấp. QAMPARI không có đoạn dẫn chỉ có 12 và 33 câu thỏa điều kiện này với Det (phụ lục G), nên chưa đủ thay thế phép thử trên.

Phụ lục A cho biết nhóm đã xem kết quả các bộ giải mã trước đó trên tập đánh giá, rồi chốt cấu hình SCOUT trên dữ liệu phát triển. Nhóm so sánh 122 cấu hình bằng các danh sách ứng viên đã lưu. Quy tắc chọn β cho kết quả 3 khi chỉ dùng CoverageQA và 2.5 khi thêm 120 câu sinh tự động có đáp án chưa xác minh. Với β = 3, R@8 kỳ vọng trên danh sách LLaDA giảm 0.58 điểm, lớn hơn chênh lệch 0.37 điểm đã đo giữa SCOUT và EGI. Đây là kiểm tra độ nhạy trên danh sách, chưa phải kết quả chạy lại. **Đề nghị** công bố chênh lệch R@8 so với EGI ở từng nhóm đã chi phối lựa chọn, đặc biệt tại 2.5 và 3, cùng tiêu chí chọn T. Nêu rõ những so sánh nào được ấn định sau khi xem dữ liệu.

## Các điểm cần sửa hoặc làm rõ

- **Bảng 3, §5.4 và phụ lục C.** Hàng hiển thị dùng năm seed, hàng ẩn dùng hai. Lấy trực tiếp hai hàng cho 14.03 và 30.58 điểm, trong khi văn bản nêu 14.7 và 29.8. Phụ lục C giải thích được chênh lệch bằng các mốc 63.42 và 65.72 trên cùng hai seed. Thêm hàng đối chứng hai seed ngay trong bảng để độc giả tự kiểm tra được.
- **Hình 2c và dòng 310–312.** Hình vẽ khoảng cho từng tỷ lệ xếp hạng. Bằng chứng rằng chênh lệch dương ở cả năm checkpoint nằm ở chú thích Bảng A13. Dẫn thẳng tới A13 hoặc vẽ khoảng cho hiệu ghép cặp.
- **Thuật toán A1 và phụ lục C.** Cho biết chính xác các vị trí được điền trong từng lượt greedy, cách xử lý đồng hạng khi xác suất sau top-p bằng 1 và cách chọn từ danh sách khi gặp token dừng. Quy tắc ở B mô tả biến thể EGI, cần nói rõ phần nào áp dụng cho SCOUT chuẩn.
- **Bảng A4.** Seed 42 chỉ áp dụng sau khi bỏ 30 ID pilot của mỗi bộ dữ liệu. Cần danh sách ID pilot hoặc tệp phân chia cuối cùng. Với 201 cặp QAMPARI, nêu cách chọn khi có nhiều đối tác hợp lệ, có dùng lại câu hỏi hay không và đơn vị bootstrap cho hiệu chéo. Nếu tái sử dụng câu hỏi, cần xét sự phụ thuộc đó khi tính khoảng.
- **§5.5 và Bảng A12.** Khoảng cách có điều kiện so với EGI thay đổi −0.003 [−0.019, 0.011] và +0.010 [−0.010, 0.029]. Cách diễn giải hiện tại về tỷ lệ cặp dùng được là phù hợp. Nên gọi đây là tỷ lệ vượt bộ lọc tự động, công bố toàn bộ mẫu từ chối và lưu ý rằng từ chối hợp lý vẫn có thể bị tính là lỗi.

## Ba câu hỏi dành cho tác giả

1. Trong các câu mà EGI chọn vị trí khác token 1, SCOUT có còn hơn EGI có kiểm tra khi dùng cùng cách sinh tiếp, cùng ngân sách và cùng seed? Kết quả trên nhóm EGI cũng chọn token 1 sẽ là đối chứng hữu ích.
2. Tương tác trong bốn điều kiện replay có còn rõ sau khi cân bằng số lượt đúng chung cho cả bốn ô? Bao nhiêu câu còn đóng góp thông tin?
3. Sau khi loại câu hỏi về quốc gia, mức tăng so với Det và EGI thay đổi thế nào? Nhóm có thể cung cấp các ID phân chia và số liệu chọn β để kiểm tra kết quả này không?

## Giới hạn, đạo đức và yếu tố có thể thay đổi điểm

Phần Limitations và Ethical Considerations nhìn chung phù hợp. Bài thừa nhận phạm vi tiếng Anh, khả năng thiên lệch về tên quen thuộc và giới hạn của đánh giá tự động. Tôi chưa thấy dấu hiệu cần chuyển sang phản biện đạo đức chuyên sâu từ nội dung đã đọc. Chưa có checklist nộp bài trong phạm vi đánh giá. Đề nghị mô tả cách xử lý dữ liệu hội thoại khi dùng mô hình chấm ngoài, phiên bản mô hình và prompt chấm để người đọc hiểu điều kiện đánh giá.

**Điều có thể đưa điểm lên 3.5–4** là bằng chứng cho thấy vị trí có giá trị dự đoán ngoài thông tin entropy và chất lượng câu trả lời tạm, cùng với ước lượng rõ ràng cho tương tác khi replay. Nếu chỉ còn thời gian sửa bản thảo, tôi sẽ ưu tiên trình bày kết quả đổi vị trí trên QAMPARI và hai hiệu có điều kiện ở §3.4 ngay trong abstract, thêm đối chứng EGI và rút gọn các tuyên bố về nguyên nhân thất bại trên tên dài. Chạy thêm nhiều checkpoint cùng loại sẽ ít thay đổi đánh giá của tôi.

---

Đây là phản biện mô phỏng do AI soạn theo yêu cầu của tác giả để chỉnh sửa nội bộ. Điểm là nhận định của một lượt đọc, không dự báo quyết định của hội nghị. Quy trình đối chiếu kết luận với bằng chứng có sử dụng kỹ năng peer-review trong [Kassis và cộng sự, Scientific Agent Skills (2026)](https://arxiv.org/abs/2609.00065). Nhóm tác giả chịu trách nhiệm kiểm chứng trước khi sử dụng.
