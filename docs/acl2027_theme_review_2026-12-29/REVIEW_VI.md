# ACL 2027 · Phản biện ẩn danh mô phỏng

## 01. Đánh giá của phản biện

**Lost at the Branch Point: Tracing and Reducing Answer Collapse in Diffusion Language Models**

Theme Track · Homogenization and Knowledge Collapse in LLMs · Long paper · 29/12/2026

> **Overall 3/5 · Findings.** Tôi tin rằng việc thay đổi cách giải mã có thể giúp cùng một mô hình cho nhiều đáp án đúng khác nhau hơn. Phát hiện đáng công bố nhất là vị trí có lợi để mở rộng lấy mẫu dịch chuyển theo cấu trúc đáp án. Tôi còn phân vân liệu vị trí đó có cung cấp thông tin vượt quá độ bất định sẵn có của mô hình, và liệu nó có giải thích được thất bại trên tên dài.

| Tiêu chí ARR | Điểm | Lý do chi phối |
|---|---|---|
| Soundness | 3.5/5 | Các đối chứng đủ sức bảo vệ kết luận hẹp. So sánh giữa những cơ chế cạnh tranh còn thiếu. |
| Excitement | 3.5/5 | Thí nghiệm đổi vị trí và phát lại lịch có thể thay đổi cách cộng đồng kiểm tra sự lặp lại. |
| Reproducibility | 3/5 | Có công thức và nhiều thông số. Khó dựng lại tập câu hỏi, lịch phát lại và quyết định chọn β. |
| Confidence | 4/5 | Đã kiểm tra lập luận, đối chiếu bảng và tính lại một số hiệu. Chưa tái lập từ đầu ra từng mẫu. |

### Tôi hiểu đóng góp của bài như thế nào?

Một người hỏi cùng câu nhiều lần có thể luôn nhận được thông tin đúng nhưng chỉ gặp một ví dụ. Tác giả dùng các câu có nhiều đáp án kiểm chứng được để tìm nơi những lựa chọn khác biến mất. Họ thay đổi vị trí lấy mẫu, thời điểm chọn token đầu và thời điểm các vị trí khác thấy token ấy. SCOUT kiểm tra câu trả lời tạm để lấy mẫu token đầu. Vị trí phân nhánh từ tham chiếu chỉ phục vụ chẩn đoán.

### Vì sao tôi sẽ bảo vệ bài trước area chair?

**Thiết kế.** Các cặp câu QAMPARI có tiền tố tự nhiên giúp kiểm tra cách giải thích mà tiền tố áp đặt chưa loại được. **Đo lường.** Cân bằng số lượt đúng khiến câu hỏi về lặp lại trở nên kiểm chứng được. **Minh bạch.** Bảng A7 và phụ lục B, D, G trình bày cả kết quả không đạt tiêu chí. Nên giữ cả ba ưu điểm khi rút gọn.

### Cách dùng tài liệu

Trang 2–10 là nhận xét khoa học. Trang 11–13 dành cho nhóm sửa bài. Mã trong ngoặc vuông tra được trong **REVISION_TRACKER.xlsx**. Mọi cặp số theo thứ tự LLaDA rồi Dream, trừ khi ghi khác. Khoảng trong ngoặc vuông là khoảng tin cậy 95% của bản thảo. Điểm theo [ARR Review Form](https://aclrollingreview.org/reviewform) là mô phỏng của một lượt đọc.

## 02. Bài đã đúng chủ đề. Đâu là tính mới?

**[T01–T03]** Tiêu đề, abstract, §1–2 và §6 · Trang 1–3, 8 của bản thảo

[CFP chính thức của ACL 2027](https://2027.aclweb.org/calls/main/) mời nghiên cứu về các cơ chế làm giảm đa dạng, bao gồm giải mã, biện pháp khắc phục và sự đánh đổi khi khám phá nhiều phương án. Bài đáp ứng trực tiếp cả ba. Nghiên cứu theo thời gian, so sánh với con người và thử nghiệm đa ngôn ngữ đều là hướng mở rộng tùy chọn.

### Phân biệt hiện tượng trước khi trình bày phương pháp

| Cấp độ | Độc giả có thể kết luận gì? |
|---|---|
| Trong một mô hình | Với cùng câu hỏi, cùng trọng số và một ngân sách mẫu, lựa chọn bộ giải mã ảnh hưởng đến sự lặp lại giữa các đáp án đúng. Đây là trọng tâm. |
| Kiến thức tiếp cận được | Hoàn tất các token mở đầu cho thấy có thể sinh thêm đáp án được chấp nhận. Phép thử chưa định lượng toàn bộ tri thức được lưu trong trọng số. |
| Giữa mô hình và theo thời gian | Năm checkpoint cung cấp năm so sánh nội bộ. Chưa đo sự hội tụ giữa chúng, suy giảm do huấn luyện lặp hay tác động xã hội. |

### Khoảng trống phải làm rõ ở §2

[Ni và cộng sự](https://proceedings.mlr.press/v306/ni26e.html) đã mô tả việc né token bất định. [Jeon và cộng sự](https://arxiv.org/abs/2609.34509) tách thiên lệch khi xếp hạng theo đề xuất vừa lấy mẫu và đưa ra EGI. [Che và cộng sự](https://arxiv.org/abs/2610.24795) đã chọn sớm tại vị trí được chỉ định trước. Vì thế, chỉ nói “hãy quyết định sớm” sẽ khiến đóng góp trông nhỏ. Hãy nêu ngay điều cả ba nhận xét trên chưa đủ để dự đoán.

**Dự đoán 1.** Khi đáp án hợp lệ cùng mở đầu bằng một tên, việc mở rộng lấy mẫu ở vị trí phân biệt chúng có lợi hơn ở token 1. Thứ tự lợi ích đảo lại trên câu ghép cặp. Đối chứng cần thiết là một vị trí cũng có nhiều lựa chọn khả thi.

**Dự đoán 2.** Với lịch đã cố định, ngay cả khi token đầu được nhìn thấy từ đầu, phân phối dùng để chọn nó vẫn ảnh hưởng đến độ phủ. Thiết kế phát lại kiểm tra trực tiếp dự đoán này.

[Artificial Hivemind](https://arxiv.org/abs/2510.22954) phân biệt lặp trong và giữa mô hình. [Wright và cộng sự](https://arxiv.org/abs/2510.04226) đo đa dạng của các mệnh đề thực tế. Dùng hai mốc này để giới hạn ý nghĩa của “knowledge”. Đối chiếu [SimpleStrat](https://arxiv.org/abs/2410.09038) ở cấp prompting và [Self-Repulsive Sampling](https://arxiv.org/abs/2609.39560) ở cấp phối hợp các lượt. Giải thích vì sao bài giữ các lượt độc lập. Không cần biến mọi công trình liên quan thành một baseline phải chạy.

## 03. Đo sự đồng nhất giữa các câu trả lời đúng

**[M01–M04]** §3.1–3.2, §5.1–5.2, Hình 1, A5b, Bảng 2, A8, A13, phụ lục C và G

### Vấn đề lớn 1 · Chỉ số chính phụ thuộc vào đối thủ

Công thức (1) đúng cho K lượt độc lập cùng phân phối. Tách xác suất đúng a khỏi phân phối đáp án khi đúng là lựa chọn tốt. Trong phép so sánh thực tế, số lượt đúng chung m lấy theo bên nhỏ hơn và thay đổi theo từng cặp. Khi m bằng 0 hoặc 1, hiệu bằng 0 do định nghĩa. Những trường hợp này không cung cấp thông tin về lặp. Giữ chúng trong trung bình là hợp lý nếu câu hỏi là lợi ích bình quân trên mọi yêu cầu.

| Đối thủ của SCOUT | Cặp có m ≥ 2 trên 2 375 cặp seed–câu | Hiệu ở cặp có thông tin | Hiệu toàn tập |
|---|---|---|---|
| Det · LLaDA | 1 434 (60.4%) | +0.98 | +0.59 |
| Det · Dream | 1 363 (57.4%) | +1.37 | +0.79 |
| EGI · LLaDA | 1 543 (65.0%) | +0.03 | +0.02 |
| EGI · Dream | 1 563 (65.8%) | +0.12 | +0.08 |

Tỷ lệ do tôi tính từ phụ lục G. Tích của hai cột giữa khớp xấp xỉ cột cuối do làm tròn. Giới hạn phân tích vào cặp có thông tin cũng không làm xuất hiện một lợi thế lớn trước EGI. Các cặp dùng lại câu và mẫu, nên đơn vị suy luận vẫn là câu hỏi.

### Phép kiểm tra sát với Theme Track nhất

**Đề xuất dùng lại đầu ra.** Với n lượt đúng và số lần xuất hiện n_g của từng nhóm đáp án g, xác suất hai lượt đúng lấy không hoàn lại trùng đáp án trong lô là C = Σ_g n_g(n_g − 1) / [n(n − 1)]. Đây chính là 2 − U(2). Bài đã tính đại lượng liên quan ở Hình A5b, nhưng chọn lô đủ điều kiện riêng cho mỗi decoder. Điều cần thêm là so sánh ghép cặp trên cùng tập đủ điều kiện.

Dùng các lô cùng câu, cùng seed, cả Det, EGI và SCOUT đều có n ≥ 2. Báo số câu, số lô giữ lại và độ chính xác. Lấy trung bình theo seed trong câu rồi bootstrap theo câu. Làm thêm bản ghép từng cặp nếu giao ba bên nhỏ. Ghi rõ đây là tập được chọn sau khi thấy kết quả, giữ chỉ số toàn tập bên cạnh.

> **Tiêu chí kết luận.** Nếu chỉ Det có C cao hơn SCOUT một cách rõ ràng, giới hạn kết luận giảm lặp ở Det. Nếu ít câu đủ điều kiện, ghi rõ độ bất định. Một lô thiếu hai lượt đúng không được gán xác suất trùng bằng 0.

## 04. Vị trí phân nhánh hay chỉ là nơi có thể đổi token?

**[B01–B04]** §3.3, dòng PDF 216–259 · Hình 2a, Bảng A2–A3, phụ lục B–B.1

### Vấn đề lớn 2 · Độ mạnh thực tế của can thiệp

Trên CoverageQA, 87/88 câu nhiều đáp án phân nhánh ở token 1. Khi yêu cầu câu bắt đầu bằng “One example is”, mở rộng lấy mẫu ở token 1 không thay đổi bất kỳ đầu ra nào. Đó là một đối chứng âm hữu ích. Tuy nhiên cùng nhiệt độ danh nghĩa có thể chỉ tạo ra một ứng viên ở vị trí này và tám ứng viên ở vị trí kia. Reviewer có thể giải thích kết quả bằng số lựa chọn khả thi mà không cần biết tập đáp án đúng.

**Bằng chứng mạnh hơn đã có.** Trên 201 cặp QAMPARI có đoạn dẫn, tổng lợi thế khi chọn đúng vị trí trên hai vế sau cân bằng lượt đúng là +0.34 [0.24, 0.44] và +0.53 [0.42, 0.64] đáp án mỗi cặp. Ở vế có tên chung, b còn hơn b+1 lần lượt +0.31 và +0.49. Đưa hiệu sau ghép của đối chứng liền kề này vào phần chính. Chỉ viết “tốt nhất trong các vị trí đã thử”.

**Lưu ý về đơn vị.** Ghép theo mẫu câu hỏi và kích thước tập đáp án chỉ kiểm soát một phần khác biệt. Độ dài tên, xác suất của tiền tố, số bí danh và khả năng sao chép từ đoạn dẫn có thể khác. Báo phân bố các yếu tố này ở hai vế nếu còn dữ liệu.

### Cách kiểm tra giả thuyết cạnh tranh

**Bước 1.** Với cùng tiền tố trước khi can thiệp tại mỗi vị trí, ghi số ứng viên không phải stop, entropy và độ thay đổi phân phối giữa sampler gốc và sampler mở rộng. Có thể dùng nửa tổng chênh lệch tuyệt đối xác suất trên hợp các token, kể cả stop. Ưu tiên phân phối trước lấy mẫu. Tỷ lệ đổi token quan sát được là mô tả bổ sung, không dùng nó để chọn hậu nghiệm các lô thắng.

**Bước 2.** Trên các câu có độ thay đổi tương tự giữa b và b+1, kiểm tra lại lợi thế của b. Nếu không có đủ miền chung, công khai phân bố và giới hạn suy luận. Nếu có thêm ngân sách, so b với vị trí chọn theo entropy ở đúng các trạng thái giải mã tuần tự. EGI chọn trên canvas trống nên trả lời một câu hỏi khác.

**Bước 3.** Kiểm tra độ ổn định của b khi đổi bí danh, khoảng trắng đầu và cách tách token trong prompt thật. Phân biệt vị trí modal của cả tập và vị trí phân biệt năm tên trong đoạn dẫn. Báo tỷ lệ đồng ý và hiệu ứng trên tập ổn định, kèm số cặp còn lại.

> **Điều làm tôi nâng điểm.** Lợi thế của b còn xuất hiện khi vị trí đối chứng cũng có cơ hội thay đổi. Nếu không, phát hiện còn giá trị là điểm phân nhánh tham chiếu giúp nhận diện nơi phép can thiệp đã thử hiệu quả. Khả năng dự đoán vượt entropy vẫn để ngỏ.

## 05. Vì sao SCOUT bỏ lỡ tên có tiền tố chung?

**[B05–B07]** §5.4, dòng PDF 505–521 và §6 · Bảng 3, A3, phụ lục B.1–B.2

### Vấn đề lớn 3 · Hai nguyên nhân cùng thay đổi

Ở §3.3, tác giả mở rộng lấy mẫu tại một vị trí đã biết khi giải mã từ trái sang phải. SCOUT chuẩn lại chọn token 1, kiểm tra tên bằng hai lượt hoàn tất tạm rồi dùng lịch sinh riêng. Thí nghiệm đầu cho thấy lợi ích của vị trí trong bộ giải mã tuần tự. Nó chưa tách riêng nguyên nhân SCOUT thất bại trên cùng loại câu hỏi.

| QAMPARI có đoạn dẫn · số đáp án đúng khác nhau | LLaDA | Dream |
|---|---|---|
| Tên có phần đầu chung, SCOUT trừ Prefix | 0.59 − 1.01 = −0.42 | 0.91 − 1.34 = −0.43 |
| Câu ghép phân nhánh ở 1, SCOUT trừ Prefix | 0.70 − 0.66 = +0.04 | 1.05 − 1.02 = +0.03 |
| Chênh lệch giữa hai hiệu trên | +0.46 | +0.46 |

Đây là phép tính mới từ trung bình làm tròn ở A3, **chưa cân bằng lượt đúng, chưa có khoảng tin cậy**. Nên ước lượng trực tiếp chênh lệch theo cặp. Đối chứng Prefix quan trọng vì trên nhóm tên chung, nó vượt SCOUT về cả số đáp án và độ chính xác. So với Det trên cùng nhóm, SCOUT lại tăng số đáp án thô dù mất 12.2 và 10.1 điểm phần trăm chính xác.

### Phân biệt lỗi tìm vị trí với lỗi kiểm tra tên

**Đã biết.** Trên các token đầu do Prefix chọn, tỷ lệ đúng của câu tạm chỉ 10.5% và 23.3%, so với 42.8% và 57.4% khi sinh đủ. Ngay ở nhóm phân nhánh tại 1, SCOUT so với Det thay đổi độ chính xác −7.0 và +9.1 điểm. Bản tự tìm nhánh đặt đúng b ở 13 và 17 trên 201 câu với seed 1201.

**Nếu chạy thêm một thí nghiệm.** Dùng cùng lịch tuần tự cho hai nhánh của phép thử. Áp dụng quy tắc chọn ứng viên của SCOUT tại 1 hoặc tại b. Trước b, sinh phần đầu theo quy tắc gốc, chỉ truyền chỉ số b, không truyền tên vàng. Giữ ngân sách, độ dài, seed và cách sinh tiếp tương ứng. Báo cả trường hợp dừng trước b. Nếu đủ tài nguyên, lặp với β = 0 ở cả hai vị trí để kiểm tra tác dụng của bộ kiểm tra. Gọi đây là biến thể chẩn đoán dùng vị trí tham chiếu.

> **Nếu không chạy thêm.** Dùng kết quả âm làm ranh giới áp dụng. Cả lỗi định vị và chất lượng câu tạm đều phù hợp dữ liệu. Sửa câu “The obstacle is locating the branch” ở §5.4 và liên kết trực tiếp với B.1.

## 06. Chọn khi nào và cho thấy khi nào?

**[R01–R03]** §3.4, dòng PDF 260–296 · Hình 2b, phụ lục C, §5.4, Bảng 3

### Vấn đề lớn 4 · Hai tác động đơn chưa mô tả trọn bốn điều kiện

Tôi đánh giá cao việc phát lại cùng một lịch và dùng chung biến ngẫu nhiên. Ở cùng thời điểm chọn sớm, việc ẩn token làm mất 0.11 và 0.14 đáp án sau ghép. Khi luôn cho thấy từ đầu, dùng phân phối muộn làm mất 0.19 và 0.18. Hai phép so sánh này trả lời hai câu hỏi hợp lệ. Độc giả còn cần biết tác động này phụ thuộc vào điều kiện kia đến mức nào.

| #Ans thô · phụ lục C, dòng 1319–1323 | LLaDA | Dream |
|---|---|---|
| Chọn sớm, thấy ngay / bị ẩn | 1.49 / 1.11 | 1.54 / 0.89 |
| Chọn muộn, thấy ngay / bị ẩn | 1.17 / 1.03 | 1.31 / 0.97 |
| Sớm trừ muộn khi thấy ngay | +0.32 | +0.23 |
| Sớm trừ muộn khi bị ẩn | +0.08 | −0.08 |
| Tương tác ước tính từ các trung bình | +0.24 | +0.31 |

**Phép tính bổ sung.** Với accuracy, cùng phép tính cho (61.1 − 62.2) − (55.5 − 57.1) = +0.5 điểm và (59.9 − 63.6) − (38.2 − 48.6) = +6.7 điểm. Các chênh lệch này dùng số làm tròn. Dấu của hiệu thô đảo trên Dream khi ẩn token, nhưng chưa biết độ bất định. Không cộng hai chi phí ở §3.4 thành tổng tổn thất.

### Phân tích có thể thực hiện từ bốn ô đã chạy

Với từng câu và seed 1201, 1301, lấy hiệu giữa hai hiệu như trên, trung bình theo seed rồi bootstrap theo câu với cùng chỉ số ở bốn ô. Báo #Ans và Acc riêng. Với matched #Ans, lấy m nhỏ nhất chung cả bốn ô trong từng câu–seed, nêu số câu và số lô còn m ≥ 2. Giữ các hiệu ghép từng cặp ban đầu để đối chiếu. Nếu khoảng chứa 0, chỉ khẳng định các hiệu có điều kiện.

**Điểm cần mô tả để lặp lại.** Lịch đến từ một đường sinh ép chọn muộn. Phân phối muộn dùng ngữ cảnh của đường sinh này. Nêu rõ các biến ngẫu nhiên của lần ghi có được dùng lại khi phát hay chỉ được chia sẻ giữa bốn lần phát. Mô tả cách đổi chỗ token, số vị trí cam kết mỗi bước và xử lý stop. Giới hạn kết luận ở lịch phát lại đó.

> **Lỗi dễ sửa ở Bảng 3.** Hàng thấy ngay dùng năm seed, hàng ẩn dùng hai. Hiệu trong văn bản dùng mốc hai seed 63.42/65.72 nên cho 14.74/29.80 điểm. Trừ ngay hai hàng đang in lại cho 14.03/30.58. Thêm hàng cùng hai seed. Đây là phép thử khác với Hình 2b.

## 07. So với EGI, lợi ích thật sự nằm ở đâu?

**[E01–E04]** §3.5, §4.1–4.2, §5.2–5.4 · Bảng 1, 3, A7–A10, A13, phụ lục B và G

### Vấn đề lớn 5 · Cần tách đóng góp của từng quyết định

Bảng A8 đã chứa kết quả cần đưa lên phần chính. Sau đây là SCOUT trừ đối thủ trên CoverageQA, ghép mọi cặp seed. Đơn vị của Acc và R@8 là điểm phần trăm. Cột còn lại đếm số đáp án khác nhau.

| So sánh | ΔAcc | ΔR@8 | Δ#Ans đã ghép |
|---|---|---|---|
| Det · LLaDA | +4.16 [−2.32, 10.61] | +4.88 [2.81, 7.09] | +0.59 [0.42, 0.77] |
| Det · Dream | +16.61 [10.16, 23.37] | +8.03 [5.57, 10.90] | +0.79 [0.59, 0.99] |
| EGI · LLaDA | +9.58 [4.53, 14.76] | +0.37 [−1.42, 2.27] | +0.02 [−0.11, 0.14] |
| EGI · Dream | +20.95 [16.24, 25.95] | +2.62 [1.13, 4.00] | +0.08 [−0.03, 0.19] |

**Cách đọc kết quả.** So với Det, độ phủ sau ghép tăng rõ. So với EGI ở hai bản Instruct, accuracy tăng rõ và độ phủ sau ghép còn bất định. Khoảng chứa 0 chưa chứng minh tương đương. Cũng tránh khái quát kết quả này sang Base, nơi A8 cho hiệu sau ghép dương so với EGI. T4 ở A7 không đạt trên LLaDA.

**Sửa diễn giải dòng 533–535.** EGI có quy tắc mới tăng 11.2 và 17.7 điểm so với EGI gốc. Đối chiếu Bảng A5, Thuật toán A1 và B cho thấy cả phân phối đề xuất, nhiệt độ, ứng viên và khâu kiểm tra có thể thay đổi. Gọi đây là tác dụng của toàn bộ quy tắc chọn. Muốn quy riêng cho kiểm tra, cần cùng EGI và cùng danh sách với β = 0 so với 2.5.

### Kết quả đáng đưa vào thông điệp chính

Ở SCOUT, Bảng A9 cô lập tốt hơn thay đổi β. Kiểm tra phục hồi 14.82 và 18.29 điểm chính xác, đồng thời mất 0.54 và 0.46 đáp án. Khi dự đoán thứ hạng đúng tốt hơn, bộ kiểm tra vẫn có thể làm các đáp án đúng tập trung hơn. Nếu còn danh sách, gộp xác suất theo nhóm bí danh, chuẩn hóa trong các nhóm đúng rồi đo tổng bình phương xác suất ở β = 0, 1, 2.5. Giữ nguyên tập ứng viên, báo số danh sách không có đáp án đúng và phân biệt kỳ vọng từ danh sách với kết quả sinh thật.

> **Giới hạn.** Tăng độ tập trung chưa chứng minh ưu ái kiến thức phổ biến. Cần thước đo độ phổ biến độc lập nếu muốn đưa ra kết luận đó.

## 08. Kết quả có đứng vững ngoài nhóm câu thuận lợi?

**[G01–G04]** §5.2, §5.3 · Phụ lục A, C, D, G, Hình A2, Bảng A1, A4, A7, A18

### Vấn đề lớn 6 · Thành phần của tập câu hỏi

| CoverageQA | Trùng cao | Trùng thấp |
|---|---|---|
| Số câu và số câu về quốc gia | 46 câu, 39 về quốc gia | 49 câu, 9 về quốc gia |
| Trung vị kích thước tập đáp án | 26 | 8 |
| Δ#Ans sau ghép so với Det | +1.10 / +1.35 | +0.11 / +0.26 |

Nhóm trùng cao đóng góp 90% và 83% tổng mức tăng. Chỉ 9 câu hoàn toàn không chung bí danh với tập phát triển. Quy mô tập đáp án, chủ đề, độ khó và trùng lặp cùng thay đổi. Bản thảo đã thừa nhận điều này. Tôi không thấy căn cứ để quy tác động cho rò rỉ dữ liệu.

**Phân tích ưu tiên.** Giữ nguyên cách gán chủ đề của phụ lục D, loại 39 + 9 câu về quốc gia và phân tích 47 câu còn lại. Báo thêm kết quả trên phần nhiều đáp án của nhóm đó. Với Det và EGI, nêu số câu, số lô có thông tin, Acc, #Ans sau ghép và khoảng theo câu. Nếu có đủ nhóm chủ đề, lần lượt bỏ từng nhóm để phát hiện phụ thuộc. Đánh dấu đây là kiểm tra độ nhạy sau khi xem kết quả.

### Mức độ độc lập của việc chọn cấu hình

Nhóm đã xem kết quả các bộ giải mã trước trên tập đánh giá. Cấu hình cuối được chốt trên tập phát triển. Trong 122 cấu hình, quy tắc chọn β cho 3 khi chỉ dùng CoverageQA, cho 2.5 khi thêm 120 câu sinh có đáp án chưa xác minh. Trên danh sách đánh giá LLaDA, β = 3 làm R@8 kỳ vọng giảm 0.58 điểm. Mức này lớn hơn chênh lệch đo được +0.37 so với EGI. Hai nguồn số khác nhau nên chưa thể kết luận thứ hạng đảo chiều.

**Sửa tối thiểu.** Cho biết nhóm nào loại β = 3, biên so với EGI ở cả 2.5 và 3, cách chọn T = 4, số ứng viên và ba prompt. Công bố mốc thời gian chốt thiết kế, tiêu chí T1–T7 và các phân tích bổ sung. Phân biệt 120 câu chọn cấu hình với 63 câu sinh ở phần báo cáo loại trừ, ghi rõ có giao nhau hay không.

> **Chứng cứ chuyển miền.** Trên 500 câu QAMPARI không có đoạn dẫn, chỉ 12/33 câu có ít nhất hai lượt đúng cho cả Det và SCOUT. R@8 tăng rõ so với Det trên Dream, còn tiêu chí dự kiến trước ba đối thủ chưa được xác lập. Tránh dùng tập này để khẳng định giảm lặp rộng rãi.

## 09. Có cần sinh lại toàn bộ câu trả lời?

**[D01–D04]** §4.1–4.3, §5.2, §5.4 · Bảng 3, A6, A9, A10, Hình A3–A4, Thuật toán A1

### Vấn đề lớn 7 · Phương án đơn giản nhất đang nằm cuối bảng

| CoverageQA · năm seed | Acc LLaDA | #Ans LLaDA | Acc Dream | #Ans Dream |
|---|---|---|---|---|
| Trả câu tạm của token đã chọn | 64.08% | 1.85 | 68.61% | 2.24 |
| SCOUT đầy đủ | 63.50% | 1.87 | 67.84% | 2.27 |

Sinh lại thay đổi #Ans +0.015 [−0.013, 0.046] và +0.029 [−0.006, 0.069]. Từ số đếm ở G, hiệu chính xác bằng (10 − 32)/3 800 và (29 − 58)/3 800, tương ứng khoảng −0.58 và −0.76 điểm. Chưa có khoảng ghép cho hai hiệu chính xác ở đây. Kết quả ủng hộ giả thuyết token đầu mang nhiều thông tin khi đáp án ngắn, đồng thời làm yếu lý do dùng toàn bộ decoder trong trường hợp này.

**Đề nghị.** Đặt kết quả này cạnh thí nghiệm sinh lại ở §5.4. Nêu khi nào hoàn tất tạm không đủ, nhất là tên dài, nhánh bỏ kiểm tra và danh sách một ứng viên. Nói rõ phép đo trực tiếp sử dụng token đã chọn từ lần chạy đầy đủ hay một chương trình độc lập. Xác định đường xử lý stop nếu bỏ hẳn canvas mới.

### So sánh chi phí có thể kiểm chứng

Theo A6, tám lượt SCOUT mất 4.1/4.0 giây trên B200, EGI mất 2.3/2.4 giây. Phụ lục E báo trả trực tiếp nhanh hơn 7.2/6.6 lần trên 12 câu phát triển. Hình A3 cho thấy 16 lượt EGI có thêm 0.47/0.29 đáp án so với tám lượt SCOUT. Chưa có thời gian đo cho 16 lượt EGI. Không suy ra thứ hạng ở cùng độ trễ bằng cách nhân đôi.

Giữ so sánh tám lượt như hiện tại. Nếu muốn tuyên bố hiệu quả thực dụng, đo cùng prompt, GPU, batch và chế độ cache, tính cả tạo danh sách, kiểm tra, dừng và sinh lại. Báo trung vị và độ phân tán. Phân biệt ngân sách đánh giá chuỗi, thời gian và số đáp án trả về. Với 16 ứng viên, SCOUT còn tối đa 46 token so với 64 của Det. A9 ghi nhận có thay đổi cả canvas khi mở rộng lấy mẫu.

> **Đối chứng dễ bị hỏi.** Prompt yêu cầu liệt kê ở G đạt 2.42/2.36 đáp án so với 1.90/2.26 của SCOUT trên hai seed, với độ chính xác thấp hơn 6.4/8.1 điểm. Đưa một câu vào §5.2 để giải thích lựa chọn giữa độ chính xác và độ phủ.

## 10. Độ dài, mô hình khác và giới hạn xã hội

**[L01–L04]** §5.3, §5.5, Limitations, Ethical Considerations · Bảng 2, A12, A14–A18

### Vấn đề 8 · Độc giả có thể nhầm “dùng được” với “đa dạng ý tưởng”

Trên Infinity-Chat, SCOUT có SVP cao nhất và ít câu bị bộ lọc loại nhất. So với EGI, phần khác biệt rõ nằm ở tỷ lệ cặp qua bộ lọc. Giữ phân tích thành phần của Hình 4. Việc nhân hai trung bình trong A12 sẽ không khôi phục được SVP vì tích được tính trong từng lô trước khi lấy trung bình.

| SCOUT trừ EGI | LLaDA | Dream |
|---|---|---|
| SVP | +0.022 [0.007, 0.038] | +0.024 [0.008, 0.041] |
| Tỷ lệ cặp qua bộ lọc | +9.2 điểm % | +7.6 điểm % |
| Khoảng cách giữa các câu qua lọc | −0.003 [−0.019, 0.011] | +0.010 [−0.010, 0.029] |

**Cách diễn giải.** Chỉ 6/50 và 1/50 prompt kích hoạt kiểm tra. Khi so riêng quy tắc mở đầu với lấy mẫu tuần tự thường trong G, tỷ lệ cặp dùng được lại giảm 3.14/3.39 điểm. Vì vậy kết quả toàn hệ thống trước EGI không xác lập cơ chế “kiểm tra cải thiện câu dài”. Ba giám khảo đầu dùng một mẫu mỗi prompt và seed 404. Giám khảo thứ tư xếp DAEDAL cao hơn theo trung bình, khoảng chênh lệch chứa 0. Ghi rõ thang đo, thời điểm chốt phân tích, prompt chấm và phiên bản mô hình.

### Mức độ khái quát theo mô hình

Bảng 2 hỗ trợ lợi thế sau ghép so với bộ lấy mẫu tham chiếu trên năm checkpoint khuếch tán **ở CoverageQA**. Không có năm lần kiểm tra cơ chế độc lập. LLaDA2.0-mini dùng một seed cho bảng chính và thêm khoảng 12% lượt đánh giá. Với Base và mini, các khoảng còn cho phép giảm accuracy quá ba điểm. Ở mô hình tự hồi quy, đổi baseline sang T = 1 khiến hiệu sau ghép là −0.32 trên Llama và −0.10 trên Qwen, khoảng của Qwen chứa 0.

### Đạo đức, an toàn và chất lượng đánh giá

Bộ lọc có thể loại lời từ chối phù hợp. Công bố mẫu từ chối, thử bỏ riêng điều kiện này nếu còn đầu ra, nêu quy trình xử lý prompt khi dùng giám khảo bên ngoài. Nếu muốn mở rộng sang hội tụ giữa các mô hình, có thể lấy hai lượt đúng từ hai mô hình khác nhau trên cùng câu và đo xác suất chúng gọi cùng một thực thể. Đặt cạnh tỷ lệ trùng trong từng mô hình để diễn giải. Phép thử này là tùy chọn.

Phần tác động xã hội đã thận trọng. Chưa thấy lý do cần phản biện đạo đức chuyên sâu từ bản thảo. Chưa đánh giá checklist và vật liệu nộp riêng.

## 11. Sửa tám trang chính như thế nào?

**[T01–T03, E01, L01, P01]** Gợi ý biên tập của người đọc cho nhóm tác giả

### Giữ tiêu đề, viết lại trọng tâm của abstract

Tiêu đề hiện tại xác định đúng đối tượng “answer collapse”. Trong §1, nối câu chuyện kim loại với hiện tượng người dùng chỉ tiếp cận một phần nhỏ tập ví dụ. Nêu sớm rằng các câu được hỏi độc lập, các bí danh được gộp và vị trí b chỉ được biết trong thí nghiệm chẩn đoán. Dưới đây là bản gợi ý tiếng Anh, chỉ dùng kết quả đã báo cáo.

> A model can answer correctly on every attempt while repeatedly naming the same example. We study how decoding contributes to this within-model concentration in masked diffusion language models. On LLaDA and Dream, broadening sampling at a single position recovers different correct answers. The most effective tested position shifts with the point where reference answers diverge, including across 201 matched pairs of QAMPARI questions supplied with supporting passages. Replaying a fixed schedule on CoverageQA shows that two choices matter. Drawing the opening from a later distribution reduces coverage even when it is visible immediately. Hiding an early opening also reduces coverage. SCOUT scores tentative answers to select an opening at position one. Across five diffusion checkpoints on CoverageQA, it covers more answers than confidence order at matched correct counts. Against entropy-guided initialization on the two instruction-tuned models, accuracy improves by 9.58 and 20.95 percentage points, while matched coverage differences remain uncertain. Fixed-position selection struggles on names with shared openings.

### Những nội dung nên đổi chỗ

| Vị trí | Đưa lên phần chính | Rút gọn hoặc chuyển xuống phụ lục |
|---|---|---|
| §1–2 | Hai dự đoán ở trang 2 và khác biệt với Fork-First, EGI | Bớt lặp ví dụ kim loại giữa §1 và §4. |
| §3.3–3.4 | Hai vế đổi vị trí cùng kết quả b+1. Đặt bốn ô replay cạnh nhau. | Chi tiết pilot 20 câu và danh sách model phụ đã có ở F. |
| §4–5.2 | Đối chứng Det, EGI, β = 0 và lợi thế riêng của từng phép so sánh | Giữ đạo hàm nếu nối trực tiếp với đánh đổi thực nghiệm. Có thể chuyển diễn giải dài sang A. |
| §5.3–6 | Kết quả âm về tên dài và độ chính xác của câu tạm. Một câu về trả trực tiếp. | Thu phần tự hồi quy và câu dài nếu cần chỗ. Các bảng chi tiết còn ở F, G. |

**Câu kết gợi ý.** “For short answers, the position where valid alternatives diverge predicts where broader sampling helps. Turning this diagnostic into a decoder for longer names requires both locating that position and reliably scoring what follows it.”

## 12. Bảng, hình và khả năng tái lập

**[P01–P06]** Các sửa đổi có thể kiểm tra trực tiếp trước khi đóng bản PDF

### Những chỗ dễ dẫn đến cách đọc sai

| Vị trí | Phát hiện và cách xử lý |
|---|---|
| Hình 1b, A13 | Các điểm so sánh tám lượt với tối đa 16 token. Dream Base có 94 danh sách đủ điều kiện, mini có 88. Ghi mẫu số và nhãn “enumeration probe” trong hình. |
| Hình 2b–c | Các mốc bước ở 2b không cách đều về số học. Đánh dấu trục rời rạc. Ở 2c, khoảng của từng tỷ lệ khác khoảng của hiệu. Dẫn tới A13 hoặc vẽ hiệu ghép. |
| Bảng 1, 2, A8 | Bảng 1 in đậm trung bình tốt nhất. Vòng tròn chỉ áp dụng cho một số cột. Thêm chênh lệch ghép với Det và EGI. +0.78 và +0.79 trên Dream dùng hai quy tắc ghép seed. |
| Bảng 3 và A9 | Ghi số seed cạnh từng hàng. Nêu ở hàng EGI rằng thay cả quy tắc. Ở A9 giữ cảnh báo về thay đổi tập ứng viên và chiều dài. |
| A7, A8 và C | Liệt kê đủ mười giả thuyết dùng cho Holm, kể cả hai so sánh ngoài bảng. Tách khoảng chưa hiệu chỉnh khỏi p đã chỉnh. Trên LLaDA, R@8 so với TLC, DAEDAL và TCT có p đã chỉnh 0.081. |

### Gói tối thiểu giúp một nhóm khác kiểm tra lại

**Dữ liệu.** Seed 42 chỉ áp dụng sau khi loại 30 ID pilot mỗi bộ. Cần danh sách ID cuối, nhãn chủ đề, 201 cặp và năm đoạn dẫn mỗi câu, cách chọn đối tác khi có nhiều ứng viên, bí danh chuẩn và các ngoại lệ. Nếu tái sử dụng câu hỏi, bootstrap theo cụm các cặp liên quan, không coi chúng độc lập. Ghi rõ 34 câu giao giữa hai phân tích QAMPARI.

**Giải mã.** Mô tả hai lượt greedy điền vị trí nào, cách phá hòa sau top-p, xử lý strict prefix, stop, danh sách rỗng, một ứng viên và nhánh bỏ kiểm tra. Ghi rõ vai trò của mask 16 vị trí, giới hạn 12 token và canvas 2N. Cho một ví dụ tái hiện được từ logits tới q và bước cam kết đầu.

**Thống kê.** Một bảng theo câu, seed và decoder chứa số lượt đúng, nhóm đáp án, trạng thái dừng và điều kiện replay là đủ cho phần lớn kiểm tra. Tách seed theo GPU, nêu quy tắc xử lý bản trùng, 15 lần chạy Dream lỗi và khác biệt SRD. Lưu lệnh dựng bảng, phiên bản mã và đầu ra kỳ vọng. Chỉ chia sẻ thông tin được phép phát hành.

> **Khi kiểm tra cuối.** Một đồng tác giả có thể dựng lại ít nhất một hàng A8 và một ô replay từ vật liệu ẩn danh. Bài có mô tả chi tiết nhưng tôi chưa kiểm tra sự tồn tại của các tệp bổ sung ngoài bản thảo.

## 13. Kế hoạch ưu tiên cho mức 4 trở lên

**Mốc tham chiếu.** Theo [ARR](https://aclrollingreview.org/reviewform), 4 là Conference, 4.5 là Borderline Award. 4 không bảo đảm quyết định nhận bài. Với tôi, lý do nâng điểm phải đến từ một phát hiện có sức khái quát kèm bằng chứng phân biệt được các cách giải thích cạnh tranh.

**Ranh giới chấm điểm của tôi.** Tôi sẽ cân nhắc 3.5 khi các hiệu ứng chính vẫn đứng vững trên mẫu so sánh chung và phần trình bày phân biệt đúng các đối chứng. Để bảo vệ mức 4, tôi muốn thấy một phép thử quyết định về vị trí hoặc thời điểm làm thay đổi cách ta hiểu cơ chế. Kết quả bác bỏ một cách giải thích hấp dẫn cũng có thể đạt mục tiêu này.

### Nếu chỉ đủ thời gian cho ba việc

**1 · Đo đúng hiện tượng [M02, G01].** Từ đầu ra đã có nếu còn lưu, báo xác suất hai lượt đúng trùng đáp án trên cùng tập đủ điều kiện. Thêm độ nhạy trên 47 câu ngoài chủ đề quốc gia. Nêu số mẫu còn lại và cả trường hợp khoảng rộng.

**2 · Bảo vệ cơ chế [B01–B03, R01].** Đặt đối chứng b+1 và độ thay đổi của phân phối tại mỗi vị trí cạnh kết quả chính. Tính tương tác replay theo từng câu. Nếu thiếu logits, ưu tiên làm rõ hai hiệu có điều kiện và phạm vi của phép thử. Nếu chỉ có ngân sách chạy mới một nhánh nghiên cứu, chọn phép thử vị trí có kiểm soát ở trang 5.

**3 · Sửa tuyên bố [T01, E01–E02, B05].** Đưa khác biệt Det/EGI và thất bại trên tên dài vào câu chuyện chính. Công bố điều kiện nào khiến trả trực tiếp đủ tốt. Thu hẹp kết luận khi dữ liệu không phân biệt được hai cơ chế. Một kết quả âm được kiểm soát tốt vẫn có thể tăng giá trị của bài.

### Ba câu tôi sẽ hỏi trong rebuttal

- Khi cả hai vị trí đều có nhiều lựa chọn, b còn dự đoán được nơi tăng độ phủ tốt hơn không? Kết quả có ổn định khi dùng năm tên trong đoạn dẫn để tính b?
- Bao nhiêu lợi thế còn lại sau ghép trên cùng tập đủ điều kiện và khi bỏ chủ đề quốc gia? Điều gì thay đổi khi dùng EGI thay Det?
- Phát lại cùng lịch cho thấy điều gì ngoài hai hiệu đơn? Chênh lệch giữa hai hiệu có còn rõ khi dùng cùng m và cùng câu?

### Lịch đề xuất nếu nộp mới ở chu kỳ tháng 1

Ngày 29–30/12 chốt phạm vi, lập bảng theo câu và phân việc. Ngày 31/12–01/01 hoàn tất phân tích khả thi. Ngày 02/01 khóa số và sửa hình. Ngày 03/01 đọc chéo, kiểm tra tệp ẩn danh và nộp sớm. [ACL 2027](https://2027.aclweb.org/calls/main/) ghi hạn ARR 04/01/2027 và đăng ký reviewer cho tất cả tác giả 06/01/2027, theo giờ AoE. Kiểm tra điều kiện người đóng góp phản biện đủ chuẩn, [giới hạn tám trang](https://aclrollingreview.org/cfp) và [checklist](https://aclrollingreview.org/responsibleNLPresearch/).

**Phạm vi.** Bản nháp nội bộ do AI soạn theo yêu cầu tác giả, dựa trên bản ẩn danh 25 trang từ overleaf_paper/main.tex ngày 29/12. Có ngữ cảnh trao đổi trước nên đây không phải lượt đọc độc lập mới. Chưa chạy lại mô hình hay kiểm toán toàn bộ trích dẫn. Quy trình tham khảo [Kassis và cộng sự (2026)](https://arxiv.org/abs/2609.00065). Nhóm tác giả kiểm chứng trước khi sử dụng.
