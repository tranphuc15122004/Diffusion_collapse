# ACL 2027 · Hướng phát triển SCOUT và câu chuyện nghiên cứu

## 01. Nên thay đổi đơn vị mà SCOUT lựa chọn

**Đề xuất cho nhóm tác giả · Lost at the Branch Point**

29/12/2026 · Đọc sau REVIEW_VI · Phân tích nội bộ có tiếp cận mã và kết quả gốc

> **Thử giữ hai cách tiếp nối dưới cùng một token đầu, rồi cho phần còn lại của câu thấy tiền tố đã phân nhánh.** Trước khi triển khai đầy đủ, hãy kiểm tra xem cách này có đưa thêm tên đúng vào danh sách ứng viên hay chỉ giúp hoàn tất tên dài tốt hơn.

### Vì sao đây là thí nghiệm đáng chạy nhất?

Giả sử câu hỏi chấp nhận ba tên bắt đầu bằng “New”. Nếu SCOUT chỉ hoàn thành “New” thành một tên tạm rồi dùng điểm tên đó để quyết định trọng số của “New”, một lỗi ở cuối tên có thể khiến cả ba lựa chọn ít được lấy mẫu. Ngay cả khi tên tạm đúng, cùng một token đầu vẫn chưa cho biết cần tiếp tục bằng tên nào. Ví dụ này minh họa giả thuyết, không trích dữ liệu.

| Dấu hiệu từ bài và log | Quyết định thiết kế |
|---|---|
| Trên QAMPARI có tiền tố chung, cách hoàn tất hai lượt chỉ đúng 10,5% / 23,3% ở các token đầu do Prefix lấy mẫu. Khi giải mã đủ, tỷ lệ là 42,8% / 57,4% (B.1). | Thử hoàn tất tuần tự sâu hơn. Đo chất lượng tên tạm trước khi chấm. |
| Nhiều tên đúng quan sát được có cùng token đầu. Tình huống này rất hiếm ở CoverageQA (trang 2). | Giữ thêm một cách tiếp nối. Bảo toàn đường xử lý câu ngắn. |
| Trong thí nghiệm phát lại, lợi ích của chọn sớm tăng khi các token còn lại thấy lựa chọn sớm (trang 3). | Cam kết tới điểm rẽ. Thử riêng tác động của việc cho thấy phần đã chọn. |
| Bộ kiểm tra tăng độ chính xác nhưng cũng có thể tập trung xác suất vào ít tên (trang 4). | Giữ β cố định ở vòng đầu. Đo riêng tổn thất do chấm và do sinh tiếp. |

### Dành ngân sách cho hai gốc có đủ không?

Tôi ghép lại các đáp án đúng của Prefix với đúng tám gốc đầu trong bảng v1 trên các lô có danh sách. Cho gốc đứng thứ nhất và thứ hai mỗi gốc thêm một chỗ làm mức thiếu giảm từ 0,273 xuống 0,061 trên LLaDA và từ 0,381 xuống 0,091 trên Dream. Mở thêm cả sáu gốc còn lại chỉ đưa mức thiếu xuống 0,061 / 0,088. Xem chi tiết phép đo ở trang 2.

### Giới hạn của đề xuất

Bản phản biện đã được chốt trước khi đọc log. Phần sau là tư vấn cho tác giả, gồm tính lại trên CPU và thiết kế chưa chạy mô hình. Mọi cặp số theo thứ tự LLaDA rồi Dream. Ưu tiên quyết định bằng dữ liệu mới ở trang 6. Chưa có cơ sở nâng điểm cho phiên bản thuật toán đề xuất.

## 02. Một token đầu đại diện được bao nhiêu tên?

**Đoạn cần sửa · §3.3, §5.4, phụ lục B.1–B.2 · B03, B05–B07**

Với tám đầu ra của cùng câu và seed, nối mỗi nhóm đáp án đúng với các token đầu đã thực sự sinh ra nó. Cho mỗi token đầu h chỗ. Tìm phép ghép giữ được nhiều nhóm khác nhau nhất. Gọi L(h) là số nhóm đúng khác nhau quan sát được trừ số ghép tối đa. Một đáp án có nhiều bí danh chỉ cần ghép một lần.

| Mẫu dùng để ghép | LLaDA | Dream |
|---|---|---|
| Prefix · CoverageQA · L(1) | 0,004 [0,000, 0,011] | 0,008 [0,002, 0,017] |
| Prefix · câu đối tác b = 1 · L(1) | 0,040 [0,020, 0,060] | 0,097 [0,057, 0,142] |
| Prefix · tiền tố chung · L(1) | **0,266 [0,201, 0,336]** | **0,396 [0,316, 0,480]** |
| Prefix · tiền tố chung · L(2) | 0,055 [0,027, 0,085] | 0,095 [0,060, 0,134] |
| Mở rộng tại b đã biết · L(1) | 0,617 [0,507, 0,731] | 0,905 [0,784, 1,032] |
| Cũng tập trên, dùng cả tiền tố đến b làm khóa · L(1) | 0,020 [0,002, 0,042] | 0,030 [0,012, 0,050] |

Với Prefix ở nhóm tiền tố chung, tổng số nhóm đúng trung bình là 1,007 / 1,341. Hai chỗ giảm khoảng 79% / 76% phần thiếu của danh sách đại diện. Khi được mở rộng ngay tại b, càng nhiều đáp án dùng chung token đầu. Hàng cuối còn chịu hiệu ứng cơ học do khóa dài hơn. Thử đối chứng dùng cùng số token lấy từ vị trí khác.

> **Cách đọc đúng.** L(h) đo giới hạn nén các đáp án đã quan sát vào danh sách hữu hạn. SCOUT sinh tiếp ngẫu nhiên nên vẫn có thể thu lại nhiều tên từ một token. L(h) không chặn trên hiệu quả của SCOUT và không dự báo v2 sẽ tăng 0,266 hay 0,396 đáp án.

**Phép ghép theo bảng thật ở trang 1.** Giữ 392 lô thuộc 198 câu / 378 lô thuộc 193 câu có danh sách v1. So với một chỗ trên mỗi gốc trong top 8, hai gốc đầu có thêm một chỗ làm mức thiếu giảm 0,212 [0,164, 0,263] / 0,290 [0,236, 0,347]. Trên câu đối tác, mức giảm khoảng 0,033 / 0,070. Phép tính giả định có thể lấy tên đúng đã thấy ở Prefix. Thuật toán còn phải tìm được các tên đó.

**Một lỗi có thể tránh.** Trong 402 lô tên chung, v1 bỏ chấm vì xếp 133 / 54 lô vào loại câu mở. Nếu chỉ thêm chỗ cho các lô được chấm, mức thiếu ở trang 1 còn 0,116 / 0,119. Thử lại bước phân loại sau khi đã hoàn tất tên sâu hơn.

### Tại sao chưa ưu tiên một bộ dự đoán b duy nhất?

Trên 201 câu có b từ 2 đến 6, biến thể di chuyển theo ngưỡng 0,95 chọn trúng b ở 5,2% / 8,7% lượt câu–seed. Lấy vị trí khác nhau phổ biến nhất giữa tám bản sinh Prefix từ seed kia chỉ đạt 24,1% / 27,1%, dù đã tốn thêm cả một lô. Thứ tự đoạn dẫn khác giữa seed. Đây là chẩn đoán. Một tiền tố hữu ích vẫn có thể khác b tính từ toàn bộ đáp án.

## 03. Vị trí và thời điểm có thể kiểm tra riêng

**Gợi ý bổ sung · §3.3–3.4, Hình 2 và phụ lục C · B01–B04, R01–R03**

### Khi cả hai vị trí đều cho phép đổi token

Tôi tính lại mức đảo chiều giữa hai vế của 201 cặp QAMPARI. Hiệu đã cân bằng số lượt đúng là +0,338 [0,239, 0,442] / +0,530 [0,424, 0,639] đáp án mỗi cặp, khớp §3.3. Khi phân tích riêng mỗi câu có tiền tố chung, chỉ giữ lô mà cả tám lượt của cả hai vị trí đều có ít nhất hai token không dừng trong danh sách mở rộng.

| Lợi thế của b ở lô đủ điều kiện | LLaDA | Dream |
|---|---|---|
| So với token 1 | +0,292 [0,190, 0,399] | +0,385 [0,272, 0,502] |
| Số câu / số lô còn lại | 94 / 150 | 96 / 154 |
| So với b+1 | +0,294 [0,046, 0,570] | +0,277 [−0,126, 0,703] |
| Số câu / số lô còn lại | 21 / 30 | 15 / 19 |

Kết quả đầu làm yếu cách giải thích “token 1 không bao giờ đổi được”. Tiêu chí lọc vẫn phụ thuộc đường sinh. Nó chưa khớp mức dịch chuyển xác suất hay entropy. Cặp b+1 còn quá ít câu. Thử tiếp với cùng tiền tố trước can thiệp và ghi toàn bộ xác suất tại từng vị trí.

### Hiệu của chọn sớm phụ thuộc việc nhìn thấy lựa chọn

Phát lại lịch đã ghi trên 95 câu CoverageQA. Trong từng lô, lấy m nhỏ nhất của cả bốn điều kiện và tính U(m), kỳ vọng số đáp án khác nhau khi rút m lượt đúng không hoàn lại. Tương tác I bằng (chọn sớm − chọn muộn khi hiện) trừ (chọn sớm − chọn muộn khi ẩn).

- **U(m).** Khi hiện, hiệu là +0,176 / +0,107. Khi ẩn, còn +0,081 / +0,015. I là **+0,095 [0,034, 0,163] / +0,093 [0,034, 0,157]**. Chỉ 108 / 97 trong 190 lô có m ≥ 2. Các lô khác đóng góp 0.
- **Số đáp án thô.** I là +0,253 / +0,311. Với độ chính xác, I là +0,46 [−5,07, 6,25] / +6,78 [2,30, 11,18] điểm phần trăm.

Đây là tương tác trên lịch cố định, với m phụ thuộc kết quả. Thử lại trên nhánh sau token 1 trước khi khái quát. Không dùng các số này thay cho hiệu ghép từng cặp ở §3.4.

## 04. Chấm tốt hơn có thể làm đáp án lặp hơn

**Gợi ý bổ sung · §3.5, §5.2, Bảng 1, A8–A10 · M02, G01, E01–E04**

### Đo trực tiếp xác suất hai lượt đúng trùng nhau

Trong một lô, C = 2 − U(2). Giữ cùng câu và seed có ít nhất hai lượt đúng ở mọi phương pháp trong phép so sánh. Trung bình các seed đủ điều kiện trong câu, sau đó cho mỗi câu cùng trọng số. Chênh lệch tính bằng điểm phần trăm. Càng âm càng ít trùng.

| SCOUT trừ đối chứng | LLaDA | Dream |
|---|---|---|
| Det · giao ba phương pháp | −31,92 [−39,65, −24,10] | −33,50 [−40,10, −27,08] |
| EGI · cùng giao | −0,90 [−8,09, 6,51] | −2,32 [−7,77, 3,54] |
| Số câu / lô · giao ba | 60 / 270 | 59 / 255 |
| β = 0 · giao thêm β = 0 | +23,31 [17,82, 29,24] | +15,57 [9,07, 22,09] |
| Số câu / lô · giao bốn | 59 / 258 | 59 / 241 |

Trên **toàn bộ 95 câu**, v1 tăng độ chính xác 14,82 / 18,29 điểm so với β = 0. Mẫu số ở bảng khác mẫu số này. Mã giữ nguyên bảng và đặt β bằng 0. Chi phí ghi trong log khớp ở cả 950 cặp. Kết quả ủng hộ giảm trùng so với Det. Lợi ích rõ nhất so với EGI vẫn là độ chính xác.

**Bỏ 48 câu quốc gia.** Trên 47 câu còn lại, ghép chéo 25 cặp seed mỗi câu cho ΔU của SCOUT so với Det là +0,174 [0,062, 0,309] / +0,262 [0,117, 0,439]. So với EGI, −0,120 [−0,259, xấp xỉ 0] / +0,021 [−0,067, 0,105]. Tránh kết luận ở sát 0. Độ chính xác so với EGI tăng 17,61 / 26,86 điểm.

### Tôi đã thử phân bổ lại xác suất trên CPU

Với 950 danh sách đóng, giả sử mỗi lựa chọn trả đúng chuỗi tạm. Giảm β từ 2,5 xuống 1 làm số đáp án kỳ vọng tăng 0,423 / 0,399 và độ chính xác giảm 3,83 / 6,24 điểm. Tối ưu độ phủ với ràng buộc giữ điểm kiểm tra chỉ tăng 0,043 / 0,149 và vẫn mất 1,07 / 0,39 điểm. Giữ hướng này làm đối chứng. Cả hai mô phỏng đều bỏ qua dừng ngay và sinh lại.

## 05. Một phiên bản đủ cụ thể để lập trình

**SCOUT với hai cách tiếp nối · Đề xuất thử trên tập phát triển · §4 và Thuật toán A1**

### Xây danh sách trước khi sinh tám lượt

- **Dò như v1.** Giữ phân phối token đầu và nucleus 0,95. Hoàn tất hai lượt cho tối đa tám gốc tốt nhất trên 16 ô. Không có gốc thì dùng bộ giải mã nền. Nếu các gốc trong top 2 đều dừng ở ô 2, tái dùng kết quả và đi hết v1. Nếu chỉ có một gốc nhưng còn tiếp, cho phép mở sâu. Thử lại cả những lô bị v1 coi là câu mở.
- **Đi sâu trên tối đa hai gốc có xác suất gốc lớn nhất.** Dự đoán tuần tự ô 2 đến 6 bằng cách chọn token có xác suất lớn nhất ở mỗi bước, dừng khi gặp stop. Ở mỗi ô j, lưu xác suất thô a và c của hai token tốt nhất trong nucleus ở T = 1. Chỉ xét vị trí có hai lựa chọn đầu đều không dừng. Điền phần đuôi còn lại trong một lượt. Dùng tên mới thay tên tạm cũ. Chỉ đưa tối đa 12 token vào phép chấm.
- **Giữ thêm một nhánh mỗi gốc.** Chọn j tối đa hóa 2ac nhân bình phương tích các xác suất token đã đi từ ô 2 tới trước j. Đây là xác suất của hai đường độc lập cùng tới đó rồi chọn hai token này theo hai thứ tự, trong mô hình xác suất tuần tự thô. Nó thiên về vị trí sớm. Phá hòa bằng j nhỏ nhất. Tạo nhánh thứ hai bằng cách thay token tại j bằng lựa chọn thứ hai rồi hoàn tất như trên. Thiếu vị trí hợp lệ thì giữ một tên.
- **Chấm tên tạm.** Nếu dưới một nửa tên chính kết thúc trong 12 ô sau khi đi sâu, quay về phân phối câu mở của v1, không chấm. Tính cả chi phí đã dò. Nếu đủ điều kiện, giữ ba phép chấm của v1. Với mỗi gốc có hai nhánh, chia khối lượng của gốc theo căn bậc bốn của a và c, chuẩn hóa trong gốc. Với một nhánh, hệ số bằng 1. Nhân hệ số với căn bậc bốn của xác suất gốc và exp(2,5s), rồi chuẩn hóa toàn bảng. Gộp tên trùng trong gốc khi chấm, cộng khối lượng và lấy mẫu đường tương ứng theo tỷ lệ. Không dùng đáp án chuẩn để gộp.
- **Sinh tiếp.** Lấy mẫu độc lập cho tám lượt. Giữ stop ngay của bộ nền. Nếu không dừng, cố định tiền tố tới j cho cả hai nhánh, hoặc chỉ token đầu khi không có nhánh. Cho các ô khác thấy tiền tố từ lượt tính tiếp theo. Sinh mới phần còn lại. Không sao chép phần đuôi tạm.

> **Chi phí tối đa cho đường mở sâu.** 1 + 16 + 2 × 6 + 2 × 5 + 2 × 10 + 2 = 61 lượt đánh giá chuỗi. Đường v1 tối đa 67 nếu dùng lại hai lượt đầu. Với B = 256, giữ 23 bước và 46 ô cho đối chứng cố định chiều dài. Đếm riêng độ trễ và tổng token.

## 06. Chạy theo thứ tự nào để quyết định sớm?

**Ma trận tối thiểu · Mọi biến thể dùng cùng prompt, đoạn dẫn, seed và quy tắc dừng**

### Vòng 1 · Kiểm tra danh sách trước khi chạy giải mã đủ

Dùng một tập phát triển riêng. Tách theo câu và cặp, kiểm tra trùng ID, alias và mẫu câu với tập xác nhận. Ghi tên tạm, xác suất, vị trí mở, số ứng viên, stop, chi phí, độ đúng và số nhóm đúng khác nhau có trong bảng. Đáp án chuẩn chỉ vào bước chấm ngoại tuyến. Báo cả các câu thuật toán không mở thêm nhánh.

| Biến thể cùng tám gốc | Câu hỏi quyết định |
|---|---|
| A · hai lượt như v1 | So với v1 đầy đủ, mất gì khi giảm từ tối đa 16 xuống 8 gốc? |
| B · đi sâu, một tên mỗi gốc | B − A có tăng tỷ lệ tên tạm đúng trên cùng gốc? Nếu có, lỗi hoàn tất là thật. |
| C · đi sâu, hai tên, chỉ cam kết token 1 | C − B có thêm nhóm đúng và phân phối tốt hơn khi gộp khối lượng về gốc? |
| D · cùng bảng C, cam kết tới j | D − C đo lợi ích cho mô hình biết phần tiếp nối. Giữ cùng lượt rút lá. |
| E · như D, đổi quy tắc chọn j | So với vị trí hợp lệ đầu tiên, entropy lớn nhất và ngẫu nhiên. Ghép số nhánh. |

Nếu C không thêm nhóm đúng so với B, kiểm tra tỷ lệ bỏ qua, xác suất gốc đúng lọt top 2, vị trí đủ điều kiện, tên bị cắt và lỗi chấm. Nếu hầu hết gốc đúng nằm ngoài top 2, thử cấp ngân sách theo độ bất định trên tập phát triển. Tránh tiếp tục chỉnh β khi bảng thiếu tên.

### Vòng 2 · Đo kết quả cuối và chi phí

So sánh thêm việc thử lại và bỏ qua lô câu mở, giữ cố định quy tắc trong B, C, D. Chạy Prefix, Det, EGI, v1, B, C, D và đối chứng E tốt nhất đã chọn ở vòng phát triển. So thêm D với β = 0 trên đúng bảng và trả trực tiếp tên tạm. Dùng hai mô hình, cả hai vế cặp QAMPARI và câu ngắn. Thử b biết trước trên cùng quy trình để chẩn đoán. Không dùng nó để chọn chế độ khi triển khai.

> **Điều kiện để giữ D.** D phải đem lợi ích vượt hoàn tất sâu và vượt đối chứng đơn giản ở cùng chi phí. So với Prefix là phép thử khó vì v1 đang kém khoảng 23 điểm chính xác trên tên chung. Thắng riêng v1 chưa đủ.

## 07. Câu chuyện cho tám trang chính

**Đích biên tập · Dùng kết quả kiểm chứng để chọn giữa ba cách kết luận**

### Phần mở đầu đề xuất bằng tiếng Anh

> Eight correct answers to a question can still tell a reader only one fact. We ask where a decoder loses the other valid answers. A first token may distinguish the answers to one question yet be shared by nearly all answers to another. This leads to two testable predictions. The useful position for exploration should move with the answer set, and the value of choosing early should depend on whether the rest of the answer can use that choice.

**§1–2.** Dẫn bằng một cặp câu thật, có đủ tám đầu ra và đánh dấu nhóm đúng. Nêu rõ thước đo phản ánh sự tập trung trong một mô hình, dưới cùng prompt. Dành một đoạn phân biệt dự đoán về vị trí với quy tắc chọn token bất định và EGI. Giữ tiêu đề hiện tại nếu kết luận còn giới hạn ở answer collapse.

**§3.** Hình 1 đặt cạnh nhau cặp phân nhánh sớm và muộn. Hình 2 trình bày đảo chiều vị trí, đối chứng khớp khả năng thay đổi, rồi bốn ô phát lại và tương tác. Tách b theo mọi tên tham chiếu với b theo năm tên trong đoạn dẫn. Gắn nhãn mọi phân tích bổ sung sau khi xem kết quả.

**§4–5.** Đưa thất bại của v1 ở B.1 lên trước thuật toán mới. Hình 3 cho thấy một gốc có hai tên tạm, khối lượng trước và sau chấm, phần được cố định. Bảng 1 đặt Acc, #Ans, ΔU và số lô có thông tin cạnh nhau. Bảng 2 so sánh B, C, D, E với Prefix và EGI. Bảng 3 dành cho chi phí, trả trực tiếp và ngoại lệ.

### Kết luận tùy bằng chứng

- **D vượt B, C và E, giữ được độ chính xác.** Nhấn mạnh lợi ích của việc giữ và cho thấy những cách tiếp nối khác nhau. Chỉ khẳng định hiệu quả trên miền đã xác nhận.
- **B giải thích phần lớn mức tăng.** Lấy chất lượng hoàn tất tên làm phát hiện phương pháp. Không gán công cho quy tắc dò điểm phân nhánh.
- **Chỉ can thiệp có tham chiếu thành công.** Giữ nghiên cứu cơ chế làm đóng góp chính. Trình bày SCOUT là phép thử giúp câu ngắn, định vị không dùng nhãn còn mở. Không gộp hai nhóm câu để che một thất bại.

**Câu cần bỏ khỏi §5.4.** “The obstacle is locating the branch from imperfect completions”. Dữ liệu hiện tại còn cho phép ít nhất hai nguyên nhân khác là hoàn tất tên sai và chấm một đại diện cho nhiều cách tiếp nối.

## 08. Chốt phép thử trước khi mở tập xác nhận

**Đề xuất của người đọc · Đây là tiêu chí ra quyết định nội bộ, nhóm có thể sửa trước khi chạy**

### Tiêu chí để quyết định có thay v1

**Mục tiêu chính.** Trên câu có tiền tố chung, so D với Prefix ở K = 8, B = 256. Yêu cầu cận dưới của ΔU dương và cận dưới của ΔAcc trên −3 điểm phần trăm, ở cả hai mô hình. Mức −3 kế thừa độ dung sai của B.2. Tôi đề xuất đổi đối thủ và áp dụng tiêu chí cho cận dưới. Báo cả chênh lệch so với v1 và EGI. Nếu không đủ độ chính xác thống kê, ghi “chưa kết luận”.

**Cơ chế.** Khóa trước D − C và D − E. Khớp ngân sách, số lá và độ dài cam kết khi có thể. Tách chênh lệch do tạo ứng viên khỏi chênh lệch do chấm. Với B và C, thử cả cách chấm trên danh sách hợp rồi bỏ nhánh phụ ở B, vì thêm tên cũng đổi ngữ cảnh của prompt chấm danh sách. So hiệu D − C trên câu có tiền tố chung với cùng hiệu trên câu đối tác, bootstrap theo cặp. Để gọi đây là tác động của khả năng nhìn thấy, cần thêm phát lại cùng nhánh, cùng lịch và số ngẫu nhiên, ẩn hoặc hiện phần sau token 1. D − C riêng lẻ còn thay đổi ràng buộc sinh.

**Bảo vệ câu ngắn.** Báo đủ định tuyến nhầm và kết quả khi buộc mở sâu. Dùng lại các ngưỡng B.2 cho v1 nếu nhóm muốn giữ phạm vi cũ. Dữ liệu đã xem là kiểm tra hồi quy. Xác nhận bằng câu và cặp chưa dùng để chọn thiết kế, tính cỡ mẫu từ độ lệch chuẩn hiệu theo câu trên tập phát triển. Thêm seed không thay thế câu độc lập.

**Đo lường.** Khóa m chung cho các đối chứng cơ chế và m ghép đôi cho từng so sánh chính. Lưu cả số lượt đúng, #Ans, tỷ lệ lô có m ≥ 2, C trên giao, độ trễ và tổng token. Cố định họ kiểm định, điều chỉnh Holm khi báo nhiều kết luận riêng. Công bố cả trường hợp không đạt. Kiểm tra độ nhạy theo template nếu nhiều câu dùng chung khuôn.

**B06 đã tính lại.** Chênh lệch lợi thế của v1 so với Prefix giữa câu đối tác và câu chung tiền tố là +0,460 / +0,455 ở #Ans. Với m ghép từng cặp, còn +0,067 [0,006, 0,130] / +0,084 [0,006, 0,163]. Hai cách đo có mẫu số khác nhau. Không quy phần chênh này hoàn toàn cho độ chính xác.

### Kiểm tra lập trình

Trong lfcode/openfirst.py, Table.finish sinh tên và Table.judge chấm tên. OpenFirst.tokens chỉ thay ô đầu. Với D cần đánh dấu từng ô cố định và trừ chúng khỏi số ô còn ghi, giữ tổng số ô, tránh ghi đè hay lộ đuôi tạm. Kiểm tra dịch logits Dream, prompt có đoạn dẫn, độ dài khác nhau, đúng stop, cùng seed và giới hạn chi phí. Chạy lại A trước để xác nhận thay đổi mã không làm sai nền.

## 09. Nguồn kết quả và cách kiểm tra lại

**Tài liệu cùng thư mục · Chạy bằng python3 -B rồi đường dẫn tệp từ gốc dự án**

### Ba tệp mã có phạm vi khác nhau

**audit_saved_runs.py → posthoc.csv.** Đọc hai kho kết quả trong experiments/reach_dev/pool và nhãn chủ đề từ data/frozen/coverageqa.jsonl. Nguồn một là ket_qua_1card.tar.gz trong scout_run, ngày 29/12. E gồm 201 cặp, 402 câu riêng biệt, năm đoạn dẫn mỗi câu và hai seed 1201, 1301. T gồm 95 câu và bốn điều kiện phát lại với hai seed này. Nguồn hai là cells_slim.jsonl.gz trong lfcode/night/b200/gop, 95 câu với năm seed 404, 505, 606, 707, 808. Dùng nhãn nhóm đã chấm trong log. Mã in SHA-256 của ba tệp đầu vào.

| Khóa trong CSV | Cách dùng |
|---|---|
| E.late / E.early | Câu có tiền tố chung / câu đối tác. lead là Prefix. hot_j mở ở b của vế tiền tố chung trên cả hai vế. scout là bản di chuyển. Khi đã di chuyển, đọc fixed để lấy v1. |
| T.matched4 | Tính m chung trong bốn ô. Dùng lại số ngẫu nhiên giữa các ô. Lượt tạo lịch có luồng ngẫu nhiên riêng. |
| COV.all / COV.other_than_country | openfirst là v1. Đối chiếu độ trùng theo cùng seed. Đối chiếu U theo 25 cặp seed. |

**allocation_probe.py → allocation_probe.csv.** Dùng NumPy và SciPy. Tái tạo trọng số v1 từ bảng làm tròn, gộp chuỗi theo chữ thường, khoảng trắng và dấu chấm cuối. Với mỗi nhóm g, r là trung bình sigmoid(s) theo trọng số v1. Tối đa tổng r nhân xác suất nhóm xuất hiện trong tám lượt độc lập, với điểm r trung bình không giảm. Chỉ dùng đáp án khi tính kết quả. Có 380 bảng lưu khác nhau trong 950 lượt. r chưa được hiệu chuẩn.

**branch_core.py.** Bản tham chiếu cho đường mở sâu, kiểm tra bằng dữ liệu giả lập. Cần bộ nối mô hình và lịch sinh. Chưa có kết quả của D trên dữ liệu thật.

> **Giới hạn thống kê.** Các khoảng 95% mới dùng phân vị của 20.000 lần bootstrap, seed 20271229, trung bình trong câu hoặc cặp trước khi lấy mẫu lại. Chưa điều chỉnh đa kiểm định. Đây là phân tích thăm dò sau khi xem dữ liệu.
