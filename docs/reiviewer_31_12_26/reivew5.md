## Chấm ARR: 3.5/5 — Borderline Conference

Với bản “Too Late to Branch: Why Diffusion Language Models Lose Alternative Answers” hiện tại, mình ủng hộ công bố, nhưng chưa nghiêng hẳn về main conference. Điểm mạnh nhất là thiết kế thí nghiệm chẩn đoán cơ chế mất đa dạng đáp án; phần chưa thuyết phục tương ứng là lợi ích riêng và sự cần thiết của toàn bộ thiết kế TWIG.

Mình đánh giá dựa trên bản thảo và phụ lục, chưa chạy lại thí nghiệm hay xác minh độc lập toàn bộ tài liệu tham khảo. Theo thang ARR hiện hành, 3 = Findings, 3.5 = Borderline Conference, 4 = Conference. [ACL Rolling Review](https://aclrollingreview.org/reviewform)

| Hạng mục | Điểm mình chấm | Nhận định |
|---|---:|---|
| Soundness | 4/5 | Các kết luận chính được hỗ trợ khá tốt; tác giả phân biệt rõ kết quả chắc chắn và chưa chắc chắn. |
| Excitement | 3.5/5 | Thí nghiệm di chuyển điểm phân nhánh và tách thời điểm chọn khỏi thời điểm hiển thị đáng chú ý. |
| Overall assessment | 3.5/5 | Có đóng góp khoa học rõ, nhưng đóng góp thuật toán và phạm vi khái quát còn hạn chế. |
| Reviewer confidence | 3/5 | Đã đối chiếu phương pháp và phụ lục; độ mới so với toàn bộ các nghiên cứu gần nhất chưa được kiểm chứng độc lập. |
| Reproducibility | 4/5, xét theo mô tả | Có thuật toán, checkpoint revisions, prompt, seeds và cấu hình chi tiết; chưa kiểm tra khả năng tái lập bằng mã nguồn. |

## 1. Tóm tắt đóng góp

Bài nghiên cứu hiện tượng một mô hình trả lời đúng nhiều lần nhưng chỉ lặp lại vài đáp án hợp lệ. Tác giả phân biệt xác suất trả lời đúng với mức độ tập trung trong phân phối các đáp án đúng, rồi can thiệp vào vị trí phân nhánh và lịch giải mã. Từ đó, TWIG xây dựng cây các tiền tố khi phần phía sau còn bị che, kiểm tra những câu trả lời đã hoàn thành và lấy mẫu độc lập từ các nhánh. Đây là một bài kết hợp phân tích cơ chế với thiết kế bộ giải mã.  

Theo mình, bài nên được định vị chủ yếu là một công trình phân tích, với TWIG là ứng dụng của các phát hiện, hơn là một bài đề xuất decoder vượt trội toàn diện.

## 2. Điểm mạnh

### S1. Thí nghiệm “di chuyển điểm phân nhánh” là đóng góp nổi bật nhất

Tác giả không dừng ở quan sát rằng token đầu tiên quan trọng. Bài thay đổi cách diễn đạt nhưng giữ nguyên câu hỏi và tập đáp án, rồi kiểm tra liệu vị trí có lợi nhất để khám phá có di chuyển theo nơi các đáp án bắt đầu khác nhau hay không. Thí nghiệm trên các cặp QAMPARI có phần mở đầu chung bổ sung một đối chứng tự nhiên hơn; các đoạn văn cung cấp đáp án giúp giảm ảnh hưởng của việc mô hình không nhớ được kiến thức. 

Mình đánh giá cao thiết kế này vì nó kiểm tra một dự đoán phân biệt được các cách giải thích: lợi ích gắn với điểm ra quyết định, không đơn thuần với chỉ số vị trí đầu tiên. Đây là lý do mạnh để công bố bài, ngay cả khi bỏ phần TWIG.

### S2. Tách “chọn muộn” và “không cho phần còn lại thấy lựa chọn” khá thuyết phục

Thí nghiệm replay dùng cùng lịch giải mã và chia sẻ số ngẫu nhiên, nhưng thay đổi riêng phân phối dùng để chọn phần mở đầu và thời điểm lựa chọn đó được hiển thị. Việc chọn muộn vẫn làm giảm matched coverage ngay cả khi các vị trí còn lại được thấy lựa chọn; việc che lựa chọn đã chọn sớm cũng làm giảm coverage và gây tổn thất accuracy lớn hơn. 

Điểm đáng chú ý là bài còn ghi nhận trường hợp accuracy tăng nhưng matched coverage giảm. Nhờ đó, lập luận không bị rút gọn thành “decoder tệ hơn nên sinh ít đáp án đúng hơn”. Tác giả cũng giới hạn kết luận vào các lịch và sampler được thử, thay vì khẳng định một tính chất tất yếu của mọi mô hình diffusion. 

### S3. Cách đo và báo cáo kết quả có tính tự kiểm chứng tốt

Bài dùng matched coverage để so sánh tại cùng số lượng mẫu đúng, thực hiện bootstrap theo câu hỏi sau khi trung bình hóa seeds, và kiểm tra nhiều so sánh bằng hiệu chỉnh Holm. Tác giả không che các kết quả bất lợi: chênh lệch với TLC trên LLaDA chưa chắc chắn, EGI ít lặp hơn trong một số phép so sánh, và checker không cải thiện coverage trong mọi điều kiện.  

Phụ lục cũng có chi phí thời gian, số sequence evaluations, đối chứng whole-text matching, thay đổi nhiệt độ và số bước. Vì vậy, nhận xét “bài thiếu kiểm tra compute hoặc chỉ so với baseline yếu” sẽ quá đơn giản và không công bằng.  

## 3. Những điểm khiến mình chưa chấm 4

### W1. Chưa tách đủ rõ lợi ích của cây khỏi lợi ích của nhiệt độ và giải mã theo tiền tố

Đây là đối chứng mình muốn thấy nhất.

Prefix đơn giản đã giải thích 52% và 59% mức tăng coverage của TWIG trên CoverageQA, và 46% và 58% trên QAMPARI. Tuy nhiên, Prefix dùng \(T=0.6\), trong khi cây dùng \(T=1\). Chính bản thảo thừa nhận chưa có serial decoder ở nhiệt độ tương ứng để quy kết phần chênh lệch còn lại. 

Bảng A13 đã có “Sampled answers, no tree”, nên mình không cho rằng bài hoàn toàn thiếu đối chứng cho tìm kiếm cây. Nhưng đối chứng đó chưa thay thế được một so sánh trực tiếp, dễ diễn giải giữa Prefix và TWIG ở cùng nhiệt độ, cùng chính sách continuation, và có hoặc không cùng checker. 

Ảnh hưởng đến đánh giá: Đây chủ yếu là giới hạn trong việc xác định đóng góp riêng của thuật toán, không phải lý do phủ nhận các thí nghiệm chẩn đoán. Tuy nhiên, nó khiến mình chưa tin rằng độ phức tạp thêm của TWIG đã được chứng minh là cần thiết.

### W2. Kết quả của \(q_F\) làm yếu lập luận về sự cần thiết của checker

Bảng A21, trang 24, rất quan trọng. Trên QAMPARI, chỉ lấy mẫu theo likelihood trong các câu trả lời đã hoàn thành — \(q_F\) — cho kỳ vọng số đáp án đúng khác nhau là 0.257 trên LLaDA và 0.327 trên Dream, trong khi TWIG đo được 0.238 và 0.332. So sánh việc có và không reweight bằng checker trên cùng tập lá cũng không cho thấy lợi ích accuracy rõ ràng trên bộ này. 

Trên CoverageQA, checker có tác dụng khác: tăng accuracy kỳ vọng 4.62 và 5.91 điểm phần trăm, nhưng giảm khoảng 0.10 đáp án đúng khác nhau trên mỗi mô hình. Đây là một đánh đổi accuracy–coverage, không phải cải thiện đồng thời cả hai. 

Hai lưu ý để diễn giải công bằng: \(q_F\) ở đây là kỳ vọng tính từ cây, còn dòng TWIG là kết quả lấy mẫu thực tế; đồng thời, tác giả đã thảo luận trung thực về việc lợi ích trên QAMPARI chủ yếu đến từ ưu tiên câu trả lời hoàn thành. Vì vậy, đây không phải phát hiện “bóc lỗi” tác giả. 

Nhưng câu hỏi về thiết kế vẫn còn: tại sao chọn toàn bộ TWIG làm phương pháp mặc định, thay vì một biến thể đơn giản dùng \(q_F\), rồi coi checker là thành phần tùy chọn để tăng accuracy? Mình muốn thấy biến thể đó được đặt nổi bật hơn trong bảng chính, kèm chi phí thực tế.

### W3. TWIG không cho thấy ưu thế giảm collapse nhất quán so với EGI

Bảng 4 phân biệt rất rõ hai việc thường bị đánh đồng:

| TWIG so với EGI, trung bình hai mô hình | QAMPARI | CoverageQA |
|---|---:|---:|
| Chênh lệch accuracy | +5.37 điểm % | +16.55 điểm % |
| Chênh lệch matched #Ans | +0.002, khoảng tin cậy chứa 0 | −0.149, khoảng tin cậy hoàn toàn âm |

Nghĩa là TWIG đúng hơn đáng kể, nhưng không có bằng chứng giảm lặp hơn EGI trên QAMPARI, và lặp nhiều hơn EGI ở matched counts trên CoverageQA. 

Đây không phải thất bại của phương pháp: một decoder chính xác hơn ở coverage tương tự vẫn có giá trị. Nhưng đóng góp thực dụng nên được diễn đạt là cải thiện sự cân bằng giữa độ đúng và độ phủ, không phải một giải pháp giảm collapse vượt trội trên mọi đối chứng.

Tác giả đã làm khá tốt việc phân biệt này trong phần kết quả. Điều còn thiếu, theo mình, là để sự phân biệt đó dẫn dắt mạnh hơn cách giới thiệu phương pháp và lựa chọn kết quả nổi bật.

### W4. Phạm vi bằng chứng mạnh còn tương đối hẹp

Trên CoverageQA, khoảng 98% cặp đáp án phân nhánh ngay ở token đầu tiên. Các thí nghiệm phân nhánh muộn giúp khắc phục hạn chế đó, nhưng kết quả xác định vị trí khi không cung cấp passages vẫn thiếu sức mạnh thống kê: chỉ 7 và 20 trong 166 cặp batch có ít nhất hai mẫu đúng ở cả hai phía.  

CoverageQA cũng có sự tập trung đáng kể vào các câu hỏi về quốc gia và tập đáp án trùng nhau giữa development và evaluation. Bài đã phân tích và vẫn thấy lợi ích trên nhóm ít tương đồng hơn. Mình không coi đây là bằng chứng data leakage, nhưng nó hạn chế mức độ khái quát mà một benchmark nhỏ có thể hỗ trợ. 

Phần Infinity-Chat chưa bù được hoàn toàn: các đáp án trung bình dài 36 và 27 từ; mức tăng SVP so với EGI chủ yếu phản ánh thêm các cặp đáp án vượt qua bộ lọc usable. Trên Dream, lợi ích của cây so với chính continuation không rõ ràng, và bộ lọc không đo factuality hay human preference.  

Vì vậy, mình xem kết quả open-ended là bằng chứng bổ sung, chưa phải cơ sở cho kết luận rộng về đa dạng ý tưởng trong sinh văn bản dài.

## 4. Ba sửa đổi có khả năng nâng điểm nhất

Ưu tiên 1 — Bổ sung đối chứng trực tiếp cùng nhiệt độ.  
Chạy Prefix ở \(T=1\), so sánh với TWIG và phiên bản không checker trên cùng ngân sách. Báo cáo đồng thời accuracy, raw coverage, matched coverage và chi phí. Nếu TWIG vẫn có lợi ích rõ, đây sẽ là bằng chứng mạnh nhất để nâng đánh giá đóng góp thuật toán.

Ưu tiên 2 — Đưa \(q_F\) vào trung tâm phân tích phương pháp.  
Đưa “tree + finished-only likelihood” vào bảng chính cho cả QAMPARI và CoverageQA. Làm rõ lợi ích nào đến từ khám phá nhánh, lợi ích nào đến từ loại bỏ tiền tố chưa hoàn thành, và lợi ích nào đến từ xếp hạng. Một phương pháp đơn giản hơn nhưng được giải thích rõ có thể thuyết phục hơn một phương pháp nhiều thành phần.

Ưu tiên 3 — Tăng sức mạnh cho đúng kết luận còn yếu, thay vì thêm benchmark dàn trải.  
Mình ưu tiên một tập đánh giá có đáp án thực sự phân nhánh muộn, ít tập trung vào quốc gia, và đủ mẫu đúng để đo repetition. Với matched coverage, nên báo cáo thêm tỷ lệ cặp batch có \(m\geq2\), vì các trường hợp \(m=0\) hoặc \(m=1\) không phân biệt được mức lặp giữa hai decoder. Đây là hệ quả trực tiếp của cách rarefaction được định nghĩa trong bài. Diffusion_collapse.pdf

## 5. Kết luận của reviewer

Mình không thấy một lỗi phương pháp nền tảng đủ để đề nghị “resubmit” thay vì công bố. Bài có câu hỏi rõ, thí nghiệm can thiệp đáng giá, đối chứng tương đối nhiều và thái độ báo cáo kết quả tốt.

Lý do mình dừng ở 3.5 thay vì 4 là: bằng chứng về cơ chế mạnh hơn bằng chứng về đóng góp riêng của toàn bộ TWIG. Một phần lớn lợi ích đến từ Prefix; việc ưu tiên câu trả lời đã hoàn thành giải thích nhiều kết quả QAMPARI; checker chủ yếu điều chỉnh đánh đổi độ đúng–độ phủ.

Điểm mình sẽ ghi: Soundness 4 — Excitement 3.5 — Overall 3.5. Với định vị rõ hơn quanh hai thí nghiệm chẩn đoán và một đối chứng Prefix cùng nhiệt độ đủ thuyết phục, 4/5 là mức có cơ sở, không cần biến bài thành một công trình hoàn toàn khác.