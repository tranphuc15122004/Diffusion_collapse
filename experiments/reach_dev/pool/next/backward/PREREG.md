# Viết xuôi, đọc ngược: quy tắc viết trước khi có kết quả

Ghi ngày 30/12/2026, trước lần chạy đầu tiên trên mô hình thật. Trạng thái: đề xuất, chưa chốt. SCOUT cố định ở token 1 vẫn là phương pháp của bài. Bản này thay cho `twoway/PREREG.md` (gói `b200_hai_chieu`). Gói đó chưa có kết quả nào gửi về; nếu sau này có thì không mở.

## Câu hỏi

Quyền chọn thứ tự viết của mô hình diffusion có lấy lại được các đáp án đúng đã mất ở điểm rẽ nhánh không, và phần lấy lại đó có thật là nhờ thứ tự không?

## Phương pháp

Cùng một mô hình, cùng một canvas, không thêm prompt.

1. **Viết xuôi.** Viết token rẽ nhánh trước, rồi viết hết từng đáp án (`branch.grow`, cây đã lưu ở gop3). Được p(x | Q). Ở điểm rẽ, các đáp án đúng chia nhau một đơn vị xác suất, nên đáp án nổi tiếng lấn các đáp án đúng khác.
2. **Đọc ngược.** Giữ đáp án trên canvas, che câu hỏi, đọc xác suất mô hình viết lại đúng câu hỏi (`core.read`). Được p(Q | x). Mọi đáp án đúng đều dẫn về cùng một câu hỏi, nên chiều này chúng không giành nhau.
3. **Rút.** Tám bản nháp độc lập, mỗi bản rút một đáp án từ q.

Hai luật không có hằng số cho q, đều nằm trong luật chung của bài, q ∝ p^α e^(βs) với s = log p(Q | x):

- **Tích**, q ∝ p(x | Q) · p(Q | x), α = β = 1. Cách làm tương đương: viết xuôi một đáp án, giữ nó với xác suất tỉ lệ với p(Q | x), không giữ thì viết lại.
- **Căn**, q ∝ √( p(x | Q) · p(Q | x) ), α = β = 1/2. Phân phối gần cả hai chiều nhất: nghiệm duy nhất của min KL(q‖p→) + KL(q‖p←).

Hai cách đọc p(Q | x):

- **Từng bước** (`steps`): chữ giữa trước, rồi chữ giữa của hai nửa, cứ thế; khoảng log2(số chữ) hàng cho mỗi đáp án. Tổng là log xác suất mô hình viết ra câu hỏi theo thứ tự đó.
- **Một lượt** (`whole`): che cả câu hỏi, đọc mọi chữ trong một hàng.

Chữ nào của câu hỏi mà đáp án đã nhắc lại thì để nguyên, vì mô hình chỉ cần chép ("Who directed the film that V. Priya produced?", đáp án "V. Priya").

So với X16, các số sau không còn: T = 4, β = 2,5, mức cắt 6,9, danh sách 16 đáp án, bốn thứ tự đọc danh sách, hai prompt chấm. Còn lại là giới hạn kỹ thuật: 112 hàng cho cây, nucleus 0,95, canvas 16 ô, và phép thử độ dài của SCOUT (câu trả lời dài vẫn do SCOUT trả lời).

## Các bản được xét, không thêm sau khi xem kết quả

Ba lựa chọn có/không: tích hay căn, từng bước hay một lượt, có thêm odds hay không. Odds là P(Yes)/P(No) của một câu hỏi tự chấm (`conditions~`), nhân thẳng vào q, không cắt, không trọng số. Cộng thêm bản p × odds không đọc ngược. Mọi bản dùng mọi đáp án đã viết xong của cây. Thứ tự ưu tiên:

√(p·steps); p·steps; √(p·whole); p·whole; p·odds; rồi bốn bản đầu nhân với odds.

## Đối chứng

Cùng đáp án, cùng công thức, chỉ thay thừa số thứ hai. Không đối chứng nào được chọn làm phương pháp, và luôn được báo.

- **Thứ tự thường** (`usual`): p(x | Q)/p(x | câu hỏi bị che), đọc từ trái sang, cùng quy tắc với chữ nhắc lại. Theo định lý Bayes nó bằng p(Q | x)/p(Q). Đây là PMI theo miền của Holtzman và cộng sự (EMNLP 2021), cách mà mô hình tự hồi quy phải dùng vì không đọc được câu hỏi đứng trước đáp án. Nếu câu trả lời của mô hình không phụ thuộc thứ tự thì hai số bằng nhau (đã thử trên mô hình giả: lệch tối đa 0,0013). Vì vậy chênh lệch giữa hai bản là phần do thứ tự mang lại.
- **DiSE** (`again`, Zhong và cộng sự, 2026): không che gì, mô hình viết lại mười token cuối của prompt và đáp án.
- **Không có thừa số thứ hai**: √p và p.
- **X16 và SCOUT.**

## Quy tắc

**Chọn trên nửa A (301 câu).** Tính mức hơn SCOUT chia cho sai số chuẩn ở bốn số: Acc và R@8 trên LLaDA và Dream; lấy số yếu nhất. Một bản đủ điều kiện khi số yếu nhất lớn hơn 0 và, ở các câu có từ hai đáp án đúng trở lên trong cây, gộp hai mô hình, Acc và số đáp án đúng khác nhau không thấp hơn SCOUT. Trong các bản đủ điều kiện, lấy bản đứng trước trong thứ tự ưu tiên mà số yếu nhất cách bản tốt nhất không quá 0,5. Không có bản nào thì X16 ở lại và nửa B không được mở.

**Xác nhận trên nửa B (325 câu), đúng một bản.** Nửa B đã mở một lần cho X16, nên khoảng tin cậy so với SCOUT lấy ở mức 97,5%. Hai mô hình trả lời cùng các câu, nên khoảng tin cậy tính trên trung bình hai mô hình của từng câu. Bản mới được nhận khi đủ bốn điều:

1. Acc, số đáp án đúng khác nhau và R@8 trung bình đều hơn SCOUT trên từng mô hình.
2. Số đáp án đúng khác nhau và R@8, gộp hai mô hình, hơn SCOUT với khoảng 97,5% nằm trên 0.
3. Ở các câu có từ hai đáp án đúng trở lên trong cây, gộp hai mô hình, Acc và số đáp án đúng khác nhau không thấp hơn SCOUT.
4. X16 không hơn hẳn: khoảng 95% của hiệu (bản mới trừ X16), gộp hai mô hình, không nằm hẳn dưới 0 ở Acc hay R@8.

X16 trước đây được xét riêng từng mô hình. Ở đây gộp vì mỗi mô hình chỉ có khoảng 40 câu nhiều đáp án đúng, sai số khoảng 4 điểm Acc. Khoảng tin cậy của từng mô hình vẫn được báo.

**Câu "chính thứ tự viết mang lại phần hơn"** chỉ được viết khi bản được chọn có đọc ngược và hơn đối chứng thứ tự thường ở R@8 trên nửa B: trung bình hơn trên từng mô hình, khoảng 95% gộp nằm trên 0. Nếu không, chỉ được nói đọc ngược cho kết quả ngang hoặc kém cách của Holtzman.

**Hai dự đoán để kiểm phần phân tích**, báo dù đúng hay sai: các đáp án đúng chia nhau xác suất đều hơn ở chiều ngược; điểm đọc ngược ít đi theo độ phổ biến của đáp án hơn p(x | Q).

Nếu không đạt, ý đọc ngược dừng ở đây. Không thử biến thể khác của nó trên hai nửa A và B.

## Rò rỉ nhãn

Chỉ dùng 626 câu phát triển của QAMPARI đã lọc câu giống câu test. Đáp án tham chiếu ở trên máy Mac, không nằm trong gói. Gói mang câu hỏi và các đáp án do chính mô hình viết ở lần chạy gop3, không ghi đáp án nào đúng. Đã đối chiếu: không câu nào trùng 1.000 câu test QAMPARI và 145 câu CoverageQA. Gói không có chế độ `full`.

## Đã biết trước khi chạy

- Hướng của luật được chọn bằng số đã lưu trên nửa A, sau khi đã nhìn hàng chục biến thể, nên các số nửa A dưới đây là lạc quan (LLaDA | Dream; Acc, số đáp án đúng khác nhau, R@8). SCOUT 5,87 .179 1,62 | 9,68 .236 2,68. X16 5,88 .199 1,99 | 10,39 .270 2,87. p · odds với một câu hỏi tự chấm, mọi đáp án có dấu đã lưu: 6,44 .215 2,21 | 10,32 .278 3,06. √p 4,68 .222 2,42 | 6,59 .287 3,17.
- Cùng luật p · odds nhưng trên 16 cách mở đầu của SCOUT thay cho cây: 4,65 .129 1,23 | 7,28 .175 1,93. Phần hơn đến từ cây mở tại điểm rẽ.
- Trên LLaDA dấu tự chấm gần như không thêm gì cho p (Acc 6,44 so với 6,32). Trên Dream thêm 1,25 điểm Acc, khoảng 95% [0,47; 2,02].
- Mô phỏng trên nửa A với điểm đọc ngược là số giả: luật căn hơn SCOUT ở cả bốn số khi điểm ngược xếp đáp án đúng trên đáp án sai ở khoảng 80% số cặp; luật tích cần khoảng 70%; ở mức 60% cả hai đều kém. Vì vậy luật tích được thêm vào danh sách. p(x | Q) của chính mô hình đạt 78% | 81%.
- Phần hơn của X16 so với SCOUT nằm chủ yếu ở câu mô hình biết ít. Ở câu có nhiều đáp án đúng chiếm ít nhất 0,3 xác suất, hiệu Acc là −5,7 (sai số 7,0) và +0,9 (6,3) trên nửa A, +3,5 (6,6) và +6,3 (8,2) trên nửa B. Bộ test CoverageQA thuộc loại câu này, nên quy tắc có cổng riêng cho nó.
- Chưa có số đo thật nào của chiều đọc ngược. Mô hình Instruct được tinh chỉnh với câu hỏi luôn hiện, nên che câu hỏi là đầu vào ít gặp ở bước đó, dù có ở bước huấn luyện trước. Đây là rủi ro chính. Trong bài của Holtzman, với các mô hình GPT-3 lớn, chiều ngược cũng kém PMI vài điểm trên COPA.

## Phải ghi công nếu dùng

- Holtzman và cộng sự (EMNLP 2021, mục 5): các đáp án giành nhau xác suất; chấm bằng p(câu hỏi | đáp án) thì hết giành nhau. Họ viết rằng mô hình tự hồi quy không đo trực tiếp được chiều này và phải đảo câu bằng tay trên một bộ dữ liệu.
- MMI (Li và cộng sự, NAACL 2016): chấm bằng p(câu trước | câu trả lời), cần một mô hình thứ hai huấn luyện ngược.
- DiSE (Zhong và cộng sự, 2026): tự chấm của mô hình diffusion bằng một lượt không che.
- Fang và cộng sự (COLM 2026): luật luỹ thừa p^α.
- Phần của bài này: điểm rẽ là nơi các đáp án đúng bắt đầu giành nhau; mô hình diffusion đọc được chiều ngược cho mọi câu hỏi, không cần đảo câu hay mô hình thứ hai; phép so tách riêng phần do thứ tự; tám bản nháp độc lập.
