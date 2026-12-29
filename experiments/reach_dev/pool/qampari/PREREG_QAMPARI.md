# Kế hoạch khoá trước: hai phép thử trên QAMPARI

Viết ngày 28/12/2026, trước khi chạy ô nào. OpenFirst (`lfcode/openfirst.py`, SHA-256 bắt đầu bằng `df6fdbbe`) khoá từ 24/12 và không đổi. Không bản nào ở đây trở thành phương pháp mới.

Tác giả yêu cầu mọi dữ liệu phải có nguồn rõ ràng. Hai nhóm câu của lượt B200 đầu do Claude Opus 5.6 viết: 63 câu để dành (B2a) và 39 câu nêu sẵn phần mở đầu (M5). Kế hoạch này làm lại hai phép thử đó trên một bộ đã công bố. Nó được viết sau khi đã đọc kết quả của B2a và M5. Vì vậy bản chạy, ngưỡng và cách đọc được chép từ hai mức đó, những chỗ khác đi đều ghi rõ ở dưới.

## 1. Dữ liệu

QAMPARI (Amouyal và cộng sự, GEM 2023, https://aclanthology.org/2023.gem-1.9, https://github.com/samsam3232/qampari, giấy phép CC0). Câu hỏi được người viết lại từ mẫu, đáp án của phần dev và test được người kiểm. Mỗi phần có 1.000 câu. Tệp lấy từ bản chép https://huggingface.co/datasets/momo4382/QAMPARI, phiên bản `4e1a843f`. SHA-256 của hai tệp ghi trong `questions.py`.

`questions.py` lấy câu bằng luật, không chọn tay:

- `simple`: cả 500 câu đơn của phần test (415 câu từ Wikidata, 85 câu từ bảng Wikipedia). "Câu đơn" là phân loại của tác giả QAMPARI: một thực thể, một quan hệ. Câu ghép cần nối hai dữ kiện nên không dùng. Trong bài gốc, một mô hình lớn hơn nhiều (text-davinci-003, không có tài liệu) chỉ đạt precision 17,4 trên cả phần test.
- `shared`: mọi câu của phần dev và test mà đa số đáp án tự chung phần mở đầu, ví dụ "Super Bowl XXIV" và "Super Bowl XXIII". Luật: xét mọi cặp đáp án, vị trí từ khác nhau đầu tiên hay gặp nhất không phải từ thứ nhất, không tính a, an, the. Có 86 câu, gồm 48 câu dev và 38 câu test. 34 câu cũng nằm trong `simple`.

Câu hỏi giữ nguyên văn. Đáp án là đáp án gốc kèm tên gọi khác. Hai đáp án có chung một tên thì tính là một.

Lúc viết kế hoạch, người viết đã đọc câu hỏi và đáp án của phần dev để đặt luật. Với phần test chỉ xem số lượng. Chưa mô hình nào của bài được chạy trên câu nào của QAMPARI, và không hằng số nào của OpenFirst được chọn trên bộ này.

## 2. Chạy gì

LLaDA-8B-Instruct và Dream-v0-Instruct-7B, `bfloat16`, 8 bản nháp mỗi câu, 64 ô, 32 bước, 256 lượt chuỗi, y như CoverageQA. Sau mỗi câu hỏi là câu dặn `Give only one answer. Only provide the answer without explanation or punctuation.` Câu thứ hai là câu dặn của CoverageQA. Câu thứ nhất thêm vào vì nhiều câu QAMPARI hỏi ở số nhiều.

| Thứ tự | Mã | Câu hỏi cần trả lời | Tập | Bản | Seed | Số ô |
|---:|---|---|---|---|---|---:|
| 1 | Q2 | Token nơi đáp án tách nhau có quyết định độ đa dạng khi phần mở đầu chung có sẵn trong đáp án không? | `shared`, 86 câu | `lead`, `hot0`, `own` | 909, 1010 | 1.032 |
| | | Trên các câu này OpenFirst hơn Det bao nhiêu? | như trên | `openfirst`, `det_post` | 909 | 344 |
| 2 | Q1 | Kết quả chính có lặp lại trên một bộ công bố chưa từng dùng không? | `simple`, 500 câu | `openfirst`, `det_post`, `egi_paper`, `daedal`, `tlc_off32` | 909 | 5.000 |

- `lead` viết từ trái sang phải ở nhiệt độ 0,6. `hot0` giống `lead`, riêng token 1 được rút rộng (T = 4 trên 8 token nội dung dễ ra nhất). Cả hai đã dùng ở M5.
- `own` giống `hot0`, nhưng lượt rút rộng nằm ở token nơi các đáp án tách nhau. Vị trí tính bằng tokenizer của từng mô hình, theo định nghĩa của `position/arms.py`: mọi cặp đáp án, tên đầu tiên của mỗi đáp án, vị trí có nhiều cặp tách nhau nhất. Bản này nhìn đáp án để biết vị trí nên chỉ dùng để tìm nguyên nhân, không phải phương pháp.
- Một seed cho Q1, vì thêm câu hỏi thu hẹp khoảng tin cậy nhiều hơn thêm seed.

## 3. Chấm

Cách chính là cách của tác giả QAMPARI (`models/evaluation/reader_metrics.py`): bản nháp đúng khi trùng với một tên của đáp án, sau khi bỏ chữ hoa, dấu câu và a, an, the. Bộ chấm của CoverageQA, chấp nhận tên đáp án nằm bên trong bản nháp, chỉ dùng để đối chiếu. Lý do: khi thử với chính các đáp án của phần dev, nó trả về nhầm đáp án khác ở 59 trên 1.000 câu ("Year's Best SF 4" bị tính là "Year's Best SF").

## 4. Đọc thế nào

Đọc riêng từng mô hình. Lấy trung bình các seed trong từng câu trước, hai bản được so trên cùng câu và cùng seed, khoảng tin cậy 95% từ 20.000 lần bootstrap theo câu.

- **Q1**, ba tiêu chí của B2a. H-Q1-1: Recall@8 của OpenFirst hơn Det, DAEDAL và TLC, cận dưới trên 0. H-Q1-2: Acc của OpenFirst trừ Det có cận dưới từ −3 điểm trở lên. H-Q1-3: Acc của OpenFirst hơn EGI, cận dưới trên 0. Acc ở đây dự kiến thấp nên mốc 3 điểm khá rộng. Vì vậy báo thêm cận dưới đó bằng bao nhiêu phần trăm Acc của Det, và nếu thấp hơn −15% thì bài không được viết là OpenFirst giữ nguyên Acc trên bộ này. Báo thêm, không đặt ngưỡng: từng nguồn câu (Wikidata, bảng Wikipedia), các câu có ít nhất một lượt đúng ở một bản bất kỳ, và cùng phép so với bộ chấm đối chiếu.
- **Q2.** Tính trên các câu mà với mô hình đó đáp án tách nhau ở token 2 đến 16, vì chỉ 16 ô đầu được viết từ trái sang phải. H-Q2a: `own` cho nhiều đáp án đúng khác nhau hơn `hot0`, cận dưới trên 0. H-Q2b: `own` cũng hơn `lead`, cận dưới trên 0. Báo thêm, không đặt ngưỡng: `hot0` so với `lead`, cùng phép so ở cùng số lượt đúng, riêng phần dev và phần test, cùng phép so với bộ chấm đối chiếu, tỉ lệ bản nháp mở đầu bằng phần chung, khoảng tin cậy khi rút lại theo cụm câu có chung đáp án, và OpenFirst so với Det.
- Dự đoán trước cho OpenFirst ở Q2: hơn Det ít, vì nó chỉ mở token đầu.

Số của một mức chỉ được tính khi đủ mọi ô của một mô hình. Kết quả nào cũng vào bài, kể cả khi không đạt. Không thêm câu, seed hay bản nào sau khi đã đọc số, và không dùng số này để chỉnh OpenFirst.

## 5. Giới hạn biết trước

- Danh sách đáp án của QAMPARI chưa đủ, tác giả bộ dữ liệu nói rõ điều này. Một câu trả lời đúng mà không có trong danh sách bị tính là sai, nên Acc thấp hơn thực tế ở mọi bản.
- Nhiều câu hỏi về chủ đề ít gặp. Nếu cả hai mô hình gần như không biết đáp án thì mọi bản cùng gần 0 và khác biệt sẽ nhỏ.
- `shared` có câu gần nhau, ví dụ nhiều câu cùng hỏi về Super Bowl hoặc tàu ngầm Đức, nên có thêm khoảng tin cậy theo cụm.
- Ở `shared`, mô hình có thể bỏ phần mở đầu chung, ví dụ "Model S" thay cho "Tesla Model S". Câu trả lời đó bị tính là sai nếu danh sách không có tên ngắn, và khi đó token tách nhau không còn ở chỗ đã tính.
- Q1 chỉ có một seed.
