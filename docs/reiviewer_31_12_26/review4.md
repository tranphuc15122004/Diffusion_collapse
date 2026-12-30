Mình sẽ đọc toàn bộ bài rồi chấm theo form review của ARR.

Mình đọc cả 25 trang, tính lại các con số trọng yếu và tra vài bài liên quan gần nhất. Mình không có code để chạy lại thí nghiệm.

# Điểm

| Mục | Điểm | Lý do |
|---|---|---|
| Soundness | 3 | Đo đạc cẩn thận, nhưng luận điểm "too late" và phần quy công cho TWIG còn hở |
| Excitement | 3 | Can thiệp hay, phương pháp khá gần việc đã có |
| Overall | 3 | Mức Findings theo thang ARR, chưa tới main |
| Confidence | 4 | |
| Reproducibility | 4 | Phụ lục rất chi tiết, nhưng không thấy cam kết công bố code |

Với ba reviewer, mình đoán điểm rải từ 2.5 đến 3.5.

## Tóm tắt
Bài hỏi vì sao masked diffusion LM lặp lại cùng một đáp án đúng dù vẫn với tới các đáp án khác. Tác giả can thiệp vào vị trí rẽ nhánh, thời điểm chọn token và việc các vị trí khác có thấy token đó không. Từ đó bài đề xuất TWIG: dựng cây tiền tố, cho mô hình tự kiểm đáp án, rồi lấy mẫu.

## Điểm mạnh
Tách độ chính xác khỏi độ lặp. So sánh ở cùng số draft đúng (matched coverage) là đóng góp dùng lại được.
Thí nghiệm dời điểm rẽ nhánh thuyết phục. Khi có passage, lợi ích chuyển theo vị trí b: 0.34 và 0.53 đáp án mỗi cặp, ở matched counts.
Replay tách "rút muộn" khỏi "bị che". Đây là phần mới nhất của bài.
Báo cáo trung thực. Có khoảng tin cậy, và nêu cả chỗ EGI thắng.


## Điểm yếu chính

W1. Tiêu đề mạnh hơn bằng chứng.
Ở các batch có cùng token mở đầu, Det ghi token 1 rất sớm, trung bình bước 7.4 và 6.4 (dòng 263–267). Phụ lục B lại nói các batch này "almost always collapsed". Vậy nhóm sụp rõ nhất không phải nhóm rẽ muộn.
Ép token 1 lên bước đầu chỉ tăng #Ans từ 1.06 lên 1.43 và từ 0.98 lên 1.53, trong khi 16 token đầu với tới 4.4 và 5.6 đáp án.
Qwen là mô hình tự hồi quy, không hề hoãn token 1, mà ở T=0.6 còn phủ ít hơn Dream (dòng 530–532).
Sửa: tách lợi ích của việc ép bước theo hai nhóm batch, và hạ tiêu đề xuống "một nguồn gây mất đáp án".


W2. Lợi ích của TWIG lẫn với nhiệt độ.
Cây lấy mẫu ở T=1, còn Prefix và hầu hết baseline ở T=0.6. Bài thừa nhận thiếu decoder tuần tự ở T=1 (dòng 499–502), nhưng đây là ablation rẻ và quyết định nhất.
Bảng A16 cho thấy rủi ro là thật. Ở T=0.9, khoảng cách matched không còn rõ với Det trên LLaDA (+0.05 [−0.05, 0.16]), và với DAEDAL (+0.09 [−0.07, 0.25]) và TCT (+0.10 [−0.04, 0.25]) trên Dream.
Sửa: chạy Prefix ở T=1, có và không có bước kiểm.


W3. Bằng chứng về thứ tự yếu đi ở phép thử sạch hơn.
Bài báo cáo cây theo confidence order mất trung bình 0.25 đáp án trên CoverageQA. Bảng A13 cho thấy LLaDA mất 0.45, còn Dream chỉ mất 0.05 (2.04 so với 1.99).
Chính tác giả gọi Dream là "the cleaner test of order", vì trên LLaDA cây này chỉ hoàn tất đáp án ở 8/95 câu.
Sửa: báo riêng từng mô hình trong bài chính.


W4. Bước kiểm đi ngược mục tiêu của bài.
Trên CoverageQA, nó tăng độ chính xác 4.6 và 5.9 điểm nhưng giảm matched coverage 0.15 và 0.21 (Bảng A21).
Trên QAMPARI nó không cho lợi ích đo được. Likelihood còn xếp hạng tốt hơn: 75.6/83.5% so với 63.5/74.9%.
"Sampled answers, no tree" đã đạt 1.70 và 1.88 trên CoverageQA, so với 1.80 và 2.04 của TWIG. Kết quả này chỉ nằm ở phụ lục và không có khoảng tin cậy.
Sửa: đưa bản chỉ dùng likelihood trên lá đã hoàn tất thành biến thể chính, và thêm EGI + kiểm.


W5. Baseline chưa công bằng và còn thiếu.
TWIG được chọn cấu hình trên 626 câu QAMPARI dev, còn 22 cấu hình baseline bổ sung chỉ chạy trên CoverageQA.
Theo thước đo "collapse" của chính bài, EGI lặp ít hơn TWIG trên CoverageQA (−0.149). Abstract không nhắc điều này.
Thiếu SimpleStrat, phương pháp đi cùng CoverageQA. Lý do loại vì "draft phụ thuộc nhau" có vẻ không áp dụng: mỗi lần sinh, nó bốc ngẫu nhiên một tầng rồi lấy mẫu trong tầng đó.


W6. Benchmark chính hẹp.
48/95 câu CoverageQA hỏi về quốc gia, nên các câu không thật sự độc lập khi bootstrap.
Lợi ích matched là 0.78 và 0.86 ở nhóm trùng nhiều với dev, nhưng chỉ 0.12 và 0.21 ở nhóm còn lại.
Trên QAMPARI, mức tăng thô 0.152 chỉ còn 0.027 ở matched counts. Con số dẫn đầu abstract vì thế chủ yếu không nói về collapse.


## Điểm yếu phụ
Bảng A3 chỉ báo #Ans thô, trong khi hoãn token làm giảm 4.2–10.7 điểm độ chính xác. Ở câu rẽ tại b, hoãn token 1 còn tốn hơn hoãn b (0.24 so với 0.13). Cần thêm matched counts.
"73% và 72% batch có tối đa một đáp án" gộp cả batch sai hết. Suy từ Pass@8, chỉ khoảng 44% và 36% có đúng một đáp án.
"The tree itself moves its branches" bỏ sót một nửa. Bảng A4 cho thấy 61% và 57% cặp lá vẫn tách ở từ đầu tiên.
Prefix vắng mặt trong Bảng 2, dù ít draft hỏng hơn TWIG trên Infinity-Chat (Dream: 4.8% so với 10.3%).
Mệnh đề 1 và 2 khá hiển nhiên, và decoder thực tế không tuân theo Mệnh đề 1.
Bài chính quá dày cặp số, nhiều kết luận phải tra phụ lục mới kiểm được.
Wu et al. (2026b): mình không tìm thấy trong các chỉ mục đã tra. Có thể do là poster workshop, nên thêm link.


## Câu hỏi cho tác giả
Prefix ở T=1 cho kết quả bao nhiêu?
Canvas 64 ô mà đáp án chỉ vài token. Ở bước 32, phải chăng các token kết thúc đã khóa độ dài, và chính điều đó làm hẹp lựa chọn? Đây là giả thuyết của mình; thử canvas 8, 16 và 64 sẽ rõ.
Vì sao dưới 0.5% draft viết tiếp từ lá dở dang là đúng, trong khi Prefix đạt 6.1% và 9.7%?
Điểm mới so với EGI là gì, khi EGI cũng ghi trước token ở vị trí bất định nhất?
15 lần chạy Dream bị loại ở Bảng A16 thuộc cấu hình nào?


## Ba việc nâng điểm nhiều nhất
[ ] Chạy Prefix T=1 và EGI + kiểm trên cả hai bộ dữ liệu (W2, W4)
[ ] Hạ tiêu đề và abstract, nêu rõ EGI lặp ít hơn trên CoverageQA (W1, W5)
[ ] Tinh chỉnh baseline trên QAMPARI dev và bootstrap theo cụm chủ đề (W5, W6)


Nếu TWIG vẫn thắng rõ sau việc đầu tiên, mình sẽ nâng lên 3.5. Nếu Prefix T=1 bắt kịp, phần phân tích vẫn đáng Findings, nhưng TWIG nên lùi xuống vai trò minh họa.

Bạn có muốn mình viết bản review tiếng Anh đúng form ARR không?