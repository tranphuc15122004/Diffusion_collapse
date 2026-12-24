# M3 mở token đầu, phán quyết chọn

**Method nên đặt lên đầu là V1: dùng thứ tự của M3 để ghi token đầu của câu trả lời khi nó còn nhiều lựa chọn, rồi để chính mô hình phán "đúng hay sai" trên đáp án còn che để chọn.** Bản sửa M3 chỉ đổi thứ tự đã được chạy thật và không đạt. Một token dừng nằm gần token đầu đúng là bóp hẹp phân phối của nó. Nhưng né token dừng chỉ đổi accuracy lấy độ phủ theo giá cũ, có khi không được gì. Muốn thoát khỏi giá đó cần thông tin mới, và LLaDA có sẵn: câu trả lời Có/Không của nó về từng đáp án phụ đạt AUC 0,74 với prompt few-shot, trong khi xác suất của chính nó chỉ đạt 0,50. Với prompt chat, lợi thế này nhỏ hơn nhiều (0,645 so với 0,57) và chưa chắc có thật. V1 giữ 8 lượt độc lập nhưng đổi luật lấy mẫu của một token và thêm lượt chạy, nên **lệch hai cam kết trong khóa Phase II của nhóm**. Lượt sinh thật đã xong: so với M3, V1 thêm **0,29 nhóm [0,11; 0,48]** và mất 1,00 điểm accuracy [−3,75; +1,75]. So với đối chứng cùng cách làm phẳng nhưng bỏ phán quyết, nó hơn **2,00 điểm [0,75; 3,38]** ở cùng số nhóm. Kết quả này mới có trên LLaDA, few-shot và 50 câu cũ. Bài ACL mạnh nhất ghép ba mảnh: nguyên nhân (token dừng), giới hạn (vì sao chỉ đổi thứ tự là không đủ) và lối ra (phán quyết).

Mỗi con số thuộc một trong bốn loại. **[Đo]** là chúng ta đo trên lượt sinh thật hoặc phép thử trực tiếp trên mô hình. **[Phát lại]** là tính offline từ log cũ, chưa sinh lại. **[Suy dẫn]** là lập luận toán hoặc mô phỏng chưa ai kiểm toán. **[Tài liệu]** là số của bài báo khác. Trừ khi ghi khác, số nội bộ đến từ LLaDA trên cùng 50 câu CoverageQA dev/val đã dùng nhiều lần, nên chỉ có giá trị thăm dò. "Nhóm" là số đáp án đúng khác nhau trong 8 lượt. "Mode" là đáp án có xác suất cao nhất, mọi đáp án khác gọi là đáp án phụ.

## Token dừng bóp token đầu, nhưng né nó là chưa đủ

Nguyên nhân đã được can thiệp trực tiếp, với dự đoán viết trước. Đặt tay các token dừng bắt đầu ở khoảng cách 2 làm entropy token đầu giảm **0,55 nat [0,38; 0,73] ở few-shot và 0,75 [0,53; 0,97] ở chat**. Riêng một token dừng đã gây 90–92% mức giảm đó, và làm đáp án đứng đầu đổi ở 50–58% số câu [Đo] ([PREREG_WALL](../pool/wall/PREREG_WALL.md)). Thay nó bằng xuống dòng chỉ làm giảm khoảng một nửa entropy, nhưng cũng đổi đáp án đứng đầu ở 46–48% số câu. Khác biệt đo được giữa hai loại token vì vậy nằm ở mức bóp hẹp, không nằm ở việc đổi đáp án. Hiệu ứng giảm gần như 1/d theo khoảng cách. Dự đoán rằng nó gần như tắt từ khoảng cách 8 đã sai trên chat, nên không được viết "chỉ có tác dụng ở gần". M3 cũ chỉ phạt token dừng vì nội dung nó che ở bên phải, không phạt áp lực lên ô còn mở ở bên trái ([ghi chú 07](<../research_notes/Pool method mới cho dLLM/07_wall_and_m3.md>)).

Bản sửa thêm đúng vế trái còn thiếu, và về cơ chế nó làm được việc. Tỉ lệ lượt có token dừng trong vòng 2 ô khi token đầu được ghi giảm từ 51% xuống 3%. Kết quả cuối thì không khá hơn. **Không nhánh chỉ đổi thứ tự nào đạt quy tắc đã viết trước** [Đo] ([PREREG_M3PLUS](../pool/m3plus/PREREG_M3PLUS.md)).

| Nhánh | Accuracy | Nhóm | Accuracy so với M3 | Nhóm so với M3 | Token dừng trong 2 ô |
|---|---:|---:|---:|---:|---:|
| M3 | 67,0 | 1,45 | – | – | 51% |
| A1 thêm vế trái | 63,5 | 1,47 | −3,50 [−7,75; +0,38] | +0,02 [−0,11; +0,16] | 3% |
| A2 sàn cho ô trái nhất | 65,5 | 1,48 | −1,50 [−3,38; +0,12] | +0,03 [−0,11; +0,16] | 31% |
| A3 gộp A1 và A2 | 65,5 | 1,58 | −1,50 [−4,75; +1,62] | +0,13 [−0,02; +0,28] | 1% |
| A4 dải bảo vệ 3 ô | 66,2 | 1,50 | −0,75 [−4,62; +3,38] | +0,05 [−0,11; +0,22] | 0% |
| LFstart2 | 65,8 | 1,51 | −1,25 [−3,62; +1,25] | +0,06 [−0,07; +0,20] | 34% |
| TLC10 | 62,6 | 1,56 | −4,38 [−7,50; −1,50] | +0,11 [−0,06; +0,28] | 36% |
| Det | 69,0 | 1,19 | +2,00 [−1,88; +5,88] | −0,26 [−0,42; −0,11] | 61% |

*50 câu × 2 seed, CI bootstrap theo câu. Tôi đã chạy lại script phân tích và ra đúng bảng này.*

Bốn bản sửa cùng một dạng: ước lượng điểm mất 0,75–3,5 điểm accuracy và thêm 0,02–0,13 nhóm. Với cỡ mẫu này, CI của số nhóm rộng khoảng ±0,15, nên kết quả nói "chưa thấy lợi", không nói "lợi bằng 0". Dấu hiệu dương duy nhất là A3 tăng 0,16 nhóm ở cùng số lượt đúng [0,03; 0,29], nhưng đó là một trong nhiều phép so. A3 vì vậy chỉ được giữ làm nền thứ tự cho V1.

Kết quả này cũng sửa hai kỳ vọng cũ. Lợi thế trước đây của LFstart2 so với M3, đo trên 30 câu từng dùng để chọn nó, không được xác nhận: recall chỉ còn +0,50 [−0,76; +1,92]. Phép phát lại luật token đầu từng gợi ý rằng rời khỏi khoảng cách 1 gần như không mất gì. A1 đưa tỉ lệ khoảng cách 1 từ 36% về 0% mà không được gì. Bài học cho phần sau là **phát lại chỉ đáng dùng để chọn thí nghiệm, không thay được lượt sinh thật**.

M3 vẫn có chỗ đứng riêng ở văn bản dài. Trên InfiniteChats, LLaDA, 3 seed, nó hơn PL15 0,0219 SVP (p Holm 0,027) và giảm token bị che từ 116 xuống 2 so với mặc định [Đo] ([kết quả RAC](../../../docs/phase2_rac_results/PHASE2_RAC_RESULTS_AND_FIGURES.md)). Hướng cải tiến M3 mà vẫn giữ nguyên luật token nên chuyển sang đó (A6, A13 trong kho), thay vì tiếp tục sửa thứ tự trên câu trả lời ngắn.

## Thông tin mới nằm trong phán quyết của chính mô hình

Vì sao đổi thứ tự không đủ? Gọi q là tỉ lệ đúng của mode và c là tỉ lệ đúng của đáp án phụ. Nếu luật giải mã không biết đáp án phụ nào đúng, mỗi điểm accuracy bỏ ra mua được tối đa c/(q − c) nhóm. Bốn ghi chú độc lập đi tới công thức này, và với số của chúng ta nó cho khoảng 0,19 nhóm mỗi điểm [Suy dẫn] ([ghi chú 03](<../research_notes/Pool method mới cho dLLM/03_set_level_theory.md>)). Các núm chỉnh cũ đo được 0,13–0,15. Đọc lại phân phối token đầu theo 18 cách cũng không tách được đáp án phụ đúng khỏi sai: AUC 0,45–0,61, mọi CI chứa 0,5 [Đo] ([ghi chú 06](<../research_notes/Pool method mới cho dLLM/06_offline_premise_tests.md>)). Công thức giả định mọi đáp án phụ đúng như nhau, nên cần kiểm toán trước khi vào bài.

Phép dò sau đó hỏi thẳng mô hình. Với mỗi đáp án phụ, nó đo tín hiệu nào xếp đáp án đúng cao hơn đáp án sai trong cùng câu hỏi ([PREREG_VERIFY](../pool/verify/PREREG_VERIFY.md)).

| Tín hiệu, 26 câu có cả đáp án phụ đúng lẫn sai [Đo] | AUC | Kết luận |
|---|---:|---|
| Xác suất của mô hình | 0,501 [0,391; 0,609] | mốc so sánh |
| **B8: Có/Không, thấy đủ đáp án** | **0,749 [0,672; 0,821]** | qua mốc 0,70 |
| **B1: Có/Không, chỉ thấy token đầu, phần sau còn che** | **0,736 [0,677; 0,795]** | qua mốc 0,70 |
| B2: đọc ngược điều kiện của câu hỏi | 0,653 [0,531; 0,766] | chỉ làm thành phần |
| B4: prompt "đúng" trừ prompt "sai" | 0,562 [0,462; 0,663] | loại |
| B3: đồng thuận giữa bốn cách hỏi | 0,517 [0,412; 0,623] | loại, gần trùng xác suất |
| B1 trên token đầu của prompt chat, 30 câu | 0,645 [0,548; 0,735] | hụt dự đoán 0,65, trên ngưỡng dừng 0,60 |

So trong cùng câu, phán quyết B1 hơn xác suất 0,235 AUC [0,121; 0,354] ở few-shot. **Ở chat, mức hơn chỉ còn 0,073 và CI chứa 0 [−0,025; +0,170]** [Đo, tính thêm cho báo cáo này]. Phán quyết cũng thô: nó nói "Có" với 81% đáp án đúng nhưng cũng với 42% đáp án sai, nên hợp để điều chỉnh trọng số hơn là để phủ quyết. Cận dưới của cả hai tín hiệu tốt nhất vẫn dưới 0,70, bảy tín hiệu đã được thử, và mọi câu đều cũ.

Kết quả này trái với số bi quan nhất trong tài liệu. Trên LLaDA và Dream, tự chấm câu trả lời đã xong chỉ đạt 0,53–0,57 ở bài suy luận và trắc nghiệm [Tài liệu] ([BMC](https://arxiv.org/html/2604.16565v3)). Nó gần hơn với kết quả trên một mô hình tự hồi quy nhỏ, nơi câu hỏi Có/Không nâng AUC trong cùng câu từ 0,680 lên 0,782 [Tài liệu] ([Knowing Is Not Choosing](https://arxiv.org/html/2609.33142)). Đáp án ngắn, thuần kiến thức có lẽ là vùng tự chấm dễ nhất, nên không được suy rộng sang bài suy luận.

Phép phát lại cho biết tín hiệu này đáng bao nhiêu khi đưa vào luật lấy mẫu. Mỗi lượt lấy token đầu theo q^0,5 × P(Có) thay cho q.

| Accuracy / nhóm [Phát lại] | Nền LFstart2 | Nền TLC10 |
|---|---:|---:|
| Luật gốc q | 65,9 / 1,54 | 64,1 / 1,67 |
| Chỉ làm phẳng, q^0,5 | 64,1 / 1,77 | 62,5 / 1,87 |
| q^0,5 với phán quyết bị xáo trộn | 63,4 / 1,72 | 62,5 / 1,84 |
| **q^0,5 × P(Có), chỉ thấy token đầu** | **65,5 / 1,77** | **63,6 / 1,87** |
| q^0,5 × P(Có), thấy đủ đáp án | 66,4 / 1,79 | 64,1 / 1,88 |
| Accuracy thêm so với chỉ làm phẳng ở cùng số nhóm, hai hàng trên | +1,40 [0,43; 2,40]; +2,62 [0,91; 4,84] | +1,17 [0,31; 2,15]; +1,77 [0,67; 3,33] |

Bảng này phải được đọc đúng. **Số nhóm tăng là nhờ làm phẳng, còn phán quyết chỉ trả lại phần accuracy mà làm phẳng làm mất.** Phần trả lại là 1–3 điểm, có thật trong phát lại và biến mất khi xáo trộn phán quyết. Nó nhỏ hơn nhiều so với mô phỏng trước đó, vốn cho 2,17 nhóm ở accuracy 65,8 khi AUC là 0,75. Mô phỏng ấy dùng điểm số giả có sai số độc lập, còn V1 dùng phán quyết thật, một luật cố định và các lượt không biết nhau. Khoảng cách đó là chỗ còn có thể cải tiến, nhưng cũng là lời cảnh báo không nên hứa mức mô phỏng.

## V1 đổi luật của một token và phải nói rõ điều đó

V1 (nhánh `m3b_v`) dùng thứ tự A3 rồi thay luật của riêng token đầu bằng q^0,5 × P(Có), với hai số mũ cố định ([PREREG_VERDICT](../pool/m3plus/PREREG_VERDICT.md), [verdict.py](../pool/m3plus/verdict.py)). Tám lượt vẫn độc lập: phán quyết chỉ phụ thuộc câu hỏi và token, nên dùng chung kết quả giữa các lượt không làm lượt này biết lượt kia. Mọi vị trí khác giữ nguyên luật. Trên log của LFstart2, một câu có trung bình 7,4 token đầu cần chấm cho cả 8 lượt (trung vị 5, nhiều nhất 34) [Phát lại]. Mỗi lần chấm là một dòng ngắn, so với 256 dòng canvas đầy đủ, nên số dòng tăng khoảng 3%. Lượt sinh thật xác nhận mức đó: trung vị 8, trung bình 10,5 dòng ngắn mỗi câu, thời gian chạy không tăng đo được [Đo].

[Khóa Phase II](../../../docs/v3.4.3_sw_vcd_acl2027/04_PHASE_II_RESEARCH_LOCK.md) yêu cầu bảo toàn luật token cục bộ và "không thêm forward". **V1 lệch cả hai điểm**, dù vẫn giữ độc lập, không rerank và không dùng nhãn. Đây là quyết định của cả nhóm, không phải chi tiết kỹ thuật. Đề xuất của tôi là giữ M3 làm method chỉ đổi thứ tự đúng như đã khóa, và trình bày V1 như một method riêng, đổi đúng một vị trí. Nhánh đối chứng `m3b_s` (cùng thứ tự, cùng làm phẳng, không phán quyết) phải xuất hiện trong mọi bảng, vì nó tách phần công của phán quyết khỏi phần công của nhiệt độ.

**Lượt sinh thật xác nhận phán quyết có ích, nhưng chưa cho thấy V1 hơn mọi baseline** [Đo]. Lượt chạy gồm 50 câu × 2 seed mới, 600 ô, không lỗi. Ba tiêu chí đã khóa trước nằm ở mục V1, V2, V3 của file đăng ký; ở đây gọi là a, b, c để khỏi lẫn với tên method.

| Nhánh | Accuracy | Nhóm | Accuracy so với M3 | Nhóm so với M3 |
|---|---:|---:|---:|---:|
| M3 | 65,2 | 1,57 | – | – |
| M3 + phán quyết, giữ thứ tự M3 (`m3_v`) | 65,0 | 1,70 | −0,25 [−1,50; +1,12] | +0,13 [0,02; 0,24] |
| Làm phẳng, không phán quyết (`m3b_s`) | 62,2 | 1,84 | −3,00 [−5,75; −0,25] | +0,27 [0,08; 0,47] |
| **V1 (`m3b_v`)** | **64,2** | **1,86** | −1,00 [−3,75; +1,75] | +0,29 [0,11; 0,48] |
| HNR, ghép các lượt | 62,4 | 2,31 | −2,88 [−5,88; +0,25] | +0,74 [0,48; 1,00] |
| TLC10 | 62,9 | 1,67 | −2,38 [−6,75; +1,38] | +0,10 [−0,04; +0,25] |

- **Tiêu chí a đạt, sát mốc.** Số nhóm tăng rõ so với M3, còn accuracy mất đúng 1,00 điểm, bằng mức tối đa cho phép.
- **Tiêu chí b đạt.** V1 hơn đối chứng làm phẳng 2,00 điểm accuracy [0,75; 3,38], số nhóm chênh +0,02. Đây là phép so tách riêng phần công của phán quyết.
- **Tiêu chí c ở ranh giới, không tính là đạt.** So với TLC10, V1 hơn 1,38 điểm accuracy [−2,6; +5,3] và 0,19 nhóm, nhưng cận dưới của số nhóm nằm ở 0,00–0,01 tùy số lần lấy mẫu lại.

Có hai điều không được nói quá. Thứ nhất, so thẳng với M3 thì V1 chưa tách khỏi đường đánh đổi cũ: ở mức 0,19 nhóm mỗi điểm, 0,29 nhóm đáng giá khoảng 1,5 điểm, còn V1 trả 1,00 điểm với CI rộng gần 3 điểm. Bằng chứng rời khỏi đường này nằm ở phép so với đối chứng làm phẳng. Thứ hai, HNR vẫn phủ thêm 0,45 nhóm so với V1 [0,22; 0,69]. Lợi thế của V1 là 8 lượt độc lập, không phải độ phủ cao nhất.

Nhánh `m3_v` trông sạch nhất, vì tăng nhóm mà gần như không mất accuracy. Nhưng nó không phải nhánh chính đã đăng ký và chưa có đối chứng làm phẳng riêng, nên chỉ được coi là giả thuyết cho lượt sau. Lượt này dùng đúng 50 câu của phép dò, vì vậy nó xác nhận decoder làm đúng điều phát lại đã báo, không xác nhận lợi ích trên câu hỏi mới. Mô phỏng cỡ mẫu trước lượt chạy cho tiêu chí b chỉ 17–19% cơ hội đạt nếu lợi ích thật là +1,4 điểm, nên mức +2,00 có thể hơi cao hơn thực tế. Để đo chắc cần khoảng 200 câu × 4 seed [Suy dẫn], trong khi 50 câu ngoài test_unseen đều đã dùng ([README](../pool/README.md)).

Ô che có góp phần thật vào phán quyết [Đo]. Với câu trả lời dài hơn một token, chấm token đầu kèm ba ô che đạt AUC 0,729 [0,601; 0,835]. Bỏ ô che thì còn 0,529, và nói "đáp án bắt đầu bằng X" cũng chỉ được 0,575. Với câu trả lời đúng một token, có hay không có ô che cho kết quả như nhau, đúng như phải thế. Phép thử này cho thấy LLaDA cần ô che để hiểu rằng đáp án chưa viết xong. Nó chưa chứng minh rằng mô hình tự hồi quy không làm được, vì chưa chạy trên mô hình nào như vậy ([PREREG_VERIFY](../pool/verify/PREREG_VERIFY.md)).

Ba việc nên làm sau V1, theo thứ tự. Thứ nhất, đo AUC của phán quyết trên Dream và chuẩn bị bộ câu hỏi mới, vì mọi con số tới giờ chỉ có LLaDA và 50 câu cũ. Thứ hai, chấm sau khi viết đủ đáp án (B8 kết hợp B6), do phát lại cho lợi gần gấp đôi trên LFstart2; cái giá là phải viết thử từng ứng viên. Thứ ba, chuyển sang phân bổ có phối hợp (B5): mỗi đáp án qua ngưỡng nhận một lượt, lượt dư về mode. Cách này bỏ thêm tính độc lập, nên chỉ đáng làm nếu nhóm đã chấp nhận V1.

## Bài mạnh nhất kể cả phần đã thất bại

Năm ghi chú tài liệu chọn năm bài khác nhau. Kết quả mới phân xử được phần lớn.

| Ghi chú | Đặt cược vào | Sau khi đo |
|---|---|---|
| 01 | Chỉ đổi thứ tự, né token dừng | Nguyên nhân đúng, method không đạt |
| 02 | Nhiều cách hỏi đề xuất, hỏi ngược kiểm tra | B3 loại, B2 chỉ còn là thành phần |
| 03 | Dùng chung phần đầu, kiểm tra, phân bổ | Có tín hiệu kiểm tra; hai phần kia chưa chạy |
| 04 | Viết thử đáp án rồi kiểm tra | Tín hiệu tốt nhất (B8); chưa có decoder |
| 05 | Ô phán quyết trên đáp án còn che | Tiền đề đạt (B1), decoder V1 đạt hai trên ba tiêu chí; chưa xếp nhiều ô vào một canvas |

Bốn ghi chú sau đúng khi đặt kiểm tra lên trước đổi thứ tự. Nhưng ghi chú 01 vẫn cung cấp phần khó thay thế nhất của bài: một nguyên nhân được can thiệp trực tiếp. **Vì vậy bài nên ghép cả hai, theo trật tự hiện tượng → giới hạn → lối ra.** Hiện tượng là một token dừng ở gần đủ để bóp hẹp lựa chọn của mô hình. Giới hạn là đẩy được token dừng ra xa mà không nhánh nào, theo ước lượng điểm, vượt trần c/(q − c). Lối ra là phán quyết của mô hình, đã có một lượt sinh thật ủng hộ. Bốn nhánh A1–A4 thất bại trở thành bằng chứng cho phần giữa thay vì phải giấu đi, và theme track của ACL 2027 về đồng nhất hóa nhận cả kết quả âm ([CFP](https://2027.aclweb.org/calls/main/)).

Phần mới phải viết hẹp, vì từng mảnh đều có hàng xóm gần. [PRISM](https://arxiv.org/html/2602.01842v3) đã dùng đúng dạng điểm Có/Không của chính LLaDA và Dream, không huấn luyện thêm. Khác biệt là nó điền đủ câu bằng argmax trước khi chấm, tỉa các nhánh và trả về một đáp án. [DiVR](https://arxiv.org/abs/2611.17320) chấm chuỗi còn dở dang nhưng phải huấn luyện bộ chấm, và cũng giữ một đáp án. [Prism-1](https://arxiv.org/html/2610.22066v2) là mô hình tự hồi quy có huấn luyện. Về token dừng, [SRD](https://arxiv.org/html/2612.16437) và [Early Decisions Matter](https://arxiv.org/html/2604.10567) đã hạ ưu tiên token dừng nhưng với giải mã greedy, còn [OSE](https://arxiv.org/html/2612.30508) đã cho thấy nhiễu thứ tự tăng đa dạng. Điều có thể nhận là mới gồm hai ý: phép thử nối token dừng với đa dạng giữa các lượt, và dùng phán quyết trên đáp án còn che để phủ nhiều đáp án đúng. Cả hai mới chỉ qua vài lượt tìm kiếm, chưa phải kiểm tra tính mới đầy đủ.

Điểm yếu lớn nhất hiện nay là phạm vi. Bằng chứng chỉ có một mô hình, 50 câu cũ và một prompt cho kết quả rõ. Phản biện cũng sẽ hỏi vì sao không đơn giản bảo mô hình "hãy liệt kê". Trên mô hình tự hồi quy, phần lớn là mô hình lớn, prompt đó nâng độ phủ từ 0,10 lên 0,64 ở precision 0,96 [Tài liệu] ([Verbalized Sampling](https://arxiv.org/html/2510.01171v4)), và chưa ghi chú nào tìm thấy số cho LLaDA hay Dream. HNR giữ vai trò mốc tham chiếu về độ phủ: nó tìm được nhiều nhóm hơn nhưng ghép các lượt và mất accuracy ([HNR_SUMMARY](../headstrat/HNR_SUMMARY.md)).

Hạn ARR cuối cho ACL 2027 là **4/1/2027**, còn 12 ngày ([ACL 2027](https://2027.aclweb.org/)). Chỉ nên nộp nếu tới 29/12 đã có V1 trên câu hỏi mới, trên Dream, cùng prompt liệt kê và OSE làm đối chứng. Vì bộ câu mới còn chưa có, khả năng kịp là thấp. Thiếu một trong các mục này thì nên để chu kỳ sau, vì điểm meta-review 1,5 chặn nộp lại ở chu kỳ kế tiếp ([ARR](https://aclrollingreview.org/cfp)). Tập test_unseen không được đụng tới trong mọi bước chọn thiết kế.

## Kho method, xếp theo thứ tự nên thử

Mã theo [METHODS.md](../pool/METHODS.md). Trừ khi ghi khác, các mục **chưa chạy trên GPU**, và cột "gần nhất" chỉ dựa trên vài lượt tìm.

| Hạng | Mã | Vì sao ở hạng này |
|---:|---|---|
| 1 | **V1** | Method duy nhất có tín hiệu mới đã đo và một lượt sinh thật ủng hộ; cần câu hỏi mới, chat và Dream |
| 2 | **C8**, OSE | Đối chứng quyết định bài có đáng viết không; rẻ và phải có trước khi viết |
| 3 | **B8 + B6**, rồi **B5** (kèm A5) | Phán quyết trên đáp án đầy đủ mạnh hơn trong phát lại; B5 thử thu hẹp khoảng cách tới mô phỏng |
| 4 | **D1** | Phép thử nguyên nhân thứ hai cho phần token dừng, một lượt chạy mỗi câu |
| 5 | **A6, A13** | Cải tiến M3 đúng cam kết, ở văn bản dài là nơi nó mạnh |
| 6 | **C1** | Nhiều đáp án trên một canvas, có thể dùng phán quyết để lọc |
| 7 | A7, A8, A9, A10, A12 | Đổi thứ tự hoặc chi phí; sau A1–A4, kỳ vọng về độ phủ đã thấp hơn |
| 8 | E1, C7 | Có số phát lại hoặc phép thử, nhưng chưa rõ hoặc không lặp lại trên Dream |
| 9 | A11, B7, B9–B12, C2–C6, D2–D5, E3–E6 | Mới có lập luận |
| – | A1–A4 đứng riêng, B3, B4 | Đã đo, dừng. B2 chỉ còn làm thành phần |

Thứ tự này khác bảng theo dõi trong README ở hai chỗ. C8 được đưa lên hạng 2 vì một prompt liệt kê đủ mạnh sẽ làm mọi mục khác bớt giá trị, nên biết sớm thì tốt hơn. D1 được giữ cao vì nó phục vụ phần nguyên nhân của bài, dù A1–A4 cho thấy gỡ áp lực token dừng một mình khó làm tăng điểm.

### Nhóm A: chỉ đổi thứ tự, giữ luật token và tính độc lập

| Mã | Cơ chế | Gần nhất | Dừng khi |
|---|---|---|---|
| A1–A4 | Vế trái, sàn, gộp, dải bảo vệ | SRD, LFstart2 nội bộ | **Đã chạy, không đạt**; A3 làm nền cho V1 |
| A5 | Thân chung: tính một lần đoạn canvas mà 8 lượt giống nhau. Ước tính 54 thay vì 256 lượt chạy [Suy dẫn] | [ForkGRPO](https://arxiv.org/abs/2610.19408) | Trên Dream hoặc chat, các lượt tách nhau trước nửa số bước |
| A6 | Rủi ro của M3 không phụ thuộc tổng nội dung; mức phạt hiện lệch 18 lần giữa câu ngắn và chat dài | Bản M3 của nhóm | Mất SVP của M3 trên InfiniteChats |
| A7 | Chỉ để ngẫu nhiên ở vùng gần token đầu, cố định đuôi | OSE dùng nhiễu toàn cục | Dưới 80% nhiễu của PL15 rơi vào token dừng |
| A8 | Đuôi xa ghi nhanh, vùng gần ghi từng ô | [DADR](https://arxiv.org/abs/2612.18366) đi hướng ngược | Luật token đầu lệch quá 0,1 total variation |
| A9 | Quyết độ dài trước, rồi mới tới token đầu | [EGI](https://arxiv.org/abs/2609.34509) | Hồ sơ dừng trên canvas trống không đoán được độ dài đúng |
| A10 | M3 cho số ô bất kỳ mỗi bước, khi có ít bước | RCD-05 nội bộ | Không hơn RCD-05 ở 4 ô mỗi bước |
| A11 | Thứ tự theo entropy của cả đường đi | OSE, [lỗi theo đường đi](https://arxiv.org/html/2602.00286) | AUC trong cùng câu dưới 0,60 |
| A12 | Ghi token mở đầu mỗi câu trước, cho văn bản dài | [Commit Frontiers](https://aclanthology.org/2026.findings-emnlp.2232.pdf) | Hai bản cùng token mở câu không giống nhau hơn bình thường |
| A13 | Thay Gini bằng tín hiệu rẽ nhánh `s_mono`, cho phép thu hồi token | Bản M3 của nhóm | Không hơn M3 trên InfiniteChats |

### Nhóm V và B: thêm thông tin đúng/sai

| Mã | Cơ chế | Gần nhất | Trạng thái, dừng khi |
|---|---|---|---|
| V1 | Thứ tự A3, token đầu theo q^0,5 × P(Có) | PRISM, DiVR | **Đã chạy trên LLaDA few-shot:** hơn đối chứng làm phẳng 2,00 điểm accuracy. Dừng nếu mất trên câu hỏi mới |
| B1 | Ô phán quyết: chấm nhiều đáp án còn che trong một canvas | Prism-1, [dLLM-SetScore](https://arxiv.org/pdf/2608.14649) | Tiền đề đạt. Dừng nếu xếp chung canvas làm AUC dưới 0,70 |
| B2 | Che điều kiện của câu hỏi, xem mô hình có viết lại được không | [Chain-of-Verification](https://arxiv.org/html/2309.11495), [Directional Verification](https://arxiv.org/html/2610.00997) | 0,653. Điểm gộp B8 + B2 + B3 chỉ đạt 0,701, kém B8 đứng một mình |
| B3, B4 | Đồng thuận cách hỏi; đúng trừ sai | [FLORA](https://aclanthology.org/2026.emnlp-main.2411.pdf) | Loại |
| B5 | Thân chung, kiểm tra, phân bổ mỗi đáp án một lượt | PRISM, [Best-of-K](https://arxiv.org/html/2602.18292v2) | Không hơn V1 ở cùng accuracy |
| B6 | Viết xong ứng viên rồi chấm, giữ hoặc bỏ | [PDC](https://arxiv.org/html/2608.25311), [CoDR](https://arxiv.org/abs/2610.08833) | AUC sau khi viết dưới 0,65 |
| B7 | Phủ quyết theo điều kiện yếu nhất của câu hỏi | [RI2VER](https://aclanthology.org/2025.findings-acl.354.pdf) | Không bắt được các câu mà mode sai |
| B8 | Có/Không trên đáp án đầy đủ | [P(True)](https://arxiv.org/abs/2207.05221), PRISM | 0,749, đạt. Cần Dream và câu hỏi mới |
| B9–B12 | Đọc lại token đầu từ đuôi; lệch giữa hai thứ tự; ngưỡng theo đáp án mồi; bước Metropolis | CoDR, [kiểm tra kèm MCMC](https://arxiv.org/html/2606.00739) | Chỉ làm ablation |

### Nhóm C, D, E: đổi canvas, đổi bên trong mô hình, ghép các lượt

| Mã | Cơ chế | Gần nhất | Trạng thái, dừng khi |
|---|---|---|---|
| C1 | Canvas danh sách: mỗi bước mở một token đầu, thân ghi song song, khoảng 24 lượt chạy cho 8 đáp án | [PIR](https://aclanthology.org/2026.emnlp-main.282.pdf) | Không hơn prompt liệt kê, hoặc accuracy sụp sau ô 3–4 |
| C2 | Đưa đáp án của lượt khác vào ngữ cảnh lượt đang chạy | [NoveltyBench](https://arxiv.org/html/2504.05228) | Đáp án mới không đúng hơn so với chỉ cấm trùng |
| C3–C6 | Ô thứ k cho lượt k; ô thể loại ở bên phải; ô nhìn thấy muộn; xoay vòng và bỏ phiếu | [SimpleStrat](https://arxiv.org/abs/2410.09038) | Ở C4: đáp án đứng đầu đổi ở dưới nửa số câu |
| C7 | Mỗi lượt đặt token dừng ở một khoảng cách khác | [SmartCrop](https://arxiv.org/abs/2603.06123) | Trên luật token đầu: accuracy +2,6 [0,6; 4,8], nhóm +0,07 [−0,03; 0,17]. Dừng nếu mất khi sinh thật |
| C8 | Prompt "hãy liệt kê" | Verbalized Sampling | Đối chứng bắt buộc |
| D1 | Che attention từ token đầu tới các token dừng đã ghi | [VoidPadding](https://arxiv.org/html/2606.17999) | Đáp án đứng đầu đổi ở dưới 5% số câu |
| D2 | Dùng trọng số Base ở vài tầng tới khi ghi token đầu; cần tải thêm Base | [SLR](https://arxiv.org/html/2602.06665v1) | Không hơn đường nhiệt độ ở cùng accuracy |
| D3–D5 | Nhiệt độ attention, hậu tố ngẫu nhiên, quỹ đạo theo tầng | [Random Soft Prompts](https://arxiv.org/html/2605.11936v1) | Chỉ ngang một nhiệt độ khớp accuracy |
| E1 | Mỗi đáp án mới một lượt, lượt dư về mode | [REFT](https://arxiv.org/html/2605.28295v2) | So với HNR: LLaDA +2,1 điểm [0,2; 4,3] và +0,10 nhóm; Dream không thấy lợi [Phát lại] |
| E2 | HNR | [Self-Repulsion](https://arxiv.org/abs/2609.39560) | Chỉ làm mốc tham chiếu |
| E3–E6 | Chuỗi trong cùng bước cho EGI; lấy mẫu hệ thống gộp; hai đợt; mode từ canvas muộn | Self-Repulsion, [ReTrace](https://arxiv.org/html/2612.13589) | Không hơn HNR ở cùng accuracy |

Sáu ý trong ghi chú chưa có mã nhưng vẫn đáng giữ trong kho. Hai ý bổ sung cho bộ kiểm tra: dùng mô hình Base làm người chấm ([BaseCal](https://aclanthology.org/2026.acl-long.234.pdf)), và cắm đáp án rồi nhìn trước một hai bước ([Ripple-Pivot](https://arxiv.org/html/2608.11742)). Cả hai chỉ đáng thử nếu vượt AUC của B8. Ba ý nhắm tới đa dạng: đẩy nhau trên câu trả lời dự đoán cho chat ([SPELL](https://arxiv.org/html/2410.06025v2)), chia vị trí rẽ nhánh không lặp cho văn bản dài, và coi mỗi đáp án là một dòng hạt được lấy mẫu lại ([LP-SMC](https://arxiv.org/html/2610.25932)). Ý cuối là luật tối ưu dạng đóng cho các lượt độc lập. Nó cần một tập nhỏ có nhãn, nên trái với nguyên tắc không dùng nhãn khi giải mã.

## Kết luận

Câu hỏi ban đầu là cải tiến M3 sao cho khớp insight. Câu trả lời sau khi đo gồm hai phần tách nhau. Trong phạm vi "chỉ đổi thứ tự", M3 trên câu trả lời ngắn đã gần chạm giới hạn của những gì chúng ta đo được, và công sức nên dồn sang văn bản dài. Muốn tiến tiếp trên câu trả lời ngắn, M3 phải nhận thêm một nguồn thông tin. Nguồn rẻ nhất đang có là hỏi lại chính mô hình ở đúng một vị trí.

Vì vậy việc cần làm trước cả thí nghiệm kế tiếp là một thỏa thuận trong nhóm: có chấp nhận đổi luật của một token và thêm khoảng 3–4% số dòng ngắn hay không. Nếu không, bài còn lại là một bài phân tích về token dừng và giới hạn của việc đổi thứ tự, vẫn viết được nhưng yếu hơn. Nếu có, kết quả ở prompt chat, trên Dream và trên câu hỏi mới sẽ quyết định V1 là một method hay chỉ là một quan sát hay trên 50 câu.
