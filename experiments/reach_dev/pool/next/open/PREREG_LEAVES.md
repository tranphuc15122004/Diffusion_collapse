# TWIG giữ nhánh dở: tiêu chí ghi trước khi có kết quả (30/12/2026, trước lần chạy đầu)

**Câu hỏi:** một luật duy nhất, q tỉ lệ với p x odds trên mọi lá của cây, kể cả lá chưa viết xong, có làm được cả câu ngắn lẫn câu dài không?

**Dữ liệu, chỉ là câu phát triển đã công bố:**
- Câu ngắn: QAMPARI dev (626 câu, đã mở). Đáp án ở lại máy Mac.
- Câu dài: 30 prompt Infinity-Chat dev (`dev_touched`) để chọn; 30 prompt khác (`fm4_subset` 10, `val_unseen` 20) chỉ để kiểm một lần, sau khi đã chọn.
- Không đọc câu hay kết quả của tập test nào.

**Các bản được so:**
- `cu`: TWIG đang khóa (chỉ lá đã xong, 16 ô).
- `la16`: mọi lá, 16 ô, p x odds.
- `laN`: mọi lá, đọc trên đúng canvas của bộ giải mã (64 ô câu ngắn, 128 ô câu dài), p x odds.
- `laN_p`: như `laN` nhưng không có bước tự kiểm.
- Mốc: Det, EGI, SCOUT.

**Câu ngắn, đạt khi đủ cả ba** (trung bình trên các câu đã chạy, tính đúng theo q; lá dở được điền bằng hai lần đọc):
1. Trung bình hai mô hình: Acc và số đáp án đúng khác nhau không thấp hơn `cu`.
2. Không mô hình nào mất quá 1 điểm Acc hoặc 0,02 đáp án so với `cu`.
3. Cả hai mô hình cao hơn SCOUT ở cả hai số đo.

**Câu dài, đạt khi đủ cả ba** (hai seed, tám bản nháp, SVP với BGE-M3):
1. SVP cao hơn EGI ở cả hai mô hình.
2. SVP trung bình hai mô hình không thấp hơn SCOUT.
3. Tỉ lệ cặp dùng được không thấp hơn SCOUT quá 0,03 ở mô hình nào.

**Chọn:** bản đạt cả hai phần. Nếu nhiều bản đạt, lấy bản đơn giản hơn. Nếu không bản nào đạt thì ghi rõ là trượt, rồi mới nghĩ cách khác; cách nghĩ ra sau khi đã xem số phải được ghi là nghĩ ra sau.

**Kiểm:** 30 prompt dài còn lại, một lần, cùng ba điều kiện của câu dài. Câu ngắn mới thì phải chờ bộ câu chưa đọc.

## Bổ sung 1 (30/12, 08:00), nghĩ ra SAU khi xem một phần số

**Đã thấy:** 35 câu ngắn của LLaDA (16 ô): giữ nhánh dở làm Acc giảm từ 10,34 xuống 6,44. Sáu cây đầu của câu hỏi mở đọc trên 128 ô: phần đáp án viết xong chiếm 0,000 tới 0,002.

**Bản thêm, `hai`:** cây đọc trên đúng canvas của bộ giải mã. Nếu phần lớn các mở đầu kết thúc trong 12 token (phép thử có sẵn của SCOUT, không thêm hằng số), lá là các đáp án đã viết xong như bản đang khóa; nếu không, lá là các nhánh, tức `laN`. Luật p x odds không đổi.

- Câu dài: `hai` trùng `laN`, giữ ba điều kiện đã ghi.
- Câu ngắn: so `cu` đọc trên 64 ô với `cu` đọc trên 16 ô, cùng ba điều kiện đã ghi, 250 câu mỗi mô hình.
- Vì nghĩ ra sau, bản này chỉ được coi là đúng khi qua lần kiểm trên 30 prompt dài chưa dùng.

## Bổ sung 2 (30/12, khoảng 08:23), nghĩ ra SAU khi xem 10 câu dài và 44 câu ngắn của LLaDA; Dream chưa có số

**Đã thấy (LLaDA):** câu dài, SVP: `laN_p` 0,236, SCOUT 0,223, `laN` 0,206, EGI 0,195. Câu ngắn: đọc trên 64 ô kém hơn 16 ô (Acc 9,68 so với 10,54).

**Bản ứng viên, `mo`:** phép thử có sẵn của SCOUT chia yêu cầu. Câu ngắn: đúng TWIG đang khóa, không đổi gì. Câu dài: lá là các nhánh của cây đọc trên canvas của bộ giải mã, q tỉ lệ với p. Không tự kiểm, vì chưa có câu trả lời hoàn chỉnh để kiểm; điều này trùng với quy tắc SCOUT đã dùng.

**Hai cách cắt, chọn trên 30 prompt phát triển:** 128 nhánh khả dĩ nhất (`laN_p`) hay mọi nhánh (`tatca`). Lấy `tatca` nếu SVP trung bình hai mô hình của nó không thấp hơn, vì ít hằng số hơn.

**Ba điều kiện của câu dài giữ nguyên.** Bản được chọn mới được kiểm một lần trên 30 prompt chưa dùng, so với SCOUT và EGI, một seed; báo cả khi trượt.

**Sửa số câu kiểm (30/12, khoảng 08:24, trước khi chạy phần kiểm):** nhóm `fm4_subset` không phải câu riêng mà nằm trong các nhóm khác, nên phần chưa dùng chỉ có 20 prompt `val_unseen`, không phải 30. Để bù, phần kiểm chạy hai seed.

## Bổ sung 3 (30/12, khoảng 08:28): chia câu ngắn và câu dài mà không cần nhãn

**Đã thấy:** trên 15 câu hỏi mở đầu tiên (LLaDA), phép thử của SCOUT chỉ gọi đúng 10. Nó đọc trên 16 ô, nên mô hình ép câu dài kết thúc sớm.

**Phép thử thay thế:** đọc trên canvas thật; điền nốt các nhánh bằng hai lần đọc song song; nếu hơn nửa xác suất nằm ở các câu kết thúc trong 12 token thì là câu ngắn. Quy tắc quá bán và số 12 giữ như cũ.

**Đo (`g1`):** 30 câu hỏi mở và 150 câu QAMPARI phát triển, cùng canvas 128 ô, 16 nhánh khả dĩ nhất, hai mô hình. Dùng được nếu gọi đúng ít nhất 90% ở từng loại, từng mô hình; nếu không thì phải tìm cách khác. Loại câu chỉ dùng để chấm phép thử, không đưa vào mô hình.

## Bổ sung 4 (30/12, khoảng 08:35): phương pháp đầy đủ, `mo`

**Đã thấy (LLaDA, 25 câu mở):** phép thử mới gọi dài 22 câu. Ba câu nó gọi ngắn thật sự đòi câu trả lời ngắn (tiêu đề một dòng, "ba từ"). Theo nhãn bộ dữ liệu là 88%, dưới mức 90% đã đặt; mình ghi nguyên con số đó, và báo thêm số đếm sau khi đọc từng câu.

**`mo`:** phép thử mới; câu ngắn thì đúng TWIG đang khóa (cây 16 ô, đáp án viết xong, p x odds); câu dài thì mọi nhánh, q tỉ lệ với p. Phần kiểm trên 20 prompt chưa dùng chạy đúng `mo`, SCOUT và EGI, hai seed.

**Rút bớt để kịp máy (khoảng 08:35, Dream chưa có số ngoài một câu):** Dream chỉ chạy `mo`, SCOUT và EGI; `laN` và `laN_p` chỉ có ở LLaDA. Việc chọn giữa 128 nhánh và mọi nhánh dựa vào LLaDA.

## Bổ sung 5 (30/12, khoảng 08:42): bỏ bộ chọn ngắn/dài, một luật duy nhất, `san`

**Người dùng quyết định:** không dùng bộ chọn ngắn/dài; phương pháp phải thống nhất; chấp nhận chạy lại toàn bộ câu ngắn. `mo`, `hai` và phép đo `g1` dừng ở đây.

**Luật:** cây đọc trên canvas của bộ giải mã; mọi nhánh là lá; q tỉ lệ với p x odds. Lá đã viết xong nhận odds của câu tự kiểm. Lá chưa viết xong thì chưa có gì để kiểm, nên nhận mức thấp nhất mà TWIG vốn cho phép (log odds -6,9, hằng số đã có). Bốc trúng lá đã xong thì đó là câu trả lời; trúng lá chưa xong thì mô hình viết tiếp.

**Nghĩ ra SAU khi xem số của LLaDA, đã tính lại trên số có sẵn:** 84 câu ngắn, 64 ô: Acc 7,63 và 0,231 đáp án; cùng canvas mà bỏ hẳn nhánh dở: 7,70 và 0,231; TWIG đang khóa trên 16 ô: 8,52 và 0,241 (chênh Acc -0,89 [-1,74; -0,19]); SCOUT 5,73 và 0,190. Trên 18 câu mở đã có số, mẩu đã viết xong chỉ chiếm nhiều nhất 0,108 của q. Dream chưa có số nào.

**Điều kiện:** ba điều kiện của câu ngắn và ba điều kiện của câu dài ở trên giữ nguyên, cho `san`. Câu ngắn: LLaDA 250 câu, Dream 150 câu. Câu dài: 30 prompt phát triển, một seed. Sau đó mới kiểm một lần trên 20 prompt chưa dùng, hai seed.

## Bổ sung 6 (30/12, khoảng 09:15): bước tự kiểm, bốn cách khác

**Đã thấy:** trên 581 | 605 cây của câu phát triển, chỉ 23,8% | 27,9% cây có đáp án đúng. Với luật p x odds, Acc là 7,8 | 10,3; nếu tự kiểm hoàn hảo sẽ là 23,8 | 27,9. Tự kiểm xếp đúng 72% | 80% số cặp đúng/sai. Vậy chỗ còn cải thiện được là bước tự kiểm.

**Thử, thay odds trong p x odds (lá chưa xong không liên quan):** K1 bản đang dùng (từng đáp án một); K2 cả danh sách trong một canvas, mọi dấu Yes/No bị che cùng lúc, đọc xuôi và ngược rồi lấy trung bình; K3 trung bình K1 và K2; K4 = K1 trừ log odds của chính đáp án khi câu hỏi bị thay bằng câu trung tính; K5 trung bình K1 và phép kiểm dạng hội thoại.

**Cách đo:** cây đã lưu (16 ô). Cây không có đáp án đúng thì mọi luật đều được 0, nên chỉ đọc những cây có đáp án đúng; điều này chỉ tiết kiệm máy, không đổi kết quả. Đáp án ở lại trên máy Mac.

**Nhận:** ở cả hai mô hình, Acc và số đáp án đều không giảm, và trung bình hai mô hình tăng ít nhất 0,5 Acc; dấu của mức tăng phải giống nhau ở nửa A và nửa B. Nếu không có cách nào đạt thì giữ K1 và ngừng tìm cách tự kiểm.

**Kết quả bổ sung 6 (30/12, khoảng 09:22):** Dream đủ 166 cây, LLaDA mới 95/138 cây. Chênh lệch so với K1, quy về mọi cây, Acc và số đáp án, LLaDA | Dream: K2 +0,69 và -0,010 | +0,70 và -0,047; K3 +0,47 và -0,002 | +0,65 và -0,020; K4 -0,11 và -0,007 | -0,45 và -0,012; K5 +0,22 và +0,002 | -0,01 và -0,002. Không cách nào đạt, vì Dream đều mất đáp án. Thử thêm sau khi xem số (dùng P(Yes) thay odds, và trung bình cả ba phép kiểm): cũng không đạt. **Giữ K1, ngừng tìm cách tự kiểm.**

**Đủ 138 cây của LLaDA (30/12, khoảng 09:30):** Acc và số đáp án so với K1: K2 +0.83 và -0.019; K3 +0.58 và -0.005; K4 -0.25 và -0.010; K5 +0.19 và +0.003. Kết luận không đổi. Thời gian trên L4 (LLaDA, 12 câu ngắn): cây 4,40 giây, tự kiểm từng đáp án 0,78 giây, cả danh sách 0,32 giây.

## Bổ sung 7 (30/12, khoảng 09:35): cây đọc trên canvas ngắn hơn, chung cho mọi câu

**Lý do:** 85% thời gian của câu ngắn nằm ở cây, và thời gian tỉ lệ với số token mỗi lần đọc. Cây chỉ nhìn 12 ô đầu.

**Thử:** cùng luật `san`, cây đọc trên 16 hoặc 32 ô cho mọi câu, thay cho 64 (câu ngắn) và 128 (câu dài). Bộ giải mã viết tiếp vẫn dùng canvas đầy đủ. Đo ở 30 prompt mở và 150 câu ngắn phát triển, hai mô hình.

**Điều kiện:** (1) câu dài: phần q rơi vào mẩu đã viết xong, trung bình trên 30 prompt, không quá 0,10 ở mô hình nào (ba prompt thật sự đòi câu ngắn vẫn tính vào); (2) câu ngắn: trung bình hai mô hình, Acc và số đáp án không thấp hơn cây 64 ô, không mô hình nào mất quá 1 Acc hoặc 0,02 đáp án; (3) nếu cả 16 và 32 đạt thì lấy 16 vì nhanh hơn; (4) sau đó vẫn phải qua ba điều kiện SVP của câu dài. Không đạt thì giữ canvas của bộ giải mã.

**Tăng tốc mà kết quả không đổi (30/12, khoảng 09:32):** (a) khi dựng cây, chỉ tính lớp ra ở 12 ô cây cần: trên Dream thật, cây giống hệt từng nhánh, chênh log xác suất 0, nhanh hơn khoảng 6%. (b) Bỏ lần đọc không đổi được chữ (`lazy.py`): đối chứng trên LLaDA, vẫn đọc đủ mọi dòng nhưng chia lô làm hai, cho 7, 0 và 5 trên 8 bản nháp giống; bỏ lần đọc thừa cho 6 và 6 trên 8. Vậy chữ lệch là do làm tròn số khi đổi cỡ lô.
**Người dùng quyết định (30/12):** không đổi sang chấm cả danh sách; tối ưu dựng cây, kết quả không được giảm.
**LLaDA (30/12, khoảng 09:40), mục (a):** 14 cây (9 câu ngắn, 5 câu dài) giống hệt, chênh log xác suất 0; câu ngắn 4,45 xuống 4,14 giây (6,8%), câu dài 6,96 xuống 6,66 giây (4,3%).

**Câu ngắn, LLaDA, đủ 250 câu (30/12, 09:59; chấm được 236 câu):** SCOUT 5,55 và 0,174; TWIG cũ 7,52 và 0,214; `san` 7,03 và 0,225. `san` so với TWIG cũ: Acc -0,49 [-1,11; +0,16], đáp án +0,011 [-0,006; +0,029]. So với SCOUT: Acc +1,48 [-0,18; +3,19], đáp án +0,051 [+0,009; +0,096]. Phía LLaDA đạt điều kiện (2) và (3); điều kiện (1) lấy trung bình hai mô hình nên còn chờ Dream.

**Kết quả bổ sung 7 (30/12, 10:14):** LLaDA, đủ 30 prompt mở, phần q rơi vào mẩu đã viết xong: 16 ô 0,276; 32 ô 0,183; canvas của bộ giải mã (128 ô) 0,073. Giới hạn đặt trước là 0,10, nên 16 và 32 ô đều không đạt. Dừng ở đây, không chạy Dream và không chạy nốt câu ngắn. **Cây giữ canvas của bộ giải mã.** Mức tăng tốc còn lại là mục (a) và (b), kết quả không đổi. Ở 128 ô, hai prompt (069 và 078) vẫn bốc gần như chắc chắn một mẩu viết xong.

**QUYẾT ĐỊNH của người dùng (30/12, khoảng 10:16):** "Dùng bản hiện tại luôn đi". Chốt TWIG thống nhất (`san`): một luật cho mọi câu, cây 112 dòng đọc trên canvas của bộ giải mã, tự kiểm từng đáp án (K1), nhánh chưa xong ở mức sàn -6,9; kèm hai cách tăng tốc (a) và (b). Ngừng tối ưu. Lúc chốt chưa có đủ số phát triển của Dream và câu dài; các phép đo đó chạy tiếp để tìm lỗi, không còn là điều kiện để đổi luật.
