# Kết quả thí nghiệm vị trí: vì sao là token đầu

Chạy ngày 27/12/2026 theo `PREREG_POSITION.md`: 3.530 ô, đủ theo kế hoạch, không ô nào lỗi. Số của mức 1 được mở lúc 23:11 cùng ngày, sau khi partner đồng ý việc thêm các bản `hot`. Các bản ở đây chỉ để giải thích và đối chứng, OpenFirst không đổi.

#Ans là số đáp án đúng khác nhau trong 8 bản nháp. Trong ngoặc vuông là khoảng tin cậy 95% theo câu. Mọi số ở mức 1 và mức 2 đã tính lại bằng một bản mã khác (`acl2027_paper/tools/check_position_level1.py`, `check_position.py`).

## Trả lời ngắn

1. Độ đa dạng do chỗ các đáp án tách nhau quyết định. Token đầu quan trọng vì câu trả lời ngắn gần như luôn tách nhau ở đó: trên tập test là 98% số cặp đáp án.
2. Bộ tự chấm dùng được cả ở ô mà EGI chọn, và nâng Acc của EGI thêm 11 và 18 điểm. Chưa thấy token đầu là chỗ tốt hơn ô đó.
3. Thứ tự theo độ tin mất nhiều đáp án nhất ở bước cuối cùng.

## Mức 1: đứng đầu, hay là chỗ đáp án tách nhau

40 câu của partner, 2 seed (909, 1010). Chỗ tách tính từ danh sách đáp án, theo tokenizer của từng mô hình, không nhìn bản nháp. "Làm phẳng token k" là viết từ trái sang phải và chỉ lấy token thứ k từ p^(1/4) của tối đa 8 lựa chọn.

**So sánh chính đã đăng ký** (số đáp án đúng khác nhau, so với thứ tự trái sang phải)

| Mô hình | Câu | Làm phẳng đúng chỗ tách | Làm phẳng chỗ khác | Hiệu |
|---|---|---:|---:|---:|
| LLaDA | 19 câu tách ở token 2 đến 4 | +1,13 [0,68; 1,61] | token 1: −0,32 [−0,68; −0,03] | **+1,45 [0,95; 1,97]** |
| LLaDA | 20 câu tách ở token 1 | +0,55 [0,28; 0,82] | token 2 đến 4: +0,03 [−0,07; 0,12] | **+0,53 [0,25; 0,81]** |
| Dream | 18 câu tách ở token 2 đến 4 | +1,42 [1,06; 1,81] | token 1: −0,17 [−0,39; 0,06] | **+1,58 [1,19; 2,00]** |
| Dream | 20 câu tách ở token 1 | +0,40 [0,15; 0,65] | token 2 đến 4: −0,01 [−0,11; 0,08] | **+0,41 [0,18; 0,65]** |

Cả bốn hiệu có cận dưới trên 0. Theo quy tắc đã ghi trước, bài viết: chỗ các đáp án tách nhau mới quyết định độ đa dạng, và với câu trả lời ngắn, chỗ đó gần như luôn là token đầu. Ở các câu tách muộn, hiệu dương ở 16 trên 19 câu (LLaDA) và 18 trên 18 câu (Dream), không câu nào âm. Từng seed riêng cũng cho cùng chiều.

**LLaDA**. Ba cột đầu: 20 câu tách ở token 2 trở đi. Ba cột sau: 20 câu tách ở token 1.

| Bản | Acc | #Ans | #Ans hơn thứ tự trái sang phải | Acc | #Ans | #Ans hơn thứ tự trái sang phải |
|---|---:|---:|---:|---:|---:|---:|
| thứ tự trái sang phải, T=0,6 | 93,8 | 1,82 |  | 65,0 | 1,60 |  |
| làm phẳng token 1 | 69,1 | 1,52 | −0,30 [−0,65; −0,03] | 54,4 | 2,15 | +0,55 [0,28; 0,82] |
| làm phẳng token 2 | 88,1 | 2,48 | +0,65 [0,33; 1,02] | 61,9 | 1,68 | +0,07 [−0,03; 0,20] |
| làm phẳng token 3 | 91,9 | 1,98 | +0,15 [−0,03; 0,40] | 58,4 | 1,62 | +0,03 [−0,17; 0,28] |
| làm phẳng token 4 | 92,2 | 2,12 | +0,30 [0,00; 0,78] | 62,5 | 1,57 | −0,03 [−0,17; 0,12] |
| OpenFirst | 94,4 | 1,77 | −0,05 [−0,25; 0,15] | 62,8 | 1,70 | +0,10 [−0,23; 0,40] |
| Det | 87,8 | 1,27 | −0,55 [−0,97; −0,17] | 63,4 | 1,12 | −0,47 [−0,80; −0,15] |
| EGI | 79,1 | 2,10 | +0,28 [−0,12; 0,68] | 43,4 | 1,48 | −0,12 [−0,47; 0,23] |
| EGI + tự chấm | 80,0 | 2,15 | +0,33 [−0,10; 0,78] | 60,9 | 1,57 | −0,03 [−0,42; 0,35] |

**Dream**. Ba cột đầu: 20 câu tách ở token 2 trở đi. Ba cột sau: 20 câu tách ở token 1.

| Bản | Acc | #Ans | #Ans hơn thứ tự trái sang phải | Acc | #Ans | #Ans hơn thứ tự trái sang phải |
|---|---:|---:|---:|---:|---:|---:|
| thứ tự trái sang phải, T=0,6 | 96,9 | 1,82 |  | 63,4 | 1,90 |  |
| làm phẳng token 1 | 66,2 | 1,68 | −0,15 [−0,35; 0,05] | 50,6 | 2,30 | +0,40 [0,15; 0,65] |
| làm phẳng token 2 | 89,7 | 2,65 | +0,82 [0,45; 1,23] | 58,8 | 1,95 | +0,05 [−0,17; 0,28] |
| làm phẳng token 3 | 93,8 | 2,12 | +0,30 [0,00; 0,68] | 63,1 | 1,93 | +0,03 [−0,05; 0,10] |
| làm phẳng token 4 | 95,3 | 2,00 | +0,17 [0,00; 0,45] | 60,6 | 1,80 | −0,10 [−0,23; 0,00] |
| OpenFirst | 98,4 | 1,85 | +0,03 [−0,20; 0,28] | 70,3 | 2,40 | +0,50 [−0,05; 0,97] |
| Det | 86,9 | 1,27 | −0,55 [−0,88; −0,25] | 40,6 | 0,72 | −1,18 [−1,80; −0,62] |
| EGI | 69,7 | 1,73 | −0,10 [−0,50; 0,30] | 35,6 | 1,52 | −0,38 [−0,95; 0,17] |
| EGI + tự chấm | 89,1 | 2,17 | +0,35 [−0,12; 0,88] | 54,4 | 1,88 | −0,03 [−0,57; 0,55] |

Những điều phải ghi kèm:

- **OpenFirst không giúp khi đáp án tách nhau muộn**, đúng như đã dự liệu, vì nó chỉ đổi token đầu: −0,05 và +0,03 đáp án so với viết từ trái sang phải. Làm phẳng đúng chỗ tách tìm được 3,00 (LLaDA) và 3,31 (Dream) đáp án, OpenFirst 1,82 và 1,92, đổi lại Acc thấp hơn 9,5 và 13,5 điểm. Chỗ tách ở đây lấy từ đáp án, nên đó là mức có thể đạt, chưa phải một phương pháp.
- **"EGI + tự chấm" tìm được nhiều đáp án hơn OpenFirst ở nửa tách muộn trên LLaDA**: +0,38 [0,03; 0,75], với Acc thấp hơn 14,4 điểm [7,2; 22,5]. Trên Dream chưa rõ: +0,33 [−0,23; 0,93]. EGI nguyên bản so với OpenFirst ở nửa này cũng chưa rõ: +0,33 [−0,07; 0,72] và −0,12 [−0,57; 0,30].
- **Gộp cả 40 câu, OpenFirst chính xác hơn "EGI + tự chấm"** 8,1 điểm [1,6; 14,8] và 12,7 điểm [6,9; 18,8], số đáp án ngang nhau (−0,12 [−0,39; 0,15] và +0,10 [−0,30; 0,47]). Hai bản khác nhau cả ở chỗ đặt bộ tự chấm lẫn ở thứ tự viết phần sau, nên chưa tách được phần nào do chỗ đặt.
- **Gộp cả 40 câu, OpenFirst chưa hơn rõ so với chỉ viết token đầu trước ở T = 0,6**: +0,03 [−0,16; 0,21] đáp án (LLaDA) và +0,26 [−0,04; 0,55] (Dream). So với Det thì hơn: +0,54 [0,31; 0,76] và +1,12 [0,81; 1,45]. So với EGI, Acc cao hơn 17,3 và 31,7 điểm, số đáp án ngang trên LLaDA (−0,05 [−0,34; 0,23]) và nhiều hơn trên Dream (+0,50 [0,15; 0,86]). Gần như mọi đáp án của 40 câu này có từ hai từ trở lên, loại mà trên tập test OpenFirst cũng tăng ít.

## Mức 2: cùng danh sách và cùng bộ tự chấm, đặt ở token đầu hay ở ô mà EGI chọn

"EGI + tự chấm" lấy token đầu tiên mà EGI ghi từ công thức của OpenFirst, các bước sau là code gốc của EGI. Năm seed.

**LLaDA**

| Bản | Seed | Acc | Recall@8 | #Ans |
|---|---:|---:|---:|---:|
| Det | 5 | 59,34 | 7,20 | 1,06 |
| EGI | 5 | 53,92 | 11,72 | 1,80 |
| EGI + tự chấm | 5 | 65,13 | 11,47 | 1,84 |
| token đầu của OpenFirst, phần sau theo Det | 5 | 62,71 | 11,13 | 1,84 |
| OpenFirst | 5 | 63,50 | 12,08 | 1,87 |

| Hiệu | Seed chung | Acc | Recall@8 | #Ans |
|---|---:|---:|---:|---:|
| EGI + tự chấm trừ EGI | 5 | +11,21 [6,08; 16,61] | −0,24 [−2,29; 1,70] | +0,05 [−0,10; 0,19] |
| EGI + tự chấm trừ token đầu của OpenFirst, phần sau theo Det | 5 | +2,42 [−1,21; 6,29] | +0,34 [−1,17; 1,99] | +0,00 [−0,10; 0,11] |
| EGI + tự chấm trừ OpenFirst | 5 | +1,63 [−1,79; 5,18] | −0,61 [−2,63; 1,33] | −0,02 [−0,13; 0,09] |

**Dream**

| Bản | Seed | Acc | Recall@8 | #Ans |
|---|---:|---:|---:|---:|
| Det | 5 | 51,24 | 6,45 | 0,99 |
| EGI | 5 | 46,89 | 11,86 | 1,84 |
| EGI + tự chấm | 5 | 64,63 | 13,70 | 2,10 |
| token đầu của OpenFirst, phần sau theo Det | 5 | 66,50 | 14,01 | 2,21 |
| OpenFirst | 5 | 67,84 | 14,48 | 2,27 |

| Hiệu | Seed chung | Acc | Recall@8 | #Ans |
|---|---:|---:|---:|---:|
| EGI + tự chấm trừ EGI | 5 | +17,74 [13,39; 22,34] | +1,84 [0,58; 3,10] | +0,27 [0,13; 0,41] |
| EGI + tự chấm trừ token đầu của OpenFirst, phần sau theo Det | 5 | −1,87 [−4,89; 1,13] | −0,31 [−0,98; 0,34] | −0,11 [−0,24; 0,02] |
| EGI + tự chấm trừ OpenFirst | 5 | −3,21 [−6,68; 0,18] | −0,78 [−1,64; 0,02] | −0,17 [−0,30; −0,03] |

Đọc theo quy tắc đã ghi trước khi chạy:

- Bộ tự chấm nâng Acc của EGI thêm 11,2 điểm (LLaDA) và 17,7 điểm (Dream). Số đáp án đúng khác nhau không thấy giảm: +0,05 [−0,10; 0,19] và +0,27 [0,13; 0,41].
- Đặt ở ô của EGI hay ở token đầu thì cả ba số đo đều không phân biệt được, ở cả hai mô hình. Vì vậy bài không được nói rằng token đầu là chỗ tốt hơn ô có entropy cao nhất.
- So với OpenFirst đầy đủ, LLaDA không phân biệt được. Trên Dream, OpenFirst nhiều hơn 0,17 đáp án [0,03; 0,30].

Không phân biệt được chưa có nghĩa là bằng nhau. Ở 52% (LLaDA) và 54% (Dream) số câu, ô mà EGI chọn chính là token đầu, nên hai bản gần như là một. Ở các câu còn lại, hiệu của Acc là +4,5 [−2,8; 12,0] và −1,9 [−7,7; 3,9], khoảng còn rộng (phần chia này làm sau khi có số).

## Mức 3: số đáp án đúng khác nhau giảm từ bước nào

Thứ tự theo độ tin, chỉ đặt tay bước ghi token đầu. Hai seed. Bước 28, 30, 31 là số mới. Phần này chỉ mô tả.

| Bước ghi token đầu | 1 | 4 | 8 | 16 | 24 | 28 | 30 | 31 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaDA, #Ans | 1,43 | 1,43 | 1,48 | 1,43 | 1,43 | 1,41 | 1,36 | 1,28 | 1,06 |
| Dream, #Ans | 1,53 | 1,54 | 1,46 | 1,54 | 1,49 | 1,40 | 1,40 | 1,39 | 0,98 |

- Ghi token đầu sớm hơn đúng một bước (31 thay vì 32) đã giữ được 61% [33; 102] (LLaDA) và 75% [50; 107] (Dream) phần tăng của bước 1 so với bước 32.
- Ở bước 31, trung bình 60 (LLaDA) và 59 (Dream) trong 64 ô đã viết trước token đầu. Token thứ hai vẫn còn trống ở 54% và 73% số bản nháp.

## Bài cần sửa gì

1. Đổi cách nói "token đầu quyết định" thành "token nơi các đáp án tách nhau quyết định, với câu ngắn là token đầu", kèm bảng của mức 1. Tên bài vẫn dùng được, tóm tắt phải có điều kiện "câu trả lời ngắn".
2. Thêm bản "EGI + tự chấm" vào bảng từng bước, và nói rõ công thức này cũng dùng được ở ô mà EGI chọn.
3. Câu "after the end-of-text tokens behind it have narrowed the choice" (tóm tắt, mở đầu, mục 3.1) nhấn sai chỗ. Khi hơn 50 ô đã viết xong, phần lớn sự đa dạng vẫn còn. Nó mất nhiều nhất ở bước cuối, khi các ô ngay sau token đầu đã viết.
4. Hình can thiệp theo bước thêm ba điểm 28, 30, 31.
5. Phần giới hạn thêm: OpenFirst chỉ đổi token đầu, nên không giúp khi các đáp án có chung phần mở đầu.

## Giới hạn

- Số câu ít: 18 và 19 câu ở nhóm tách muộn, 20 câu ở nhóm tách sớm.
- 40 câu này do partner soạn cho đúng mục đích này. Chưa có ghi chép nào cho biết có người đã soát lại đáp án.
- Ở nhóm tách muộn, câu hỏi thường nêu sẵn từ đầu tiên (ví dụ tên bang bắt đầu bằng "New"), nên làm phẳng token 1 dễ làm hỏng câu trả lời: Acc còn 69% và 66%.
