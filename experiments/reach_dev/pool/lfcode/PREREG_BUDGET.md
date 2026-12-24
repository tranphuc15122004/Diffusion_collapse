# Bản cải tiến `budget` của LFstart2 có phần mở đầu: khoá trước khi mở tập test

Viết 2026-12-24 01:25, trước khi ô test đầu tiên được chạy. Người dùng đã cho phép chạy tập test để so với baseline (tối 2026-12-24).

## Phương pháp (budget.py)
Tám bản nháp là một ngân sách, chia dần theo văn bản. Ở vị trí trống trái nhất L:
1. Lựa chọn: 8 từ có khả năng nhất trong nucleus của chính mô hình (nhiệt độ 1, top-p .95).
2. Mỗi lựa chọn được điền tiếp bằng 2 lượt tham lam trên 16 ô che. Điểm = .4001 ln p + .3473 logit(Yes cho phần đã có) + .2173 logit(Yes cho cả câu trả lời điền thử).
3. Mọi lựa chọn kém lựa chọn tốt nhất không quá 1,2 điểm đều được một bản nháp. Số bản nháp còn lại dồn cho lựa chọn tốt nhất, rồi lặp lại ở từ sau.
4. Một bản nháp đứng một mình, hoặc văn bản đã kết thúc, thì LFstart2 chạy tiếp như cũ. Từ dừng giữ nguyên xác suất của bộ lấy mẫu gốc.

Trọng số và ngưỡng được khớp trên 235 câu đã mở (newq và 120 câu đầu của newq2, hai prompt, chỉ LLaDA) rồi dùng nguyên cho Dream. Ngưỡng = mức phân tán lớn nhất mà Acc phát lại không thấp hơn luật từ đầu của LFstart2 ở cả bốn ô (bộ câu × prompt).
Lịch sử: dạng đầu tiên so tỉ lệ xác suất đúng (≥ .8 lần lựa chọn tốt nhất). Trên 30 prompt mở dev nó chỉ mở 1,9 từ đầu khác nhau (bản `open` 3,6), nên được thay bằng dạng khoảng cách (4,3) trước khi chạy thật.

## Cổng trước khi mở test
`budget` chỉ được thấy câu test nếu trên 120 câu đã mở nó kém LFstart2 không quá 1 điểm Acc và có thêm ít nhất .2 đáp án đúng khác nhau mỗi câu. Xét riêng cho LLaDA (2 prompt) và Dream (chat). Trượt cổng thì chỉ `open` được chạy test.
Bản chính là `budget` nếu qua cổng trên LLaDA, ngược lại là `open`. Cả hai đều được báo cáo.

## Chạy test, một lần, không chỉnh gì sau đó
- CoverageQA test_unseen 95 câu, prompt chat, seed 404 và 505, 8 bản nháp, 64 token, 32 bước. LLaDA: budget, open, m3; các ô lfstart2, egi_paper, tlc_off32, det lấy từ lượt test ngày 2026-12-23 (seed 404, 505, 9191, 9292). Dream: budget, open, lfstart2, m3, egi_paper.
- InfChat test_unseen 50 prompt, chat, seed 404 và 505, 128 token, 64 bước, cả hai mô hình: budget, open, m3, egi_paper.
- Bảy baseline chính thức khác: chỉ so với trung bình trong bảng Phase C của partner, không có khoảng tin cậy theo cặp.

## Tiêu chí (bootstrap theo câu, 20.000 lần, khoảng 95%)
| Mã | Điều kiện cho bản chính, xét riêng từng mô hình |
|---|---|
| T1 | Recall@8 cao hơn từng baseline chạy cùng câu (egi_paper, m3, và với LLaDA thêm tlc_off32, det), cận dưới > 0 |
| T2 | Cận dưới của hiệu Acc so với m3 và det ≥ −3 (biên A3 của partner) |
| T3 | Acc cao hơn egi_paper, cận dưới > 0 |
| T4 | SVP trên InfChat cao hơn egi_paper và m3, cận dưới > 0 |
| T5 | Trung bình Recall@8 và SVP cao hơn cả tám baseline trong bảng Phase C của partner |
| T6 | Lặp 4-gram < .02 trên InfChat |

## Mã khoá (sha256, 12 ký tự đầu)
budget.py 5049d2410cb4, run_night.py d65300f6f567, budget_weights.json 025e51294b0c, opening.py 81f817ca0017, run_open_dream.py e2e5ca21c210, gate_lfstart2.jsonl ba5be3469211, gate_lfstart2_dream.jsonl 90aac7c1f719

## Nhật ký sau khi khoá
- 01:44: cổng LLaDA **qua**: trên 240 ô (120 câu × 2 prompt), `budget` hơn LFstart2 3,85 điểm Acc và có thêm ,621 đáp án đúng khác nhau mỗi câu. `budget` là bản chính.
- 01:45: lượt test dừng trước ô đầu tiên vì bộ nạp dữ liệu khoá test_unseen và `run_night.py` chưa truyền `allow_test_unseen=True`. Chỉ thêm đúng tham số đó (mã mới ca6f0650cd95); phương pháp, trọng số, tiêu chí giữ nguyên, chưa có ô test nào được sinh hay đọc trước lúc sửa.
- Kiểm tra trùng: không câu test nào trùng nguyên văn với 298 câu dev và câu mới. Ba câu có cùng nội dung (covqa_016 chu kỳ 4, covqa_018 lanthanide, covqa_019 actinide), nên báo cáo thêm bản bỏ ba câu này.
- 01:46: một người dùng khác vào GPU0 đúng lúc chương trình khởi động lại; họ tự xong lúc 01:47, không can thiệp. Bộ chạy được sửa để giữ chỗ bộ nhớ ngay khi khởi động (mã mới b90b408d3073), không đổi gì về cách sinh. Các ô LLaDA CoverageQA test được sinh bằng mã ca6f0650cd95.
- 01:55 đến 02:02: thêm phần chạy sau tập test chính (mã mới 8ed0320025ba, budget.py và trọng số không đổi). Các phần này chỉ mô tả, không có tiêu chí:
  - 24 prompt trả lời ngắn (seed 101, 202), `budget` và m3, cả hai mô hình: xem câu trả lời có theo yêu cầu ngắn không. Bộ short30 của partner không có trong repo nên không chạy được.
  - Kiểm tra insight "dấu kết thúc sát đầu câu làm token đầu hết lựa chọn" trên Dream và trên prompt chat, 50 câu dev của `headlog` và `wall`: đặt tay dấu kết thúc lên canvas trống (nhánh `hand`, không giải mã), và ghi số lựa chọn của token đầu trước mỗi bước của Det và LFstart2 (nhánh `log_det`, `log_lfstart2`).
- 02:39, trước khi có ô InfChat test nào: trên 30 prompt mở DEV (LLaDA, 1 seed), SVP của `budget` là ,1890; `open` ,2084; tlc10 ,1637; lfstart2 ,1590; m3 ,1566; EGI ,1646 (bảng DEV của partner). Theo cặp, `budget` − m3 = +,0205 [−,0021; ,0428], `budget` − `open` = −,0180 [−,0485; ,0101]. Dự đoán: `open` đạt T4; `budget` ở ranh giới của T4.
- 02:41: cổng Dream **qua**: trên 120 câu đã mở (chat), `budget` hơn LFstart2 6,67 điểm Acc và có thêm ,692 đáp án đúng khác nhau mỗi câu. Bản chính trên Dream là `budget`. Trọng số lấy nguyên từ LLaDA.
  Acc / Recall / đáp án đúng trên 120 câu dev này: budget 92,19 / 29,35 / 2,93; open 85,00 / 33,17 / 3,28; lfstart2 85,52 / 22,49 / 2,24; tlc_off32 85,31 / 23,06 / 2,25; m3 81,98 / 22,12 / 2,18; egi_paper 67,40 / 25,92 / 2,48; det 43,54 / 10,55 / ,97. `budget` − EGI: Acc +24,79 [20,31; 29,27], Recall +3,43 [,23; 6,67], cùng số lượt đúng −,11 [−,32; ,10].
- 04:32 (mã mới 82582bf75c08, budget.py và trọng số không đổi): thêm nhánh `list8` vào cuối `dream_b` và đầu `llada_c`, chỉ trên 120 câu dev đã mở. Đây là cách làm đơn giản nhất thay cho 8 bản nháp: hỏi thẳng 8 đáp án khác nhau trong một lượt tham lam (64 token, 64 bước, một hàng). Lý do: bản trước đã chạy nó trên 115 câu `newq` của LLaDA và Recall của nó ngang `open`, nhưng chưa so với `budget` và chưa có số trên Dream. Không chạy trên tập test. Các ô InfChat test của LLaDA được sinh bằng mã 8ed0320025ba.
- 05:10 (mã mới 307aaa394772, budget.py và trọng số không đổi): đổi thứ tự phần cuối `llada_c`. Bỏ hai chặng dùng câu dự trữ (`newopen`, `newq2rest`) vì không đủ giờ chạy hết trước 07:05, tức là mở câu mà không có kết luận. Thay bằng bản cắt `budget_nolook` trên 120 câu dev, rồi 24 prompt ngắn của `open` (tiêu chí N5). Tình trạng dự trữ: 63 câu `newq2` chưa sinh ô nào; 60 prompt `newopen` đã sinh 204/300 ô từ lượt chạy trước đêm nay, **chưa chấm và chưa ai đọc**.
- 05:06, kiểm tra phụ không khoá trước, trên prompt dev: Claude chấm mù 180 văn bản (30 prompt InfChat dev, LLaDA, 2 bản nháp ngẫu nhiên mỗi phương pháp, trộn và giấu tên, thang 1–5). `budget` 3,27; M3 3,35; EGI 3,03. `budget` trừ M3 −0,08 [−0,47; 0,32], trừ EGI +0,23 [−0,05; 0,50]. Không thấy dấu hiệu chất lượng giảm, nhưng khoảng rộng tới nửa điểm và chỉ có một người chấm là mô hình AI. Điểm lưu ở `night/blind_quality_dev.json`.

- 06:20 (mã mới 9a7177e02297, budget.py và trọng số không đổi), sau khi đọc InfChat test của Dream: T2 nêu cả m3 và det, nhưng kế hoạch chạy Dream không có det. Bổ sung `det` cho Dream trên 95 câu test × 2 seed, chạy sau khi hàng đợi đêm xong (`go_det.sh`). Đây chỉ là baseline, method không đổi. Cho đến khi có số đó, T2 của Dream chỉ được kiểm so với m3.
- 06:35 (mã mới a0b2781881dd, budget.py và trọng số không đổi): phép đo token đầu trên Dream **không lặp lại** kết quả của LLaDA (số lựa chọn không theo khoảng cách tới dấu kết thúc). Thêm phép đo `gold`, làm sau khi đã thấy kết quả đó, trên 50 câu dev, cả hai mô hình: cũng các canvas đặt tay của `hand`, nhưng đọc luật rút thật (nhiệt độ ,6, top-p ,95) và chỉ đếm từ mở đầu dẫn tới đáp án đúng. Đây là phần mô tả cho story, không phải tiêu chí của method. Chạy sau `det` của Dream.
- 07:33 (sau khi đọc det của Dream): det tự chạy có Acc 37,17, bảng Phase C của partner 50,86. Lượt baseline chính thức của partner không bật `--rank-pre-top-p` (xếp hạng vị trí sau khi cắt top-p); mọi lượt ở đây dùng `rank_apply_top_p=False` như các lượt PCD và RCD của partner. Chạy thêm `det_post` (det với đúng cấu hình đó) cho cả hai mô hình, chỉ là baseline, không đổi tiêu chí. Method không chạy lại.
- 07:37 (đo insight, ngoài tiêu chí): phép đặt tay `hand` và `gold` trên LLaDA dùng `<|endoftext|>`, trong khi giải mã thật ghi `<|eot_id|>` trước (chat 97,8–99,8%, few-shot 91–99% số bản nháp). Đo lại bằng nhánh `turn` (`<|eot_id|>` rồi `<|endoftext|>`), cả hai prompt. Dream không bị: giải mã thật ghi đúng `<|endoftext|>`.
- Ghi rõ thêm lúc 10:10: CoverageQA test_unseen đã được mở một lần ngày 2026-12-23 (HNR, LFstart2, EGI, TLC, Det trên LLaDA), trước khi `open` và `budget` được thiết kế. Số trung bình của lượt đó đã được biết; không câu nào của nó được dùng để khớp trọng số hay chọn ngưỡng. "Trước khi mở tập test" ở đầu file nghĩa là trước khi `budget` thấy câu test đầu tiên. InfChat test_unseen: chỉ biết trước số trung bình của partner.
- 07:42: người dùng chọn `budget` làm method chính của bài. Method và trọng số không đổi từ lúc khoá.
- 07:50 và 08:02 (kết quả `det_post`, 190 ô mỗi mô hình): nguyên nhân lệch ở mục 07:33 được xác nhận. Acc / Recall@8 / đáp án đúng khác nhau: Dream 51,25 / 5,88 / ,95 (partner 50,86 / 5,95 / ,99); LLaDA 59,21 / 6,68 / 1,07 (partner 60,33 / 6,61 / 1,03). `budget` trừ `det_post`: Dream Acc +13,29 [7,43; 19,47], Recall +9,02 [6,32; 12,11]; LLaDA Acc +4,74 [−,59; 10,26], Recall +7,16 [5,05; 9,51]. T1 và T2 đạt với cả hai cách chạy Det.
- 07:55 (đo insight, ngoài tiêu chí, `stop_kind.py`): trong giải mã thật, dấu gần token đầu nhất là `<|eot_id|>` ở ô 1, còn từ ô 3 trở đi là `<|endoftext|>` (few-shot 100%, chat 82–100%). Vậy `hand` và `gold` trên LLaDA chỉ sai ở ô 1 (và một phần ở ô 2), `turn` chỉ đúng ở ô 1 (và một phần ở ô 2). So cùng loại dấu, cùng câu hỏi, prompt chat: giải mã thật chia cho đặt tay bằng ,96–1,02 trên LLaDA ở mọi khoảng cách, ,98–1,16 trên Dream từ 2 đến 12 ô.

## Kết quả test
### LLaDA, CoverageQA test_unseen (đọc lần đầu 02:30, đủ 570 ô, 95 câu × 2 seed)
| Tiêu chí | `budget` (bản chính) | `open` |
|---|---|---|
| T1 Recall@8 | **ĐẠT**: hơn egi_paper 1,97 [,19; 3,67], m3 4,77 [3,35; 6,43], tlc_off32 4,21 [2,86; 5,72], det 6,33 [4,40; 8,44] | ĐẠT |
| T2 biên Acc | **ĐẠT**: so với m3 +3,88 [−,33; 8,09], so với det +3,49 [−1,45; 8,65] | TRƯỢT: so với m3 +1,78 [−2,76; 6,18], so với det +1,38 [−3,65; 6,51] |
| T3 Acc hơn EGI | **ĐẠT**: +10,00 [6,12; 14,14] | ĐẠT: +7,89 [4,21; 11,68] |

- Acc / Recall@8 / đáp án đúng khác nhau: budget 63,95 / 13,84 / 2,07; open 61,84 / 14,93 / 2,29; lfstart2 61,15 / 10,12 / 1,40; m3 60,07 / 9,08 / 1,26; tlc_off32 61,51 / 9,63 / 1,27; egi_paper 53,95 / 11,87 / 1,81; det 60,46 / 7,52 / 1,12.
- Bỏ ba câu gần trùng câu dev (còn 92 câu): không tiêu chí nào đổi (Recall hơn EGI 1,92 [,10; 3,66]).
- Chưa chứng minh được: Acc cao hơn m3, TLC, det (khoảng tin cậy còn chứa 0); ở cùng số lượt đúng, `budget` nhiều đáp án khác nhau hơn EGI (+,08 [−,04; ,20]).
- T4 đến T6 cần phần InfChat, chưa chạy xong.
- **T1 so với EGI là sát nút** (kiểm thêm 07:41): egi_paper có 4 seed như đã khoá; chỉ lấy hai seed chung 404, 505 thì hiệu Recall là 1,86 [−,02; 3,63]. Gộp hai mô hình theo câu: 2,36 [1,17; 3,58], chỉ seed chung 2,31 [1,09; 3,53].

### Dream, CoverageQA test_unseen (đọc lần đầu 03:41, đủ 950 ô, 95 câu × 2 seed)
| Tiêu chí | `budget` (bản chính) | `open` |
|---|---|---|
| T1 Recall@8 | **ĐẠT**: hơn egi_paper 2,76 [1,57; 4,03], m3 4,43 [2,27; 7,16] | ĐẠT |
| T2 biên Acc | **ĐẠT** so với m3: +3,42 [−,53; 7,50]. So với det (chạy bổ sung, đọc 07:21): +27,37 [20,59; 34,34] | TRƯỢT: so với m3 −,86 [−4,21; 2,43] |
| T3 Acc hơn EGI | **ĐẠT**: +17,11 [12,70; 21,78] | ĐẠT: +12,83 [9,47; 16,32] |

- Acc / Recall@8 / đáp án đúng khác nhau: budget 64,54 / 14,90 / 2,31; open 60,26 / 15,66 / 2,52; lfstart2 62,17 / 10,65 / 1,67; m3 61,12 / 10,47 / 1,57; egi_paper 47,43 / 12,14 / 1,85.
- Bỏ ba câu gần trùng: không tiêu chí nào đổi.
- `budget` không có Acc trung bình cao nhất trên Dream: SRD 67,37, DAEDAL 66,25 và TCT 65,00 (bảng của partner) cao hơn, nhưng Recall của ba baseline này chỉ 5,48 đến 8,92.
- Ở cùng số lượt đúng, `budget` không tách khỏi EGI (+,05 [−,08; ,17]).

### LLaDA, InfChat test_unseen (đọc lần đầu 05:03, đủ 400 ô, 50 prompt × 2 seed)
| Tiêu chí | `budget` (bản chính) | `open` |
|---|---|---|
| T4 SVP | **ĐẠT**: hơn egi_paper ,0228 [,0060; ,0408], m3 ,0240 [,0093; ,0406] | ĐẠT: ,0450 [,0248; ,0675] và ,0462 [,0272; ,0678] |
| T5 trung bình hơn cả tám baseline của partner | **ĐẠT**: Recall 13,84 (cao nhất của partner: 11,83), SVP ,1646 (cao nhất: ,1461) | ĐẠT: 14,93 và ,1868 |
| T6 lặp 4-gram < ,02 | **ĐẠT**: ,0059 | ĐẠT: ,0067 |

- SVP / số cụm khác nhau: budget ,1646 / 3,65; open ,1868 / 4,09; egi_paper ,1417 / 3,29; m3 ,1405 / 3,01. EGI tự chạy khớp bảng của partner (,1461).
- `budget` thua `open` ,0222 [,0091; ,0370] về SVP, đúng chiều dự đoán lúc 02:39. Dự đoán "`budget` ở ranh giới của T4" sai theo hướng tốt.
- **LLaDA: `budget` đạt cả sáu tiêu chí T1–T6.** `open` trượt T2.
- Độ giống nhau của văn bản được tính trên CPU (cùng mã, cùng mô hình BGE-M3, float32) vì hai card đang bận.

### Dream, InfChat test_unseen (đọc lần đầu 06:19, đủ 400 ô, 50 prompt × 2 seed)
| Tiêu chí | `budget` (bản chính) | `open` |
|---|---|---|
| T4 SVP | **ĐẠT**: hơn egi_paper ,0347 [,0161; ,0533], m3 ,0455 [,0261; ,0660] | ĐẠT: ,0444 [,0240; ,0639] và ,0551 [,0363; ,0753] |
| T5 trung bình hơn cả tám baseline của partner | **ĐẠT**: Recall 14,90 (cao nhất của partner: 12,38), SVP ,1857 (cao nhất: ,1559) | ĐẠT: 15,66 và ,1954 |
| T6 lặp 4-gram < ,02 | **ĐẠT**: ,0095 | ĐẠT: ,0111 |

- SVP / số cụm khác nhau: budget ,1857 / 4,16; open ,1954 / 4,45; egi_paper ,1510 / 3,52; m3 ,1402 / 3,26. EGI tự chạy khớp bảng của partner (,1559).
- `budget` và `open` không tách được nhau về SVP: −,0097 [−,0214; ,0016].
- **Dream: `budget` đạt cả sáu tiêu chí T1–T6** (det bổ sung lúc 07:17). `open` trượt T2.

### Ngoài tập test (mô tả, không phải tiêu chí; đọc 06:33–07:08)
- **Bỏ bước điền thử** (`budget_nolook`, 120 câu dev, LLaDA, chat, seed 1): Acc 85,31 so với 87,92 của bản đầy đủ, tức bước này thêm 2,60 điểm [,21; 4,90]; Recall không đổi (+,14 [−1,33; 1,61]).
- **24 prompt trả lời ngắn × 2 seed**, tỉ lệ tuân thủ yêu cầu: LLaDA budget 93,49, lfstart2 94,27, m3 96,88, open 88,02; budget thấp hơn m3 3,39 [,52; 6,77]. Dream budget 91,15, m3 92,97; hiệu −1,82 [−5,73; 1,56].
- **`list8`, 120 câu dev, chat**, Recall@8 / đáp án đúng khác nhau: LLaDA 26,64 / 2,64, `budget` hơn 2,26 [−2,47; 7,02] / ,19 [−,27; ,65]; Dream 12,77 / 1,27, `budget` hơn 16,57 [11,38; 21,74] / 1,66 [1,14; 2,16].
