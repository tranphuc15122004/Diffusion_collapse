# Kế hoạch khoá trước: những phép thử bài còn thiếu

Viết ngày 28/12/2026, trước khi chạy ô nào. OpenFirst (`lfcode/openfirst.py`, SHA-256 bắt đầu bằng `df6fdbbe`) khoá từ 24/12 và không đổi. Không bản nào ở đây trở thành phương pháp mới.

**Bản 2, trưa cùng ngày.** Sau khi đọc một bản phản biện giả định của bài, kế hoạch có thêm sáu mức (N, S, S2, D, F, T) và một bước đo thời gian. Lúc viết, người viết chưa nhận được kết quả nào của gói này. Chín mức của bản 1 giữ nguyên câu hỏi, bản chạy, seed, ngưỡng và cách đọc. Hai thứ đổi: thứ tự chạy, và số thứ tự cũ thành mã (mức 3, 4, 5, 6, 8 của bản 1 là M3, M4, M5, M6, M8). Ô đã chạy theo bản 1 được giữ và dùng tiếp.

**Phần còn lại, chiều cùng ngày.** Bản 1 đã chạy đủ 11.090 ô trên một card B200, từ 9:58 đến 12:48, không ô nào lỗi. Đó là chín mức B1, B2a, M3, M4, M5, M6, B1_ext, M8, B2c. Chín mức này bị khoá trong `plan.py` và không chạy lại. Còn lại sáu mức N, S, S2, D, F, T, viết xong lúc 11:47, trong khi kết quả bản 1 tới tay người viết lúc 12:59.

**Rút N và D, 13:30 cùng ngày, trước khi chạy ô nào của hai mức này.** Tác giả yêu cầu mọi dữ liệu phải có nguồn rõ ràng, không tự đặt ra. 40 câu hỏi của N và đoạn dẫn 115 từ của D do Claude Opus 5.6 viết, nên cả hai bị rút và xoá khỏi mã. Lý do không dính tới số nào, vì hai mức chưa có số. Những chỗ nói về N và D ở dưới được giữ làm hồ sơ và không còn hiệu lực. Gói `openfirst_chay_not` chỉ chạy S, S2, F, T (3.040 ô) và bước đo thời gian. Bốn mức này hỏi đúng 95 câu test của CoverageQA (Wong và cộng sự, NeurIPS 2025, https://github.com/jwong8314/simplestrat) và chấm theo danh sách đáp án gốc. S và S2 chỉ thay câu dặn cuối của câu hỏi. Bản chạy, seed, ngưỡng và cách đọc của bốn mức không đổi. Tự kiểm và đo thời gian dùng câu dev của cùng bộ.

B1, B2a, B1_ext và B2c lấy nguyên từ `supplement_3090/PREREG_HOLDOUT.md` (khoá ngày 26/12), cùng bản, cùng seed, cùng tiêu chí. Khác ở máy chạy: một card B200 thay cho RTX 3090 và A4000. B2a và B2c chỉ được chạy một lần, đã chạy ở đây thì không chạy lại ở máy khác. Các mức còn lại là mới, mỗi mức trả lời một câu hỏi mà bài chưa có số.

## 1. Chạy gì

LLaDA-8B-Instruct và Dream-v0-Instruct-7B, `bfloat16`, 8 bản nháp mỗi câu, nhiệt độ 0,6 nếu không ghi khác. Mức quan trọng chạy trước.

| Thứ tự | Mã | Câu hỏi cần trả lời | Tập | Bản | Seed | Số ô |
|---:|---|---|---|---|---|---:|
| 1 | B1 | Baseline có cùng mức cắt top-p thì có vượt OpenFirst không? | CoverageQA test, 95 câu | `daedal_topp`, `tct_topp`, `tlc_topp` | 404, 505, 606 | 1.710 |
| 2 | B2a | Kết quả có lặp lại trên câu chưa từng dùng không? | `newq2rest`, 63 câu để dành | `openfirst`, `det_post`, `egi_paper`, `daedal`, `tlc_off32` | 909, 1010 | 1.260 |
| 3 | N | Nơi đáp án tách nhau có quyết định độ đa dạng khi câu hỏi không nhắc tới phần mở đầu chung không? | 40 câu mới, `natural.jsonl` | `lead`, `hot0` … `hot4` | 909, 1010 | 960 |
| 4 | S | Khi câu trả lời là cả một câu, chỗ quyết định có dời theo không? | 95 câu test, trả lời bằng "One example is …" | `lead`, `hot0`, `hota` | 404, 505 | 1.140 |
| 5 | S2 | Các phương pháp ra sao khi trả lời bằng cả câu? | như S | `openfirst`, `det_post`, `egi_paper`, `egi_check` | 404 | 760 |
| 6 | D | Câu hỏi dài thì sao? | 95 câu test, đứng sau một đoạn dẫn 115 từ | `openfirst`, `det_post`, `egi_paper`, `lead`, `hot0` | 404 | 950 |
| 7 | F | Chỉ rút token đầu theo luật gốc của mô hình có đủ không? | CoverageQA test | `fork` | 404, 505 | 380 |
| 8 | T | Chọn token đầu muộn làm mất đáp án vì chọn muộn, hay vì phần sau không viết lại được? | CoverageQA test | `blind1`, `seen32` | 404, 505 | 760 |
| 9 | M4 | Chỉ dặn trong prompt có đủ không? | CoverageQA test | `ask_any`, `ask_rare`, `ask_list` | 404, 505 | 1.140 |
| 10 | M5 | Token nơi các đáp án tách nhau có quyết định độ đa dạng trên câu mới không? | 39 câu mới, câu hỏi nêu sẵn phần mở đầu | `lead`, `hot0` … `hot3` | 909, 1010 | 780 |
| 11 | M6 | Tăng nhiệt độ cho baseline chính xác nhất thì sao? | CoverageQA test | `daedal`, `tct`, `tlc` có cắt, T = 0,9 và 1,2 | 404, 505 | 2.280 |
| 12 | B1_ext | Như B1, cho EOSER và TAPS | CoverageQA test | `eoser_topp`, `taps_topp` | 404, 505 | 760 |
| 13 | M8 | Như B1, cho văn bản mở | InfChat test, 50 prompt | `tlc_topp` | 404, 505 | 200 |
| 14 | B2c | Kết quả trên văn bản mở có lặp lại không? | `newopen`, 60 prompt mở để dành | `openfirst`, `det_post`, `egi_paper`, `tlc_off32` | 909, 1010 | 960 |
| 15 | M3 | Khi chỉ có một đáp án đúng, OpenFirst có làm sai thêm không? | PopQA, 200 câu (100 phổ biến, 100 ít gặp) | như B2a | 909 | 2.000 |

Cuối cùng, khi còn giờ: đo thời gian của `openfirst` và `listonly` trên 12 câu dev, một tiến trình chạy một mình trên card.

- `X_topp` chạy qua đúng đường của bản X trong bảng chính, cùng seed, cùng nhiễu, cùng tham số. Chỉ khác một chỗ: trước khi rút token, mọi token ngoài tập top-p 0,95 bị loại. Độ tin cậy dùng để xếp vị trí không đổi. Ở M6, tập top-p được tính ở chính nhiệt độ đang rút.
- M4 dùng Det (`det_post`), chỉ thay câu dặn cuối của câu hỏi. `ask_any`: "If several answers are correct, choose one of them at random." `ask_rare`: "Choose a correct answer that few people would give." Cả hai vẫn kết thúc bằng câu "Only provide the answer without explanation or punctuation." `ask_list`: "Give five different correct answers, one per line, without explanation."; mỗi bản nháp rút đều một trong năm dòng của chính nó, nên tám bản vẫn độc lập. Dòng kết thúc bằng dấu hai chấm là lời dẫn, không tính là đáp án.
- M3 thêm vào mỗi câu PopQA câu dặn cuối của CoverageQA để có đáp án ngắn, và chấm như CoverageQA với một nhóm đáp án.
- M5: 39 câu trong `parts.jsonl`, 13 câu cho mỗi độ dài phần mở đầu (một, hai, ba từ). Nơi tách nhau được tính bằng tokenizer của từng mô hình, theo đúng định nghĩa của `position/arms.py`. Bộ này mới, không ghép vào 40 câu cũ khi kiểm định.
- M8 chỉ có TLC vì trong năm baseline chạy không cắt, TLC có SVP cao nhất trên InfChat ở cả hai mô hình (0,131 và 0,129).
- N: 40 câu trong `natural.jsonl`, ví dụ "Name a battle of the American Civil War.", đa số đáp án mở đầu bằng "Battle of", hoặc "Name a year in which the Summer Olympic Games were held.", các năm chung chữ số đầu. `hot4` là `hot0` … `hot3` cho token thứ năm.
- S và S2: câu dặn cuối được thay bằng `Answer in one full sentence that starts with "One example is".` `hota` viết theo thứ tự của `lead` và rút rộng (T=4 trên 8 token nội dung dễ ra nhất) ở ô ngay sau cụm này. Nếu ở ô đó mô hình viết a, an hoặc the thì giữ nguyên, và ô kế tiếp được rút rộng. Bản nháp không mở đầu bằng cụm này thì không có lượt rút rộng nào. `egi_check` là EGI cộng bộ tự chấm của OpenFirst, y như trong `position/arms.py`.
- Chấm một câu đầy đủ: đúng hay sai do bộ chấm cũ quyết định, sau khi bỏ cụm "One example is". Nếu câu nhắc tới nhiều đáp án thì tính đáp án được nhắc trước.
- D: đoạn dẫn giống nhau ở mọi câu (`STORY` trong `plan.py`), đứng trước câu hỏi gốc. OpenFirst giữ nguyên, nên bộ tự chấm cũng đọc cả đoạn dẫn.
- F: `fork` rút token đầu từ phân phối của chính mô hình trên khung trống (nhiệt độ 1, top-p 0,95, nhiều nhất 16 token, không tự chấm), mọi token sau do Det viết. Đây là bản tương ứng với cách "gieo chỗ rẽ trước rồi giải mã như thường" của Fork-First Sampling (arXiv 2610.24795, ra ngày 17/10/2026), không phải mã của bài đó. Bài đó cần danh sách nhóm cho trước, ở đây đáp án là tập mở.
- T: bốn bản xếp thành bảng 2×2. `when1` rút token đầu trên khung trống và phần sau thấy nó. `blind1` rút đúng token đó nhưng giấu mô hình tới bước 32. `when32` rút token đầu sau cùng. `seen32` lấy token đầu của `when32` rồi viết lại mọi token khác theo nó, nên tốn gấp đôi lượt tính và chỉ để tìm nguyên nhân.
- `listonly` chỉ lập danh sách của OpenFirst rồi rút tám lần độc lập, bản nháp là câu đã viết nốt khi tự chấm. Chất lượng của cách này bài đã tính được từ danh sách, ở đây chỉ đo giây.
- Phần dùng chung trong `src` lấy đúng bản của lượt chạy B200 trước. Riêng `src/official_baselines/adapters.py` lấy bản có công tắc `enforce_top_p` (commit `ca38dbf`). Mã băm của mọi tệp nằm trong `SHA256SUMS`.

## 2. Đọc thế nào

Đọc riêng từng mô hình. Lấy trung bình các seed trong từng câu trước, hai bản được so trên cùng câu và cùng seed, khoảng tin cậy 95% từ 20.000 lần bootstrap theo câu.

- **B1 và B1_ext.** Báo `OpenFirst − X_topp` và `X_topp − X`. Đạt nếu không bản `X_topp` nào có cả Acc lẫn Recall@8 trung bình bằng hoặc hơn OpenFirst. Nếu một bản có cắt vượt OpenFirst về Acc thì bài phải nói rõ, và câu "Acc trung bình cao nhất" phải sửa theo.
- **B2a.** H-B2a-1: Recall@8 của OpenFirst hơn Det, DAEDAL và TLC, cận dưới trên 0. H-B2a-2: Acc của OpenFirst trừ Det có cận dưới từ −3 điểm trở lên. H-B2a-3: Acc của OpenFirst hơn EGI, cận dưới trên 0. Báo cả 63 câu, 62 câu (bỏ `newr_023`), và 61 câu (bỏ thêm `newr_010`). Hai câu này có từ 40% đáp án trùng với một câu dev hoặc test.
- **M3.** H-M3: Acc của OpenFirst trừ Det có cận dưới từ −3 điểm trở lên trên 200 câu. Báo riêng 100 câu phổ biến và 100 câu ít gặp. Nếu trượt thì bài ghi OpenFirst mất bao nhiêu Acc khi chỉ có một đáp án đúng.
- **M4.** Không có ngưỡng. Báo từng cách dặn so với OpenFirst và so với Det gốc. Nếu một cách dặn có cả Acc lẫn Recall@8 bằng hoặc hơn OpenFirst thì bài phải nói ở phần kết quả chính.
- **M5.** Trên các câu tách nhau ở token 2 đến 4: H-M5a, rút rộng (T=4) đúng token tách nhau cho nhiều đáp án đúng khác nhau hơn rút rộng token 1, cận dưới trên 0. H-M5b, cũng hơn viết từ trái sang phải ở T=0,6, cận dưới trên 0. Báo cả bảng theo từng vị trí. Câu tách nhau từ token 5 trở đi báo riêng, không tính vào hai phép thử.
- **M6.** Báo đường đánh đổi. Nếu một bản có cả Acc lẫn Recall@8 bằng hoặc hơn OpenFirst thì bài phải nói rõ.
- **M8.** Chỉ mô tả.
- **B2c.** H-B2c: SVP của OpenFirst hơn Det và TLC, cận dưới trên 0, và tỉ lệ lặp 4-gram dưới 0,02. Khi so với EGI thì báo riêng tỉ lệ cặp dùng được và khoảng cách. Báo thêm riêng 19 prompt chưa từng chạy.
- **N.** Chỗ tách nhau tính như M5: mọi cặp đáp án, cách viết đầu tiên của mỗi đáp án, tokenizer của từng mô hình, lấy vị trí có nhiều cặp nhất. Trên các câu tách nhau ở token 2 đến 5: H-N1, rút rộng đúng token đó cho nhiều đáp án đúng khác nhau hơn rút rộng token 1, cận dưới trên 0. H-N2, cũng hơn viết từ trái sang phải ở T=0,6, cận dưới trên 0. Báo thêm, không đặt ngưỡng: cùng phép so ở cùng số lượt đúng; cùng phép so khi chỗ tách nhau được tính từ chính các bản nháp đúng của `lead`; tỉ lệ bản nháp đúng mở đầu bằng phần chung.
- **S.** H-S1, `hota` cho nhiều đáp án đúng khác nhau hơn `lead`, cận dưới trên 0. H-S2, `hota` hơn `hot0`, cận dưới trên 0. H-S3, phần `hot0` thêm được so với `lead` khi trả lời ngắn (ô cũ, cùng câu, cùng seed) lớn hơn khi trả lời cả câu, cận dưới trên 0. Báo tỉ lệ bản nháp theo đúng cụm mở đầu và tỉ lệ có lượt rút rộng.
- **S2 và D.** Không có ngưỡng. Báo OpenFirst so với từng bản, và từng bản so với chính nó ở câu hỏi gốc. Nếu Det, EGI hoặc `egi_check` có cả Acc lẫn Recall@8 bằng hoặc hơn OpenFirst thì bài phải nói rõ. Dự đoán trước cho S2: OpenFirst được lợi ít, vì nó chỉ mở token đầu của bản nháp, mà ở đây token đầu là "One".
- **F.** Không có ngưỡng. Báo `fork` cạnh `nocheck` (cùng luật, thứ tự của OpenFirst), `opendet` và OpenFirst.
- **T.** H-T: `seen32` trừ `when1`, số đáp án khác nhau ở cùng số lượt đúng, cận trên dưới 0. Đạt thì chọn muộn tự nó đã làm mất đáp án. Trượt thì bài chỉ được nói về cả hai nguyên nhân gộp lại.
- **Thời gian.** Chỉ mô tả.

Số của B2a, N, S, S2, D, M3, M5 và B2c chỉ được tính khi đủ mọi ô của một mô hình. Không chạy lại để chỉnh tham số, không thêm câu, seed hay bản nào sau khi đã đọc số. Kết quả âm cũng vào bài.

## 3. Giới hạn biết trước

- 63 câu, 60 prompt, 39 câu của M5 và 40 câu của N đều do Claude Opus 5.6 viết, kèm danh sách đáp án. Chưa có người soát lại đáp án. Sửa đáp án của M5 và N chỉ được làm trước khi đọc số.
- Trong 40 câu của N, câu trùng nhiều nhất với một câu đã dùng (40 câu của partner, CoverageQA, `newq`, `newq2`) có 2 trên 10 đáp án chung. Mười câu của N hỏi lại một câu của M5 mà không nêu phần mở đầu (chung từ 83% đáp án trở lên), và câu về cơ quan EU (`nat_15_eu_body`) chung một nửa đáp án với một câu của M5, nên hai bộ không độc lập với nhau. Trong N, câu về năm Thế vận hội và câu về năm bầu cử tổng thống Mỹ có 30 năm chung.
- `newopen` không hoàn toàn mới: 41 trong 60 prompt đã có bản nháp ngày 23/12 (LLaDA, seed 1, các bản khác, không có OpenFirst). Chưa ai đọc hay chấm các bản nháp đó.
- 200 câu PopQA đã được dùng cho các bản thử trước đây, nhưng chưa bao giờ dùng để chọn OpenFirst hay hằng số của nó.
- 95 câu test đã được mở từ trước. B1, S, S2, D, F, T, M4, M6 và B1_ext chạy trên đó, không chọn bản nào hay hằng số nào của OpenFirst. D và S2 chỉ có một seed.
- Kết quả của F đoán trước được một phần: `nocheck` đã chạy năm seed trên cùng 95 câu, Acc 58,3 và 57,4, số đáp án khác nhau 1,88 và 2,06 (LLaDA và Dream).
- 50 câu dev của bước đo thời gian cũng là câu đã mở.
- 63 câu là ít. Ở tập test 95 câu, khoảng tin cậy của Acc so với Det rộng chừng 13 điểm trên cả hai mô hình, nên H-B2a-2 có thể trượt chỉ vì ít câu.
