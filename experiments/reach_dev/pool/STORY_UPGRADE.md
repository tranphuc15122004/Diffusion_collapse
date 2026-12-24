# Ngoài M3, phần nào trong story của partner cải tiến được? (2026-12-23)

> **Cập nhật 24/12, 16h40: method chính đã đổi sang OpenFirst** (`lfcode/openfirst.py`, khoá trong [PREREG_FIRST.md](lfcode/PREREG_FIRST.md)), vì tám bản nháp phải độc lập. Các mục viết cho `budget` và phần so với Self-Repulsion ở dưới giữ lại làm hồ sơ, không dùng làm story chính. Bảng cuối: `BANG_CUOI_2026-12-24.md`.

## Mạch story với OpenFirst làm method chính (24/12, viết trước khi có số test)

**Bản đầy đủ, có số trên tập test: [STORY_OPENFIRST.md](STORY_OPENFIRST.md).** Mục này giữ lại để thấy phần nào được viết trước khi có số.

1. **Hiện tượng.** Tám bản nháp cho gần như cùng một câu trả lời. CoverageQA test: Det chỉ có 1,07 (LLaDA) và 0,95 (Dream) đáp án đúng khác nhau trong tám bản nháp.
2. **Thứ tự ghi là một nguyên nhân.** Giữ nguyên mô hình, luật rút token và số bước, chỉ đổi thứ tự (LFstart2): Recall@8 tăng 3,45 điểm [1,53; 5,64] trên LLaDA và 4,76 [3,16; 6,43] trên Dream, Acc không giảm. Đây là phần nằm trọn trong khoá của partner.
3. **Thứ tự chưa đủ, vì token đầu vẫn dồn vào một lựa chọn.** Trên 50 câu dev, lựa chọn khả dĩ nhất chỉ đúng ở 64% (LLaDA) và 62% (Dream) số câu, còn trong tám lựa chọn khả dĩ nhất thì 90% và 92% số câu có ít nhất một lựa chọn đúng. Đáp án có sẵn trong mô hình, nhưng luật rút không đưa ra.
4. **Mô hình chấm giỏi hơn chọn.** Xác suất của token đầu gần như không tách được lựa chọn đúng khỏi lựa chọn sai (xếp đúng 52% và 56% số cặp). Cho mô hình viết nốt rồi tự chấm câu trả lời thì tách được 74% và 72% (phân tích của phiên Codex, 50 câu dev).
5. **Method: OpenFirst.** Lập một bảng cho token đầu từ câu hỏi: viết nốt từng lựa chọn, tự chấm, làm phẳng xác suất rồi nhân với điểm tự chấm. Mỗi bản nháp rút token đầu từ bảng đó ở bước 1, độc lập với bản khác, rồi viết tiếp từ trái sang. Mọi token sau giữ nhiệt độ 0,6.
6. **Kết quả.** Điền từ `BANG_CUOI_2026-12-24.md` khi chạy xong.

**Vì sao riêng cho dLLM:** viết nốt một lựa chọn chỉ tốn hai lượt chạy, vì mô hình điền song song cả câu trả lời; và việc token đầu bị ghi sau cùng là hệ quả của thứ tự ghi tự do, không có ở mô hình tự hồi quy.

**Không được viết:**
- "Token đầu quyết định độ đa dạng" như một quy luật chung. Chỉ viết cho câu trả lời ngắn, chỉ mang tính mô tả, và chỉ cho mô hình đạt tiêu chí M5 trên tập test. Với văn bản mở, chỉ khoảng một phần tư khác biệt gắn với token đầu.
- "Det nghèo đáp án vì mất lựa chọn ở token đầu". Phần bị mất chủ yếu là lựa chọn sai (lựa chọn đúng còn 89% và 95%).
- "Cùng chi phí". Số chuỗi chạy qua mô hình không vượt baseline, nhưng số lần gọi mô hình nhiều hơn.
- "Đúng khoá của partner". Bản đúng khoá là LFstart2; OpenFirst lệch bốn điểm, ghi trong [PREREG_FIRST.md](lfcode/PREREG_FIRST.md).

## Tra thêm bài liên quan cho OpenFirst (24/12, 16h40)

Mới đọc tóm tắt và vài đoạn trích, **phải đọc toàn văn trước khi viết câu "chưa ai làm"**.

| Bài | Làm gì | Khác mình ở đâu |
|---|---|---|
| [REFT](https://arxiv.org/abs/2605.28295) (5/2026) | Mô hình tự hồi quy, dùng khi huấn luyện RL: chia đều các lượt cho những token đầu khác nhau trong top-N | Gần nhất với ý "đổi token đầu thì đa dạng tăng". Không tự chấm, có chia phần giữa các lượt, không phải dLLM |
| [Order-Space Exploration, OSE](https://arxiv.org/abs/2612.30508) (18/12/2026) | dLLM: làm nhiễu thứ tự ghi, giữ luật token, rồi bỏ phiếu. Luận điểm: đa dạng nên đến từ thứ tự, không từ luật token | Cùng ý với phần "giữ luật token" của partner, nên **phải trích và bàn**. Họ đo trên bài toán một đáp án. Ở bài nhiều đáp án, mình đo được thứ tự chỉ lấy lại một phần độ phủ |
| [EGI](https://arxiv.org/abs/2609.34509) (9/2026) | Chỉ ra vì sao cách chọn ô theo token vừa rút làm mất token ít khả năng | Dùng để giải thích vì sao DAEDAL gần như lặp lại đáp án khả dĩ nhất |
| [Inter-Trajectory Dependence](https://arxiv.org/abs/2612.28808) (17/12/2026) | dLLM: các lượt sửa nối tiếp nhau phủ ít đáp án hơn các lượt độc lập | Ủng hộ việc giữ tám bản nháp độc lập |
| [Who Gets Unmasked?](https://arxiv.org/abs/2610.24795) (10/2026) | dLLM: thứ tự ghi làm lệch việc ai xuất hiện trong văn bản | Hợp theme của ACL 2027, nên trích ở phần mở đầu |
| [LP-SMC](https://arxiv.org/abs/2610.25932) (10/2026) | dLLM: lấy mẫu lại quần thể bản nháp mà không mất nhánh | Các bản nháp phụ thuộc nhau, có hàm thưởng |
| [Sample Smart, Not Hard](https://arxiv.org/abs/2510.05987) (ICLR 2026) | Tự hồi quy: chỉ rút trong những token có độ đúng ước tính cao | Gần với ý nhân trọng số theo độ đúng; độ đúng của họ ước tính từ dữ liệu, của mình do mô hình tự chấm từng lựa chọn |
| [Selective Sampling](https://arxiv.org/abs/2510.01218) (2025) | Tự hồi quy: đoán chỗ nào tăng nhiệt độ thì hỏng | Cần huấn luyện một bộ phân loại |

**Bài nào bắt buộc phải so, bài nào chỉ cần trích.** ARR coi bài ra chưa tới 3 tháng trước hạn nộp là cùng thời, tác giả không phải chạy so ([quy định](https://aclrollingreview.org/cfp)). Hạn 4/1/2027 thì mốc là 4/10/2026:
- Trước mốc, phải so: EGI (28/9/2026, đã so), TLC/TCT, TAPS, DAEDAL.
- Sau mốc, chỉ cần trích và bàn: OSE, Inter-Trajectory Dependence, Who Gets Unmasked?, LP-SMC, SRD.
- Self-Repulsion ra tháng 9/2026, tức trước mốc. Không so theo quyết định của người dùng, nhưng nên có một câu trích và nói rõ chỗ khác: các bản nháp của họ nhìn nhau, của mình thì không. Số đã chạy còn giữ ở dưới, dùng khi phản biện hỏi.

**Một câu phản biện có thể hỏi, rút ra từ OSE:** ở cấu hình mặc định của Dream (nhiệt độ 0,1, top-p 0,9), bộ giải mã ghi gần như từ trái sang (98% số lần ghi là ô trái nhất, GSM8K), vì phần lớn ô có điểm tự tin bằng nhau. Khi tăng nhiệt độ thì phần đệm ở cuối bị ghi trước và câu trả lời cụt. Vậy "Det ghi token đầu sau cùng" là phát biểu cho cấu hình của bài mình (nhiệt độ 0,6, top-p 0,95), không phải cho cấu hình mặc định của Dream. Bài phải ghi rõ điều này, và lý do dùng 0,6. Một lý do nêu được: OSE đo thấy ở 0,1 thì 91–100% số cặp bản nháp của Dream trùng hệt nhau, nên không còn gì để so.

Phần chưa thấy ai ghép: trên dLLM, viết thử từng lựa chọn của token đầu, để mô hình tự chấm, rồi rút độc lập từ bảng đó, giữ nguyên xác suất dừng, trong cùng số chuỗi chạy qua mô hình.

## Viết thành bài được không? (2026-12-24, 10h50)

**Được, cho theme track của ACL 2027, nếu đổi trọng tâm và bổ sung các phép đo ở bảng dưới.** Theme là "Homogenization and knowledge collapse in LLMs"; thông báo mời bài nêu cách giải mã là một cơ chế cần tìm hiểu, kèm cách khắc phục ([CFP](https://2027.aclweb.org/calls/main/)). Hạn nộp: 4/1/2027.

**Luận điểm chính nên viết:** khoảng nửa phần độ phủ mà dLLM lấy lại được là nhờ thứ tự ghi, nửa còn lại nhờ cách mở đầu 8 bản nháp; sửa cả hai thì độ phủ tăng mà độ chính xác không giảm quá 3 điểm.

Tách mức tăng Recall@8 so với Det trên tập test (95 câu, theo cặp; phân tích làm sau, không khoá trước):

| | LLaDA | Dream |
|---|---|---|
| Chỉ đổi thứ tự (LFstart2 − Det) | +3,45 [1,53; 5,64] | +4,76 [3,16; 6,43] |
| Thêm phần mở đầu (`budget` − LFstart2) | +3,72 [2,44; 5,28] | +4,25 [2,26; 6,95] |
| Tỉ lệ của phần thứ tự | 48% [26; 65] | 53% [37; 69] |
| Đáp án khác nhau ở cùng số lượt đúng, phần thứ tự | +0,16 [0,08; 0,25] | +0,36 [0,24; 0,49] |
| Đáp án khác nhau ở cùng số lượt đúng, phần mở đầu | +0,51 [0,36; 0,68] | +0,50 [0,28; 0,74] |

Phần mở đầu lại gồm hai mảnh. Trên 35 câu dev (LLaDA, đo trên `open`): ghi từ đầu trước và tự chấm, 8 bản nháp vẫn độc lập, thêm 6,1 điểm Recall [1,2; 11,3]; phối hợp 8 bản nháp thêm 6,0 điểm nữa [1,2; 11,0]. Vì vậy **không được viết** nửa sau là do phối hợp.

Phản biện sẽ hỏi gì:

| Câu hỏi | Hiện có | Phải làm |
|---|---|---|
| So với phương pháp cũng phối hợp các bản nháp thì sao? ([Self-Repulsion](https://arxiv.org/abs/2609.39560), [ODD](https://arxiv.org/abs/2603.04893), [D5P4](https://arxiv.org/abs/2603.19146)) | **Đã chạy Self-Repulsion trên tập test, hai mô hình:** Recall hơn `budget` 2–3 điểm, Acc thấp hơn 20 điểm. Xem mục ngay dưới bảng này | Viết luận điểm là "cao ở cả hai trục", **không viết "Recall cao nhất"**. ODD và D5P4: không chạy, trích Bảng 2 của bài Self-Repulsion và ghi rõ đó là phép so của chính tác giả Self-Repulsion |
| Từng phần của `budget` đóng góp bao nhiêu? | 35–36 câu, chỉ LLaDA, đo trên `open` | Bỏ phối hợp và bỏ tự chấm trên chính `budget`, 120 câu dev, hai mô hình |
| Sao không hỏi thẳng 8 đáp án? | **Đã chạy trên tập test.** LLaDA: Recall 13,86, ngang `budget` (13,84), nhanh hơn khoảng 3 lần; trung bình chỉ đưa ra 4,2 đáp án, 70% trong đó đúng, 46% số danh sách có tối đa một đáp án. Dream: Recall 5,78, 67% số danh sách có tối đa một đáp án | Nói thẳng: với LLaDA, hỏi danh sách là lựa chọn rẻ và có Recall ngang `budget`; nó không dùng được trên Dream |
| Cơ chế có phải nhìn kết quả rồi mới tìm ra? | Có: 50 câu dev, phân tích làm sau | Đo lại trên câu mới, khoá tiêu chí trước |
| Văn bản mở có kém chất lượng không? | 180 văn bản dev, LLaDA, một người chấm là AI | Chấm các văn bản test đã có, hai mô hình; không cần GPU |

### So với phương pháp có phối hợp: Self-Repulsion (24/12, 12h20)
[Self-Repulsion](https://arxiv.org/abs/2609.39560) cho 8 bản nháp viết cùng lúc; bản nào định viết một từ mà bản khác đã đặt ở đúng ô đó thì bị trừ điểm. CoverageQA test, 95 câu, hai seed, quy tắc đọc khoá trước ([PREREG_PARTS.md](lfcode/PREREG_PARTS.md)):

| | LLaDA Acc | LLaDA Recall@8 | Dream Acc | Dream Recall@8 |
|---|---|---|---|---|
| **`budget`** | 63,95 | 13,84 | 64,54 | 14,90 |
| Self-Repulsion, bản gốc | 43,55 | 17,14 | 43,82 | 17,21 |
| Self-Repulsion, không tính dấu kết thúc | 57,76 | 7,85 | 36,18 | 4,72 |
| Self-Repulsion trên thứ tự LFstart2, cường độ 64 | 53,75 | 16,13 | 54,41 | 17,82 |
| Self-Repulsion trên thứ tự LFstart2, cường độ 16 | 57,24 | 14,65 | 57,89 | 16,91 |
| `budget` trừ bản gốc | **+20,39** [15,92; 25,00] | **−3,30** [−6,21; −0,92] | **+20,72** [15,72; 25,66] | **−2,31** [−4,60; −0,27] |

- **Theo quy tắc đã khoá:** Self-Repulsion đổi độ chính xác lấy độ phủ; `budget` giữ độ chính xác. Trong 8 bản nháp, Self-Repulsion sai khoảng 4,5 bản, `budget` 2,9. Ở cùng số bản nháp đúng, Self-Repulsion vẫn trải rộng hơn `budget` (1,10 đáp án trên LLaDA, 0,64 trên Dream). Không phương pháp nào trong bảng hơn `budget` ở cả hai trục (hình `figures/fig_plane_budget.png`).
- **Dấu kết thúc là thứ làm cho Self-Repulsion có tác dụng.** Bản gốc phạt cả dấu kết thúc. Bỏ phần đó thì Recall giảm 10,89 điểm [8,41; 13,88] và rơi về ngang Det (chênh +0,01 [−0,95; 1,13], gộp hai mô hình). Lý do đo được: khi đó 0% số bản nháp ghi token đầu trong lúc phép phạt còn bật (nó tắt ở một phần tư số bước cuối); với bản gốc là 100%.
- **Thứ tự của LFstart2 sửa được cả Self-Repulsion:** cùng phép phạt, đặt trên thứ tự của LFstart2 thì Recall ngang bản gốc (−0,20 [−1,56; 1,04]) và Acc tăng 10,39 điểm [7,86; 12,99], gộp hai mô hình. Hai bản này còn khác nhau ở việc có tính dấu kết thúc hay không và ở cách chia khối, nên không quy hết cho thứ tự.
- Hai ý sau là phân tích chọn sau khi đã thấy số. Chúng nối thẳng vào story: phương pháp phối hợp nào cũng chỉ có tác dụng nếu chạm được tới token đầu, mà thứ tự theo độ tự tin lại để token đó tới cuối.
- Giới hạn: bản Self-Repulsion này cài lại theo bài báo, không phải code của tác giả; thêm top-p 0,95 như mọi phương pháp khác trong bảng; trên Dream chưa có bước hiệu chỉnh dấu kết thúc của họ (phụ lục D.9).

Bài gần nhất, của Wu và cộng sự, bị ICLR 2027 từ chối ngày 17/12/2026 ([bản chép phản biện](https://potentialpaper.com/s/43085); chưa mở được trang OpenReview gốc). Ba lý do lặp lại: cơ chế chủ yếu đo ở một thiết lập và chọn sau khi đã thấy kết quả; không tách được ảnh hưởng của thứ tự khỏi việc ưu tiên token xác suất cao; đóng góp mới ít. Mình hơn ở hai điểm: Det và LFstart2 dùng cùng một luật rút token nên hiệu của chúng chỉ do thứ tự; và `budget` qua tiêu chí khoá trước, trên hai mô hình. Điểm yếu đầu tiên thì mình đang mắc.

## Insight: đa dạng mất ở token đầu (2026-12-24, đo lại và sửa lúc 08h)

Cách đo: ghi lại vị trí đầu ở từng bước, 50 câu dev (30 DEV và 20 val), 8 lượt mỗi câu. LLaDA prompt few-shot: 2 seed. LLaDA và Dream prompt chat: 1 seed. "Số lựa chọn" là exp(entropy) trên các token nội dung, theo luật của chính mô hình. Tất cả là phân tích mô tả, làm sau khi đã có kết quả của method.

**1. Giải mã theo độ tự tin ghi token đầu gần như sau cùng.** Nó ghi dấu kết thúc từ cuối canvas ngược lên và để token đầu lại.

| Bước ghi token đầu (trên 32) | LLaDA few-shot | LLaDA chat | Dream chat |
|---|---|---|---|
| Det | 31,7 | 31,5 | 31,9 |
| LFstart2 | 17,2 | 17,4 | 17,7 |
| Tỉ lệ lượt Det chưa có token nội dung nào lúc đó | 81% | 63% | 90% |

**2. Lúc đó token đầu chỉ còn 45–60% lựa chọn, và chỉ riêng dấu kết thúc đã đủ gây ra.** Ở các lượt chưa có nội dung, Det còn 45% [38; 54] (LLaDA few-shot), 49% [39; 60] (LLaDA chat), 60% [46; 77] (Dream chat) số lựa chọn của canvas trống. Đặt tay đúng các dấu đó lên canvas trống, không giải mã, cho cùng mức mất. Bảng so cùng loại dấu và cùng câu hỏi (`lfcode/stop_kind.py`, hình `figures/first_token_real_vs_hand.png`, prompt chat):

| Dấu gần nhất cách token đầu | 1 ô | 2 ô | 3 ô | 4 ô | 5 ô | 6 ô | 8 ô | 12 ô | 16 ô | 24 ô | 32 ô |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LLaDA, giải mã thật | 44% | 51% | 52% | 60% | 61% | 70% | 78% | 82% | 85% | 86% | 85% |
| LLaDA, đặt tay | 44% | 50% | 52% | 63% | 62% | 70% | 77% | 83% | 85% | 86% | 84% |
| LLaDA, tỉ số thật / đặt tay | 1,01 [0,97; 1,04] | 1,01 [0,96; 1,06] | 0,99 [0,94; 1,04] | 0,96 [0,91; 1,00] | 0,99 [0,95; 1,02] | 1,00 [0,98; 1,02] | 1,00 [0,98; 1,02] | 0,99 [0,97; 1,00] | 1,00 [0,99; 1,02] | 0,99 [0,98; 1,00] | 1,02 [0,99; 1,05] |
| Dream, giải mã thật | 9% | 77% | 53% | 55% | 54% | 54% | 54% | 63% | 53% | 48% | 36% |
| Dream, đặt tay | 16% | 71% | 54% | 55% | 50% | 47% | 46% | 61% | 41% | 42% | 37% |
| Dream, tỉ số thật / đặt tay | 0,55 [0,37; 0,74] | 1,09 [0,95; 1,24] | 0,98 [0,88; 1,10] | 1,00 [0,85; 1,17] | 1,06 [0,97; 1,18] | 1,14 [0,97; 1,31] | 1,16 [1,03; 1,30] | 1,05 [0,94; 1,17] | 1,29 [0,94; 1,91] | 1,14 [0,91; 1,46] | 0,98 [0,86; 1,10] |

   - LLaDA khớp ở mọi khoảng cách. Dream khớp từ 2 đến 12 ô (ở 8 ô, giải mã thật giữ nhiều hơn một chút), không khớp ở ô 1 (18 câu).
   - Trên LLaDA, dấu càng sát thì mất càng nhiều. Trên Dream (chat), từ ô 3 trở đi còn 36–63% và không tăng theo khoảng cách; với few-shot, đặt tay trên Dream hầu như không làm mất lựa chọn. Vì vậy "khoảng cách tới dấu kết thúc quyết định mức mất" là phát biểu về LLaDA, **không được viết thành quy luật chung của dLLM**.
   - LLaDA few-shot: ba thứ tự ghi rất khác nhau (Det, TLC10, LFstart2) cho gần như cùng một đường: còn 45% khi dấu cách 1–2 ô, 68% ở 3–4, 86% ở 5–8, 90–97% từ 9 ô trở đi (hình `figures/first_token_nearest_stop.png`, `lfcode/nearest_stop.py`). Khi dấu gần nhất cách từ 9 ô, có 1–8 hay 41–63 dấu trên canvas thì vẫn còn 95% hay 90%, nên số lượng dấu gần như không quan trọng.

**3. Phần mất chủ yếu là lựa chọn sai.** Đếm riêng các token mở đầu dẫn tới đáp án trong danh sách (`lfcode/right_openings.py`): ở trạng thái lúc Det ghi token đầu, số token mở đầu đúng mà 8 lượt độc lập mở được còn 89% [78; 100] so với canvas trống trên LLaDA chat, 95% [79; 112] trên Dream chat, 74% [64; 86] trên LLaDA few-shot. **Không được viết** rằng mất lựa chọn ở token đầu là lý do chính làm độ phủ thấp.

**4. Ngay trên canvas trống, 8 lượt độc lập cũng hay mở trùng nhau.** Ước tính số token mở đầu đúng khác nhau trong 8 lượt: LLaDA chat 1,48, few-shot 1,69; Dream chat 1,22, few-shot 1,50. Con số này đếm thiếu, vì đáp án có thể bắt đầu bằng từ khác danh sách. Nó gợi ý vì sao phải chia 8 bản nháp theo các từ mở đầu; bằng chứng trực tiếp là phép bỏ phối hợp: Recall giảm 6,0 điểm [1,2; 11,0] (`open`, 35 câu dev).

**Hai chỗ khác làm mất lựa chọn** (LLaDA few-shot, cùng 50 câu):

| | Det | EGI | TLC10 | LFstart2 |
|---|---|---|---|---|
| Bước ghi token đầu (trên 32) | 31,7 | 9,0 | 19,1 | 17,2 |
| Số lựa chọn trên canvas trống: luật của mô hình / của bộ lấy mẫu | 13,5 / 3,6 | 13,5 / 3,6 | 13,5 / 3,6 | 13,5 / 3,6 |
| Số lựa chọn lúc được ghi: luật của mô hình / của bộ lấy mẫu | 5,0 / 1,8 | 12,9 / 3,6 | 6,5 / 2,2 | 8,1 / 2,5 |
| Token đầu khác nhau trong 8 lượt | 1,9 | 3,3 | 3,1 | 2,8 |
| Acc | 68,8 | 51,3 | 63,6 | 67,5 |

- Nhiệt độ 0,6 và top-p 0,95 đã cắt 13,5 lựa chọn còn 3,6 ngay trên canvas trống.
- EGI giữ được lựa chọn nhưng không lọc, nên Acc rơi còn 51,3. Phần mở đầu của `budget` ghi token đầu trên canvas trống, chọn trong top-p của chính mô hình và có mô hình tự chấm.

**Đính chính.** Bản lúc 07h của mục này viết rằng trên LLaDA chat, đặt tay ở ô 1 và 2 cho kết quả ngược với giải mã thật. Câu đó sai vì hai lý do: ở ô 1, giải mã thật ghi `<|eot_id|>` còn phép đặt tay dùng `<|endoftext|>` (từ ô 3 trở đi, giải mã thật dùng `<|endoftext|>` trong 82–100% trạng thái, nên phép đặt tay cũ đúng ở đó); và hai phép so dùng hai nhóm câu hỏi khác nhau. So cùng loại dấu và cùng câu hỏi thì khớp như bảng trên.

Bằng chứng can thiệp: chỉ đổi khoảng 3 token mở đầu, SVP của cả văn bản 128 token tăng từ 0,159 lên 0,208 (30 prompt DEV × 2 seed, LLaDA).
Trên tập test (50 prompt × 2 seed, LLaDA, khoá trước, chỉ chạy một lần): M3 0,141, EGI 0,142, `budget` 0,165, `open` 0,187. `budget` hơn M3 0,024 [0,009; 0,041] và hơn EGI 0,023 [0,006; 0,041]. Dream, cùng 50 prompt: M3 0,140, EGI 0,151, `budget` 0,186, `open` 0,195; `budget` hơn M3 0,046 [0,026; 0,066] và hơn EGI 0,035 [0,016; 0,053]. LFstart2 không nằm trong lượt chạy này.

**Phần mở đầu và cả văn bản dài** (`lfcode/opening_and_text.py`, 30 prompt mở DEV, LLaDA, 12 thứ tự ghi của mình và của partner, bỏ SRD khi gộp). So từng cặp bản nháp của cùng một prompt:

| Số từ mở đầu giống nhau | 0 | 1 | 2–3 | 4–7 | từ 8 |
|---|---|---|---|---|---|
| Khoảng cách nghĩa của cả hai văn bản | 0,245 | 0,205 | 0,152 | 0,112 | 0,074 |

Trong cùng một ô (cùng thứ tự, prompt, seed), cặp khác từ đầu cách nhau xa hơn cặp cùng từ đầu 0,053 [0,033; 0,073]. Tỉ lệ cặp trùng từ đầu: `open` 36%, `budget` 38%, TLC10 46%, M3 50%, LFstart2 54%, EGI 55%, các baseline DAEDAL, TCT, EOSER 74–79%.
Phải nói đúng mức: đây là tương quan. Việc bớt mở đầu trùng nhau giải thích 0,013 trong 0,022 khoảng cách mà `open` hơn LFstart2, 0,015 trong 0,035 so với EGI, 0,009 trong 0,032 so với M3; phần còn lại đến từ chỗ khác. Bằng chứng nhân quả vẫn là phép can thiệp ở trên.

Giới hạn: câu hỏi đóng có đáp án 1–3 token, nên "cùng token đầu thì cùng đáp án" (94–98%) gần như hiển nhiên; bằng chứng đáng kể là ở văn bản dài. Thời điểm ghi token đầu trên Dream lặp lại ở bộ câu khác (120 câu newq2, prompt chat): Det bước 31,8 trên 32, 87% số lượt ghi nó ở đúng bước cuối; LFstart2 bước 16,6; `open` bước 1.

**Phần nào đã có người nói, phần nào còn mới** (tra 2026-12-24; hai bài về thứ tự và độ phủ mới đọc tóm tắt, **phải đọc toàn văn trước khi viết câu "chưa ai nói"**):
- Đã có: thứ tự theo độ tự tin đẩy các token rẽ nhánh lại sau, đến khi văn bản xung quanh đã chốt, nên mất độ phủ.
  - [The Flexibility Trap](https://arxiv.org/abs/2601.15165) (ICML 2026).
  - Wu và cộng sự, [When Does Decoding Order Cost Coverage in dLLMs?](https://neurips.cc/virtual/2026/175958) (poster workshop DiffuLM, NeurIPS 2026; [bản nộp ICLR 2027](https://openreview.net/forum?id=g5I98TmqSL) đổi tên thành "Affect Coverage"). LLaDA, Dream, Nemotron. Ghi sớm các token rẽ nhánh lấy lại Pass@32; giữ nguyên số lần ghi sớm mà dời ra muộn hơn thì độ phủ giảm, độ chính xác từng mẫu tăng. **Bài gần nhất với ý "ghi token đầu khi nào", bắt buộc trích.**
- Đã có: giải mã theo độ tự tin ghi dấu kết thúc trước rồi đi ngược từ cuối về đầu, nội dung chỉ hiện ra ở những bước cuối: [Early Decisions Matter](https://arxiv.org/abs/2604.10567), LLaDA và Dream. **Ý 1 của mục Insight không phải phát hiện mới**, phải trích bài này.
- Đã có: token đầu quyết định độ đa dạng, và chia đều các lượt cho những token đầu khác nhau: [REFT](https://arxiv.org/abs/2605.28295), mô hình tự hồi quy, dùng khi huấn luyện RL. Bài này chọn đều trong top-N, không lọc đúng sai; phép bỏ tự chấm của mình cho thấy làm vậy trên câu hỏi đóng thì Acc giảm 10,8 điểm (36 câu dev).
- Đã có: các bản nháp của dLLM nhìn nhau để khác nhau: [Self-Repulsion](https://arxiv.org/abs/2609.39560), [ODD](https://arxiv.org/abs/2603.04893), [D5P4](https://arxiv.org/abs/2603.19146).
- Đã có: ghi ô trống trái nhất khi mô hình không chắc: [Fork-dLLM](https://arxiv.org/abs/2609.39859). Gần với LFstart2.
- Đã có: cộng log xác suất với điểm tự chấm để chọn nhánh, ở mô hình tự hồi quy: [Self-Evaluation Guided Beam Search](https://arxiv.org/abs/2305.00633).
- Đã có: dấu kết thúc đã ghi kéo thêm dấu kết thúc bên cạnh, làm câu trả lời cụt: [Rainbow Padding](https://arxiv.org/abs/2510.03680), [VoidPadding](https://arxiv.org/abs/2606.17999). Độ dài câu trả lời đã nằm trong mô hình từ bước đầu: [Natively Length-Aware](https://arxiv.org/abs/2603.06123), [ρ-EOS](https://arxiv.org/abs/2601.22527).
- Đã có: mô hình tự chấm bằng Yes/No để tỉa nhánh trên LLaDA và Dream: [Prism](https://arxiv.org/abs/2602.01842). Prism tìm một đáp án tốt nhất, không tìm nhiều đáp án khác nhau.
- Chưa thấy trong các bài đã tìm:
  - (a) chỉ riêng **dấu kết thúc** đã làm token đầu mất khoảng 40–50% lựa chọn: đặt tay các dấu đó lên canvas trống cho cùng mức mất như giải mã thật, trên cả hai mô hình;
  - (b) trên LLaDA, một con số duy nhất, khoảng cách tới dấu kết thúc gần nhất, mô tả được mức mất cho mọi thứ tự ghi (Dream thì không);
  - (c) tách được bao nhiêu độ phủ là do thứ tự và bao nhiêu là do cách mở đầu, khi luật rút token giữ nguyên, trên hai mô hình;
  - (d) ở dLLM, chia 8 bản nháp theo các từ đầu mà mô hình tự chấm là gần tốt nhất và giữ nguyên xác suất dừng. Từng mảnh đều đã có người làm; cái mới là cách ghép, và kết quả tăng độ phủ mà Acc không kém M3 và Det quá 3 điểm.

## Cập nhật 2026-12-24: LFstart2 và hai bản có phần mở đầu
Hồ sơ: [lfcode/PREREG.md](lfcode/PREREG.md) (`open`), [lfcode/PREREG_BUDGET.md](lfcode/PREREG_BUDGET.md) (`budget`, bản chính). Số trên tập test: [TONG_HOP_2026-12-24.md](TONG_HOP_2026-12-24.md).

| | LFstart2 | `open` | `budget` |
|---|---|---|---|
| Khoá của partner | giữ đủ | đổi hai khoá: luật của khoảng 3 token đầu; 8 lượt dùng chung một số ngẫu nhiên | đổi cùng hai khoá đó |
| Tính thêm so với 256 lượt của bộ giải mã | 0 | khoảng 14 lượt tự chấm | khoảng 10 lượt tự chấm và 31 lượt điền thử, đều trên canvas ngắn |
| Mạnh nhất ở | không đổi luật token | Recall và SVP cao nhất | vừa hơn Recall mọi baseline vừa giữ Acc |
| Yếu ở | Recall thua EGI | trượt biên Acc so với M3 và Det trên LLaDA | SVP thấp hơn `open` trên LLaDA (test: −0,022 [−0,037; −0,009]), ngang trên Dream (−0,010 [−0,021; 0,002]) |

Muốn dùng một trong hai bản có phần mở đầu làm method chính thì partner phải nới khoá "K = 8 lượt độc lập" và "giữ luật token" thành "giữ xác suất dừng, và giữ luật của mọi token sau phần mở đầu". Nếu không nới, LFstart2 là bản mạnh nhất còn trong khoá.

### Mạch story với `budget` làm method chính (đã chốt 2026-12-24)
1. **Hiện tượng.** Tám lượt giải mã cho gần như cùng một câu trả lời.
2. **Nguyên nhân thứ nhất: token đầu được ghi sau cùng.** Bộ giải mã ghi dấu kết thúc từ cuối canvas ngược lên và để token đầu lại (Det: bước 31,5 trên 32 ở LLaDA, 31,9 ở Dream, prompt chat). Chỉ riêng các dấu kết thúc đó đã làm token đầu mất khoảng 40–50% lựa chọn, trên cả hai mô hình.
3. **Nguyên nhân thứ hai: 8 bản nháp mở đầu không được chọn lọc và hay mở trùng nhau.** Đổi thứ tự (LFstart2, M3, TLC) lấy lại một phần, nhưng ngay trên canvas trống 8 lượt độc lập cũng chỉ mở được khoảng 1,2–1,5 đáp án đúng khác nhau (ước tính, prompt chat). EGI ghi trước vị trí có nhiều lựa chọn nhất nhưng không lọc, nên mở cả lựa chọn sai và mất Acc.
4. **Method.** Ghi từ đầu câu khi canvas còn trống, rồi chia 8 bản nháp cho những từ đầu mà chính mô hình chấm là gần tốt nhất.
5. **Kết quả.** Recall hơn mọi baseline mà không trả bằng Acc, trên cả hai mô hình. Văn bản mở: SVP hơn mọi baseline, cũng trên cả hai mô hình.

**Vì sao đây là method riêng của dLLM:** nguyên nhân (dấu kết thúc đến từ bên phải) không tồn tại ở mô hình tự hồi quy. Bước điền thử dùng đúng khả năng điền song song: cả câu trả lời nháp chỉ tốn 2 lượt. Câu tự chấm cũng cần ô che ở phần chưa viết: câu trả lời dài hơn một token có ô che thì AUC 0,73, bỏ ô che còn 0,53–0,58 (`verify/`).

Nguồn: bản thảo v3.4.3 (16/12), `01`, `02`, `04`, `11`, báo cáo F2 (`results/rcd_overnight/dev`), dữ liệu đã có của chúng tôi. Phân tích lại, không khóa trước.

| Hạng | Phần của story | Đang yếu ở đâu | Có gì để vá | Còn thiếu |
|---|---|---|---|---|
| 1 | RQ3b, token dừng làm mất đáp án | Bản thảo còn ghi là giả thuyết | Fork cùng trạng thái của partner, LLaDA: ghi nội dung trước thay vì ghi stop ở cuối canvas cho equal-hit +0,61 [0,33, 0,93]; Dream +0,02 [−0,13, 0,18]. Phép đặt tay của chúng tôi: chỉ riêng dấu kết thúc làm token đầu mất khoảng 40–50% lựa chọn, khớp giải mã thật trên cả LLaDA và Dream (mục Insight) | Phần mất chủ yếu là lựa chọn sai (token mở đầu đúng còn 89% và 95%), nên câu "stop làm mất đáp án" chỉ được viết ở mức yếu; chưa giải thích được chênh lệch +0,61 và +0,02 giữa hai mô hình |
| 2 | RQ3a, chỉ đổi thứ tự có đổi độ phủ | 20 câu, 1 seed, p = 0,156 và 0,375 | LFstart2 − Det, giữ luật token, equal-hit: LLaDA few-shot 50 câu × 8 seed +0,24 [0,14, 0,35]; LLaDA chat 95 câu test +0,14 [0,07, 0,22]; Dream 50 câu × 6 seed +0,19 [0,03, 0,36] | Không cần GPU. LFstart2 được chọn trên 30 trong 50 câu, nên lấy 95 câu test làm số chính cho LLaDA |
| 3 | D1, model base đã kém đa dạng | Khác checkpoint, chưa có cơ chế; 2/4 phép so đạt | Đo tường stop trên LLaDA-Base và Dream-Base: nếu có, D1 và D3 nối thành một nguyên nhân | Chưa chạy; một pass mỗi canvas |
| 4 | Phần method (RCD) | RCD-05, RCD v2, PCD đều trượt | LFstart2 (RCD-05 thu gọn: sàn chỉ cho ô trái nhất, từ bước 2) + phán quyết của model | Chưa chạy thật trên nền LFstart2; replay 65,9/1,54 → 65,5/1,77 (Acc/nhóm) |
| 5 | Các kết quả âm | Đang nằm rời ở phụ lục | Giới hạn của việc chỉ đổi thứ tự: không biết đáp án nào đúng thì mỗi điểm Acc chỉ mua được có hạn số nhóm | Chứng minh chưa được kiểm |
| 6 | RQ2, tỉ số chấp nhận token hiếm | LCR xếp hạng sau top-p, TPP trước top-p | Runner đã có `--rank-mode post` | Chỉ cần chạy lại; vá lỗ hổng, không thêm ý mới |

Không nên đầu tư tiếp: PCD, RCD v2 (4/5 ràng buộc gần như không kích hoạt).
TAPS đã dùng được làm baseline: partner sửa lỗi trả lời rỗng và chạy lại cả DEV lẫn Phase C (commit `4a7f3c2`, 2026-12-23). Bản cũ (Acc 0 trên Dream) không được trích nữa.

Lưu ý: `headstrat/new2` là bản sao của `headstrat/cells` (500/500 ô trùng), không được tính là seed mới. Script: `offline/order_only.py`.

## Method cũ của mình, ngoài HNR, dùng được cho story (2026-12-23)

| Method | Giữ luật token | 8 lượt độc lập | Không thêm forward | Kết luận |
|---|---|---|---|---|
| **LFstart2** | có | có | có | Dùng được: thay RCD-05, làm bằng chứng RQ3a |
| **HeadStrat** (phân tầng token đầu) | có, theo từng lượt | không | có | Dùng được như phần gắn thêm, nếu story nới điều kiện độc lập |
| GuardFloor, DeferredLeft, EDC, fork7strat, PCD | – | – | – | Không dùng: lợi thế mất khi bỏ seed 404, hoặc trượt khi xác nhận |

LFstart2 trừ đối chứng (Acc / nhóm đúng, CI 95% theo câu):
- Det: LLaDA chat 95 câu test Acc +0,69 [−2,11, 3,59], equal-hit +0,14 [0,07, 0,22]. A3 đạt với prompt chat (95 câu và 50 câu), trượt với few-shot trên cả LLaDA và Dream.
- TLC chính thức, LLaDA chat 30 câu DEV × 4 seed: +0,21 [−2,08, 2,71] / +0,12 [−0,03, 0,29]: ngang.
- TLC10 nội bộ, LLaDA few-shot 50 câu × 6 seed: +2,67 [0,13, 5,29] / −0,10 [−0,21, −0,01].
- EGI theo bài báo, LLaDA chat 30 câu DEV: +7,60 [3,75, 11,98] / −0,33 [−0,57, −0,07].
- M3: 30 câu DEV × 6 seed equal-hit +0,17 [0,04, 0,31]; 50 câu × 2 seed mới +0,05 [−0,04, 0,15], Acc −1,25 [−3,62, 1,38]. Chưa kết luận được là hơn M3.

HeadStrat trừ LFstart2, LLaDA few-shot 50 câu × 4 seed: Acc +0,12 [−1,44, 1,56], nhóm +0,15 [0,06, 0,25]. Lặp lại trên nền LF065: Recall +0,72 [0,18, 1,30]. Chưa chạy trên Dream hay trên nền M3.

Script: `offline/lf2_check.py` (không đọc test_unseen; số test lấy từ `headstrat/STORY_FIT.md`).
