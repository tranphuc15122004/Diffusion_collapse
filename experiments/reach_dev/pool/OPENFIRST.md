# OpenFirst: giữ Acc, tăng độ đa dạng

Cập nhật 27/12/2026. Số của bản khoá ngày 24/12, chạy trên hai tập test của bài.

Hỏi một mô hình khuếch tán cùng một câu tám lần thì trung bình có năm tới sáu câu trả lời y hệt nhau. OpenFirst sửa chuyện này mà không huấn luyện lại. Nó viết token đầu trước tiên, rút token đó ở nhiệt độ cao để có nhiều đáp án, và nhờ chính mô hình chấm trước để bớt đáp án sai.

![Tám bản nháp cho cùng một câu hỏi, Dream Instruct](figures/fig_teaser.png)

So với bộ giải mã chuẩn (Det, luôn viết trước chỗ mô hình chắc nhất), tám bản nháp của OpenFirst có số đáp án đúng khác nhau gấp 1,5 tới 2,3 lần. Acc trung bình không giảm ở mô hình nào trong bốn mô hình đã thử. Hai mô hình Base giữ nguyên Acc (+0,03 và +0,07 điểm). Hai mô hình Instruct tăng 4,2 và 16,6 điểm, lên mức trung bình cao nhất trong các phương pháp đã so.

| Det → OpenFirst | Acc, % | Số đáp án đúng khác nhau | Câu hỏi có từ ba đáp án đúng khác nhau, % | SVP, văn bản mở |
|---|---|---|---|---|
| LLaDA Instruct | 59,34 → 63,50 | 1,06 → 1,87 | 5,9 → 32,8 | 0,085 → 0,163 |
| Dream Instruct | 51,24 → 67,84 | 0,99 → 2,27 | 7,4 → 46,3 | 0,089 → 0,181 |
| Dream Base | 66,74 → 66,76 | 1,57 → 2,37 | 20,4 → 47,6 | 0,155 → 0,211 |
| LLaDA Base | 59,54 → 59,61 | 1,54 → 2,69 | 21,6 → 49,5 | 0,172 → 0,203 |

Ba cột đầu đo trên 95 câu CoverageQA test, tám bản nháp mỗi câu, năm seed (LLaDA Base hai seed). Cột cuối đo trên 50 yêu cầu mở của InfChat test. SVP là khoảng cách nghĩa trung bình giữa hai bản nháp, cặp nào có bản hỏng thì tính 0; càng cao thì tám bản nháp càng khác ý nhau ([cách tính và cách đọc](#các-số-đo)). Tỉ lệ bản hỏng (rỗng, từ chối hoặc lặp từ) cũng giảm nhiều: từ 24,2% xuống 4,5% trên LLaDA Instruct, từ 32,8% xuống 6,3% trên Dream Instruct.

![Từ Det tới OpenFirst trên bốn mô hình](figures/fig_story.png)

Mỗi chấm là một phương pháp, mũi tên đi từ Det tới OpenFirst. Xét riêng từng seed, cả 17 lượt chạy đều có nhiều đáp án đúng hơn Det. Acc thấp hơn Det ở ba lượt, đều trên mô hình Base, từ 1,45 tới 2,24 điểm.

## Các số đo

| Số đo | Đo trên | Cách tính với tám bản nháp của một câu |
|---|---|---|
| Acc | câu hỏi đóng | phần trăm bản nháp đúng |
| Số đáp án | câu hỏi đóng | số đáp án đúng khác nhau |
| Recall@8 | câu hỏi đóng | số đáp án ở dòng trên chia cho số đáp án chuẩn của câu hỏi, tính bằng % |
| SVP | văn bản mở | khoảng cách nghĩa trung bình giữa hai bản nháp, cặp nào có bản hỏng thì tính 0 |
| Số ý khác nhau | văn bản mở | gom các bản dùng được giống nhau từ 0,85 trở lên vào một nhóm, rồi đếm số nhóm |
| Bản hỏng | văn bản mở | phần trăm bản rỗng (dưới ba từ), từ chối trả lời, hoặc lặp từ |

### SVP tính thế nào

Yêu cầu mở như "viết một câu đùa" không có danh sách đáp án để đếm. SVP đo xem tám bản nháp cách nhau bao xa về nghĩa, theo bốn bước:

1. Lọc bản hỏng. Một bản dùng được khi có từ ba từ trở lên, không phải lời từ chối, và có dưới 5% cụm bốn từ bị lặp. Luật lọc giống nhau cho mọi mô hình, nên partner đặt tên là symmetric valid-pair (`SymValidPair`, [kế hoạch Phase A.5](../../../docs/current/PHASE_A5_REBUTTAL_AND_UPGRADE_PLAN.md)).
2. Đổi mỗi bản nháp thành một vector nghĩa bằng mô hình nhúng BGE-M3.
3. Lấy đủ 28 cặp của tám bản nháp. Khoảng cách của một cặp là 1 trừ cosine giữa hai vector. Cặp nào có bản hỏng thì khoảng cách tính là 0.
4. Cộng 28 khoảng cách rồi chia cho 28. Sau đó lấy trung bình qua các seed, rồi qua 50 yêu cầu.

Hai bản cách nhau từ 0,15 trở xuống được coi là cùng một ý. Để dễ hình dung, đây là ba câu LLaDA viết cho một yêu cầu dev, "Generate a joke about electric vehicles.", đặt cạnh câu "Why did the electric vehicle go to therapy? Because it was feeling a little drained.":

| Khoảng cách | Bản nháp kia |
|---|---|
| 0,093 | Why did the electric vehicle go to therapy? Because it was feeling a bit "charged" up! |
| 0,190 | Why did the electric car go to the doctor? Because it had a battery issue! |
| 0,445 | I tried to tell my electric car I was going to the mall, but it just said, "Charge me, human." |

### Đọc SVP thế nào

SVP bằng 0 khi các bản nháp giống hệt nhau, hoặc khi chỉ còn không quá một bản dùng được. SVP tăng khi có thêm bản dùng được, hoặc khi các bản dùng được khác nghĩa nhau hơn. Ví dụ sáu trong tám bản dùng được thì có 15 cặp dùng được. Nếu các cặp đó cách nhau trung bình 0,20 thì SVP = 15 × 0,20 / 28 = 0,107. Khi cả tám bản đều dùng được và khoảng cách trung bình vẫn vậy, SVP lên đúng 0,20.

Cặp hỏng được giữ lại và tính 0. Nếu bỏ chúng ra, một phương pháp hỏng gần hết vẫn có thể được điểm cao nhờ vài bản còn lại. Vì vậy SVP của một lượt tám bản nháp đúng bằng tỉ lệ cặp dùng được nhân với khoảng cách trung bình trong các cặp đó, và nên đọc cả hai phần. Bảng dưới là trung bình trên mọi lượt, nên nhân hai cột cuối với nhau sẽ lệch cột SVP một chút:

| | SVP | cặp dùng được, % | khoảng cách trong cặp dùng được |
|---|---|---|---|
| LLaDA, Det | 0,085 | 72,4 | 0,121 |
| LLaDA, EGI | 0,141 | 83,4 | 0,184 |
| LLaDA, OpenFirst | 0,163 | 92,6 | 0,181 |
| Dream, Det | 0,089 | 64,2 | 0,152 |
| Dream, EGI | 0,157 | 81,0 | 0,198 |
| Dream, OpenFirst | 0,181 | 88,6 | 0,208 |

So với Det, OpenFirst hơn ở cả hai phần, mỗi phần góp khoảng một nửa mức tăng. So với EGI, baseline có SVP cao nhất, OpenFirst hơn vì ít bản hỏng hơn. Khoảng cách trong cặp dùng được thì chưa thấy khác: −0,003 [−0,019; 0,011] trên LLaDA và +0,010 [−0,010; 0,029] trên Dream (Bảng [13b](BANG_CUOI_2026-12-26.md#bảng-13b-svp-tách-làm-hai-phần)).

SVP chỉ để so các phương pháp trên cùng một bộ yêu cầu, không có mốc nào là đủ cao. Nó cũng không biết bản nháp hay hay dở, đúng hay sai. Khi viết bài phải ghi kèm tỉ lệ bản hỏng, số ý khác nhau và điểm chấm mù (câu 6 ở dưới).

## Story

| Câu của story | Partner đã chạy | Mình đã chạy |
|---|---|---|
| 1. Mô hình biết nhiều đáp án đúng, nhưng bộ giải mã chuẩn cứ lặp lại một đáp án. | Tăng từ 8 lên 32 bản nháp | 40 bản nháp trên test; đếm đáp án đúng trong các token đầu khả dĩ |
| 2. Tăng đa dạng không bắt buộc mất Acc. | Đổi cách xếp hạng ô; đếm token ít khả dĩ được giữ lại; đổi thứ tự viết trên bốn mô hình | Chỉ đổi thứ tự viết, trên test |
| 3. Các phương pháp có sẵn vẫn phải đổi cái này lấy cái kia. | Bảy phương pháp đã công bố, trên câu dev và trên đúng hai tập test; đổi riêng nhiệt độ và thứ tự; đổi tham số của EOSER và TAPS | Chạy lại cùng câu, cùng seed; đổi nhiệt độ và số bước |
| 4. Chỗ quyết định là token đầu của câu trả lời. | Ghi lại từng bước giải mã; cấm dấu kết thúc ở đúng ô đầu; thay dấu kết thúc sớm bằng chữ | Ép bước viết token đầu; tăng nhiệt độ ở từng ô một |
| 5. OpenFirst rút token đầu ở nhiệt độ cao nên có thêm đáp án, và cho mô hình tự chấm nên giữ được Acc. | – | Đổi từng số hạng của công thức; so điểm tự chấm với xác suất; đoán trước kết quả |
| 6. Văn bản mở cũng được lợi: tám bản nháp khác nghĩa nhau hơn và ít bản hỏng hơn. | Bảy phương pháp trên 50 yêu cầu mở; đổi thứ tự viết trên 20 yêu cầu mở; viết hẳn từ trái sang phải, và đổi lúc thêm ngẫu nhiên, trên 10 yêu cầu mở | Năm seed trên 50 yêu cầu mở; chấm mù chất lượng |

## OpenFirst làm gì

### Một tín hiệu đang lo cả ba việc

Bộ giải mã chuẩn dùng xác suất của mô hình cho cả ba việc: viết ô nào trước, rút token nào vào ô đó, và tin token đó tới đâu. Với câu trả lời ngắn, cả ba đều đi lệch ở token đầu. OpenFirst giao mỗi việc cho một tín hiệu riêng.

| Việc | Bộ giải mã chuẩn | Hậu quả ở token đầu (LLaDA; Dream) | OpenFirst |
|---|---|---|---|
| Viết ô nào trước | ô mô hình chắc nhất | token đầu bị để tới bước 31,8 và 32,0 trên 32 | token đầu, rồi từ trái sang phải |
| Rút token rộng tới đâu | T = 0,6 | tám bản nháp chỉ có 1,06 và 0,99 đáp án đúng, dù các token đầu khả dĩ dẫn tới 4,4 và 5,6 | T = 4 cho riêng token đầu |
| Tin token nào | token có xác suất cao | token khả dĩ nhất chỉ dẫn tới đáp án đúng ở 60,0% và 65,3% số câu | token mà mô hình tự chấm là đúng |

### Công thức

Mỗi bản nháp tự rút token đầu, không nhìn bản khác, từ

**softmax(z/T + β·s)**, với T = 4 và β = 2,5.

- z là logit của mô hình cho từng token đầu, lấy từ một lượt chạy trên canvas trống.
- s là điểm mô hình tự chấm câu trả lời mà token đó dẫn tới, dương khi mô hình cho là đúng.

Bộ lấy mẫu thường cũng dùng công thức này, với T = 0,6 và không có s. Mọi token sau rút theo luật thường (T = 0,6, cắt ở top-p 0,95), và 16 token đầu được viết từ trái sang phải. Nếu bộ lấy mẫu thường cho bản nháp kết thúc ngay ở token đầu thì bản đó giữ nguyên; trên tập test chuyện này chỉ gặp ở 39 trong 7.600 bản nháp.

Lấy câu "Kể tên một hãng xe Mỹ" làm ví dụ, chạy trên LLaDA:

![Một câu hỏi và hai số hạng của công thức](openfirst/fig_method.png)

Nhiệt độ lo độ đa dạng: ở T = 0,6 Toyota dễ ra gấp khoảng 340 lần Chrysler, ở T = 4 chỉ còn gấp 2,4 lần. Điểm tự chấm lo Acc: mô hình đoán hai hãng Nhật Toyota và Honda trước, nhưng khi được hỏi thì chính nó bác cả hai. Tesla đúng mà bị chấm hơi thấp, nên tự chấm vẫn có lúc sai.

### Chấm câu trả lời trước khi viết nó

Muốn chấm thì cần một câu trả lời đầy đủ, mà bình thường phải giải mã xong mới có. Mô hình khuếch tán điền mọi ô cùng lúc, nên chỉ cần hai lượt chạy là viết nốt được một token đầu thành một câu trả lời ngắn. OpenFirst làm vậy với từng token đầu khả dĩ (tối đa 16), rồi hỏi chính mô hình xem câu trả lời đó có đúng không:

s = log P(Yes) − log P(No), trung bình trên ba cách hỏi.

Mỗi câu hỏi chỉ chấm một lần, trước khi viết bản nháp đầu tiên. Tám bản nháp vì vậy vẫn độc lập với nhau, và không bản nào bị loại hay xếp lại sau khi viết.

Câu được chấm gần như luôn là câu được viết. Trên tập test, 91,2% (LLaDA) và 90,4% (Dream) bản nháp viết ra đúng câu đã chấm cho token đầu của nó, dù các token sau vẫn rút ngẫu nhiên (Bảng [16](BANG_CUOI_2026-12-26.md#bảng-16-danh-sách-token-đầu-chứa-gì)).

Yêu cầu mở như "viết một bài thơ" không có đáp án để chấm. Khi đó s = 0, và token đầu rút trong tám token khả dĩ nhất ở T = 4.

### Từng phần làm gì

![Từ Det tới OpenFirst, từng bước](figures/fig_path.png)

| Bộ giải mã | LLaDA: Acc | số đáp án | Dream: Acc | số đáp án |
|---|---|---|---|---|
| Det: token đầu viết gần cuối, T = 0,6 | 59,3 | 1,06 | 51,2 | 0,99 |
| viết token đầu trước, T = 0,6 | 60,6 | 1,44 | 60,8 | 1,61 |
| viết token đầu trước, T = 4 | 48,7 | 2,41 | 49,6 | 2,73 |
| viết token đầu trước, T = 4, có tự chấm (OpenFirst) | 63,5 | 1,87 | 67,8 | 2,27 |

Viết token đầu trước đã thêm được đáp án, và Acc trung bình không giảm. Tăng nhiệt độ thì có thêm khoảng một đáp án nữa nhưng mất 11 tới 12 điểm Acc. Điểm tự chấm lấy lại 15 và 18 điểm, và vẫn giữ được khoảng một nửa số đáp án vừa thêm. Ba dòng sau đều viết 16 token đầu từ trái sang phải; hai dòng đầu dùng canvas và số bước đầy đủ, hai dòng sau dùng canvas ngắn hơn vì phải trả phần tự chấm.

Viết từ trái sang là để câu không bị cụt. Cùng token đầu mà để phần còn lại theo thứ tự của Det thì ở văn bản mở có 6,3% (LLaDA) và 11,9% (Dream) bản nháp chỉ được một hai từ, còn OpenFirst là 0,1% (Bảng [22](BANG_CUOI_2026-12-26.md#bảng-22-bỏ-từng-phần-trên-văn-bản-mở)).

### Chi phí

Phần tự chấm được trừ vào ngân sách giải mã. Với câu trả lời ngắn, tám bản nháp đưa 252 (LLaDA) và 251 (Dream) chuỗi qua mô hình, Det cần 256. Số lần gọi mô hình thì nhiều hơn, 38 và 40 so với 32, nên mỗi câu mất 4,1 và 4,0 giây, còn Det mất 3,5 và 3,9 giây (trung vị trên 12 câu dev, mỗi phương pháp chạy một mình trên một card B200, Bảng [9](BANG_CUOI_2026-12-26.md#bảng-9-chi-phí-cho-tám-bản-nháp)).

## Cái mới so với các phương pháp có sẵn

| Bộ giải mã | Ô viết tiếp theo | Luật của token | Có chấm câu trả lời không |
|---|---|---|---|
| Det | ô chắc nhất | T = 0,6 | không |
| EOSER | ô chắc nhất, lúc đầu hoãn dấu kết thúc | T = 0,6 | không |
| TLC | rút ngẫu nhiên theo độ chắc của từng ô | T = 0,6 | không |
| TCT, DAEDAL | các ô vượt một ngưỡng (TCT dùng ngưỡng mềm) | T = 0,6 | không |
| SRD | các ô vượt ngưỡng và gần phần đã viết | token khả dĩ nhất | không |
| TAPS | ô chắc nhất | T = 0,6, thêm nhiễu vào câu hỏi | không |
| EGI | một lần ô phân vân nhất, sau đó ô chắc nhất | một lần T = 0,9, sau đó 0,6 | không |
| **OpenFirst** | token đầu, rồi từ trái sang phải | token đầu theo công thức trên, sau đó T = 0,6 | có, với câu trả lời ngắn |

Độ chắc của một ô là xác suất của token khả dĩ nhất ở đó (Det, SRD, EGI) hoặc của token vừa rút (các phương pháp còn lại). Det, EGI và OpenFirst cắt luật của token ở top-p 0,95. Mã gốc của EOSER, TLC, TCT, DAEDAL và TAPS không cắt, và mình chạy nguyên như vậy.

Các phương pháp này đổi thứ tự viết, nhiệt độ, nhiễu ở đầu vào hoặc độ dài canvas. OpenFirst khác ở ba điểm:

1. Ba việc dùng ba tín hiệu riêng, nên chỉnh được từng việc. T quyết định các bản nháp khác nhau tới đâu, β quyết định tin điểm tự chấm tới đâu. Bộ giải mã chuẩn chỉ có một nhiệt độ, tăng lên thì mất Acc.
2. Câu trả lời được chấm trước khi viết. Các bài trước cho mô hình tự chấm khi đã viết xong ([P(True)](https://arxiv.org/abs/2207.05221)), để lái beam search ([beam search có tự chấm](https://arxiv.org/abs/2305.00633)), hoặc để chọn giữa các bản đang viết dở của mô hình khuếch tán ([Prism](https://arxiv.org/abs/2602.01842)). Ở đây điểm chấm đi thẳng vào luật rút của một token, nên không phải viết thừa rồi chọn lại.
3. Kết quả đoán được trước. Chỉ từ danh sách token đầu đã biết gần đúng Acc và số đáp án của tám bản nháp, trước khi viết bản nào (câu 5 ở dưới).

Có ba thứ không mới và bài phải trích: cho mô hình tự chấm, cộng một điểm vào logit khi sinh chữ ([FUDGE](https://arxiv.org/abs/2104.05218), [controlled decoding](https://arxiv.org/abs/2310.17022)), và rút token đầu rộng ra để thêm đa dạng ([REFT](https://arxiv.org/abs/2605.28295), trong học tăng cường cho toán và code). REFT thấy token đầu ít ảnh hưởng tới đúng sai; ở câu trả lời ngắn thì nó gần như quyết định, nên OpenFirst phải chấm trước. Chuyện các bước đầu quan trọng trong mô hình khuếch tán cũng đã có bài nói tới ([Early Decisions Matter](https://arxiv.org/abs/2604.10567)). Vì vậy đừng viết "lần đầu tiên" khi chưa đọc hết toàn văn các bài gần nhất trong [STORY_UPGRADE.md](STORY_UPGRADE.md).

## Bằng chứng cho từng câu của story

### 1. Mô hình biết nhiều đáp án nhưng cứ lặp lại một

Hỏi tên một kim loại chuyển tiếp, Dream dùng Det trả lời "Iron" cả tám lần, ở cả năm seed. Dùng OpenFirst, seed đầu tiên được năm kim loại (Iron, Nickel, Titanium, Manganese, Copper), bốn seed sau được từ hai tới bốn, và mọi bản nháp đều đúng. LLaDA với câu này chỉ thêm được Copper, ở ba trong năm seed.

Hỏi thêm nhiều lần không giúp mấy. Partner tăng từ 8 lên 32 bản nháp trên bộ giải mã gốc của mô hình: tổng số đáp án của 20 câu hỏi chỉ tăng từ 22,8 lên 30,0 trên Dream và từ 21,9 lên 28,0 trên LLaDA, trong đó mốc tám bản là trung bình trên các cách chọn 8 trong 32 ([tổng kết Phase B0](../../../results/phase_b0/B0_CLOSURE_SUMMARY.md), mục 3). Trên tập test, 40 bản nháp của Det vẫn có ít đáp án đúng hơn 8 bản của OpenFirst: 1,47 so với 1,87 trên LLaDA, 1,21 so với 2,27 trên Dream.

![Số đáp án đúng khi lấy thêm bản nháp](figures/fig_more_drafts.png)

Trong khi đó, đáp án đã có sẵn trong mô hình. Các token đầu mà OpenFirst liệt kê được dẫn tới trung bình 4,4 (LLaDA) và 5,6 (Dream) đáp án đúng, còn tám bản nháp của Det chỉ đưa ra khoảng một.

### 2. Tăng đa dạng không bắt buộc mất Acc

Acc đếm bao nhiêu bản nháp đúng. Độ đa dạng xem các bản đúng đó chia cho bao nhiêu đáp án. Lấy một câu có ba đáp án đúng và 80% bản nháp đúng: chia 70/5/5 thì tám bản nháp chạm trung bình 1,67 đáp án, chia 30/25/25 thì được 2,74. Acc của hai trường hợp bằng nhau.

Partner thấy đúng điều này trên mô hình thật. Với Dream, hai cách xếp hạng ô (theo token vừa rút, hoặc trước khi rút) cùng cho 100 bản đúng trong 160, nhưng cách đầu được 31 đáp án, cách sau được 37 ([Gate B1](../../../results/phase_b_gate_b1/GATE_B1_REPORT.md)). Trên LLaDA là 22 và 29 đáp án, với 99 và 96 bản đúng. Xếp theo token vừa rút thì token ít khả dĩ hiếm khi được giữ. Ở cùng một trạng thái giải mã, cách sau giữ lại các token chữ có xác suất tối đa 0,3 nhiều gấp 3,7 lần trên Dream và 7,5 lần trên LLaDA ([bản đồ bằng chứng](../../../docs/v3.4.3_sw_vcd_acl2027/02_EVIDENCE_MAP.md), RQ2). Trong lượt đếm này hai cách còn khác nhau ở chỗ cắt top-p trước hay sau khi xếp hạng, nên tỉ số chưa tách riêng được phần của cách xếp hạng.

Partner cũng thử thêm ngẫu nhiên vào thứ tự viết, trên bốn mô hình khuếch tán. So với chính bộ giải mã đó khi thứ tự cố định, số đáp án tăng ở cả bốn, còn Acc đổi từ −3,75 tới +3,13 điểm ([bảng 3](../../../docs/v3.4.3_sw_vcd_acl2027/02_EMPIRICAL_EVIDENCE_AND_INSIGHTS_V3.4.2.md)):

| 20 câu validation, tám bản nháp | Dream | LLaDA | LLaDA2.0-mini | SDAR |
|---|---|---|---|---|
| Tổng số đáp án | 22 → 27 | 17 → 20 | 17 → 21 | 21 → 22 |
| Acc, % | 65,6 → 61,9 | 50,6 → 50,0 | 78,1 → 81,3 | 58,8 → 57,5 |

Trên tập test cũng vậy. Trong bảng từ Det tới OpenFirst, hai dòng đầu chỉ khác nhau ở thứ tự viết, thế mà số đáp án tăng từ 1,06 lên 1,44 trên LLaDA và từ 0,99 lên 1,61 trên Dream. Acc trung bình cũng tăng, chắc chắn trên Dream (+9,53 [3,79; 15,24]) và chưa chắc trên LLaDA (+1,26 [−3,66; 6,29]).

### 3. Các phương pháp có sẵn phải đổi cái này lấy cái kia

Partner chạy bảy phương pháp đã công bố trên đúng hai tập test của bài ([báo cáo Phase C](../../../results/official_baselines_b200/phase_c/OFFICIAL_BASELINES_REPORT.md)). EGI đa dạng nhất nhưng Acc thấp nhất trên cả hai mô hình. DAEDAL, TCT và SRD chính xác nhất, nhưng ở văn bản mở tám bản nháp của chúng chưa tới hai ý khác nhau (EGI có khoảng 3,5). Mình chạy lại tất cả với cùng câu hỏi và cùng seed như OpenFirst, kết luận không đổi:

| Phương pháp | LLaDA: Acc | số đáp án | Recall@8 | SVP | Dream: Acc | số đáp án | Recall@8 | SVP |
|---|---|---|---|---|---|---|---|---|
| Det | 59,3 | 1,06 | 7,2 | 0,085 | 51,2 | 0,99 | 6,5 | 0,089 |
| EGI | 53,9 | 1,80 | 11,7 | 0,141 | 46,9 | 1,84 | 11,9 | 0,157 |
| TLC | 61,4 | 1,25 | 9,3 | 0,131 | 61,7 | 1,56 | 10,1 | 0,129 |
| TCT | 61,4 | 1,19 | 8,9 | 0,087 | 64,9 | 1,38 | 9,0 | 0,063 |
| DAEDAL | 61,3 | 1,20 | 8,9 | 0,080 | 65,8 | 1,40 | 9,0 | 0,067 |
| SRD (tất định, một seed) | 61,1 | 0,61 | 4,7 | 0,000 | 65,3 | 0,65 | 5,4 | 0,000 |
| TAPS | 58,7 | 1,11 | 7,9 | 0,106 | 47,7 | 1,11 | 7,7 | 0,086 |
| EOSER | 59,6 | 0,79 | 6,0 | 0,091 | 54,8 | 1,04 | 6,8 | 0,079 |
| **OpenFirst** | **63,5** | **1,87** | **12,1** | **0,163** | **67,8** | **2,27** | **14,5** | **0,181** |

![Acc và Recall@8 của từng phương pháp](figures/fig_plane_5seeds.png)

Mình cũng thử tăng nhiệt độ và gấp đôi số bước cho Det, EGI và TLC. Nhiệt độ cao hơn thêm được nhiều nhất 0,48 đáp án và lần nào cũng mất Acc. Không bản nào có cả Acc lẫn Recall@8 bằng OpenFirst.

![Đổi nhiệt độ của baseline, đổi β của OpenFirst](figures/fig_sweep.png)

### 4. Chỗ quyết định là token đầu

Partner ghi lại từng bước của bộ giải mã gốc. Ở 75% bản nháp của Dream và 90% của LLaDA, nó đặt một dấu kết thúc trước khi viết token đầu ([quỹ đạo giải mã](../../../results/phase_b_stage1_diagnostics/TRAJECTORY_MECHANISMS.md)). Ngay trên canvas trống, dấu kết thúc đã là token khả dĩ nhất ở 86,9% số ô của Dream và 94,1% của LLaDA, còn ở hai mô hình Base là 0% ([bước đầu tiên](../../../results/phase_b_stage1_diagnostics/STEP1_ENTROPY_PROBE.md)).

Partner cũng thử cấm dấu kết thúc ở đúng ô đầu tiên, các ô khác giữ nguyên. Với TAPS bản partner tự cài trên Dream, 74 trong 160 bản nháp bị rỗng. Cấm xong thì không còn bản rỗng nào, và số đáp án tăng từ 7 lên 22 ([Phase A](../../../docs/current/PHASE_A_FINAL_REPORT.md), mục 2.1). Như vậy là về lại mức của bộ giải mã gốc (22 tới 25 đáp án, tuỳ nhóm tám bản nháp), chưa cao hơn. Khi partner thay một dấu kết thúc sớm bằng chữ, câu dài ra nhiều (6,3 lên 27,9 token trên LLaDA, 1,3 lên 26,5 trên Dream) mà số đáp án gần như đứng yên, 16 thành 18 và 20 thành 18 ([Phase A](../../../docs/current/PHASE_A_FINAL_REPORT.md), mục 2.4).

Can thiệp vào token đầu thì số đáp án đổi hẳn. Mình giữ nguyên luật của mọi token trong Det, chỉ ép bước viết token đầu (hai seed):

| Bước viết token đầu | LLaDA: Acc | số đáp án | Dream: Acc | số đáp án |
|---|---|---|---|---|
| 1, 4, 8, 16, 24 | 60,9 tới 61,7 | 1,43 tới 1,48 | 60,1 tới 63,4 | 1,46 tới 1,54 |
| 32 (bước cuối) | 59,2 | 1,06 | 46,6 | 0,98 |

Det rơi đúng vào dòng dưới. Ở những câu mà token đầu còn phân vân, 99,6% (LLaDA) và 100% (Dream) bản nháp của nó viết token này ở hai bước cuối (Bảng [18](BANG_CUOI_2026-12-26.md#bảng-18-det-viết-token-đầu-lúc-nào)).

![Viết token đầu lúc nào, và đặt nhiệt độ 4 ở ô nào](figures/fig_first_token.png)

Đặt nhiệt độ 4 ở đúng một ô cũng cho kết luận này. Ở ô đầu, số đáp án tăng thêm 0,82 và 0,86, còn Acc mất 8,63 và 7,28 điểm vì bản này chưa có tự chấm. Ở ô thứ hai, thứ ba và thứ tư thì số đáp án không tăng.

Khi hai bản nháp độc lập trả lời khác nhau, ít nhất 59% (LLaDA) và 60% (Dream) phần khác nhau đó gắn với token đầu. Ở văn bản mở con số này chỉ khoảng 19% và 27%, nên cách giải thích bằng token đầu chỉ dành cho câu trả lời ngắn.

### 5. Tự chấm giữ được Acc

Bảng từ Det tới OpenFirst ở trên là bằng chứng chính. Tự chấm có ích vì mô hình chấm tốt hơn đoán: điểm s xếp token đầu đúng lên trên token sai ở 76,2% (LLaDA) và 88,3% (Dream) số cặp, còn xác suất chỉ được 67,1% và 60,6%.

β là nút chỉnh giữa hai mục tiêu. Giảm từ 2,5 xuống 1 thì được 2,27 (LLaDA) và 2,62 (Dream) đáp án, nhưng Acc còn 58,4 và 62,6. Tăng lên 5 thì Acc là 64,1 và 70,4, còn 1,43 và 1,82 đáp án. T ít nhạy hơn: với T = 2 và T = 8, số đáp án là 1,76 và 1,99 trên LLaDA, 2,10 và 2,33 trên Dream, Acc từ 63,2 tới 64,1 và từ 67,1 tới 69,2. Các lượt này chạy hai seed, sau khi đã chốt T = 4 và β = 2,5 trên câu dev.

Danh sách token đầu còn cho đoán trước kết quả. Cộng xác suất của các token dẫn tới đáp án đúng là ra Acc, làm tương tự là ra số đáp án của tám bản nháp. Trên 21 lượt chạy của bốn mô hình, số đoán lệch số đo trung bình 1,2 điểm Acc và 0,05 đáp án:

![Đoán trước khi viết bản nháp và đo thật](figures/fig_predicted.png)

### 6. Văn bản mở

Trên 50 yêu cầu mở, OpenFirst có SVP cao nhất: 0,163 trên LLaDA và 0,181 trên Dream. Tám bản nháp của nó có trung bình 3,49 ý khác nhau trên LLaDA và 4,15 trên Dream. Det có 1,91 và 1,97, EGI (cao nhất trong các baseline) có 3,25 và 3,70. OpenFirst cũng có ít bản hỏng nhất trên hai mô hình này.

![Độ đa dạng và tỉ lệ bản hỏng ở văn bản mở](figures/fig_open.png)

Bớt bản hỏng là nhờ thứ tự viết. Giữ nguyên token đầu mà để phần còn lại theo thứ tự của Det thì tỉ lệ hỏng tăng từ 5,1% lên 11,3% trên LLaDA và từ 6,4% lên 17,1% trên Dream (hai seed).

Viết hẳn cả bài từ trái sang phải thì lại sinh ra lặp. Partner thử trên 10 yêu cầu mở: bản nháp dưới 12 từ giảm từ 81,2% xuống 13,8% trên Dream và từ 58,8% xuống 16,3% trên LLaDA, nhưng tỉ lệ lặp 4-gram tăng từ 1,3% lên 12,8% và từ 0,2% lên 5,1% ([WS-2](../../../results/phase_a5_plus/WS2_COMPLETE_ANALYSIS.md), bảng 2). OpenFirst chỉ viết 16 token đầu theo lối này.

So với EGI, chất lượng văn bản cũng cao hơn. Chấm mù trên thang 1 tới 5, OpenFirst được trung bình 3,29, EGI được 2,89, hơn 0,40 [0,16; 0,65]. Người chấm là Claude Opus 5.6, mỗi yêu cầu một bản nháp cho mỗi phương pháp. Các baseline khác chưa được chấm.

### So với mô hình viết từ trái sang phải

Mỗi mô hình khuếch tán được đặt cạnh một mô hình cùng cỡ viết từ trái sang phải. Bảng ghi số đáp án khác nhau hơn kém bao nhiêu khi hai bên có cùng số bản đúng, trên CoverageQA test:

| | so với T = 0,6 | so với T = 1 |
|---|---|---|
| Dream dùng Det, trừ Qwen2.5 | **+0,14** [0,05; 0,24] | −0,02 [−0,14; 0,09] |
| Dream dùng OpenFirst, trừ Qwen2.5 | **+1,05** [0,81; 1,30] | **+0,84** [0,61; 1,08] |
| LLaDA dùng Det, trừ Llama 3.1 | **−0,59** [−0,80; −0,40] | **−1,17** [−1,44; −0,90] |
| LLaDA dùng OpenFirst, trừ Llama 3.1 | +0,03 [−0,13; 0,18] | **−0,55** [−0,75; −0,37] |

Trên Dream, OpenFirst có nhiều đáp án hơn Qwen2.5 ở cả hai nhiệt độ. Trên LLaDA, nó chưa khác Llama 3.1 ở T = 0,6 và vẫn kém khi Llama chạy ở T = 1 (1,87 so với 2,54 đáp án, Acc 63,50 so với 61,05). Hai cặp Base ở Bảng [7](BANG_CUOI_2026-12-26.md#bảng-7-mô-hình-khuếch-tán-so-với-mô-hình-viết-từ-trái-sang-phải).

### Số đo có đáng tin không

Partner đã kiểm riêng phần này trong [Phase A](../../../docs/current/PHASE_A_FINAL_REPORT.md) (mục 2.4). Đổi từ luật so khớp mặc định sang luật chặt thì recall của các họ mô hình dịch đi gần như nhau, hai họ lệch nhau tối đa 0,53 điểm. Mô hình suy luận ngôn ngữ không tìm ra đáp án đồng nghĩa nào bị bỏ sót (0/76 và 0/63 trường hợp đem kiểm trên LLaDA). Hai mô hình nhúng khác xếp hạng 30 lượt chạy gần như BGE-M3, tương quan hạng 0,92 và 0,98.

Còn thiếu một bước: cách đếm ý của bài (BGE-M3, ngưỡng 0,85) chưa được so với nhãn của người. Partner mới so các mô hình khác trên NoveltyBench, khớp nhất là mô hình suy luận ngôn ngữ hai chiều, ARI 0,57 ([hiệu chỉnh](../../../results/option_a_calibration/OPTION_A_CALIBRATION_REPORT.md)).

## Mọi thí nghiệm đã chạy

Cột cuối dẫn tới bảng đầy đủ trong [BANG_CUOI_2026-12-26.md](BANG_CUOI_2026-12-26.md), 39 bảng, có khoảng tin cậy.

### Mình chạy

| Thí nghiệm | Kết quả chính | Bảng |
|---|---|---|
| So với 8 bộ giải mã khác trên hai mô hình Instruct, 5 seed | OpenFirst cao nhất về trung bình ở Acc, Recall@8, số đáp án và SVP | [1](BANG_CUOI_2026-12-26.md#bảng-1-kết-quả-chính-5-seed), [3](BANG_CUOI_2026-12-26.md#bảng-3-openfirst-trừ-từng-phương-pháp-cùng-câu), [15](BANG_CUOI_2026-12-26.md#bảng-15-giá-trị-p-của-openfirst-so-với-từng-phương-pháp), [26](BANG_CUOI_2026-12-26.md#bảng-26-từng-seed), [27](BANG_CUOI_2026-12-26.md#bảng-27-tám-bản-nháp-chứa-mấy-đáp-án-đúng-khác-nhau) |
| Như trên, hai mô hình Base | Cao nhất ở Recall@8 (14,75 và 15,79), số đáp án và SVP; Acc trung bình bằng Det | [2](BANG_CUOI_2026-12-26.md#bảng-2-hai-mô-hình-base) |
| Bỏ tự chấm | Acc giảm 14,82 (LLaDA), 18,29 (Dream), 14,41 điểm (Dream Base) | [4](BANG_CUOI_2026-12-26.md#bảng-4-bỏ-từng-phần), [4b](BANG_CUOI_2026-12-26.md#bảng-4b-từ-det-tới-openfirst-từng-bước), [21](BANG_CUOI_2026-12-26.md#bảng-21-bỏ-từng-phần-trên-dream-base) |
| Trả token đầu về luật gốc | Số đáp án còn 1,44 (LLaDA), 1,61 (Dream), 1,68 (Dream Base); SVP giảm 0,020 và 0,025 | [4](BANG_CUOI_2026-12-26.md#bảng-4-bỏ-từng-phần), [21](BANG_CUOI_2026-12-26.md#bảng-21-bỏ-từng-phần-trên-dream-base), [22](BANG_CUOI_2026-12-26.md#bảng-22-bỏ-từng-phần-trên-văn-bản-mở) |
| Ép bước viết token đầu | Bước 32 mất đáp án; từ bước 1 tới 24 số đáp án gần như không đổi | [5a](BANG_CUOI_2026-12-26.md#bảng-5a-ép-bước-viết-token-đầu) |
| Đặt nhiệt độ 4 ở đúng một ô | Chỉ ô đầu thêm đáp án; chưa có tự chấm nên Acc mất 8,63 và 7,28 điểm | [5b](BANG_CUOI_2026-12-26.md#bảng-5b-nhiệt-độ-4-ở-đúng-một-ô) |
| Đọc nhật ký giải mã của Det | Ở câu mà token đầu còn phân vân, Det viết nó ở bước 31,8 và 32,0; trên hai mô hình Base ở bước 13,6 và 16,5 | [18](BANG_CUOI_2026-12-26.md#bảng-18-det-viết-token-đầu-lúc-nào), [19](BANG_CUOI_2026-12-26.md#bảng-19-vì-sao-token-đầu-mất-lựa-chọn) |
| Khác nhau giữa hai bản nháp do đâu | Gắn với token đầu ít nhất 59% và 60% ở câu ngắn | [20](BANG_CUOI_2026-12-26.md#bảng-20-khác-biệt-giữa-hai-bản-nháp-gắn-với-token-đầu-tới-đâu) |
| Danh sách token đầu có gì | 4,4 tới 6,2 đáp án đúng có sẵn cho mỗi câu; tự chấm xếp đúng 73,5% tới 88,3% số cặp, xác suất 60,6% tới 70,4% | [16](BANG_CUOI_2026-12-26.md#bảng-16-danh-sách-token-đầu-chứa-gì) |
| Đoán kết quả từ danh sách | 21 lượt chạy, lệch trung bình 1,2 điểm Acc và 0,05 đáp án | [17](BANG_CUOI_2026-12-26.md#bảng-17-đoán-kết-quả-chỉ-từ-danh-sách-token-đầu) |
| Đổi β và T của OpenFirst | β nhỏ thêm đáp án, β lớn thêm Acc; T ít nhạy | [6](BANG_CUOI_2026-12-26.md#bảng-6-đổi-nhiệt-độ-hoặc-gấp-đôi-số-bước) |
| Tăng nhiệt độ, gấp đôi số bước cho Det, EGI, TLC | Không bản nào có cả Acc lẫn Recall@8 bằng OpenFirst | [6](BANG_CUOI_2026-12-26.md#bảng-6-đổi-nhiệt-độ-hoặc-gấp-đôi-số-bước), [12](BANG_CUOI_2026-12-26.md#bảng-12-các-kiểm-tra-khoá-trước-khác-của-lượt-b200) |
| Lấy tới 40 bản nháp | 8 bản OpenFirst có nhiều đáp án hơn 16 bản của mọi baseline trừ EGI trên hai mô hình Instruct; trên hai mô hình Base thì hơn cả EGI | [8](BANG_CUOI_2026-12-26.md#bảng-8-recall-khi-lấy-k-bản-nháp), [23](BANG_CUOI_2026-12-26.md#bảng-23-số-đáp-án-đúng-khác-nhau-khi-lấy-k-bản-nháp), [24](BANG_CUOI_2026-12-26.md#bảng-24-8-bản-nháp-openfirst-so-với-16-bản-nháp-của-phương-pháp-khác) |
| Văn bản mở | Nhiều ý hơn, ít bản hỏng hơn (câu 6 ở trên) | [13](BANG_CUOI_2026-12-26.md#bảng-13-văn-bản-mở-chi-tiết), [13b](BANG_CUOI_2026-12-26.md#bảng-13b-svp-tách-làm-hai-phần), [22](BANG_CUOI_2026-12-26.md#bảng-22-bỏ-từng-phần-trên-văn-bản-mở) |
| Chấm mù chất lượng văn bản mở | OpenFirst 3,29, EGI 2,89 | [14](BANG_CUOI_2026-12-26.md#bảng-14-chất-lượng-văn-bản-mở-chấm-mù) |
| So với mô hình viết từ trái sang phải (Qwen2.5, Llama-3.1) | Ở câu ngắn, OpenFirst trên Dream nhiều đáp án hơn Qwen ở cả hai nhiệt độ; trên LLaDA thì chưa khác Llama ở T = 0,6 và kém Llama ở T = 1. Ở văn bản mở, OpenFirst trên hai mô hình Instruct có SVP trung bình cao hơn cả hai, kể cả khi chúng chạy ở T = 1 | [7](BANG_CUOI_2026-12-26.md#bảng-7-mô-hình-khuếch-tán-so-với-mô-hình-viết-từ-trái-sang-phải), [25](BANG_CUOI_2026-12-26.md#bảng-25-văn-bản-mở-so-với-mô-hình-viết-từ-trái-sang-phải) |
| Chia câu hỏi theo số đáp án chuẩn | So với Det, câu có trên 5 đáp án chuẩn được thêm đáp án rõ rệt trên cả bốn mô hình; câu có 1 tới 5 đáp án chỉ rõ trên Dream | [35a](BANG_CUOI_2026-12-26.md#bảng-35a-theo-số-đáp-án-chuẩn-của-câu-hỏi), [35b](BANG_CUOI_2026-12-26.md#bảng-35b-openfirst-trừ-phương-pháp-khác-theo-số-đáp-án-chuẩn-của-câu-hỏi) |
| 24 câu ngắn của partner | Tuân thủ 0,945 trên LLaDA, 0,846 trên Dream | [10](BANG_CUOI_2026-12-26.md#bảng-10-24-câu-ngắn-của-partner) |
| Chi phí | 252 và 251 chuỗi (Det 256), 38 và 40 lần gọi mô hình (Det 32) | [9](BANG_CUOI_2026-12-26.md#bảng-9-chi-phí-cho-tám-bản-nháp), [28](BANG_CUOI_2026-12-26.md#bảng-28-số-chuỗi-và-số-lần-gọi-mô-hình-cho-tám-bản-nháp) |
| Chọn hằng số trên câu dev | β = 2,5 là giá trị lớn nhất đạt quy tắc đặt trước | [29](BANG_CUOI_2026-12-26.md#bảng-29-chọn-β-và-t-trên-câu-dev), [30](BANG_CUOI_2026-12-26.md#bảng-30-các-lựa-chọn-khác-trên-câu-dev), [31](BANG_CUOI_2026-12-26.md#bảng-31-các-lượt-chạy-thật-trên-câu-dev), [32](BANG_CUOI_2026-12-26.md#bảng-32-chọn-nhiệt-độ-cho-yêu-cầu-mở) |
| Tiêu chí khoá trước | Sau 5 seed, Dream đạt cả bảy, LLaDA đạt sáu | [11](BANG_CUOI_2026-12-26.md#bảng-11-tiêu-chí-khoá-trước), [12](BANG_CUOI_2026-12-26.md#bảng-12-các-kiểm-tra-khoá-trước-khác-của-lượt-b200) |

### Partner chạy

| Thí nghiệm | Kết quả chính | Câu của story |
|---|---|---|
| Tăng từ 8 lên 32 bản nháp | Tổng số đáp án 22,8 → 30,0 (Dream), 21,9 → 28,0 (LLaDA) | 1 |
| So với mô hình viết từ trái sang phải, cùng nhiệt độ | Hai mô hình khuếch tán Base ít đáp án hơn hẳn: 17 so với 43 (Dream), 21 so với 44 (LLaDA) | 1 |
| Thêm ngẫu nhiên vào thứ tự viết, bốn mô hình | Số đáp án tăng ở cả bốn, Acc đổi từ −3,75 tới +3,13 điểm | 2 |
| Như trên, văn bản mở | SVP trung bình tăng ở cả bốn: 0,113 → 0,166 (Dream), 0,133 → 0,136 (LLaDA), 0,132 → 0,175 (LLaDA2.0-mini), 0,063 → 0,079 (SDAR); khoảng tin cậy chứa 0 ở LLaDA và SDAR | 2, 6 |
| Thứ tự ngẫu nhiên khi T = 1, 32 bản nháp | Tổng số đáp án 37 → 48 trên LLaDA | 2 |
| Hai cách xếp hạng ô | Cùng số bản đúng mà khác số đáp án: 31 và 37 trên Dream | 2 |
| Đếm token ít khả dĩ được giữ lại | Xếp hạng ô trước khi rút giữ lại nhiều gấp 3,7 lần (Dream) và 7,5 lần (LLaDA) ở câu ngắn | 2 |
| Bảy phương pháp đã công bố trên hai tập test, và trên câu dev | Đa dạng nhất thì Acc thấp nhất | 3, 6 |
| Đổi riêng nhiệt độ và độ ngẫu nhiên của thứ tự | LLaDA: 24 đáp án và 104 bản đúng, thành 43 đáp án và 90 bản đúng khi đổi cả hai | 3 |
| Hoãn dấu kết thúc (EOSER) | Bớt bản nháp quá ngắn, nhưng lặp nhiều hơn và câu ngắn mất đáp án: 25 → 22 (Dream), 22 → 17 (LLaDA) | 3 |
| 24 câu cần trả lời ngắn, 32 bước | Tuân thủ 0,948 và 0,984 với bộ giải mã gốc, 0,792 và 0,854 với EOSER, 0,870 và 0,974 với DAEDAL (tự dừng sớm hơn) | 3 |
| Đổi tham số của EOSER và TAPS | EOSER: 22 tới 26 đáp án (Dream), 16 tới 17 (LLaDA) với mọi γ đã thử; TAPS trên Dream lần nào cũng 74 bản rỗng trên 160 và 7 đáp án | 3 |
| DAEDAL tự chọn số bước | Câu ngắn cần 20,3 (Dream) và 5,5 (LLaDA) lần gọi mô hình, văn bản mở 79,3 và 81,7 | 3 |
| Canvas trống, trước khi viết chữ nào | Dấu kết thúc là token khả dĩ nhất ở 86,9% (Dream) và 94,1% (LLaDA) số ô, 0% ở hai mô hình Base | 4 |
| Ghi lại từng bước giải mã | Dấu kết thúc đứng trước token đầu ở 75% (Dream) và 90% (LLaDA) số bản nháp | 4 |
| Cấm dấu kết thúc ở đúng ô đầu tiên | Dream: bản rỗng 74 → 0 trên 160, số đáp án 7 → 22 | 4 |
| Thay một dấu kết thúc sớm bằng chữ | Câu dài ra, số đáp án gần như đứng yên | 4 |
| Thêm ngẫu nhiên vào thứ tự ở lúc nào, văn bản mở | Trên Dream, ngẫu nhiên đều ở mọi bước cho SVP 0,100, chỉ ở bước đầu cho 0,065 (p = 0,011 sau khi chỉnh Holm); trên LLaDA 0,098 và 0,063, chưa chắc | 6 |
| Viết hẳn từ trái sang phải, văn bản mở | Hết phần lớn bản quá ngắn, nhưng lặp 4-gram tăng lên 12,8% (Dream) và 5,1% (LLaDA) | 6 |
| Kiểm tra cách đo | Đổi luật so khớp hoặc mô hình nhúng, kết luận không đổi | số đo |
| So cách chia nhóm ý với nhãn của người | Khớp nhất là mô hình suy luận ngôn ngữ hai chiều, ARI 0,57; BGE-M3 chưa được thử | số đo |

Cách đo, số đầy đủ và nguồn của từng dòng ở Bảng [34](BANG_CUOI_2026-12-26.md#bảng-34-các-thí-nghiệm-khác-của-partner). Bảng [33](BANG_CUOI_2026-12-26.md#bảng-33-baseline-đã-công-bố-hai-lượt-chạy) đặt số Phase C của partner cạnh số mình chạy lại. Các method partner từng thử (RCD, RAC, SAS, SN-COE) và vài lượt thử sớm bằng mô hình nén 4 bit không nằm trong bảng, vì chúng không phải baseline và không làm chứng cho câu nào của story.

### Chưa chạy

Chưa có số nào cho những phần dưới đây. Bài phải nói là chưa đo, hoặc làm thêm trước hạn nộp.

Cần GPU:

- Năm baseline EOSER, TAPS, TCT, DAEDAL và TLC khi cắt top-p 0,95 như OpenFirst.
- Bỏ từng phần trên LLaDA Base. Trên Dream Base mới có câu hỏi đóng, hai seed.
- Ba seed còn lại của LLaDA Base.
- Ép bước viết token đầu, và đặt nhiệt độ ở từng ô, trên hai mô hình Base.
- 30 câu ngắn của tập test. Mới chạy 24 câu ngắn dùng lúc phát triển.

Không phải chạy lại mô hình khuếch tán:

- Chấm chất lượng văn bản mở bằng người, và chấm các baseline khác ngoài EGI.
- So cách đếm ý của bài với nhãn của người. Partner đã có nhãn NoveltyBench và đã dùng BGE-M3, chỉ còn ghép hai phần.

## Phải ghi rõ trong bài

- "Giữ Acc" được kiểm bằng ngưỡng đặt trước: Acc trừ Det, cận dưới của khoảng tin cậy 95% không được thấp hơn −3 điểm. Hai mô hình Instruct đạt: +4,16 [−2,32; 10,61] trên LLaDA và +16,61 [10,16; 23,37] trên Dream. Hai mô hình Base chưa đạt vì khoảng còn rộng, gộp lại là +0,05 [−4,14; 4,41]. Với Base chỉ viết là Acc trung bình không giảm.
- "Acc cao nhất" là nói về trung bình. Trên hai mô hình Instruct, OpenFirst hơn DAEDAL, TCT và SRD từ 2,0 tới 2,9 điểm, nhưng khoảng tin cậy 95% đều chứa 0.
- Phần chắc hơn là độ đa dạng. SVP hơn mọi baseline trên cả hai mô hình Instruct, khoảng tin cậy nằm hẳn trên 0; riêng phần hơn EGI là nhờ ít bản hỏng, còn khoảng cách nghĩa trong cặp dùng được thì chưa thấy khác (Bảng [13b](BANG_CUOI_2026-12-26.md#bảng-13b-svp-tách-làm-hai-phần)). Recall@8 cũng hơn mọi baseline trên Dream. Trên LLaDA thì hơn mọi baseline trừ EGI (+0,37 [−1,42; 2,27]), mà Acc của EGI thấp hơn 9,58 điểm. So với chính OpenFirst khi token đầu giữ luật gốc (T = 0,6, không tự chấm), phần hơn về Recall@8 chắc chắn trên Dream (+3,81 [1,70; 6,05]) nhưng chưa chắc trên LLaDA (+1,15 [−1,03; 3,27]).
- Lượt đọc hai seed đầu tiên, Acc của Dream là 66,51, thấp hơn SRD do partner chạy (67,37). Năm seed thì được 67,84. Bài ghi cả hai lần đọc.
- Trên LLaDA Base, mọi phương pháp khác trừ Det đều có Acc cao hơn OpenFirst (61,0 tới 64,2).
- Trên hai mô hình Instruct, ở những câu mà token đầu còn phân vân, 99,6% (LLaDA) và 100% (Dream) bản nháp của Det để token đầu tới hai bước cuối. Trên Dream Base và LLaDA Base chỉ có 20,8% và 33,8%. Thứ tự viết của hai mô hình Instruct chỉ được ghi ở ba seed (Bảng [18](BANG_CUOI_2026-12-26.md#bảng-18-det-viết-token-đầu-lúc-nào)).
- Lấy nhiều bản nháp thì EGI bắt kịp về recall, từ 16 bản trên LLaDA và ở 40 bản trên Dream.
- Với 24 câu yêu cầu trả lời ngắn của partner, tỉ lệ tuân thủ là 0,945 trên LLaDA và 0,846 trên Dream, sát dưới mức 0,85 đặt trước.
- Không viết "mô hình khuếch tán lặp ý hơn mô hình viết từ trái sang phải" như một kết luận chung. Trên 20 câu validation của partner thì đúng với cả hai mô hình Base (17 so với 43 đáp án, 21 so với 44, [báo cáo cùng nhiệt độ](../../../results/phase_b_matched_temp/MATCHED_TEMP_REPORT.md)). Trên tập test, cùng nhiệt độ 0,6 và cùng số bản đúng, LLaDA dùng Det ít đáp án hơn Llama rõ rệt, còn Dream dùng Det thì không ít hơn Qwen.
- Trên LLaDA, OpenFirst ít đáp án hơn Llama 3.1 khi Llama chạy ở T = 1: kém 0,55 đáp án [0,37; 0,75] trên bản Instruct và 0,33 [0,17; 0,50] trên bản Base, tính ở cùng số bản đúng (Bảng [7](BANG_CUOI_2026-12-26.md#bảng-7-mô-hình-khuếch-tán-so-với-mô-hình-viết-từ-trái-sang-phải)).
- Với 24 câu chỉ có 1 tới 5 đáp án chuẩn, chưa kết luận được về Acc. So với Det, OpenFirst trung bình cao hơn trên hai mô hình Instruct (22,81 so với 13,65; 22,60 so với 14,38) và thấp hơn trên hai mô hình Base (20,00 so với 25,31; 15,63 so với 19,01). Cả bốn khoảng tin cậy đều chứa 0 (Bảng [35b](BANG_CUOI_2026-12-26.md#bảng-35b-openfirst-trừ-phương-pháp-khác-theo-số-đáp-án-chuẩn-của-câu-hỏi)).
- Phần lớn số validation của partner lấy từ 20 câu hỏi trở xuống (phần thay dấu kết thúc là 15 câu, phần viết hẳn từ trái sang phải là 10 yêu cầu mở) và đo trên những bộ giải mã khác Det. Nhiều hơn 20 câu chỉ có lượt chạy bảy baseline trên 30 câu dev (Bảng [31](BANG_CUOI_2026-12-26.md#bảng-31-các-lượt-chạy-thật-trên-câu-dev)), 24 câu cần trả lời ngắn và 100 yêu cầu NoveltyBench. Nên ghi là thí nghiệm thăm dò; phần xác nhận là số trên tập test.
- Hai tập test đã mở cho các bản trước của mình. Mọi hằng số của OpenFirst chọn trên câu dev.
- Danh sách 16 token và ba cách hỏi là tổ hợp tốt nhất trong 122 tổ hợp dò trên câu dev, nên phần hơn đo trên chính các câu đó (2,5 điểm Acc so với một cách hỏi và tám token) là lạc quan. Chọn trên một nửa câu rồi đọc trên nửa kia thì còn 1,5 điểm, trung bình 48 lần chia ngẫu nhiên (Bảng [30](BANG_CUOI_2026-12-26.md#bảng-30-các-lựa-chọn-khác-trên-câu-dev)).
- Mã gốc của EOSER, TLC, TCT, DAEDAL và TAPS không cắt top-p. Hàm gọi trong [adapters.py](../../../src/official_baselines/adapters.py) nhận top_p nhưng chỉ truyền cho EGI, nên số Phase C của partner cũng vậy. Mình chưa đo việc này ảnh hưởng tới Acc của năm phương pháp đó bao nhiêu.
- OpenFirst lệch khoá Phase II ở bốn chỗ: luật của token đầu (nhiệt độ 4 thay vì 0,6, cộng điểm tự chấm), thứ tự gần như cố định của 16 ô đầu, các lượt chạy thêm để tự chấm, và canvas ngắn hơn. Partner cần đồng ý trước.

## Dùng khi viết bài

- Phần method bằng tiếng Anh: [openfirst/method.tex](openfirst/method.tex) và [method.bib](openfirst/method.bib), xem nhanh ở [method.pdf](openfirst/method.pdf). Định nghĩa SVP bằng tiếng Anh nằm trong phụ lục của nó, chuyển được sang phần setup. Thuật toán cho phụ lục: [figures/algorithm.tex](figures/algorithm.tex).
- Bảng: 39 bảng [LaTeX](paper_tables_5seeds.tex), bản đọc nhanh ở [BANG_CUOI_2026-12-26.md](BANG_CUOI_2026-12-26.md) hoặc [bản PDF](BANG_CUOI_2026-12-26.pdf).
- Hình: chín hình kèm chú thích tiếng Anh viết sẵn trong [figures/figures_5seeds.tex](figures/figures_5seeds.tex); hình của method nằm trong method.tex. Hợp với trang đầu là [fig_teaser](figures/fig_teaser.pdf), với phần kết quả chính là [fig_story](figures/fig_story.pdf).
- Bản khoá ngày 24/12 viết công thức là q ∝ p^(1/4)·exp(2,5·s). Hai cách viết cho cùng một kết quả, vì log p chỉ khác z một hằng số.
