# Đáp án nào còn tiếp cận được khi đổi decoder? (bản đề xuất khi OpenFirst là method chính)

> Bản ngắn, số 5 seed: [OPENFIRST.md](OPENFIRST.md). Bài dưới đây là bản dài với số 2 seed, giữ lại để tra cứu. M3 và LFstart2 ở đây là các bản chạy thử, không phải baseline, và không còn trong bảng của bài.

Viết ngày 24/12/2026, theo khung của [doc 01 v3.4.3](../../../docs/v3.4.3_sw_vcd_acl2027/01_PROBLEM_SCOPE_AND_PAPER_STORY.md). Giữ tên bài, cách đo và ba đóng góp của partner; đổi RQ3 và phần phương pháp. Chưa sửa file nào của partner.

Số trong bài này là số trên tập test (CoverageQA 95 câu, InfChat 50 prompt, seed 404 và 505, tám bản nháp), trừ chỗ ghi "dev". Khoảng trong ngoặc vuông là khoảng tin cậy 95% theo cặp.

## 1. Cả bài trong một câu

> Trong mô hình khuếch tán, độ tự tin đang làm ba việc cùng lúc: quyết định **khi nào** ghi, ghi **lựa chọn nào**, và **tin** lựa chọn nào. Tách ba việc đó ra, cùng trọng số ấy đưa ra nhiều đáp án đúng gấp 1,8 lần (LLaDA) và 2,4 lần (Dream) mà độ chính xác không giảm.

Tiếng Anh, dùng được luôn: *Confidence plays three roles in a diffusion decoder. It decides when a token is written, which option is written, and which option is trusted. Separating the three lets the same weights reach 1.8 and 2.4 times as many distinct correct answers, with no loss in accuracy.*

Đây đúng là "Confidence-Role Entanglement" trong tên bài của partner, chỉ nói rõ ra thành ba vai trò đo được và tách được.

## 2. Mạch lập luận trong 30 giây

1. **Hiện tượng.** Hỏi Dream tám lần "kể một kim loại chuyển tiếp", bộ giải mã theo độ tự tin (Det) trả lời "Iron" cả tám lần. Trên 95 câu, tám bản nháp Det chỉ chạm từ ba đáp án đúng trở lên ở 6% (LLaDA) và 5% (Dream) số câu.
2. **Đáp án có sẵn trong mô hình.** Ngay ở bước đầu, tối đa 16 cách mở đầu khả dĩ nhất đã dẫn tới trung bình 4,4 (LLaDA) và 5,6 (Dream) đáp án đúng khác nhau. Tám bản nháp Det chỉ đưa ra 1,07 và 0,95.
3. **Các cách sửa hiện có chỉ được một bên.** EGI đa dạng nhưng Acc rơi xuống 54 và 47. SRD và DAEDAL chính xác nhưng gần như lặp một câu trả lời.
4. **Vì sao.** Một tín hiệu, độ tự tin, đang phải làm ba việc. Mỗi việc đo được và can thiệp được riêng (mục 3).
5. **Cách sửa.** OpenFirst giao mỗi việc cho một tín hiệu riêng: thứ tự đọc, xác suất đã làm phẳng, và điểm mô hình tự chấm.
6. **Kết quả.** Độ phủ ngang hoặc hơn baseline đa dạng nhất, Acc ngang baseline chính xác nhất, trên cả hai mô hình.

Cùng câu hỏi ở trên, tám bản nháp OpenFirst của Dream cho Iron, Titanium, Nickel, Manganese và Copper, cả tám đều đúng. (Câu này được chọn theo quy tắc cố định: câu đầu tiên theo mã số mà Det cho đúng một đáp án ở cả tám bản nháp trên cả hai mô hình.)

## 3. Ba việc của độ tự tin: phần chính của bài

| Việc | Det làm thế nào, hậu quả đo được | OpenFirst thay bằng | Đối chứng tách riêng việc này |
|---|---|---|---|
| **Khi nào ghi** | Ghi ô chắc chắn nhất trước, nên từ mở đầu bị ghi gần cuối: bước 31,6 và 31,9 trên 32. Tám bản nháp chỉ mở đầu bằng 2,4 và 2,1 token khác nhau | Viết từ mở đầu trước, rồi viết theo thứ tự đọc tới khi câu trả lời kết thúc | LFstart2 (chỉ đổi thứ tự, luật của mọi token giữ nguyên); `opendet` |
| **Ghi lựa chọn nào** | Dồn vào lựa chọn khả dĩ nhất. Lựa chọn này chỉ đúng ở 60% và 65% số câu, trong khi 89% và 82% số câu có ít nhất một lựa chọn đúng | Xác suất đã làm phẳng, p^(1/4) | `lead`, `nocheck` |
| **Tin lựa chọn nào** | Coi xác suất cao là đúng. Xác suất chỉ xếp đáp án đúng trên đáp án sai ở 67% và 61% số cặp | Điểm mô hình tự chấm câu trả lời viết nốt: xếp đúng 76% và 88% số cặp; hơn xác suất 9 điểm [3; 16] và 28 điểm [24; 32] | `beta0` (cùng bảng, bỏ tự chấm) |

Ba việc này kéo ngược nhau, nên sửa một việc là chưa đủ. Các bản bỏ từng phần đo được tác dụng của từng việc, và cả ba cùng chiều trên hai mô hình (CoverageQA test, seed 404 và 505):

| Đổi đúng một việc | LLaDA Acc | LLaDA số đáp án | Dream Acc | Dream số đáp án |
|---|---|---|---|---|
| Khi nào ghi: chỉ đổi thứ tự (LFstart2 trừ Det) | +2,4 [−1,1; 6,0] | **+0,37** [0,24; 0,51] | **+10,9** [6,4; 15,8] | **+0,72** [0,56; 0,89] |
| Ghi lựa chọn nào: làm phẳng (`beta0` trừ `nocheck`) | **−9,7** [−13,2; −6,3] | **+0,49** [0,30; 0,70] | **−9,1** [−12,8; −5,7] | **+0,60** [0,35; 0,85] |
| Tin lựa chọn nào: thêm tự chấm (OpenFirst trừ `beta0`) | **+16,1** [10,6; 21,8] | **−0,49** [−0,69; −0,31] | **+18,8** [14,2; 23,6] | **−0,39** [−0,64; −0,15] |

Làm phẳng mua thêm đáp án và trả bằng Acc. Tự chấm lấy lại nhiều hơn số Acc đã trả, nhưng cũng trả lại đáp án: trên LLaDA trả lại hết phần vừa mua (1,90, bằng `nocheck`), trên Dream còn giữ được 0,21. Trên cả hai mô hình, tổng ba việc vẫn hơn Det nhiều: 1,90 so với 1,07 và 2,26 so với 0,95. (`nocheck` không tốn chuỗi cho bảng nên canvas dài hơn, 62 so với 46 ô; hiệu ở dòng giữa gồm cả phần đó. Phần chỉ do làm phẳng, tính từ bảng, nằm ở mục 5.)

**Mỗi baseline chỉ sửa một phần, nên chỉ được một trục.** Bảng này dùng cho phần công trình liên quan; đối chiếu lại câu chữ với từng bài khi viết.

| Cách giải mã | Khi nào ghi | Ghi lựa chọn nào | Tin lựa chọn nào |
|---|---|---|---|
| Det | độ tự tin | luật gốc | độ tự tin |
| TLC, M3, LFstart2 | **sửa**: nhiệt độ vị trí, hoặc thiên hướng vị trí | luật gốc | độ tự tin |
| EOSER | **sửa**: hạ độ tự tin của dấu kết thúc sớm | luật gốc | độ tự tin |
| EGI | **sửa** ở bước đầu: chọn ô theo entropy | **sửa** một token: nhiệt độ 0,9 | không kiểm |
| TAPS | độ tự tin | **sửa**: thêm nhiễu ở các bước đầu | không kiểm |
| DAEDAL, TCT, SRD | ngưỡng độ tự tin | nghiêng về token xác suất cao | siết thêm bằng chính độ tự tin |
| **OpenFirst** | **thứ tự đọc** | **làm phẳng ở từ mở đầu** | **điểm tự chấm, không phải độ tự tin** |

Trong các baseline này, không cách nào thay độ tự tin bằng một tín hiệu khác ở vai thứ ba. Đó là chỗ mới của bài.

### Thuật toán, đủ để viết phần phương pháp

Đầu vào: câu hỏi, mô hình, K = 8 bản nháp, ngân sách B chuỗi (256 cho câu ngắn, 512 cho văn bản mở, bằng Det, EGI, TLC, TAPS, EOSER và M3; DAEDAL, TCT và SRD dừng sớm nên dùng ít hơn). Bước 1 tới 4 chạy một lần cho mỗi câu hỏi, chỉ đọc câu hỏi. Mã: [openfirst.py](lfcode/openfirst.py); bản LaTeX: `figures/algorithm.tex`.

1. **Nhìn.** Chạy mô hình một lần trên canvas trống. Lấy các token nội dung khả dĩ nhất ở ô đầu (nhiệt độ 1, trong top-p 0,95), tối đa 16, bỏ các dấu kết thúc. Gọi xác suất của chúng là p. Nếu chỉ có một token thì không lập bảng, ô đầu giữ luật gốc.
2. **Viết nốt.** Với mỗi token, điền phần còn lại của 16 ô bằng hai lượt chọn token khả dĩ nhất (lượt đầu điền ô thứ hai, lượt sau điền hết). Làm 8 token đầu bảng trước; nếu chưa tới một nửa trong số đó kết thúc trong 12 token thì đây là yêu cầu mở: giữ 8 token này, bỏ bước 3.
3. **Tự chấm.** Mô hình trả lời Yes/No về từng câu trả lời theo ba cách: có thoả mọi điều kiện của câu hỏi không; trong hội thoại, câu trả lời vừa rồi có đúng không; và trong danh sách tất cả câu trả lời (đọc xuôi và ngược, lấy trung bình). Mỗi cách cho log-odds, cắt ở ±6,9 (xác suất 0,999). s là trung bình ba cách.
4. **Lập bảng.** q = softmax(z/4 + 2,5·s), với z là logit của token đầu. Viết theo xác suất thì đó là q ∝ p^(1/4) · exp(2,5·s). Yêu cầu mở: s = 0.
5. **Viết.** Tám bản nháp độc lập, mỗi bước ghi hai ô. Bước đầu ghi ô đầu: bản nào mà bộ lấy mẫu gốc cho dấu kết thúc thì giữ dấu đó, bản khác rút từ q. Khi câu trả lời chưa kết thúc, 16 ô đầu được ghi lần lượt từ trái sang, ô thứ hai của mỗi bước lấy từ phía sau 16 ô này. Sau đó là LFstart2. Mọi token sau ô đầu: nhiệt độ 0,6, top-p 0,95.
6. **Trả chi phí.** Bước 1 tới 3 dùng R chuỗi (từ 1 tới 67; câu ngắn thường là 67, văn bản mở thường là 17) thì số bước viết là phần nguyên của (B − R)/8, canvas dài gấp đôi số bước. Tổng số chuỗi không vượt B.

Mọi hằng số (1/4; 2,5; tối đa 16 lựa chọn; 16 ô đầu viết từ trái sang; ngưỡng 12 token) được chốt trên câu dev và dùng chung cho cả hai mô hình.

## 4. Từ câu hỏi đến bằng chứng

| Câu hỏi | So với doc 01 | Bằng chứng đã có | Còn đợi |
|---|---|---|---|
| **RQ1.** Cùng trọng số, bộ giải mã theo độ tự tin bỏ lại bao nhiêu đáp án đúng? | Giữ | B1-A của partner (Dream, cùng 100 lượt đúng, 31 so với 37 nhóm). Tập test: 4,4 và 5,6 đáp án đúng có sẵn ở bước đầu, Det đưa ra 1,07 và 0,95 | Mô hình Base và mô hình trái sang phải: B200, nhóm B, H |
| **RQ2.** Việc nào của độ tự tin gây ra mất mát? | Gộp RQ2, RQ3a, RQ3b | (a) Khi nào ghi: LFstart2 trừ Det, cùng luật token, Recall@8 +3,45 [1,53; 5,64] và +4,76 [3,16; 6,43]. (b) Lựa chọn nào: replay của partner về lọc token (Dream 3,74 lần, LLaDA 7,52 lần); làm phẳng thêm 0,49 và 0,60 đáp án. (c) Tin lựa chọn nào: xác suất xếp đúng 67% và 61% số cặp, tự chấm 76% và 88%; bỏ tự chấm mất 16,1 và 18,8 điểm Acc | Ép bước ghi token đầu từ 1 tới 32, và làm phẳng từng ô: B200, nhóm D, E |
| **RQ3.** Tách ba việc ra thì tăng được độ phủ mà giữ được Acc không? | Đổi: thay cho RCD | Bảng ở mục 6 | Thêm ba seed, Dream Base, baseline ở nhiệt độ khác và gấp đôi số bước: B200, nhóm A, B, F, G |

## 5. Vì sao nó chạy được: hai công thức và một phép kiểm tra

**Đếm đáp án.** Gọi π_g là xác suất một bản nháp ra đáp án đúng g. Với K bản nháp độc lập:

Acc = Σ π_g,  số đáp án đúng khác nhau D_K = Σ [1 − (1 − π_g)^K].

Đây là công thức ở mục 3 bản thảo của partner. Ở cùng Acc, xác suất càng chia đều thì D_K càng lớn. Ví dụ với K = 8 và ba đáp án đúng: chia 70/5/5 cho Acc 80% và 1,67 đáp án; chia 20/20/20 cho 60% và 2,50; chia 30/25/25 cho 80% và 2,74. Phương pháp cần đi từ ô thứ nhất tới ô thứ ba, không phải ô thứ hai.

**Làm phẳng mất gì, tự chấm lấy lại gì.** Gọi p̃ là luật token đầu đã làm phẳng, w_j là trọng số tự chấm của lựa chọn j, c_j là xác suất lựa chọn đó dẫn tới câu trả lời đúng, và q_j ∝ p̃_j·w_j. Khi đó:

Acc(q) − Acc(p̃) = Cov_p̃(w, c) / E_p̃[w].

Tự chấm nâng Acc đúng khi trọng số của nó đi cùng chiều với sự đúng sai. Cùng công thức này, với w = p^(−3/4), cho biết làm phẳng làm giảm Acc bao nhiêu. Bảng q cũng là nghiệm duy nhất của bài toán: tối đa 2,5·E_q[log-odds tự chấm] − KL(q ‖ p̃), tức tin phần tự chấm hết mức mà vẫn ở gần luật đã làm phẳng.

**Đo trên 95 câu test.** Mỗi ô là Acc / số đáp án đúng khác nhau. "Từ bảng" chỉ dùng bảng của token đầu, có trước khi viết bản nháp nào.

| Luật của token đầu | LLaDA, từ bảng | LLaDA, chạy thật | Dream, từ bảng | Dream, chạy thật |
|---|---|---|---|---|
| Luật gốc, nhiệt độ 0,6 (`lead`) | 59,2 / 1,45 | 60,5 / 1,44 | 59,0 / 1,55 | 61,0 / 1,61 |
| Luật gốc, nhiệt độ 1 (`nocheck`) | 56,0 / 1,82 | 57,4 / 1,90 | 54,0 / 1,97 | 56,8 / 2,06 |
| Làm phẳng (`beta0`) | 47,1 / 2,32 | 47,7 / 2,39 | 43,2 / 2,48 | 47,7 / 2,66 |
| Làm phẳng rồi nhân điểm tự chấm (OpenFirst) | 63,8 / 1,89 | 63,8 / 1,90 | 68,0 / 2,25 | 66,5 / 2,26 |

**Bảng này đoán trước được kết quả.** Dự đoán cho ba bản `lead`, `nocheck`, `beta0` được ghi lại trước khi chúng chạy ([PREDICT_ABLATION.md](lfcode/PREDICT_ABLATION.md)). Cả 12 ô đều nằm trong khoảng tin cậy 95% của số thật, lệch trung bình 2,1 điểm Acc và 0,08 đáp án. Đọc chặt hơn, so theo từng câu, thì 8 trên 12 ô không lệch rõ. Bốn ô lệch đều ở Dream và bảng đều đoán thấp: Acc của ba bản thấp hơn thật 2,0 tới 4,5 điểm, số đáp án của `beta0` thấp hơn 0,18.

Vậy với câu trả lời ngắn và token đầu viết trước, kết quả của tám bản nháp gần như đã nằm trong bảng của token đầu. Đây là phần cơ chế của bài, mạnh hơn một bảng điểm. Hình: `figures/fig_predicted`.

## 6. Kết quả chính

| CoverageQA test | LLaDA Acc | LLaDA Recall@8 | LLaDA số đáp án | Dream Acc | Dream Recall@8 | Dream số đáp án |
|---|---|---|---|---|---|---|
| **OpenFirst** | **63,8** | **12,1** | **1,90** | 66,5 | **14,2** | **2,26** |
| Det | 59,2 | 6,7 | 1,07 | 51,3 | 5,9 | 0,95 |
| LFstart2 (chỉ đổi thứ tự) | 61,2 | 10,1 | 1,40 | 62,2 | 10,6 | 1,67 |
| M3 của partner | 60,1 | 9,1 | 1,26 | 61,1 | 10,5 | 1,57 |
| EGI (đa dạng nhất trong baseline) | 53,9 | 11,9 | 1,81 | 47,4 | 12,1 | 1,85 |
| DAEDAL | 61,8† | 9,4† | 1,25† | 66,3† | 8,9† | 1,35† |
| SRD (chính xác nhất trong baseline) | 62,1† | 4,7† | 0,62† | **67,4**† | 5,5† | 0,67† |
| TCT | 61,6† | 8,9† | 1,20† | 65,0† | 8,6† | 1,41† |
| TLC | 61,5 | 9,6 | 1,27 | 61,0† | 9,8† | 1,57† |

† trung bình của partner, cùng bộ câu. Các số còn lại: seed 404 và 505; riêng EGI và LFstart2 trên LLaDA là trung bình bốn seed (thêm 9191 và 9292), nên lệch nhẹ với bảng ở mục 3.

| OpenFirst trừ | LLaDA Acc | LLaDA Recall@8 | Dream Acc | Dream Recall@8 |
|---|---|---|---|---|
| Det | +4,6 [−1,6; 10,9] | **+5,5** [3,6; 7,5] | **+15,3** [8,8; 22,0] | **+8,4** [5,9; 11,3] |
| EGI | **+9,9** [4,7; 15,2] | +0,3 [−1,5; 2,1] | **+19,1** [14,5; 23,9] | **+2,1** [0,3; 3,8] |
| DAEDAL | +2,0 [−3,9; 8,0] | **+2,8** [0,1; 5,5] | +0,7 [−4,0; 5,8] | **+5,1** [2,8; 7,9] |
| M3 | +3,8 [−1,6; 9,0] | **+3,1** [0,8; 5,5] | **+5,4** [0,9; 10,3] | **+3,8** [1,3; 6,7] |

**Câu nên viết:** OpenFirst đạt độ phủ của baseline đa dạng nhất và độ chính xác của baseline chính xác nhất cùng một lúc. Mỗi baseline chỉ được một trong hai.

**Bỏ từng phần, ba kiểm tra khoá trước.**

| Kiểm tra | LLaDA | Dream |
|---|---|---|
| Tự chấm nâng Acc (OpenFirst trừ `beta0`) | **+16,1** [10,6; 21,8], đạt | **+18,8** [14,2; 23,6], đạt |
| Luật riêng của token đầu nâng Recall@8 (OpenFirst trừ `lead`) | +1,2 [−1,4; 3,9], **không đạt** | **+4,4** [1,5; 7,7], đạt |
| Thứ tự của phần còn lại nâng Acc (OpenFirst trừ `opendet`) | +0,4 [−0,7; 1,7], **không đạt** | +0,8 [−0,9; 2,5], **không đạt** |

- **Token đầu viết trước là đủ, với câu trả lời ngắn.** Cùng một bảng, viết phần còn lại theo thứ tự của Det cũng cho kết quả gần như vậy. Không viết "phải viết từ trái sang".
- **LLaDA, luật của token đầu.** Số đáp án tăng rõ (+0,46 [0,24; 0,69]), ở cùng số lượt đúng cũng tăng (+0,43 [0,22; 0,64]), nhưng Recall@8 thì chưa rõ. Hai số này chỉ là mô tả, không thay cho tiêu chí đã trượt.
- **So với cách đơn giản nhất**, rút token đầu ở nhiệt độ 1 rồi viết tiếp (`nocheck`): Acc của OpenFirst cao hơn 6,4 [1,6; 11,3] và 9,7 [5,3; 14,4] điểm. Số đáp án thì ngang trên LLaDA (0,00 [−0,16; 0,16]) và hơn trên Dream (+0,21 [0,05; 0,37]). Vậy trên LLaDA, thứ OpenFirst thêm vào là Acc.

**Gấp đôi số bản nháp cũng không bù được.** Các bản nháp độc lập, nên gộp hai seed lại là biết được số đáp án đúng khi viết từ 1 tới 16 bản, không cần chạy thêm. Đây là phân tích mô tả, làm sau khi đọc kết quả.

| Số đáp án đúng khác nhau | LLaDA, 4 bản | LLaDA, 8 bản | LLaDA, 16 bản | Dream, 4 bản | Dream, 8 bản | Dream, 16 bản |
|---|---|---|---|---|---|---|
| **OpenFirst** | **1,40** | **1,90** | **2,52** | **1,63** | **2,29** | **2,97** |
| EGI | 1,26 | 1,75 | 2,34 | 1,26 | 1,86 | 2,66 |
| LFstart2 | 1,12 | 1,43 | 1,78 | 1,28 | 1,66 | 2,07 |
| M3 | 1,01 | 1,26 | 1,57 | 1,22 | 1,56 | 1,93 |
| DAEDAL | 1,00 | 1,22 | 1,47 | 1,15 | 1,40 | 1,63 |
| Det | 0,89 | 1,06 | 1,25 | 0,82 | 0,95 | 1,07 |

Bốn bản nháp OpenFirst đã có nhiều đáp án đúng hơn mười sáu bản nháp Det. Tám bản OpenFirst hơn mười sáu bản DAEDAL (+0,43 [0,19; 0,66] và +0,65 [0,42; 0,89]) và mười sáu bản M3 (+0,33 [0,09; 0,57] và +0,36 [0,12; 0,60]). Riêng EGI thì mười sáu bản nhiều hơn tám bản OpenFirst (0,44 và 0,38 đáp án), đổi lại Acc thấp hơn 10 và 19 điểm.

**Ba chỗ chưa thắng, phải ghi:**
- Dream: Acc 66,5, kém SRD 0,9 điểm. SRD luôn cho cùng một câu trả lời ở cả tám bản nháp, nên chỉ có 0,67 đáp án đúng. Nếu chỉ cần một câu trả lời thì lựa chọn đứng đầu bảng của OpenFirst đúng ở 67,4% (LLaDA) và 70,5% (Dream) số câu, về trung bình cao hơn SRD trên cả hai mô hình (62,1% và 67,4%; chưa có kiểm định theo cặp). Đây là ước tính từ câu trả lời viết nốt trong bảng, không phải bản nháp thật, và chỉ để mô tả.
- LLaDA: Recall@8 cao hơn EGI 0,3 điểm, chưa đủ để nói là hơn. Phần hơn chắc chắn là Acc (+9,9).
- Ở cùng số lượt đúng, OpenFirst không trải rộng hơn EGI (+0,06 [−0,11; 0,22] và +0,08 [−0,06; 0,22]). Nó hơn EGI vì viết ít câu sai hơn: EGI cần 5,3 và 6,0 câu trả lời khác nhau để có 1,8 đáp án đúng, OpenFirst cần 3,8 câu để có 1,9 và 2,3.

**Văn bản mở (InfChat, 50 prompt, hai seed).**

| InfChat test | LLaDA SVP | LLaDA số ý khác nhau | LLaDA lặp | Dream SVP | Dream số ý khác nhau | Dream lặp |
|---|---|---|---|---|---|---|
| **OpenFirst** | 0,162 | 3,46 | 0,010 | 0,179 | 4,16 | 0,010 |
| Det | 0,081† | 1,76† | 0,001† | 0,081† | 1,92† | 0,012† |
| EGI | 0,142 | 3,29 | 0,016 | 0,151 | 3,52 | 0,020 |
| TLC | 0,135† | 3,07† | 0,019† | 0,137† | 3,28† | 0,023† |
| M3 của partner | 0,141 | 3,01 | 0,006 | 0,140 | 3,26 | 0,008 |
| LFstart2 (chỉ đổi thứ tự) | 0,138 | 3,02 | 0,004 | 0,142 | 3,27 | 0,010 |
| DAEDAL | 0,075† | 1,68† | 0,027† | 0,064† | 1,66† | 0,030† |
| SRD | 0,000† | 0,82† | 0,049† | 0,000† | 0,84† | 0,042† |
| TCT | 0,088† | 1,82† | 0,034† | 0,062† | 1,62† | 0,028† |
| TAPS | 0,098† | 2,29† | 0,053† | 0,081† | 2,05† | 0,033† |
| EOSER | 0,095† | 2,20† | 0,052† | 0,076† | 2,03† | 0,060† |

† trung bình của partner, cùng bộ prompt. SVP: hai bản nháp khác nghĩa nhau bao nhiêu (1 trừ cosine BGE-M3), trung bình trên mọi cặp; cặp nào có bản hỏng thì tính 0. Số ý khác nhau: số bản nháp hợp lệ và khác nghĩa nhau trong tám bản (cosine dưới 0,85). Lặp: tỷ lệ cụm 4 từ bị lặp.

| OpenFirst trừ | LLaDA SVP | LLaDA số ý khác nhau | Dream SVP | Dream số ý khác nhau |
|---|---|---|---|---|
| EGI | **+0,020** [0,003; 0,039] | +0,17 [−0,25; 0,60] | **+0,028** [0,007; 0,050] | **+0,64** [0,17; 1,10] |
| M3 | **+0,021** [0,003; 0,041] | **+0,45** [0,07; 0,87] | **+0,039** [0,019; 0,059] | **+0,90** [0,46; 1,37] |
| LFstart2 | **+0,023** [0,007; 0,042] | **+0,44** [0,01; 0,89] | **+0,037** [0,018; 0,056] | **+0,89** [0,47; 1,33] |

OpenFirst có SVP cao nhất trên cả hai mô hình và lặp dưới ngưỡng 0,02. **Phần hơn chủ yếu là nhờ ít bản nháp hỏng**: 92% (LLaDA) và 88% (Dream) số cặp có cả hai bản hợp lệ, so với 83% và 81% của EGI (+9,0 [3,7; 15,0] và +6,9 [0,4; 13,7] điểm). Tính riêng các cặp hợp lệ thì khoảng cách về nghĩa chỉ ngang EGI (−0,005 [−0,020; 0,009] và +0,016 [−0,006; 0,037]). Số ý khác nhau trên LLaDA cũng chỉ ngang EGI (EGI của partner cũng 3,46).

| Bản nháp hỏng, % | LLaDA: tổng | trống hoặc gần trống | lặp từ | từ chối | Dream: tổng | trống hoặc gần trống | lặp từ | từ chối |
|---|---|---|---|---|---|---|---|---|
| **OpenFirst** | **5,1** | 0,1 | 3,1 | 1,9 | **6,4** | 0,1 | 3,1 | 3,1 |
| LFstart2 | 12,0 | 2,8 | 2,1 | 7,1 | 14,0 | 5,4 | 3,9 | 4,8 |
| M3 | 12,4 | 3,9 | 2,9 | 5,6 | 14,1 | 7,9 | 3,1 | 3,1 |
| EGI | 10,8 | 2,2 | 6,2 | 2,2 | 12,0 | 3,1 | 7,0 | 1,9 |

**Đổi thứ tự kiểu LFstart2 thì chưa đủ cho văn bản mở**: SVP và số bản hỏng của nó chỉ ngang EGI và M3. OpenFirst ít bản hỏng hơn LFstart2 6,9 [2,8; 11,9] và 7,6 [2,1; 13,9] điểm. Phần hơn đó đến từ những gì OpenFirst thêm vào: bảng token đầu đã làm phẳng, 16 ô đầu viết từ trái sang, hoặc canvas ngắn hơn. Chưa tách được ba thứ này; `lead`, `nocheck`, `opendet` trên InfChat sẽ trả lời (B200, nhóm C2).

Với yêu cầu mở, OpenFirst không tự chấm vì không có câu trả lời ngắn để chấm; nó chỉ làm phẳng token đầu và viết theo thứ tự đọc. Nó tự nhận ra 38 (LLaDA) và 45 (Dream) trong 50 prompt là yêu cầu mở; 6 và 1 prompt có câu trả lời ngắn nên vẫn tự chấm; 6 và 4 prompt chỉ có một cách mở đầu nên giữ luật gốc. Vì vậy phần này không nói gì về vai tự chấm.

**Chất lượng, chấm mù thang 1–5** (300 đoạn, mỗi đoạn một bản nháp ngẫu nhiên, che tên phương pháp và mô hình; người chấm là Claude, chưa có người thật chấm): OpenFirst 3,50 (LLaDA) và 3,08 (Dream), M3 3,26 và 2,84, EGI 2,92 và 2,86. Gộp hai mô hình, OpenFirst hơn EGI 0,40 điểm [0,16; 0,65]; so với M3 thì chưa rõ (+0,24 [−0,03; 0,52]).

**Chi phí.** Mỗi câu hỏi đóng đưa 251 chuỗi qua mô hình (Det, EGI, TLC, M3: 256), gọi mô hình 38 và 40 lần (Det: 32), mất 6,4 và 5,3 giây trên A30 (Det 7,8 và 8,2; EGI 5,2 và 5,3). DAEDAL, TCT và SRD rẻ hơn nhiều vì dừng sớm; DAEDAL dùng trung bình 74 (LLaDA) và 61 (Dream) chuỗi cho tám bản nháp.

## 7. Ba đóng góp

- **C1. Hiện tượng (giữ, thêm số).** Tách tỷ lệ đúng khỏi độ phủ, và đo phần đáp án có sẵn trong mô hình mà bộ giải mã không đưa ra.
- **C2. Cơ chế (giữ tên, nói rõ hơn).** Độ tự tin đóng ba vai: thứ tự, lựa chọn, đúng sai. Mỗi vai có một can thiệp riêng trên cùng trọng số. Kết quả về lọc token và về dấu kết thúc của partner nằm trong hai vai đầu.
- **C3. Phương pháp (đổi: OpenFirst thay RCD).** *Correctness-aware early exploration*: khám phá sớm, ở từ mở đầu, có trọng số theo điểm mô hình tự chấm. Không huấn luyện, không nhãn, tám bản nháp độc lập, không chấm lại sau khi viết.

Tiếng Anh, thay cho đoạn "We make three contributions" trong bản thảo:

> We make three contributions. **First**, we show that confidence-ordered decoding leaves most of a model's correct answers behind, separating the accuracy of single draws from the number of distinct correct answers they reach. **Second**, we identify three roles that confidence plays at every write (when, which, and whether to trust) and intervene on each one with the weights held fixed. **Third**, we introduce OpenFirst, a decoder that gives each role its own signal, and show that a table computed before any draft is written predicts accuracy and coverage of its ablations, on average within 2.1 points and 0.08 answers.

## 8. Giữ, đổi, thêm so với doc 01

| Phần | Quyết định | Vì sao |
|---|---|---|
| Tên bài, định nghĩa độ phủ, equal-hit, SVP | Giữ | Đúng và đã dùng cho mọi bảng |
| RQ1, đối chiếu B1-A | Giữ | Là phần mở đầu của RQ1 |
| RQ2 (lọc token) và công thức chấp nhận | Giữ, đặt trong vai "lựa chọn nào" | Giải thích vì sao các bộ giải mã chọn ô theo token vừa rút, như DAEDAL, gần như lặp lại câu trả lời khả dĩ nhất |
| RQ3a (thứ tự), RQ3b (dấu kết thúc) | Giữ, đặt trong vai "khi nào ghi" | LFstart2 và M3 là bằng chứng: chỉ đổi thứ tự đã lấy lại một phần độ phủ |
| M3 RAC(3,18), LFstart2 | Giữ, làm bản đúng khoá và làm đối chứng thứ tự | OpenFirst dựng trên LFstart2: hết phần mở đầu thì bộ giải mã chính là LFstart2, vẫn dùng thiên hướng vị trí và phần tránh dấu kết thúc sớm của partner |
| RCD | Chuyển xuống phụ lục, ghi là kết quả âm | Không qua cổng A |
| OpenFirst | Thêm, làm phương pháp chính | Tách cả ba vai |
| Khoá Phase II | Cần một bản khoá mới | Doc 04 cho đổi khoá nếu có phiên bản mới, lý do và thời điểm trước dữ liệu tiếp theo: [PREREG_FIRST.md](lfcode/PREREG_FIRST.md) (16:31) và [PREREG_B200.md](lfcode/PREREG_B200.md) (16:52) đóng vai trò này. Partner nên đọc và đồng ý |

## 9. Bốn chỗ OpenFirst lệch khoá Phase II, ghi thẳng trong bài

1. Luật của token đầu không còn là luật của mô hình: đã làm phẳng và nhân điểm tự chấm. Mọi token sau giữ nguyên nhiệt độ 0,6 và top-p 0,95. Xác suất kết thúc ngay ở ô đầu cũng giữ nguyên.
2. Thứ tự của 16 ô đầu gần như cố định, không còn là thiên hướng mềm. Với câu trả lời ngắn, chỗ lệch này không cho thấy tác dụng (mục 6). Nếu muốn bớt một chỗ lệch thì đây là chỗ dễ bỏ nhất: viết token đầu rồi quay về LFstart2 ngay. Bản đó chưa chạy; phải chọn trên câu dev và khoá lại, không lấy từ kết quả test này.
3. Có thêm lượt chạy để viết nốt và tự chấm. Số chuỗi vẫn không vượt Det, nhưng số lần gọi nhiều hơn 20 tới 24%.
4. Canvas ngắn hơn: 46 thay cho 64 ô, và 122 thay cho 128 ô với văn bản mở.

Bản đúng khoá là LFstart2. Trong bài nên có cả hai: LFstart2 cho câu "chỉ đổi thứ tự được bao nhiêu", OpenFirst cho câu "tách cả ba vai được bao nhiêu".

## 10. LLaDA và Dream khác nhau ở đâu

| | LLaDA | Dream | Ý nghĩa |
|---|---|---|---|
| Acc của Det | 59,2 | 51,3 | Dream hay viết phần sau của câu trả lời trước rồi mới viết từ mở đầu, nên hay hỏng. Trên 120 câu dev, Det đúng 79% và 44%; chỉ cần viết từ mở đầu sớm là 83% và 86%. Kém do cách giải mã, không phải do thiếu kiến thức |
| Đáp án đúng có sẵn trong tối đa 16 lựa chọn | 4,4 | 5,6 | Dream có nhiều phần để lấy lại hơn |
| Tự chấm xếp đúng số cặp đúng–sai | 76% | 88% | Dream chấm giỏi hơn, nên được lợi nhiều hơn |
| Mức tăng Recall@8 so với Det | +5,5 | +8,4 | Khớp với hai dòng trên |
| Luật riêng của token đầu (OpenFirst trừ `lead`), Recall@8 | +1,2 [−1,4; 3,9] | +4,4 [1,5; 7,7] | Dream được lợi rõ, LLaDA chưa rõ |
| Bỏ tự chấm, Acc mất | 16,1 [10,6; 21,8] | 18,8 [14,2; 23,6] | Cả hai đều cần tự chấm |
| SVP trên văn bản mở, so với EGI | +0,020 [0,003; 0,039] | +0,028 [0,007; 0,050] | Cùng chiều ở cả hai |
| Điều khoá trước chưa đạt | Recall@8 hơn EGI một cách chắc chắn; luật token đầu nâng Recall@8; thứ tự phần còn lại nâng Acc | Acc cao hơn SRD; thứ tự phần còn lại nâng Acc; kiểm tra M2 về lựa chọn còn lại (mục 11) | Báo riêng từng mô hình, không gộp để che |

Cùng một cấu hình cho cả hai mô hình.

## 11. Viết được và không được viết

**Viết được**
- Cùng trọng số, đổi cách giải mã làm số đáp án đúng tăng 1,8 và 2,4 lần, Acc không giảm quá 3 điểm (tiêu chí khoá trước, đạt trên cả hai mô hình).
- Đạt độ phủ của EGI với Acc cao hơn 10 và 19 điểm; đạt Acc của DAEDAL với Recall@8 cao hơn 3 và 5 điểm.
- Không baseline nào hơn OpenFirst ở cả Acc lẫn Recall@8.
- Mỗi vai của độ tự tin có tác dụng riêng, cùng chiều trên hai mô hình (bảng thứ hai của mục 3).
- Bảng của token đầu, lập trước khi viết, đoán được Acc và số đáp án của các bản bỏ từng phần (mục 5).
- Trên văn bản mở, SVP cao hơn mọi baseline trên cả hai mô hình; hơn EGI và M3 với khoảng tin cậy không chứa 0. Phải nói kèm: phần hơn chủ yếu là nhờ ít bản nháp hỏng hơn.
- Một phần của sự đồng nhất hoá đến từ cách giải mã và sửa được mà không huấn luyện lại. Đây là chỗ bài khớp với chủ đề "Homogenization and Knowledge Collapse" của ACL 2027.

**Không được viết**
- "Vượt mọi baseline ở mọi chỉ số": sai ở Acc của Dream (SRD), và chưa chắc ở Recall@8 của LLaDA (EGI).
- "Văn bản mở khác nghĩa nhau hơn mọi baseline". Các bản hợp lệ của OpenFirst khác nghĩa nhau ngang EGI, không hơn.
- "Token đầu quyết định độ đa dạng" như quy luật chung. Chỉ đúng cho câu trả lời ngắn khi token đầu được viết trước: giữ nguyên luật của mọi token (`lead`), ít nhất 59% [53; 66] (LLaDA) và 60% [53; 68] (Dream) khác biệt giữa hai câu trả lời gắn với token đầu (kiểm tra M5 khoá trước, đạt). Với văn bản mở chỉ còn 19% [13; 25] và 27% [21; 32].
- "Det nghèo đáp án vì mất lựa chọn đúng ở token đầu". Tới lúc Det ghi token đầu, số lựa chọn còn 51% [42; 60] trên LLaDA và 75% [58; 96] trên Dream so với canvas trống, nhưng phần mất chủ yếu là lựa chọn sai: 87% và 96% lựa chọn đúng còn nguyên (Bảng 6 của [bảng cuối](BANG_CUOI_2026-12-24.md)). Trên Dream, kiểm tra khoá trước "đã mất lựa chọn" (M2, cận trên dưới 80%) không đạt.
- "Phải viết cả câu trả lời từ trái sang". Với câu trả lời ngắn chỉ cần token đầu viết trước (mục 6).
- "Viết từ trái sang nên ít bản nháp hỏng". Chưa biết phần nào của OpenFirst tạo ra điều đó.
- "Cùng chi phí với mọi baseline". Viết: cùng số chuỗi với Det, EGI, TLC và M3, nhiều hơn 20 tới 24% số lần gọi; DAEDAL, TCT và SRD rẻ hơn.
- "Đúng khoá của partner", hoặc "tập test chưa từng được mở". Hai tập test đã mở cho các bản trước; hằng số của OpenFirst chỉ chọn trên câu dev.

## 12. Phản biện sẽ hỏi gì

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Hơn chỉ vì tính toán nhiều hơn? | Số chuỗi không hơn Det, EGI, TLC và M3. Det, M3 và DAEDAL viết gấp đôi số bản nháp vẫn ít đáp án đúng hơn (Det và M3 khi đó tốn 512 chuỗi, OpenFirst 251). DAEDAL dừng sớm nên rẻ hơn mỗi bản; năm seed trên B200 cho đọc tới 40 bản, đủ để so ở cùng số chuỗi. Kiểm tra thêm: cho baseline gấp đôi số bước | Mục 6; B200, nhóm G |
| Tăng nhiệt độ của baseline là được? | Nhiệt độ cao tăng đa dạng nhưng mất Acc | B200, nhóm F |
| Chỉ cần rút token đầu ở nhiệt độ 1 là được? | Cách đó cho 1,90 và 2,06 đáp án, OpenFirst 1,90 và 2,26, nhưng Acc của nó thấp hơn 6,4 [1,6; 11,3] và 9,7 [5,3; 14,4] điểm | Mục 6; `nocheck` |
| Sao không lọc các bản nháp sau khi viết? | OpenFirst không chấm lại và không chọn lại; bảng lập một lần từ câu hỏi, nên tám bản nháp vẫn độc lập và công thức D_K còn đúng | Mục 5 |
| Có phải chọn hằng số trên tập test? | Không: quy tắc chọn ghi trong bản khoá, chỉ dùng câu dev. Kiểm tra mạnh nhất là Dream Base, mô hình chưa bản nào của mình chạy qua | [PREREG_FIRST.md](lfcode/PREREG_FIRST.md); B200, nhóm B |
| Đa dạng nên đến từ thứ tự, không phải từ luật token ([OSE](https://arxiv.org/abs/2612.30508))? | Mình đo cả hai phần. Chỉ đổi thứ tự cho +3,4 và +4,8 điểm Recall@8. Mở đầu bằng bảng thêm 2,0 [−0,4; 4,6] và 3,6 [1,5; 6,4]; ở cùng số lượt đúng, thêm 0,42 [0,24; 0,62] và 0,47 [0,28; 0,67] đáp án | Bảng 2 của bài |
| Chỉ dùng được cho câu trả lời ngắn? | Không: trên văn bản mở, SVP cao nhất trên cả hai mô hình (0,162 và 0,179; baseline cao nhất 0,146 và 0,156). Nhưng phần giải thích bằng token đầu thì chỉ cho câu trả lời ngắn | Mục 6 |
| Mô hình tự chấm là chuyện cũ? | Đúng, bản thân việc tự chấm không mới: [P(True)](https://arxiv.org/abs/2207.05221) và [beam search có tự chấm](https://arxiv.org/abs/2305.00633) đã làm trên mô hình viết từ trái sang. Cái mới là chỗ dùng: trong mô hình khuếch tán, độ tự tin vừa xếp thứ tự ghi vừa chọn đáp án, và mình thay riêng vai "tin" bằng điểm tự chấm. Chấm một lần trước khi viết nên các bản nháp vẫn độc lập. Bỏ nó thì mất 16 và 19 điểm Acc | Mục 3, 5, 6; `beta0` |
| Vì sao là ô đầu, không phải ô khác? | Làm phẳng từng ô một rồi so | B200, nhóm E |

Bài liên quan phải trích và nói rõ chỗ khác: OSE, EGI, TLC/TCT, DAEDAL, SRD, P(True), beam search có tự chấm, [Early Decisions Matter](https://arxiv.org/html/2604.10567), [REFT](https://arxiv.org/abs/2605.28295), [Self-Repulsion](https://arxiv.org/abs/2609.39560) (các bản nháp của họ nhìn nhau, của mình thì không). Danh sách đầy đủ ở [STORY_UPGRADE.md](STORY_UPGRADE.md).

## 13. Bố cục 8 trang

1. **Mở bài** (1 trang). Ví dụ kim loại chuyển tiếp, ba vai của độ tự tin, ba đóng góp. Hình 1: cùng một câu hỏi, tám bản nháp của Det và của OpenFirst (`figures/fig_teaser`; bảng có thêm bộ giải mã khác: `figures/example_table.tex`).
2. **Công trình liên quan** (0,75).
3. **Đo độ phủ** (0,75). Mục 3 của partner, thêm công thức hiệp phương sai.
4. **Ba vai của độ tự tin** (2). RQ1, rồi RQ2 theo thứ tự: khi nào ghi, lựa chọn nào, tin lựa chọn nào. Hình 2: dự đoán từ danh sách token đầu và kết quả thật (`figures/fig_predicted`). Hình 3: ép bước ghi token đầu từ 1 tới 32 (`figures/fig_first_token`).
5. **OpenFirst** (1). Thuật toán, bảng của token đầu, chi phí, bốn chỗ lệch khoá.
6. **Kết quả** (2). Bảng 1 kết quả chính. Hình 4: mặt phẳng Acc và Recall@8 (`figures/fig_plane_5seeds`) và số đáp án đúng theo số bản nháp (`figures/fig_more_drafts`). Bảng 2 bỏ từng phần. Văn bản mở. Mô hình Base. Mọi bảng ở dạng LaTeX: [paper_tables_5seeds.tex](paper_tables_5seeds.tex).
7. **Giới hạn và kết luận** (0,5).
8. **Phụ lục.** Dấu kết thúc làm mất lựa chọn của token đầu thế nào (`figures/fig_first`, Bảng 6), RCD, chi phí, chấm mù.

## 14. Abstract tiếng Anh (nháp, điền nốt khi đủ số)

> Ask a diffusion language model the same question eight times and it mostly repeats itself. On 95 questions with many valid answers, eight samples from a confidence-ordered decoder reach three or more distinct correct answers on only 6% (LLaDA) and 5% (Dream) of questions, although the model's likeliest openings, sixteen at most, already lead to 4.4 and 5.6 distinct correct answers on average. Existing decoders trade one failure for another: the diverse ones are less accurate and the accurate ones repeat. We trace this to confidence playing three roles at once. It decides when a token is written, which option is written, and which option is trusted. Changing only the first role, with every token's sampling law untouched, recovers part of the missing coverage. We then introduce OpenFirst, which separates all three. It writes the opening token first, flattens the model's distribution over openings, and weights each opening by the model's own check of the short answer it leads to. Samples stay independent, and no training, labels or reranking are needed. Recall@8 rises from 6.7 to 12.1 on LLaDA and from 5.9 to 14.2 on Dream, while accuracy goes from 59.2 to 63.8 and from 51.3 to 66.5; without the self-check it drops by 16 and 19 points. OpenFirst matches or exceeds the coverage of the most diverse baseline with 10 and 19 points more accuracy, and on open-ended prompts it scores highest on semantic variety over valid drafts, mostly because fewer drafts break.
