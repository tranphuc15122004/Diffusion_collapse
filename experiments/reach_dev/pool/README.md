# Pool: OpenFirst và các method khác cho dLLM

## Đọc nhanh cho partner (27/12/2026, đã có kết quả B200)

**Đọc [OPENFIRST.md](OPENFIRST.md) là đủ** (có [bản PDF](OPENFIRST.pdf), 14 trang): story, method trong một công thức, chỗ mới so với các phương pháp có sẵn, bằng chứng cho từng câu của story, và danh sách mọi thí nghiệm hai bên đã chạy.

Story: OpenFirst giữ Acc và tăng số đáp án đúng khác nhau trong tám bản nháp.

![Tám bản nháp cho cùng một câu hỏi, Dream Instruct](figures/fig_teaser.png)

| Det → OpenFirst | Acc, % | Số đáp án đúng khác nhau | SVP, văn bản mở |
|---|---|---|---|
| LLaDA Instruct | 59,34 → 63,50 | 1,06 → 1,87 | 0,085 → 0,163 |
| Dream Instruct | 51,24 → 67,84 | 0,99 → 2,27 | 0,089 → 0,181 |
| Dream Base | 66,74 → 66,76 | 1,57 → 2,37 | 0,155 → 0,211 |
| LLaDA Base | 59,54 → 59,61 | 1,54 → 2,69 | 0,172 → 0,203 |

CoverageQA test (95 câu) và InfChat test (50 prompt), năm seed, riêng LLaDA Base hai seed. SVP là khoảng cách nghĩa trung bình giữa hai bản nháp, cặp nào có bản hỏng thì tính 0 ([cách tính và cách đọc](OPENFIRST.md#các-số-đo)). Trên hai mô hình Instruct, OpenFirst có trung bình cao nhất ở Acc, Recall@8, số đáp án và SVP. Chỗ chưa chắc: Acc hơn DAEDAL, TCT và SRD nhưng khoảng tin cậy còn chứa 0; Recall@8 trên LLaDA chưa chắc hơn EGI; SVP hơn EGI nhờ ít bản hỏng, khoảng cách nghĩa thì chưa thấy khác; Acc trên hai mô hình Base trung bình chỉ bằng Det.

Dùng cho bài: [phần method tiếng Anh](openfirst/method.tex) ([xem PDF](openfirst/method.pdf)), [chín hình kèm chú thích](figures/figures_5seeds.tex), [39 bảng LaTeX](paper_tables_5seeds.tex). Đọc mọi bảng kèm khoảng tin cậy ở [BANG_CUOI_2026-12-26.md](BANG_CUOI_2026-12-26.md) ([bản PDF](BANG_CUOI_2026-12-26.pdf)).

### Cần partner quyết
1. **Bốn chỗ OpenFirst lệch khoá Phase II**: luật của token đầu (nhiệt độ 4 thay vì 0,6, cộng điểm tự chấm), thứ tự của 16 ô đầu, lượt chạy thêm để tự chấm, canvas ngắn hơn. Đồng ý thì cần một phiên bản khoá mới. Chỗ thứ hai nên giữ: bỏ nó thì bản nháp hỏng ở văn bản mở tăng từ 5,1% lên 11,3% (LLaDA) và từ 6,4% lên 17,1% (Dream).
2. **RQ3 và đóng góp thứ ba** đổi từ RCD sang OpenFirst, RCD xuống phụ lục ghi là kết quả âm.

### B200: phần nào đã có số
Gói [b200/](b200/) đã chạy xong. Một số phần của `scripts/run_phase_c_expansion_b200.sh` vì vậy đã có số, không cần chạy lại. M3 và LFstart2 là các bản chạy thử, không phải baseline, nên không có trong bảng của bài.

| Phần trong script của partner | Đã có từ gói này, trên CoverageQA test và InfChat test | Chưa có |
|---|---|---|
| Wave 1A: Instruct, nhiệt độ 0,6 | M3 và LFstart2, 5 seed | RCD, `lf_hnr`; bộ 30 câu ngắn |
| Wave 1B: Qwen2.5 và Llama-3.1 Instruct, 0,6 | cả hai, 5 seed | bộ 30 câu ngắn |
| Wave 2: nhiệt độ 1,0 | Qwen2.5 và Llama-3.1 Instruct, 5 seed | mô hình khuếch tán ở 1,0 (gói này có Det, TLC và LFstart2 ở 0,9, 1,2 và 1,5, chỉ trên CoverageQA, 2 seed); bộ 30 câu ngắn |
| Wave 3: mô hình Base | ở 0,6: Det, EGI, TLC, TAPS, EOSER và M3 (Dream Base 5 seed, LLaDA Base 2 seed); Qwen2.5 và Llama-3.1 Base ở 0,6 và 1,0, 5 seed | RCD, `lf_hnr`; mô hình khuếch tán ở 1,0 |

- `lf_hnr`: HNR cho các bản nháp nhìn nhau. Bên mình đã chốt tám bản nháp phải độc lập, nên HNR không còn là ứng viên. Nếu B200 chật thì bỏ bản này trước.
- `lfstart2` trong bộ chạy của partner cùng luật với bản ở đây (đã đối chiếu mã: τ 0,15; λ 18; η 0,05; sàn từ bước 2, chỉ ở ô trái nhất). Phải giữ mã này, vì OpenFirst dùng thứ tự viết của nó cho phần sau 16 token đầu.

### Nếu chạy mã ở đây với `src/` mới
Mọi số ở trên chạy với `src/` của commit `4a7f3c2`, và gói B200 mang sẵn bản đó. Từ `88c5279`, bộ lấy mẫu không còn trả `sample_probs`, `raw_probs` khi thứ tự là Det. OpenFirst, `beta0`, `nocheck` và `lead` dựng trên LFstart2 nên vẫn nhận đủ hai bảng này. Đối chứng `opendet` thì hỏng, trừ khi truyền `keep_full_probs=True`. Đã thử bằng một mô hình giả nhỏ: với thứ tự Det, bản cũ có bảng ở 8/8 bước, bản mới 0/8.

### Chưa có trong repo
- Kết quả từng câu. Repo này công khai nên chỉ đưa bảng tổng.
- Script xếp hàng đợi trên máy chủ A30 (`go_*.sh`, `pull.sh`): chỉ chạy được trên máy đó.
- Hai tập để dành cho lần kiểm cuối. 63 câu cuối của `newq2/newq2.jsonl` chưa chạy lần nào. 60 prompt mở (`newopen`) thì đã chạy một phần: đêm 23/12 sinh bản nháp cho 41 prompt, trên LLaDA, một seed, với EGI, TLC và ba bản thử có trước OpenFirst. Chưa ai chấm hay đọc các bản nháp đó ([PREREG.md](lfcode/PREREG.md), tiêu chí N4). 19 prompt còn lại chưa chạy.

## Lần đọc trước (24/12/2026, hai seed, chạy trên A30)

Cùng method, hai seed đầu tiên. Không huấn luyện, không nhãn, không chấm lại sau khi viết. Một cấu hình cho cả LLaDA và Dream, khoá trước rồi mới chạy tập test, và chỉ chạy một lần.

| Tập test, seed 404 và 505 | LLaDA Acc | LLaDA Recall@8 | LLaDA SVP | Dream Acc | Dream Recall@8 | Dream SVP |
|---|---|---|---|---|---|---|
| **OpenFirst** | **63,8** | **12,1** | **0,162** | 66,5 | **14,2** | **0,179** |
| EGI | 53,9 | 11,9 | 0,142 | 47,4 | 12,1 | 0,151 |
| DAEDAL | 61,8† | 9,4† | 0,075† | 66,3† | 8,9† | 0,064† |
| SRD | 62,1† | 4,7† | 0,000† | **67,4**† | 5,5† | 0,000† |
| Det | 59,2 | 6,7 | 0,081† | 51,3 | 5,9 | 0,081† |

Acc và Recall@8: CoverageQA, 95 câu. SVP: InfChat, 50 prompt. † là trung bình Phase C của partner; các số còn lại là bên mình chạy lại. Trên LLaDA, EGI của CoverageQA là trung bình bốn seed (404, 505, 9191, 9292). Bảng đầy đủ: [BANG_CUOI_2026-12-24.md](BANG_CUOI_2026-12-24.md).

**Hai tiêu chí chính không đạt.** Acc của Dream chưa hơn SRD (66,5 so với 67,4). Recall@8 của LLaDA hơn EGI 0,3 điểm nhưng khoảng tin cậy còn chứa 0 [−1,5; 2,1]. Năm tiêu chí chính còn lại đạt trên cả hai mô hình. Hai tập test này đã được mở trước đó cho các bản khác, bài phải ghi rõ.

**Bỏ từng phần (CoverageQA test):**

| Kiểm tra khoá trước | LLaDA | Dream |
|---|---|---|
| Tự chấm nâng Acc | **+16,1** [10,6; 21,8] | **+18,8** [14,2; 23,6] |
| Luật riêng của token đầu nâng Recall@8 | +1,2 [−1,4; 3,9], không đạt | **+4,4** [1,5; 7,7] |
| Thứ tự của phần còn lại nâng Acc | +0,4 [−0,7; 1,7], không đạt | +0,8 [−0,9; 2,5], không đạt |

Hai điều rút ra. Với câu trả lời ngắn, viết token đầu trước là đủ, phần còn lại theo thứ tự nào cũng gần như nhau. Với văn bản mở, lượt B200 cho thấy viết 16 ô đầu từ trái sang làm giảm bản nháp hỏng.

### Đọc thêm, theo thứ tự
1. [BANG_CUOI_2026-12-24.md](BANG_CUOI_2026-12-24.md): kết luận, tiêu chí khoá trước và chín bảng cho bài. Bản LaTeX: [paper_tables.tex](paper_tables.tex).
2. [STORY_OPENFIRST.md](STORY_OPENFIRST.md): story khi OpenFirst là method chính, theo khung của doc 01. Ít thời gian thì đọc mục 3 (ba việc của độ tự tin), 6 (kết quả), 8 (giữ gì, đổi gì) và 9 (bốn chỗ lệch khoá).
3. [lfcode/PREREG_FIRST.md](lfcode/PREREG_FIRST.md): phương pháp, cách chọn hằng số và tiêu chí, khoá lúc 16:31.
4. [lfcode/openfirst.py](lfcode/openfirst.py): mã của phương pháp. Bản LaTeX: [figures/algorithm.tex](figures/algorithm.tex).
5. [lfcode/PREDICT_ABLATION.md](lfcode/PREDICT_ABLATION.md): dự đoán cho các bản bỏ từng phần, ghi lại trước khi chúng chạy, và kết quả đối chiếu. Hình: `figures/fig_laws`.
6. [b200/HUONG_DAN.md](b200/HUONG_DAN.md) và [lfcode/PREREG_B200.md](lfcode/PREREG_B200.md): những phép chạy trên B200, đã chạy xong ngày 26/12.
7. Đọc thêm, không bắt buộc. Phân tích trên 50 câu dev, viết trước khi khoá, nên có lẫn số của bản thử trước (`ftl`): [vai trò của token đầu](../reports/OpenFirst%20-%20vai%20trò%20của%20token%20đầu%20trên%20DEV50.md) (giữ nguyên token đầu rồi sinh lại phần sau), [quyết định sau phản biện](../reports/OpenFirst%20-%20quyết%20định%20sau%20phản%20biện%20với%20Research.md) (có công thức và chi phí), [phản biện](../reports/Phản%20biện%20OpenFirst%20với%20Opus%205.6.md), [kế hoạch đối chứng](../reports/OpenFirst%20-%20kế%20hoạch%20đối%20chứng%20F3%20DEV.md). Các liên kết tới `results/research_exchange_20261224/` trong đó không mở được, vì là kết quả từng câu.

---

# Hồ sơ pool, tới sáng 24/12

Phần dưới ghi lại các method đã thử trước OpenFirst, kể cả M3 và LFstart2. Không cái nào là baseline của bài. Thẻ chi tiết: [METHODS.md](METHODS.md). Hồ sơ từng phép thử (dự đoán viết trước, kết quả ghi sau): [tường stop](wall/PREREG_WALL.md), [M3 chỉ đổi thứ tự](m3plus/PREREG_M3PLUS.md), [bộ kiểm](verify/PREREG_VERIFY.md), [M3 + phán quyết](m3plus/PREREG_VERDICT.md), [LF0](lf2plus/PREREG_LF0.md), [FJS](lf2plus/PREREG_FJS.md), [M3 + sàn của LFstart2](m3lf/PREREG.md), [LFstart2 có phần mở đầu](lfcode/PREREG.md), [bản chia ngân sách](lfcode/PREREG_BUDGET.md).

- Kết quả tập test của `budget`, method chính cho tới trưa 24/12: [TONG_HOP_2026-12-24.md](TONG_HOP_2026-12-24.md).
- Phân tích từ gốc: [THINKING.md](THINKING.md). Story viết cho `budget`, kèm phần đo tường stop và danh sách bài liên quan: [STORY_UPGRADE.md](STORY_UPGRADE.md). Báo cáo khảo cứu: [Pool method mới cho dLLM](../reports/Pool%20method%20mới%20cho%20dLLM.md).
- Thêm ngày 25/12: mã phân tích phát lại trên log có sẵn ([offline/](offline/README.md)), [nhật ký chạy đêm 24/12](NIGHT_2026-12-24.md) và ghi chú gốc của các đợt khảo cứu: [pool method mới](../research_notes/Pool%20method%20mới%20cho%20dLLM/), [LF065 và phân tầng](../research_notes/Cải%20tiến%20LF065%20với%20phân%20tầng/), [PCD](../research_notes/Hoàn%20thiện%20phương%20pháp%20PCD/).
- Nhánh chính theo thời gian: ghép với M3 (bỏ 22:32 ngày 23/12), cải tiến LFstart2 thành `open` rồi `budget` (tới trưa 24/12), rồi OpenFirst, vẫn dựng trên LFstart2 nhưng các bản nháp độc lập.

## Đã có kết quả
| Method | Kết quả | Trạng thái |
|---|---|---|
| F1 tường stop (đo nhân quả) | 1 stop cách token đầu 1–2 ô làm mất khoảng nửa entropy; từ 8 ô trở đi còn 8–13% (few-shot). Đo lại 2026-12-24 đúng loại dấu, cùng câu hỏi, prompt chat: đặt tay khớp giải mã thật trên cả LLaDA và Dream | giữ, làm mục insight ([STORY_UPGRADE.md](STORY_UPGRADE.md)) |
| A1–A4 M3 chỉ sửa thứ tự | Cơ chế chuyển đúng (stop ≤ 2 ô: 51% → 3%), điểm số không tăng | **không đạt** |
| B1 Yes/No khi mới thấy token đầu | AUC 0,736 [0,677, 0,795] few-shot; 0,645 [0,548, 0,735] prompt chat; xác suất gốc 0,50 / 0,57 | **đạt** (few-shot), yếu hơn ở chat |
| B8 Yes/No khi thấy cả câu trả lời | AUC 0,749 [0,672, 0,821] few-shot | **đạt** |
| Phán quyết có cần ô che không | Câu trả lời dài hơn 1 token: có ô che 0,73, không có 0,53–0,58 | **cần**, giữ được ý "chấm câu chưa viết xong" |
| B2 hỏi ngược | AUC 0,653 [0,531, 0,766] | chỉ làm thành phần |
| B3 nhiều cách hỏi, B4 đúng trừ sai | AUC 0,517 và 0,562 | loại |
| V1 M3 + phán quyết | So với M3 (100 cặp câu × seed): nhóm +0,29 [0,11, 0,48], Acc −1,00 [−3,75, 1,75]. So với cùng cách lấy mẫu nhưng bỏ phán quyết: Acc +2,00 [0,75, 3,38], nhóm bằng nhau | **V1, V2 đạt (V1 sát mốc); V3 so với TLC ở ranh giới** |
| LF0 (`lf0_vs`): mở token đầu ở bước 0, phán quyết chọn | 50 câu cũ: đạt đủ E1–E5 ở cả hai prompt. 115 câu mới, few-shot, so với LFstart2: Acc −0,38 [−2,34, 1,63], Recall +4,71 [3,06, 6,40] | mạnh nhất về Recall trong nhóm giữ được Acc, nhưng **đổi luật của token đầu** nên không khớp khóa của partner |
| FJS: LF0 + trải đều + sàn phán quyết | 115 câu mới, few-shot, so với LFstart2: Recall +15,7 nhưng Acc −7,39 [−10,49, −4,46] | **trượt cả F1–F3**, dừng |
| LFstart2 trên 115 câu mới, gộp hai prompt | Acc 91,8, Recall 20,2. So với M3: Acc +1,39 [0,19, 2,64], Recall +1,56 [0,75, 2,40]. So với TLC: Acc +1,30 [0,08, 2,58], Recall +1,06 [0,24, 1,92]. So với EGI: Acc +7,93, Recall −3,26 [−4,42, −2,12] | bản chỉ đổi thứ tự tốt nhất, giữ đủ khóa của partner |
| M3 + sàn của LFstart2 (`m3_lf`) | Few-shot: chỉ ngang LFstart2 (Acc −1,25, Recall −0,03). Văn bản mở dev: SVP cao nhất nhưng chưa tách khỏi M3 (p = 0,108) | **bỏ theo yêu cầu**, nửa chat chưa chấm |
| **LFstart2 có phần mở đầu (`open`)** | 120 câu mới chưa model nào thấy, tiêu chí khóa trước. LLaDA gộp hai prompt: Acc 84,7, Recall 32,7. So với LFstart2: Acc −0,99 [−3,91, 1,88], Recall +10,4 [8,3, 12,5]. So với EGI: Acc +10,1, Recall +10,5. So với M3: Acc −1,51 [−4,69, 1,56], Recall +11,9. Dream (prompt chat): Acc 85,0, Recall 33,2, so với LFstart2 Recall +10,7, so với EGI +7,3 và Acc +17,6 | **đạt tiêu chí cải tiến LFstart2 trên câu hỏi đóng, cả hai model**; Recall hơn mọi baseline; chưa chứng minh được Acc không kém M3 quá 3 điểm trên LLaDA. Đổi luật của token mở đầu và 8 lượt không còn độc lập. Tập test, cả hai model: T1, T3 đạt, T2 (biên Acc) trượt |
| LFstart2 + chia ngân sách (`budget`), method chính tới trưa 24/12 | Tập test CoverageQA, LLaDA, 95 câu × 2 seed, tiêu chí khoá trước: Acc 63,95, Recall 13,84. So với EGI: Acc +10,0 [6,1, 14,1], Recall +1,97 [0,19, 3,67]. So với M3: Acc +3,9 [−0,3, 8,1], Recall +4,8 [3,4, 6,4]. Dream, cùng 95 câu: Acc 64,54, Recall 14,90; so với EGI: Acc +17,1 [12,7, 21,8], Recall +2,76 [1,57, 4,03]; so với M3: Acc +3,4 [−0,5, 7,5], Recall +4,4 [2,3, 7,2] | **LLaDA đạt cả T1–T6** (InfChat test: SVP 0,165, hơn EGI 0,023 [0,006; 0,041], hơn M3 0,024 [0,009; 0,041]); **Dream đạt cả T1–T6** (SVP 0,186, hơn EGI 0,035 [0,016; 0,053], hơn M3 0,046 [0,026; 0,066]; T2 kiểm so với cả M3 và Det). **Đã thay bằng OpenFirst**: các bản nháp của `budget` chia nhau token đầu, nên không độc lập |
| **OpenFirst (`openfirst`), method chính từ 16:31 ngày 24/12** | Xem bảng ở đầu trang và [bảng cuối với 5 seed](BANG_CUOI_2026-12-26.md) | **Với 5 seed, Dream đạt cả bảy tiêu chí khoá trước, LLaDA đạt sáu** (trượt Recall@8 hơn EGI một cách chắc chắn). Với 2 seed, Dream còn trượt Acc hơn SRD. Bỏ từng phần: tự chấm giữ Acc trên cả hai; bỏ luật riêng của token đầu thì số đáp án đúng giảm; bỏ viết 16 ô đầu từ trái sang thì bản nháp hỏng ở văn bản mở tăng |

## Thứ tự kiểm chứng tiếp (lập ngày 23/12, trước OpenFirst; chưa xếp lại)
| Hạng | Method | Giữ luật token / độc lập | Bằng chứng hiện có | Chi phí thử | Trạng thái |
|---|---|---|---|---|---|
| 1 | V1 M3 mở, phán quyết chọn | đổi luật của một token / có | xem bảng trên | 2 USD mỗi 2 seed | **cần bộ câu mới, prompt chat, Dream** |
| 2 | V1 với phán quyết trên cả câu trả lời | như trên | Replay: +2,6 Acc ở cùng số nhóm, so với +1,4 khi chỉ thấy token đầu | 2 USD | chờ |
| 3 | A5 + A7 thân chung chính xác | có / có | Ước tính 54 thay vì 256 pass, chưa chạy | kiểm trên log Dream/chat | chờ |
| 4 | A6, A13 thang rủi ro, s_mono, eviction | có / có | Lỗi do tác giả M3 tự nêu | cần InfiniteChats | chờ |
| 5 | C1 canvas danh sách (kèm baseline C8) | đổi bài toán | Prompt danh sách rất mạnh trên model autoregressive | 1 pass/câu | chờ |
| 6 | D1 đầu không nhìn stop | có / có | Kiểm thẳng cơ chế tường stop; A1–A4 cho thấy gỡ tường một mình không đủ | 1 pass/câu | chờ, giảm ưu tiên |
| 7 | A8, A9, A10, A12 | có / có | Cũng chỉ đổi thứ tự, nên dự đoán trượt như A1–A4 | 1–3 USD mỗi cái | chờ, giảm ưu tiên |
| 8 | E1 nhận chỗ hoặc về mode | không / không | Replay hơn HNR trên LLaDA, không trên Dream | 1 USD | chờ |
| 9 | C7 độ dài canvas phân tầng | đổi luật stop | Acc +2,6 [0,6, 4,8], nhóm +0,07 [−0,03, 0,17] | 1 USD | chờ |
| 10 | A11, B6, B7, B9–B12, C2–C6 | xem thẻ | chỉ có lập luận | 1 pass/câu | chờ |
| – | F2–F5 lý thuyết và phân tích | – | F2 khớp số đo, chưa kiểm chứng minh | – | dùng làm mục trong bài |

## Đã loại, không thử lại nguyên dạng
Chọn câu theo độ hiểu biết của model; đọc lại logit vị trí 0 làm bộ kiểm; đồng hồ ngẫu nhiên đứng riêng (+0,02 nhóm); trộn thứ tự 4+4; M3 chỉ sửa thứ tự (A1–A4) đứng riêng; soft penalty; cổng rho; prefix17 khóa cứng; nhiệt độ token đầu toàn cục; GuardFloor, EDC, REDC; DeferredLeft; fork7strat; họ PCD; RCD v2; chặn cứng EOS; CPSC.

## Luật kiểm chứng
1. Viết dự đoán và ngưỡng dừng trước khi chạy; không chỉnh hằng số theo kết quả đã xem.
2. Seed mới, baseline trong cùng job, so cặp theo câu, bootstrap theo câu.
3. Không đụng test_unseen. 50 câu dev/val đã dùng nhiều lần: chỉ để sàng, không để kết luận.
4. Bản sửa M3 phải chạy thêm prompt chat, InfiniteChats, bộ câu ngắn và Dream trước khi gọi là hơn M3.
5. Mỗi lượt để lại một file PREREG kèm kết quả; không sửa lại phần dự đoán.
6. Mọi câu CoverageQA ngoài test_unseen đều đã dùng (30 dev, 20 val). Bộ 115 câu mới (`newq/`) đã mở ngày 2026-12-23: từ nay cũng chỉ còn dùng để so các luật đã khóa trước.
