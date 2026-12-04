# Phản biện độc lập & Hội thoại chiến lược V3.2 — Codex `gpt-6.2-astra (xhigh)`

> **Ngày kiểm toán:** `2026-12-02`
> **Công cụ / Chế độ:** OpenAI Codex CLI (`model = gpt-6.2-astra`, `reasoning_effort = xhigh`, `--sandbox read-only`)
> **Đối tượng kiểm toán:** [PROBLEM_SCOPE_V3.1.md](PROBLEM_SCOPE_V3.1.md), [PHASE_A5_WS5_REPORT.md](PHASE_A5_WS5_REPORT.md), `results/phase_a5_ws5/WS5_COMPLETE_REPORT.md`, `ws5_complete_report.json`, `WS3_DREAM_BF16.md`, `WS3_LLADA_BF16.md`, [LITERATURE_SURVEY_2025_2026.md](LITERATURE_SURVEY_2025_2026.md), [MASTER_EXECUTION_ROADMAP.md](MASTER_EXECUTION_ROADMAP.md), và [CODEX_GPT61_REVIEW_V31.md](CODEX_GPT61_REVIEW_V31.md).
>
> **Xác minh độc lập trên ổ đĩa (trước khi cập nhật tài liệu V3.2):**
> - **CovQA `val_unseen` (`20q × K=8 = 160` draws):**
>   - `Dream C00 half`: `0` empty (`0` eos@pos0), `94/160` matches, `25` distinct groups (`NormRec = 0.167`)
>   - `Dream C11 half`: **`41/160` empty (`41/41` stop `151643` @ pos 0)**, `69/160` matches, `18` distinct groups (`NormRec = 0.123`)
>   - `Dream C11 full`: **`50/160` empty (`49` @ pos 0)**, `67/160` matches, `15` distinct groups (`NormRec = 0.104`)
>   - `Qwen-AR`: `0` empty, `105/160` matches, `32` distinct groups (`NormRec = 0.210`)
>   - `LLaDA C00 half`: `0` empty, `99/160` matches, `22` distinct groups (`NormRec = 0.158`)
>   - `LLaDA C11 half`: **`0/160` empty**, `84/160` matches, **`17` distinct groups** (`NormRec = 0.117`)
>   - `LLaDA C11 full`: **`0/160` empty**, **`97/160` matches**, **`17` distinct groups** (`NormRec = 0.117`)
>   - `Llama-AR`: `0` empty, **`85/160` matches**, **`43` distinct groups** (`NormRec = 0.279`)
>   - `Dream C01 fm4` (`10q × 8 = 80`): **`64/80` empty (`64/64` @ pos 0)** vs `Dream C00 fm4`: `0/80` empty (`59` matches, `16` distinct groups).
> - **`InfChat` `val_unseen` `LLaDA C11 full vs Llama-AR` (`CondDissim`):** `0.112 vs 0.193`, `n_common = 18` (`p_Holm = 0.0208`).
> - **`WS-3 BF16` `aggregate_continuation` (`n=60`):** Dream `A->C`: `ActLen 15.5->76.2`, `Short<12w 0.667->0.0`, `punct_cutoff_prose 0.0->0.283`, `mean_rep4 0.0009->0.0164`; LLaDA `A->C`: `ActLen 35.0->92.0`, `Short<12w 0.550->0.0`, `punct_cutoff_prose 0.067->0.500`, `mean_rep4 0.0044->0.0473`.

---

## Vòng 1 — Kiểm toán `WS-5 / WS-3 BF16` & Khung bài toán cho ACL 2027 Special Theme

**Tôi giữ `State 4` và cho phép một pilot Phase B. Tôi sẽ bỏ cả “tam giác failure” lẫn “bốn trục” khỏi luận điểm chính.** Kết quả đáng đưa lên trang đầu là trên 20 câu CovQA, ở `T=L/2`, LLaDA C11 có **84/160** câu trả lời khớp một nhóm đáp án chuẩn, gần bằng **85/160** của Llama-AR. Nhưng khi đếm mỗi nhóm chỉ một lần trong mỗi câu hỏi rồi cộng trên 20 câu, C11 chỉ đạt **17 nhóm**, còn Llama-AR đạt **43**. Cũng chính C11 đạt điểm compliance **0.865**, bằng Llama-AR trên bộ câu ngắn. Người dùng có thể nhận được một câu trả lời đúng và đúng độ dài, nhưng hỏi tám lần vẫn tiếp cận được ít đáp án khác nhau hơn. Đây là một kết quả về **homogenization** đủ rõ để gánh bài báo. [Dự đoán LLaDA C11](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_s2_llada/ws5_val_llada_c11_thalf/predictions.jsonl) · [Dự đoán Llama-AR](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_s2_llada/ws5_val_llama_ar_t10/predictions.jsonl) · [Định nghĩa matcher CovQA](/home/tuantb/diffusion_collapse/src/metrics/knowledge.py:146)

## 1. Kiểm toán WS-5, WS-3 BF16 và phán quyết State 4

Tôi đã đọc các tài liệu được chỉ định, đối chiếu JSON tổng hợp với dự đoán và một số trajectory gốc, rồi tính lại các số đếm CovQA và một khoảng tin cậy ghép cặp cho short suite. Đây là kiểm toán trên artifact đã lưu. Tôi không chạy lại GPU và không sửa file.

### Phán quyết nào đứng vững?

| Phép thử | Kết quả đủ để kết luận |
|---|---|
| **Dream C11, lặp trên InfChat** | `mean_rep4` tại `T=L` là `0.0618 [0.0315, 0.0979]`, tại `T=L/2` là `0.0701 [0.0329, 0.1147]`. Cả hai CI theo prompt đều nằm trên ngưỡng `0.02`, thậm chí trên mức minh họa `0.03` của State 4. Đây là căn cứ mạnh nhất để mở Phase B. `mean_rep4` là tỷ phần 4-gram lặp trung bình trong câu trả lời. Diễn đạt thành “7% câu trả lời bị loop” sẽ sai đơn vị. |
| **Dream C11, short suite** | Ở `T=L/2`, compliance `0.604 [0.422, 0.771]`. Ngay cả cận trên cũng dưới `0.85`. Qwen-AR đạt `0.995`. Đây là bằng chứng độc lập về một ràng buộc bị vi phạm, trên loại prompt thực sự yêu cầu ngắn. |
| **LLaDA C11, short suite** | C11 và Llama-AR cùng đạt **166/192**, tức `0.8646`. CI riêng lần lượt là `[0.745, 0.958]` và `[0.745, 0.964]`. Tôi tính thêm CI bootstrap ghép cặp, lấy lại mẫu theo 24 prompt, 10.000 lần, seed 42. Chênh lệch C11 trừ AR là `0.000 [−0.146, +0.146]`. Có thể viết **bằng điểm quan sát**. Muốn tuyên bố tương đương cần biên tương đương định trước và CI đủ hẹp. |
| **LLaDA C11, lặp và semantic diversity** | Rep4 `0.0333 [0.0144, 0.0552]` ở full và `0.0271 [0.0126, 0.0429]` ở half. Hai điểm đều vượt `0.02`, nhưng cả hai CI đều cắt ngưỡng. Riêng ở half, mức tăng so với C00 từ `0.001` lên `0.027` có `p_Holm=0.0100`. Về `SymValidPair`, khoảng cách C11–AR rõ hơn ở full (`0.072` so với `0.178`), còn ở half là `0.096` so với `0.178`, `p_Holm=0.1066`. |
| **C11, độ phủ CovQA** | Dream so với Qwen-AR `0.210` đạt `0.104` ở full (`p_Holm=0.0432`) và `0.123` ở half (`0.0880`). LLaDA đạt `0.117` ở cả hai mức so với Llama-AR `0.279` (`0.0112` và `0.0260`). Dòng 91 của báo cáo đang đặt kết quả **full** của Dream trong bullet mang nhãn **half**. |

Nguồn cho các CI, phép đối chiếu và quy tắc quyết định là [JSON Stage 2](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_complete_report.json:4057), [bảng contrast ghép cặp](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/WS5_COMPLETE_REPORT.md:76), [short suite](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/WS5_COMPLETE_REPORT.md:59) và [đặc tả bốn trạng thái](/home/tuantb/diffusion_collapse/docs/current/PHASE_A5_WS5_SPEC.md:61).

**Sửa câu “definitively NOT State 2” thành “The prespecified State 4 trigger was met on Dream. Several individual contrasts remain inconclusive.”** Quy tắc State 4 chỉ cần ứng viên vi phạm một ràng buộc bắt buộc với bằng chứng đủ rõ. Dream đáp ứng điều kiện đó. Không có cấu hình nào được chứng minh đạt trọn State 3 trong ma trận đã chạy. Tuy nhiên, Stage 1 chỉ có **10 prompt cho mỗi loại kết quả**. Stage 2 có **20 InfChat và 20 CovQA**, không có endpoint nào với `n=40`. Chỉ ứng viên và một số đối chứng được đưa qua validation, short suite chỉ có C11 ở half, còn C10 và C01 không có ở cả hai bảng Stage 2. Vì vậy nên xóa câu “every existing inference-only baseline reproducibly fails”. Sửa thêm “24 short-answer runs” thành **12 cấu hình × 24 prompt × 8 mẫu**, tách khỏi 19 run Stage 1 và 16 run validation. [Báo cáo tác giả](/home/tuantb/diffusion_collapse/docs/current/PHASE_A5_WS5_REPORT.md:12) · [Ma trận đã chạy](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_complete_report.json)

### Vì sao C11 tụt CovQA?

Có thể đi xa hơn bảng trung bình một bước mà vẫn bám dữ liệu. Bảng dưới dùng cùng matcher của repo. “Lượt khớp” đếm từng câu trả lời. “Nhóm phân biệt” đếm các nhóm đáp án khác nhau trong tám mẫu của *mỗi* prompt, rồi cộng trên 20 prompt.

| `val_unseen`, `T=L/2` | Output rỗng / 160 | Lượt khớp / 160 | Nhóm phân biệt | NormRecall@8 |
|---|---:|---:|---:|---:|
| Dream C00 | 0 | 94 | 25 | 0.167 |
| Dream C11 | **41** | 69 | 18 | 0.123 |
| Qwen-AR | 0 | 105 | 32 | 0.210 |
| LLaDA C00 | 0 | 99 | 22 | 0.158 |
| LLaDA C11 | **0** | 84 | **17** | 0.117 |
| Llama-AR | 0 | 85 | **43** | 0.279 |

Trên **Dream**, cả 41 output rỗng của C11-half đều có stop token `151643` ngay ở vị trí sinh đầu tiên trong trajectory cuối. Trên `fm4_30`, ở full, C01 cho **64/80** output CovQA rỗng, so với **0/80** của C00. Có bằng chứng trực tiếp rằng nhiều lượt sinh đã kết thúc trước khi cung cấp đáp án. Câu “noise lowers non-EOS confidence relative to EOS” vẫn là giả thuyết về diễn biến logits, chưa được nhận diện bởi các số đếm này. Trên **LLaDA**, C11-half không có output CovQA rỗng. So với AR, số lượt khớp gần bằng nhau nhưng tập các nhóm được khớp hẹp hơn nhiều. Hai checkpoint biểu hiện hai cách khác nhau làm mất độ phủ. [Trajectory Dream C11](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_s2_dream/ws5_val_dream_c11_thalf/trajectories) · [Dream C01 trên tập screening](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_s1_dream/ws5_dream_c01_taps_tfull/predictions.jsonl) · [JSON tổng hợp](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_complete_report.json:4057)

Có hai giới hạn quan trọng khi quy nguyên nhân cho TAPS. Thứ nhất, so C11 với C00 ở half trên validation, chênh NormRecall là `−0.044` ở Dream và `−0.042` ở LLaDA, **cả hai `p_Holm=0.7416`**. Thứ hai, chỉ Stage 1 cho phép so với C10. Thêm TAPS vào EOSER trên Dream đưa recall từ `0.200→0.163` ở full và `0.188→0.125` ở half. Trên LLaDA, kết quả tương ứng là `0.212→0.237` và `0.225→0.225`. Do đó, tương tác dương `EOSER×TAPS` trên Dream chủ yếu phản ánh mức sa sút mạnh của ô C01 và sự hồi phục khi thêm EOSER. Nó không chứng minh C11 thắng C10. Các `p=0.0286/0.0066` cho interaction `SymValidPair` là **p danh nghĩa của screening**. Số `0.604` ở §5 cũng thuộc về **C11**, không thể gán riêng cho EOSER. [Factorial JSON](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_complete_report.json:1891) · [Hai câu cần sửa ở §5](/home/tuantb/diffusion_collapse/docs/current/PHASE_A5_WS5_REPORT.md:139)

### WS-3 BF16 chứng minh điều gì?

Can thiệp tốt hơn pilot NF4 ở một điểm quyết định. Tại cùng canvas và vị trí \(i^*\), trên cùng 15 prompt InfChat ở hai checkpoint, nhánh A commit EOS, B giữ vị trí masked, C commit một token ngoài EOS có ký tự chữ hoặc số. Ở lần forward kế tiếp, `A−B` tại các vị trí masked cách 1–4 token về bên trái/phải là **`+0.522/+0.563` ở Dream** và **`+0.224/+0.274` ở LLaDA**. Đây là bằng chứng nhân quả cục bộ cho tác động hai chiều của một EOS commitment. Các trạng thái được chọn vì đã có ứng viên EOS trên quỹ đạo `entropy`. Có bin suffix LLaDA chỉ còn 5 prompt. Ở prefix xa hơn 64 token, `A−B` của LLaDA là `+0.0008 [−0.0003, +0.0023]`. Nên viết “hiệu ứng mạnh nhất ở các bin gần”. Cụm “strongly at all distances” hoặc một hệ số suy giảm phổ quát sẽ vượt dữ liệu. [WS-3 Dream](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_ws3_bf16/WS3_DREAM_BF16.md:5) · [WS-3 LLaDA](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_ws3_bf16/WS3_LLADA_BF16.md:5) · [Quy tắc chọn fork](/home/tuantb/diffusion_collapse/scripts/run_ws3_eos_intervention.py:244)

**Rollout cho thấy vì sao chỉ sửa EOS là chưa đủ.** Có 4 continuation trên mỗi prompt cho A và C. Khi đổi A→C, `ActLen` tăng `15.5→76.2` ở Dream và `35.0→92.0` ở LLaDA. `Short<12w` giảm `0.667→0` và `0.550→0`. Đồng thời, cờ cutoff văn xuôi tăng **`0→0.283`** và **`0.067→0.500`**, còn Rep4 tăng **`0.0009→0.0164`** và **`0.0044→0.0473`**. Cờ dấu câu có thể phản ánh đụng trần canvas. Một số token C chỉ là “the”, “and”, “of”. WS-3 xác lập tác động lên xác suất EOS và chiều dài ở các trạng thái đã chọn. Chất lượng hoàn thành, số ý đúng và tỷ lệ homogenization do cơ chế này gây ra vẫn cần phép đo riêng. [Rollout Dream](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_complete_report.json:10687) · [Rollout LLaDA](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_complete_report.json:12525)

Ba chỉnh sửa về độ tin cậy nên làm ngay trong báo cáo:

- Đổi **“Zero Port Defects”** thành **“Các kiểm tra identity và sanity đã nêu đều đạt.”** Identity bit-for-bit được kiểm tra trên model giả lập. Toán tử EOSER đúng chỗ can thiệp là xếp hạng vị trí, nhưng pipeline chung dùng xác suất sau temperature/top-p và tập stop ID của checkpoint. Mã tác giả lấy `softmax(logits)` để chấm token đã lấy mẫu. Hãy gọi đây là port vào giao thức chung và nêu khác biệt đó. [Unit test](/home/tuantb/diffusion_collapse/tests/test_ws5_samplers.py:94) · [Nhánh Dream](/home/tuantb/diffusion_collapse/src/model_loader.py:270) · [Mã EOSER gốc](https://github.com/yjyddq/EOSER-ASS-RL/blob/main/eval/generate.py)
- Đổi **`InfNFE`** thành **`mean NFE across the run`** ở các bảng đang lấy `run_meta.mean_nfe`. Với fixed-budget full/half, CovQA thực sự dùng `64/32`, InfChat dùng `128/64`, nên trung bình mới là `96/48`. `6.5` của ASS cũng là trung bình run. DAEDAL giữ vị trí trên đường đánh đổi chi phí–chất lượng. [Mã tổng hợp](/home/tuantb/diffusion_collapse/scripts/analyze_ws5_results.py:159) · [Ngân sách theo dataset](/home/tuantb/diffusion_collapse/configs/r6_protocol.yaml:137)
- Không in `p_Holm=0.0000` như xác suất bằng không. Mã dùng tỷ lệ vượt ngưỡng trong 5.000 hoán vị Monte Carlo, có thể trả về zero. Có thể dùng sign-flip chính xác cho contrast `n=20`, hoặc hiệu chỉnh Monte Carlo `(b+1)/(B+1)` rồi tính lại Holm. `Short<12w`, cutoff theo dấu câu, BGE cosine và PPL đều cần giữ tên của **đại lượng thực đo**. BGE được minh họa bằng một prompt với bốn response tổng hợp. Chừng đó đủ cho một phản ví dụ về factuality, chưa đủ để hiệu chuẩn bộ phát hiện drift. [Mã permutation](/home/tuantb/diffusion_collapse/src/metrics/stats.py:36) · [Mã đo cutoff và BGE](/home/tuantb/diffusion_collapse/scripts/analyze_ws5_results.py:77)

## 2. Một luận điểm thống nhất cho ACL Theme

**Bốn trục sẽ làm bài yếu đi.** EOS commitment là một can thiệp. Repetition là thuộc tính của một output. CovQA đo một tập tám output. Dream/LLaDA và ngân sách là điều kiện thí nghiệm. Đặt cả bốn lên cùng một sơ đồ đánh đổi làm mờ đơn vị phân tích và ngầm hứa một quy luật Pareto mà dữ liệu hiện chưa xác lập. “Tam giác” có thể dùng trong lịch sử dự án. “Bốn trục” không cần xuất hiện trong abstract, hình 1 hay Central RQ.

**Luận điểm trung tâm đề xuất:** *Trên hai instruction-tuned diffusion LLM được khảo sát, quy tắc commit trong decoding thay đổi độ rộng của tập câu trả lời hữu ích mà người dùng tiếp cận được qua nhiều lần lấy mẫu. Độ rộng ấy có thể suy giảm khi quá ít lượt sinh cho ra câu trả lời dùng được, và cũng có thể suy giảm khi các lượt sinh dùng được tiếp tục hội tụ vào cùng nội dung.*

**Central RQ:** *Với checkpoint cố định và cùng ngân sách lấy mẫu, quy tắc commit thay đổi mức độ đa dạng của các câu trả lời đáp ứng yêu cầu đến đâu, và trong những điều kiện nào sự thu hẹp còn tồn tại giữa chính các câu trả lời hợp lệ?*

Tôi sẽ tổ chức bằng chứng thành ba bước:

1. **Đo hiện tượng.** H1 và H2 là hai cách đọc cùng một phân phối. Ở Dream `entropy` trên pilot, `PairFrac` là `0.613` so với `0.957` của Qwen, trong khi `CondDissim` trên common support cùng có điểm `0.150`. Ở LLaDA `Semi-AR B=32`, `CondDissim` vẫn là `0.084` so với `0.156` trên 27 prompt chung. Ngay trên validation của WS-5, LLaDA C11-full còn có `CondDissim 0.112` so với `0.193` của Llama trên **18 prompt chung**, `p_Holm=0.0208`. Đây là bằng chứng H2 sát bài hơn một danh sách baseline hụt ngưỡng. Giữ \(D_q=F_qd_q\) ở cấp **từng prompt**. Khi tổng hợp, lấy trung bình \(D_q\), không nhân hai trung bình bảng. Báo số prompt đủ điều kiện cho \(d_q\) và Vendi `m=4`. [WS-1 đối xứng](/home/tuantb/diffusion_collapse/results/phase_a5_plus/WS1_H1_H2_ANALYSIS.md:346) · [Contrast WS-5](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/ws5_complete_report.json:5643)
2. **Can thiệp vào một cơ chế có thể quan sát.** WS-3 chỉ ra một quyết định EOS có thể đổi xác suất dừng ở các vị trí còn mở. WS-5 kiểm tra liệu các cách sẵn có để đổi thời điểm dừng hoặc mở rộng khám phá có cải thiện tập câu trả lời hay không. EOSER và TAPS có vai trò ở đây. DAEDAL cho thấy có thể giữ compliance và Rep4 thấp mà `SymValidPair` vẫn thấp. LTR-half trên Dream cho ví dụ ngược chiều, `SymValidPair 0.150` gần điểm AR `0.149` trong khi Rep4 là `0.059` và EarlyCut `0.163`. Hai đối chứng này giải thích vì sao phải đọc diversity cùng chất lượng. [Bảng validation](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/WS5_COMPLETE_REPORT.md:38)
3. **Diễn giải cho Theme bằng nội dung người dùng nhận được.** CovQA đo bề rộng các **nhóm đáp án chuẩn được truy xuất**. InfChat cần audit số ý phân biệt, liên quan và hoàn chỉnh trong một tập tám câu. Short suite kiểm tra quyền *kết thúc đúng lúc* khi prompt yêu cầu câu ngắn. Đặt short suite ở vai trò đối chứng này sẽ bảo vệ bài khỏi việc tối ưu độ dài. Giới hạn của claim là độ phủ đầu ra ở hai checkpoint, trên các prompt và budget đã xét. Mất tri thức trong weights hay suy giảm đa nguyên văn hóa là các câu hỏi khác cần thiết kế khác. CFP của ACL mời trực tiếp nghiên cứu về thước đo, cơ chế decoding và độ rộng không gian câu trả lời. [ACL 2027 Theme CFP](https://2027.aclweb.org/calls/main/)

## 3. Novelty, vai trò Phase B và Gate B

Tôi chọn archetype **Mechanism-driven diagnosis of decoding-time homogenization**. Phase B là **một phép thử can thiệp có thể bác bỏ lời giải thích của tác giả**. Chỉ nâng thành *diagnosis + minimal principled fix* sau khi phương pháp qua xác nhận held-out. WS-5 đã cho lý do để thử một controller phụ thuộc trạng thái. Nó chưa chứng minh controller đó cần thiết, hoặc sửa H1 sẽ tự động sửa H2.

**Phép thử tối thiểu đáng làm** là giữ chung một quy tắc trên hai checkpoint, dùng thông tin đã có trong một forward để quyết định commit hay hoãn một stop candidate. Khóa trước một tín hiệu, chẳng hạn mức bất định còn lại ở các vị trí bên trái ứng viên EOS. Ở cùng bước \(t\), so quy tắc thật với **lịch chỉ phụ thuộc \(t\)** có cùng mức can thiệp trung bình và với **tín hiệu trạng thái bị hoán vị trong cùng \(t\)**. Ghép thêm theo độ dài hoặc tỷ lệ canvas đã mở để kiểm tra giá trị thông tin vượt qua một bộ đếm độ dài. Không đưa nhãn dataset, danh sách prompt ngắn hay nhãn từ verifier vào controller. Phép thử phải chỉ ra cả hai việc: quyết định thay đổi ở cùng \(t\), và việc chọn đúng trạng thái giúp tăng số câu hoàn chỉnh hoặc số ý hợp lệ trên prompt mới. **Ưu tiên lấp ô C10 độc lập trên validation và short suite trước khi mở rộng ablation.** Nếu EOSER đơn đã đáp ứng mục tiêu, đó là một điều kiện phục hồi có giá trị để công bố.

**Gate B nên được đăng ký thành phiên bản mới, áp dụng về sau.** Không dùng biên chọn sau khi xem WS-5 để chấm lại State 4.

| Thành phần | Quy tắc tôi đề xuất |
|---|---|
| **Một primary outcome** | Giữ `SymValidPair` theo prompt trên InfChat để nối chuỗi bằng chứng. Khóa một đối chứng chính theo kết quả **dev** và một ngân sách chính, tôi chọn `T=L/2`. Đòi cải thiện ghép cặp so với đối chứng chính trong khi đạt toàn bộ ràng buộc. Báo `T=L` và cả hai checkpoint riêng. Chỉ tuyên bố thắng ở cả hai budget nếu xác nhận được từng budget. `PairFrac`, `CondDissim`, Vendi và số ý do người chấm là cách giải nghĩa mức tăng. |
| **Bảo toàn độ phủ** | Thay `0.27/0.32` bằng non-inferiority ghép cặp trên **cùng prompt, cùng split**, với Qwen-AR hoặc Llama-AR đã khóa nhiệt độ. Đặt \(\Delta=\mathrm{NR@8}_{B}-\mathrm{NR@8}_{AR}\). Tiêu chí là cận dưới CI một phía 95% của \(\Delta\) vượt \(-\delta_{\rm cov}\). Chọn \(\delta_{\rm cov}\) theo số nhóm đáp án mất đi còn chấp nhận được. Ví dụ để thảo luận trước Phase C, biên `0.025` tương ứng trung bình `0.2` nhóm/prompt khi mỗi prompt có ít nhất tám nhóm chuẩn. Dùng mẫu số thực \(\min(8,G_q)\) cho các câu còn lại. Công bố thêm chênh với C00/C10 để thấy lợi ích hoặc tổn thất trong cùng checkpoint. |
| **Ràng buộc chất lượng** | Giữ `Rep4 < 0.02`, refusal `≤0.05`, `SymClean ≥0.85`, short compliance `≥0.85`. Chỉ ghi “đã xác nhận qua” khi CI nằm đúng phía ngưỡng đã khóa. CI cắt ngưỡng thì ghi **chưa phân định**. Với prompt yêu cầu giải thích, khóa rubric hoàn thành và margin so với AR. Roadmap hiện yêu cầu `EarlyCut<0.05` mặc dù Qwen-AR có điểm `0.094`; nên giữ cờ dấu câu, độ dài, `Distinct-2`, PPL và BGE làm chỉ báo chẩn đoán. Ghi rõ thay đổi vai trò của `Distinct-2` vì spec WS-5 và V3.1 đang khác nhau. |
| **Kiểm tra mang ý nghĩa học thuật** | Human audit mù, hai annotator, chấm relevance, completeness và lỗi thực tế từng response, sau đó đếm các ý hoặc đáp án phân biệt trên cả tập `K=8`. Ghi cả số lượt khớp lẫn số nhóm phân biệt ở CovQA. Nếu chỉ cải thiện short suite, hoặc thắng nhờ tạo văn bản dài mà số ý hợp lệ không tăng, Phase B không đủ điều kiện làm đóng góp phương pháp. |
| **Phạm vi kết luận** | `val_unseen` và 24 short prompt đều đã được xem qua WS-5. Dùng chúng cho quyết định pilot có ghi lịch sử. Khóa controller, comparator, margin, cách xử lý missing/common support và họ kiểm định trước `test_unseen`. Nếu muốn claim khái quát hóa về short compliance, dùng một bộ short prompt mới khóa trước, vì 145 prompt của final test chỉ gồm CovQA và InfChat. |

Các mốc AR `0.210/0.279` khiến ngưỡng cũ `0.27/0.32` trên validation thực chất đòi **vượt AR** `0.060/0.041`. Đó có thể là một mục tiêu tham vọng, nhưng gọi nó là “preserve coverage” làm sai câu hỏi. Tương tự, không cần buộc phương pháp thắng **mọi** baseline trên riêng `SymValidPair` khi chính một số baseline tăng metric bằng output thiếu hoàn chỉnh. Đối chứng chính khóa trước, các baseline còn lại trên bảng chất lượng–chi phí và một điều kiện dừng rõ ràng sẽ cho phán quyết dễ bảo vệ hơn. [Gate hiện tại trong Scope](/home/tuantb/diffusion_collapse/docs/current/PROBLEM_SCOPE_V3.1.md:98) · [Gate hiện tại trong Roadmap](/home/tuantb/diffusion_collapse/docs/current/MASTER_EXECUTION_ROADMAP.md:107) · [Split manifest](/home/tuantb/diffusion_collapse/docs/current/SPLIT_MANIFEST.json)

## 4. Positioning chính xác đối với năm cụm literature

| Cụm | Sửa nội dung và ranh giới novelty |
|---|---|
| **1. EOS, padding và variable length** | Ghi công Rainbow Padding cho EOS overflow và lan ngược, VoidPadding cho việc tách padding khỏi termination, EOSER cho step-dependent confidence ranking, DAEDAL cho variable-length inference. Đóng góp tăng thêm của nhóm là **fork cùng trạng thái/vị trí, hai hướng trên BF16, rồi đo hệ quả trên phân phối `K=8`**. Ghi EOSER+ASS là kiểm tra *recipe* chi phí thấp trên screening, NFE trung bình `6.5`, Rep4 `0.207/0.108`. Thay số DAEDAL cũ `ValidPair Clean 0.090/0.039` bằng số đối xứng có nhãn split: `0.160/0.099` trên `fm4_30`, `0.074/0.090` trên validation. DAEDAL-Dream còn đạt CovQA `0.223` so với Qwen `0.210` và short compliance `0.911`. [Rainbow Padding](https://arxiv.org/abs/2510.03680) · [VoidPadding](https://arxiv.org/abs/2606.17999) · [EOSER](https://arxiv.org/abs/2509.23924) · [DAEDAL, ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/940380c12da75e64351cceff4c880557-Abstract-Conference.html) |
| **2. Diversity-oriented sampling** | TAPS đã nghiên cứu early semantic branching, open-ended diversity **và** quality trên nhiều backbone. Tuyên bố riêng của WS-5 là hiệu ứng của perturbation **phụ thuộc sampler nền, checkpoint và tiêu chí validity**. Dream `origin+TAPS` có `CondDissim=0.517` nhưng `PairFrac=0.082`, `SymValidPair=0.042`, Vendi `m=4` chỉ đủ **một prompt**. Trên `maskgit_plus`, Dream C01 giảm mạnh còn LLaDA không có mẫu suy giảm tương tự. Tách perturbation embedding của TAPS khỏi noise trên thứ tự vị trí của WS-2d. SAKE đã dùng trạng thái semantic redundancy, còn SR phối hợp nhiều trajectory. `i.i.d.` là điều kiện thí nghiệm của nhóm. [TAPS, phương pháp và đánh giá gốc](https://arxiv.org/html/2601.22629v3) · [SAKE](https://arxiv.org/abs/2608.00024) · [Self-Repulsive Sampling](https://arxiv.org/abs/2609.39560) |
| **3. Order bias và parallel commitment** | TPP/EGI tách bias do nhìn token đã sample khỏi bias chọn vị trí. FFS **đã** chứng minh commit rule có thể làm co phân phối quan điểm trên Dream/LLaDA. Bỏ mọi biến thể của “first sampler-induced homogenization”. Điểm riêng là H1/H2 trên output đối xứng, tập đáp án đúng và can thiệp EOS cục bộ. Đổi “truncates 87.5%” thành “87.5% outputs below 12 words” khi đó là phép đo. Gắn TPP/EGI với **WS-2**. LTR-half là đối chứng về thứ tự trái–phải khi commit song song, không đại diện cho hybrid Fork-dLLM. **RPD là đối thủ cơ chế gần nhất** nếu Phase B dùng bất định prefix để trì hoãn commit. Muốn claim thuật toán mới ở điểm ấy, cần so trực tiếp hoặc thu hẹp claim. [TPP/EGI](https://arxiv.org/abs/2609.34509) · [FFS](https://arxiv.org/abs/2610.24795) · [Fork-dLLM](https://arxiv.org/abs/2609.39859) · [RPD](https://arxiv.org/abs/2609.36452) |
| **4. Remasking** | Sửa mô tả ReMDM thành sampler cho phép sửa token đã commit, có thể đánh giá ở các ngân sách khác nhau. Không loại phương pháp bằng tiền đề `NFE>T`. Với bài re-evaluation, kết quả giảm diversity dưới stochastic decoding được báo cụ thể cho **WINO**. Tách *sửa quyết định đã thực hiện* khỏi *chọn thời điểm commit ban đầu*. `ReMDM-cap` hiện vẫn là comparator dự kiến. [ReMDM](https://arxiv.org/abs/2503.00307) · [Re-evaluating Confidence Remasking](https://arxiv.org/abs/2606.12232) |
| **5. Homogenization và knowledge collapse** | Đưa cụm này lên đầu phần Related Work của paper. Sourati và cộng sự tổng hợp bằng chứng liên ngành. Wright và cộng sự đo sự đa dạng của **claim thực tế**, với bài proceedings mang tên *What and Whose Knowledge? Measuring Epistemic Diversity in Large Language Models*. Công trình OLMo 3 đã tách phần diversity mất do loại đáp án sai khỏi phần thu hẹp còn lại trong đáp án đúng. Novelty của nhóm là áp dụng câu hỏi phân phối này cho **quyết định decoding trên checkpoint cố định**, với AR làm reference. CovQA cung cấp bằng chứng trực tiếp hơn embedding distance về độ rộng đáp án. Human set audit mới cho phép nối kết quả InfChat với độ rộng ý tưởng. [Sourati et al.](https://arxiv.org/abs/2508.01491) · [Wright et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1542/) · [OLMo 3 post-training study](https://arxiv.org/abs/2604.16027) |

## 5. Bản thiết kế sửa ba tài liệu

Tôi đề xuất tên bài **_Which Answers Remain Reachable? Decoding-Time Homogenization in Diffusion Language Models_**. Các câu tiếng Anh dưới đây có thể đưa trực tiếp vào tài liệu.

### `PROBLEM_SCOPE_V3.2.md`

**Giữ** hai checkpoint, hai AR references, đánh giá đối xứng, ví dụ H1 trên Dream, ví dụ H2 trên LLaDA, WS-3 BF16 và negative control PopQA. **Cắt** sơ đồ tam giác, danh sách lỗi từng sampler trong TL;DR, câu hỏi nhiều vế đã được WS-5 trả lời, và chữ “Verified” trước kết quả Phase C đang chờ. Đưa pilot NF4, lịch noise, sự cố FP16 và scorecard đầy đủ xuống phụ lục.

**Mục lục:** 1. Central question and claim boundaries · 2. Measuring useful diversity across repeated answers · 3. Validity loss and residual concentration · 4. Local EOS intervention and recovery conditions · 5. Phase B falsification test · 6. Held-out confirmation and limitations.

**Thay phần Status, TL;DR và Central RQ bằng các câu sau:**

> WS-5 met the prespecified State 4 trigger for the promoted EOSER+TAPS configuration. Phase B is authorized as a bounded intervention pilot. Final confirmation is reserved for the held-out prompts.
>
> We study the breadth of usable answers exposed by repeated decoding from a fixed checkpoint. On two instruction-tuned diffusion LLMs, this breadth depends on both the yield of usable responses and the concentration of content among them.
>
> **Central RQ.** At a fixed checkpoint and sampling budget, how do commitment decisions affect the range of useful answers across repeated generations, and when does concentration persist among valid responses?

**Thay C3–C4** bằng “Matched-state EOS interventions on two BF16 checkpoints” và “Held-out evaluation of answer-group coverage and human-rated idea diversity *(planned)*”. Đặt bảng **84 lượt khớp / 17 nhóm so với 85 / 43** ngay sau kết quả H1/H2. Đây là cầu nối tự nhiên từ metric sang câu hỏi của Theme. [Scope hiện tại](/home/tuantb/diffusion_collapse/docs/current/PROBLEM_SCOPE_V3.1.md:9)

### `LITERATURE_SURVEY_2025_2026.md`

**Giữ** năm cụm, hai arXiv ID đã sửa và mô tả toán tử gốc. **Cắt** “What stays uniquely ours”, “proves annealing alone fails”, “matched AR twins”, cùng các câu dùng kết quả của một port để phán xét toàn bộ phương pháp. Mỗi dòng thực nghiệm cần ghi rõ **đã chạy ở split nào, trên sampler nền nào, hay chỉ đối chiếu khái niệm**.

**Mục lục:** 1. Homogenization and accessible knowledge · 2. Termination and padding · 3. Exploration and conditioning · 4. Commitment order and parallel decoding · 5. Remasking and compute · 6. Tested comparisons and remaining novelty boundary.

**Thay đoạn claim calibration và baseline matrix cuối tài liệu:**

> Prior work establishes EOS overflow, time-dependent exploration, and sampler-induced concentration. We test how these phenomena affect the number and variety of usable answers obtained from repeated independent generations on fixed checkpoints.
>
> WS-5 crossed EOSER ranking with TAPS conditioning perturbations on a shared confidence-ordered sampler (`maskgit_plus` / `low_confidence`). The full factorial was screened on development prompts. The promoted combination and selected controls were evaluated on validation prompts.

Thay toàn bộ `entropy (C00)` bằng `maskgit_plus / low_confidence (C00)` khi nói về WS-5. Giữ `entropy` đúng chỗ ở chẩn đoán H1 và policy của probe WS-3. Thay số hiệu ứng NF4 `+66.8 pp` trong dòng RPD bằng dẫn chiếu tới probe BF16 có đủ model, hướng, bin và đối chứng. [Survey hiện tại](/home/tuantb/diffusion_collapse/docs/current/LITERATURE_SURVEY_2025_2026.md:68)

### `MASTER_EXECUTION_ROADMAP.md`

**Giữ** manifest ba tầng, hai budget, audit mù hai annotator và bảng `test_unseen` riêng. **Cắt khỏi đường găng** các bước A.5 đã làm, mệnh đề “weights preserve higher latent semantic diversity than AR”, cam kết controller sẽ “eliminate spillover”, và thiết kế mặc định ba module EOS + noise schedule + repetition guard. Đưa lịch sử compute và inventory baseline sang phụ lục.

**Mục lục:** 1. Completed evidence and open question · 2. Locked estimands, comparators and margins · 3. Minimal controller and state-ablation pilot · 4. Go/stop decision · 5. Held-out evaluation and human audit · 6. Manuscript and release.

**Thay các đoạn “Core Thesis Locked”, “Phase B Precondition” và “Gate B”:**

> With checkpoint weights fixed, changing the decoding rule changes observed valid diversity and answer-group coverage. The magnitude and form of the change vary by checkpoint, task and budget.
>
> WS-5 is complete. First evaluate stand-alone EOSER on the promoted candidate’s validation and short-answer protocol. Then compare one state-dependent intervention with its time-only and within-step shuffled-state controls at matched compute.
>
> Advance the method claim only if the locked primary comparison improves valid diversity, all prespecified quality constraints are met, and the state ablation supports the proposed mechanism. If the evidence remains inconclusive or the controller fails, proceed to held-out confirmation of the diagnostic findings.

Khóa comparator, margin và rubric sau calibration trên dev. Báo riêng **95 CovQA + 50 InfChat** của `test_unseen`; toàn bộ `445q` chỉ là bảng tổng hợp vì chứa cả dữ liệu đã dùng phát triển, gồm toàn bộ 200 PopQA. Nếu chỉ đủ nguồn lực cho một việc ngoài pilot controller, tôi ưu tiên **human audit theo tập tám câu trên dữ liệu held-out**. Nó trả lời câu hỏi quyết định đối với ACL: những đáp án mà metric phân biệt có thực sự cung cấp thêm ý đúng và hữu ích cho người đọc hay không. [Roadmap hiện tại](/home/tuantb/diffusion_collapse/docs/current/MASTER_EXECUTION_ROADMAP.md:90) · [Thiết kế human audit đã có](/home/tuantb/diffusion_collapse/docs/current/MASTER_EXECUTION_ROADMAP.md:129)

---

## Vòng 2 — Phản biện cơ chế Phase B (`H1` vs `H2`), Ranh giới với `RPD/EOSER` & Khóa Gate B (`V3.2`)

**Chốt A cho V3.2.** Giữ *Which Answers Remain Reachable?* làm trục bài báo. `State 4` mở một phép thử cơ chế có giới hạn. Chỉ cân nhắc B nếu dữ liệu mới cho thấy **mỗi thành phần có tác dụng riêng và tổ hợp vẫn giữ chất lượng**. Loại C khỏi roadmap. ACL Theme mời trực tiếp nghiên cứu thực nghiệm về cơ chế decoding và độ rộng của tập câu trả lời. [ACL 2027 CFP](https://2027.aclweb.org/calls/main/)

### 1. Vì sao chọn A, và Phase B cần chạy gì?

Phản biện của anh/chị đúng ở điểm quyết định. **Đề xuất trước của tôi đã đặt kỳ vọng quá lớn vào cổng EOS.** Trên LLaDA C11-full, **97/160 lượt khớp chỉ phủ 17 nhóm**, trong khi Llama-AR có **85/160 lượt khớp phủ 43 nhóm**. Ở half, LLaDA vẫn chỉ phủ **17 nhóm** với **84/160 lượt khớp**. `0/160` output rỗng loại được cách giải thích trực tiếp bằng mất lượt do câu rỗng. Nó chưa loại mọi ảnh hưởng của EOS lên quỹ đạo. Điểm compliance `0.865` thuộc short suite ở **half**. Không nên gộp ba phép đo thành một tuyên bố “H1 đã biến mất”. [Kết quả WS-5](/home/tuantb/diffusion_collapse/results/phase_a5_ws5/WS5_COMPLETE_REPORT.md:38)

WS-1 cho lý do cụ thể để thử order exploration. Trên LLaDA `maskgit_plus`, khi giữ cùng chính sách chặn EOS, bật stochastic order đưa `SymValidPair` từ `0.039→0.114` (`p_Holm=0.0072`). CovQA cũng tăng `0.212→0.375`, nhưng trên 10 prompt, `p_Holm=0.0608`. Vì vậy **“17→30+ nhóm” là giả thuyết thăm dò**, không phải điều kiện thành công. RPD đã dùng độ ổn định qua các layer và bất định tích lũy của prefix để quyết định commit. Giá trị riêng của bài là kiểm tra *quyết định nào làm thay đổi số đáp án hữu ích người dùng tiếp cận được*. [WS-1](/home/tuantb/diffusion_collapse/results/phase_a5_plus/WS1_H1_H2_ANALYSIS.md:109) · [RPD](https://arxiv.org/abs/2609.36452)

**Thiết kế tối thiểu:** Lấp C10 trên `val_unseen` và `short_suite`. Sau đó chạy một factorial nhỏ ở `T=L/2` trên cả hai checkpoint, giữ `TAPS=off`, cùng prompt, `K=8`, nhiệt độ token và NFE. Hai yếu tố là **EOS theo thời gian / EOS theo trạng thái** và **thứ tự deterministic / stochastic**. C10 chính là ô đối chứng đầu tiên. Khóa một mức `alg_temp` đã dùng ở WS-1. Dành `T=L` cho kiểm tra độ bền của contrast chính.

- **Đọc H1:** Ở cùng thứ tự commit, so hai chính sách EOS. Kiểm tra output rỗng, số lượt khớp, completion trên prompt mở và compliance khi được yêu cầu trả lời ngắn. Dùng đối chứng hoán vị tín hiệu trạng thái trong cùng bước \(t\) để kiểm tra giá trị của thông tin trạng thái.
- **Đọc H2:** Ở cùng chính sách EOS, bật stochastic order. Báo nhóm phân biệt **theo prompt**, NormRecall@8 và Rep4. Kiểm tra thêm số nhóm khi lấy cùng số lượt khớp ở hai phía trên các prompt đủ điều kiện, kèm `n_common`. Nhờ vậy có thể phân biệt tăng coverage do có thêm lượt khớp với tăng coverage do các lượt khớp trải ra nhiều đáp án hơn.

### 2. Khóa Gate B ngay trong V3.2

| Quyết định | Quy tắc khóa |
|---|---|
| **CovQA non-inferiority** | **\(\delta_{\rm cov}=0.025\)** tuyệt đối trên NormRecall@8, dùng chung cho hai checkpoint. Với prompt có ít nhất tám nhóm chuẩn, biên này tương ứng chấp nhận mất trung bình tối đa **một nhóm trên năm prompt**. Với ít nhóm hơn, giữ mẫu số \(\min(8,G_q)\). Đạt khi cận dưới CI ghép cặp một phía 95% của `candidate − AR` vượt `−0.025`, so trên cùng prompt và với AR reference đã khóa. Đây là biên thực dụng đề xuất cho đánh giá tương lai. |
| **SymValidPair** | **Chọn superiority so với C10, ngưỡng chênh lệch `0`.** Nếu đưa ra claim cải thiện phương pháp, cận dưới CI ghép cặp một phía 95% của `candidate − C10` phải lớn hơn `0`, đồng thời qua các ràng buộc chất lượng đã khóa. AR là mốc mô tả. Bỏ cụm “matches AR” khỏi Gate B. |
| **Quyết định xuất bản** | `val_unseen` đã được xem, chỉ dùng quyết định pilot. Khóa contrast, margin, rubric và cách xử lý common support **trước** `test_unseen`. CI cắt biên thì ghi *chưa phân định*. Phase C vẫn tiến hành với **95 CovQA + 50 InfChat và human set-level audit**, kể cả khi controller thất bại. |

**Câu ghi đồng bộ vào Scope và Roadmap:** *“Phase B tests whether termination control changes usable-answer yield and whether commitment-order exploration broadens coverage among matched answers. Held-out confirmation of the diagnostic findings proceeds regardless of the intervention outcome.”*
