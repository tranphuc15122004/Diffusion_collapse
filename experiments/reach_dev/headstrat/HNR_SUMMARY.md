# HNR: tóm tắt cho người mới đọc (2026-12-22)

**HNR (head-only nucleus repulsion)**: sinh 8 lượt song song; tại token đầu của câu trả lời, mỗi lượt lấy mẫu trong nucleus của chính nó (T = 0,6; top-p 0,95)
với trọng số q(v)·exp(−g·c(v)/T), g = 64/7, c(v) = số lượt khác đã chốt token v. Mọi vị trí khác giữ nguyên. Bản chính `lf_hnr` chạy trên lịch LFstart2.
Code: `hnr.py`; chạy: `run_hnr.py`; phân tích: `analyze.py`.

CoverageQA, 50 câu (30 DEV + 20 val_unseen), 8 lượt, 32 bước, 64 vị trí. CI 95% bootstrap theo câu. Mỗi dòng là một lượt chạy riêng với seed mới.

| Mô hình, seed | Recall@8 − TLC10 | ΔEH − EGI | Acc − Det |
|---|---|---|---|
| LLaDA, 1616–1919 (A30) | +3,50 [+2,27; +4,81] | +0,50 [+0,30; +0,71] | −6,06 [−11,13; −1,19] |
| LLaDA, 2020–2121 (L4) | +3,87 [+2,61; +5,20] | +0,49 [+0,29; +0,71] | −4,38 [−10,00; +1,38] |
| LLaDA, 2222–2525 (A30) | +3,42 [+1,91; +5,07] | +0,39 [+0,23; +0,58] | −6,56 [−11,25; −2,00] |
| LLaDA, 5151–5454 (A30) | +3,23 [+2,07; +4,42] | không chạy EGI | −6,31 [−10,88; −1,75] |
| Dream-7B, 3131–3232 (L4) | +3,84 [+2,01; +5,76] | +0,73 [+0,46; +1,02] | +1,63 [−4,75; +7,75] |
| Dream-7B, 3333–3636 (L4) | +4,15 [+2,55; +5,88] | +0,83 [+0,53; +1,15] | 0,00 [−5,44; +5,56] |

## Nói được gì
- Đa dạng hơn TLC10 và EGI ở mọi lượt có so, trên cả hai mô hình; hằng số không chỉnh lại cho Dream.
- Accuracy so với TLC10: LLaDA gộp 6 seed đầu −0,38 [−3,13; +2,42]; Dream gộp 6 seed +0,08 [−2,83; +2,96].
- Gắn vào TLC10 cũng có ích (+3,09 Recall [+1,94; +4,49]); gắn vào EGI thì không, vì EGI chốt token đầu của các lượt gần như cùng lúc (`HOSTS_RESULTS.md`).

## Chưa nói được gì
- **Trượt A3** (cận dưới Acc − Det ≥ −3) ở mọi lượt. Trên LLaDA, HNR kém Det khoảng 4–7 điểm accuracy; khoảng một nửa đến từ nền LFstart2.
- **So với Self-Repulsion chưa ngã ngũ.** Các phép so cũ dùng nền Det, bất lợi cho nó (`SRSWEEP_RESULTS.md`). Phép so trên cùng nền LFstart2 (`PREREG_SRFAIR.md`) đang chạy.
- 50 câu này đã dùng khi phát triển: đây là xác nhận trên seed mới, chưa phải trên câu mới. `test_unseen` chưa mở.
- PopQA (một đáp án đúng, 1 seed): Acc −1,62 [−3,25; −0,12] so với nền LFstart2.

## Đã thử và bỏ
Phạt mềm (`SOFT_RESULTS.md`), cổng nucleus và đuôi lạnh để nâng accuracy (`ACC_RESULTS.md`), HNR trên Det (`HNR_RESULTS.md`), LF065 + phân tầng (`LF065_RESULTS.md`),
đổi nhiệt độ token đầu (`LOGGING_RESULTS.md`).

Các file `PREREG_*.md` ghi thiết kế khóa trước khi sinh. Kết quả từng câu không đưa lên git, nên vài đường dẫn trong báo cáo (ô thô, `popqa_rows.txt`, `AUTOPILOT.md`) không có ở đây.
