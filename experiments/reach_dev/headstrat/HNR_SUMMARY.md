# HNR: tóm tắt cho người mới đọc (cập nhật 2026-12-23)

**HNR (head-only nucleus repulsion)**: sinh 8 lượt song song; tại token đầu của câu trả lời, mỗi lượt lấy mẫu trong nucleus của chính nó (T = 0,6; top-p 0,95)
với trọng số q(v)·exp(−g·c(v)/T), g = 64/7, c(v) = số lượt khác đã chốt token v. Mọi vị trí khác giữ nguyên. Bản chính `lf_hnr` chạy trên lịch LFstart2.
Code: `hnr.py`; chạy: `run_hnr.py`; phân tích: `analyze.py`.

CoverageQA, 50 câu (30 DEV + 20 val_unseen), 8 lượt, 32 bước, 64 vị trí. CI 95% bootstrap theo câu. Mỗi dòng là một lượt chạy riêng với seed mới.

| Mô hình, seed | Recall@8 − TLC10 | ΔEH − EGI nội bộ (T = 0,6) | Acc − Det |
|---|---|---|---|
| LLaDA, 1616–1919 (A30) | +3,50 [+2,27; +4,81] | +0,50 [+0,30; +0,71] | −6,06 [−11,13; −1,19] |
| LLaDA, 2020–2121 (L4) | +3,87 [+2,61; +5,20] | +0,49 [+0,29; +0,71] | −4,38 [−10,00; +1,38] |
| LLaDA, 2222–2525 (A30) | +3,42 [+1,91; +5,07] | +0,39 [+0,23; +0,58] | −6,56 [−11,25; −2,00] |
| LLaDA, 5151–5454 (A30) | +3,23 [+2,07; +4,42] | không chạy EGI | −6,31 [−10,88; −1,75] |
| LLaDA, 7171–7474 (A30) | +3,23 [+2,22; +4,30] | +0,46 [+0,26; +0,67] | −5,63 [−11,00; −0,19] |
| Dream-7B, 3131–3232 (L4) | +3,84 [+2,01; +5,76] | +0,73 [+0,46; +1,02] | +1,63 [−4,75; +7,75] |
| Dream-7B, 3333–3636 (L4) | +4,15 [+2,55; +5,88] | +0,83 [+0,53; +1,15] | 0,00 [−5,44; +5,56] |

## Kết quả trên câu hỏi mới (95 câu test_unseen, LLaDA, prompt chat, một lần duy nhất): `TEST_RESULTS.md`
- Recall: +3,53 [+2,08; +5,17] so với TLC chính thức; +1,29 [+0,03; +2,64] so với EGI theo bài báo (sát nút). Recall cao nhất trong mọi nhánh, kể cả 7 baseline của partner.
- Accuracy: +4,21 [+1,58; +7,07] so với EGI; **−3,36 [−6,05; −0,72] so với TLC**; −2,99 [−5,13; −0,92] so với nền LFstart2. A3 trượt.

## Nói được gì (50 câu phát triển)
- Recall và đa dạng hơn TLC ở mọi lượt, trên cả hai mô hình; hằng số không chỉnh lại cho Dream. Trên LLaDA, điều này đứng vững cả với code TLC gốc của tác giả:
  Recall +3,58 [+2,26; +4,96] (khối 32, mặc định) và +4,11 [+2,95; +5,34] (cả canvas) (`OFFICIAL_RESULTS.md`).
  Trên Dream: +4,39 [+2,54; +6,39] (`DREAM_OFFICIAL_RESULTS.md`). LLaDA với prompt chat: +4,15 [+2,53; +6,04] (`CHAT_RESULTS.md`).
- **Dream, prompt chat** (`DREAM_CHAT_RESULTS.md`): Recall +5,62 [+4,16; +7,16] so với TLC chính thức, +3,61 [+1,85; +5,69] so với EGI; Acc +16,25 [+11,62; +21,25] so với EGI. So với 7 baseline của partner: `PARTNER_BASELINES.md`.
- So với EGI theo bài báo (T đầu 0,9): Recall cao hơn trên Dream (+4,20 [+2,78; +5,76]) và sát nút trên LLaDA (few-shot +1,62 [+0,02; +3,17]; chat +1,87 [+0,32; +3,61]).
  Dream: đa dạng hơn ở cùng số câu đúng (ΔEH +0,80 [+0,52; +1,10]), Acc ngang (+1,00 [−1,63; +3,63]). LLaDA few-shot: Acc +8,25 [+3,19; +13,63]; với prompt chat thì chưa rõ (+2,94 [−0,50; +6,31]).
- Accuracy so với TLC10: LLaDA gộp 6 seed đầu −0,38 [−3,13; +2,42]; Dream gộp 6 seed +0,08 [−2,83; +2,96].
- Gắn vào TLC10 cũng có ích (+3,09 Recall [+1,94; +4,49]); gắn vào EGI thì không, vì EGI chốt token đầu của các lượt gần như cùng lúc (`HOSTS_RESULTS.md`).

## Chưa nói được gì
- **Trượt A3** (cận dưới Acc − Det ≥ −3) ở mọi lượt. Trên LLaDA với prompt few-shot, HNR kém Det khoảng 4–7 điểm accuracy; khoảng một nửa đến từ nền LFstart2.
  Với prompt chat, HNR ngang Det (+1,25 [−3,25; +5,88]) nhưng kém nền LFstart2 2,81 điểm [−5,38; −0,44].
- **Không vượt hẳn Self-Repulsion.** Trên cùng nền LFstart2 (`FAIR_RESULTS.md`), HNR hơn bản gốc λ = 64 13,5 điểm accuracy nhưng kém 2,5 Recall. Không cấu hình nào đã thử
  hơn HNR ở cả hai trục, song bản λ = 16 không phạt token kết thúc (chúng tôi sửa) thì ngang tầm. Các phép so cũ trên nền Det bất lợi cho nó (`SRSWEEP_RESULTS.md`).
- **Trên LLaDA, chưa hơn EGI theo bài báo về đa dạng ở cùng số câu đúng**: ΔEH few-shot +0,17 [−0,04; +0,39]; chat +0,15 [−0,01; +0,33]. Cột ΔEH ở bảng trên dùng EGI nội bộ T = 0,6, yếu hơn bản theo bài báo,
  nên không dùng làm luận điểm.
- 50 câu phát triển chỉ xác nhận trên seed mới. Trên câu mới (`TEST_RESULTS.md`) mới có LLaDA, chưa có Dream.
- PopQA (một đáp án đúng, 1 seed): Acc −1,62 [−3,25; −0,12] so với nền LFstart2.

## Đã thử và bỏ
Phạt mềm (`SOFT_RESULTS.md`), cổng nucleus và đuôi lạnh để nâng accuracy (`ACC_RESULTS.md`), HNR trên Det (`HNR_RESULTS.md`), LF065 + phân tầng (`LF065_RESULTS.md`),
đổi nhiệt độ token đầu (`LOGGING_RESULTS.md`).

Các file `PREREG_*.md` ghi thiết kế khóa trước khi sinh. Kết quả từng câu không đưa lên git, nên vài đường dẫn trong báo cáo (ô thô, `popqa_rows.txt`, `AUTOPILOT.md`) không có ở đây.

Đối chiếu với story của `docs/v3.4.3`: `STORY_FIT.md`. So với 7 baseline chính thức: `PARTNER_BASELINES.md` (DEV), `TEST_RESULTS.md` (95 câu).
