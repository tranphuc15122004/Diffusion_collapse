# Wall probe: does a committed stop token near the head change the head law by itself? (written before the run, 2026-12-23)

LLaDA-8B-Instruct BF16, 50 CoverageQA questions (30 dev_touched + 20 val_unseen), prompts unified_fewshot and chat_template. test_unseen not used.
No decoding: one forward pass per canvas. Canvas = 64 masks, then only the listed positions are filled; read the law of position 0.
- none; wall d (stop token at d..63), d in 1,2,3,4,5,6,8,12,16,24,32,48; single d (one stop token at d), d in 1,2,3,4,5,6,8,16;
- control: newline token at d..63, d in 2,3,6;
- tower test at position 2: the 16 most likely values of position 2, one canvas each.
Head law = T 0.6, top-p 0.95, as in decoding.

Predictions
- W1 (cause): entropy of the head law at wall 2 is lower than with no wall, 95% CI below 0, both prompts.
- W2 (range): wall at d >= 8 changes entropy by less than 10% of the no-wall value, both prompts.
- W3 (one token is enough): a single stop at d = 2 gives at least half of the wall effect.
- W4 (selective): at wall 2 and 3, heads whose answers need >= 2 tokens lose more mass when wrong than when correct.
- W5 (control): newline fill at d = 2 lowers entropy less than the stop fill. Unsure.
If W1 or W2 fails, the "stop wall" explanation is dropped. Labels come from earlier dev/val runs; W4 is exploratory because the same labels suggested it.

## Result (2026-12-23 12:35, after the run)
| Prediction | unified_fewshot | chat_template | Verdict |
|---|---|---|---|
| W1 entropy wall 2 − none | −0.55 [−0.73, −0.38] | −0.75 [−0.97, −0.53] | holds |
| W2 relative change at wall 8 (limit 10%) | −7.8% | −12.7% | FAILS on chat |
| W3 one stop / full wall at d = 2 | 0.90 | 0.92 | holds |
| W4 long heads kept at wall 2, wrong / correct | 0.18 / 0.55 | no labels | holds, exploratory |
| W5 newline − none; stop − newline | −0.26; −0.30 [−0.42, −0.17] | −0.38; −0.37 [−0.53, −0.21] | holds |
By the rule above, W2 failing drops the claim "the wall acts only at short range". What stays is W1 + W3: one stop token near the head
changes its law by itself, strongly at d <= 3, with a weak tail further out. Using the measured curve instead of a cut-off is a decision made after seeing this.
Entropy lost with a single stop, mean of the two prompts: d=1 .85, 2 .52, 3 .26, 4 .20, 5 .14, 6 .10, 8 .08, 16 .06. This is close to 1/d.
Averaging the head law over the 16 likely values of position 2 does not give back the direct law: TV .24 and .35, so the conditionals are not consistent.

## Bổ sung 2026-12-24, 08h: loại dấu kết thúc
Phép đo ở trên đặt `<|endoftext|>`. LLaDA còn một dấu nữa, `<|eot_id|>`. Nhật ký giải mã thật (few-shot, các lúc chưa có token nội dung) cho biết dấu gần token đầu nhất là loại nào: ở ô 1, 96% là `<|eot_id|>`; ở ô 2, 87% là `<|endoftext|>`; từ ô 3, 100% là `<|endoftext|>`. Vậy **các số từ ô 2 trở đi dùng được, số ở ô 1 thì không**. Phép đặt tay với đúng loại dấu, và phép so theo từng câu hỏi trên cả hai mô hình: `../lfcode/stop_kind.py`, kết quả ở mục Insight của `../STORY_UPGRADE.md`.
