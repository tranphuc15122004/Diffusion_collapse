# HNR so với 7 baseline chính thức của partner (LLaDA, prompt chat, 30 câu DEV)

Nguồn: commit 6b4e9a7, `results/official_baselines_b200/dev`, seed 101, 202, RTX 3090. HNR: lượt chat, seed 8181–8484, A30 (`CHAT_RESULTS.md`).
Cùng model, prompt, số lượt, số bước và 30 câu; khác máy và khác seed. So sánh mô tả, không khóa thiết kế trước. CI 95% bootstrap theo câu.
Bộ chấm của chúng tôi cho lại đúng Acc và Recall trong báo cáo của partner ở cả 14 ô.

| Baseline | Acc | Recall@8 | HNR trừ: Acc | HNR trừ: Recall | HNR trừ: ΔEH |
|---|---:|---:|---|---|---|
| egi_paper | 60,00 | 10,14 | +1,56 [−2,50; +5,94] | +0,87 [−0,98; +2,84] | +0,06 [−0,19; +0,31] |
| official_tlc | 66,04 | 6,81 | **−4,48 [−7,19; −2,08]** | +4,20 [+2,50; +6,13] | +0,83 [+0,49; +1,19] |
| official_taps | 36,88 | 5,58 | +24,69 [+15,21; +35,11] | +5,42 [+2,07; +9,72] | +0,01 [−0,22; +0,24] |
| official_tct | 64,38 | 4,86 | −2,81 [−8,75; +3,75] | +6,14 [+3,06; +9,89] | +0,84 [+0,44; +1,27] |
| official_daedal | 64,17 | 4,62 | −2,60 [−8,33; +3,75] | +6,39 [+3,08; +10,50] | +0,83 [+0,46; +1,24] |
| official_eoser | 66,04 | 3,39 | −4,48 [−11,25; +2,50] | +7,62 [+4,22; +11,73] | +1,12 [+0,66; +1,63] |
| official_srd | 63,33 | 2,77 | −1,77 [−12,40; +8,85] | +8,23 [+4,70; +12,61] | +1,12 [+0,65; +1,63] |
| **lf_hnr** | 61,56 | 11,01 | | | |

- Recall: HNR cao nhất; hơn rõ 6/7 baseline. Với EGI chưa rõ trên 30 câu này; trong lượt cùng job 50 câu thì rõ (+1,87 [+0,32; +3,61]).
- Accuracy: HNR kém rõ TLC trên 30 câu này; với 4 baseline khác thấp hơn theo ước lượng điểm, CI chứa 0.
- TAPS trả lời rỗng 480/480 mẫu trên Dream và 172/480 trên LLaDA (lượt này chạy với `taps_ban_special: false`): cần kiểm tra cấu hình, chưa dùng làm baseline.
- Partner còn đo Infinity-Chat và bộ câu trả lời ngắn; HNR chưa chạy ở hai bộ đó.
- `phase_c` là đúng 95 câu test_unseen: chỉ đọc bảng tổng của baseline, không mở kết quả từng câu, chưa chạy HNR.
