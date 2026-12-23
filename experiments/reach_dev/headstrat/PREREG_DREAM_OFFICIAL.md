# HNR so với EGI theo bài báo và TLC chính thức trên Dream-7B (khóa 2026-12-23 01:27, trước khi sinh)

Dream-v0-Instruct-7B, Modal L4, prompt few-shot, thiết lập như `PREREG_DREAM.md`; các nhánh chính thức như `PREREG_OFFICIAL.md`. HNR không đổi.
Nhánh cùng job: lf_hnr, det, egi_paper, tlc_off32. 50 câu, seed 3737, 3838, 3939, 4040, 800 ô, chỉ xem khi đủ. Ước tính ~3,5 USD. test_unseen không mở.

Tiêu chí (cận dưới CI 95% > 0): O1 Recall@8 − tlc_off32. O2 Acc − egi_paper. O3 ΔEH − egi_paper. O4 Recall@8 − egi_paper.
Báo cáo thêm A3 so với det và riêng val. Dự đoán: O1, O2, O4 đạt; O3 không chắc (trên LLaDA: +0,17 [−0,04; +0,39]). Không chỉnh HNR theo lượt này.
