# Toàn bộ các bản đã chạy (LLaDA-8B-Instruct / CoverageQA và Phase B)

Đọc `SUMMARY_2026-12-20.md` trước để nắm kết luận. File này là mục lục số liệu đầy đủ.

## 1. Mọi nhánh có sinh thật: `results_tables/`

Gom tự động bằng `build_tables.py` từ toàn bộ ô kết quả trên máy (thư mục và file nén), loại trùng theo (nhánh, seed, câu).

| File | Nội dung |
|---|---|
| `results_tables/all_arms_dev_touched.csv` | **412 nhánh**, 20.191 ô, 30 câu DEV |
| `results_tables/all_arms_val_unseen.csv` | 6 nhánh, 48 ô, 8 câu validation (lượt bị dừng) |

Mỗi dòng: tên nhánh, số câu, seed, số ô, acc %, Recall@8 %, chênh so với Det / EGI / TLC10 (acc, recall, ΔEH), và tên đợt chạy.
Cách đọc:
- **Chỉ so các dòng cùng tập seed.** 286/412 nhánh chỉ chạy seed 404 (sàng lọc), số của chúng dao động lớn.
- Chênh lệch được ghép theo (seed, câu) chung với baseline; cột `n_vs_*` cho biết số ô ghép.
- `acc`/`recall` là trung bình trong câu rồi mới trung bình giữa các câu.
- Nhánh `probe4` có 1 ô cho kết quả khác nhau giữa hai lần chạy (cột `rerun_mismatch_cells`); giữ lần đọc đầu.
- Không có khoảng tin cậy và chưa hiệu chỉnh cho việc thử hàng trăm nhánh: **dòng cao nhất không phải bằng chứng là tốt nhất.**

## 2. Bảng theo từng vòng, kèm khoảng tin cậy và phép tính ngoại tuyến: `lf_research/*.csv`

124 file CSV mức nhánh do các vòng tối ưu sinh ra, gồm cả các luật chỉ tính kỳ vọng ngoại tuyến (không có trong mục 1).
Định nghĩa từng luật nằm trong các báo cáo `lf_research/*.md`.

| Nhóm | File |
|---|---|
| `adaptive*` | adaptive_all, adaptive_comparisons, adaptive_effects, adaptive_three, adaptive_time_control |
| `all*` | all_results |
| `ca*` | ca10_ablation, ca10_all, ca10_diagnostics, ca10_duplicates, ca10_effects, ca10_goals, ca10_pairs, ca10_partners, ca10_three, ca10_tokens, ca11_ablation, ca11_all, ca11_diagnostics, ca11_duplicates, ca11_effects, ca11_goals, ca11_pairs, ca11_partners, ca11_three, ca11_tokens, ca_collision_counts, ca_collision_summary, ca_matcher_results, ca_probe, ca_review32_contrast, ca_review32_summary, ca_review38_contrast, ca_review38_summary, ca_six_effects, ca_six_goals, ca_six_pairs, ca_six_partners, ca_six_results, ca_six_seeds, ca_six_summary, ca_summary10_arms, ca_summary10_counts, ca_summary10_diagnostics, ca_summary10_duplicates, ca_summary10_partners, ca_summary10_replication, ca_summary10_seed_gap, ca_summary10_tokens, ca_summary11_arms, ca_summary11_counts, ca_summary11_diagnostics, ca_summary11_duplicates, ca_summary11_partners, ca_summary11_replication, ca_summary11_seed_gap, ca_summary11_tokens, ca_sweep38_contrast, ca_sweep38_stress38, ca_sweep38_stress39, ca_sweep38_stress40, ca_sweep38_stress41, ca_sweep38_summary |
| `clock*` | clock4_comparisons, clock4_effects, clock4_pairs, clock4_partners, clock4_proxy, clock5_comparisons, clock5_effects, clock5_pairs, clock5_partners, clock5_proxy, clock6_comparisons, clock6_effects, clock6_pairs, clock6_partners, clock6_proxy, clock_all, clock_diagnostics, clock_duplicates, clock_sensitivity, clock_three |
| `decomposition*` | decomposition |
| `ed*` | edc7_ablation, edc7_effects, edc7_pairs, edc7_partners, edc8_ablation, edc8_effects, edc8_pairs, edc8_partners, edc9_ablation, edc_all, edc_arms, edc_contrasts, edc_contrasts28, edc_counts, edc_diagnostics, edc_duplicates, edc_partners, edc_replication, edc_three, edc_tokens |
| `eo*` | eos_clocks, eos_comparisons, eos_controls, eos_counts, eos_effects, eos_rejected |
| `red*` | redc_42_matched, redc_42_selected, redc_signals, redc_stress42, redc_stress43, redc_stress44, redc_stress46, redc_stress47, redc_summary42 |
| `source*` | sources |
| `spread*` | spread_clock, spread_comparisons, spread_effects, spread_screen |

## 3. Báo cáo theo đợt

- `LLADA_DEV_2026-12-18.md`, `LLADA_SWEEP_16_2026-12-18.md`: PAC và đợt quét đầu.
- `LLADA_LEFTFLOOR_2026-12-19.md`, `LEFTFLOOR_LOOP_2026-12-19.md`, `LF_TARGETS_2026-12-19.md`: họ leftFloor.
- `lf_research/`: thời điểm mở đầu câu, CA-EDC, GuardFloor, rủi ro ràng buộc.
- `strat/PREREG_FORK.md`: lượt validation bước 7 + phân tầng.
- `../phase_b_archive/`: toàn bộ báo cáo, verdict và code Phase B (trước đây chỉ nằm trong stash).
- Phase A / A.5: đã có sẵn trong `docs/` và `results/`.

Không đưa lên git: kết quả thô theo từng câu (văn bản sinh, ô JSON, file nén, log, bảng theo từng câu).
