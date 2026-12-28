# Đánh giá OpenFirst & Kế hoạch thực thi bổ sung (Nhóm A, B, C)

Ngày lập: 2026-12-26  
Đối tượng: Đồng bộ giữa hai tác giả trước khi chốt phương pháp chính, chạy thực nghiệm bổ sung trên **1× RTX 3090 (24 GB) + 1× RTX A4000 (16 GB)**, và nộp **ACL 2027 Theme Track** (*Homogenization and Knowledge Collapse*).

---

## 1. Kết luận đánh giá: Có dùng OpenFirst làm thuật toán chính cho paper được chưa?

**Có — đây là ứng viên mạnh nhất và khớp nhất với toàn bộ kết quả Phase A.**

- Các hướng thuần *Order-Only* (`RCD-05`, `M3 RAC`, `LFstart2`) đã chạm trần thực nghiệm: trên `CoverageQA test` (5 seed), chỉ đổi thứ tự (`lead` / `LFstart2`) khôi phục khoảng 40–50% khoảng cách độ phủ so với `Det` (`1,06 → 1,44` LLaDA; `0,99 → 1,61` Dream) nhưng vẫn dưới `EGI` (`1,80 / 1,84`).
- **OpenFirst** kế thừa trực tiếp toàn bộ phát hiện Phase A (`Gate M0`: `Pos0` còn `1,46/1,19 bits` nhưng bị `<eos>` chiếm `87–94%` canvas; `0/16` decoder cũ qua đủ 3 trục) và xử lý nốt nút thắt bằng một công thức duy nhất:
  $$q(v) \propto \exp\bigl(z(v)/T + \beta s(v)\bigr), \quad T=4,\ \beta=2{,}5$$
  trong khi giữ nguyên: không huấn luyện, không nhãn/model ngoài, $K=8$ bản nháp độc lập, không post-hoc reranking, và tận dụng ưu thế hai chiều song song của dLLM (2-pass completion + chấm đồng loạt `LIST` hai chiều).
- **Điều kiện quy trình:** Cần duyệt [RESEARCH_LOCK_V2_DRAFT.md](./RESEARCH_LOCK_V2_DRAFT.md) để ghi nhận minh bạch 4 điểm lệch so với Lock v1.0 (*Order-Only*) và giữ `LFstart2` làm đối chứng thuần thứ tự.

---

## 2. Điểm mạnh ĐÃ THUYẾT PHỤC với ACL 2027

1. **Thoát khỏi đường đánh đổi trên 2 model lõi Instruct (5 seed, `BANG_CUOI_2026-12-26.md`):** OpenFirst đứng đầu về trung bình ở cả 4 chỉ số (`Acc`, `Recall@8`, `#Ans`, `SVP`); không có baseline nào — kể cả khi quét nhiệt độ hay gấp đôi lên 64 bước — vượt đồng thời cả `Acc` lẫn `Recall@8`.
   - `LLaDA Instruct`: `Acc 59,34 → 63,50`, `#Ans 1,06 → 1,87 (×1,8)`, `R@8 7,20 → 12,08`, `SVP 0,085 → 0,163`, bản hỏng `24,2% → 4,5%`.
   - `Dream Instruct`: `Acc 51,24 → 67,84`, `#Ans 0,99 → 2,27 (×2,3)`, `R@8 6,45 → 14,48`, `SVP 0,089 → 0,181`, bản hỏng `32,8% → 6,3%`.
2. **Ablation & can thiệp nhân quả sắc nét:** Đường đi `Det → mở đầu trước (T=0,6) → T=4 → +tự chấm` (bỏ tự chấm tụt `−14,82` LLaDA, `−18,29` Dream, `−14,41` Dream Base); `when1..32` chỉ tụt khi đẩy ô 0 tới bước cuối `32`; `hot1..4` chỉ ô 1 thêm đáp án (`+0,82 / +0,86`).
3. **Khả năng dự đoán trước hiếm thấy (Bảng 17):** Từ bảng token đầu (trước khi sinh), đoán kết quả 8 bản nháp lệch trung bình chỉ **1,2 điểm Acc** và **0,05 đáp án** trên 21 lượt chạy.
4. **Minh bạch thống kê:** Đã báo tách `SVP` (cặp dùng được vs khoảng cách nghĩa), báo đủ Base models, nêu rõ giới hạn thống kê (Acc hơn DAEDAL/TCT/SRD 2–3 điểm nhưng CI chứa 0; LLaDA R@8 ngang EGI nhưng Acc hơn `+9,58`).

---

## 3. 6 điểm yếu / lỗ hổng mà Reviewer 2 sẽ xoáy sâu (lý do cần chạy Nhóm A, B, C)

1. **`table-only` vs diffusion continuation:** Bảng 16 cho thấy `91,2%` (LLaDA) và `90,4%` (Dream) bản nháp trùng y hệt câu hoàn tất 2-pass greedy đã chấm. Cần đối chứng **A1 (`table-only`)** để định lượng phần đóng góp thật sự của ~184 chuỗi diffusion phía sau.
2. **Hai chế độ tác vụ (*Closed* vs *Open*) ghép bằng heuristic `len < 12`:** Trên `InfChat`, tự chấm tắt ở `88%` (LLaDA) và `98%` (Dream) prompt; phần thắng `SVP` so với `EGI` đến từ giảm bản hỏng (`+9,2 / +7,6` điểm % cặp hợp lệ), khoảng cách nghĩa trong cặp hợp lệ chưa thấy khác (`−0,003` và `+0,010`). Cần viết rõ 2 chế độ tác vụ + chạy **C3** (sensitivity cho `len < 12`, `MOST=16`, `always-open`/`always-check`).
3. **Thiên lệch đáp án 1-từ / rời tiền tố trên CoverageQA:** Trung vị đáp án CoverageQA là 1 từ và ~98% cặp đáp án chuẩn có tập token đầu rời nhau sẵn (`98,47%` / `98,00%`). Cần phân tầng `hot1..4` (**A3**) và tập chẩn đoán `shared_prefix_40` (**B4**: 20 câu chung tiền tố + 20 câu đa từ) để khóa điều kiện biên.
4. **Công bằng `top-p=0,95`, *adaptive reuse*, contamination & lỗi ghép seed `equal-hit`:**
   - 5 baseline (`DAEDAL, TCT, TLC, EOSER, TAPS`) chạy không cắt `top-p=0,95` → xử lý bằng **B1** (`enforce_top_p=True`).
   - 2 tập test đã mở qua nhiều đời method; cấu hình chấm chọn từ 122 tổ hợp dev; trùng `newr_092 ↔ covqa_016` → xử lý bằng **A2** + lượt xác nhận độc lập 1 lần duy nhất **B2** (`newq2rest` 63q, `short_test_30`, `newopen` 60p).
   - `final_report.diff()` ghép `equal-hit` theo tích Descartes các seed → vá đối chứng bằng `diff_seed_matched()` trong **A2** và `report_supplement.py`.
5. **Nhiễu độ dài canvas trong ablation & thiếu `release1`:** `beta0` chạy canvas 46 còn `nocheck`/`lead` chạy canvas 62/64; chưa cô lập riêng việc ép 15 ô sau ô 0 (`lead=16`) so với `LFstart2` → xử lý bằng **B3** (`prior16` và `release1`).
6. **Chưa khép kín Base / Tier-3 / `short_test_30` / đa judge:** `Dream` đạt `0,846` trên 24 câu ngắn (< `0,85`), chưa chạy `short_test_30`; `LLaDA Base` mới có 2 seed (thiếu ablation); chưa có chuyển giao `LLaDA2.0-mini` (Tầng 3); Bảng 14 mới có 1 LLM judge (Claude) vs EGI → xử lý bằng **A5**, **B2b**, **C1** (`AR + OpenFirst`), **C2a/C2b**.

---

## 4. Phân bổ phần cứng (1× RTX 3090 24 GB + 1× RTX A4000 16 GB)

| GPU | VRAM | Vai trò | Lưu ý kỹ thuật |
|---|---:|---|---|
| **RTX 3090 (`GEN_GPU=0`)** | 24 GB | 1 worker BF16 duy nhất cho model 7B/8B (`LLaDA-8B`, `Dream-7B`, `Qwen2.5-7B`, `Llama-3.1-8B`) | Dùng `lean()` (`split(2)` + `rank_chunk_size=1`). Không chạy nguyên bản `b200.py` (đòi ≥ 29 GB). |
| **RTX A4000 (`EMBED_GPU=1`)** | 16 GB | `BAAI/bge-m3` FP32 (~2,3 GB) tính `sims.json`, `SVP`, và A4 NoveltyBench | Không chạy model 7B/8B BF16 độc lập trên A4000 (tránh OOM / không hạ 4-bit cho bảng chính). |
| **Gộp `0,1`** | 40 GB | Riêng **`C2b` (`LLaDA2.0-mini`)** | `device_map="auto"` + `max_memory` tự động theo VRAM từng card. |

---

## 5. Checklist thực thi Nhóm A, B, C & Kết quả đã hoàn tất

### Nhóm A — Audit & Calibration (0 GPU 3090 / dùng A4000 + CPU)
- [x] **A4 — Hiệu chỉnh `BAAI/bge-m3` ngưỡng `0,85` trên NoveltyBench** *(ĐÃ CHẠY XONG trên CUDA, [noveltybench_bgem3_ari.md](./outputs/noveltybench_bgem3_ari.md))*
  - **`bge_m3_greedy_0.85`**: **`ARI = 0,635`**, **`NMI = 0,945`**, **`Pearson = 0,607`**, **`MAE = 0,79`** (ổn định ở `0,80–0,90`: `0,639 / 0,635 / 0,622`).
  - Vượt toàn bộ các phương pháp đã hiệu chỉnh trước đó (`deberta_nli_070`: `0,568`, `deberta_nb_0500`: `0,548`, `mistral_pairwise`: `0,450`).
- [x] **A2 (phần 1) — Kiểm toán trùng lặp dữ liệu** *(ĐÃ CHẠY XONG, [contamination_audit.md](./outputs/contamination_audit.md))*
  - `newq2_dev120` vs `covtest`: xác nhận **`newr_092 ↔ covqa_016`** (`18/18` nhóm); cộng 2 cặp giao thoa chủ đề qua `newr_029`.
  - `newq2_rest63`: **0 câu trùng nguyên văn** với `newq2_dev120`, `covtest`, `dev50` (1 cặp giao tập đáp án mạnh `newr_023` vs `covqa_058`/`covqa_069`, `11/12` nhóm → báo song song 63q và 62q loại `newr_023`).
  - `shared_prefix_40`: **0 trùng** với `covtest` và `dev50`.
- [ ] **A1 (`table-only`) + A2 (seed-matched `equal-hit` & loại `covqa_016`) + A3 (`hot1..4`, routing `kind`, `cost['tokens']`, FN errors)** — *chờ tệp `merged/` từ coauthor*, chạy 1 lệnh `bash run_3090.sh group_a --merged "$MERGED_DIR"`.
- [ ] **A5 (chấm mù đa judge + 50 cặp human eval)** — `blind_judge_prep.py prepare` → `run_llm_judge.py` (2 provider khác họ) + bạn/coauthor điền `human_blind_pairs.csv` → `blind_judge_prep.py score`.

### Nhóm B — Thực nghiệm sống còn (~10,9h không gồm B2c; +~6,4h khi có `newopen.jsonl`)
- [ ] **B1** (`1.710 ô`, ~2,1h): `daedal_topp, tct_topp, tlc_topp` trên `covtest` (`seeds 404, 505, 606`). *(Tùy chọn `B1_ext`: `eoser_topp, taps_topp`, `760 ô`, ~1,5h).*
- [ ] **B3** (`960 ô`, ~2,8h): `prior16` (`covtest`), `release1` (`covtest + inftest`) (`seeds 404, 505`).
- [ ] **B2a** (`1.260 ô`, ~2,2h): `newq2rest` (63q chưa mở, `seeds 909, 1010`, 1 lần duy nhất).
- [ ] **B2b** (`600 ô`, ~1,0h): `short_test_30` (30q niêm phong, `seeds 909, 1010`).
- [ ] **B2c** (`960 ô`, ~6,4h): `newopen` (60p chưa mở, `seeds 909, 1010`) — *cần `NEWOPEN_PATH` từ coauthor*.
- [ ] **B4** (`640 ô`, ~1,2h): `shared_prefix_40` (20 `shared_prefix` + 20 `multi_word`, `seeds 909, 1010`).

### Nhóm C — Nâng tầm paper (chọn lọc theo quỹ thời gian)
- [ ] **C1** (`480 ô`, ~1,5h): `ar_openfirst` trên `Qwen2.5-7B-Instruct` (+ `Llama-3.1-8B-Instruct` nếu có quyền).
- [ ] **C3** (`800 ô`, ~3,0h): Sensitivity `of_always_check, of_always_open, of_shown8, of_shown16, of_most8` trên `dev50 + infdev`.
- [ ] **C2a_abl** (`760 ô`, ~1,5h): Ablation `beta0, nocheck, lead, opendet` cho `LLaDA-8B-Base` (`covtest`, `seeds 404, 505`).
- [ ] **C2a_seeds** *(tùy chọn, `2.175 ô`, ~6,9h)*: Thêm 3 seed `606, 707, 808` cho `LLaDA-8B-Base`.
- [ ] **C2b** *(tùy chọn, `570 ô`, ~2,9h, gộp 3090+A4000)*: Transfer check Tầng 3 `LLaDA2.0-mini` (`b=32`).

### Lịch trình 3–4 ngày gợi ý
| Ngày | RTX 3090 (`GPU 0`) | RTX A4000 (`GPU 1`) + CPU |
|---|---|---|
| **Ngày 1 (Ban ngày)** | `smoke` → **`B1`** (2,1h) → **`B3`** (2,8h) | Chạy `group_a --merged` (A1–A3, chuẩn bị A5) |
| **Ngày 1 (Qua đêm)** | **`B2a`** (2,2h) → **`B2b`** (1,0h) → **`B2c`** (6,4h) | Tính `BGE-M3` `sims.json` cho `B3` & `B2c` |
| **Ngày 2 (Ban ngày)** | **`B4`** (1,2h) → **`C1`** (1,5h) → **`C3`** (3,0h) → **`C2a_abl`** (1,5h) | Chạy `run_llm_judge.py` (2 judge API) + chấm tay 50 cặp CSV |
| **Ngày 2 (Đêm) / Ngày 3** | *(Tùy chọn)* **`C2b`** (2,9h, gộp 0+1) hoặc **`C2a_seeds`** (6,9h) | Ghép số vào `paper_tables_5seeds.tex`, chốt Lock v2 & viết bản thảo |

---

## 6. Tự chủ 100% khi chưa có tệp riêng từ Coauthor (cập nhật 2026-12-27)
1. **`B2c` mặc định dùng `noveltybench_open_60.jsonl`** (trích tất định từ **`NB-WildChat`** của `yimingzhang/novelty-bench`, 60 prompt thuần văn bản mở; không dùng `NB-Curated` vì `56/100` câu trả lời người thật chỉ `1–2` từ). Vẫn ưu tiên `NEWOPEN_PATH` nếu sau này nhận `newopen.jsonl`.
2. **`ref_local` (`3.260` ô) & `ref_hot` (`950` ô)** tự tạo dữ liệu tham chiếu 2 seed (`404, 505`) / 1 seed (`404`) cho A1, A2, A3, chuẩn bị A5 và ghép hiệu cặp B1/B3 mà không cần đợi `merged/`. Nếu sau này nhận `merged/` 5 seed từ coauthor thì chạy lại `group_a --merged` (~1 phút) để khớp đúng `BANG_CUOI_2026-12-26.md`.
