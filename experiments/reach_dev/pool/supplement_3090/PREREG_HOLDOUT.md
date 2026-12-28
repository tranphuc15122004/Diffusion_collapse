# Đăng ký trước thực nghiệm bổ sung & Hold-out độc lập (`PREREG_HOLDOUT`)

Ngày khoá: 2026-12-26 (trước khi mở bất kỳ câu nào của `newq2rest` [63q], `short_test_30` [30q], hoặc `newopen` [60p]).  
Mục đích: Xử lý trọn vẹn các phản biện về *adaptive reuse*, công bằng `top-p`, cô lập cơ chế `prior16`/`release1`, ranh giới đa từ/chung tiền tố, và đối chứng AR/Block-Diffusion trên phần cứng **1× RTX 3090 (24 GB) + 1× RTX A4000 (16 GB)**.

---

## 1. Hằng số & SHA-256 được khoá (KHÔNG chỉnh sửa `openfirst.py`)

| Tệp | SHA-256 |
|---|---|
| `experiments/reach_dev/pool/lfcode/openfirst.py` | `df6fdbbe1c7f4dae138ecdfdb96747db9e312d9462985116eb6540df40ef4c76` |
| `experiments/reach_dev/pool/newq2/newq2.jsonl` | `94e1224d529898cd5bba8975480a17549ff5dd1334ff4b84a7d41a94abdfc74b` |
| `data/short_test_30.jsonl` | `97d571021ca8d68833f9cf41a6977d6f53d8ae4b93e0a957182d5ff5ec4eee7b` |
| `data/short_answer_suite.jsonl` | `37855fbc5a9d46908ed8859b89779260ac33bcb780dcc4712092cd4fcc07861d` |
| `experiments/reach_dev/pool/supplement_3090/data/shared_prefix_40.jsonl` | `d6912d077c8590cbaa4fdab1ec907b36cf16527fd7c02acac1897e13e8030f36` |
| `configs/split_manifest.json` | `271d06581fca6d6d6a557a04434bb2068b6773c3bd1e951ba662a7bb0fec62d7` |

*Kiểm toán trùng lặp (`outputs/contamination_audit.md`) đã xác nhận:*
- `newq2_dev120` vs `covtest`: xác nhận **`newr_092` ↔ `covqa_016`** (18/18 nhóm trùng: *period 4 elements*); cộng 2 cặp giao thoa chủ đề qua `newr_029` (*franc currency* ↔ *AFRISTAT* `covqa_057` / *French* `covqa_128`).
- `newq2_rest63` (sắp xếp bằng `sha256(id)` lấy `[120:]`): **0 câu trùng nguyên văn** với `newq2_dev120`, `covtest`, hoặc `dev50`. Phát hiện 1 cặp giao thoa tập đáp án mạnh (`newr_023`: *founding member of NATO in 1949* vs `covqa_058`/`covqa_069`, 11/12 nhóm). Khi báo cáo B2a, **báo song song cả 63 câu lẫn độ nhạy 62 câu (loại `newr_023`)**.
- `shared_prefix_40` (20 câu chung tiền tố + 20 câu đa từ): **0 trùng** với `covtest` và `dev50` (chỉ `sp_01` giao `newr_047` trong `newq2_rest63`).
- *Hiệu chỉnh BGE-M3 trên NoveltyBench (A4, đã chạy trên CUDA, `outputs/noveltybench_bgem3_ari.md`):* `bge_m3_greedy_0.85` đạt **`ARI = 0.635`, `NMI = 0.945`, `Pearson = 0.607`, `MAE = 0.79`** (ổn định quanh `0.80–0.90`: `0.639 / 0.635 / 0.622`), cao hơn tất cả bộ đối chứng trước đây (`deberta_nli_070`: `0.568`, `deberta_nb_0500`: `0.548`, `mistral_pairwise`: `0.450`).

---

## 2. Thiết kế từng giai đoạn & Tiêu chí đọc kết quả (seed-matched paired bootstrap, 20.000 mẫu)

| Giai đoạn | Tập dữ liệu / Model / Seeds | Arms | Giả thuyết & Tiêu chí đạt |
|---|---|---|---|
| **B1** | `covtest` (95q) · `LLaDA, Dream` · seeds `404, 505, 606` | `daedal_topp, tct_topp, tlc_topp` (+ `B1_ext`: `eoser_topp, taps_topp`) | Kiểm chứng công bằng `top-p=0.95`: báo hiệu `OpenFirst − baseline_topp` và `baseline_topp − baseline_raw`. Đạt nếu không baseline `*_topp` nào đồng thời đạt cả `Acc` và `R@8` ≥ `OpenFirst`. |
| **B2a** | `newq2rest` (63q chưa mở) · `LLaDA, Dream` · seeds **`909, 1010`** | `openfirst, det_post, egi_paper, daedal, tlc_off32` | **Xác nhận độc lập 1 lần duy nhất (không chỉnh tham số):** (H-B2a-1) `Recall@8(OpenFirst) > Recall@8(Det, DAEDAL, TLC)` (cận dưới CI 95% > 0); (H-B2a-2) `Acc(OpenFirst) − Acc(Det)` cận dưới CI 95% ≥ −3 điểm; (H-B2a-3) `Acc(OpenFirst) > Acc(EGI)` (cận dưới > 0). |
| **B2b** | `short_test_30` (30q niêm phong) · `LLaDA, Dream` · seeds **`909, 1010`** | `openfirst, det_post, egi_paper, daedal, tlc_off32` | Guardrail Phase C: `Compliance ≥ 0.85` và `Rep4 < 0.02` trên từng model. |
| **B2c** | `newopen` (60p chưa mở) · `LLaDA, Dream` · seeds **`909, 1010`** | `openfirst, det_post, egi_paper, tlc_off32` | **Xác nhận độc lập văn bản mở:** `SVP(OpenFirst) > SVP(Det, TLC)` (cận dưới > 0), `Rep4 < 0.02`; tách riêng đóng góp `both_valid` và `distance` khi so với `EGI`. |
| **B3** | `covtest` (`prior16`, `release1`) + `inftest` (`release1`) · `LLaDA, Dream` · seeds `404, 505` | `prior16`, `release1` | Cô lập sạch: (1) `beta0 − prior16` trên **cùng canvas 46** đo thuần tác dụng làm phẳng `T=4`; (2) `OpenFirst − release1` kiểm tra ép 15 ô sau ô 0 (`lead=16`) có thực sự cần thiết để giảm `broken%` trên InfChat không. |
| **B4** | `shared_prefix_40` (20 `shared_prefix` + 20 `multi_word`) · `LLaDA, Dream` · seeds `909, 1010` | `openfirst, det_post, egi_paper, lead` | Thí nghiệm điều kiện biên (mô tả): báo riêng `Acc/R@8/#Ans` và tỷ lệ `closed`/`open` cho từng nhánh `shared_prefix` vs `multi_word`. |
| **C1** | `covtest` (95q, seeds `404, 505`) + `dev50` (seed `1`) · `Qwen2.5-7B-Inst` (+ `Llama-3.1-8B-Inst`) | `ar_openfirst` | Định lượng ưu thế kiến trúc dLLM vs AR: so `Acc/R@8/#Ans` và **NFE (`calls`, `tokens`, `seconds`)** của `ar_openfirst` vs `OpenFirst (dLLM)`. |
| **C2a** | `LLaDA-8B-Base` · `covtest` (404, 505 ablations; tùy chọn 606–808 `covtest+inftest`) | `beta0, nocheck, lead, opendet` | Giải thích cơ chế `Acc` đi ngang trên Base (đóng vai trò *scope condition*, không tune trên Base). |
| **C2b** | `LLaDA2.0-mini` (`b=32`, gộp 3090+A4000) · `covtest` · seeds `404, 505` | `llada2_det, llada2_ord20, llada2_openfirst` | Kiểm chứng chuyển giao sang Block-Diffusion Tầng 3. |
| **C3** | `dev50` (seed `1`) + `infdev` (30p, seed `101`) · `LLaDA, Dream` | `of_always_check, of_always_open, of_shown8, of_shown16, of_most8` | Kiểm tra độ bền của heuristic phân nhánh `len < 12` và `MOST=16`. |

---

## 3. Quy tắc kỷ luật khoa học
1. **Không chạy lại `B2a/B2b/B2c` để chỉnh tham số.** Nếu một tiêu chí trượt trên tập chưa mở, ghi nguyên kết quả âm vào paper.
2. **Ghép cặp nghiêm ngặt theo `(question, seed)`** (trừ baseline tất định 1 seed như `SRD`).
3. **Không trộn kết quả 4-bit vào bảng BF16.** Mọi mô hình chạy ở `bfloat16`.

---

## 4. Bổ sung 2026-12-27 (Amendment — khoá trước khi chạy `B2c`, `ref_local`, `ref_hot`)

Để máy RTX 3090 + RTX A4000 tự chủ hoàn toàn khi chưa có `newopen.jsonl` và `merged/` từ coauthor:

| Tệp bổ sung | SHA-256 |
|---|---|
| `experiments/reach_dev/pool/supplement_3090/data/noveltybench_open_60.jsonl` | `fe8fe1e119b20caeb52a0e700d2e9168b13852d0cd5920962dd4fe78e58ab87e` |

- **Nguồn `B2c` mặc định (`noveltybench_open_60.jsonl`, 60 prompt):** Trích tất định từ benchmark công khai **`yimingzhang/novelty-bench`** (`NB-WildChat`, `data/wildchat-00000-of-00001.parquet`, rev `8d78adfc3896716724c6d8a8ad202bc77b8e3dff`). Bộ lọc cơ học trước khi chạy mô hình: 1 dòng ASCII, dài `35..220` ký tự, `≥ 6` từ, bắt đầu bằng động từ/từ hỏi mở (`write, tell me, explain, discuss, suggest, create, describe, what, how, why, imagine, compose, draft, compare, design, brainstorm, generate, give me`), loại prompt phụ thuộc ngữ cảnh thiếu/an toàn, loại trùng `infinity_chat100.jsonl`, sắp theo `sha256(id)` lấy 60 câu đầu (từ `452/1000` ứng viên hợp lệ). Biến `NEWOPEN_PATH` vẫn được ưu tiên nếu cung cấp `newopen.jsonl` riêng.
  - *Lý do không dùng `NB-Curated` (`humans.jsonl`):* `56/100` prompt có độ dài trung vị câu trả lời người thật chỉ `1–2` từ (chỉ `16/100` prompt `≥ 10` từ), sẽ bị luật `SVP` (`< 3` từ = bản hỏng) và router `len < 12` phân sai sang chế độ `closed`.
- **Stage tham chiếu tự chủ `ref_local` & `ref_hot` (chạy cục bộ 2 seed / 1 seed khi chưa có `merged/` 5 seed):**
  - `ref_local` (`3.260` ô): `covtest` (`openfirst, beta0, det_post, egi_paper, daedal, tct, tlc_off32`, seeds `404, 505`) + `inftest` (`openfirst, det_post, egi_paper, tlc_off32, daedal` seed `404`; `openfirst` seed `505`). Phục vụ A1 (`table-only`), A2 (`equal-hit`, loại `covqa_016`), A3b–d (`kind`, `cost`, FN), chuẩn bị A5 và ghép hiệu cặp B1/B3.
  - `ref_hot` (`950` ô): `covtest` (`lead, hot0..hot3`, seed `404`). Phục vụ A3a phân tầng độ dài.
  - *Minh bạch:* Mọi số audit rút từ `ref_local`/`ref_hot` phải ghi rõ là bản tham chiếu cục bộ **2 seed (`404, 505`) / 1 seed (`404`)**; nếu sau này nhận `merged/` 5 seed từ coauthor thì chạy lại `group_a --merged` để khớp 100% `BANG_CUOI_2026-12-26.md`.
