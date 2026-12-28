# 04 — Lịch Chạy `2× B200` (`3 Batch`), Ngân Sách & Danh Sách ĐỎ

> **Mục tiêu:** Tối đa hóa hiệu suất **`2× B200` (offline) + `1× RTX 3090` (local)**, đặt cổng `STOP/GO` cứng giữa từng batch để không đốt giờ B200 vô ích và không quay lại vòng lặp phình phụ lục.

---

## 1. Ngân Sách Compute & Ngày Công Thực Tế

| Mốc | `1× B200` gốc | **`2× B200` wall-clock** *(+15–20% overhead)* | Local `RTX 3090` *(verifier / smoke / AR)* | **Ngày công kỹ thuật, dữ liệu & viết bài** *(nút thắt thật)* |
| :--- | :---: | :---: | :---: | :---: |
| **`Clear 4.0`** | `37–88h` | **`~20–55h`** (`~1–2.3` ngày GPU) | `4–16h` | **`7–16` ngày công** |
| **`Strong 4.5`** | `66.5–124h` | **`~35–78h`** (`~1.5–3.3` ngày GPU) | `8–30h` | **`11–24` ngày công** |

- **Vì sao `3–0` quyết định DỜI KHỎI `2027-01-04 AoE`:** `2× B200` rút ngắn GPU xuống còn `1–3` ngày máy, nhưng **không** nén nổi `7–16` ngày công vá `#0`, dựng sạch `#3/#4/#5b` `0%` overlap, kiểm định thống kê và viết lại bài trước `REFT + EGI + FFS`.
- **Ghi chú offline node:** Tuân thủ nghiêm đường dẫn cô lập `/workspace/storage-shared/nlp/users/phuctd8/temp` theo [`../B200_SERVER_PATHS.md`](../B200_SERVER_PATHS.md) & [`../B200_SERVER_RUNBOOK.md`](../B200_SERVER_RUNBOOK.md).

---

## 2. Giai Đoạn Pre-Flight (`0h` B200 — Chạy Hoàn Toàn Trên `RTX 3090` / CPU)

1. Vá toàn bộ mục **`F0.1–F0.10`** của [`03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md`](./03_EXPERIMENTS_DATASETS_MODELS_BLUEPRINT.md); xác nhận unit test **`3,150/3,150` alias round-trip = `100%`**.
2. Cài đặt & unit-test **`v2` (`UPGRADE-PROBE`)**: cả 2 nhánh $\hat{b}$ (*pilot-trie* / *early-entropy*) và cờ `--rank-chunk-mode native_batch8`; đảm bảo `0` leak từ gold/verifier vào $\hat{b}$.
3. Dựng & kiểm tra **DAG generator + verifier Python 10 dòng** cho **`#5b`** (pilot `30` bài), đồng thời bắt đầu kiểm định thủ công **`#3` (`N≥80` $b>1$ + `40` $b=1$)** và **`#4` (`N=150–200`, `0%` overlap)**.
4. Kiểm tra đường dẫn trọng số trên node offline: `LLaDA-8B-{Base,Instruct}`, `Dream-v0-{Base,Instruct}-7B`, `Qwen2.5-7B-{Base,Instruct}`, `Llama-3.1-8B-{Base,Instruct}`, **`LLaDA2.0-mini`**, và **`SDAR-8B-Chat-b32`** *(ghi chú venv tách riêng `transformers==4.52.4`)*.
5. Smoke test `10` câu end-to-end đạt exit `0`, JSONL lưu full float32/64 precision → đồng bộ lên B200.

---

## 3. Lịch Chạy Đúng `3 Batch` Trên `2× B200` (Song Song GPU 0 / GPU 1)

### Batch 1 — Correctness, Fair Table & Mechanism Pilot (`~8–12h` wall-clock)
| Thiết bị | Tác vụ |
| :--- | :--- |
| **B200 GPU 0** | Fair rerun `#0/#1` (`CoverageQA-95` vá alias + `Claude-63`: `Det`, baselines `top-p=0.95`, `EGI-8/16`, `REFT` pos-1, `SCOUT v1`, `List-only`, `Prompt-5`, `v2` dev) + pilot `#2` Backward Suppression trên **`LLaDA-8B-Instruct`**. |
| **B200 GPU 1** | Chạy đối xứng toàn bộ `#0/#1` + pilot `#2` Backward Suppression trên **`Dream-v0-Instruct-7B`**. |
| **Local `3090`/CPU** | Kiểm định `DAG` verifier (`#5b`), hoàn tất hash manifest & `0%` overlap audit cho `#3` & `#4`, rescoring đối chiếu *Legacy vs Canonical*. |

> **Cổng `GO #1` (Khóa cứng `config_lock.json`):**
> - Alias `0/3,150` lệch; latency & chunking đồng nhất (`≤5%`); run tái lập được.
> - Backward suppression pilot đúng chiều trên `LLaDA` & `Dream`.
> - Chốt **1 biến thể $\hat{b}$ duy nhất** trên `CoverageQA-dev` (`≤50` câu) và băm SHA-256 **`config_lock.json`**. *(Mở/tắt ablation bậc 3 Bayes gate quyết định tại đây — **cấm chỉnh sửa hyperparam vĩnh viễn sau cổng này!**)*

---

### Batch 2 — Core Mechanism, Popular Spectrum & Natural Crossover (`#2` + `#3`, `~12–22h` wall-clock)
| Thiết bị | Tác vụ |
| :--- | :--- |
| **B200 GPU 0** | `#2` full (`k=1`, `≥3` fresh seeds, trajectory $M_t, H_t, N_{\mathrm{eff},t}, C_t$) + `#3` Natural Crossover trên **`LLaDA-8B` (`Instruct` + `Base`)** → **`LLaDA2.0-mini`** *(intra-block vs cross-block boundary!)* → **`Llama-3.1-8B-Instruct`** (`#2`, `#3`). |
| **B200 GPU 1** | `#2` full + `#3` trên **`Dream-v0-7B` (`Instruct` + `Base`)** → **`Qwen2.5-7B-Instruct`** (`#2`, `#3`) → nhận shard `#3` còn lại của **`LLaDA2.0-mini`** *(hoặc smoke test `SDAR` nếu nhắm `4.5`)*. |
| **Local `3090`/CPU** | Đóng băng final JSONL của `#4` & `#5b` (`150–200` DAG instances); vẽ sơ bộ Figure `#2` & `#3` kiểm tra chất lượng thống kê. |

> **Cổng `GO #2` (Quyết định nhánh `Clear 4.0` vs `ABORT v2`):**
> - Full-Canvas `LLaDA` & `Dream` đều PASS `#2` (excess suppression CI loại `0`) và `#3` (`b` thắng `1` & `b+1`, CI loại `0`).
> - AR Twins đạt negative control (`backward suppression ≈ 0`).
> - `#5b` pilot `30` bài đạt `valid@16 ≥ 40%` & `≥20%` bài có `≥2` nghiệm phân biệt *(nếu trượt → giảm độ sâu 1 lần trên dev; trượt tiếp → chuyển dự phòng `Countdown/Game-of-24`)*.
> - Nếu `v2` trượt cổng localization/rescue → **ABORT nhánh `v2`**, giữ `#4/#5b` cho frozen causal probes!

---

### Batch 3 — Locked Generalization (`#4` + `#5b`) → Mở Ô `★` Cho `Strong 4.5` (`~15–24h` wall-clock)
| Thiết bị | Tác vụ |
| :--- | :--- |
| **B200 GPU 0** | **`Clear 4.0`:** **`LLaDA-8B-Instruct`** chạy **`#4`** (`N=150–200`, 1 lần khóa config) & **`#5b`** (`DAG`). **Sau khi `4.0` xong (`★ 4.5`):** **`LLaDA2.0-mini`** chạy `#4`, `#5b`, `#0/#1` (`CoverageQA-95` + `QAMPARI-500`), causal rescue $T\in\{16,32,64\}$. |
| **B200 GPU 1** | **`Clear 4.0`:** **`Dream-v0-Instruct-7B`** chạy **`#4`** & **`#5b`**. **Sau khi `4.0` xong (`★ 4.5`, venv riêng `transformers==4.52.4`):** **`SDAR-8B-Chat-b32`** chạy `#2` (biên `block=32`) & `#3`; sau đó quay lại venv chính chạy **`Qwen2.5-7B-Inst` / `Llama-3.1-8B-Inst`** trên `#4/#5b` và **`Base` pairs** trên `#2/#3`. |
| **Local `3090`/CPU** | Bootstrap `20,000` paired resamples, Holm correction, xuất bảng LaTeX/hình PDF vector tự động từ raw logs (cấm copy tay số liệu!). |

> **Cổng `STOP #3` (Đóng băng dữ liệu trước khi viết bài):**
> - **Cắt `SDAR` không thương tiếc** nếu lỗi venv `transformers==4.52.4` tốn quá **`4h` debug** (`LLaDA2.0-mini` đã gánh trọn trụ Block-Diffusion!).
> - Nếu chạm trần giờ GPU hoặc hoàn tất `#4/#5b` + `LLaDA2.0-mini` → **đóng băng toàn bộ logs**, cấm mở thêm thí nghiệm hoặc tune lại bất kỳ tham số nào trên `#4`.

---

## 4. Danh Sách ĐỎ (Hard Kill List — Áp Dụng Mọi Giai Đoạn)

1. ❌ **CẤM** hồi sinh `Infinity-Chat` thành thí nghiệm Main (cấm thêm prompt/seed, ép ngưỡng `12` token, chạy lại LLM-judge kéo `Distance`). Đóng băng theo `IC-C`.
2. ❌ **CẤM** mở thêm bất kỳ benchmark nào ngoài bảng Mục 3 của `03_...md` (đặc biệt cấm `WildChat`, `AlpacaEval`, `MT-Bench`, `MATH`/`GSM8K`/`AIME` RLVR).
3. ❌ **CẤM** biến bài báo thành "`REFT` phiên bản diffusion" hoặc *SOTA universal decoder*.
4. ❌ **CẤM** lùi về `First-Content-Token Commitment` (`f`) làm centerpiece nếu `#3` FAIL *(chỉ được lùi về claim thời điểm $t^*$ / backward suppression)*.
5. ❌ **CẤM** dùng forced prefix / câu LLM sinh làm bằng chứng chính cho `b > 1`, hoặc dùng oracle `b` trong inference như phương pháp triển khai được.
6. ❌ **CẤM** quét lại grid `122` config, tune `β` nhìn `EGI`, chạy `AR+SCOUT`, huấn luyện router `b̂` phức tạp, hoặc tải thêm `LLaDA-1.5`/`MMaDA`/`DiffuCoder`.
7. ❌ **CẤM** giấu kết quả âm (`Claude-63`, `Prompt-5`, `QAMPARI EGI 0.849`), giữ ghost arms `M3`/`LFstart2`, hoặc sửa tay bất kỳ con số CI/p-value nào không xuất từ raw predictions.
8. ❌ **CẤM** overclaim *"parametric knowledge collapse"*, *"first work"*, hoặc giữ `ICLR 2027 To appear` chưa xác minh.
