# Tổng Hợp 3 Bên (`2× B200`) — Thuật Toán `v2` · Ma Trận Tập Dữ Liệu · Hệ Model dLLM

> [!IMPORTANT]
> **Minh bạch hội đồng (`3/3 exit 0`):** **Astra 6.3** (`gpt-6.3-astra`, `high`, `2m18s`, `14 KB`) · **Sol (`gpt-6.2-sol`, `high`, `2m4s`, `12 KB` — *fallback công khai*)** · **Neon** (`gemini-4-neon-xhigh`, `5m32s`, `21 KB`).  
> **Lý do fallback:** `claude-opus-5-5-medium` chạm trần **hạn ngạch tuần bên thứ ba AGY (`HTTP 429 RESOURCE_EXHAUSTED`, reset sau `~158h` ~ `2027-01-04`)**. Không âm thầm thay thế; Panelist #2 chạy công khai trên `gpt-6.2-sol` qua Codex CLI (cùng hạn ngạch độc lập đã dùng ở roadmap trước).

---

## 1. Bảng Biểu Quyết Chốt 3 Bên

| Câu hỏi thiết kế | `Astra 6.3` | `Sol (gpt-6.2)` *(fallback)* | `Neon` | **Phán quyết** |
| :--- | :--- | :--- | :--- | :---: |
| **1. Nâng cấp thuật toán `v2`?** | **`UPGRADE-PROBE`** | **`UPGRADE-PROBE`** | **`UPGRADE-PROBE`** | **3–0 `UPGRADE-PROBE`** ✅ |
| **2. Thành phần `v2` — tắt `exp(β s)` & giữ posterior gốc trước?** | Có (hard gate, **hoãn** Bayes gate) | Có (posterior gốc, **không** Bayes gate) | Optional ablation bậc 3 *(chạy `(1)+(2)` trước)* | **3–0 `(1)+(2)` làm lõi · 2–1 hoãn `(3)` Bayes gate** |
| **3. Ứng viên thắng cuộc cho `#5b`** | **`Constrained Path/Graph`** | `Countdown / Game-of-24` | **`Constrained Path/Graph`** *(4–8 bước DAG)* | **2–1 `Constrained Path/Graph`** |
| **4. Có cần thêm benchmark ngoài bảng?** | **KHÔNG** | **KHÔNG** | **KHÔNG** | **3–0 KHÔNG** ✅ |
| **5. `LLaDA2.0-mini` (Block-Diffusion)** | **`✓ (4.0)` tại `#2`** | **`✓ (4.0)` tại `#2`** | **`✓ (4.0)` tại `#2, #3`** | **3–0 `✓ (4.0)`** ✅ |
| **6. `SDAR-8B-Chat-b32` (Block-Diff `b=32`)** | **`★ (4.5)` tại `#2, #3`** | **`★ (4.5)` tại `#2`** | **`★ (4.5)` tại `#2, #3`** | **3–0 `★ (4.5)`** ✅ |
| **7. Có cần tải thêm dLLM khác (`LLaDA-1.5`, `MMaDA`, `DiffuCoder`)?** | **KHÔNG** | **KHÔNG** | **KHÔNG** | **3–0 KHÔNG** ✅ |
| **8. Ráng nộp `2027-01-04 AoE` nhờ `2× B200`?** | **DỜI CHU KỲ** | **DỜI CHU KỲ** | **DỜI CHU KỲ** | **3–0 DỜI CHU KỲ** ✅ |

---

## 2. Thiết Kế Thuật Toán `v2` (`UPGRADE-PROBE` — `3–0`)

**Định vị bắt buộc:** `v2` là ***mechanism-derived causal intervention / proof-of-concept*** suy thẳng từ 2 trụ *Branch-Point Alignment + Late-Context Backward Suppression* — **KHÔNG** bán làm SOTA universal decoder. Vẫn **chạy song song và giữ `SCOUT v1` + `List-only`** sau `#0` như *position-1 / historical ablations*.

### Đúng `2` thành phần lõi (`+ 1` ablation tùy chọn)
1. **Non-Oracle Branch-Point Estimator ($\hat{b}$):** Không đọc gold answers/verifier; tính toàn bộ chi phí pilot vào ngân sách end-to-end.
   - *Thiết kế hợp nhất:* từ pilot draws sớm (vd. `4–8` draws từ decoder gốc; `Astra`/`Sol`) **hoặc** tín hiệu phân kỳ entropy sớm tại step 1–2 (`Neon`), chọn vị trí content token đầu tiên phân nhánh thực sự (bỏ EOS/padding/template). Báo cáo rõ *activation rate* (abstention khi pilot đã collapse!), *exact/±1 localization accuracy*, và kết quả trên toàn tập (kể cả fallback).
2. **Branch-Before-Context / Anti-Backward-Suppression Schedule (`0` extra NFE):**
   - Trong lúc $\hat{b}$ chưa commit, **ưu tiên/khóa không cho các vị trí hậu cảnh $j > \hat{b}$, EOS, padding và template commit sớm**; sau khi commit $\hat{b}$, trả về lịch gốc.
   - Trên **Block-Diffusion**, luật này tự nhiên chỉ tác động **trong active block** chứa $\hat{b}$.
3. ***(Ablation bậc 3 tùy chọn — hoãn mặc định `2–1`)*:** Mặc định **`v2` TẮT hoàn toàn `exp(β s)` của `Eq. (3)`** và giữ posterior/hard-gate gốc (`Astra`/`Sol`). Nếu muốn thử lại kiểm chứng sau khi `(1)+(2)` PASS, chạy thêm nấc **bounded calibrated Bayes gating** $\tilde{p}_v \propto p_v[\epsilon+(1-\epsilon)\sigma((s_v-\tau)/T)]$ (`Neon`, fit 1 lần trên `≤50` câu dev).

### Quy tắc chống overfit & Cổng `PASS / ABORT` dạng số
- **`0` grid-search `122` config**, **`0` nhìn `EGI` hay test**; chốt 1 `config_lock.json` duy nhất trên dev trước khi chạy `#3/#4/#5b`. Báo cáo đủ matched-draw $K$, end-to-end NFE (tính cả pilot!), và latency.
- **Ablation bắt buộc của `v2`:** `b̂` vs `pos-1` (`v1`/`REFT`) vs `random` vs bỏ đổi lịch vs `oracle b` (upper bound chẩn đoán).
- **`PASS`:**
  - Localization `#3` ($b>1$): activation `≥50%`, khớp `b̂=b` `≥60%` (hoặc `±1 ≥60%` tính cả abstention là miss).
  - Mechanism rescue (`#2`): $N_{\mathrm{eff},t}$ tăng `≥10%` so với matched context-first control (paired 95% CI loại `0` trên 2 full-canvas Instruct).
  - Behavioral rescue (`#3`/`#4`): tăng distinct valid answers (vd. `≥+0.15` đến `+0.20` hoặc `+15%` so với `pos-1` control, CI loại `0`), mất Accuracy/validity `≤1.5–2.0 pp`.
- **`ABORT`:** Nếu `(1)+(2)` có CI chứa `0` trên `#3` & `#4` ở cả `LLaDA` lẫn `Dream` → **dừng hẳn nhánh thuật toán `v2`**, giữ paper dạng *pure mechanistic & diagnostic analysis* (không tuning thêm!).

---

## 3. Ma Trận Tập Dữ Liệu Cuối Cùng (`3–0` Không Thêm Benchmark)

| Dataset | Quyết định | Vai trò thực thi |
| :--- | :--- | :--- |
| **`CoverageQA (95)`** | **GIỮ + rerun sau `#0`** | Mốc lịch sử & chế độ $b=1$ (`87/88` multi-answer). Bắt buộc tách riêng **`Clean-48`** vs **`Overlap-47`**. |
| **`QAMPARI (500 + 86)`** | **GIỮ `500` (Phụ) · HẠ/BỎ `86`** | `500` simple để Appendix (stress-test *low knowledge floor*). `86` shared-opening (`14/166`, `30/166` pairs, CI chứa `0`) **không dùng cho claim chính** (chỉ 1 dòng lý do dựng `#3`). |
| **`popqa_stratified` (+ `short_answer_suite`, `short_test_30`)** | **CẮT (`3–0`)** | Không phục vụ $b>1$ hay backward suppression. |
| **`Claude-63`** | **GIỮ (Minh bạch)** | Historical external negative control (`v1` thua `EGI` `−0.41` / `−0.16`); **cấm giấu**, **cấm tune** (tùy chọn chạy lại `v2` để kiểm chứng lỗi cũ). |
| **`Infinity-Chat100`** | **GIỮ `IC-C (Hybrid)`** | `≤2` câu *Boundary Condition* Main + `1` bảng Appendix (`0h` GPU mới). |
| **`#3` Natural Shared-Prefix** | **DỰNG MỚI — P0 (`N≥80`)** | `0` ép prefix, `0` LLM-gen; kèm control $b=1$ nếu đủ dữ liệu; gán $b$ theo tokenizer từng model và loại alias trùng thực thể; pilot floor `≥40%` có `≥1` hit@16. |
| **`#4` Clean Held-Out** | **DỰNG MỚI — P0 (`N≥150`)** | `0%` overlap thực thể/relation/template với dev & `Claude-63`; cân bằng $b=1$ / $b>1$; freeze trước khi inference. |
| **`#5b` `Constrained Path/Graph` *(2–1)*** | **DỰNG MỚI — P1 (`N=100–200`)** | **Multi-Route Symbolic DAG** `8–12` đỉnh tường minh, `2–4` (hoặc `2–6`) đường ngắn nhất hợp lệ, **dài `4–8` bước (`~12–24` token)**, chia sẻ tự nhiên `1–3` bước trước ngã rẽ $b$. Verifier 10 dòng Python, `0%` nhiễu tương đương! *(Pilot `30` bài: `valid@16 ≥ 40%` & `≥20%` bài có `≥2` nghiệm phân biệt; dự phòng kiểm nhanh `Countdown/Game-of-24` chỉ nếu DAG thất bại.)* |

**Có cần thêm benchmark ngoài bảng trên không?** — **`3–0`: KHÔNG.**

---

## 4. Ma Trận `Model × Nhóm Thực Nghiệm` (Phổ Kiến Trúc 3 Tầng)

> **Lưu ý kiểm chứng ổ đĩa:** `docs/B200_SERVER_PATHS.md` ghi `LLaDA2.0-mini` và `SDAR-8B-Chat-b32` là mục *tùy chọn* dù cả hai đã chạy pilot `20` câu trong `tables/partner.tex`. Xác nhận đường dẫn trọng số trên node offline trước khi khởi chạy Batch 2/3.

`✓ (4.0)` = bắt buộc cho **Clear 4.0** · `★ (4.5)` = bổ sung cho **Strong 4.5** · `✗` = bỏ.

| Model *(Kiến trúc)* | `#0/#1` Fair Table | `#2` Timing + Back. Supp. | `#3` Natural Crossover | `#4` Held-Out | `#5b` Path/Graph |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`LLaDA-8B-Instruct`** *(Full-Canvas MDLM)* | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** |
| **`LLaDA-8B-Base`** *(Full-Canvas MDLM)* | `✗` | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | `✗` | `✗` |
| **`Dream-v0-Instruct-7B`** *(Full-Canvas MDLM)* | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** | **`✓ (4.0)`** |
| **`Dream-v0-Base-7B`** *(Full-Canvas MDLM)* | `✗` | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | `✗` | `✗` |
| **`LLaDA2.0-mini`** *(Block-Diffusion, floor `78.1→81.3%`)* | **`★ (4.5)`** | **`✓ (4.0)`** | **`✓/★`** *(Neon `✓`, Astra/Sol `★`)* | **`★ (4.5)`** | **`★ (4.5)`** |
| **`SDAR-8B-Chat-b32`** *(Block-Diff `b=32`, venv `transformers==4.52.4`)* | `✗` | **`★ (4.5)`** | **`★ (4.5)`** | `✗` | `✗` |
| **`Qwen2.5-7B-Instruct`** *(AR Twin — Dream)* | `✗` | **`✓ (4.0)`** | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | **`★ (4.5)`** *(Neon `✓`)* |
| **`Qwen2.5-7B-Base`** *(AR Twin Base)* | `✗` | **`★ (4.5)`** | `✗` | `✗` | `✗` |
| **`Llama-3.1-8B-Instruct`** *(AR Twin — LLaDA)* | `✗` | **`✓ (4.0)`** | **`✓ (4.0)`** *(2–1)* | **`★ (4.5)`** | **`★ (4.5)`** *(Neon `✓`)* |
| **`Llama-3.1-8B-Base`** *(AR Twin Base)* | `✗` | **`★ (4.5)`** | `✗` | `✗` | `✗` |

**Vì sao phổ 3 tầng này đắt giá nhất bài?**
- **Full-Canvas MDLM (`LLaDA`, `Dream`):** bidirectional toàn canvas → **global backward suppression** (từ cả `<EOS>` / đỉnh đích `G` ở xa). Cặp Base vs Instruct chứng minh đây là tính chất kiến trúc, không do SFT/RLHF.
- **Block-Diffusion (`LLaDA2.0-mini`, `SDAR-b32`):** causal giữa các block, bidirectional trong từng block → **phép thử nhân quả sắc nét**: suppression chỉ xảy ra **nội block** (cùng block với $b$) và **biến mất khi qua ranh giới block**! `LLaDA2.0-mini` còn dập tắt nghi vấn "chỉ xảy ra trên model yếu" nhờ floor cao (`78.1→81.3%`). *(Cắt `SDAR` nếu debug `transformers==4.52.4` quá `4h`!)*
- **Causal AR Twins (`Qwen2.5-7B`, `Llama-3.1-8B`):** causal trái-sang-phải → **zero backward suppression** theo định nghĩa (negative control trực tiếp cho `REFT`).

**Có cần tải thêm `LLaDA-1.5`, `MMaDA`, `DiffuCoder` không?** — **`3–0`: KHÔNG.** (`LLaDA-1.5` cùng kiến trúc LLaDA; `MMaDA` & `DiffuCoder` lệch phạm vi.)

---

## 5. Wall-Clock Trên `2× B200` & Lịch Chạy Đúng `3 Batch`

| Mốc | `1× B200` gốc | **`2× B200` wall-clock** *(+15–20% overhead)* | Local `RTX 3090` | **Ngày công kỹ thuật / dữ liệu / viết bài** *(nút thắt thật)* |
| :--- | :---: | :---: | :---: | :---: |
| **`Clear 4.0`** | `37–88h` | **`~20–55h`** (`~1–2.3` ngày GPU) | `4–16h` | **`7–16` ngày công** |
| **`Strong 4.5`** | `66.5–124h` | **`~35–78h`** (`~1.5–3.3` ngày GPU) | `8–30h` | **`11–24` ngày công** |

### Lịch chạy `3 Batch` (Tiền điều kiện: vá `#0` & unit-test `v2`/DAG trên `3090` — `0h` B200)
1. **Batch 1 — Correctness & Mechanism Pilot (`GPU 0`: `LLaDA` · `GPU 1`: `Dream` · `3090`: DAG verifier & rescoring):**
   Chạy fair rerun `#0/#1` (`CoverageQA-95` + `Claude-63`), pilot `#2` Backward Suppression + localization `b̂` trên dev. **Cổng `GO #1`:** alias `0/3,150`, latency/chunking sạch, suppression tái lập đúng hướng trên `LLaDA` & `Dream`, khóa cứng `config_lock.json` trước khi sang Batch 2.
2. **Batch 2 — Core Mechanism & Natural Crossover (`#2` + `#3`):**
   `GPU 0`: `LLaDA` (Inst/Base) → **`LLaDA2.0-mini`** (intra-block vs cross-block) → `Llama-3.1-8B-Inst`.
   `GPU 1`: `Dream` (Inst/Base) → `Qwen2.5-7B-Inst` → phần shard `#3` của `LLaDA2.0-mini` (hoặc `SDAR` nếu lên `4.5`).
   *(Song song CPU/3090: dựng sạch `#3`, `#4`, `#5b`.)* **Cổng `GO #2`:** 2 full-canvas PASS `#2` & `#3`, AR invariance `≈0`, `#5b` pilot `valid@16 ≥ 40%`. Trượt → dừng mở rộng `v2`/ô `★`!
3. **Batch 3 — Locked Generalization (`#4` + `#5b`) → Ô `★` (`4.5`):**
   `GPU 0`: `LLaDA-Inst` (`#4`, `#5b`) → `LLaDA2.0-mini` (`#4`, `#5b`, `#0/#1`/`QAMPARI-500`) / `SDAR` (`venv transformers==4.52.4`).
   `GPU 1`: `Dream-Inst` (`#4`, `#5b`) → `AR Base` & `AR #4/#5b` (`4.5`).
   **Cổng `STOP #3`:** cắt `SDAR` nếu lỗi venv `>4h`; đóng băng toàn bộ logs, cấm tuning lại từ `#4`.

### Phán quyết về hạn `2027-01-04 AoE` (`3–0` đồng thuận)
**DỜI CHU KỲ.** `2× B200` giải phóng hoàn toàn nút thắt GPU (`1–3` ngày máy), **không** rút ngắn được `7–16` ngày công để vá `#0`, dựng sạch `#3/#4/#5b` và viết lại bài trước `REFT + EGI + FFS`. Dùng tuần tới để hoàn thành **`#0` + Batch 1 + signature `#2`**, sau đó khóa thẳng **`Clear 4.0`** và nâng lên **`Strong 4.5`** khi cổng Block-Diffusion + `#3` PASS.

---

## 6. Toàn Văn 3 Phản Biện & Hồ Sơ Đầu Vào
- **Hồ sơ đầu vào:** [`dossier_algo_data_models.md`](./algo_data_models_audit/dossier_algo_data_models.md) · [`prompt_algo_data_models.md`](./algo_data_models_audit/prompt_algo_data_models.md)
- **Astra 6.3 (`14 KB`):** [`resp_1_astra.md`](./algo_data_models_audit/resp_1_astra.md)
- **Sol `gpt-6.2-sol` (`12 KB`, *fallback công khai cho Claude Opus 5.5 weekly 429*):** [`resp_2_sol_gpt62_fallback.md`](./algo_data_models_audit/resp_2_sol_gpt62_fallback.md)
- **Neon (`21 KB`):** [`resp_3_neon.md`](./algo_data_models_audit/resp_3_neon.md)
