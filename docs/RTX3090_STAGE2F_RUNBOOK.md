# RTX 3090 (24 GB, `bf16`) Runbook — Thực nghiệm Kiểm chứng Stage II-F (`RCD`)

> **Mục tiêu:** Chạy độc lập sóng thực nghiệm **Stage II-F Wave 1 — Mức Đủ (`F1a`: `20` tasks trên `pilot 30q`, `K=8`, `seed=101`)** cho thuật toán **Role-Constrained Decoding (`RCD`)** trên máy **NVIDIA RTX 3090 (24 GB VRAM, Ampere `sm_86`)** với độ chính xác **`bf16` chuẩn** và **0 rò rỉ dữ liệu test** (`0/145 test_unseen`, `0/30 short_test_30`).
>
> **Tài liệu đặc tả nền:** [RCD_METHOD_SPEC.md](v3.4.3_sw_vcd_acl2027/RCD_METHOD_SPEC.md) · **So sánh với review gần nhất:** [RCD_SCIENTIFIC_REVIEW_2026-12-16.md](RCD_SCIENTIFIC_REVIEW_2026-12-16.md) · **Incumbent đang freeze:** [STAGE2_FREEZE_AND_PREREG_AMENDMENT.md](../results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md)

---

## 1. Tính tương thích phần cứng & Bảo toàn tính đúng đắn khoa học

### 1.1. Bảng phân loại GPU cho đợt chạy này

| GPU | VRAM | Khả năng chạy `bf16` (7B–8B) | Khuyến nghị |
| :--- | :---: | :---: | :--- |
| **RTX 3090** (`sm_86`) | **24 GB** | **Đạt (chính xác khoa học)** | Dùng làm máy chạy rollout chính (`--precision bf16 --batch-size-qa 4 --batch-size-open 2`). |
| **RTX A4000** (`sm_86`) | **16 GB** | **Không phù hợp** | Trọng số `LLaDA-8B` / `Dream-7B` ở `bf16` đã chiếm ~14–16 GB; chạy rollout sẽ OOM, còn ép sang `nf4` sẽ làm lệch chuẩn `bf16` (và bị `run_stage2f_b200.py` khóa). Chỉ dùng A4000 nếu muốn tách riêng bước chấm `BAAI/bge-m3` (`analyze_stage2f.py`). |

### 1.2. Ba quy tắc bắt buộc để giữ nguyên kết quả hợp lệ

1. **Giữ nguyên `--precision bf16`:** Toàn bộ runner [run_stage2f_b200.py](../scripts/run_stage2f_b200.py) cố định `--precision bf16` (đồng chuẩn với [r6_protocol.yaml](../configs/r6_protocol.yaml#L25-L36) profile `rtx3090_bf16`).
2. **Hạ batch size về `4` (QA) và `2` (Open-ended):** Ở `batch=8`, smoke test thực tế trên Colab A100 đã dùng **`19.63 GB`** (`Dream-7B`, `CovQA L=64`) và **`18.15 GB`** (`LLaDA-8B`, `CovQA L=64`). Trên `InfChat L=128`, `batch=8` có nguy cơ tràn 24 GB VRAM của RTX 3090, nên phải chạy **`--batch-size-qa 4 --batch-size-open 2`**.
3. **Đồng nhất `batch_size` cho cả 5 arms (`b0_det`, `b2_m3_rac318`, `a2_cp15_risk18`, `rcd02`, `rcd05`):** Hàm [`compute_item_seed`](../scripts/run_benchmark.py#L367-L376) tại [run_benchmark.py](../scripts/run_benchmark.py#L915-L918) sinh seed theo `(base_seed, item_id, chunk_idx)`. Với `K=8`, `bsz=4` chạy 2 chunks (`chunk_idx = 0, 1`) còn `bsz=2` chạy 4 chunks (`chunk_idx = 0..3`). Cả hai đều cho `K=8` mẫu `i.i.d.` hoàn toàn hợp lệ, nhưng **không được trộn run `bsz=4/2` với run `bsz=8` của máy khác** trong cùng một bảng so sánh ghép cặp (`pilot 30q`).

---

## 2. Phạm vi đợt chạy `F1a` (`20 tasks`, `pilot 30q`, `K=8`, `seed=101`)

Chạy trực tiếp qua [run_stage2f_b200.py](../scripts/run_stage2f_b200.py) (bỏ qua `F0` replay nặng kiểu `bsz=1`, chạy thẳng 20 rollout `F1a`):

- **2 mô hình (`bf16`, cố định):**
  - `llada`: `GSAI-ML/LLaDA-8B-Instruct` (`rev: 08b83a6feb34df1a6011b80c3c00c7563e963b07`, `transformers==4.57.6`)
  - `dream`: `Dream-org/Dream-v0-Instruct-7B` (`rev: 05334cb9faaf763692dcf9d8737c642be2b2a6ae`, `transformers==4.57.6`)
- **2 bộ dữ liệu (`pilot = dev_touched`, `30q` mỗi bộ, lọc allowlist từ [split_manifest.json](../configs/split_manifest.json)):**
  - `coverageqa`: `30q`, `L=64`, `steps=32`, `K=8`, `batch_size_qa=4`
  - `infinity_chat100`: `30q`, `L=128`, `steps=64`, `K=8`, `batch_size_open=2`
- **5 arms đánh giá trên cùng cặp prompt & RNG:**
  1. `b0_det`: `Strict TPP` tất định (`--alg-temp 0.0`)
  2. `b2_m3_rac318`: Incumbent đang freeze `M3 RAC(3,18)` (`pl15, alpha=3.0, gamma=18.0`)
  3. `a2_cp15_risk18`: Ablation `CP(tau=0.15) + Risk(lam=18.0)` không sàn (`eta=0.0`) — tách riêng đóng góp của sàn cơ hội $\eta A_*^2$
  4. `rcd02`: `RCD (tau=0.15, lam=18.0, eta=0.02, squared)`
  5. `rcd05`: `RCD (tau=0.15, lam=18.0, eta=0.05, squared)`

> **Lưu ý về phân tích hậu kiểm:** Khi chạy `F1a` trên `pilot 30q`, dữ liệu và metric (`CoverageQA Recall@8 / Distinct Groups / Accuracy` và `InfChat SVP / Clean / P(both) / distinct_k_valid`) được chấm bởi [run_benchmark.py](../scripts/run_benchmark.py) và [analyze_stage2f.py](../scripts/analyze_stage2f.py), **không** dùng luồng `F2` nên không bị ảnh hưởng bởi lỗi đọc trường đáp án `F2` đã nêu tại [RCD_SCIENTIFIC_REVIEW_2026-12-16.md](RCD_SCIENTIFIC_REVIEW_2026-12-16.md#L13).

---

## 3. Đóng gói & Chuyển code + dữ liệu sang máy RTX 3090

Thư mục `data/` nằm trong `.gitignore`, nên khi chuyển máy **bắt buộc đóng gói hoặc copy kèm `data/frozen/` và `data/short_answer_suite.jsonl`** (không cần copy `data.zip` hoặc `results/` cũ).

### Trên máy hiện tại (`/home/tuantb/diffusion_collapse`):

```bash
cd /home/tuantb/diffusion_collapse
tar -czf /tmp/stage2f_rtx3090_bundle.tar.gz \
  configs data/frozen data/short_answer_suite.jsonl \
  src scripts tests docs requirements.txt

# Copy sang máy RTX 3090 (thay user@rtx3090-host bằng địa chỉ máy thật):
scp /tmp/stage2f_rtx3090_bundle.tar.gz user@rtx3090-host:~/
```

### Trên máy RTX 3090:

```bash
mkdir -p ~/diffusion_collapse && cd ~/diffusion_collapse
tar -xzf ~/stage2f_rtx3090_bundle.tar.gz
```

*(Nếu dùng `git clone` trên máy 3090, vẫn phải `scp` bổ sung `data/frozen/` và `data/short_answer_suite.jsonl` vào đúng `~/diffusion_collapse/data/`.)*

---

## 4. Cài đặt môi trường & Kiểm tra trước khi chạy (R0–R1)

Yêu cầu: CUDA driver tương thích PyTorch `cu124`, dung lượng đĩa trống tối thiểu **`>= 25 GB`** (nếu chạy tuần tự từng model và xóa cache giữa chừng) hoặc **`>= 45 GB`** (nếu giữ cả `LLaDA-8B` + `Dream-7B` + `BAAI/bge-m3` cùng lúc).

```bash
cd ~/diffusion_collapse

# 1. Tạo virtualenv chuẩn Python 3.12 (khuyên dùng uv cho nhanh)
pip install -q uv
uv venv .venv_3090 --python 3.12
source .venv_3090/bin/activate

# 2. Cài PyTorch cu124 + toàn bộ thư viện khóa phiên bản
uv pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0 numpy==2.3.4
uv pip install -r requirements.txt

# 3. Kiểm tra GPU hỗ trợ bf16
python3 -c "
import torch, transformers
x = torch.randn((8, 8), device='cuda', dtype=torch.bfloat16)
print('GPU:', torch.cuda.get_device_name(0),
      '| VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
      '| bf16 ok:', float((x @ x.T).sum().item()) is not None,
      '| torch:', torch.__version__,
      '| transformers:', transformers.__version__)
"

# 4. Kiểm chứng toán học RCD + unit tests trước khi chạy GPU
python3 docs/v3.4.3_sw_vcd_acl2027/check_rcd_audit.py
pytest -q tests/test_rcd_sampler.py
```

Kỳ vọng: `check_rcd_audit.py` không có vi phạm và `tests/test_rcd_sampler.py` báo `8 passed`.

---

## 5. Thực thi Stage II-F Wave 1 (`F1a`, `20 tasks`) trên RTX 3090

Luôn chạy trong `tmux` để không bị đứt SSH. Đặt biến môi trường giúp tránh nghẽn tokenizer và phân mảnh VRAM:

```bash
cd ~/diffusion_collapse
source .venv_3090/bin/activate

export HF_TOKEN="<your_hf_token_nếu_cần>"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
```

### Bước 5.1 — Preflight & Dry-run (bắt buộc chạy kiểm tra đường dẫn và danh sách `20/20` tasks)

```bash
python3 scripts/run_stage2f_b200.py \
  --stage f1a \
  --preflight \
  --models-dir /nonexistent

python3 scripts/run_stage2f_b200.py \
  --stage f1a \
  --models llada,dream \
  --batch-size-qa 4 \
  --batch-size-open 2 \
  --models-dir /nonexistent \
  --dry-run
```

> **Giải thích `--models-dir /nonexistent`:** Mặc định `--models-dir` trỏ về `/workspace/storage-shared/nlp/users/phuctd8/models` (đường dẫn trên server B200). Truyền `/nonexistent` (hoặc thư mục chứa checkpoint local nếu bạn đã tải sẵn `LLaDA-8B-Instruct` và `Dream-v0-Instruct-7B`) giúp code tự tải/đọc trực tiếp từ HuggingFace Hub theo đúng `revision` đã khóa trong `MODELS`.

### Bước 5.2 — Chạy trong `tmux`

**Cách A — Chạy liền một mạch cả `llada` và `dream` (nếu ổ cứng trống `>= 45 GB`):**

```bash
tmux new -s rcd_3090
cd ~/diffusion_collapse && source .venv_3090/bin/activate
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

python3 -u scripts/run_stage2f_b200.py \
  --stage f1a \
  --models llada,dream \
  --batch-size-qa 4 \
  --batch-size-open 2 \
  --workers 1 \
  --models-dir /nonexistent \
  2>&1 | tee results_f1a_3090.log
```

**Cách B — Chạy từng model và xóa cache HF giữa chừng (nếu ổ cứng trống `< 40 GB`):**

```bash
# 1. Chạy 10 tasks của LLaDA trước
python3 -u scripts/run_stage2f_b200.py \
  --stage f1a --models llada \
  --batch-size-qa 4 --batch-size-open 2 \
  --workers 1 --models-dir /nonexistent \
  2>&1 | tee results_f1a_llada.log

# 2. (Tuỳ chọn) Xóa cache HuggingFace của LLaDA để lấy lại ~16 GB trống trước khi tải Dream
rm -rf ~/.cache/huggingface/hub/models--GSAI-ML--LLaDA-8B-Instruct

# 3. Chạy tiếp 10 tasks của Dream
python3 -u scripts/run_stage2f_b200.py \
  --stage f1a --models dream \
  --batch-size-qa 4 --batch-size-open 2 \
  --workers 1 --models-dir /nonexistent \
  2>&1 | tee results_f1a_dream.log
```

**Resume an toàn khi gián đoạn:** Nếu giữa chừng bị ngắt, chỉ cần chạy lại đúng lệnh trên — `execute_tasks` tự động kiểm tra đủ số prompt (`30/30`), đúng `seed`, `steps`, `rcd_config`, `rac_config`, `stage2_telemetry.json`, và **`[SKIP]`** các task đã hoàn tất.

*(Mẹo theo dõi ở cửa sổ SSH thứ 2: `watch -n 5 nvidia-smi` để kiểm tra đỉnh VRAM; nếu `Dream InfChat L=128` chạm sát 24 GB ở `--batch-size-open 2`, hãy đổi riêng cờ này thành `--batch-size-open 1` và chạy lại **toàn bộ** `infchat` ở `--batch-size-open 1` để giữ đồng nhất `chunk_idx` giữa cả 5 arms.)*

---

## 6. Phân tích kết quả & Kiểm tra Zero-Leakage

Ngay sau khi hoàn tất đủ 20 tasks (thư mục `results/stage2_phase2f/f1/` có 20 sub-dir):

```bash
python3 -u scripts/analyze_stage2f.py \
  --results-root results/stage2_phase2f \
  --f1-seeds 101
```

Lệnh này sẽ:
1. Quét toàn bộ `run_meta.json` và `predictions.jsonl` để xác nhận **`clean_zero_leakage = True`** (`0/145 test_unseen`, `0/30 short_test_30`).
2. Nạp `BAAI/bge-m3` để tính `SymValidPair`, `Clean Rate`, `P(both valid)`, `CondDissim`, `distinct_k_valid`, `Rep4`, `pos0_eos` cho `InfChat`, và `Recall@8`, `Distinct Groups`, `Per-Draw Accuracy` cho `CovQA` kèm toàn bộ contrast ghép cặp giữa `rcd02`/`rcd05` với `b0_det`, `b2_m3_rac318`, `a2_cp15_risk18`.
3. Xuất báo cáo tại:
   - `results/stage2_phase2f/stage2f_summary.json`
   - `results/stage2_phase2f/STAGE2F_REPORT.md`

---

## 7. Tiêu chí đọc kết quả `F1a` & Bước tiếp theo

| Kịch bản kết quả trên `pilot 30q` (`F1a`) | Hành động tiếp theo |
| :--- | :--- |
| **`rcd02` hoặc `rcd05` vượt rõ `b2_m3_rac318` và `b0_det`** (tăng `InfChat SVP` & `distinct_k_valid` hoặc mở khóa nhóm đáp án `CovQA` mà giữ `Acc >= Det - 0.03`, `Rep4 < 2%`) | 1. Chọn 1 ứng viên thắng (`rcd_win`: `0.02` hoặc `0.05`).<br>2. Kiểm tra scorer F2 dùng `answers` và chạy theo [giao thức F2/F3 có đối chứng](v3.4.3_sw_vcd_acl2027/03_EXPERIMENTAL_PROTOCOL.md), gồm `F0` (hiệu chuẩn `Q_ctrl`) + `F2` + **`F3_primary` (`val_unseen 20q`, seeds `404, 505`, kèm `Short24`, `TLC`, `EGI`)** + `F3_block` (`SDAR`, `LLaDA2.0-mini`) + `F3_low_nfe`. |
| **`rcd` ngang `a2_cp15_risk18` hoặc chỉ tăng yield/`Clean` nhẹ, không tăng diversity/groups** | Không mở rộng tốn compute vào `F3`; tổng hợp bằng chứng đúng phạm vi (kiểm tra `binding_rate` & `opp_deficit`), giữ **`M3 RAC(3,18)`** làm incumbent. |
| **Thuần `F1a` có tín hiệu tốt nhưng cần mang về máy chính phân tích sâu hơn** | Nén `tar -czf rtx3090_f1a_results.tar.gz results/stage2_phase2f` rồi `scp` về máy chính. |
