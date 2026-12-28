# Hướng dẫn triển khai gói thực nghiệm bổ sung trên máy 1× RTX 3090 + 1× RTX A4000

Gói này chứa toàn bộ mã nguồn, dữ liệu chẩn đoán (`shared_prefix_40.jsonl`), công cụ kiểm toán Nhóm A, runner 1-worker BF16 cho Nhóm B/C, và tài liệu khoá trước (`PREREG_HOLDOUT.md`, `RESEARCH_LOCK_V2_DRAFT.md`). **Không sửa bất kỳ file nào đã khoá SHA-256 của `PREREG_FIRST.md`.**

---

## 1. Phân bổ 2 GPU
- **`GEN_GPU=0` (RTX 3090, 24 GB):** chạy **1 worker BF16** với `lean()` (`split(2)` + `rank_chunk_size=1`) cho mọi model 7B/8B (`LLaDA-8B`, `Dream-7B`, `Qwen2.5-7B`, `LLaDA-8B-Base`, `Llama-3.1-8B` nếu có quyền).
- **`EMBED_GPU=1` (RTX A4000, 16 GB):** chạy `BAAI/bge-m3` FP32 (~2.3 GB) cho **A4 (NoveltyBench ARI)** và tính `sims.json` / `SVP` cho mọi tập mở (`inftest`, `infdev`, `newopen`).
- **Gộp `0,1` (40 GB):** chỉ dùng riêng cho giai đoạn **`C2b` (`inclusionAI/LLaDA2.0-mini`)** qua `device_map="auto"`.

---

## 2. Chuẩn bị & Giải nén trên máy 3090/A4000

Chuyển tệp `openfirst_supplement_3090.tar.gz` lên máy, sau đó:

```bash
tar xzf openfirst_supplement_3090.tar.gz
cd openfirst_supplement_3090
sha256sum -c --quiet SHA256SUMS && echo "OK"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
```

Nếu Python hiện có thiếu thư viện, cài nhanh bằng:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Nếu model đã tải sẵn ở thư mục khác, đặt biến:
```bash
export MODELS_DIR=/duong/dan/toi/thu/muc/models
```

*(Tùy chọn)* Khi coauthor gửi 2 tệp không có trên repo công khai:
```bash
export MERGED_DIR=/duong/dan/toi/merged       # chứa cells_slim.jsonl.gz & sims.json (cho A1-A3, A5 & ghép report)
export NEWOPEN_PATH=/duong/dan/toi/newopen.jsonl  # 60 prompt mở chưa từng mở (cho B2c)
```

---

## 3. Lệnh chạy theo thứ tự ưu tiên

### Bước 0: Kiểm tra kế hoạch & Smoke-test (~2–3 phút trên 3090)
```bash
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh dry-run
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh smoke
```

### Bước 1: Nhóm A — Audit & Calibration (0 GPU 3090, dùng A4000 ~1 phút)
```bash
# Nếu chưa có merged/ từ coauthor:
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh group_a

# Khi đã có merged/ từ coauthor:
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh group_a --merged "$MERGED_DIR"
```
Kết quả nằm trong `experiments/reach_dev/pool/supplement_3090/outputs/`:
- `contamination_audit.md` (A2 overlap)
- `noveltybench_bgem3_ari.md` (A4 BGE-M3 ARI)
- `group_a_merged_audit.md` (A1 `table-only`, A2 `equal-hit` seed-matched & loại `covqa_016`, A3 `hot1..4`/routing/tokens/FN errors)
- `blind_eval/llm_judge_tasks.jsonl` & `blind_eval/human_blind_pairs.csv` (A5)

*(Gọi 2 LLM judge khác họ bằng script stdlib tích hợp sẵn — tự resume, không cần cài SDK ngoài)*:
```bash
export OPENAI_API_KEY=...
export GEMINI_API_KEY=...
# (hoặc ANTHROPIC_API_KEY=... nếu dùng Claude)

python3 -m experiments.reach_dev.pool.supplement_3090.run_llm_judge \
  --tasks experiments/reach_dev/pool/supplement_3090/outputs/blind_eval/llm_judge_tasks.jsonl \
  --out experiments/reach_dev/pool/supplement_3090/outputs/blind_eval/judge_openai.jsonl \
  --provider openai --model gpt-4o --workers 4

python3 -m experiments.reach_dev.pool.supplement_3090.run_llm_judge \
  --tasks experiments/reach_dev/pool/supplement_3090/outputs/blind_eval/llm_judge_tasks.jsonl \
  --out experiments/reach_dev/pool/supplement_3090/outputs/blind_eval/judge_gemini.jsonl \
  --provider gemini --model gemini-2.5-pro --workers 4

# Chấm tổng hợp sau khi 2 LLM judge và người chấm điền xong CSV:
python3 -m experiments.reach_dev.pool.supplement_3090.blind_judge_prep score \
  --key experiments/reach_dev/pool/supplement_3090/outputs/blind_eval/blind_key.json \
  --llm-ratings \
    experiments/reach_dev/pool/supplement_3090/outputs/blind_eval/judge_openai.jsonl \
    experiments/reach_dev/pool/supplement_3090/outputs/blind_eval/judge_gemini.jsonl \
  --human-csv human_user.csv human_coauthor.csv \
  --out experiments/reach_dev/pool/supplement_3090/outputs/blind_eval
```

### Bước 2: Nhóm B (Sống còn cho paper — chạy ngầm, tự resume nếu dừng)
```bash
# Ban ngày (~5.3h): B1 (top-p=0.95) + B3 (prior16, release1)
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh B1,B3

# Qua đêm (~9.7h nếu đã có NEWOPEN_PATH; tự bỏ qua B2c nếu chưa có):
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh B2a,B2b,B2c

# Ngày 2 sáng (~1.2h): B4 (40 câu chung tiền tố / đa từ)
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh B4
```

### Bước 3: Nhóm C (Nâng tầm paper — chọn lọc theo thời gian)
```bash
# Rất nên chạy (~4h tổng): C1 (AR+OpenFirst) + C3 (heuristic sensitivity) + C2a_abl (LLaDA Base ablation)
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh C1,C3,C2a_abl

# Tự chủ 100% không cần đợi merged/ từ coauthor (B2c mặc định dùng NB-WildChat noveltybench_open_60.jsonl):
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh B2c,ref_local,ref_hot

# Tùy chọn chạy thêm (~3–4h trên 3090+A4000 gộp): C2b (LLaDA2.0-mini block-diffusion)
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh C2b

# Tùy chọn chạy qua đêm (~7.6h): C2a_seeds (3 seed còn lại LLaDA Base)
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh C2a_seeds
```

Hoặc chạy gộp 1 lệnh duy nhất cho toàn bộ **B + C1 + C3 + C2a_abl**:
```bash
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh default
```

### Theo dõi & Dừng an toàn
```bash
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh status
bash experiments/reach_dev/pool/supplement_3090/run_3090.sh stop
```
*(Chạy lại cùng lệnh sẽ tự động resume từ `outputs/cells.jsonl`, không mất bất kỳ ô nào đã hoàn tất.)*

---

## 4. Gửi kết quả về tổng hợp vào paper
Đóng gói các file báo cáo tổng hợp (**không upload dữ liệu từng câu `cells.jsonl` lên repo công khai**):
```bash
tar czf supplement_results_summary.tar.gz \
  experiments/reach_dev/pool/supplement_3090/outputs/*.md \
  experiments/reach_dev/pool/supplement_3090/outputs/*.json
```
*(Riêng `cells.jsonl` và `sims.json` gửi riêng cho coauthor để ghép vào `paper_tables_5seeds.tex`.)*
