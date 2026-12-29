# B200 Server Runbook — Hướng dẫn sử dụng & Lưu ý vận hành

Tài liệu tổng hợp quy trình vận hành, các lưu ý về phần cứng/mạng/môi trường và cách chạy thực nghiệm scale-up cho repo `diffusion_collapse` trên server B200. Xem thêm bảng đường dẫn chi tiết tại [B200_SERVER_PATHS.md](B200_SERVER_PATHS.md).

---

## 1. Nguyên tắc cô lập môi trường (Bắt buộc)

Server dùng chung với nhiều người khác, vì vậy **toàn bộ code, virtualenv, cache, logs và kết quả chỉ được nằm trong**:
- `/workspace/storage-shared/nlp/users/phuctd8/temp` (và thư mục model riêng `/workspace/storage-shared/nlp/users/phuctd8/models`).

Đặt [env_b200.sh](../env_b200.sh) trực tiếp trong thư mục `temp` trên server. Sao lưu bản cũ nếu có cấu hình riêng. Trong Bash, từ thư mục `temp` chỉ cần chạy

```bash
. env_b200.sh
```

Script kích hoạt venv và tự chuyển vào repo khi kiểm tra thành công. Để kiểm tra thêm GPU, dùng `. env_b200.sh --check`. Nếu Bash ở chế độ POSIX, dùng `. ./env_b200.sh`. Script ưu tiên `B200_REPO_DIR`, sau đó `temp/Diffusion_collapse-main`, rồi repo duy nhất dưới temp có runner Stage II-F. Bản sao độc lập cần được đồng bộ lại khi script thay đổi.

- Mặc định dùng `$B200_WORK_DIR/diffu_venv`, với thư mục làm việc là đường dẫn `temp` ở trên. Đặt `export B200_VENV=/đường/dẫn/venv` trước khi source để chọn venv khác. Khi đổi venv, truyền thêm `--main-python "$VIRTUAL_ENV/bin/python"` cho runner Stage II-F vì runner ưu tiên đường dẫn mặc định.
- Chỉ sửa symlink `bin/python` bị gãy khi tìm được Python cùng major.minor với pyvenv.cfg. Thay đổi này áp dụng cho venv trên ổ dùng chung. Không thay Python hệ thống hoặc tự cài package.
- Lệnh thông thường bỏ `--check` để kiểm tra nhanh prefix, phiên bản Transformers và metadata Torch. Thêm `--check` để nhập các thư viện và nhân ma trận BF16 trên GPU. Khi lỗi, dừng chuỗi lệnh bằng `&&`. Thiếu venv hoặc dependencies cần xử lý riêng.
- Script đặt cache và TMPDIR dưới thư mục làm việc, bỏ PYTHONPATH sau kích hoạt và mặc định offline nếu chưa có biến offline. Giữ nguyên CUDA_VISIBLE_DEVICES của scheduler. Kiểm tra cấu hình proxy riêng nếu cần tải model.

---

## 2. Lưu ý về Môi trường Python (`diffu_venv`) & B200 (`sm_100`)

1. **Không dùng môi trường Python mặc định của server:**
   - Server đang cài `transformers==5.5.3` và `huggingface_hub==1.24.0` (cho vLLM/TRL), không tương thích với custom `trust_remote_code=True` của Dream / LLaDA (`transformers==4.57.6`).
2. **Luôn dùng `diffu_venv`:**
   - Vị trí: `/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv`
   - PyTorch trên B200 cần build CUDA hỗ trợ `sm_100` (hiện đang chạy `torch 2.15.0` / `cu130`).
   - *(Lưu ý riêng)* Nếu sau này chạy `JetLM/SDAR-8B-Chat-b32`, model này yêu cầu `transformers==4.52.4` (nên tách venv phụ nếu chạy SDAR).

---

## 3. Lưu ý về Mạng, Proxy & Chế độ Offline

- Compute node (`textsum-vdt12-4-0-2`) **không có internet trực tiếp**, mọi kết nối ra ngoài phải đi qua proxy nội bộ:
  - `http://10.30.154.118:80`
- **Khi chạy Infer / Eval thường ngày:** bật chế độ offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` trong `env_b200.sh`) và dùng đường dẫn model local (`/workspace/storage-shared/nlp/users/phuctd8/models/...` và `/workspace/storage-shared/models/...`) để tránh timeout.
- **Khi cần tải thêm file / model từ HuggingFace:** dùng `curl --proxy "http://10.30.154.118:80" --noproxy ''` (nên bọc vòng lặp retry + `--continue-at -` vì proxy thỉnh thoảng trả HTTP 500 tạm thời với file shard nhiều GB) hoặc tạm thời set:
  ```bash
  HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 \
  https_proxy="http://10.30.154.118:80" http_proxy="http://10.30.154.118:80" \
  <lệnh_của_bạn>
  ```

---

## 4. Lưu ý về Dữ liệu (`data/frozen/`) & Config Eval

1. Thư mục `data/` nằm trong `.gitignore`, nên khi mới `git clone` sẽ chưa có `data/frozen/*.jsonl`. Cần copy `data/` từ máy local sang hoặc chạy `python3 scripts/prepare_datasets.py` (qua proxy nếu cần tải PopQA/InfinityChat).
2. Khi chạy `scripts/evaluate_run.py` ở chế độ offline, dùng file config `configs/r6_protocol_b200.yaml` (đã thay `embedder` thành `/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3` và `external_ppl` thành `/workspace/storage-shared/nlp/users/phuctd8/models/Mistral-7B-v0.3`).

---

## 5. Lưu ý khi chạy `pytest` trên B200

- Luôn bỏ qua test Modal cloud:
  ```bash
  pytest -q --ignore=tests/test_modal_phase_a_bf16.py
  ```
- Kết quả đã xác nhận trên B200 (`117 passed, 2 failed`):
  - `test_dream_llada_block_integration_and_stage1_hash_compat`: fail do thiếu `results/stage1_premethod/.../run_meta.json` (bị `.gitignore` bỏ qua khi clone mới).
  - `test_causal_forks_chunked_continuation_cpu_mock`: fail do khác chuỗi RNG CPU mock giữa `torch==2.6.0` và `torch==2.15.0`.
  - Cả 2 đều không ảnh hưởng đến pipeline infer và evaluation thực tế.

---

## 6. Lưu ý tối ưu khi Scale-up trên B200

- **Precision:** Luôn dùng `--precision bf16` (B200 192 GB HBM3e chạy native `bfloat16` rất nhanh, không dùng `nf4`).
- **Batch size:** Profile mặc định trong `r6_protocol.yaml` (`batch_size_qa: 4`, `batch_size_open: 2`) tối ưu cho RTX 3090 24 GB. Trên B200, nâng lên `--batch-size-qa 16..32` và `--batch-size-open 8..16` (theo dõi bằng `nvidia-smi`).
- **Chạy nền & đa GPU:** Luôn chạy các job dài trong `tmux`, chỉ định GPU trống qua `CUDA_VISIBLE_DEVICES=<id>` và tách `--out-dir` riêng cho từng job.
- **Nếu dùng các script `scripts/run_phase*_colab.py`:** Nhớ truyền `--root "$REPO_DIR"` (vì mặc định đang trỏ `/content/diffusion_collapse`) và lưu ý các script đó có hàm `clear_hf_model_cache()`.

---

## 7. Đánh giá (Evaluation) & Trạng thái xác nhận Handover

- Lệnh đánh giá chuẩn offline trên B200:
  ```bash
  python3 -u scripts/evaluate_run.py \
    --protocol configs/r6_protocol_b200.yaml \
    --run-dirs results/<ten_thu_muc>/*/ \
    --compute-ppl \
    --ppl-model "$MODELS_LOCAL/Mistral-7B-v0.3" \
    --precision bf16 \
    --out-json results/<ten_thu_muc>/eval.json \
    --plot-dir results/<ten_thu_muc>/plots
  ```
- **Trạng thái đã xác nhận (2026-12-15):**
  - Đã vá lỗi `log_sel_entropy` khi gọi `generate_dream_semi_ar_batch` trong `scripts/run_benchmark.py`.
  - Đã pass **15/15** smoke infer (`Qwen2.5`, `Llama-3.1`, `Dream-v0`, `LLaDA-8B` qua `ar`, `entropy`, `maskgit_plus`, `semi_ar_b32`, `daedal`, `tlc`, `egi`, `strict_tpp`, `rac`, `peak_vram ~14.25–15.74 GB` trên B200 đang chia sẻ với `VLLM::EngineCore`).
  - Đã pass `scripts/evaluate_run.py` (`bge-m3` + `Mistral-7B-v0.3` PPL `bf16`).

---

## 8. Chạy gói bổ sung Block-Diffusion (`block_scout`)

Gói đóng băng `experiments/reach_dev/pool/block_scout/scout_block_b200.tar.gz` (1.170 ô mới: `SDAR-8B-Chat-b32` trên CoverageQA + Infinity-Chat và `LLaDA2.0-mini` trên Infinity-Chat) được triển khai qua wrapper [run_block_scout_b200.sh](../scripts/run_block_scout_b200.sh). Không sửa trực tiếp các file bên trong `experiments/reach_dev/pool/block_scout/`.

1. **Preflight trước khi chạy GPU** (kiểm checksum `SHA256SUMS`, kế hoạch 1.170 ô, 3 model local `SDAR-8B-Chat-b32` / `LLaDA2.0-mini` / `bge-m3`, `0` file `*.incomplete`, SHA-256 mã remote, CUDA BF16 và CPU selftest):
   ```bash
   bash scripts/run_block_scout_b200.sh preflight
   ```
2. **Chạy toàn bộ trong `tmux`** (hoặc chạy từng chặng `sdar`, `mini`, `report`, `pack`):
   ```bash
   tmux new -s block_scout
   GPU=0 bash scripts/run_block_scout_b200.sh all
   ```
   - Có thể đặt `WORKERS=1` nếu VRAM trống hạn chế hoặc gặp OOM.
   - Gọi lại cùng lệnh để tiếp tục (resume) vì từng ô được lưu nguyên tử trong `ket_qua_block/rows/`.
3. **Cách ly runtime & proxy:**
   - `run_all.sh` tự cài `transformers==4.52.4` vào `scout_block_b200/.runtime/sdar` và `transformers==4.57.6` vào `scout_block_b200/.runtime/mini`, giữ nguyên `diffu_venv` và PyTorch hệ thống.
   - Wrapper dùng `B200_PROXY=http://10.30.154.118:80` cho bước `pip install --target` lần đầu, đồng thời giữ `NO_DOWNLOAD=1` (và worker offline) cho model Hugging Face.
   - Đặt `B200_PROXY=""` nếu không cần proxy.
4. **Kết quả đầu ra:**
   - `/workspace/storage-shared/nlp/users/phuctd8/temp/scout_block_b200/ket_qua_block/ket_qua_block.tar.gz`
