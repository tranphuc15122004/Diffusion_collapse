# Hướng dẫn Triển khai & Chạy Phase C trên Server NVIDIA B200 (CUDA 13.0, 180GB)

Toàn bộ mã nguồn đã được nâng cấp và kiểm thử (`126/126` tests pass, `0` rò rỉ dữ liệu Test) để chạy trọn vẹn bảng thực nghiệm **Phase C** công bằng trên cả **4 mô hình**, **3 bộ dữ liệu sealed Test**, **đủ tất cả baseline (`Det`, `PL15`, `TLC`, `EGI`, `DAEDAL`, `RAC`, `U_add`)**, và **3 seeds (`42, 101, 202`)**.

---

## 1. Đóng gói & Upload code lên Server B200

Bạn chỉ cần mang theo phần code, cấu hình và dữ liệu (không cần copy các folder `results/` cũ nếu muốn gói upload thật gọn, ~vài trăm KB):

```bash
# Trên máy local (trong thư mục /home/tuantb/diffusion_collapse):
tar -czf phase_c_b200_bundle.tar.gz \
  configs data src scripts tests requirements.txt

# Copy lên server B200 (thay user@b200-server bằng địa chỉ thật):
scp phase_c_b200_bundle.tar.gz user@b200-server:~/
```

Trên server B200, giải nén vào thư mục làm việc:

```bash
mkdir -p ~/diffusion_collapse && cd ~/diffusion_collapse
tar -xzf ~/phase_c_b200_bundle.tar.gz
```

---

## 2. Những điểm đã được xử lý sẵn cho B200 (Blackwell `sm_100` / CUDA 13.0)

1. **Hai môi trường tách biệt (`.venv_b200_main` & `.venv_b200_sdar`):** Tự động cài PyTorch hỗ trợ `sm_100` (`cu130`, fallback `cu128`) hoặc dùng lại PyTorch của NGC container nếu đặt `USE_SYSTEM_TORCH=1`, tách riêng `transformers==4.57.6` (`Dream`, `LLaDA`, `LLaDA2.0-mini`) và `transformers==4.52.4` (`SDAR-8B-Chat-b32`) để **không phải cài lại thư viện giữa chừng**.
2. **Tương thích `SDAR-8B-Chat-b32` trên CUDA 13.0 không cần biên dịch `flash_attn`:**
   * File [model_loader.py](../src/model_loader.py) đã có sẵn `ensure_sdar_flash_attn_fallback()` — nếu hệ thống chưa có `flash_attn` biên dịch cho `sm_100`, code tự động cung cấp `rms_norm_fn` chính xác bằng PyTorch FP32 và ép dùng PyTorch native `SDPA` trên Blackwell.
   * Nếu server đã cài sẵn `flash_attn` build cho CUDA 13.0 (`sm_100`), hệ thống tự nhận diện và dùng kernel gốc.
3. **Hỗ trợ đầy đủ `EGI` cho Block Diffusion:** File [block_order_sampler.py](../src/block_order_sampler.py) đã bổ sung nhánh `alg="egi"` chuẩn xác (Bước 1 chọn theo Entropy cao nhất, từ Bước 2 quay về `max_prob`) để so sánh công bằng cả 5 thuật toán fixed-NFE trên `SDAR` và `LLaDA2.0-mini`.

---

## 3. Lệnh chạy thực nghiệm trên B200 (khuyến nghị chạy trong `tmux`)

```bash
cd ~/diffusion_collapse
tmux new -s phase_c

# Tuỳ chọn (nếu cần token tải HF nhanh hơn):
export HF_TOKEN=hf_...

# Nếu server đang chạy trong NVIDIA NGC PyTorch container có sẵn CUDA 13.0 PyTorch:
# export USE_SYSTEM_TORCH=1
```

### A. Chạy bản Đầy đủ (`--tier full`: 3 seeds `42, 101, 202` = **204 runs**) — Khuyến nghị
Với **180GB VRAM** trên B200, chạy **`WORKERS=2`** (ngốn tối đa ~`55–66 GB` VRAM khi chạy 2 tiến trình song song, cực kỳ dư dả) hoặc **`WORKERS=3`**:

```bash
WORKERS=2 bash scripts/run_b200_phase_c.sh
```

Script này tự động thực hiện 4 bước liên tiếp:
1. Cài đặt & smoke-test 2 virtualenv trên GPU B200 ([setup_b200_env.sh](scripts/setup_b200_env.sh)).
2. Kiểm tra preflight toàn bộ đường dẫn & tập dữ liệu ([run_phase_c_b200.py](scripts/run_phase_c_b200.py)).
3. Chạy toàn bộ **204 runs** (`Dream`, `LLaDA`, `LLaDA2.0-mini`, `SDAR` × `InfChat test_unseen 50q`, `CovQA test_unseen 95q`, `Short32 short_test 30q` × `Det, PL15, TLC, EGI, RAC` + `DAEDAL` + `U_add`), ghi log tại `results/phase_c_test/run_b200.log`.
4. Tự động chấm điểm bằng `BAAI/bge-m3` trên GPU, chạy Permutation Tests + Bootstrap CIs + Holm-Bonferroni + Rarefaction + Kiểm tra Pareto, rồi xuất ra:
   * `results/phase_c_test/phase_c_summary.json`
   * `results/phase_c_test/PHASE_C_CONFIRMATORY_REPORT.md`

### B. Các chế độ tùy chọn khác
* **Chạy nhanh 2 fresh seeds (`101, 202` = `136` runs):**
  ```bash
  TIER=core WORKERS=2 bash scripts/run_b200_phase_c.sh
  ```
* **Chạy bù các ô còn thiếu trên tập `val_unseen` cũ** *(để bảng Validation cũng đủ 100% đối thủ trên cả 4 model)*:
  ```bash
  SPLIT_MODE=val_gaps WORKERS=2 bash scripts/run_b200_phase_c.sh
  ```
* **Chạy từng model riêng lẻ (ví dụ chỉ chạy `sdar` và `llada2` trước):**
  ```bash
  WORKERS=2 bash scripts/run_b200_phase_c.sh --models llada2,sdar
  ```

---

## 4. Theo dõi tiến độ & Resume khi gián đoạn

* **Xem nhanh số run đã xong / còn lại:**
  ```bash
  python3 scripts/run_phase_c_b200.py --tier full --dry-run | grep -c "DONE"
  tail -f results/phase_c_test/run_b200.log
  ```
* **Nếu bị ngắt giữa chừng:** Chỉ cần chạy lại đúng lệnh `WORKERS=2 bash scripts/run_b200_phase_c.sh`. Hệ thống tự bỏ qua các run đã đủ `run_meta.json` + số dòng `predictions.jsonl`, và tự resume từ câu hỏi đang dở với run chưa xong.

---

## 5. Mang kết quả về máy để ghép Paper & Vẽ Hình cuối

Sau khi chạy xong trên B200, nén thư mục kết quả mang về máy local (`/home/tuantb/diffusion_collapse/results/`):

```bash
# Trên B200 (chỉ lấy metadata + predictions + báo cáo để cực nhẹ; bỏ qua trajectories/*.npz nếu dung lượng lớn):
tar --exclude='*/trajectories' -czf phase_c_results_compact.tar.gz results/phase_c_test
```

*(Lưu ý: nếu muốn giữ `Pos0 EOS` đếm theo token ở Bước 0 cho Dream/LLaDA, hãy giữ cả `results/phase_c_test` hoặc chỉ giữ `*.npz` của `infchat`.)*
