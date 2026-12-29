# B200 Server Working Paths & Environment Reference

Tài liệu ghi lại các đường dẫn làm việc, môi trường và vị trí model/dữ liệu trên server B200 để đảm bảo toàn bộ thay đổi, cache và output chỉ nằm trong vùng cô lập được phép.

---

## 1. Quy tắc cô lập & Thông tin Node

- **Compute node đã quan sát:** `textsum-vdt12-4-0-2` (offline — không có kết nối internet trực tiếp ra ngoài).
- **Thư mục làm việc được phép (chứa code, venv, cache, logs, results):**
  - `/workspace/storage-shared/nlp/users/phuctd8/temp`
- **Lưu ý:** Không tạo/sửa file hay cài package ra ngoài `/workspace/storage-shared/nlp/users/phuctd8/temp` (ngoại trừ thư mục model riêng `/workspace/storage-shared/nlp/users/phuctd8/models`).

---

## 2. Repo, Virtualenv & Cache

| Thành phần | Đường dẫn |
| :--- | :--- |
| **Repo (`diffusion_collapse`)** | `/workspace/storage-shared/nlp/users/phuctd8/temp/Diffusion_collapse-main` |
| **File env cô lập (`env_b200.sh`)** | `/workspace/storage-shared/nlp/users/phuctd8/temp/env_b200.sh` |
| **Config eval offline B200** | `/workspace/storage-shared/nlp/users/phuctd8/temp/Diffusion_collapse-main/configs/r6_protocol_b200.yaml` |
| **Python venv (`diffu_venv`)** | `/workspace/storage-shared/nlp/users/phuctd8/temp/diffu_venv` |
| **Dữ liệu đóng băng (`data/frozen/`)** | `/workspace/storage-shared/nlp/users/phuctd8/temp/Diffusion_collapse-main/data/frozen/` |
| **Dữ liệu thô (`CoverageQA.json`)** | `/workspace/storage-shared/nlp/users/phuctd8/temp/Diffusion_collapse-main/data/raw/CoverageQA.json` |
| **Cache HF / Pip / Torch / Triton (khuyến nghị)** | `/workspace/storage-shared/nlp/users/phuctd8/temp/.cache/{huggingface,pip,torch,triton}` |
| **Thư mục tạm (`TMPDIR`)** | `/workspace/storage-shared/nlp/users/phuctd8/temp/tmp` |

Từ thư mục temp, [kích hoạt môi trường và vào repo](B200_SERVER_RUNBOOK.md) bằng lệnh sau.
```bash
. env_b200.sh
```

---

## 3. Đường dẫn Model Weights

### A. Các model đã có sẵn trên server (`/workspace/storage-shared/models/`)

| Model | Đường dẫn | Vai trò trong repo |
| :--- | :--- | :--- |
| `Qwen/Qwen2.5-7B` | `/workspace/storage-shared/models/Qwen2.5-7B` | AR Twin Base (Pair 1) |
| `Qwen/Qwen2.5-7B-Instruct` | `/workspace/storage-shared/models/Qwen2.5-7B-Instruct` | AR Twin Instruct (Pair 1) |
| `meta-llama/Meta-Llama-3.1-8B-Instruct` | `/workspace/storage-shared/models/Llama-3.1-8B-Instruct` | AR Twin Instruct (Pair 2) |

*(Ngoài ra `/workspace/storage-shared/models/` còn có `Ministral-3-*`, hiện không dùng trong protocol mặc định.)*

### B. Các model tải bổ sung (`/workspace/storage-shared/nlp/users/phuctd8/models/`)

| Model (HF ID) | Đường dẫn đích trên server | Vai trò |
| :--- | :--- | :--- |
| `Dream-org/Dream-v0-Base-7B` | `/workspace/storage-shared/nlp/users/phuctd8/models/Dream-v0-Base-7B` | dLLM Base (Pair 1) |
| `Dream-org/Dream-v0-Instruct-7B` | `/workspace/storage-shared/nlp/users/phuctd8/models/Dream-v0-Instruct-7B` | dLLM Instruct (Pair 1) |
| `GSAI-ML/LLaDA-8B-Base` | `/workspace/storage-shared/nlp/users/phuctd8/models/LLaDA-8B-Base` | dLLM Base (Pair 2) |
| `GSAI-ML/LLaDA-8B-Instruct` | `/workspace/storage-shared/nlp/users/phuctd8/models/LLaDA-8B-Instruct` | dLLM Instruct (Pair 2) |
| `BAAI/bge-m3` | `/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3` | Evaluator Embedder |
| `mistralai/Mistral-7B-v0.3` | `/workspace/storage-shared/nlp/users/phuctd8/models/Mistral-7B-v0.3` | Evaluator External PPL |
| `meta-llama/Meta-Llama-3.1-8B` | `/workspace/storage-shared/nlp/users/phuctd8/models/Llama-3.1-8B` | AR Twin Base (Pair 2, đã tải sẵn) |
| `inclusionAI/LLaDA2.0-mini` | `/workspace/storage-shared/nlp/users/phuctd8/models/LLaDA2.0-mini` | Block-Diffusion (`block_scout` B200 supplement qua `scripts/run_block_scout_b200.sh`, `.runtime/mini` dùng `transformers==4.57.6`) |
| `JetLM/SDAR-8B-Chat-b32` | `/workspace/storage-shared/nlp/users/phuctd8/models/SDAR-8B-Chat-b32` | Block-Diffusion (`block_scout` B200 supplement qua `scripts/run_block_scout_b200.sh`, `.runtime/sdar` dùng `transformers==4.52.4`) |
