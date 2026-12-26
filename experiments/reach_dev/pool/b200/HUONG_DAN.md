# Chạy trên B200: một lệnh

> Gói này đã chạy xong ngày 26/12/2026, kết quả ở [BANG_CUOI_2026-12-26.md](../BANG_CUOI_2026-12-26.md). Hướng dẫn dưới đây giữ lại để dựng lại khi cần.

Đặt `openfirst_b200.tar.gz` lên máy B200, vào thư mục chứa nó rồi gõ:

```bash
tar xzf openfirst_b200.tar.gz && bash openfirst_b200/run_all.sh
```

Lệnh tự chạy ngầm rồi hiện log. Tắt cửa sổ hay Ctrl+C không làm dừng việc chạy. Gõ lại đúng lệnh `bash openfirst_b200/run_all.sh` lúc nào cũng được: đang chạy thì nó chỉ hiện log, đã dừng thì nó chạy tiếp từ chỗ cũ, không mất ô nào.

| Việc | Lệnh |
|---|---|
| Xem log | `bash openfirst_b200/run_all.sh` |
| Dừng hẳn | `bash openfirst_b200/run_all.sh stop` |
| Dùng nhiều card | `GPUS=0,1 bash openfirst_b200/run_all.sh` |
| Model nằm ở chỗ khác | `MODELS_DIR=/thư/mục/chứa/model bash openfirst_b200/run_all.sh` |

## Cần gì
- Một card còn trống từ 30 GB trở lên. Card càng trống thì chạy càng nhiều tiến trình cùng lúc (tối đa 8, mỗi tiến trình 23 GB). Mặc định dùng card trống nhất, hoặc card trong `CUDA_VISIBLE_DEVICES`.
- Python 3.10 trở lên. Có sẵn torch chạy được card và transformers 4.51–4.57 thì dùng luôn; không thì lệnh tự tạo `.venv` trong thư mục của nó.
- Model: tự tìm trong thư mục của nhóm trên B200 và trong cache Hugging Face; thiếu cái nào tự tải cái đó vào `openfirst_b200/models`. Tải hết từ đầu là khoảng 110 GB (LLaDA Instruct và Base, Dream Instruct và **Dream Base**, Qwen2.5-7B Instruct và Base, BGE-M3). Hai bản Llama-3.1 cần tài khoản đã được cấp quyền; không có thì bỏ qua (log ghi "bỏ qua vì không có mô hình", không phải lỗi), phần còn lại vẫn chạy.

## Nó chạy gì, theo thứ tự
Đầu tiên là tự kiểm: mỗi bản một câu dev, và so phương pháp chính với số của máy A30. Sau đó:

| Mức | Nội dung | Mô hình |
|---|---|---|
| 1 | Bảng chính: OpenFirst, LFstart2 và 9 baseline, seed 606; các ô baseline còn thiếu ở seed 404, 505 | LLaDA, Dream (Instruct) |
| 2 | Bảng chính, seed 404, 505 | **Dream Base** |
| 3 | Bảng chính, seed 707, 808 | LLaDA, Dream (Instruct) |
| 4 | Bỏ từng phần; ép bước ghi token đầu; làm phẳng ô 1, 2, 3, 4 | cả ba |
| 5 | Mô hình sinh từ trái sang phải | Qwen, Llama (nếu có) |
| 6 | Bảng chính, thêm seed 606, 707, 808 | **Dream Base** |
| 7 | 24 câu ngắn; baseline với gấp đôi số bước | LLaDA, Dream |
| 8 | Đường đánh đổi khi đổi nhiệt độ | LLaDA, Dream |
| 9 | Bảng chính, hai seed; câu dev | LLaDA Base |
| 10 | Đo thời gian, chạy một mình trên card | LLaDA, Dream |

Mọi thứ chỉ chạy trên hai tập test của bài (95 câu CoverageQA, 50 prompt InfChat), trừ tự kiểm, 24 câu ngắn, câu dev của bản Base và phần đo thời gian. Bảng được cập nhật sau mỗi mức, nên dừng giữa chừng vẫn dùng được các mức đã xong.

## Bao lâu
Chưa đo được trên B200. Tính từ tốc độ của A30 (khoảng 100 giờ cho một card A30) thì một B200 trống cần cỡ nửa ngày; ba mức đầu cỡ 4–6 giờ. Log tự in số giờ còn lại sau vài phút.

## Gửi lại gì
Một tệp: `openfirst_b200/ket_qua/ket_qua_b200.tar.gz` (vài chục MB). Muốn xem ngay thì mở `openfirst_b200/ket_qua/BANG_B200.md`. Nếu dừng vì lỗi thì gửi thêm `openfirst_b200/b200.log` và `openfirst_b200/ket_qua/workers.log`.

Đừng đưa thư mục `ket_qua` lên GitHub công khai: trong đó có câu trả lời của từng câu test.

## Tệp nào làm gì
| Tệp | Việc |
|---|---|
| `run_all.sh` | lệnh duy nhất: tìm Python, chạy ngầm, chạy tiếp |
| `experiments/reach_dev/pool/lfcode/openfirst.py` | phương pháp chính, đã khoá |
| `…/lfcode/b200_plan.py` | danh sách mô hình, bản, seed, tập câu |
| `…/lfcode/b200.py` | tìm và tải model, chia việc, tự kiểm |
| `…/lfcode/b200_work.py`, `b200_arms.py` | một tiến trình chạy trên card; các bản đối chứng |
| `…/lfcode/b200_report.py` | chấm điểm, bảng, tệp gửi lại |
| `…/lfcode/PREREG_FIRST.md`, `PREREG_B200.md` | cách đọc kết quả, khoá trước khi chạy |
| `src/`, `third_party/` | mã của nhóm và của các baseline, giữ nguyên |
