# Chạy thí nghiệm vị trí

Kế hoạch và cách đọc kết quả nằm ở `PREREG_POSITION.md`. Chép `openfirst_vi_tri.tar.gz` lên máy có GPU rồi gõ:

```bash
tar -xzf openfirst_vi_tri.tar.gz && bash openfirst_vi_tri/run_all.sh
```

- Việc chạy tiếp tục ngay cả khi đóng cửa sổ. Gõ lại `bash openfirst_vi_tri/run_all.sh` để xem log, hoặc để chạy tiếp nếu máy đã tắt giữa chừng. Dừng hẳn: `bash openfirst_vi_tri/run_all.sh stop`.
- Mỗi tiến trình cần 23 GB trống trên card. Tuỳ chọn đặt trước lệnh: `GPUS=0`, `WORKERS=6`, `MODELS_DIR=/thư/mục/chứa/model`.
- Có 3.530 ô. Với tốc độ của lượt chạy trước trên B200 thì mất chừng 2 giờ.
- Xong thì gửi lại tệp `openfirst_vi_tri/ket_qua_vi_tri/ket_qua_vi_tri.tar.gz`. Bảng nằm ở `BANG_VI_TRI.md` trong cùng thư mục. Các hiệu với `opendet`, `egi_paper` và `openfirst` trên tập test cần số của lượt chạy cũ nên được tính sau, trên máy có tệp đó.
