# Chạy nốt phần còn thiếu trên B200

Gói này chỉ chạy bốn mức chưa có số (S, S2, F, T) và một bước đo thời gian ngắn. Chín mức của lượt đầu đã đủ 11.090 ô nên bị khoá trong mã, và câu hỏi của các bộ chỉ chúng dùng không nằm trong gói. Kế hoạch và cách đọc kết quả ở `PREREG_CONFIRM.md`.

Dữ liệu: mọi ô đều dùng 95 câu test của CoverageQA (Wong và cộng sự, NeurIPS 2025, https://github.com/jwong8314/simplestrat) cùng danh sách đáp án gốc. Tự kiểm và đo thời gian dùng câu dev của cùng bộ. Mức S và S2 chỉ thay câu dặn cuối của câu hỏi bằng `Answer in one full sentence that starts with "One example is".` Không có câu hỏi hay đáp án nào tự viết.

Gói không cần gì ở thư mục `openfirst_xac_nhan` của lượt trước, thư mục đó xoá được. Chép `openfirst_chay_not.tar.gz` lên máy B200 rồi gõ:

```bash
tar -xzf openfirst_chay_not.tar.gz && bash openfirst_chay_not/run_all.sh
```

- Vài phút đầu là kiểm tra môi trường và tự kiểm trên một câu dev. Sau đó log phải ghi `Bắt đầu: 3040 ô, 4 mức.` Nếu hiện 16040 hoặc 4950 thì đó là gói cũ: dừng lại, đừng chạy.
- Cả gói mất khoảng 1 giờ 20 phút theo tốc độ của lượt trước, tự dừng sau 6 giờ. Đổi giới hạn bằng `HOURS=...` đặt trước `bash`.
- Đóng cửa sổ thì việc chạy vẫn tiếp tục. Gõ lại `bash openfirst_chay_not/run_all.sh` để xem log, hoặc để chạy nốt nếu đã dừng giữa chừng. Ô nào xong rồi thì không chạy lại, miễn là thư mục này còn.
- Dừng hẳn: `bash openfirst_chay_not/run_all.sh stop`.
- Xong thì gửi lại tệp `openfirst_chay_not/ket_qua_chay_not/ket_qua_chay_not.tar.gz`, hoặc nén cả thư mục `ket_qua_chay_not`. Gửi xong mới xoá thư mục. Bảng nằm ở `BANG_XAC_NHAN.md` trong đó.
- Mặc định dùng hết chỗ trống của card (mỗi tiến trình 23 GB) và bật MPS. Nếu các tiến trình dừng bất thường liên tục thì dừng lại rồi đặt `MPS=0` trước `bash`.
- Tuỳ chọn khác, đặt trước `bash`: `SKIP=T` để bỏ một mức, `GPUS=0`, `WORKERS=6`, `MODELS_DIR=/thư/mục/chứa/model`.
