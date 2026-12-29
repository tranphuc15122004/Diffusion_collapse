# OpenFirst · một lượt B200

Chỉ dùng gói openfirst_main.tar.gz. Gói độc lập với các thư mục cũ. Không chạy thêm openfirst_chay_not hay openfirst_xac_nhan. Nếu đã chạy một phần gói chay_not riêng, giữ lại thư mục kết quả đó để nhập tiến độ trước khi chạy.

## Bắt đầu

Trên máy Linux có GPU B200, ở thư mục chứa tệp tải lên, chạy

~~~bash
tar -xzf openfirst_main.tar.gz && bash openfirst_main/run_all.sh
~~~

Chờ dòng “Bắt đầu: 9268 ô, 6 mức.” Đo thời gian riêng trên 48 ô dev sau 6 mức. Dự toán khoảng 3–4 giờ trên B200 có sẵn mô hình, tùy tải. Giới hạn mặc định 6 giờ mỗi lần khởi chạy. Khi hết giờ, máy ngừng giao ô mới, ghi tiến độ rồi đóng gói. Chạy lại cùng thư mục để tiếp tục. Không xóa kết quả mới giữa các lần.

- Xem log hoặc chạy tiếp bằng lệnh dưới. Ctrl+C chỉ thoát xem log.
- Dừng cả đợt bằng lệnh có đối số stop. Không chạy hai bản ở hai thư mục.
- Muốn tự kiểm gói mà không dùng GPU, dùng đối số check.

~~~bash
bash openfirst_main/run_all.sh
bash openfirst_main/run_all.sh stop
bash openfirst_main/run_all.sh check
~~~

Mặc định dùng GPU trống nhất và nhiều tiến trình trên cùng GPU. Có thể đặt GPUS=0 WORKERS=6 HOURS=6 trước lệnh. Nếu MPS gặp sự cố, dùng MPS=0. Chỉ cần LLaDA-8B-Instruct và Dream-v0-Instruct-7B. Đặt MODELS_DIR nếu mô hình nằm ở thư mục riêng. Nếu chưa có, runner cho phép tải tự động. Đặt NO_DOWNLOAD=1 để chỉ dùng bản có sẵn. Dùng PYTHON để trỏ tới môi trường có sẵn. Giữ chế độ mặc định nếu dùng lại máy B200 của lượt xác nhận. Không đặt SKIP.

## Lấy kết quả

Đợi log báo XONG và kiểm tra ket_qua_main/status.json có complete bằng true. Lấy một tệp duy nhất

~~~text
openfirst_main/ket_qua_main/ket_qua_main.tar.gz
~~~

Trong đó có BANG_MAIN.md, hai bảng riêng, dữ liệu đã nén, mã đối chiếu reuse.json, trạng thái, hai kế hoạch và bảng băm. Nếu chưa đủ ô thì gói tạm không phải kết quả cuối. Khi gặp lỗi, giữ thư mục và kiểm tra main.log, ket_qua_main/workers.log, report.log, failed.json. Tạo lại bảng từ checkpoint mà không sinh thêm bằng cách vào openfirst_main và chạy lệnh sau với Python của đợt chạy

~~~bash
python -m experiments.reach_dev.pool.qampari.b200_report ket_qua_main
~~~

## Nguồn và cách đếm

- CoverageQA theo [SimpleStrat](https://github.com/jwong8314/simplestrat). S, S2, F, T dùng 95 câu test và đáp án gốc. Chỉ S và S2 đổi yêu cầu định dạng. Bốn mức lần lượt 1.140, 760, 380 và 760 ô. Không chạy lại 11.090 ô của lượt đầu. Các con số cũ đi kèm chỉ để đối chiếu. Thiết kế trong PREREG_CONFIRM.md.
- [QAMPARI](https://github.com/samsam3232/qampari) theo [bài gốc](https://aclanthology.org/2023.gem-1.9/). Dữ liệu đã lọc có sẵn. questions.py ghi nguồn và SHA-256 của hai bản gốc. Quy tắc nhóm theo từ và can thiệp theo token, prompt, seed, phép chấm chính và đối chiếu giữ như PREREG_QAMPARI.md.
- Q2 gồm 86 câu dev/test, 1.376 ô logic. Hai tokenizer đều cho b=1 ở ba câu. Ở đó own và hot0 là cùng can thiệp, tái dùng 12 ô và kiểm tra b lúc chạy. Q2 thực thi 1.364 ô. Phép thử vị trí chỉ xét b từ 2 đến 16. Tiền tố tham chiếu lấy chuỗi b−1 token hay gặp nhất ở tên đầu tiên các nhóm đáp án, hòa thì lấy chuỗi gặp trước. Bootstrap cụm nối các câu có chung ít nhất một alias đã chuẩn hóa, kể cả qua câu trung gian. Lấy lại cả cụm và tính trung bình theo câu. Báo riêng hai split.
- Q1 gồm 500 câu test đơn, 5.000 ô logic. Có 34 câu cũng thuộc Q2. Với cùng prompt, seed 909 và cùng mô hình, OpenFirst và Det dùng đúng kết quả đã chạy cho Q2. Q1 thực thi 4.864 ô. Không coi hai tập là độc lập.
- Tổng 9.416 ô theo kế hoạch, 9.268 ô GPU riêng biệt. Tệp reuse.json chỉ ra nguồn của 148 ô trùng. Bootstrap 20.000 lần. Q1 hoặc Q2 chỉ có số khi đủ mọi ô tương ứng của mô hình đó.
