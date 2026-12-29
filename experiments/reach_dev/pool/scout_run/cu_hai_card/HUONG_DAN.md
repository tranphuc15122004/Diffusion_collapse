# b200_goi1: hai card, mỗi card một lệnh

Gói này thay cho scout_b200 và không cần thư mục nào của các gói cũ. Mã, câu hỏi và lịch chạy đều nằm trong gói.

Card thứ nhất (LLaDA và LLaDA2.0-mini):

    [ -d b200_goi1 ] || tar -xzf b200_goi1.tar.gz; bash b200_goi1/run_all.sh 1

Card thứ hai (Dream):

    [ -d b200_goi1 ] || tar -xzf b200_goi1.tar.gz; bash b200_goi1/run_all.sh 2

Hai workload dùng chung ổ đĩa hay tách rời đều được: mỗi phần có thư mục kết quả, log và khoá riêng. Gõ nhầm số của phần đang chạy ở máy kia thì chương trình báo và không chạy.

Gõ lại đúng lệnh `bash b200_goi1/run_all.sh 1` để xem log hoặc chạy tiếp sau khi dừng. Ctrl+C chỉ thoát màn hình log.

    bash b200_goi1/run_all.sh 1 stop    dừng hẳn phần 1 và gói phần đã chạy
    bash b200_goi1/run_all.sh check     kiểm mã nguồn và lịch chạy, không cần GPU
    bash b200_goi1/run_all.sh           chạy cả hai phần trên một card, khi chỉ còn một card

## Gửi lại hai tệp

    b200_goi1/ket_qua_1/ket_qua_1.tar.gz
    b200_goi1/ket_qua_2/ket_qua_2.tar.gz

Hai tệp được làm mới sau mỗi chặng, nên dừng giữa chừng vẫn gửi được. `ket_qua_1/BANG.md` và `ket_qua_2/BANG.md` là bảng tạm tính để xem nhanh.

## Cần gì trên máy

- Linux, card NVIDIA, Python đã dùng ở các lượt trước (tự tìm; không thấy thì tự tạo .venv_1 hoặc .venv_2).
- Card 1 cần LLaDA-8B-Instruct, card 2 cần Dream-v0-Instruct-7B: tìm bản có sẵn, thiếu mới tải.
- LLaDA2.0-mini (card 1): 32,5 GB, tải ngầm nếu máy chưa có, cần khoảng 40 GB đĩa trống. Không tải được thì phần này bị bỏ qua, các phần khác vẫn chạy.

## Chạy theo thứ tự nào

1. Mỗi nhánh một ô. Sau vài phút log có dòng TỰ KIỂM cho biết nhánh nào hỏng.
2. Lượt thử P-A, P-Q và 83 câu QAMPARI (R).
3. Card 1: LLaDA2.0-mini, phần partner chạy dở, 95 câu CoverageQA, 3 nhánh, 2 seed.
4. Phần chính: E, A, B, F, T, Q, rồi đo thời gian C (một tiến trình, một mình trên card). Log có dòng PHẦN CHÍNH XONG.
5. Các seed thêm của A, B, Q. Nếu lúc đó gói 2 đang đợi card thì gói này nhường card, và gói 2 tự gọi lại gói này để chạy nốt khi xong việc của nó.

Lý do của thứ tự này và cách đọc kết quả nằm trong `experiments/reach_dev/pool/scout_run/PREREG_V2.md`.

## Nếu có lỗi

Gửi `scout_1.log` hoặc `scout_2.log` cùng tệp kết quả của phần đó (trong đó có failed.json và workers.log).
