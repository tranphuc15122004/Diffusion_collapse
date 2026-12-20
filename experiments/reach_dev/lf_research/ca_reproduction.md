# Tái lập Correctness-aware Expected Distinct Coverage

## Môi trường và dữ liệu

Bài chạy dùng kho nhánh CoverageQA DEV của dự án và hai phiên Colab đã chuẩn bị. Dùng Colab CLI trong bienkieu_env trên máy điều phối. Phiên CPU có dữ liệu nhánh 404. Phiên A100 có checkpoint, mã dự án, các đối chứng và các vòng cũ. Mọi script dưới đây chạy từ gốc dự án. Đường dẫn trong Colab là /content/pac18. Không thực thi suy luận hoặc chấm điểm trên máy điều phối.

Các file session và scoring_session trong experiments/reach_dev/colab_runs/leftruns chứa tên hai phiên tương ứng. Thư mục đó cũng lưu snapshot thô theo pha trên máy dùng để chạy. Các file lớn và dữ liệu mô hình không nằm trong thư mục báo cáo. Chỉ có CSV sẽ không tái tạo được quỹ đạo.

Đầu vào cần có gồm configs/split_manifest.json, configs/r6_protocol.yaml, cells, round2/cells, lf19/clock404, lf19/bank404, các pha trước của leftloop gồm baselines, fresh, v2fill, các ứng viên cũ và các kiểm tra adaptive 1–8. [Trình nạp](../leftloop/adaptive_opt_screen.py) đối chiếu nhánh với phiên bản đã lưu và SpreadFlatDrift. Pha 9 đã nhập kết quả vào pha 8, riêng kho phát lại 404 của pha 9 vẫn tách ra. [Khôi phục](../../../scripts/restore_lf_colab.sh) dựa vào kho cục bộ của dự án và tệp chuyển môi trường. Trên môi trường mới cần khôi phục các đầu vào trên trước khi chạy các bước sau.

Dùng bản mã hiện tại để chạy từ đầu trên một bản sao của kho đầu vào. Nếu tiếp tục một pha đã có tiến độ thì phải dùng đúng phiên bản mã và cấu hình đã tạo ra các hàng đó. Không bỏ kiểm tra hash để nối các pha từ mã khác nhau. Mã được mở rộng theo từng đợt nên hash phiên bản giữa các đợt có thể khác nhau.

## Chấm kho 404 trên Colab

Trên Colab CPU với mã đã đồng bộ, chạy module experiments.reach_dev.leftloop.adaptive_opt_ca để tái tạo ca_probe/probe.csv. Các lệnh điều phối dưới đây tải mã, thực thi trên Colab và tải bản chấm về. Không dùng giai đoạn sau để chọn ngược tham số của đợt đầu.

```bash
bash scripts/adaptive_ca_screen.sh 32 33 34 35 36 37
bash scripts/adaptive_ca_transfer.sh 32 33 34 35 36 37
bash scripts/adaptive_ca_screen.sh 38 39 40 41
bash scripts/adaptive_ca_review.sh 38 39
bash scripts/adaptive_ca_sweep.sh 38 39 40 41
bash scripts/adaptive_ca_collision.sh
```

Chỉ dùng lần sàng lọc đầu để chạy lại danh sách 14 cấu hình của đợt đầu. Mỗi cặp trong danh sách là số vòng và chỉ số cấu hình tính từ 0. Trong đợt bổ sung dùng kho 138–141 cho các dòng được chọn lại từ toàn bộ luật bền của vòng 38–41. Ký hiệu này tách các dòng đó khỏi danh sách 22 bản mỗi vòng ban đầu.

## Xác nhận trên A100

```bash
r=experiments/reach_dev/lf_research
bash scripts/adaptive_ca_confirm.sh 10 "$(cat "$r/ca10_choices.json")"
bash scripts/adaptive_ca_summary.sh 10
bash scripts/adaptive_ca_followup.sh
bash scripts/adaptive_ca_six.sh
```

Mỗi pha kiểm tra 30 câu trên 404 trước khi mở 505, 606. Nếu một cell không tái lập được đối chứng, mã thử lại với batch chuẩn và dừng nếu vẫn lệch. Các lệnh có thể mất kết nối dù máy Colab vẫn làm việc. Kiểm tra tiến độ và PID trong lf19 của pha trên Colab trước khi khởi động lại. Nếu sinh xong nhưng thiếu báo cáo, dùng adaptive_ca_audit.sh với đối số 10 hoặc 11 rồi adaptive_ca_summary.sh cùng số pha. Với sáu seed dùng adaptive_ca_six_audit.sh.

[Bộ lọc mở rộng](../leftloop/adaptive_ca_extend.py) chỉ lấy bản đã qua 404 và đủ ba mục tiêu trên ba seed. Chạy thêm 101, 202, 707, không sàng lọc lại trên các seed đó. Đối chứng RCD v2 707 được sinh bằng mã partner hiện có sau khi kiểm tra lại câu đầu seed 606. Kiểm tra đồng nhất ID câu, revision, nhiễu theo câu, 8 lượt, 32 NFE và không thay đổi phần tiền tố trước hành động.

## Hồ sơ và quy ước

- [Sàng lọc](ca_grid_counts.json), [đợt đầu](ca10_choices.json) và [đợt bổ sung](ca11_choices.json).
- [Bộ giải](../leftloop/adaptive_opt_coverage.py), [tín hiệu đúng và đổi biến](../leftloop/adaptive_opt_ca.py), [đối chứng trên 404](../leftloop/adaptive_ca_select.py).
- [Luật sinh trực tiếp](../leftloop/adaptive_gpu.py), [gộp hàng đầu vào](../leftloop/adaptive_compact.py), [điểm ghép cặp](../leftloop/audit.py), [tính lại sáu seed](../leftloop/adaptive_ca_six.py).
- Trong kết quả ba seed, current gồm 505 và 606. Trong kết quả sáu seed, current gồm 101, 202, 707. all gồm cả sáu và excluding404 gồm năm seed còn lại.
- Các trường acc, rec và chênh lệch tương ứng trong bảng kết quả dùng phần trăm và điểm phần trăm. EH đo số nhóm đúng khác nhau sau cân bằng hit. Mọi cột là ước lượng trên DEV. Khoảng 95% không điều chỉnh cho việc thử nhiều cấu hình.

Sau khi đủ sáu seed, lệnh `bash scripts/adaptive_ca_matcher.sh` chấm thêm đối chứng bỏ khớp họ vận động viên trên các kết quả đã lưu ở Colab. Các file có tiền tố ca_matcher tách khỏi điểm chính thức.
