# Thí nghiệm giải mã sau SCOUT

Mỗi thư mục lưu quy tắc thí nghiệm, mã chạy và hướng dẫn riêng. Các gói B200 là bản chụp tại thời điểm đóng gói. Tên gói trong bảng tương ứng với hướng dẫn hiện tại của từng nhánh.

| Thí nghiệm | Câu hỏi | Gói chạy và hướng dẫn |
|---|---|---|
| [X16](PREREG_BRANCH.md) | Có thể mở nhiều nhánh trong cây đáp án và phân bổ tám lượt lấy mẫu tốt hơn SCOUT không? | [b200_branch_test.tar.gz](b200/b200_branch_test.tar.gz) · [B200](b200/B200_test.md) |
| [RIFT](rift/PROTOCOL.md) | Thông tin từ các vị trí bên phải giúp khôi phục những đáp án nào mà tìm kiếm theo tiền tố bỏ qua? | [b200_rift.tar.gz](rift/b200_rift.tar.gz) · [B200](rift/B200.md) · [Đối chiếu nghiên cứu trước](rift/NOVELTY.md) |
| [Orders](orders/PREREG.md) | Thứ tự điền các vị trí trên chuỗi đang bị che ảnh hưởng thế nào đến tập ứng viên? | [b200_thu_tu_7.tar.gz](orders/b200_thu_tu_7.tar.gz) · [B200](orders/B200.md) |
| [Backward](backward/PREREG.md) | Khả năng tái dựng câu hỏi từ đáp án có giúp chọn đúng ứng viên không? | [b200_xuoi_nguoc_4card.tar.gz](backward/b200_xuoi_nguoc_4card.tar.gz) · [B200](backward/B200.md) |

[TwoWay](twoway/PREREG.md) được lưu để đối chiếu lịch sử. Backward đã thay thế thử nghiệm này. Các gói Orders và Backward đời trước được lưu cùng thư mục. Tệp `package.json` của mỗi nhánh ghi mã băm của phiên bản trong bảng.

## Kiểm tra kết quả X16

[Báo cáo gop3](b200/analysis_gop3/REPORT.md) ghi kết quả trên tập phát triển. [Phân tích ứng viên trên A](b200/analysis_gop3/candidates_A/README.md) đo số đáp án đúng còn trong cây trước khi cắt danh sách. Đây là giới hạn trên của bước chọn ứng viên. [Phép kiểm tra trên B](b200/analysis_gop3/replay.json) tính lại điểm của cấu hình đã chọn. Thời gian chạy X16 trực tiếp cần được đo riêng.

Từ thư mục gốc của repo, dùng môi trường Python của dự án để tính lại điểm trên B từ các bản ghi trong `b200/gop_B/`.

```bash
python -m experiments.reach_dev.pool.next.b200.audit_x16
```

[Danh sách SHA-256](b200/analysis_gop3/source.sha256) dùng đường dẫn tương đối từ thư mục chứa README này. Dòng đầu dành cho tệp kết quả gốc bên ngoài repo. Bốn dòng còn lại kiểm tra mã và quy tắc lúc chấm gop3. [Bản quy tắc lúc chấm](b200/analysis_gop3/PREREG_BRANCH_at_gop3.md) khớp mã băm gốc. [Bản hiện tại](PREREG_BRANCH.md) có thêm ghi chú sau khi đọc kết quả.

## Kiểm tra gói chạy

Từ thư mục chứa README này, chạy `shasum -a 256 -c SHA256SUMS` để kiểm tra các gói trước khi giải nén. Chỉ chuyển gói cần chạy sang máy GPU. Các tệp nhãn ở thư mục này phục vụ chấm điểm cục bộ. Khi tự đóng gói lại X16 hoặc RIFT, cần có dữ liệu nguồn trong `data/` theo cấu hình dự án.

## Kết quả TWIG

- [Bảng số đầy đủ](unified/results/KET_QUA.md): mọi tập câu hỏi, mọi mô hình, bỏ từng phần, chi phí. Quy tắc chấm ở [unified/PREREG.md](unified/PREREG.md), gồm cả ba tiêu chí không đạt.
- [Hai lượt đối chứng](control/results/KET_QUA.md): Prefix trên 496 câu QAMPARI, và câu trả lời dài khi không có cây. Quy tắc đọc ở [control/PREREG.md](control/PREREG.md).
- [Kế hoạch thực nghiệm 30/12](warm/results/KET_QUA.md): Prefix ở nhiệt độ 1, phép kiểm trên bản nháp của Prefix và EGI, đo giờ, các phần chấm lại. TWIG hơn Prefix T=1 ở #Ans trên QAMPARI; Prefix T=1 hơn TWIG trên CoverageQA khi cùng số câu đúng. Quy tắc đọc ở [warm/PREREG.md](warm/PREREG.md) và [warm_egi/PREREG.md](warm_egi/PREREG.md); [mục thiếu](warm/results/missing.csv), [báo cáo lượt chạy](warm/results/run_report.md).

Repo chỉ giữ số gộp. Bản nháp và điểm của từng câu hỏi ở trên máy của nhóm tác giả.
