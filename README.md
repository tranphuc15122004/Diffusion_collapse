# Which Answers Remain Reachable?

Nghiên cứu cách decoder của mô hình ngôn ngữ khuếch tán ảnh hưởng đến số lượt trả lời đúng và các nhóm đáp án có thể tiếp cận khi giữ nguyên trọng số. Phase I phân tích việc chọn token và thứ tự ghi. Phase II dùng RCD để kiểm tra tác động của cạnh tranh giữa nội dung và token kết thúc.

[Manuscript PDF](docs/v3.4.3_sw_vcd_acl2027/MANUSCRIPT_V3.4.3_DRAFT.pdf) · [Tài liệu v3.4.3](docs/v3.4.3_sw_vcd_acl2027/README.md) · [Bản đồ bằng chứng](docs/v3.4.3_sw_vcd_acl2027/02_EVIDENCE_MAP.md) · [Giao thức thực nghiệm](docs/v3.4.3_sw_vcd_acl2027/03_EXPERIMENTAL_PROTOCOL.md)

RCD đang được kiểm chứng. [Freeze II-E](results/stage2_freeze/STAGE2_FREEZE_AND_PREREG_AMENDMENT.md) giữ RAC(3,18) cho Phase C. Các pilot bên dưới là lịch sử nghiên cứu.

## Cấu trúc và pipeline

- [Đề xuất nghiên cứu](research_propose.md), [thẻ thí nghiệm FM-1 đến FM-4](docs/r0_experiment_cards.md) và [cấu hình R0](configs/r0_protocol.yaml) mô tả giả thuyết, bộ dữ liệu, tham số và các cổng kiểm chứng R0–R7.
- [Chuẩn bị dữ liệu](scripts/prepare_datasets.py) tạo các split cố định trong `data/frozen/`. Hướng dẫn lấy CoverageQA nằm trong [data/raw](data/raw/CoverageQA_README.md).
- [Benchmark](scripts/run_benchmark.py) sinh mẫu và ghi quỹ đạo giải mã. [Kịch bản R5](scripts/run_r5_pilot.sh) chạy đối chứng Base/Instruct, khảo sát số bước khử nhiễu và so sánh các chiến lược remasking.
- [Đánh giá](scripts/evaluate_run.py) dùng [các metric](src/metrics/) để đo độ bao phủ kiến thức, đa dạng đầu ra, độ trôi chảy và thứ tự mở khóa token. [Phân tích R5](scripts/analyze_r5_pilot.py) tổng hợp kết quả theo từng failure mode.

## Kết quả pilot R5

Pilot so sánh Base/Instruct trên 100 câu hỏi với 8 mẫu mỗi câu. Khi giảm số bước khử nhiễu từ 64 xuống 16 trên PopQA, tỷ lệ ảo giác quan sát được tăng từ 0,669 lên 0,744. Thử nghiệm remasking cũng cho thấy sự đánh đổi giữa độ bao phủ và độ trôi chảy. Xem [bản tổng kết R5](results/r5_pilot/R5_DECISION_MEMO.md) và [kết quả đánh giá tổng hợp](results/r5_pilot/r5_eval_report.json).

Log, dự đoán từng mẫu, quỹ đạo token và bản báo cáo đầy đủ được lưu local. Sau khi có dữ liệu đóng băng và đầu ra các lượt chạy R5, chạy `python3 scripts/generate_r5_report_artifacts.py` để tạo hình và thống kê chi tiết. Nếu đã có `docs/R5_PILOT_FULL_REPORT.md` ở máy local, dùng `bash scripts/build_report_pdf.sh` với Pandoc và `uvx` để xuất HTML và PDF.

## Tái lập môi trường & dữ liệu đóng băng (Phase A.5+)

1. Cài đặt môi trường từ danh sách phụ thuộc cố định:
   ```bash
   pip install -r requirements.txt
   ```
2. Khôi phục và kiểm chứng bộ `445` câu hỏi đóng băng (`seed=42`, xem [configs/r6_protocol.yaml](configs/r6_protocol.yaml)):
   ```bash
   python3 scripts/prepare_datasets.py
   sha256sum data/frozen/coverageqa.jsonl data/frozen/popqa_stratified.jsonl data/frozen/infinity_chat100.jsonl
   ```
   Checksum chuẩn trong `data/frozen/manifest.json`:
   - `coverageqa.jsonl` (`145q`, `in_105_core=105`, `pilot=30`): `70c289e27103b941feb316714064416378f1462b8c424be842c2605744414fb3`
   - `popqa_stratified.jsonl` (`200q`, `pilot=40`): `3c507628ab74c8758795c22859fc8338715951ab39511313b49bb779169cfe71`
   - `infinity_chat100.jsonl` (`100q`, `pilot=30`): `aa7b9f1903efa91b69d27b94cea64de043e09df23b6f9e8f9d07ab0526e044d0`
3. Chạy kiểm thử toàn vẹn số học & hợp đồng pipeline:
   ```bash
   pytest -q
   ```
