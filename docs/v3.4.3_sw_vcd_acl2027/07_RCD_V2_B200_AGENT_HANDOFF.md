# 07. Bàn giao RCD v2 và đợt chạy đêm trên B200

**17/12/2026 · Đầu vào cho agent triển khai.** Gói này chỉ chứa tài liệu. RCD v2 và trình chạy đêm mới chưa được triển khai. Chưa có job v2 trên server. Người vận hành muốn khởi động bằng một lệnh sau khi kích hoạt môi trường, xác nhận tiến trình nền đã nhận việc rồi ngắt SSH ngay.

## Nhiệm vụ giao agent

Triển khai RCD v2 bản DEV 0.1 theo [05 · Method](05_RCD_V2_METHOD_SPEC.md), kiểm thử theo [06 · Kế hoạch](06_RCD_V2_IMPLEMENTATION_AND_EVALUATION_PLAN.md), chấm đúng [04 · Research Lock](04_PHASE_II_RESEARCH_LOCK.md). Tạo một launcher B200 riêng có thể chạy xuyên đêm, tự kiểm tra, tự ghi log, tiếp tục sau gián đoạn và tổng hợp kết quả. Bàn giao gói cập nhật dùng được trên bản repo giải nén không có Git. Giữ nguyên RCD-05 để làm đối chứng và giữ M3 làm incumbent. Không sửa ngưỡng, không chọn cấu hình theo test, không mở F3 cũ hoặc Phase C.

### 1. Điểm xuất phát

- HEAD khi bàn giao là `cf239b78396b1e719ce4c7165b34a5027727bc47`. Các tài liệu 04–07 ở working tree chưa nằm trong commit này. Nếu làm việc ở clone khác, đưa tài liệu vào đúng thư mục trước khi bắt đầu. Các liên kết nguồn trong gói được tính tương đối với repo.
- Workspace có thay đổi sẵn ở `scripts/overnight_rcd.sh`. Bảo toàn file này. Nó chỉ điều phối RCD-02/05 và có thể chạy lại F3 khi thấy `frozen_eta`. Đề xuất launcher mới `scripts/overnight_rcd_v2.sh`, thư mục mới `results/rcd_v2_overnight/`. Hai tên này là đầu ra dự kiến.
- Server dùng `/workspace/storage-shared/nlp/users/phuctd8/temp`. Người vận hành đã có `env_b200.sh`, `diffu_venv`, `Diffusion_collapse-main`, dữ liệu và model. Khi source `. env_b200.sh` từ thư mục temp, shell tự chuyển vào repo. Xem [runbook B200](../B200_SERVER_RUNBOOK.md). Không yêu cầu clone, tải lại dữ liệu hay cài lại môi trường nếu preflight đạt. Không dừng tiến trình của người khác trên GPU chung.
- Đã đối chiếu ba SHA-256 dưới đây với log B200 do người vận hành cung cấp. Đây là mốc **trước** khi cập nhật. Cần phát hành checksum mới cho gói thay đổi.

| Tệp | SHA-256 trước triển khai |
|---|---|
| `scripts/run_stage2f_b200.py` | `e23cce0c83b9c689d3131fe86f2c1a12203a8b89b1d4286b168fd0900d16249e` |
| `src/rcd_sampler.py` | `cdcb0dea0df40ee9985222a92c11785c2df484884e05fa8ccb2e18fd12c58d56` |
| `src/phase2f_replay.py` | `9f59b1dc2bfb19e6e4a1e8aa80071044847bbf385556430b06f9e43ce5aec763` |

### 2. Thứ tự triển khai và kiểm tra

1. Tách đường v2 khỏi v1. Triển khai điểm hai cặp LEX có căn, DP điều kiện theo vị trí đầu, cả hai exposure, solver năm biến và chứng nhận sai số theo 05. Dùng cùng luật quyết định ở replay, fork và rollout. Giữ cờ tối đa một lần theo từng quỹ đạo. Với v2 tắt, kết quả phải khớp CP15 + Risk18 khi ghép cùng RNG.
2. Kiểm toán bằng liệt kê tập nhỏ, nghiệm độc lập và cây sinh nhỏ. Kiểm tra trường hợp “The” và bốn thành phố, ràng buộc biên, nghiệm sát ngưỡng, batch có hàng kích hoạt khác nhau, số forward và lịch ghi thật. Chạy kiểm thử hồi quy v1. Không dùng chứng nhận hoặc số test v1 thay cho v2.
3. Tích hợp Dream và LLaDA, telemetry theo prompt–seed–draw–step, F0, F2, rollout, đối chứng khớp và bộ chấm A/B/C. F0 cũ thiếu moment LEX và prefix. F2 cũ chỉ xét sàn eta của v1. Analyzer DEV cũ liệt kê arm cố định và mặc định chỉ đọc seed 101. Runner v1 bỏ qua CP15 + Risk18 trên bộ ngắn, cần xử lý để ma trận v2 đủ 16 ô ngắn.
4. Kiểm tra dry-run, smoke, phát hiện thiếu ô, dừng khi kiểm toán hỏng, khóa chống chạy trùng, ngắt rồi tiếp tục, log và mã thoát. Nếu chưa có B200, báo rõ phần nào chỉ kiểm tra trên CPU hoặc bằng dữ liệu giả. Không xác nhận chạy thật dựa trên dry-run.

### 3. Trình tự đề xuất cho một lần khởi động

| Bước | Công việc tự động | Điều kiện chuyển tiếp |
|---|---|---|
| Khởi động | Kiểm tra nhanh đường dẫn, venv, dung lượng và quyền ghi. Giành khóa, tách tiến trình nền khỏi SSH, ghi PID, ID cấu hình và log. | Chỉ in xác nhận đã khởi động khi worker còn sống, đã giữ khóa và ghi trạng thái. Xác nhận này chưa phải smoke đạt. |
| Preflight và smoke | Kiểm tra CUDA, BF16, Transformers 4.57.6, model local, BGE-M3, split DEV, toán học, hai model và cả đường chấm. Dùng thư mục smoke riêng. | Nếu có lỗi chung, dừng trước khi tốn GPU cho đợt lớn. Không yêu cầu người vận hành chờ hết smoke. |
| F0 | Replay Det/PL15 theo thứ tự, dựng cờ trước khi lấy mẫu phân tầng, ghi cache và hiệu chỉnh lại đối chứng. Theo dõi riêng prefix CP15 + Risk18. | Lưu chứng nhận solver, tỷ lệ bật và sai lệch matching từng model × task. Không dùng lại hiệu chỉnh v1 hoặc smoke. |
| F2 | CoverageQA DEV, seed 303, lịch sử đủ điều kiện đầu tiên trên Strict Det, v2 và risk-only một bước, tám continuation mỗi nhánh rồi cùng Strict Det. | Ghi tỷ lệ đủ điều kiện, số prompt có ít nhất hai hit chung, equal-hit, accuracy và đối chứng âm. Không thay lịch sử khi không đủ điều kiện. |
| Rollout DEV | Hai model, hai task chính, seed 101/202, K=8. Theo 06 có 72 ô chính và 16 ô ngắn. | Chấm A/B/C riêng từng model. Giữ kết quả âm. Nếu đối chứng không khớp, ghi giới hạn kết luận B. |
| Ablation và báo cáo | Ưu tiên hoàn thành và ghi báo cáo chính trước tối đa 48 ô ablation đã nêu ở 06. Cập nhật báo cáo sau mỗi nhóm. | Kết thúc tại DEV. Xuất bảng ô xong, lỗi, thiếu, báo cáo Markdown, JSON và gói kết quả gọn để chuyển máy. |

Đã kiểm tra bằng dry-run cục bộ rằng runner hiện tại lập được **56 ô baseline** trên hai task chính cho Det, PL15, M3, CP15 + Risk18, RCD-05, EGI và TLC10 với hai seed. Chúng nằm trong 72 ô chính. 16 ô chính còn lại là v2 và đối chứng mới. Không cộng thêm 56 ô lần nữa. Các số trên không bao gồm smoke, replay hay fork.

### 4. Xử lý lỗi khi không có người theo dõi

- Dùng một worker theo mặc định trên B200 chia sẻ. Ghi trạng thái và log riêng từng tác vụ. Đề xuất thử lại một lần cho lỗi tạm thời, có timeout và giữ nguyên cấu hình khoa học. Không tự hạ chuẩn số học hoặc chuyển sang decoder khác.
- Nếu lỗi thuộc một tác vụ, ghi nhận và tiếp tục các tác vụ độc lập. Chặn các tác vụ phụ thuộc kết quả hỏng. Lỗi vi phạm split, cấu hình hoặc kiểm toán chung phải dừng luồng liên quan. Thiếu ô bắt buộc hoặc nghiệm không được chứng nhận phải ghi INCOMPLETE và trả mã thoát khác 0.
- Chỉ bỏ qua tác vụ khi kiểm đủ metadata, ID prompt, tám lượt, hash cấu hình, checkpoint, seed và tệp đo cần thiết. Không coi file đánh dấu cũ là đủ. Không ghi đè hoặc trộn kết quả hôm qua. Không tự chạy validation cho dù tồn tại file freeze cũ.
- Cho phép xem trạng thái, theo dõi log, chạy lại để tiếp tục và đóng gói kết quả. Tách trạng thái tiến trình khỏi kết luận nghiên cứu. Một lần chạy đủ có thể cho kết quả khoa học âm.

## Đầu ra agent cần gửi người vận hành

1. Gói thay đổi nhỏ kèm checksum, danh sách file, cách áp lên repo giải nén và quay lại bản cũ. Loại dữ liệu, model, cache, khóa truy cập và kết quả cũ khỏi gói.
2. Một lệnh khởi động từ repo sau khi source môi trường, một lệnh xem trạng thái và cách tiếp tục khi job ngừng. Nêu dòng xác nhận phải thấy trước khi ngắt SSH.
3. Kết quả kiểm thử thực tế, tổng ô dry-run, đường dẫn log, báo cáo và archive cần tải về. Phân biệt rõ đã chuẩn bị, đã khởi động, đã chạy xong và đã đạt tiêu chí nghiên cứu.
