# SCOUT – một lượt B200

Tải scout_b200.tar.gz. Chạy từ thư mục chứa tệp, trên máy Linux có GPU NVIDIA.

~~~bash
tar -xzf scout_b200.tar.gz && bash scout_b200/run_all.sh
~~~

Gói mới chạy độc lập. Không cần các thư mục openfirst cũ. Không nhập checkpoint từ gói khác. Dữ liệu đã kèm theo. Mô hình dùng LLaDA-8B-Instruct và Dream-v0-Instruct-7B, tìm ở MODELS_DIR, thư mục models, thư mục dùng chung của máy cũ hoặc cache Hugging Face. Nếu thiếu sẽ tải theo revision trong lfcode/b200_plan.py. Có thể đặt NO_DOWNLOAD=1. Cần Python 3.10 trở lên. Nên dùng môi trường B200 lần trước với PyTorch CUDA và Transformers 4.x. Chọn PYTHON nếu đã có venv. Máy cần có PyTorch CUDA sẵn, không tự cài lại PyTorch.

## Điều khiển

~~~bash
bash scout_b200/run_all.sh check
bash scout_b200/run_all.sh
bash scout_b200/run_all.sh stop
~~~

check xác thực mã băm, câu hỏi và lịch chạy, không cần GPU. Gọi lại lệnh chạy để xem log hoặc tiếp tục. Ctrl+C chỉ thoát màn hình xem log. Khi phiên thuê máy kết thúc, giữ cả thư mục scout_b200, đặc biệt ket_qua_scout. Không giải nén đè lên bản đang chạy. Không mở hai lượt đồng thời trên cùng GPU. Mặc định dùng GPU trống nhất, tối đa 6 worker, E tối đa 3, C một worker. Có thể đặt GPUS=0 WORKERS=4 MPS=0 trước lệnh. Không đặt giới hạn giờ tự ngừng. Kiểm tra chi phí thực tế trên máy sau pilot.

## Kết quả

Đợi XONG và kiểm tra ket_qua_scout/status.json có complete=true, have=need=27922. Lấy duy nhất tệp sau.

~~~text
scout_b200/ket_qua_scout/ket_qua_scout.tar.gz
~~~

Nếu không đủ, xem scout.log, ket_qua_scout/workers.log, failed.json, status.json. Tệp incomplete.tar.gz là kết quả tạm. Lệnh chạy lại giữ các checkpoint hoàn tất. Để chỉ tổng hợp lại, tại thư mục scout_b200 chạy bằng Python của job khi không có worker đang ghi.

~~~bash
python -m experiments.reach_dev.pool.scout_batch.report ket_qua_scout
~~~

## Thiết kế đã chốt

K=8 trừ hai nhánh K=16 trong C. Pilot 1103, chính 1201, 1301 và 1409 theo runs.csv. Thứ tự P-A, P-Q, R, T, A, B, F, Q, E, C. Pilot cảnh báo khi dưới 4/40 câu đủ ít nhất hai lượt đúng ở cả hai điều kiện so sánh, vẫn chạy tất cả. M đã bỏ. Có 27.922 checkpoint ứng với 30.202 điều kiện, tương đương 30.682 batch tám lượt, chưa tính warm-up. T lưu chung một donor và bốn nhánh trong mỗi checkpoint. C đo riêng, đảo thứ tự theo câu và seed, warm-up ngoài tập chấm, đồng bộ CUDA. K=16 chạy hai batch liên tiếp với seed s và s+10000, tính cả hai vào chi phí.

- P-A và A dùng 40 và 201 cặp từ QAMPARI train (câu sinh tự động). Tối thiểu năm nhóm, loại trùng tên chuẩn hóa với CoverageQA, newq, newq2, QAMPARI dev/test. Cùng mẫu hỏi Wikidata Simple và tỷ lệ kích thước tập đáp án trong [0,8, 1,25]. Hai câu cùng nhận j là vị trí phân nhánh của câu muộn theo từng tokenizer. So lead, hot_first, hot_j, hot_j_plus_1. R dùng 83 câu QAMPARI dev/test có chung tiền tố, so lead với b và b+1. Vị trí trong manifest từ 1. b dùng mode của vị trí khác đầu tiên trên các cặp tên chính, hòa chọn vị trí sớm hơn. Không thêm đáp án vào prompt.
- B dùng đúng 402 câu A và cùng seed. Mỗi lượt chọn vị trí đầu tiên trong 1–6 có ít nhất hai token nội dung ở T=0,6, top-p=0,95. Nhánh không đọc đáp án. Nếu không thấy, giữ lead. Tệp raw lưu predicted từ 1 hoặc null.
- T dùng 95 câu CoverageQA, 32 bước. Giữ vị trí 1 che tới bước cuối trên donor. Chọn token từ phân phối đầu và cuối với cùng số ngẫu nhiên. Phát lại bốn điều kiện thời điểm chọn × khả năng nhìn thấy, cùng lịch 63 vị trí và RNG độc lập với donor. Kiểm tra hai nhánh giấu khớp trước khi cắt EOS. trajectory.csv có entropy tự nhiên, exp(H), xác suất dừng, khối lượng trên tập token mở đầu của mọi alias, xác suất trùng chuẩn hóa trên tập đó. Pre và post top-p đều ở T=0,6.
- F dùng 95 câu CoverageQA. So vị trí đầu hoặc entropy cao nhất, beta 0 hoặc 2,5. Dùng cùng luật lập bảng, chấm cả ở beta 0, giữ ngân sách tối đa 67 chuỗi cho bảng, 46 ô và 23 bước cho EGI continuation. Đây là đối chứng cơ chế.
- P-Q và Q dùng lần lượt 40 và 400 truy vấn QUEST test, chia đều animals, plants, films, books. Yêu cầu sinh một tên, đối chiếu tiêu đề chuẩn hóa, kèm cách tính bỏ ngoặc cuối nếu không nhập nhằng. QUEST gốc là truy hồi. E dùng 201 câu muộn A kèm năm đoạn proof_text QAMPARI theo hash, tối đa 96 token mỗi đoạn, hoán vị theo seed. Các ID và độ dài gốc lưu trong checkpoint. Phân tích E riêng với điều kiện không ngữ cảnh.
- C dùng 40 câu CoverageQA chọn bằng SHA-256. SCOUT-List lấy mẫu độc lập từ danh sách có cùng luật dừng, giữ continuation của SCOUT nếu bảng open hoặc decided, ghi fallback. Đo cả SCOUT, EGI và TLC. Chỉ dùng C để so latency.
- BANG_SCOUT.md, summary.csv, matched.csv và trajectory.csv là báo cáo sơ bộ. Matched tính rarefaction theo cặp, giữ chênh lệch 0 khi m<2. Bootstrap 20.000 lần sau khi lấy trung bình seed theo câu hoặc cặp. Khoảng tin cậy từng so sánh chưa hiệu chỉnh đa kiểm định. Không coi đây là kết luận cuối để đưa thẳng vào paper. Dữ liệu chi tiết trong cells.jsonl và timing.jsonl cho các phân tích bổ sung.

Nguồn [CoverageQA](https://github.com/jwong8314/simplestrat), [QAMPARI](https://samsam3232.github.io/qampari/), [file QAMPARI](https://huggingface.co/datasets/momo4382/QAMPARI/tree/4e1a843f), [QUEST](https://github.com/google-research/language/tree/master/language/quest). Manifest và lịch chạy nằm trong experiments/reach_dev/pool/scout_batch.

Xem thêm audit.json trước khi phân tích. Trường control_mismatches trong status.json đếm số đối chứng không khớp tiền tố hoặc bảng ứng viên. Nếu khác 0, kiểm tra các ID đã ghi và báo riêng. complete chỉ xác nhận đủ checkpoint. audit.json cũng tóm tắt độ chính xác chọn vị trí, tỷ lệ kích hoạt B, tỷ lệ SCOUT-List phải tiếp tục giải mã và phần bằng chứng bị cắt ở E.
