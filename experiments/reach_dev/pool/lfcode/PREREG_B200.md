# Kế hoạch khoá trước, phần chạy thêm trên B200

Viết ngày 24/12/2026, 16:52, bổ sung cho `PREREG_FIRST.md`. Lúc viết, lượt khoá trên A30 (seed 404, 505) đang chạy và **chưa điểm test nào của OpenFirst được đọc**.

## 1. Điều không đổi
- Phương pháp là `openfirst.py` đã khoá. Không kết quả nào ở đây được dùng để sửa nó, chọn lại hằng số hay đổi bản chính.
- Lượt A30 với seed 404, 505 và các tiêu chí T1–T7, M5 trong `PREREG_FIRST.md` vẫn là kết quả chính. Phần này thêm seed, thêm mô hình và thêm đối chứng.
- Hai tập test đã mở trước đó cho các bản khác và cho baseline. Bài phải ghi điều này.

## 2. Mô hình
| Mô hình | Vai trò | Prompt |
|---|---|---|
| LLaDA-8B-Instruct, Dream-v0-Instruct-7B | hai mô hình đã dùng khi phát triển | chat |
| **Dream-v0-Base-7B** | chưa dùng khi phát triển; xem kết quả có giữ được trước bước instruct không | few-shot của partner |
| LLaDA-8B-Base | như trên, chạy sau cùng | few-shot |
| Qwen2.5-7B (Base, Instruct), Llama-3.1-8B (Base, Instruct) nếu máy có | mô hình sinh từ trái sang, làm mốc cho RQ1 | cùng loại với mô hình đối chiếu |

**Bản Base không có định dạng hội thoại**, nên `openfirst` giữ nguyên mọi hằng số và chỉ đổi hai chỗ về cách viết, quyết định trước khi chạy câu nào trên Base: (i) câu trả lời kết thúc ở dấu xuống dòng hoặc token kết thúc, đúng như cách partner cắt câu trả lời few-shot; (ii) ba câu hỏi tự chấm viết thành văn bản thường ("Question: … Answer:") thay cho lượt hội thoại. Chưa thử trên Base lần nào trước khi khoá.

## 3. Chạy gì
Ngân sách như cũ: 8 bản nháp, CoverageQA 64 token / 32 bước, InfChat 128 token / 64 bước, nhiệt độ 0,6, top-p 0,95. "11 bản" là: `openfirst`, LFstart2, M3, Det, EGI, TLC, TCT, TAPS, EOSER, SRD, DAEDAL. SRD tất định nên chỉ chạy một seed.

| Nhóm | Mô hình | Tập | Bản | Seed |
|---|---|---|---|---|
| A. Bảng chính | LLaDA, Dream | cả hai tập test | 11 bản | 606, 707, 808 |
| A2. Ô baseline còn thiếu | LLaDA, Dream | cả hai tập test | baseline chưa có số theo từng câu | 404, 505 |
| B. Dream Base | Dream Base | cả hai tập test | 11 bản | 404, 505, 606, 707, 808 |
| C. Bỏ từng phần | LLaDA, Dream, Dream Base | CoverageQA test | `beta0`, `nocheck`, `lead`, `opendet` | 606, 707, 808 (Dream Base: 404, 505) |
| C2 | LLaDA, Dream | InfChat test | `nocheck`, `lead`, `opendet` | 404, 505 |
| D. Lúc ghi token đầu | LLaDA, Dream | CoverageQA test | Det, chỉ ép bước ghi token đầu: `when1`, `when4`, `when8`, `when16`, `when24`, `when32` | 404, 505 |
| E. Vì sao là token đầu | LLaDA, Dream | CoverageQA test | thứ tự của `lead`, làm phẳng p^(1/4) đúng một ô: `hot0`, `hot1`, `hot2`, `hot3` | 404, 505 |
| F. Đánh đổi | LLaDA, Dream | CoverageQA test | Det, TLC, LFstart2 ở nhiệt độ 0,9; 1,2; 1,5; EGI với nhiệt độ khởi đầu 1,5 và 3; OpenFirst với số mũ tự chấm 1 và 5, độ phẳng 1/2 và 1/8 | 404, 505 |
| G. Gấp đôi số bước | LLaDA, Dream | CoverageQA test | Det, EGI, TLC, LFstart2 với 64 bước (512 chuỗi, gấp đôi OpenFirst) | 404, 505 |
| H. Mốc trái sang phải | Qwen, Llama | cả hai tập test | nhiệt độ 0,6 và 1,0, top-p 0,95 | 404, 505, 606, 707, 808 |
| I. Câu ngắn | LLaDA, Dream | 24 câu ngắn của partner | 11 bản | 101, 202 |
| J. LLaDA Base | LLaDA Base | cả hai tập test | 11 bản | 404, 505 |
| K. Dev của hai bản Base | Dream Base, LLaDA Base | 50 câu dev | `openfirst`, `beta0`, LFstart2, Det, EGI, TLC, DAEDAL | 1 |
| L. Thời gian | LLaDA, Dream | 12 câu dev, 4 prompt dev | 11 bản, chạy một mình trên card | 1 |

Ở nhóm F, nhiệt độ của baseline đổi cả lúc lấy token lẫn lúc xếp hạng vị trí, như bản gốc của các bộ giải mã. (Dòng này thêm lúc 16:58 cùng ngày, vẫn chưa đọc điểm test nào.)

## 4. Đọc thế nào
Từng mô hình một. Khoảng tin cậy 95% từ 20.000 lần bootstrap theo câu, trung bình các seed trong từng câu trước. Chỉ so những câu có đủ ô ở cả hai bên.

- **B1, bảng chính của bài.** Tính lại T1–T7 trên năm seed, với baseline tự chạy. Báo cả bản hai seed (A30) lẫn năm seed. Chỉ viết "hơn" khi hai bản cùng chiều; nếu ngược chiều thì viết đúng như vậy.
- **B2, hiệu theo cặp** với từng baseline trong 10 baseline, có thêm p hiệu chỉnh Holm trong từng mô hình cho Recall@8 và SVP.
- **B3, Dream Base và LLaDA Base** đọc cùng tiêu chí T1–T7. Kết quả ra sao cũng báo.
- **D.** Luật của mọi token giữ nguyên, chỉ đổi bước ghi token đầu. Dự đoán: ghi càng muộn thì càng ít đáp án đúng khác nhau. Đạt nếu cận dưới của Recall@8(`when1`) − Recall@8(`when32`) > 0. Acc chỉ mô tả, không dự đoán.
- **E.** Dự đoán: làm phẳng token đầu cho thêm nhiều đáp án đúng khác nhau hơn làm phẳng ô thứ 2, 3, 4. Đạt nếu cận dưới của số nhóm `hot0` − `hot1`, `hot0` − `hot2`, `hot0` − `hot3` đều > 0.
- **F.** Đạt nếu không baseline nào, ở nhiệt độ nào đã chạy, có cả Acc lẫn Recall@8 trung bình bằng hoặc hơn OpenFirst. Các bản số mũ và độ phẳng khác chỉ để vẽ đường cong; bản chính không đổi dù bản khác cao hơn.
- **G.** Cho biết phần hơn của OpenFirst có phải nhờ gọi model nhiều lần hơn không: so Recall@8 và Acc với baseline có gấp đôi số chuỗi.
- **H.** Mô tả: ở cùng số lượt đúng, mô hình khuếch tán giải mã bằng Det cho ít đáp án đúng khác nhau hơn mô hình trái sang phải cùng họ tới đâu. Nếu không ít hơn thì ghi như vậy.
- **I.** Tuân thủ câu ngắn ≥ 0,85 và Rep4 < 0,02.
- Đường Recall@K với K từ 1 tới 40 tính từ các bản nháp độc lập đã có, không chạy thêm.

## 5. Lỗi và ô thiếu
Ô nào lỗi ba lần thì bỏ và liệt kê trong báo cáo. Mô hình nào không nạp được thì ghi "không chạy". Máy khác nhau (A30 và B200) cho số ngẫu nhiên khác nhau, nên không ghép cặp theo nhiễu, chỉ ghép theo câu và seed. Mã băm của mọi tệp trong gói nằm ở `SHA256SUMS`.

## 6. Thêm sau khi đã đọc một phần kết quả (24/12/2026, 17:24)
Lúc 17:15 tôi đọc kết quả câu hỏi đóng của lượt A30 (InfChat chưa xong). Các phần 1–5 ở trên giữ nguyên từng chữ (SHA-256 của bản khi đó: `a2f7e1886f6b1237`). Chỉ thêm một bảng mô tả vào báo cáo, tính từ dữ liệu mà lượt chạy vốn đã ghi, **không thêm hay bớt lượt chạy, bản, seed, tiêu chí nào**: bảng token đầu của mỗi mô hình đã chứa bao nhiêu đáp án đúng khác nhau, xác suất và phần tự chấm xếp đúng bao nhiêu cặp đúng–sai, và Acc cùng số đáp án mà bảng dự đoán cho ba luật của token đầu so với khi chạy thật. Trên A30, dự đoán cho `openfirst` là 63,8 / 1,89 (LLaDA) và 68,0 / 2,25 (Dream), chạy thật là 63,8 / 1,90 và 66,5 / 2,26. Dự đoán cho các bản đối chứng ghi ở `PREDICT_ABLATION.md` trước khi chúng chạy. Bảng này chỉ mô tả, không dùng để kết luận đạt hay không đạt.
