# Lượt ghi log + phát lại luật token đầu: kết quả (22/12/2026)

Thiết kế: `PREREG_LOGGING.md`. A30 GPU2, 50 câu × seed 1414/1515, 5 nhánh iid cùng nhiễu, 500 ô. Log hợp lệ 500/500
(bước chốt khớp, token đầu luôn trong top-128). Ở 126 ô top-128 phủ < 90% xác suất gốc, nên các dòng T ≥ 0,775 bị cắt đuôi.
Số đầy đủ: `replay.txt`.

## Quan sát trực tiếp (không phát lại)

| Nhánh | Acc % | Recall@8 | Nhóm/câu | Bước mở vị trí 0 |
|---|---:|---:|---:|---:|
| Det | 68,75 | 7,05 | 1,24 | 31,7 |
| prefix17 | 65,25 | 8,16 | 1,53 | 24,0 |
| LFstart2 | 67,50 | 8,60 | 1,59 | 17,2 |
| TLC10 | 63,62 | 8,55 | 1,62 | 19,1 |
| EGI | 51,25 | 7,18 | 1,47 | 9,0 |

prefix17 (đề xuất Gemini neon) kém LFstart2 cả accuracy lẫn nhóm: giả thuyết khóa tiền tố kéo accuracy lên bị bác.

## Phát lại (72 biến thể khóa trước)

0/72 qua cổng (≥ 1,80 nhóm và Acc − Det ≥ −1,5). Hiệu chỉnh: phát lại iid T=0,6 trên LFstart2 cho 64,62 % / 1,515 nhóm,
quan sát 67,50 % / 1,59, tức phát lại bi quan khoảng −2,9 điểm và −0,075 nhóm (token đầu chưa thấy tính là sai).
- Đổi nhiệt độ token đầu trượt dọc một biên: LFstart2 jitter T=0,5 / 0,6 / 0,775 / 1,0 → nhóm 1,47 / 1,58 / 1,75 / 1,86,
  accuracy (phát lại) 65,4 / 64,6 / 62,7 / 58,5. Không điểm nào vừa ≥ 1,80 nhóm vừa giữ accuracy.
- Jitter so với iid ở cùng luật: +0,04 đến +0,18 nhóm, accuracy không đổi, ở mọi nhiệt độ và cả hai lịch.
- Độ lệch chung (shared) nhỉnh hơn jitter khoảng +0,03–0,07 nhóm nhưng mất bảo đảm; thứ tự từ vựng gần như không đổi gì.

Kết luận: đúng như dự báo của báo cáo, không có nhiệt độ token đầu toàn cục nào đạt cả ba mốc. Thành phần đứng vững vẫn là
phân tầng (đa dạng miễn phí ở cùng luật). Không chạy xác nhận đầy đủ cho biến thể nào.
