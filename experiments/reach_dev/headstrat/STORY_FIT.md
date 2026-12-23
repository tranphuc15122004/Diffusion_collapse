# HNR có khớp story của partner không? (2026-12-23)

Nguồn: docs/v3.4.3 `01`, `02`, `04`, `13`, `15` và bản thảo. Số bên dưới là phân tích lại dữ liệu đã có, thăm dò, không khóa trước.

**Kết luận: khớp câu hỏi chính (RQ1) và nối tiếp được RQ3; trái ba cam kết ở `04`. Dùng được nếu story thêm một cơ chế và nói rõ phạm vi.**

## Khớp: hai bước ứng với hai cơ chế
LFstart2 là RCD-05 của partner, thu sàn về vị trí trái nhất và bật từ bước 2.

| Lượt | LFstart2 − Det: Acc | ΔEH | HNR − LFstart2: Acc | ΔEH |
|---|---|---|---|---|
| LLaDA chat, 95 câu test | +0,69 [−2,11; +3,59] | +0,14 [+0,07; +0,22] | −2,99 [−5,13; −0,92] | +0,52 [+0,37; +0,68] |
| LLaDA chat, 50 câu | +4,06 [+0,06; +8,50] | +0,20 [+0,08; +0,34] | −2,81 [−5,38; −0,44] | +0,60 [+0,41; +0,82] |
| LLaDA few-shot, 50 câu, 6 seed | −2,83 [−7,04; +1,17] | +0,32 [+0,19; +0,45] | −2,67 [−5,17; −0,12] | +0,64 [+0,44; +0,84] |
| Dream few-shot, 50 câu, 6 seed | +1,62 [−3,21; +6,21] | +0,19 [+0,03; +0,36] | −1,08 [−3,38; +1,25] | +0,71 [+0,46; +0,98] |

- **Bước 1, thời điểm ghi (RQ3b).** LFstart2 thêm nhóm đúng ở cùng số lượt đúng trong cả 4 lượt, giữ luật token cục bộ. Qua ngưỡng A3 ở 2/4 lượt (hai lượt prompt chat).
- **Bước 2, token đầu (mới).** Hai lượt cùng đúng: cùng token đầu thì khác nhóm 0–0,3%, khác token đầu thì khác nhóm 90–98% (HNR). Với đáp án ngắn, điều này một phần là hiển nhiên.
- **Thứ tự là điều kiện (RQ3a).** HNR cần các lượt chốt token đầu ở bước khác nhau: cặp trùng bước 5% ở LFstart2, 71% ở EGI (test).

## Trái với cam kết của partner
1. `04` hỏi trong điều kiện **giữ phân phối lấy mẫu token**. HNR đổi luật token đầu: q·exp(−g·c/T).
2. `04` và bản thảo dùng **K lượt độc lập**. Tám lượt của HNR phụ thuộc nhau, nên công thức E[N(K)] không áp dụng; equal-hit chỉ còn là mô tả ở K = 8.
3. `04` đòi **bảo toàn accuracy**. HNR kém LFstart2 khoảng 1–3 điểm và trượt A3.

Ngoài ra: HNR không ra khỏi nucleus, nên chỉ phân bổ lại ngân sách; không được viết là "mở khóa" đáp án mô hình không sinh được. Chưa có InfChat, bộ câu ngắn, model base.
