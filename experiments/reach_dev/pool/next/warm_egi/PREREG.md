# Phép kiểm trên bản nháp EGI, chốt ngày 31/12/2026 trước khi chạy

Bổ sung cho `b200_prefix_t1`, theo kế hoạch bản 3 của đồng tác giả. Chốt khi chưa nhận kết quả nào của gói đó. PREREG của gói đó ghi là bỏ phần này; tác giả quyết định chạy lại cho đủ kế hoạch, chỉ bỏ SCOUT.

- Bản nháp: EGI gốc (`egi_paper`) đã có, 496 câu QAMPARI (seed 909, 1010) và 95 câu CoverageQA (seed 404 đến 808), LLaDA và Dream: 2.934 bộ tám bản. Phép kiểm: đúng hàm đã dùng cho Prefix và Prefix ở nhiệt độ 1.
- Ba cách nộp mỗi bộ: giữ nguyên, rút lại đều, rút lại theo odds; kỳ vọng tính chính xác.
- Báo: rút theo odds trừ rút đều, rút đều trừ giữ nguyên, TWIG trừ EGI + phép kiểm. Khoảng 95%, chỉ mô tả. Hai so sánh chính và khoảng 97,5% của chúng không đổi.

Kết quả ra sao cũng báo, kể cả khi bất lợi cho TWIG.
