# HNR gắn vào TLC10 và EGI

Thiết kế khóa: `PREREG_HOSTS.md`. LLaDA, 50 câu, seed 2626, 2727, 2828, 2929, A30, 1.000/1.000 ô. Bảng: `hosts_final.txt`.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| TLC10 + HNR | 59,88 | 11,25 | 2,14 |
| TLC10 | 61,69 | 8,16 | 1,56 |
| EGI + HNR | 52,25 | 7,67 | 1,56 |
| EGI | 51,88 | 7,46 | 1,54 |
| Det | 68,75 | 6,58 | 1,21 |

- P1 ĐẠT: TLC10 + HNR − TLC10: Recall +3,09 [+1,94; +4,49], EH +0,53 [+0,35; +0,72], Acc −1,81 [−4,13; +0,50]. Val: Recall +3,89 [+1,59; +6,95].
- P2 TRƯỢT: EGI + HNR − EGI: Recall +0,21 [−0,32; +0,75], EH −0,02, Acc +0,38.

Vì sao trượt trên EGI (kiểm tra sau khi thấy kết quả, chỉ là mô tả): lượt "mù" = chốt token đầu khi chưa lượt nào chốt trước đó. EGI + HNR: 83 % lượt mù, 88 % cặp
chốt cùng bước. TLC10 + HNR: 13 % và 5 %. lf_hnr: 15 % và 5 %. HNR (predict=False) chỉ đẩy khỏi token đã chốt ở bước TRƯỚC, nên cần các lượt chốt lệch bước nhau.
Đây là điều kiện áp dụng của method, phải ghi trong bài. Bản có dây chuyền trong bước cho EGI chưa thử.
