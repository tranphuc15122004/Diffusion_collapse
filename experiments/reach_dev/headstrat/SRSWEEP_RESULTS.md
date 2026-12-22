# Quét λ của Self-Repulsion trên Det: phép so KHÔNG trả lời được câu hỏi

Thiết kế khóa: `PREREG_SRSWEEP.md`. LLaDA, seed 4141–4444, A30, 1.000/1.000 ô. Bảng: `sweep_final.txt`.

| Nhánh | Acc | Recall@8 | Nhóm đúng |
|---|---:|---:|---:|
| lf_hnr | 63,19 | 11,50 | 2,30 |
| Self-Repulsion λ = 1 | 68,69 | 6,24 | 1,16 |
| λ = 4 | 68,69 | 6,26 | 1,17 |
| λ = 16 | 58,25 | 9,00 | 1,81 |
| Det | 68,69 | 6,24 | 1,16 |

Theo tiêu chí đã khóa, không λ nào vượt lf_hnr ở cả Acc lẫn Recall. NHƯNG kết luận đó gần như rỗng:
- Trên Det, 76.800/76.800 token chốt trong 24 bước đầu là token kết thúc 126081. Self-Repulsion chỉ phạt trong đúng 24 bước đó, còn token đầu chốt sau.
- λ = 1 trùng Det 200/200 ô, λ = 4 trùng 190/200 ô. λ lớn thì đẩy token kết thúc đi, tức là làm hỏng phần đệm trước khi đa dạng hóa câu trả lời.

Hệ quả: các con số "HNR hơn Self-Repulsion 12–20 điểm accuracy" trước đây (nền Det, câu trả lời ngắn, 64 token) nói về Self-Repulsion trong một thiết lập bất lợi cho nó.
KHÔNG dùng làm luận điểm chính cho tới khi có `PREREG_SRFAIR.md` (cùng nền LFstart2, có bản không phạt token kết thúc).
