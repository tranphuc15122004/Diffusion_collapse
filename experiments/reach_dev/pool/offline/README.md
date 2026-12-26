# Phân tích offline cho pool

Các script nhỏ dùng để sàng ý tưởng trước khi tốn GPU. Chúng chỉ đọc hoặc phát lại các lượt sinh đã lưu của LLaDA trên câu dev/val, không đọc `test_unseen`. Đây là mã thăm dò: kết quả dùng để chọn hướng, không dùng để kết luận trong bài.

**Chạy lại cần dữ liệu từng câu, chỉ có ở máy bên mình** (`headstrat/cells`, `headstrat/headlog`, `colab_runs`, `pool/verify/*.json`, `pool/wall/wall.npz`). Trừ các script ghi đường dẫn từ gốc dự án (`m3vs.py`, `m3wall.py`, `order_only.py`, `headtest.py`, `parity.py`), hãy chạy ngay trong thư mục này vì chúng gọi nhau bằng đường dẫn tương đối. `feat.py` chạy trước, nó tạo `rows.pkl`; `wall.py` và `wall2.py` tạo `wall.pkl`, `walllaw.pkl`. `verreplay.py`, `verctl.py` và `maskan.py` đọc `verify.json`, `mask_probe.json` ngay tại đây, nên chép hai tệp đó từ `../verify/` sang trước.

Kết quả nằm trong ghi chú: [06 kiểm tiền đề](<../../research_notes/Pool method mới cho dLLM/06_offline_premise_tests.md>), [07 tường stop và M3](<../../research_notes/Pool method mới cho dLLM/07_wall_and_m3.md>), [08 kết quả về sau](<../../research_notes/Pool method mới cho dLLM/08_results_after_notes.md>).

## Có tín hiệu nào tách token đầu đúng khỏi token đầu sai không (ghi chú 06, mục 2–4 và 6)
| Script | Việc |
|---|---|
| `feat.py` | Bảng gốc: mỗi dòng là một cặp (câu, token đầu), kèm các tín hiệu không cần nhãn và tỉ lệ đúng |
| `auc.py` | AUC trong từng câu của từng tín hiệu |
| `qlevel.py` | Ở mức câu: đặc điểm nào báo trước rằng các token đầu ngoài mode đáng tin |
| `ceiling2.py` | Bộ kiểm phải tốt tới đâu thì mới thoát khỏi đường đánh đổi |
| `gates.py`, `know.py` | Cổng tương đối, cổng tuyệt đối, cổng theo độ hiểu biết, và cổng dùng nhãn làm trần |
| `cands.py` | Lập danh sách ứng viên để đưa cho mô hình tự chấm |

## Lúc mở token đầu (ghi chú 06, mục 1 và 5; ghi chú 07, mục 3)
| Script | Việc |
|---|---|
| `clock.py` | Trên đường đi của Det, chỉ đổi bước mở token đầu |
| `hosts.py` | HNR phát lại trên năm lịch: Det, prefix17, TLC10, EGI, LFstart2 |
| `drift.py` | Luật token đầu có giữ nguyên trung bình khi đổi thứ tự không |
| `collapse_when.py` | Luật token đầu co lại ở bước nào, ngay sau khi ghi token gì |

## Tường stop (ghi chú 07, mục 1, 2 và 4)
| Script | Việc |
|---|---|
| `wall.py`, `walltime.py` | Entropy của token đầu theo khoảng cách tới stop gần nhất, so với theo bước |
| `wall2.py`, `wallsig.py` | Tường stop bỏ đi token đầu nào; sống sót gần tường có báo đúng không |
| `wall3.py`, `canvas_len.py` | Trộn nhiều khoảng cách, hoặc nhiều độ dài canvas, giữa các bản nháp |
| `wallan.py` | Đọc kết quả của [PREREG_WALL](../wall/PREREG_WALL.md) |
| `m3wall.py` | M3 và các lịch khác ghi token đầu cách stop bao xa |

## Mô hình tự chấm (ghi chú 08; [PREREG_VERIFY](../verify/PREREG_VERIFY.md), [PREREG_VERDICT](../m3plus/PREREG_VERDICT.md))
| Script | Việc |
|---|---|
| `veran.py`, `maskan.py` | AUC của các cách hỏi; ô che phía sau token đầu có cần không |
| `verreplay.py`, `verctl.py` | Nhân điểm tự chấm vào luật token đầu; đối chứng là làm phẳng đơn thuần và điểm tự chấm bị xáo trộn |
| `vd_extra.py`, `vd_mech.py` | Đọc lượt chạy thật M3 + tự chấm |

## M3 và LFstart2
| Script | Việc |
|---|---|
| `m3an.py`, `m3vs.py` | M3 sửa thứ tự ([PREREG_M3PLUS](../m3plus/PREREG_M3PLUS.md)); M3 so với các luật chỉ đổi thứ tự |
| `headtest.py`, `parity.py` | Kiểm mã: đúng xác suất tính tay, và tắt phần thêm thì trùng M3 |
| `lf2_check.py`, `order_only.py` | LFstart2 so với Det, TLC, EGI; chỉ đổi thứ tự có tăng độ phủ ở cùng số lượt đúng không |
| `lf2_combo.py`, `lf2_early.py` | LFstart2 + tự chấm; mở token đầu ở bước 0 ([PREREG_LF2](../lf2plus/PREREG_LF2.md), [PREREG_LF0](../lf2plus/PREREG_LF0.md)) |

## `order_theory/`: số liệu của [ghi chú 01](<../../research_notes/Pool method mới cho dLLM/01_dllm_diversity_new.md>)
| Script | Việc |
|---|---|
| `toy.py` | Tính chính xác trên canvas nhỏ: xác suất một chuỗi thay đổi ra sao theo thứ tự ghi |
| `heads.py`, `curve.py` | Luật token đầu nếu mở ở từng bước; khoảng cách Jensen khi trộn thứ tự |
| `gap.py`, `eq.py` | Mở token đầu ngay khi có stop ở gần; so ở cùng độ chính xác |
| `length.py`, `length2.py` | Đa dạng về độ dài so với đa dạng về token đầu |
| `trunk.py` | Bao nhiêu bước mà tám bản nháp còn trùng canvas |
