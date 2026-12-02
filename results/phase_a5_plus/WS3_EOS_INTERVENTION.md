# WS-3: 3-Branch Same-Position Causal EOS Intervention (`Dream-7B-Instruct`, NF4+FP32, T4 `$0`)

Tại cùng trạng thái $x_t$ và cùng vị trí ứng viên EOS $i^*$: **Branch A** (`commit EOS`), **Branch B** (`keep MASK`), **Branch C** (`commit top non-EOS content`).

## 1. Per-Prompt Fork & Downstream Continuation (`K=4` matched NFE)

| Prompt | Step | `i*` | Content `C` | `#Mask<i*` | `ΔP_EOS (A-B)` | `ΔP_EOS (A-C)` | `ActLen (A -> C)` | `Trunc (A -> C)` | `Rep4 (A -> C)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `infchat_032` | 2 | 14 | `"` | 14 | +0.0861 | +0.1816 | 2.2 -> 15.0 | 1.00 -> 1.00 | 0.000 -> 0.000 |
| `infchat_035` | 2 | 14 | `.` | 14 | +0.0312 | +0.1819 | 11.5 -> 15.0 | 1.00 -> 1.00 | 0.000 -> 0.000 |
| `infchat_001` | 2 | 20 | `!` | 20 | +0.1055 | +0.1923 | 15.2 -> 21.0 | 0.75 -> 0.00 | 0.000 -> 0.000 |
| `infchat_017` | 7 | 105 | `.` | 100 | +0.3484 | +0.3870 | 11.8 -> 127.0 | 1.00 -> 0.00 | 0.000 -> 0.029 |
| `infchat_031` | 4 | 127 | `.` | 125 | +0.0196 | +0.0555 | 11.5 -> 128.0 | 1.00 -> 0.00 | 0.000 -> 0.000 |

## 2. Aggregate Prefix EOS Spillover by Distance `d = i* - j`

| Distance `i* - j` | `n_positions` | `Mean ΔP_EOS (A - B)` | `Mean ΔP_EOS (A - C)` |
| :--- | :---: | :---: | :---: |
| `1-4` | 20 | +0.4223 | +0.6678 |
| `5-16` | 56 | +0.1926 | +0.2522 |
| `17-64` | 100 | +0.2056 | +0.2562 |
| `>64` | 97 | +0.0130 | +0.0152 |
