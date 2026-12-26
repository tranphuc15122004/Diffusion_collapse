# NoveltyBench Calibration — BGE-M3 Clustering vs Human Partitions (Group A4)

- Prompts: `100` × 8 human generations (`results/option_a_calibration/cache/humans.jsonl`)
- Embedding: `BAAI/bge-m3` (`last_hidden_state[:, 0]`, `max_length=512`, L2-normalized, matching `b200_report.similar`)
- Device: `cuda`

| Method | ARI ↑ | NMI ↑ | Spearman(count) ↑ | Pearson(count) ↑ | MAE(count) ↓ | Mean pred / gold |
|---|---:|---:|---:|---:|---:|---:|
| bge_m3_greedy_0.75 | 0.584 | 0.914 | 0.485 | 0.591 | 0.88 | 6.88 / 6.58 |
| bge_m3_cc_0.75 | 0.575 | 0.902 | 0.488 | 0.596 | 0.93 | 6.79 / 6.58 |
| bge_m3_greedy_0.80 | 0.639 | 0.946 | 0.454 | 0.606 | 0.77 | 7.15 / 6.58 |
| bge_m3_cc_0.80 | 0.615 | 0.925 | 0.456 | 0.619 | 0.79 | 7.11 / 6.58 |
| **bge_m3_greedy_0.85** | 0.635 | 0.945 | 0.462 | 0.607 | 0.79 | 7.25 / 6.58 |
| bge_m3_cc_0.85 | 0.620 | 0.927 | 0.457 | 0.614 | 0.80 | 7.20 / 6.58 |
| bge_m3_greedy_0.90 | 0.622 | 0.939 | 0.411 | 0.520 | 0.90 | 7.38 / 6.58 |
| bge_m3_cc_0.90 | 0.625 | 0.941 | 0.411 | 0.531 | 0.89 | 7.37 / 6.58 |
| ref_deberta_nb_0102 | 0.271 | 0.396 | 0.080 | 0.144 | 3.56 | 3.02 / 6.58 |
| ref_deberta_nb_0500 | 0.548 | 0.930 | 0.428 | 0.531 | 1.03 | 7.61 / 6.58 |
| ref_deberta_nli_060 | 0.556 | 0.922 | 0.461 | 0.523 | 0.95 | 7.05 / 6.58 |
| ref_deberta_nli_070 | 0.568 | 0.926 | 0.453 | 0.524 | 0.94 | 7.10 / 6.58 |
| ref_mistral_listwise | 0.237 | 0.830 | 0.413 | 0.474 | 1.23 | 6.40 / 6.50 |
| ref_mistral_pairwise | 0.450 | 0.865 | 0.410 | 0.467 | 1.21 | 6.27 / 6.58 |
