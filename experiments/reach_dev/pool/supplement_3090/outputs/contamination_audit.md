# Contamination & Overlap Audit (Group A2)

Dataset sizes: `newq2_dev120`=120, `covtest`=95, `newq2_rest63`=63, `dev50`=50, `shared_prefix`=40.
Flag thresholds: alias Jaccard >= `0.4`, content-token question Jaccard >= `0.65`, or exact normalized question.

## newq2_dev120 vs covtest — 3 flagged pair(s)

| id_a | id_b | alias_jac | q_jac | groups_a matched | q_a | q_b |
|---|---|---:|---:|---:|---|---|
| `newr_092` | `covqa_016` | 0.500 | 0.571 | 18/18 | Name a chemical element in period 4 of the periodic table. | Name a chemical element that is part of period 4. |
| `newr_029` | `covqa_057` | 0.421 | 0.167 | 16/22 | Name a country whose currency is called the franc. | Name a country that is a member of AFRISTAT. |
| `newr_029` | `covqa_128` | 0.417 | 0.125 | 20/22 | Name a country whose currency is called the franc. | Please name a country whose official language is French. |

## newq2_rest63 vs newq2_dev120 — 37 flagged pair(s)

| id_a | id_b | alias_jac | q_jac | groups_a matched | q_a | q_b |
|---|---|---:|---:|---:|---|---|
| `newr_010` | `newr_026` | 0.538 | 0.111 | 5/9 | Name a country that shares a land border with Serbia. | Name a country that was part of the former Yugoslavia. |
| `newr_023` | `newr_020` | 0.500 | 0.100 | 6/12 | Name a country that was a founding member of NATO in 1949. | Name a country that has a coastline on the North Sea. |
| `newr_006` | `newr_012` | 0.375 | 0.667 | 3/8 | Name a country that shares a land border with Tanzania. | Name a country that shares a land border with Zambia. |
| `newr_001` | `newr_000` | 0.154 | 0.667 | 2/7 | Name a country that shares a land border with Hungary. | Name a country that shares a land border with Poland. |
| `newr_002` | `newr_003` | 0.133 | 0.667 | 2/7 | Name a country that shares a land border with Iran. | Name a country that shares a land border with India. |
| `newr_011` | `newr_000` | 0.053 | 0.667 | 1/11 | Name a country that shares a land border with France. | Name a country that shares a land border with Poland. |
| `newr_082` | `newr_079` | 0.000 | 0.818 | 0/11 | Name a person who has served as Prime Minister of Italy since 2000. | Name a person who has served as Prime Minister of Japan since 2000. |
| `newr_011` | `newr_003` | 0.000 | 0.667 | 0/11 | Name a country that shares a land border with France. | Name a country that shares a land border with India. |
| `newr_011` | `newr_007` | 0.000 | 0.667 | 0/11 | Name a country that shares a land border with France. | Name a country that shares a land border with Niger. |
| `newr_011` | `newr_009` | 0.000 | 0.667 | 0/11 | Name a country that shares a land border with France. | Name a country that shares a land border with Sudan. |
| `newr_011` | `newr_012` | 0.000 | 0.667 | 0/11 | Name a country that shares a land border with France. | Name a country that shares a land border with Zambia. |
| `newr_011` | `newr_008` | 0.000 | 0.667 | 0/11 | Name a country that shares a land border with France. | Name a country that shares a land border with Mali. |
| `newr_082` | `newr_078` | 0.000 | 0.667 | 0/11 | Name a person who has served as Prime Minister of Italy since 2000. | Name a person who has served as Prime Minister of Australia since 1970. |
| `newr_082` | `newr_077` | 0.000 | 0.667 | 0/11 | Name a person who has served as Prime Minister of Italy since 2000. | Name a person who has served as Prime Minister of Canada since 1960. |
| `newr_047` | `newr_046` | 0.000 | 0.667 | 0/8 | Name a U.S. state whose name begins with the letter N. | Name a U.S. state whose name begins with the letter M. |
| `newr_010` | `newr_003` | 0.000 | 0.667 | 0/9 | Name a country that shares a land border with Serbia. | Name a country that shares a land border with India. |
| `newr_010` | `newr_007` | 0.000 | 0.667 | 0/9 | Name a country that shares a land border with Serbia. | Name a country that shares a land border with Niger. |
| `newr_010` | `newr_009` | 0.000 | 0.667 | 0/9 | Name a country that shares a land border with Serbia. | Name a country that shares a land border with Sudan. |
| `newr_010` | `newr_012` | 0.000 | 0.667 | 0/9 | Name a country that shares a land border with Serbia. | Name a country that shares a land border with Zambia. |
| `newr_010` | `newr_008` | 0.000 | 0.667 | 0/9 | Name a country that shares a land border with Serbia. | Name a country that shares a land border with Mali. |
| `newr_010` | `newr_000` | 0.000 | 0.667 | 0/9 | Name a country that shares a land border with Serbia. | Name a country that shares a land border with Poland. |
| `newr_002` | `newr_007` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Iran. | Name a country that shares a land border with Niger. |
| `newr_002` | `newr_009` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Iran. | Name a country that shares a land border with Sudan. |
| `newr_002` | `newr_012` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Iran. | Name a country that shares a land border with Zambia. |
| `newr_002` | `newr_008` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Iran. | Name a country that shares a land border with Mali. |
| `newr_002` | `newr_000` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Iran. | Name a country that shares a land border with Poland. |
| `newr_006` | `newr_003` | 0.000 | 0.667 | 0/8 | Name a country that shares a land border with Tanzania. | Name a country that shares a land border with India. |
| `newr_006` | `newr_007` | 0.000 | 0.667 | 0/8 | Name a country that shares a land border with Tanzania. | Name a country that shares a land border with Niger. |
| `newr_006` | `newr_009` | 0.000 | 0.667 | 0/8 | Name a country that shares a land border with Tanzania. | Name a country that shares a land border with Sudan. |
| `newr_006` | `newr_008` | 0.000 | 0.667 | 0/8 | Name a country that shares a land border with Tanzania. | Name a country that shares a land border with Mali. |
| `newr_006` | `newr_000` | 0.000 | 0.667 | 0/8 | Name a country that shares a land border with Tanzania. | Name a country that shares a land border with Poland. |
| `newr_015` | `newr_014` | 0.000 | 0.667 | 0/18 | Name a country that the Tropic of Cancer passes through. | Name a country that the Tropic of Capricorn passes through. |
| `newr_001` | `newr_003` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Hungary. | Name a country that shares a land border with India. |
| `newr_001` | `newr_007` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Hungary. | Name a country that shares a land border with Niger. |
| `newr_001` | `newr_009` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Hungary. | Name a country that shares a land border with Sudan. |
| `newr_001` | `newr_012` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Hungary. | Name a country that shares a land border with Zambia. |
| `newr_001` | `newr_008` | 0.000 | 0.667 | 0/7 | Name a country that shares a land border with Hungary. | Name a country that shares a land border with Mali. |

## newq2_rest63 vs covtest — 1 flagged pair(s)

| id_a | id_b | alias_jac | q_jac | groups_a matched | q_a | q_b |
|---|---|---:|---:|---:|---|---|
| `newr_023` | `covqa_069` | 0.400 | 0.200 | 11/12 | Name a country that was a founding member of NATO in 1949. | Name a country that is a member of the Movement Coordination Centre Europe. |

## newq2_rest63 vs dev50 — 1 flagged pair(s)

| id_a | id_b | alias_jac | q_jac | groups_a matched | q_a | q_b |
|---|---|---:|---:|---:|---|---|
| `newr_023` | `covqa_058` | 0.400 | 0.500 | 11/12 | Name a country that was a founding member of NATO in 1949. | Name a country that is a member of NATO. |

## newq2_dev120 vs dev50 — 1 flagged pair(s)

| id_a | id_b | alias_jac | q_jac | groups_a matched | q_a | q_b |
|---|---|---:|---:|---:|---|---|
| `newr_029` | `covqa_083` | 0.476 | 0.125 | 19/22 | Name a country whose currency is called the franc. | Name a country where French is an official language. |

## shared_prefix vs covtest — 0 flagged pair(s)

No overlapping pairs detected.

## shared_prefix vs newq2_rest63 — 1 flagged pair(s)

| id_a | id_b | alias_jac | q_jac | groups_a matched | q_a | q_b |
|---|---|---:|---:|---:|---|---|
| `sp_01` | `newr_047` | 0.500 | 0.250 | 4/4 | Name a US state whose name starts with the word New. | Name a U.S. state whose name begins with the letter N. |

## shared_prefix vs dev50 — 0 flagged pair(s)

No overlapping pairs detected.

