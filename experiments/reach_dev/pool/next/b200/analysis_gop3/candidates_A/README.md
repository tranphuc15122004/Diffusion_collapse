# Candidate retention on QAMPARI development A

Run from the root of Diffusion_collapse after the gop3 files have been scored on A.

    PYTHONPATH=. python -W ignore experiments/reach_dev/pool/next/b200/analysis_gop3/candidates_A/replay_A.py

Inputs are gop/a1_*.jsonl and gop/a2_*.jsonl plus the development A answer groups for scoring. The analysis includes only questions on which X16 used its tree. The comparison reuses the recorded X16 stop and truncates the search to the specified row count. No search is extended and no new judge outputs are simulated. Log probabilities in the input were rounded. The original top 16 recovered the same credited groups as the stored list on every included question.

Each row in candidate_A.csv describes one model and one candidate pool. A plan of 96/24 limits search to 96 new rows and retains at most 24 candidates. The all_before_cut row includes every finished answer seen by the X16 stop. Labels are used only for measurement.

- n counts questions. answers sums distinct credited groups within each question. hit and multi count questions with at least one and at least two credited groups.
- gain and loss count groups gained or lost relative to X16, paired within question.
- oracle_R8 is the question average of 100 times min(8, number of credited groups present) divided by the reference group count. It assumes perfect selection without repetition. This is a ceiling, not sampled performance.
- rows_search_plus_single averages search rows plus one proposed individual check per candidate. It excludes routing, list checks, padding and hardware effects. more_rows counts questions where this cost exceeds X16. No new model or clock measurements were made.

This is exploratory. B was already used to confirm X16 and cannot confirm a new design. The current test package is unchanged.
