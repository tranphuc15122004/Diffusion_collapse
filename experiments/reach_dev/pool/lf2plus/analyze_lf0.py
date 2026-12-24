"""PREREG_LF0.md analysis on the merged file (concatenated .jsonl.gz of the lf2plus and lf0 runs of the same prompt). usage: analyze_lf0.py merged.jsonl.gz cells"""
from pathlib import Path
exec(Path(__file__).with_name('analyze.py').read_text().split('PAIRS = [')[0])
P = [(a, b) for a, b in (('lf0_vs', 'lfstart2'), ('lf0_vs', 'lf0_ss'), ('lf0_vs', 'tlc_off32'), ('lf0_vs', 'lf_vs'), ('lf0_vs', 'egi_paper'), ('lf0_vs', 'm3'), ('lf0_vs', 'det'), ('lf0', 'lfstart2'), ('lf0_ss', 'lf0'),
                         ('lf_vs', 'egi_paper'), ('lfstart2', 'egi_paper')) if a in arms and b in arms]
for lab, ids in (('all', qs), ('dev', [q for q in qs if split[q] == 'dev_touched']), ('val', [q for q in qs if split[q] == 'val_unseen'])):
    print(f'== {lab}, {len(ids)} questions')
    for a, b in P if lab == 'all' else P[:5]:
        print(f'{a:9s}- {b:10s}', ' | '.join(f'{n} {show(diff(a, b, n, ids))}' for n in ('acc', 'recall', 'groups', 'equal-hit')))
d = lambda a, b, n: diff(a, b, n, qs)
print('E1', d('lf0_vs', 'lfstart2', 'recall')[1] > 0 and d('lf0_vs', 'lfstart2', 'acc')[0] >= -2, '| E2', d('lf0_vs', 'lf0_ss', 'acc')[1] > 0 and d('lf0_vs', 'lf0_ss', 'groups')[0] >= -.1,
      '| E3', d('lf0_vs', 'tlc_off32', 'recall')[1] > 0 and d('lf0_vs', 'tlc_off32', 'acc')[0] >= -2, '| E4', d('lf0_vs', 'lf_vs', 'groups')[1] > 0 and d('lf0_vs', 'lf_vs', 'acc')[0] >= -2,
      '| E5', d('lf0_vs', 'egi_paper', 'acc')[1] > 0 and d('lf0_vs', 'egi_paper', 'recall')[0] >= 0 if 'egi_paper' in arms else 'no EGI in this file')
