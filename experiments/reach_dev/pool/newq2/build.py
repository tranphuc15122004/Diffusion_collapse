"""Second set of closed-set questions (questions.txt), written 2026-12-23 before any model saw them, to test LFstart2's extension once. Same format, aliases and matcher as pool/newq.
Drops a question whose answer set nearly equals one in CoverageQA or in the first new set (Jaccard >= .7 on normalised names); only the count is printed. usage: python experiments/reach_dev/pool/newq2/build.py"""
import collections, json, sys, unicodedata
from pathlib import Path
sys.path.insert(0, '.')
HERE = Path(__file__).parent
exec((HERE.parent / 'newq/build.py').read_text().split("Q = '''")[0])  # TAIL, ALIAS, normalize_text
plain = lambda s: ''.join(c for c in unicodedata.normalize('NFD', s) if not unicodedata.combining(c))
norm = lambda groups: {normalize_text(g[0]) for g in groups}
old = [json.loads(l) for f in ('data/frozen/coverageqa.jsonl', HERE.parent / 'newq/newq.jsonl') for l in open(f)]
known, asked, rows, dropped = [norm(r['answers']) for r in old], {normalize_text(r['question']) for r in old}, [], []
for i, line in enumerate((HERE / 'questions.txt').read_text().strip().split('\n')):
    cat, q, gold = line.split('|')
    groups = [ALIAS.get(g) or g.split('/') for g in (x.strip() for x in gold.split(';'))]
    groups = [g + [plain(a) for a in g if plain(a) not in g] for g in groups]  # names also count when written without accents
    groups.sort(key=lambda g: -max(len(a) for a in g))  # the matcher returns the first hit: longer names first
    s = norm(groups)
    assert len(s) == len(groups) >= 6, (q, len(groups))
    q = f'{q}.{TAIL}'
    if normalize_text(q) in asked or max(len(s & k) / len(s | k) for k in known) >= .7:
        dropped.append(i)
        continue
    rows.append(dict(id=f'newr_{i:03d}', dataset='coverageqa', question=q, category=cat, in_105_core=False, answers=groups, num_answer_groups=len(groups)))
assert len({r['question'] for r in rows}) == len(rows)
(HERE / 'newq2.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
print(len(rows), 'questions,', len(dropped), 'dropped as near-duplicates', dict(collections.Counter(r['category'] for r in rows)), 'gold size median', sorted(len(r['answers']) for r in rows)[len(rows) // 2])
