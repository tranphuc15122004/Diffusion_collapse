"""Development questions for the new law: the development split of QAMPARI (Amouyal et al., 2023), as released. Written before any model saw them for this purpose.
Left out: every question used by an earlier run (qampari/questions.jsonl), and every question that resembles a CoverageQA or QAMPARI test question (a tenth of either answer list shared, or half of the content words of the
question together with a shared named entity). The rest is cut into two halves by a hash of the id: A to choose, B to confirm, B is scored once.
questions_dev.jsonl goes to the GPU machine and holds id, half and question only. gold_dev.jsonl stays on this computer.
usage, from the project root: ~/bienkieu_env/bin/python experiments/reach_dev/pool/next/dev_set.py"""
import collections, hashlib, json, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'experiments/reach_dev/pool/next')
from experiments.reach_dev.pool.qampari.questions import answers, plain, opening
HERE = 'experiments/reach_dev/pool/next/'
STOP = set('a an the of in on at to for and or is are was were that which who whom whose what name one with by from as has have had been be it its their there this only provide answer without explanation punctuation give any some did do does'.split())
def flat(a):
    if isinstance(a, str): return [a]
    return [y for x in (a.values() if isinstance(a, dict) else a) for y in flat(x)]
words = lambda q: set(plain(q).split()) - STOP
dev = [json.loads(l) for l in open('data/raw/qampari/dev/dev_data.jsonl')]; test = [json.loads(l) for l in open('data/raw/qampari/test/test_data.jsonl')]
used = {json.loads(l)['id'] for l in open('experiments/reach_dev/pool/qampari/questions.jsonl')}
cov = [json.loads(l) for l in open('data/frozen/coverageqa.jsonl')]
T = [({plain(x) for x in flat(r['answers'])} - {''}, words(r['question'])) for r in cov] + [({plain(n) for g in answers(r['answer_list']) for n in g} - {''}, words(r['question_text'])) for r in test]
why, keep = collections.Counter(), []
for r in dev:
    g = answers(r['answer_list']); a = {plain(n) for x in g for n in x} - {''}; w = words(r['question_text'])
    if r['qid'] in used: why['used before'] += 1; continue
    if any(len({i for i, x in enumerate(g) if {*map(plain, x)} & b}) / len(g) > .1 or len(a & b) / max(1, len(b)) > .1 for b, _ in T): why['shares answers with a test question'] += 1; continue
    if any(len(w & v) / max(1, len(w | v)) >= .5 for _, v in T): why['worded like a test question'] += 1; continue
    keep.append(dict(id=r['qid'], kind=r['qid'].split('__')[1], half='A' if hashlib.sha256(r['qid'].encode()).digest()[0] % 2 == 0 else 'B', question=r['question_text'].strip(), answers=g, parts=opening(g)))
print(len(dev), 'released |', dict(why), '| left', len(keep), dict(collections.Counter(r['half'] for r in keep)), '| kinds', dict(collections.Counter(r['kind'] for r in keep)))
print('answers per question', [sorted(len(r['answers']) for r in keep)[int(q * (len(keep) - 1))] for q in (0, .25, .5, .75, 1)], '| words per accepted answer, median', sorted(len(plain(x[0]).split()) for r in keep for x in r['answers'])[sum(len(r['answers']) for r in keep) // 2])
open(HERE + 'gold_dev.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in keep)
open(HERE + 'questions_dev.jsonl', 'w').writelines(json.dumps({k: r[k] for k in ('id', 'half', 'question')}, ensure_ascii=False) + '\n' for r in keep)
