"""Gives the 201 questions whose accepted answers part at token 1 the same kind of passages that their 201 partners already have, so that both halves of a pair can be read with passages.
The rule is the one of scout_batch/prepare.py, unchanged: the first published proof of each accepted answer, at most five answers, chosen by a hash of question and answer. Source: the released training file of QAMPARI.
usage (root of the repository): PYTHONPATH=. python -m experiments.reach_dev.pool.scout_run.passages train_data.jsonl      writes early.jsonl"""
import hashlib, json, sys
from pathlib import Path
from experiments.reach_dev.pool.qampari.questions import answers, plain
from experiments.reach_dev.pool.scout_batch import plan

SHA = '8a21bca2c7810a3f7ea147d40d637bac082e2b91b4b974e927d988b135db7cdf'  # train_data.jsonl, as in scout_batch/prepare.py


def passages(r, i, groups):
    names, proofs = {plain(t): j for j, g in enumerate(groups) for t in g}, {}
    for x in r['answer_list']:
        j = names.get(plain(x['answer_text']))
        for p in x.get('proof', []):
            if j is not None and p.get('proof_text', '').strip():
                proofs.setdefault(j, dict(group=j, pid=p['pid'], text=p['proof_text'].strip()))
    return sorted(proofs.values(), key=lambda x: hashlib.sha256(f"{i}|{x['group']}|proof".encode()).hexdigest())[:5]


def main(path):
    want, h, out, same = {i: r for i, r in plan.items().items() if r.get('pair') and r['split'] == 'main'}, hashlib.sha256(), [], 0
    with open(path, 'rb') as f:
        for line in f:
            h.update(line)
            i = line[line.index(b'"qid"'):][:200].split(b'"')[3].decode()
            if i not in want:
                continue
            r, item = json.loads(line), want[i]
            groups = answers(r['answer_list'])
            assert groups == item['answers'] and r['question_text'] == item['question'], i
            docs = passages(r, i, groups)
            if 'evidence' in item:
                assert docs == item['evidence'], i
                same += 1
            else:
                assert len(docs) == 5, i
                out.append(dict(id=i, evidence=docs))
    assert h.hexdigest() == SHA and same == len(out) == 201
    out.sort(key=lambda r: int(want[r['id']]['pair']))
    Path(__file__).with_name('early.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf-8')
    print(f'{same} questions of the late half: passages identical to items.jsonl. {len(out)} questions of the early half written.')


if __name__ == '__main__':
    main(sys.argv[1])
