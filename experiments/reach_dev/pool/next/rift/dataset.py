"""Local only. Construct the fixed complementary QAMPARI stratum without looking at results."""
import hashlib
import json
from pathlib import Path
from experiments.reach_dev.pool.qampari.questions import RAW, answers, plain
from experiments.reach_dev.pool.lfcode.run_night import load
from .plan import read
N = Path('experiments/reach_dev/pool/next')
def datasets():
    dev = [r for r in read(N/'gold_dev.jsonl') if r['half']=='A']
    prior = read(N/'questions_dev.jsonl')+read(N.parent/'qampari/questions.jsonl')
    ids = {r['id'] for r in prior}
    names = {plain(r['question']) for r in prior}
    path = Path('data/raw/qampari/test/test_data.jsonl')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=RAW['test']:
        raise ValueError('unexpected QAMPARI file')
    q = [dict(id=r['qid'],question=r['question_text'].strip(),answers=answers(r['answer_list']))
         for r in read(path) if r['qid'] not in ids and plain(r['question_text']) not in names]
    d = dict(A=dev,open=read(N/'open_dev.jsonl'),Q=q,covtest=list(load('covtest')),inftest=list(load('inftest')))
    assert not {r['id'] for r in d['open']} & {r['id'] for r in d['inftest']}
    assert all(len(x)==len({r['id'] for r in x}) for x in d.values())
    assert all(r['answers'] for r in q)
    return d
def prompts():
    return {k:[{'id':r['id'],field:r[field]} for r in v for field in ['query' if k in ('open','inftest') else 'question']]
            for k,v in datasets().items()}
if __name__=='__main__':
    from collections import Counter
    d=prompts()
    print({k:len(v) for k,v in d.items()},Counter(x['id'].split('__')[1] for x in d['Q']))
