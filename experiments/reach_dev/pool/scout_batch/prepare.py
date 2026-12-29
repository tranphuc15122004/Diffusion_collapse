"""Build the small evaluation payload from public releases in the source directory."""
import csv, json, hashlib, sys
from pathlib import Path
from experiments.reach_dev.pool.qampari.questions import answers,plain
from experiments.reach_dev.pool.qampari.joint import FIRST
from experiments.reach_dev.pool.qampari.plan import SHARED,questions
D=Path(__file__).parent
def dump(path,rows):
    path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
def main(folder):
    S=Path(folder)
    manifest=list(csv.DictReader((D/'manifest.csv').open(encoding='utf-8-sig')))
    chosen={r['id']:r for r in manifest}
    assert len(chosen)==922
    found={}
    for fname,digest in [('train_data','8a21bca2c7810a3f7ea147d40d637bac082e2b91b4b974e927d988b135db7cdf'),('quest','bde8a4f02bcf74d181af7e0659509f70517f9cc6922c014fbaf186f2a498d318')]:
        h=hashlib.sha256()
        for idx,line in enumerate((S/(fname+'.jsonl')).open('rb')):
            h.update(line)
            r=json.loads(line)
            i=r.get('qid','quest_'+str(idx))
            if i not in chosen: continue
            m=chosen[i]
            entries=r.get('answer_list') or [dict(answer_text=x,aliases=[]) for x in r['docs']]
            a=answers(entries)
            assert len(a)==int(m['G']) and (r.get('question_text') or r['query'])==m['question']
            row={**m,'answers':a}
            if m['split']=='main' and m['pair'] and int(m['word'])>1:
                ns={plain(t):j for j,g in enumerate(a) for t in g}
                proofs={}
                for ent in entries:
                    j=ns.get(plain(ent['answer_text']))
                    for p in ent.get('proof',[]):
                        if j is not None and p.get('proof_text','').strip():
                            proofs.setdefault(j,dict(group=j,pid=p['pid'],text=p['proof_text'].strip()))
                row['evidence']=sorted(proofs.values(),key=lambda x:hashlib.sha256(f"{i}|{x['group']}|proof".encode()).hexdigest())[:5]
                assert row['evidence'], i
            found[i]=row
        assert h.hexdigest()==digest
    original=[dict(r,split=r['part']) for r in questions(SHARED) if r['id'] not in FIRST]
    dump(D/'items.jsonl',[found[i] for i in chosen]+original)
    from collections import Counter
    print(len(found),len(original),Counter(len(r['evidence']) for r in found.values() if 'evidence' in r))
if __name__=='__main__': main(sys.argv[1])
