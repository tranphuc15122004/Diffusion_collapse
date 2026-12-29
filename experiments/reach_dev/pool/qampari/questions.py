"""Takes the questions of PREREG_QAMPARI.md out of the released files of QAMPARI (Amouyal et al., GEM 2023, https://github.com/samsam3232/qampari, CC0). Nothing is written, reworded or left out by hand.
usage: python experiments/reach_dev/pool/qampari/questions.py          (from the project folder) writes questions.jsonl next to this file

simple   the 500 simple questions of the test part: every id with wikidata_simple or wikitables_simple in it
shared   every question of the development and the test part whose accepted answers share their opening: over all pairs of accepted answers the most common place of the first different word is not the first word
A question keeps its released text. Its accepted answers are the released ones with their aliases; two that share a name are one answer. Names are compared as the authors compare them: lower case, no punctuation, no a, an, the."""
import collections, functools, hashlib, itertools, json, re, string, sys
from pathlib import Path

RAW = {'dev': '2d15cb441017f0bd4cbc40086ed04a77604c2cad94388acdfb9f6141e69e6de3', 'test': '82bc76c6aa15139b3e996e3430785059afd86ade454e8bf942e0086bb8af3860'}  # SHA-256 of dev_data.jsonl and test_data.jsonl at huggingface.co/datasets/momo4382/QAMPARI, revision 4e1a843f


@functools.lru_cache(None)
def plain(text):
    """normalize_answer of the authors' models/evaluation/reader_metrics.py"""
    text = ''.join(c for c in text.lower() if c not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def answers(released):
    """one list of names for each accepted answer, the released name first"""
    out = []
    for a in released:
        names = list(dict.fromkeys(n.strip() for n in (a['answer_text'], *a['aliases']) if plain(n)))
        same = [g for g in out if {*map(plain, g)} & {*map(plain, names)}]
        for more in (names, *same[1:]) if same else ():
            same[0].extend(n for n in more if n not in same[0])
        out = [g for g in out if not any(g is h for h in same[1:])] + ([names] if names and not same else [])
    return out


def opening(groups):
    """the word, counted from 1, in which most pairs of accepted answers first differ; the earlier one if two are as common"""
    words, n = [plain(g[0]).split() for g in groups], collections.Counter()
    for a, b in itertools.combinations(words, 2):
        n[next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) + 1] += 1
    return min(((-k, w) for w, k in n.items()), default=(0, 1))[1]


def main(raw='data/raw/qampari'):
    out = []
    for part, code in RAW.items():
        b = (Path(raw) / part / f'{part}_data.jsonl').read_bytes()
        if hashlib.sha256(b).hexdigest() != code:
            raise SystemExit(f'{part}_data.jsonl is not the released file')
        for r in map(json.loads, b.decode().splitlines()):
            a, kind = answers(r['answer_list']), r['qid'].split('__')[1]
            row = dict(id=r['qid'], part=part, kind=kind, question=r['question_text'].strip(), answers=a, simple=part == 'test' and kind.endswith('_simple'), shared=opening(a) > 1)
            if row['simple'] or row['shared']:
                out.append(row)
    Path(__file__).with_name('questions.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf8')
    print(len(out), 'questions |', *(f'{k}: {sum(r[k] for r in out)}' for k in ('simple', 'shared')), '| both:', sum(r['simple'] and r['shared'] for r in out),
          '| shared by part:', dict(collections.Counter(r['part'] for r in out if r['shared'])), '| fewest answers:', min(len(r['answers']) for r in out))


if __name__ == '__main__':
    main(*sys.argv[1:2])
