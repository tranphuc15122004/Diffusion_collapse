"""Sixty open-ended prompts (prompts.txt), written 2026-12-23 before any model saw them, in the style of the partner's open-ended set. A prompt that shares half of its words with one of
the partner's hundred is dropped; only the count is printed. usage: python experiments/reach_dev/pool/newopen/build.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
from src.data_utils import load_frozen_dataset
from src.metrics.knowledge import normalize_text
HERE = Path(__file__).parent
words = lambda s: set(normalize_text(s).split())
known = [words(r['query']) for r in load_frozen_dataset('infinity_chat100')]
rows = [dict(id=f'newopen_{i:03d}', dataset='infinity_chat100', query=q) for i, q in enumerate((HERE / 'prompts.txt').read_text().strip().split('\n'))]
kept = [r for r in rows if max(len(words(r['query']) & k) / len(words(r['query']) | k) for k in known) < .5]
(HERE / 'newopen.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in kept))
print(len(rows), 'written,', len(kept), 'kept, partner prompts compared', len(known))
