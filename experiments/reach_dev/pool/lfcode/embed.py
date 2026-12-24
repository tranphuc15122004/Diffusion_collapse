"""BGE-M3 cosine similarities of open-ended texts, computed by the deployed cloud function (m3lf/job.py: similar). Groups already in the output file are not sent again.
usage: MODAL_PROFILE=... python -m experiments.reach_dev.pool.lfcode.embed out.json cells.gz [cells.gz ...]"""
import json, sys
from pathlib import Path
import modal
from experiments.reach_dev.pool.lfcode.final import OPEN, read
from experiments.reach_dev.pool.m3lf.open_text import clean, key

out = Path(sys.argv[1]); have = json.loads(out.read_text()) if out.exists() else {}
todo = {key(r): [clean(t) for t in r['texts']] for r in read(sys.argv[2:]) if r['data'] in OPEN and key(r) not in have}
if todo:
    have.update(modal.Function.from_name('m3lf', 'similar').remote(todo)); out.write_text(json.dumps(have))
print(len(todo), 'groups embedded,', len(have), 'in file')
