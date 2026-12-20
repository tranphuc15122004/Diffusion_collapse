"""Upload only the 30 DEV examples and the code needed to generate samples."""
import io
import json
from pathlib import Path
import tarfile
from src.data_utils import load_frozen_dataset

def package(filename):
    ids = set(json.loads(Path('configs/split_manifest.json').read_text())['splits']['coverageqa']['dev_touched'])
    data = list(load_frozen_dataset('coverageqa', allowed_ids=ids))
    if len(data) != 30 or {i['id'] for i in data} != ids:
        raise ValueError('Incorrect split')
    with tarfile.open(filename,'w:gz') as f:
        for path in [*Path('src').rglob('*.py'), *Path('experiments/reach_dev').glob('*.py'),
                     Path('configs/r6_protocol.yaml')]:
            f.add(path)
        for name, obj in [
            ('configs/split_manifest.json',json.dumps({'splits':{'coverageqa':{'dev_touched':sorted(ids)}}})),
            ('data/frozen/coverageqa.jsonl',''.join(json.dumps(i)+'\n' for i in data))]:
            info = tarfile.TarInfo(name)
            raw = obj.encode()
            info.size = len(raw)
            f.addfile(info,io.BytesIO(raw))

if __name__ == '__main__':
    package('/tmp/pac18.tar.gz')
