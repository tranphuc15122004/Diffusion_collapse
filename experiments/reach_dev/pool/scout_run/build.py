"""Builds b200_1card.tar.gz: one card, one command. Run at the root of the repository: python -W ignore experiments/reach_dev/pool/scout_run/build.py

From scout_batch/scout_b200.tar.gz: the code of the two models, the arms, the 1,005 QAMPARI questions, byte for byte. From qampari/openfirst_main.tar.gz: the launcher that ran to the end on
the B200, through the same edits as the two-card package (cu_hai_card/build.py), then without the parts of two cards. From this folder: what is new."""
import gzip, hashlib, importlib.util, io, tarfile
from pathlib import Path

POOL = Path('experiments/reach_dev/pool')
HERE, NAME, OUT = POOL / 'scout_run', 'b200_1card', 'ket_qua_1card'
NEW = [HERE / n for n in ('__init__.py', 'order.py', 'run.py', 'pack.py', 'b200_work.py', 'moving.py', 'early.jsonl', 'PREREG_SCOUT.md')]
DATA = {  # questions that earlier packages carried; each must still be the file that ran
    'data/frozen/infinity_chat100.jsonl': POOL / 'confirm/openfirst_chay_not.tar.gz', 'data/frozen/popqa_stratified.jsonl': POOL / 'confirm/openfirst_xac_nhan.tar.gz',
    'experiments/reach_dev/pool/supplement_3090/data/shared_prefix_40.jsonl': POOL / 'position/openfirst_vi_tri.tar.gz'}


def old():
    spec = importlib.util.spec_from_file_location('cu', HERE / 'cu_hai_card/build.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launcher(text):
    def swap(a, b, n=1):
        nonlocal text
        assert text.count(a) == n, (text.count(a), a[:80])
        text = text.replace(a, b)
    first = text.index('# Mỗi card một lệnh.'), text.index('cd "$(dirname')
    text = text[:first[0]] + '''# Một lệnh. Gõ lại lúc nào cũng được: đang chạy thì chỉ hiện log, đã dừng thì chạy tiếp từ chỗ cũ.
#   bash run_all.sh         chạy hoặc xem log. Ctrl+C chỉ thoát màn hình log
#   bash run_all.sh stop    dừng hẳn và gói phần đã chạy
#   bash run_all.sh check   chỉ kiểm mã nguồn và lịch chạy, không cần GPU
# Tuỳ chọn, đặt trước lệnh: GPUS=0  WORKERS=6  MODELS_DIR=/thư/mục/chứa/model  PYTHON=/đường/dẫn/python  NO_DOWNLOAD=1  MPS=0
''' + text[first[1]:]
    swap('case "${1:-}" in 1|2) P=_$1; shift;; *) P=;; esac\n', 'P=\n')
    swap('Phần ${P#_} đang chạy trên máy $(cat $HOST). Máy này hãy chạy phần kia. Nếu máy đó vừa bị tắt, đợi 3 phút rồi gõ lại.', 'Đang chạy trên máy $(cat $HOST). Nếu máy đó vừa bị tắt, đợi 3 phút rồi gõ lại.')
    swap('bash run_all.sh [1|2] [check|stop]', 'bash run_all.sh [check|stop]')
    text = text.replace('ket_qua$P', OUT)
    return text


def build():
    cu = old()
    base, ran = (cu.unpack(p) for p in cu.SHA)
    files = {n: b for n, b in base.items() if n not in ('SHA256SUMS', 'run_all.sh', 'HUONG_DAN.md')}
    for n, a in DATA.items():
        with tarfile.open(a) as t:
            ran_with = t.extractfile(t.getnames()[0].split('/')[0] + '/' + n).read()
        files[n] = Path(n).read_bytes()
        assert files[n] == ran_with, n
    for p in NEW:
        files[str(p)] = p.read_bytes()
    files['run_all.sh'] = launcher(cu.launcher(ran['run_all.sh'].decode())).encode()
    files['HUONG_DAN.md'] = (HERE / 'HUONG_DAN.md').read_bytes()
    files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(files.items())).encode()
    out = HERE / (NAME + '.tar.gz')
    with out.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(files.items()):
            info = tarfile.TarInfo(f'{NAME}/{n}')
            info.size, info.mode = len(b), 0o755 if n.endswith('.sh') else 0o644
            t.addfile(info, io.BytesIO(b))
    print(out, len(files), 'files', out.stat().st_size, 'bytes', hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
