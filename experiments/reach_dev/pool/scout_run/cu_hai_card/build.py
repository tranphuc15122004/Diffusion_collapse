"""Builds b200_goi1.tar.gz; run at the root of the repository.

From scout_b200.tar.gz: data, plan and arms, byte for byte. From openfirst_main.tar.gz: the launcher that ran to the end on the B200. From commit d3a80d0: the code
of LLaDA2.0-mini, in its own folder mini/, because src/ of that commit is newer than the src/ of the other two models."""
import gzip, hashlib, io, subprocess, tarfile
from pathlib import Path

POOL = Path('experiments/reach_dev/pool')
HERE, NAME, COMMIT = POOL / 'scout_run', 'b200_goi1', 'd3a80d0'
SHA = {POOL / 'scout_batch/scout_b200.tar.gz': '40887b5c3ffb3e5cb1c15175', POOL / 'qampari/openfirst_main.tar.gz': None}
MINI = '''configs/r6_protocol.yaml configs/split_manifest.json data/frozen/coverageqa.jsonl src/__init__.py src/block_order_sampler.py src/data_utils.py src/llada_sampler.py
src/metrics/__init__.py src/metrics/diversity.py src/metrics/knowledge.py src/metrics/stats.py src/metrics/trajectory.py src/model_loader.py src/official_baselines/__init__.py
src/official_baselines/adapters.py src/official_baselines/egi_paper.py src/official_baselines/proxies.py src/pcd_completion.py src/pcd_sampler.py src/pcd_wait.py
src/rac_sampler.py src/rcd_sampler.py src/rcd_v2_sampler.py src/trajectory_logger.py src/ws5_samplers.py'''.split() + [f'experiments/reach_dev/pool/{x}.py' for x in '''__init__
lfcode/__init__ lfcode/b200_arms lfcode/b200_plan lfcode/budget lfcode/first lfcode/openfirst lfcode/opening lfcode/repulse lfcode/run_first lfcode/run_night lfcode/run_open
lfcode/run_parts lfcode/run_split lfcode/split m3lf/__init__ m3lf/policy m3lf/run m3lf/run_base m3lf/run_covdev m3lf/run_many m3lf/run_ref m3plus/__init__ m3plus/verdict
supplement_3090/__init__ supplement_3090/datasets supplement_3090/supplement_arms supplement_3090/worker_3090'''.split()]


def unpack(path):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest().startswith(SHA[path] or ''), path
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        return {m.name.split('/', 1)[1]: t.extractfile(m).read() for m in t if m.isfile()}


def launcher(text):
    def swap(old, new, n=1):
        nonlocal text
        assert text.count(old) == n, (text.count(old), old[:80])
        text = text.replace(old, new)
    first = text.index('# Một lệnh'), text.index('cd "$(dirname')
    text = text[:first[0]] + '''# Mỗi card một lệnh. Gõ lại lúc nào cũng được: đang chạy thì chỉ hiện log, đã dừng thì chạy tiếp từ chỗ cũ.
#   bash run_all.sh 1       phần của card thứ nhất: LLaDA và LLaDA2.0-mini
#   bash run_all.sh 2       phần của card thứ hai: Dream
#   bash run_all.sh         cả hai phần trên một card
#   bash run_all.sh 1 stop  dừng hẳn phần 1 và gói phần đã chạy
#   bash run_all.sh check   chỉ kiểm mã nguồn và lịch chạy, không cần GPU
# Hai phần ghi vào hai thư mục riêng (ket_qua_1, ket_qua_2) nên chạy chung một thư mục hay hai máy tách rời đều được. Ctrl+C chỉ thoát màn hình log.
# Tuỳ chọn, đặt trước lệnh: GPUS=0,1  WORKERS=6  MODELS_DIR=/thư/mục/chứa/model  PYTHON=/đường/dẫn/python  NO_DOWNLOAD=1
''' + text[first[1]:]
    swap('PID=run_all.pid', 'case "${1:-}" in 1|2) P=_$1; shift;; *) P=;; esac\nPID=run_all$P.pid HOST=run_all$P.host')
    swap('main.log', 'scout$P.log', 5)
    swap('ket_qua_main', 'ket_qua$P', 2)
    swap('bash run_all.sh inside', 'bash run_all.sh ${P#_} inside')
    swap('rm -f $PID', 'rm -f $PID $HOST', 2)
    swap('echo $$ > $PID;', 'echo $$ > $PID; hostname > $HOST;')
    swap('.hf_modules"', '.hf_modules$P"')
    swap('.run.lock', '.run$P.lock')
    swap('dừng hẳn: bash run_all.sh stop', 'dừng hẳn: bash run_all.sh ${P:+${P#_} }stop')
    swap('alive() { [ -f $PID ] && kill -0 "$(cat $PID)" 2>/dev/null; }', '''alive() {  # the number may belong to another program: on the other machine, or after this one was restarted
  [ -f $PID ] && [ "$(cat $HOST 2> /dev/null)" = "$(hostname)" ] && kill -0 "$(cat $PID)" 2> /dev/null && { [ ! -d /proc/1 ] || grep -q run_all "/proc/$(cat $PID)/cmdline" 2> /dev/null; }
}''')
    swap('experiments.reach_dev.pool.qampari.joint', 'experiments.reach_dev.pool.scout_run.order')
    swap('experiments.reach_dev.pool.qampari.run', 'experiments.reach_dev.pool.scout_run.run')
    swap('''  alive && kill -TERM -- "-$(cat $PID)" && echo "Đã dừng. Chạy lại lệnh cũ để tiếp tục." || echo "Không có gì đang chạy."
  exit
''', '''  if alive; then
    kill -TERM -- "-$(cat $PID)"; for _ in $(seq 30); do alive || break; sleep 1; done; sleep 2
    echo "Đã dừng. Chạy lại lệnh cũ để tiếp tục."
  else echo "Không có gì đang chạy."; fi
  [ -d ket_qua$P ] && "$(cat run$P.python 2> /dev/null || echo python3)" -m experiments.reach_dev.pool.scout_run.pack ket_qua$P
  exit
''')
    swap('''if [ "${1:-}" != inside ]; then
''', '''if [ "${1:-}" != inside ]; then
  if [ -n "${1:-}" ]; then echo "Cách dùng: bash run_all.sh [1|2] [check|stop]"; exit 2; fi
  if ! alive && [ -f $HOST ] && [ "$(cat $HOST)" != "$(hostname)" ] && [ -n "$(find scout$P.log -mmin -3 2> /dev/null)" ]; then
    echo "Phần ${P#_} đang chạy trên máy $(cat $HOST). Máy này hãy chạy phần kia. Nếu máy đó vừa bị tắt, đợi 3 phút rồi gõ lại."; exit 3
  fi
''')
    swap('''  if ! alive; then tail -n 30 scout$P.log;''', '''  if ! alive && [ "$(cat run.exit 2>/dev/null)" = 0 ]; then tail -n 6 scout$P.log; exit 0; fi
  if ! alive; then tail -n 30 scout$P.log;''')
    swap('''say "Python: $PY (''', '''echo "$PY" > run$P.python
say "Python: $PY (''')
    text = text.replace('run.exit', 'run$P.exit').replace('.venv', '.venv$P')
    return text


def build():
    base, ran = (unpack(p) for p in SHA)
    files = {n: b for n, b in base.items() if n not in ('SHA256SUMS', 'run_all.sh', 'HUONG_DAN.md')}
    files['run_all.sh'] = launcher(ran['run_all.sh'].decode()).encode()
    for p in MINI:
        files['mini/' + p] = subprocess.run(['git', 'show', f'{COMMIT}:{p}'], capture_output=True, check=True).stdout
    for p in HERE.glob('*.py'):
        if p.name != 'build.py':
            files[str(p)] = p.read_bytes()
    files['HUONG_DAN.md'], files[str(HERE / 'PREREG_V2.md')] = (HERE / 'HUONG_DAN.md').read_bytes(), (HERE / 'PREREG_V2.md').read_bytes()
    files['SHA256SUMS'] = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(files.items())).encode()
    out = HERE / (NAME + '.tar.gz')
    with out.open('wb') as f, gzip.GzipFile('', mode='wb', fileobj=f, mtime=0) as z, tarfile.open(fileobj=z, mode='w') as t:
        for n, b in sorted(files.items()):
            info = tarfile.TarInfo(f'{NAME}/{n}')
            info.size, info.mode = len(b), 0o755 if n.endswith('.sh') else 0o644
            t.addfile(info, io.BytesIO(b))
    same = [p for p in MINI if files.get(p) == files['mini/' + p]]
    print(out, len(files), 'files', out.stat().st_size, 'bytes', hashlib.sha256(out.read_bytes()).hexdigest())
    print('mini/ differs from the main tree in:', [p for p in MINI if p in files and p not in same])


if __name__ == '__main__':
    build()
