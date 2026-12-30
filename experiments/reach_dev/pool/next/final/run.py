"""Runs plan.py on every card of the machine (or on GPUS), then the clock with one worker for each card, then the scores. Stop at any time; the same command goes on where it stopped.
usage: python -u -m experiments.reach_dev.pool.next.final.run ket_qua_cuoi      environment: GPUS, WORKERS, MODELS_DIR, NO_DOWNLOAD"""
import hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200, b200_plan as base
from . import pack, plan as order
note = b200.note
PIPS = 'transformers==4.52.4 tokenizers==0.21.4 huggingface-hub==0.36.0 accelerate==1.12.0 safetensors sentencepiece protobuf PyYAML tqdm packaging filelock regex requests fsspec psutil charset-normalizer urllib3 idna certifi hf-xet'.split()  # as in block_scout/run_all.sh


def runtime():
    """a folder with the version of transformers that SDAR needs: the one of the partner's package if it is there, else a new one"""
    good = lambda d: subprocess.run([sys.executable, '-c', f'import sys; sys.path.insert(0, {str(d)!r}); import transformers, accelerate; assert transformers.__version__ == "4.52.4"; from transformers import AutoModelForCausalLM'], capture_output=True).returncode == 0
    for d in [Path('.runtime/sdar'), *Path('..').glob('*/.runtime/sdar')]:
        if d.is_dir() and good(d.resolve()): return str(d.resolve())
    if os.environ.get('NO_DOWNLOAD'): raise RuntimeError('thiếu transformers 4.52.4 và NO_DOWNLOAD đang bật')
    d = Path('.runtime/sdar').resolve(); d.mkdir(parents=True, exist_ok=True); r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', str(d), '--upgrade', '--no-deps', *PIPS], capture_output=True, text=True)
    if r.returncode or not good(d): raise RuntimeError('không cài được transformers 4.52.4: ' + (r.stderr.strip().splitlines() or ['?'])[-1][:200])
    return str(d)


class Models(b200.Models):
    """every model of the plan; what is not on the machine is downloaded in the background, the two main models first"""
    busy = property(lambda s: s.loading, lambda s, _: None)  # bring() says "ready" after each model; only the end of the whole list counts
    def __init__(self):
        dict.__init__(self); self.lost, self.loading, missing = {}, True, []
        for name, (repo, rev, *_) in order.MODELS.items():
            path = b200.local(repo, rev) or next((str(p.resolve()) for k in ('models', '*/models') for p in Path('..').glob(f"{k}/{repo.split('/')[1]}") if b200.whole(p)), None)
            if path and name != 'sdar': self[name] = path; note(f'Có sẵn {repo}: {path}')
            else: missing.append((name, repo, rev, path))
        threading.Thread(target=self.rest, args=(missing,), daemon=True).start()

    def rest(self, missing):
        for name, repo, rev, path in missing:
            try:
                if name == 'sdar': os.environ['SDAR_RUNTIME'] = runtime()
                if path: self[name] = path; note(f'Có sẵn {repo}: {path}')
                else: self.bring([(name, repo, rev)])
            except Exception as e: self.lost[name] = f'{type(e).__name__}: {e}'[:300]; note('Bỏ qua', repo, self.lost[name])
        self.loading = False


def reuse(out):
    """what the run of 28 December has written for the two older QAMPARI sets, if its folder is still next to this one"""
    want, have = {c for l in order.cells() for c in l}, {tuple(r[k] for k in ('model', 'data', 'arm', 'seed', 'id')) for r in pack.rows(out / 'cells.jsonl')}; ids, n = order.questions(), 0
    for path in sorted(Path('..').glob('*/ket_qua_main/cells.jsonl')):
        with (out / 'cells.jsonl').open('a', encoding='utf-8') as f:
            for r in pack.rows(path):
                data = order.OLD.get(r.get('data')); c = (r['model'], data, r['arm'], r['seed'], r['id'])
                if data and r['id'] in ids[data] and len(r.get('texts') or ()) == 8 and c not in have and (c in want or r['arm'] in ('daedal', 'tlc_off32')) and r['model'] in order.TWO:
                    f.write(json.dumps(dict(texts=r['texts'], model=r['model'], data=data, arm=r['arm'], seed=r['seed'], id=r['id'], reused=True), ensure_ascii=False) + '\n'); have.add(c); n += 1
    note(f'Dùng lại {n} ô của đợt 28/12.' if n else 'Không thấy ô cũ của hai tập QAMPARI trên máy này (hoặc đã lấy từ trước), ô nào thiếu sẽ chạy.')


def main(out='ket_qua_cuoi'):
    out = Path(out); order.check(); b200.HERE = __package__ + '.'; base.MODELS = order.MODELS; base.cost = order.cost
    runner = b200.Run(out); stamp, marker = hashlib.sha256(Path('SHA256SUMS').read_bytes()).hexdigest(), out / 'package.sha256'
    if marker.exists() and marker.read_text() != stamp: raise SystemExit('Thư mục kết quả này của phiên bản khác. Không trộn kết quả.')
    marker.write_text(stamp); runner.read('cells.jsonl'); reuse(out); levels = order.cells(); smoke = order.smoke(); blocks = [('tự kiểm', smoke)] + [(t, l) for (t, _), l in zip(order.LEVELS, levels)]
    cards = b200.cards(); cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8; models = Models()
    while not all(m in models for m in order.TWO):
        if any(m in models.lost for m in order.TWO): raise SystemExit(f'Thiếu mô hình bắt buộc: {models.lost}')
        time.sleep(2)

    def after(k):
        note('Xong', blocks[k][0]); pack.main(out)
        if k: return
        bad = {c[:3]: runner.failed.get('|'.join(map(str, c)), '?') for c in set(smoke) - runner.done('cells.jsonl')}
        note(f'TỰ KIỂM: {len(bad)} nhánh hỏng.', *(f'\n  HỎNG {b}: {str(w).splitlines()[-1][:200]}' for b, w in sorted(bad.items())))

    room = {c: b200.free(c)[0] for c in cards}; note('GB trống trên mỗi card:', {c: round(g) for c, g in room.items()}, '| nhân CPU:', cores)  # 22 GB for one worker
    slots = {c: max(1, min(8, int(os.environ.get('WORKERS') or 7), cores // len(cards), int((room[c] - 6) // 22))) for c in cards}; note('Bắt đầu, số tiến trình trên mỗi card:', slots)
    runner.go([c for _, c in blocks], models, slots, 'cells.jsonl', after=after, title=lambda k: blocks[k][0]); (out / 'models.json').write_text(json.dumps(dict(models), indent=1))
    note('Đo giờ, mỗi card một tiến trình.'); runner.go([order.spread(*order.CLOCK)], models, {c: 1 for c in cards[:2]}, 'timing.jsonl', title=lambda k: 'đo giờ')
    note('Mọi ô đã xong. Bây giờ mới mở đáp án và chấm.'); r = subprocess.run([sys.executable, '-W', 'ignore', '-m', __package__ + '.score', str(out)], env=dict(os.environ, CUDA_VISIBLE_DEVICES='')); state = pack.main(out)
    if r.returncode: raise SystemExit(f'Chấm bị lỗi, số liệu thô vẫn đủ trong {out}/{out.name}.tar.gz.')
    if state['needed']: raise SystemExit(f"CHƯA ĐỦ ở hai mô hình chính: {state['needed']}. Xem {out}/failed.json và workers.log.")
    if state['missing']: note('Thiếu ở mô hình phụ (không bắt buộc):', state['missing'])
    note('XONG. Kết quả ở', out / 'KET_QUA.md', '. Gửi lại tệp', out / f'{out.name}.tar.gz')


if __name__ == '__main__': main(*sys.argv[1:2])
