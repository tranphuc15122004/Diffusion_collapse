"""Runs everything of PREREG_B200.md on one machine; started by run_all.sh. A second start goes on where the first one stopped.
usage: python -u -m experiments.reach_dev.pool.lfcode.b200 out          out: folder of the results
environment: GPUS=0,1 (cards to use; default CUDA_VISIBLE_DEVICES, else the card with the most free memory), WORKERS=6 (programs per card), MODELS_DIR=/path (folder that holds the model folders)

out/cells.jsonl   one line per question, arm, seed and model      out/timing.jsonl  the cells of the last step, run alone      out/check.jsonl  the self-test
out/failed.json   what could not be run, and why                  out/BANG_B200.md, out/ket_qua_b200.tar.gz  written by b200_report.py after every level"""
import collections, json, os, queue, shutil, subprocess, sys, threading, time
from pathlib import Path
from experiments.reach_dev.pool.lfcode import b200_plan as plan

HERE, NEED, SPARE, TRIES = 'experiments.reach_dev.pool.lfcode.', 23., 6., 3  # GB of one worker (LLaDA with eight drafts of 128 tokens), GB left for the scoring model
REFERENCE = {  # dev question covqa_000 on an A30 card: the three likeliest first tokens, their probability and the log-odds of the self-check
    'llada': ([55637, 57392, 71803], [.567, .304, .044], [2.41, 1.70, 1.76]), 'dream': ([49000, 50170, 32], [.317, .097, .029], [3.10, 2.84, 1.58])}


def note(*a):
    print(time.strftime('%d/%m %H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------------------------------------------------------- cards and models
def free(card):
    """free and total memory of a card in GB, asked by a separate program so that this one never holds a card"""
    r = subprocess.run([sys.executable, '-c', 'import torch; print(*torch.cuda.mem_get_info())'], env=dict(os.environ, CUDA_VISIBLE_DEVICES=card), capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f'Không dùng được card {card}:\n{r.stderr[-1500:]}')
    return [int(x) / 1e9 for x in r.stdout.split()[-2:]]


def cards():
    want = os.environ.get('GPUS') or os.environ.get('CUDA_VISIBLE_DEVICES')
    if want:
        return [c.strip() for c in want.split(',') if c.strip()]
    try:
        rows = [l.split(', ') for l in subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout.splitlines()]
        return [max(rows, key=lambda r: int(r[1]))[0]]
    except Exception:
        return ['0']


def whole(folder):
    """a model folder with a config and every weight file its index names"""
    folder = Path(folder)
    if not (folder / 'config.json').exists():
        return False
    index = next(iter(folder.glob('*.index.json')), None)
    names = set(json.loads(index.read_text())['weight_map'].values()) if index else {p.name for p in (*folder.glob('*.safetensors'), *folder.glob('pytorch_model*.bin'))}
    return bool(names) and all((folder / n).exists() for n in names)


def local(repo, rev):
    """a copy that is already on this machine: the folders the partner uses, MODELS_DIR, or a Hugging Face cache"""
    name = repo.split('/')[1]
    roots = [os.environ.get('MODELS_DIR'), 'models', '/workspace/storage-shared/nlp/users/phuctd8/models', '/workspace/storage-shared/models']
    for root in filter(None, roots):
        for n in (name, name.replace('Llama-3.1', 'Meta-Llama-3.1'), repo.replace('/', '--')):
            if whole(Path(root) / n):
                return str(Path(root) / n)
    from huggingface_hub import snapshot_download
    for cache in (None, 'models/hub'):
        try:
            p = snapshot_download(repo, revision=rev, local_files_only=True, cache_dir=cache)
            if whole(p):
                return p
        except Exception:
            pass


def fetch(repo, rev):
    """downloads one model into models/ next to the program. Returns its folder, or raises"""
    if os.environ.get('NO_DOWNLOAD'):
        raise RuntimeError('NO_DOWNLOAD đang bật nên không tải')
    from huggingface_hub import snapshot_download
    size = 3 if repo == plan.SCORER[0] else 17
    left = shutil.disk_usage('.').free / 1e9
    if left < size + 5:
        raise RuntimeError(f'cần khoảng {size} GB đĩa, chỉ còn {left:.0f} GB')
    target = Path('models') / repo.split('/')[1]
    skip = ['*.onnx*', 'onnx/*', 'original/*', '*.gguf', 'imgs/*', '*.pdf', '*.jpg', '*.png'] + (['colbert_linear.pt', 'sparse_linear.pt'] if repo == plan.SCORER[0] else [])
    snapshot_download(repo, revision=rev, local_dir=str(target), ignore_patterns=skip)
    if not whole(target):
        raise RuntimeError('tải chưa đủ tệp')
    return str(target)


class Models(dict):
    """name -> folder. What is not on the machine is downloaded in the background, the two main models and the scorer first."""
    def __init__(self):
        super().__init__()
        self.lost, self.busy = {}, True
        wanted = [('llada', plan.MODELS['llada']), ('dream', plan.MODELS['dream']), ('scorer', plan.SCORER)] + [(k, v) for k, v in plan.MODELS.items() if k not in plan.TWO]
        missing = []
        for name, (repo, rev, *_) in wanted:
            path = local(repo, rev)
            if path:
                self[name] = path
                note(f'Có sẵn {repo}: {path}')
            else:
                missing.append((name, repo, rev))
        threading.Thread(target=self.bring, args=(missing,), daemon=True).start()

    def bring(self, missing):
        for name, repo, rev in missing:
            for k in range(3):
                try:
                    note(f'Đang tải {repo} ...')
                    self[name] = fetch(repo, rev)
                    note(f'Đã tải xong {repo}')
                    break
                except Exception as e:
                    why = f'{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ""}'
                    if k == 2 or 'gated' in str(e).lower() or '401' in str(e) or '403' in str(e) or 'GB đĩa' in str(e) or 'NO_DOWNLOAD' in str(e):
                        self.lost[name] = f'không tải được {repo}: {why}'
                        note('Bỏ qua:', self.lost[name])
                        break
                    time.sleep(20)
        self.busy = False


# ---------------------------------------------------------------------------------------------------------------- workers
class Worker:
    def __init__(self, name, path, card, events, log):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=card, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        self.p = subprocess.Popen([sys.executable, '-u', '-m', HERE + 'b200_work', name, path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
        self.name, self.card, self.ready, self.leaving, self.closing, self.open, self.born = name, card, False, False, False, [], time.monotonic()
        threading.Thread(target=self.read, args=(events,), daemon=True).start()

    def read(self, events):
        for line in self.p.stdout:
            try:
                events.put((self, json.loads(line)))
            except ValueError:
                pass
        events.put((self, None))

    def give(self, cells):
        self.open += cells
        try:
            self.p.stdin.write(json.dumps([c[1:] for c in cells]) + '\n')
            self.p.stdin.flush()
        except OSError:
            pass  # it has died; the reader reports that and the cells are given to another one

    def close(self):
        self.leaving = self.closing = True
        try:
            self.p.stdin.close()
        except OSError:
            pass


class Run:
    def __init__(self, out):
        self.out, self.events, self.workers = Path(out), queue.Queue(), []
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = open(self.out / 'workers.log', 'a')
        self.failed = json.loads((self.out / 'failed.json').read_text()) if (self.out / 'failed.json').exists() else {}
        self.failed.pop('models', None)
        self.tries, self.good, self.bad, self.crash, self.dead = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), {}
        self.spent, self.report, self.said = 0., None, 0.

    # -- storage
    def read(self, name):
        rows = []
        path = self.out / name
        if path.exists():
            text = path.read_bytes()
            if text and not text.endswith(b'\n'):  # the last line was cut when the program was stopped
                path.write_bytes(text[:text.rfind(b'\n') + 1])
            rows = [json.loads(l) for l in path.open()]
        return rows

    def done(self, name):
        return {(r['model'], r['data'], r['arm'], r['seed'], r['id']) for r in self.read(name)}

    # -- one batch of work on a pool of workers
    def go(self, levels, models, slots, dest, after=lambda level: None, title=lambda level: ''):
        """levels: lists of cells in order of importance. slots: card -> number of workers. Returns when nothing is left that can run."""
        have, home, todo, load = self.done(dest), {}, [collections.defaultdict(collections.deque) for _ in levels], [collections.Counter() for _ in levels]
        for k, cells in enumerate(levels):
            for c in cells:
                home.setdefault(c, k)
        total, start, first, closed, slots, pause, hits = len(home), time.monotonic(), self.spent, set(), dict(slots), 0., collections.defaultdict(list)
        file = open(self.out / dest, 'a')

        def put(c, front=False):
            k = home[c]
            (todo[k][c[0]].appendleft if front else todo[k][c[0]].append)(c)
            load[k][c[0]] += plan.cost(*c[:3])

        def take(k, m):
            c = todo[k][m].popleft()
            load[k][m] -= plan.cost(*c[:3])
            return c

        def drop(why, test):
            for k, t in enumerate(todo):
                for m in t:
                    lost = [c for c in t[m] if test(c)]
                    if lost:
                        t[m] = collections.deque(c for c in t[m] if not test(c))
                        load[k][m] = sum(plan.cost(*c[:3]) for c in t[m])
                        self.failed.update({'|'.join(map(str, c)): why for c in lost})

        def lose(name, why):
            if name not in self.dead:
                note('Bỏ mô hình', name, 'vì', why)
            self.dead[name] = why
            drop(why, lambda c: c[0] == name)

        def trouble(w):
            """a crash or a full card. Four within a quarter of an hour: one worker less on this card"""
            now = time.monotonic()
            hits[w.card] = [t for t in hits[w.card] if now - t < 900] + [now]
            if len(hits[w.card]) > 3 and slots[w.card] > 1:
                slots[w.card], hits[w.card], w.leaving = slots[w.card] - 1, [], True
                note(f'Lỗi dồn dập trên card {w.card}, từ giờ chạy {slots[w.card]} tiến trình.')

        def pick(without=None):
            """the first level with work that is worth one more worker, and the model with the most work per worker in it"""
            running = collections.Counter(w.name for w in self.workers if w is not without and not w.leaving)
            loading = {w.name for w in self.workers if not w.ready and not self.good[w.name]}  # the first worker of a model fills the shared cache of its code
            for k, t in enumerate(todo):
                share = {m: load[k][m] / (1 + running[m]) for m in t if t[m] and m in models and m not in loading}
                if share:
                    m = max(share, key=share.get)
                    if not running[m] or share[m] > 240:
                        return k, m

        def feed(w):
            if w.closing or not w.ready or len(w.open) > 1:
                return
            own = next((k for k, t in enumerate(todo) if t[w.name]), None)
            if own is not None and not w.leaving and not any(x.leaving for x in self.workers):  # one at a time changes to more important work
                best = pick(without=w)
                w.leaving = bool(best) and best[0] < own
            if own is None or w.leaving:
                if not w.open:
                    w.close()
                return
            w.give([take(own, w.name) for _ in range(min(3 - len(w.open), len(todo[own][w.name])))])

        for c in home:
            if c not in have:
                put(c)
        for name, why in self.dead.items():
            drop(why, lambda c, n=name: c[0] == n)
        while True:
            for name, why in list(models.lost.items()):
                if name not in self.dead:
                    lose(name, why)
            if not models.busy:
                for name in {m for t in todo for m in t if t[m]} - set(models) - set(self.dead):
                    lose(name, 'không có trên máy')
            running = {c for w in self.workers for c in w.open}
            waiting = sum(len(t[m]) for t in todo for m in t)
            for k in range(len(levels)):
                if k not in closed and not any(todo[k].values()) and not any(home[c] == k for c in running):
                    closed.add(k)
                    after(k)
            if not waiting and not running:
                break
            if time.monotonic() > pause and sum(not w.ready for w in self.workers) < 3:
                for card, n in slots.items():
                    mine = sum(w.card == card for w in self.workers)
                    best = pick() if mine < n else None
                    if not best:
                        continue
                    if free(card)[0] > (NEED if best[1] not in plan.LEFT else 19.):
                        self.workers.append(Worker(best[1], models[best[1]], card, self.events, self.log))
                    else:
                        pause = time.monotonic() + 60
                        if not mine:
                            note(f'Card {card} chưa đủ {NEED:.0f} GB trống, đợi một phút.')
            for w in list(self.workers):
                feed(w)
            self.tell(total, total - waiting - len(running), start, first, todo, load, title)
            try:
                w, r = self.events.get(timeout=5)
            except queue.Empty:
                continue
            if r is None:  # the worker has ended
                self.workers.remove(w)
                code = w.p.wait()
                if w.open or not w.ready:
                    note(f'Một tiến trình {w.name} dừng bất thường (mã {code}), xem workers.log.')
                    pause = time.monotonic() + (5 if w.ready else 30)
                    for i, c in enumerate(w.open):
                        self.tries[c] += i == 0
                        if self.tries[c] >= TRIES:
                            self.failed['|'.join(map(str, c))] = f'tiến trình dừng {TRIES} lần ở ô này, mã {code}'
                        else:
                            put(c, front=True)
                    if not w.ready:
                        self.crash[w.name] += 1
                        if self.crash[w.name] >= 3 and not self.good[w.name]:
                            models.pop(w.name, None)
                            lose(w.name, f'không nạp được sau 3 lần, mã {code}')
                    trouble(w)
                continue
            if 'ready' in r:
                w.ready = True
                self.good[w.name] += 1
                note(f"Đã nạp {w.name} sau {time.monotonic() - w.born:.0f} giây ({r['gigabytes']} GB, {r['device']})")
                continue
            c = (w.name, *r['cell'])
            w.open.remove(c)
            if 'row' in r:
                file.write(json.dumps(r['row'], ensure_ascii=False) + '\n')
                file.flush()
                self.good[c[0], c[2]] += 1
                self.spent += plan.cost(*c[:3])
                self.failed.pop('|'.join(map(str, c)), None)
                continue
            self.tries[c] += 1
            if r['memory']:
                trouble(w)
            if self.tries[c] < TRIES + 5 * r['memory']:
                put(c)
                continue
            why = r['error'].strip()[-600:]
            self.failed['|'.join(map(str, c))] = why
            self.bad[c[0], c[2]] += 1
            if self.bad[c[0], c[2]] >= 3 and not self.good[c[0], c[2]]:
                note(f'Bỏ bản {c[2]} trên {c[0]}, lỗi ở mọi câu đã thử:', why.splitlines()[-1][:200])
                drop(why, lambda x: (x[0], x[2]) == (c[0], c[2]))
        for w in self.workers:
            w.close()
        for w in self.workers:
            w.p.wait()
        time.sleep(1)
        while not self.events.empty():
            self.events.get()
        self.workers = []
        file.close()
        self.save()

    def faults(self):
        absent = sum(k.split('|')[0] in self.dead or str(v).startswith('không tải được') for k, v in self.failed.items())
        return f'ô lỗi: {len(self.failed) - absent}' + (f' | bỏ qua vì không có mô hình: {absent}' if absent else '')

    def save(self):
        (self.out / 'failed.json').write_text(json.dumps(dict(self.failed, models=self.dead), ensure_ascii=False, indent=1))

    def tell(self, total, done, start, first, todo, load, title):
        if time.monotonic() - self.said < 60:
            return
        self.said, passed = time.monotonic(), time.monotonic() - start
        speed, rest = (self.spent - first) / passed, sum(sum(x.values()) for x in load)
        level = next((k for k, t in enumerate(todo) if any(t.values())), len(todo) - 1)
        guess = f'còn khoảng {rest / speed / 3600:.1f} giờ' if passed > 300 and speed > 0 else 'chưa đủ để đoán giờ xong'
        note(f"{done}/{total} ô | {guess} | {title(level)} | tiến trình: {' '.join(f'{m}×{n}' for m, n in sorted(collections.Counter(w.name for w in self.workers).items())) or 'đang nạp'} | {self.faults()}")
        self.save()

    # -- tables
    def tables(self, card, wait=False):
        if self.report and self.report.poll() is None:
            if not wait:
                return
            self.report.wait()
        self.report = subprocess.Popen([sys.executable, '-u', '-m', HERE + 'b200_report', str(self.out)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=card), stdout=open(self.out / 'report.log', 'a'), stderr=subprocess.STDOUT)
        if wait:
            self.report.wait()


REHEARSAL = ('openfirst det_post egi_paper tlc_off32 daedal tct taps eoser srd m3 lfstart2 beta0 nocheck lead opendet when1 when8 when32 hot0 hot2 det_post~t12 tlc_off32~t12 egi_i30 lfstart2~s64 of_p1 of_h8'.split(),
             'openfirst det_post tlc_off32 tct taps eoser srd lead'.split())  # `bash run_all.sh inside rehearsal`: the whole program on a few dev questions, no test question


def check(run, models, card, n, short=False):
    """every arm of the two main models on one dev question or one dev prompt, and the method against its numbers on the A30 card"""
    arms = [(m, d, a) for m, d, a in dict.fromkeys((c[0], 'infchat' if c[1] == plan.INF else 'dev50', c[2]) for level in plan.cells() for c in level if c[0] in plan.TWO)]
    arms = [x for x in arms if not short or x[2] in REHEARSAL[x[1] == 'infchat']]
    first = {d: sorted(plan.ids(d))[0] for d in ('dev50', 'infchat')}
    note(f'Tự kiểm: {len(arms)} bản, mỗi bản một câu dev.')
    run.go([[(m, d, a, 1 if d == 'dev50' else 101, first[d]) for m, d, a in arms]], models, {card: min(n, 2)}, 'check.jsonl', title=lambda level: 'tự kiểm')
    rows = {(r['model'], r['data'], r['arm']): r for r in run.read('check.jsonl')}
    lost = [k for k in arms if k not in rows]
    for m, d, a in lost:
        note(f'Tự kiểm: {a} trên {m} ({d}) KHÔNG chạy được, xem failed.json')
    if any((m, 'dev50', 'openfirst') not in rows for m in plan.TWO):
        raise SystemExit('Phương pháp chính không chạy được trên câu dev nên dừng ở đây. Gửi lại tệp b200.log và ket_qua/workers.log.')
    for m, (tokens, p, odds) in REFERENCE.items():
        o = rows[m, 'dev50', 'openfirst']['options']
        got = {t: (x, y) for t, x, y in zip(o['tokens'], o['p'], o['odds'])}
        same = all(t in got and .6 < got[t][0] / x < 1.6 and abs(got[t][1] - y) < .8 for t, x, y in zip(tokens, p, odds))
        note(f"Tự kiểm {m}: {'khớp với máy A30' if same else 'KHÁC máy A30, vẫn chạy tiếp nhưng cần xem lại'}:", ', '.join(f'{t}: {got.get(t)}' for t in tokens))
    run.tries.clear()
    run.bad.clear()
    note('Tự kiểm xong.')


def main(out='ket_qua', mode=''):
    short = mode == 'rehearsal'
    run, card = Run(out), cards()
    memory = {c: free(c) for c in card}
    cores = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 8
    most = max(1, (cores - 1) // len(card))
    slots = {c: max(1, min(8, most, int(os.environ.get('WORKERS') or 8), int((memory[c][0] - SPARE) // NEED))) for c in card}
    note('Card:', '; '.join(f'{c}: trống {a:.0f}/{b:.0f} GB, {slots[c]} tiến trình' for c, (a, b) in memory.items()), f'| {cores} nhân CPU')
    models = Models()
    while not all(m in models for m in (*plan.TWO, 'scorer')):
        for m in (*plan.TWO, 'scorer'):
            if m in models.lost:
                raise SystemExit(f'Thiếu mô hình bắt buộc: {models.lost[m]}')
        time.sleep(5)
    (run.out / 'models.json').write_text(json.dumps(dict(models), indent=1))
    check(run, models, card[0], slots[card[0]], short)
    levels = plan.cells()
    if short:
        dev = [(d, a, s, i) for d, s, n, arms in (('dev50', 1, 2, 'openfirst beta0 lfstart2 det_post egi_paper tlc_off32 daedal srd'), ('infchat', 101, 1, 'openfirst det_post taps')) for i in sorted(plan.ids(d))[:n] for a in arms.split()]
        levels = [[(m, *c) for m in ('dream_base', 'llada_base') for c in dev], [(m, d, a, s, i) for m in plan.LEFT for d, s in (('dev50', 1), ('infchat', 101)) for i in sorted(plan.ids(d))[:2] for a in ('ar06', 'ar10')]]
        plan.TIMED = (plan.TIMED[0][:1], 'openfirst det_post', {'dev50': 2})
    note(f'Bắt đầu: {sum(map(len, levels))} ô, {len(levels)} mức.')

    def after(level):
        note(f'Xong mức {level + 1}/{len(levels)}: {plan.LEVELS[level][0]}')
        (run.out / 'models.json').write_text(json.dumps(dict(models), indent=1))
        if memory[card[0]][0] > slots[card[0]] * NEED + SPARE:  # otherwise only at the end, when the card is free
            run.tables(card[0])
    run.go(levels, models, slots, 'cells.jsonl', after, lambda k: f'mức {k + 1}/{len(levels)}: {plan.LEVELS[k][0]}')
    if run.report:
        run.report.wait()
    note('Đo thời gian: một tiến trình, chạy một mình trên card.')
    names, arms, sizes = plan.TIMED
    for m in names:
        run.go([[(m, d, a, 1 if d == 'dev50' else 101, i) for d, n in sizes.items() for i in sorted(plan.ids(d))[:n] for a in arms.split()]], models, {card[0]: 1}, 'timing.jsonl', title=lambda k: 'đo thời gian')
    (run.out / 'models.json').write_text(json.dumps(dict(models), indent=1))
    run.tables(card[0], wait=True)
    note(f"XONG. Bảng: {run.out / 'BANG_B200.md'} | gửi lại tệp: {run.out / 'ket_qua_b200.tar.gz'} | {run.faults()}")


if __name__ == '__main__':
    main(*sys.argv[1:3])
