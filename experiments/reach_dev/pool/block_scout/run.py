"""Single-GPU block diffusion supplement. Only complete eight-draft cells count."""
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
from types import SimpleNamespace

OUT = Path(os.environ.get("OUT", "ket_qua_block"))
ARMS = ("det", "ord20", "scout")
MODELS = {
    "sdar": ("JetLM/SDAR-8B-Chat-b32", "76fd4333a0c7e14a92e9873f05c295fd6954991a"),
    "mini": ("inclusionAI/LLaDA2.0-mini", "dad945cac317da394b390f82c7b40691d8a881ed"),
    "bge": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"),
}
CHECKS = {
    "sdar": {"tokenization_qwen2.py": "ce10fa3509652ad56a39b62dbafddb5441db1916f3b3525c7f2d5a302e4e6be4",
             "tokenization_qwen2_fast.py": "958d73f75598d7df843b36cf124068d471af9d76d17fe38e2fa8a0b46157bdb1",
             "modeling_sdar.py": "1b274a20da0952ea3f2d07274669da8a94a70f6c3c1614366b4d8e5128c9eb7a",
             "configuration_sdar.py": "eb2830b7c5841c05ad4450b8b15a968703afc890e432e12f2b0f1eb1625720c6"},
    "mini": {"modeling_llada2_moe.py": "b9cac6e6f46473ed6aa5785ac57c1931ae8a68499b1149cf9e5c39b12015f47f"},
}
SEEDS = (404, 505)
SIZES = {"covtest": (95, 64), "inftest": (50, 128)}
HERE = Path(__file__).parent
MODULE = "experiments.reach_dev.pool.block_scout.run"


def plan():
    splits = json.loads(Path("configs/split_manifest.json").read_text())["splits"]
    tasks = []
    for model, data in [("sdar", "covtest"), ("sdar", "inftest"), ("mini", "inftest")]:
        dataset = {"covtest": "coverageqa", "inftest": "infinity_chat100"}[data]
        ids = set(splits[dataset]["test_unseen"])
        frozen = [json.loads(line)["id"] for line in Path("data/frozen", dataset+".jsonl").read_text().splitlines()]
        ordered = [i for i in frozen if i in ids]
        if len(ordered) != len(ids) or len(ids) != SIZES[data][0]:
            raise ValueError("Incomplete split: " + dataset)
        tasks.extend((model, data, arm, seed, i) for seed in SEEDS for i in ordered for arm in ARMS)
    if len(tasks) != len(set(tasks)) or len(tasks) != 1170:
        raise ValueError("Unexpected duplicate or missing task")
    return tasks


def key(task):
    return "|".join(map(str, task))


def path(task):
    return OUT / "rows" / ("_".join(map(str, task)) + ".json")


def save(file, obj):
    file.parent.mkdir(exist_ok=True, parents=True)
    temp = file.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(file)


def validate(task, r):
    m, d, arm, seed, qid = task
    if (r["model"], r["data"], r["arm"], r["seed"], r["id"]) != task:
        raise ValueError("Wrong cell " + key(task))
    n = SIZES[d][1]
    mask = 151669 if m == "sdar" else 156895
    if len(r["texts"]) != 8 or not all(isinstance(t, str) for t in r["texts"]):
        raise ValueError("Expected eight drafts")
    if len(r["ids"]) != 8 or any(len(x) != n or mask in x for x in r["ids"]):
        raise ValueError("Incomplete generation")
    if d == "covtest" and (len(r["groups"]) != 8 or r["gold_count"] <= 0):
        raise ValueError("Missing gold groups")
    if r["cost"]["sequences"] != 8 * (n // 2) + r.get("look_rows", 0):
        raise ValueError("Sequence count mismatch")
    if m == "sdar" and arm == "scout" and any(o[0] != 1 for o in r["order"]):
        raise ValueError("SCOUT did not commit position one at the first step")
    return r


def load_rows(tasks):
    return {t: validate(t, json.loads(path(t).read_text())) for t in tasks if path(t).exists()}


def resolve(name):
    from huggingface_hub import snapshot_download
    repo, rev = MODELS[name]
    manual = os.getenv(name.upper()+"_DIR")
    folder = repo.split("/")[-1]
    roots = [Path(p) for p in (os.getenv("MODELS_DIR"), "models", "../models", "/workspace/models",
                                "/workspace/storage-shared/nlp/users/phuctd8/models",
                                "/workspace/storage-shared/models") if p]
    def filled(p):
        if not (p/"config.json").is_file():
            return False
        index = p/"model.safetensors.index.json"
        if index.exists():
            return all((p/f).is_file() for f in set(json.loads(index.read_text())["weight_map"].values()))
        return (p/"model.safetensors").is_file() or (p/"pytorch_model.bin").is_file()
    model = Path(manual) if manual else next((p/folder for p in roots if filled(p/folder)), None)
    if not model:
        patterns = ["*.json", "*.py", "*.model", "*.txt", "*.jinja", "*.safetensors"]
        if name == "bge":
            patterns = ["config.json", "model.safetensors", "pytorch_model.bin", "tokenizer*", "sentencepiece*", "special_tokens*"]
        model = Path(snapshot_download(repo, revision=rev, allow_patterns=patterns,
                                       local_files_only=os.getenv("NO_DOWNLOAD") == "1", max_workers=4))
    if not filled(model):
        raise FileNotFoundError(f"{model}: missing checkpoint weights")
    for filename, expected in CHECKS.get(name, {}).items():
        if hashlib.sha256((model/filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Unexpected {filename} in {model}. Use {repo}@{rev}")
    return str(model.resolve())


def setup(name, folder):
    import torch
    import transformers
    from experiments.reach_dev.pool.supplement_3090 import supplement_arms as partner
    from src.data_utils import load_protocol
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and BF16 required")
    print(name, torch.cuda.get_device_name(0), torch.__version__, transformers.__version__, flush=True)
    if name == "mini":
        return partner.setup("llada2_mini", folder)
    from src.model_loader import ensure_sdar_flash_attn_fallback
    ensure_sdar_flash_attn_fallback()
    tok = transformers.AutoTokenizer.from_pretrained(folder, trust_remote_code=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    if tok.convert_ids_to_tokens([151669,151645,151643]) != ["<|MASK|>", "<|im_end|>", "<|endoftext|>"]:
        raise RuntimeError("Unexpected SDAR tokenizer")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa").eval()
    return SimpleNamespace(model=model, tok=tok, proto=load_protocol("configs/r6_protocol.yaml"))


def worker(name, folder, rank, world):
    from experiments.reach_dev.pool.supplement_3090 import datasets, supplement_arms as partner
    from . import sdar
    tasks = [t for t in plan() if t[0] == name]
    todo = [t for t in tasks[int(rank)::int(world)] if not path(t).exists()]
    if not todo:
        return
    kit = setup(name, folder)
    items = {d: {r["id"]: r for r in datasets.load_dataset(d)} for d in SIZES}
    # One real cell of each arm and dataset first. These also count toward the final run.
    first = list({(t[1], t[2]): t for t in reversed(todo)}.values())[::-1]
    for task in first + [t for t in todo if t not in first]:
        _, d, arm, seed, qid = task
        try:
            item = items[d][qid]
            if name == "sdar":
                row = sdar.generate(kit, item, seed, arm, d)
            else:
                code = "llada2_" + ("openfirst" if arm == "scout" else arm)
                row = partner.generate(kit, item, seed, code, d)
                row.update(model=name, arm=arm, original_arm=code)
            save(path(task), validate(task, row))
            if task in first:
                print("OK", key(task), row["seconds"], "s", flush=True)
        except Exception:
            print("Failed", key(task), flush=True)
            raise


def package():
    tasks = plan()
    rows = load_rows(tasks)
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = OUT/"cells.tmp"
    with tmp.open("w") as f:
        for row in rows.values():
            print(json.dumps(row, ensure_ascii=False), file=f)
    tmp.replace(OUT/"cells.jsonl")
    save(OUT/"status.json", dict(finished=len(rows), total=len(tasks), missing=[key(t) for t in tasks if t not in rows]))
    archive = OUT/"ket_qua_block.tmp"
    with tarfile.open(archive, "w:gz", compresslevel=3) as tar:
        for filename in ("cells.jsonl", "status.json", "coverageqa.json", "sims.json", "summary.json", "BANG.md",
                         "run.json", "workers.log", "error.log"):
            if (OUT/filename).exists():
                tar.add(OUT/filename, arcname="ket_qua_block/"+filename)
        if Path("SHA256SUMS").exists():
            tar.add("SHA256SUMS", arcname="ket_qua_block/SHA256SUMS")
    archive.replace(OUT/"ket_qua_block.tar.gz")
    print(f'{len(rows)}/{len(tasks)} cells -> {OUT}/ket_qua_block.tar.gz', flush=True)


def stage(name):
    import torch
    import transformers
    tasks = [t for t in plan() if t[0] == name]
    start_count = len(load_rows(tasks))
    if start_count == len(tasks):
        print(name, "complete, skipping")
        return
    model = resolve(name)
    free = torch.cuda.mem_get_info(0)[0] / 2**30
    count = int(os.environ.get("WORKERS") or (2 if free >= 110 else 1))
    if count < 1 or count > 8:
        raise ValueError("WORKERS must be between 1 and 8")
    info = OUT/"run.json"
    meta = json.loads(info.read_text()) if info.exists() else {}
    spec = dict(repo=MODELS[name][0], revision=MODELS[name][1], torch=str(torch.__version__),
                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                source=hashlib.sha256(Path("SHA256SUMS").read_bytes()).hexdigest())
    if name in meta and meta[name] != spec and start_count:
        raise RuntimeError("Source or runtime changed. Use a separate OUT directory.")
    meta[name] = spec
    save(info, meta)
    print(name, "workers:", count, "pending:", len(tasks)-start_count, flush=True)
    procs = []
    started = time.monotonic()
    last = start_count
    with (OUT/"workers.log").open("a") as log:
        try:
            for i in range(count):
                procs.append(subprocess.Popen([sys.executable, "-u", "-m", MODULE, "worker", name, model,
                                              str(i), str(count)], stdout=log, stderr=log,
                                              env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                                                       HF_MODULES_CACHE=str(OUT.resolve()/f"modules_{i}"))))
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (0, None) for p in procs):
                    break
                time.sleep(5)
                n = sum(path(t).exists() for t in tasks)
                if n != last:
                    eta = (time.monotonic()-started)*(len(tasks)-n)/max(1, n-start_count)/60
                    print(f"{name} {n}/{len(tasks)}, ETA ~{eta:.0f} min", flush=True)
                    if n//100 != last//100:
                        package()
                    last = n
            if any(p.poll() != 0 for p in procs) or len(load_rows(tasks)) != len(tasks):
                raise RuntimeError("Worker error. Inspect workers.log then rerun. For OOM use WORKERS=1.")
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    if name == "sdar":
        from .report import panel
        save(OUT/"coverageqa.json", panel(load_rows(tasks), {}, name, "covtest"))
    package()


def main():
    command = sys.argv[1]
    if command == "check":
        counts = collections.Counter((t[0], t[1]) for t in plan())
        print(dict(counts), "1170 cells, 9360 drafts")
    elif command == "worker":
        worker(*sys.argv[2:])
    elif command == "pack":
        package()
    elif command in ("sdar", "mini"):
        stage(command)
    elif command == "report":
        from .report import report
        report()
        package()
    else:
        raise ValueError(command)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if sys.argv[1] not in ("worker", "check", "pack"):
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT/"error.log").write_text(traceback.format_exc())
            package()
        raise
