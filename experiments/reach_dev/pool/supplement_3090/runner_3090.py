"""Resumable single-worker orchestrator for 1× RTX 3090 (24 GB) + 1× RTX A4000 (16 GB).

- Runs 7B/8B BF16 diffusion/AR generation on GEN_GPU (default 0 = RTX 3090).
- Runs BGE-M3 embedding (`sims.json`) on EMBED_GPU (default 1 = RTX A4000).
- Runs C2b (`llada2_mini`) spanning GEN_GPU,EMBED_GPU via `device_map="auto"`.
- Resumes cleanly from `out/cells.jsonl` and refreshes `out/REPORT_SUPPLEMENT.md` after every stage.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from experiments.reach_dev.pool.supplement_3090 import datasets, plan_3090, supplement_arms

SCORER = ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181")


def note(*args: Any) -> None:
    print(time.strftime("%d/%m %H:%M:%S"), *args, flush=True)


def cell_key(r: dict[str, Any] | tuple[str, str, str, int, str]) -> str:
    if isinstance(r, tuple):
        return f"{r[0]}|{r[1]}|{r[2]}|{r[3]}|{r[4]}"
    return f"{r['model']}|{r['data']}|{r['arm']}|{r['seed']}|{r['id']}"


def _whole_model(folder: Path) -> bool:
    if not (folder / "config.json").exists():
        return False
    idx = next(iter(folder.glob("*.index.json")), None)
    names = set(json.loads(idx.read_text())["weight_map"].values()) if idx else {p.name for p in (*folder.glob("*.safetensors"), *folder.glob("pytorch_model*.bin"))}
    return bool(names) and all((folder / n).exists() for n in names)


def find_or_fetch_model(name: str, repo: str, rev: str | None) -> str:
    short = repo.split("/")[1]
    roots = [
        os.environ.get("MODELS_DIR"),
        "models",
        "/workspace/storage-shared/nlp/users/phuctd8/models",
        "/workspace/storage-shared/models",
    ]
    for root in filter(None, roots):
        for cand_name in (short, short.replace("Llama-3.1", "Meta-Llama-3.1"), repo.replace("/", "--")):
            p = Path(root) / cand_name
            if _whole_model(p):
                return str(p)
    from huggingface_hub import snapshot_download

    for kw in (dict(local_files_only=True), dict(local_files_only=True, cache_dir="models/hub")):
        try:
            p = snapshot_download(repo, revision=rev, **kw)
            if _whole_model(Path(p)):
                return p
        except Exception:
            pass
    if os.environ.get("NO_DOWNLOAD"):
        raise RuntimeError(f"NO_DOWNLOAD set and {repo} not found locally")
    left_gb = shutil.disk_usage(".").free / 1e9
    need_gb = 3 if repo == SCORER[0] else (36 if name == "llada2_mini" else 17)
    if left_gb < need_gb + 5:
        raise RuntimeError(f"Need ~{need_gb} GB free disk for {repo}, only {left_gb:.1f} GB available")
    target = Path("models") / short
    skip = ["*.onnx*", "onnx/*", "original/*", "*.gguf", "imgs/*", "*.pdf", "*.jpg", "*.png"]
    if repo == SCORER[0]:
        skip += ["colbert_linear.pt", "sparse_linear.pt"]
    note(f"Downloading {repo} -> {target} ...")
    snapshot_download(repo, revision=rev, local_dir=str(target), ignore_patterns=skip)
    if not _whole_model(target):
        raise RuntimeError(f"Incomplete download for {repo}")
    return str(target)


def load_done_keys(cells_path: Path) -> set[str]:
    done: set[str] = set()
    if not cells_path.exists():
        return done
    with open(cells_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(cell_key(json.loads(line)))
            except ValueError:
                continue
    return done


def embed_open_cells(cells_path: Path, sims_path: Path, embed_gpu: str) -> None:
    """Compute missing BGE-M3 cosine similarity matrices on EMBED_GPU (RTX A4000)."""
    if not cells_path.exists():
        return
    has_open = False
    existing = json.loads(sims_path.read_text(encoding="utf-8")) if sims_path.exists() else {}
    with open(cells_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("data") in datasets.OPEN_DATASETS and cell_key(r) not in existing:
                has_open = True
                break
    if not has_open:
        return
    scorer_path = find_or_fetch_model("scorer", SCORER[0], SCORER[1])
    code = f"""
import json, torch
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
cells_p, sims_p, model_p = Path({str(cells_path)!r}), Path({str(sims_path)!r}), {scorer_path!r}
S = json.loads(sims_p.read_text()) if sims_p.exists() else {{}}
OPEN = set({sorted(datasets.OPEN_DATASETS)!r})
todo = {{}}
for line in cells_p.open():
    try: r = json.loads(line)
    except ValueError: continue
    k = f"{{r['model']}}|{{r['data']}}|{{r['arm']}}|{{r['seed']}}|{{r['id']}}"
    if r.get('data') in OPEN and k not in S:
        todo[k] = [(t or '').strip() for t in r['texts']]
if todo:
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(model_p)
    mdl = AutoModel.from_pretrained(model_p, dtype=torch.float32).eval().to(dev)
    texts = sorted({{t for v in todo.values() for t in v}}, key=len)
    vec = {{}}
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            b = texts[i:i+32]
            enc = tok([t or ' ' for t in b], padding=True, truncation=True, max_length=512, return_tensors='pt').to(dev)
            emb = torch.nn.functional.normalize(mdl(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu()
            vec.update(zip(b, emb))
    for k, v in todo.items():
        x = torch.stack([vec[t] for t in v])
        S[k] = [[round(float(z), 4) for z in row] for row in x @ x.T]
    sims_p.write_text(json.dumps(S))
    print('Embedded', len(todo), 'new open-ended cells')
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=embed_gpu, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    note(f"Embedding open-ended cells with BGE-M3 on GPU {embed_gpu} ...")
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def run_model_batch(
    model_name: str,
    model_path: str,
    cells: list[tuple[str, str, str, int, str]],
    cells_path: Path,
    failed_list: list[dict[str, Any]],
    gpu_env: str,
    log_path: Path,
) -> None:
    """Spawn one isolated worker subprocess for `model_name`, run all `cells`, and exit to free VRAM."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_env, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    note(f"Starting worker `{model_name}` on CUDA_VISIBLE_DEVICES={gpu_env} for {len(cells)} cells")
    with open(log_path, "a", encoding="utf-8") as wlog:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "experiments.reach_dev.pool.supplement_3090.worker_3090", model_name, model_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=wlog,
            text=True,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            proc.wait()
            raise RuntimeError(f"Worker `{model_name}` died before ready. Check {log_path}")
        ready = json.loads(ready_line)
        note(f"Worker ready: {ready}")

        t0 = time.monotonic()
        done_n = 0
        with open(cells_path, "a", encoding="utf-8") as fout:
            # Feed cells one-by-one for immediate checkpointing and clean progress logs
            for _, data, arm, seed, qid in cells:
                proc.stdin.write(json.dumps([[data, arm, seed, qid]]) + "\n")
                proc.stdin.flush()
                res_line = proc.stdout.readline()
                if not res_line:
                    failed_list.append({"cell": [model_name, data, arm, seed, qid], "error": "worker crashed"})
                    break
                res = json.loads(res_line)
                if "row" in res:
                    fout.write(json.dumps(res["row"]) + "\n")
                    fout.flush()
                else:
                    failed_list.append({"cell": [model_name, data, arm, seed, qid], "error": res.get("error", "unknown")[:400]})
                    note(f"WARN failed {model_name}/{data}/{arm}/{seed}/{qid}: {res.get('error', '')[:160]}")
                done_n += 1
                if done_n % 25 == 0 or done_n == len(cells):
                    rate = done_n / max(1e-3, time.monotonic() - t0)
                    eta_m = (len(cells) - done_n) / max(rate, 1e-6) / 60.0
                    note(f"  [{model_name}] {done_n}/{len(cells)} cells ({rate*60:.1f}/min, ETA {eta_m:.1f} min)")
        proc.stdin.close()
        proc.wait()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="RTX 3090 + A4000 supplement runner")
    ap.add_argument("out", help="Output directory (cells.jsonl, sims.json, REPORT_SUPPLEMENT.md)")
    ap.add_argument("--stages", default="default", help="Comma-separated stages, 'default', or 'all'")
    ap.add_argument("--gen-gpu", default=os.environ.get("GEN_GPU", "0"))
    ap.add_argument("--embed-gpu", default=os.environ.get("EMBED_GPU", "1"))
    ap.add_argument("--merged", default=os.environ.get("MERGED_DIR", ""), help="Optional coauthor merged/ dir for report diffs")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells_path = out_dir / "cells.jsonl"
    sims_path = out_dir / "sims.json"
    failed_path = out_dir / "failed.json"
    wlog_path = out_dir / "workers.log"

    stages = plan_3090.parse_stages(args.stages)
    note(f"Running stages: {stages} (gen_gpu={args.gen_gpu}, embed_gpu={args.embed_gpu})")
    done_keys = load_done_keys(cells_path)
    note(f"Resuming: {len(done_keys)} cells already in {cells_path}")
    failed_list: list[dict[str, Any]] = json.loads(failed_path.read_text()) if failed_path.exists() else []
    model_paths: dict[str, str] = {}
    skipped_models: set[str] = set()

    for st in stages:
        desc, multi_gpu, _ = plan_3090.STAGES[st]
        cells, warns = plan_3090.expand_stage(st, skip_missing=True)
        for w in warns:
            note(f"SKIP notice ({st}): {w}")
        pending = [c for c in cells if cell_key(c) not in done_keys]
        note(f"=== Stage {st}: {desc} ({len(pending)}/{len(cells)} pending) ===")
        if not pending:
            continue

        by_model: dict[str, list[tuple[str, str, str, int, str]]] = collections.defaultdict(list)
        for c in pending:
            by_model[c[0]].append(c)

        for m, m_cells in by_model.items():
            if m in skipped_models:
                continue
            if m not in model_paths:
                repo, rev, _ = supplement_arms.MODELS[m]
                try:
                    model_paths[m] = find_or_fetch_model(m, repo, rev)
                except Exception as exc:
                    note(f"SKIP model `{m}` ({repo}): {exc}")
                    skipped_models.add(m)
                    continue
            gpu_env = f"{args.gen_gpu},{args.embed_gpu}" if (multi_gpu and args.embed_gpu != args.gen_gpu) else str(args.gen_gpu)
            run_model_batch(m, model_paths[m], m_cells, cells_path, failed_list, gpu_env, wlog_path)
            done_keys = load_done_keys(cells_path)
            failed_path.write_text(json.dumps(failed_list, indent=2))

        if any(c[1] in datasets.OPEN_DATASETS for c in pending):
            try:
                embed_open_cells(cells_path, sims_path, str(args.embed_gpu))
            except Exception as exc:
                note(f"WARN embed failed (will retry next stage): {exc}")

        rep_cmd = [sys.executable, "-m", "experiments.reach_dev.pool.supplement_3090.report_supplement", str(out_dir)]
        if args.merged:
            rep_cmd += ["--merged", args.merged]
        subprocess.run(rep_cmd, check=False)

    note(f"Finished stages {stages}. Output: {out_dir / 'REPORT_SUPPLEMENT.md'}")


if __name__ == "__main__":
    main()
