"""Bounded, detached Modal jobs for the paired LLaDA DEV pilot."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/workspace/pcd")
CACHE = Path("/mnt/dc-cache")
VOLUME = modal.Volume.from_name("diffusion-collapse-bf16", create_if_missing=False)
REV = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
MODEL = "GSAI-ML/LLaDA-8B-Instruct"
app = modal.App("pcd-llada-dev")
PAIRED = {"reference": "paired_partner", "nonstop": "paired_nonstop", "wait": "paired_all"}
COMPLETION = {arm: "paired_" + arm for arm in
              ("safe", "collision", "joint", "bound", "boost", "frontier")}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.6.0", "transformers==4.57.6", "accelerate==1.13.0",
                 "bitsandbytes==0.49.2", "pyyaml==6.0.3", "scipy==1.16.3",
                 "scikit-learn==1.8.0", "numpy==2.3.4", "huggingface_hub==0.36.2",
                 "einops==0.8.2", "matplotlib==3.10.7", "sentencepiece>=0.2.0",
                 "protobuf>=5.29.0", "safetensors>=0.4.5")
    .pip_install("pytest==8.4.2")
    .env({"HF_HOME": str(CACHE / "hf"), "HF_HUB_CACHE": str(CACHE / "hf/hub"),
          "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTHONPATH": str(REMOTE), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    .add_local_dir(ROOT / "src", remote_path=str(REMOTE / "src"),
                   ignore=lambda p: "__pycache__" in str(p) or str(p).endswith(".pyc"))
)
for rel in ("configs/r6_protocol.yaml", "configs/split_manifest.json",
            "data/frozen/coverageqa.jsonl", "scripts/replay_lfstart2_pcd.py",
            "tests/test_pcd_four_group.py", "tests/test_pcd_completion.py"):
    image = image.add_local_file(ROOT / rel, remote_path=str(REMOTE / rel))
image = image.add_local_dir(
    ROOT / "experiments/reach_dev/colab_runs/leftruns/lf19/refine/cells",
    remote_path=str(REMOTE / "archive/refine/cells"),
    ignore=lambda p: Path(p).suffix == ".json" and not (
        Path(p).name.startswith(("101_", "202_")) and Path(p).name.endswith("_LFstart2.json")))
image = image.add_local_dir(
    ROOT / "experiments/reach_dev/colab_runs/leftruns/lf19/replicate/cells",
    remote_path=str(REMOTE / "archive/replicate/cells"),
    ignore=lambda p: not (Path(p).name.startswith("404_") and Path(p).name.endswith("_LFstart2.json")))
common = dict(image=image, volumes={str(CACHE): VOLUME}, max_containers=1, retries=0)


def prepare(seed=101, completion=False):
    from huggingface_hub import snapshot_download
    os.chdir(REMOTE)
    sys.path.insert(0, str(REMOTE))
    from scripts.replay_lfstart2_pcd import load_cells
    assert len(load_cells(REMOTE / "archive", [seed], 30)) == 30
    dest = CACHE / "hf/hub/models--GSAI-ML--LLaDA-8B-Instruct/snapshots" / REV
    if len(list(dest.glob("*.safetensors"))) != 6 or not (dest / "modeling_llada.py").exists():
        print("Fetching model on CPU", flush=True)
        snapshot_download(MODEL, revision=REV, max_workers=4,
                          allow_patterns=["*.py", "*.json", "*.safetensors", "*.model", "*.txt"])
        VOLUME.commit()
    if not all((dest / f"model-{n:05d}-of-00006.safetensors").is_file() for n in range(1, 7)):
        raise RuntimeError("Incomplete LLaDA snapshot")
    print("Cache ready", flush=True)
    tests = ["tests/test_pcd_four_group.py"]
    if completion:
        tests.append("tests/test_pcd_completion.py")
    subprocess.run([sys.executable, "-m", "pytest", "-q", *tests],
                   cwd=REMOTE, check=True)


@app.function(**common, timeout=1200)
def preflight(completion: bool = False):
    prepare(completion=completion)


@app.function(**common, gpu="L4", timeout=1800, scaledown_window=2)
def gpu_run(arm: str, seed: int = 101, pilot: str = ""):
    validate_request(arm, seed, pilot)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.chdir(REMOTE)
    sys.path.insert(0, str(REMOTE))
    import gzip
    import torch
    from src.pcd_dev_generation import generate, save, REV as generation_rev, MODEL as generation_model
    assert (generation_rev, generation_model) == (REV, MODEL)
    from scripts import replay_lfstart2_pcd as replay
    from src.model_loader import load_model_and_tokenizer
    from src.data_utils import load_protocol
    from src.pcd_sampler import PCDConfig
    from src.rcd_sampler import build_role_lookup_table

    device = torch.cuda.get_device_name()
    print("GPU", arm, device, torch.__version__, flush=True)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is required")
    mode = (PAIRED | COMPLETION).get(arm, "conditional_qz" if arm == "partner" else "four_group")
    cfg = PCDConfig(solver_mode=mode)
    proto = load_protocol(REMOTE / "configs/r6_protocol.yaml")
    cells = replay.load_cells(REMOTE / "archive", [seed], 30)
    version = "v3" if arm in COMPLETION else "v2" if arm in PAIRED else "v1"
    root = CACHE / f"results/pcd_dev{seed}_{version}" / arm
    root.mkdir(exist_ok=True, parents=True)
    meta = dict(arm=arm, revision=REV, model=MODEL, config=cfg.to_dict(), seed=seed,
                device=device, torch=str(torch.__version__), precision="bf16", draws=8, steps=32)
    if (root / "metadata.json").exists() and json.loads((root / "metadata.json").read_text()) != meta:
        raise ValueError("Cannot resume a different run")
    save(root / "metadata.json", meta)
    if (root / "complete.json").is_file():
        return "already complete"
    model, tok = load_model_and_tokenizer(MODEL, proto, True, precision="bf16", revision=REV)
    if next(model.parameters()).dtype != torch.bfloat16:
        raise ValueError("Unexpected weight precision")
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348],
                                    mask_token_id=126336, device=model.device)
    print("Model ready", arm, flush=True)
    records, audits, results = [], [], []
    for j, (cell, item) in enumerate(cells):
        start = time.monotonic()
        stem = f"{seed}_{j:02}_{arm}"
        if arm == "replay":
            dest = root / (stem + ".json.gz")
            if dest.exists():
                with gzip.open(dest, "rt") as f:
                    rows, checks = json.load(f)
            else:
                rows, checks = replay.replay_cell(model, tok, proto, table, cfg, cell, item)
                with gzip.open(root / "replay.partial", "wt") as f:
                    json.dump([rows, checks], f, allow_nan=False)
                (root / "replay.partial").replace(dest)
            records.extend(rows)
            audits.extend(checks)
            note = dict(positive=sum(r["w"] > 0 for r in rows),
                        outside=sum(r["written_outside_nucleus"] for r in checks))
        else:
            dest = root / (stem + ".json")
            if dest.exists():
                result = json.loads(dest.read_text())
            else:
                if arm in COMPLETION:
                    torch.cuda.reset_peak_memory_stats()
                result = generate(model, tok, proto, table, cfg, cell, item, arm, dest,
                                  backend="modal_l4_bf16")
                if arm in COMPLETION:
                    result.update(seconds=time.monotonic() - start,
                                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
                save(dest, result)
            results.append(result)
            note = dict(hits=sum(g is not None for g in result["groups"]),
                        active=result["telemetry"]["delay_active_step_rate"])
            if arm in PAIRED or arm in COMPLETION:
                import numpy as np
                with np.load(dest.with_suffix(".npz"), allow_pickle=False) as trace:
                    note.update(moved0=int(trace["moved0"].sum()), moved1=int(trace["moved1"].sum()),
                                tv0=float(trace["d0"].sum()))
        print(f"{arm} {j+1}/30 {item['id']} {time.monotonic()-start:.1f}s", note, flush=True)
        if j == 0 or (j+1) % 5 == 0:
            VOLUME.commit()
    if arm == "replay":
        summary = [replay.summarize(records, 101, i, scope)
                   for scope in ("histories", "observed_sources") for i in (0, 1)]
        replay.write_csv(root / "summary.csv", summary)
        replay.write_csv(root / "fidelity.csv", audits)
        replay.write_csv(root / "draws.csv", list(replay.draw_records(records)))
    else:
        hitsets = [[g for g in x["groups"] if g is not None] for x in results]
        summary = dict(accuracy=sum(map(len, hitsets))/240,
                       recall8=sum(len(set(h))/x["gold_count"] for h,x in zip(hitsets, results))/30,
                       total_hits=sum(map(len, hitsets)), distinct=sum(len(set(h)) for h in hitsets))
    save(root / "complete.json", dict(cells=30, summary=summary))
    VOLUME.commit()
    print("COMPLETE", arm, summary, flush=True)
    return json.dumps(summary)


def validate_request(arm, seed, pilot):
    if arm not in ("partner", "four", "replay", *PAIRED, *COMPLETION):
        raise ValueError(arm)
    if seed == 101:
        return
    if seed not in (202, 404) or arm not in COMPLETION or not pilot:
        raise ValueError("Follow-up requires the seed-101 CPU audit for this arm")
    audit = json.loads(pilot)
    if (audit["arm"] != arm or audit["seeds"] != [101] or audit["revision"] != REV
            or audit["n_questions"] != 30 or audit["promote"] is not True
            or audit.get("gates") != {"a3": True, "egi": True, "tlc10": True}):
        raise ValueError("Missing or failed pilot gate")


@app.function(**common, timeout=3300)
def launch(arm: str, seed: int = 101, pilot: str = ""):
    validate_request(arm, seed, pilot)
    prepare(seed, completion=arm in COMPLETION)
    return gpu_run.remote(arm, seed, pilot)
