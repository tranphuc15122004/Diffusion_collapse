"""Resume a DEV pilot on a single explicitly isolated A30. No service management."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", choices=("reference", "nonstop", "safe", "collision",
                                               "joint", "bound", "boost", "frontier"))
    ap.add_argument("--uuid", required=True)
    args = ap.parse_args()
    if not args.uuid.startswith("GPU-") or os.getenv("CUDA_VISIBLE_DEVICES") != args.uuid:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES to the approved GPU UUID")
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    lock = (root / ".pilot.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    import transformers
    from scripts.replay_lfstart2_pcd import load_cells
    from src.data_utils import load_protocol
    from src.model_loader import load_model_and_tokenizer
    from src.pcd_dev_generation import generate, save, MODEL, REV
    from src.pcd_sampler import PCDConfig
    from src.rcd_sampler import build_role_lookup_table

    dev = torch.cuda.get_device_properties(0)
    if (torch.cuda.device_count() != 1 or dev.name != "NVIDIA A30" or
            str(dev.uuid).removeprefix("GPU-") != args.uuid[4:] or
            not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError(f"Unexpected device: {dev}")
    free = torch.cuda.mem_get_info()[0] / 2**30
    print(dev, free, "GiB free", flush=True)
    if free < 17:
        raise RuntimeError("Insufficient memory for BF16. No other GPU will be used.")
    cells = load_cells(root / "archive", [101], 30)
    proto = load_protocol(root / "configs/r6_protocol.yaml")
    snapshot = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REV
    if len(list(snapshot.glob("*.safetensors"))) != 6 or not (snapshot / "modeling_llada.py").is_file():
        raise RuntimeError("Incomplete pinned snapshot")
    model, tok = load_model_and_tokenizer(str(snapshot), proto, True, precision="bf16", revision=REV)
    if next(model.parameters()).dtype != torch.bfloat16:
        raise RuntimeError("Expected BF16")
    table = build_role_lookup_table(tok, model.config.vocab_size, [126081, 126348],
                                    mask_token_id=126336, device=model.device)
    for arm in args.arms:
        cfg = PCDConfig(solver_mode="paired_partner" if arm == "reference" else "paired_" + arm)
        path = root / "results/a30_pcd/101" / arm
        path.mkdir(exist_ok=True, parents=True)
        meta = dict(arm=arm, revision=REV, model=MODEL, config=cfg.to_dict(), seed=101,
                    device=dev.name, torch=str(torch.__version__), precision="bf16", draws=8,
                    steps=32, transformers=transformers.__version__, gpu_uuid=args.uuid, rank_chunk_size=2)
        metadata = path / "metadata.json"
        if metadata.exists() and json.loads(metadata.read_text()) != meta:
            raise ValueError("Run metadata changed")
        save(metadata, meta)
        hits, recall, groups = 0, 0., 0
        for j, (cell, item) in enumerate(cells):
            dest = path / f"101_{j:02}_{arm}.json"
            if dest.exists() and dest.with_suffix(".npz").exists():
                row = json.loads(dest.read_text())
                if row["id"] != item["id"] or row["item_seed"] != cell["item_seed"]:
                    raise ValueError("Mismatched prompt")
            else:
                start = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                row = generate(model, tok, proto, table, cfg, cell, item, arm, dest,
                               backend="ssh_a30_bf16", rank_chunk_size=2)
                row.update(seconds=time.monotonic() - start,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated())
                save(dest, row)
            h = [x for x in row["groups"] if x is not None]
            hits += len(h)
            groups += len(set(h))
            recall += len(set(h)) / row["gold_count"]
            print(arm, j+1, item["id"], len(h), round(row["seconds"], 2), flush=True)
        summary = dict(accuracy=hits/240, recall8=recall/30, total_hits=hits, distinct=groups)
        save(path / "complete.json", dict(cells=30, summary=summary))
        print("COMPLETE", arm, summary, flush=True)


if __name__ == "__main__":
    main()
