"""Read-only export from a finished headstrat shard, skipping existing cell names."""
import io
import json
from pathlib import Path
import re
import tarfile
import modal

app = modal.App("headstrat-export")
volume = modal.Volume.from_name("diffusion-collapse-bf16", create_if_missing=False)


@app.function(volumes={"/data":volume},timeout=180,retries=0)
def export(shard: str, known: str = "") -> bytes:
    if not re.fullmatch(r"(808|909)_(dev_touched|val_unseen)",shard):
        raise ValueError(shard)
    base = Path("/data/results/headstrat")/shard
    seed,split = shard.split("_",1)
    files = sorted(base.glob("*.json"))
    if not (base/"complete").is_file() or len(files) != (150 if split=="dev_touched" else 100):
        raise RuntimeError(f"{shard} incomplete: {len(files)}")
    skip = set(known.split(","))
    out = io.BytesIO()
    with tarfile.open(fileobj=out,mode="w:gz") as tar:
        for f in files:
            if not re.fullmatch(seed+r"_covqa_[0-9]+_(lf_iid|lf_strat|egi|tlc10|det)\.json", f.name):
                raise ValueError(f.name)
            if f.name in skip:
                continue
            data = f.read_bytes()
            row = json.loads(data)
            assert row["split"]==split and row["seed"]==int(seed)
            info = tarfile.TarInfo(f.name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()
