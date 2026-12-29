"""Build from repository root. Reuse the frozen A100 partner bundle unchanged."""
import hashlib
import gzip
import io
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
POOL = Path("experiments/reach_dev/pool")
files = {}
with tarfile.open(POOL/"llada2_mini/llada2_mini.tar.gz") as t:
    for m in t:
        if m.isfile() and m.name.startswith(("llada2_mini/src/", "llada2_mini/configs/",
                                             "llada2_mini/data/", "llada2_mini/experiments/")):
            files[m.name.split("/", 1)[1]] = t.extractfile(m).read()
for f in ["data/frozen/infinity_chat100.jsonl", "src/metrics/h1_h2.py",
          *(str(POOL/(s+".py")) for s in ["lfcode/b200_report","lfcode/final_report",
                                           "lfcode/night_tables","lfcode/parts_report",
                                           "m3lf/analyze","m3lf/open_text"])]:
    files[f] = Path(f).read_bytes()
for f in ("__init__.py","run.py","sdar.py","report.py","selftest.py"):
    files[str(POOL/"block_scout"/f)] = (HERE/f).read_bytes()
for f in ("run_all.sh","HUONG_DAN.md"):
    files[f] = (HERE/f).read_bytes()
files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k,v in sorted(files.items())).encode()
raw = io.BytesIO()
with tarfile.open(fileobj=raw,mode="w") as tar:
    for k,v in sorted(files.items()):
        info=tarfile.TarInfo("scout_block_b200/"+k)
        info.size,info.mode,info.mtime=len(v),0o755 if k.endswith(".sh") else 0o644,1798500000
        tar.addfile(info,io.BytesIO(v))
out=HERE/"scout_block_b200.tar.gz"
out.write_bytes(gzip.compress(raw.getvalue(),mtime=0))
print(out,len(files),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
