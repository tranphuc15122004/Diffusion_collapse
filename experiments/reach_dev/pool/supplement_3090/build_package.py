"""Pack a self-contained archive `openfirst_supplement_3090.tar.gz` for the RTX 3090 + RTX A4000 machine.

Tolerates missing `.git` (reads directly from disk). Does not touch any locked file.
Usage:
  python3 experiments/reach_dev/pool/supplement_3090/build_package.py
"""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
OUT_ARCHIVE = HERE / "openfirst_supplement_3090.tar.gz"
BOX = "openfirst_supplement_3090/"

INCLUDE_DIRS = [
    "src",
    "configs",
    "data/frozen",
    "experiments/reach_dev/pool/lfcode",
    "experiments/reach_dev/pool/m3lf",
    "experiments/reach_dev/pool/m3plus",
    "experiments/reach_dev/pool/newq2",
    "experiments/reach_dev/pool/supplement_3090",
    "results/option_a_calibration",
]

INCLUDE_FILES = [
    "data/short_answer_suite.jsonl",
    "data/short_test_30.jsonl",
    "experiments/__init__.py",
    "experiments/reach_dev/__init__.py",
    "experiments/reach_dev/pool/__init__.py",
    "experiments/reach_dev/rollout.py",
    "experiments/reach_dev/pool/b200/requirements.txt",
    "third_party/MANIFEST.json",
    "third_party/2-temps-dLLM/common/generation/generation.py",
    "third_party/DAEDAL/models/LLaDA_DAEDAL.py",
    "third_party/TAPS/src/llada_generate.py",
    "third_party/EOSER-ASS-RL/eval/generate.py",
    "third_party/Suppress-Release-Decoding/srd/decoding.py",
    "experiments/reach_dev/reports/OpenFirst_review_and_experiment_notes_2026-12-26.md",
    "experiments/reach_dev/pool/supplement_3090/outputs/contamination_audit.md",
    "experiments/reach_dev/pool/supplement_3090/outputs/contamination_audit.json",
    "experiments/reach_dev/pool/supplement_3090/outputs/noveltybench_bgem3_ari.md",
    "experiments/reach_dev/pool/supplement_3090/outputs/noveltybench_bgem3_ari.json",
]

SKIP_SUBSTRINGS = (
    "__pycache__",
    ".pyc",
    "openfirst_supplement_3090.tar.gz",
    "openfirst_b200.tar.gz",
    "/outputs/",
    ".DS_Store",
)


def _should_skip(rel: str) -> bool:
    return any(s in rel for s in SKIP_SUBSTRINGS)


def build() -> Path:
    entries: dict[str, bytes] = {}
    for rel_dir in INCLUDE_DIRS:
        p = ROOT / rel_dir
        if not p.exists():
            continue
        for f in sorted(p.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(ROOT).as_posix()
            if _should_skip(rel) or rel.endswith((".pdf", ".png", ".tar.gz")):
                continue
            entries[rel] = f.read_bytes()

    for rel_file in INCLUDE_FILES:
        p = ROOT / rel_file
        if p.exists():
            entries[rel_file] = p.read_bytes()

    # Include top-level requirements.txt convenience copy if absent
    if "requirements.txt" not in entries and "experiments/reach_dev/pool/b200/requirements.txt" in entries:
        entries["requirements.txt"] = entries["experiments/reach_dev/pool/b200/requirements.txt"]

    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in sorted(entries.items())).encode("utf-8")
    entries["SHA256SUMS"] = sums

    with tarfile.open(OUT_ARCHIVE, "w:gz") as tar:
        for rel, data in sorted(entries.items()):
            info = tarfile.TarInfo(BOX + rel)
            info.size = len(data)
            info.mode = 0o755 if rel.endswith(".sh") else 0o644
            info.mtime = 1766700000
            tar.addfile(info, io.BytesIO(data))

    size_mb = OUT_ARCHIVE.stat().st_size / 1e6
    sha = hashlib.sha256(OUT_ARCHIVE.read_bytes()).hexdigest()[:16]
    print(f"Built {OUT_ARCHIVE}: {len(entries)} files, {size_mb:.2f} MB, sha256={sha}")
    return OUT_ARCHIVE


if __name__ == "__main__":
    build()
