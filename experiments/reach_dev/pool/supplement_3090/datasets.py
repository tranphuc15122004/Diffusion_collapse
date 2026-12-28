"""Unified dataset loader for OpenFirst supplement experiments (Groups B & C).

Uses exact SHA-256 sorting from `run_night.py` for `newq2rest` (63 unopened items).
Handles missing `newopen` cleanly via `FileNotFoundError` so the runner can skip gracefully.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
SPLIT_MANIFEST = ROOT / "configs" / "split_manifest.json"
NEWQ2_PATH = ROOT / "experiments" / "reach_dev" / "pool" / "newq2" / "newq2.jsonl"
DEFAULT_NEWOPEN_PATH = ROOT / "experiments" / "reach_dev" / "pool" / "newopen" / "newopen.jsonl"
NOVELTYBENCH_OPEN_PATH = HERE / "data" / "noveltybench_open_60.jsonl"
SHARED_PREFIX_PATH = HERE / "data" / "shared_prefix_40.jsonl"
SHORT_24_PATH = ROOT / "data" / "short_answer_suite.jsonl"
SHORT_30_PATH = ROOT / "data" / "short_test_30.jsonl"

# (max_new_tokens, steps)
SIZE: dict[str, tuple[int, int]] = {
    "covtest": (64, 32),
    "inftest": (128, 64),
    "dev50": (64, 32),
    "infdev": (128, 64),
    "short": (64, 32),
    "short_test": (64, 32),
    "newq2rest": (64, 32),
    "newopen": (128, 64),
    "shared_prefix": (64, 32),
}

CLOSED_DATASETS = frozenset({"covtest", "dev50", "newq2rest", "shared_prefix"})
OPEN_DATASETS = frozenset({"inftest", "infdev", "newopen"})
SHORT_DATASETS = frozenset({"short", "short_test"})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def resolve_newopen_path() -> Path:
    env_p = os.environ.get("NEWOPEN_PATH")
    if env_p:
        return Path(env_p)
    if DEFAULT_NEWOPEN_PATH.exists():
        return DEFAULT_NEWOPEN_PATH
    return NOVELTYBENCH_OPEN_PATH


def load_dataset(name: str) -> list[dict[str, Any]]:
    """Load one named dataset with stable ordering and normalized `split` tag."""
    if name not in SIZE:
        raise ValueError(f"Unknown dataset '{name}'. Expected one of {sorted(SIZE)}")

    if name == "short":
        return [dict(r, split="short24") for r in _read_jsonl(SHORT_24_PATH)]
    if name == "short_test":
        return [dict(r, split="short_test_30") for r in _read_jsonl(SHORT_30_PATH)]
    if name == "shared_prefix":
        return _read_jsonl(SHARED_PREFIX_PATH)
    if name == "newq2rest":
        all_rows = [dict(r, split="unopened") for r in _read_jsonl(NEWQ2_PATH)]
        ordered = sorted(all_rows, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())
        return ordered[120:]
    if name == "newopen":
        path = resolve_newopen_path()
        if not path.exists():
            raise FileNotFoundError(
                f"Unopened prompt file `newopen` not found at {path}. "
                "Request it from coauthor or set NEWOPEN_PATH=/path/to/newopen.jsonl."
            )
        rows = _read_jsonl(path)
        return [dict(r, split=r.get("split", "unopened"), dataset=r.get("dataset", "infinity_chat")) for r in rows]

    from src.data_utils import load_frozen_dataset

    manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))["splits"]
    if name == "covtest":
        ids = set(manifest["coverageqa"]["test_unseen"])
        rows = [dict(r, split="test_unseen") for r in load_frozen_dataset("coverageqa", allowed_ids=ids, allow_test_unseen=True)]
        assert len(rows) == len(ids) == 95
        return rows
    if name == "inftest":
        ids = set(manifest["infinity_chat100"]["test_unseen"])
        rows = [dict(r, split="test_unseen") for r in load_frozen_dataset("infinity_chat100", allowed_ids=ids, allow_test_unseen=True)]
        assert len(rows) == len(ids) == 50
        return rows
    if name == "dev50":
        which = {i: k for k in ("dev_touched", "val_unseen") for i in manifest["coverageqa"][k]}
        rows = [dict(r, split=which[r["id"]]) for r in load_frozen_dataset("coverageqa", allowed_ids=set(which))]
        assert len(rows) == 50
        return rows
    if name == "infdev":
        ids = set(manifest["infinity_chat100"]["dev_touched"])
        rows = [dict(r, split="dev_touched") for r in load_frozen_dataset("infinity_chat100", allowed_ids=ids)]
        assert len(rows) == 30
        return rows
    raise AssertionError(f"Unhandled dataset: {name}")


def dataset_ids(name: str) -> list[str]:
    return [r["id"] for r in load_dataset(name)]
