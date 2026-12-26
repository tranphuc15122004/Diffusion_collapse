"""Single-model isolated worker subprocess for RTX 3090 (+ combined 3090+A4000 for LLaDA2.0-mini).

Protocol:
  stdin:  one JSON list of cells `[data, arm, seed, id]` per line
  stdout: one JSON result object per completed/failed cell (library prints redirected to stderr)
"""

from __future__ import annotations

import json
import os
import sys
import traceback


def main(model_name: str, model_path: str) -> None:
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # Redirect stray library stdout prints into stderr/log.

    def say(**payload: object) -> None:
        out.write(json.dumps(payload) + "\n")
        out.flush()

    import torch
    from experiments.reach_dev.pool.supplement_3090 import datasets, supplement_arms

    multi_gpu = model_name == "llada2_mini"
    kit = supplement_arms.setup(model_name, model_path, multi_gpu=multi_gpu)
    item_cache: dict[str, dict[str, dict]] = {}
    mem_gb = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9 if torch.cuda.is_available() else 0.0
    dev_str = f"{torch.cuda.get_device_name(0)} (x{torch.cuda.device_count()}) | torch {torch.__version__}" if torch.cuda.is_available() else "cpu"
    say(ready=model_name, device=dev_str, gigabytes=round(mem_gb, 1))

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        for cell in json.loads(line):
            data, arm, seed, qid = cell
            try:
                if data not in item_cache:
                    item_cache[data] = {r["id"]: r for r in datasets.load_dataset(data)}
                row = supplement_arms.generate(kit, item_cache[data][qid], int(seed), arm, data)
            except Exception as exc:
                say(cell=cell, error=traceback.format_exc()[-2000:], memory=isinstance(exc, torch.OutOfMemoryError))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                say(cell=cell, row=row)


if __name__ == "__main__":
    main(*sys.argv[1:3])
