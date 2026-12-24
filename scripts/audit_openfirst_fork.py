"""Mechanism-only DEV checks. Re-score fresh and original suffixes without pooling.
Use PYTHONPATH=. python scripts/audit_openfirst_fork.py llada (or dream).
"""

import json
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from src.data_utils import load_frozen_dataset
from src.metrics.knowledge import match_coverageqa_group
from experiments.reach_dev.pool.lfcode import openfirst_fork_dev as fork


def measure(x, y, idx):
    n = len(idx)
    assert n >= 2
    ii, jj = np.indices((n, n))
    diag = ii == jj
    hit = np.array([[x[i] is not None and y[j] is not None for j in idx] for i in idx])
    equal = np.array([[x[i] == y[j] for j in idx] for i in idx])

    def delta(z):
        return z[diag].mean() - z[~diag].mean()

    return dict(
        var_hit=delta(hit),
        var_group=delta(hit & equal),
        gain=-delta(hit & ~equal),
        hit_disagree_shared=np.mean([(x[i] is None) != (y[i] is None) for i in idx]),
        hit_disagree_independent=np.mean(
            [(x[i] is None) != (y[j] is None) for i in idx for j in idx if i != j]
        ),
    )


def aggregate(rows):
    keys = sorted(rows[0])
    x = np.asarray([[v[k] for k in keys] for v in rows], float)
    idx = np.random.default_rng(42).integers(0, len(rows), (5000, len(rows)))
    stats = np.vstack([x.mean(0), np.percentile(x[idx].mean(1), [2.5, 97.5], axis=0)]).T
    # Ratio of prompt averages. Discard undefined replicates explicitly.
    means = np.vstack([x.mean(0), x[idx].mean(1)])
    same = means[:, keys.index("hit_disagree_shared")]
    indep = means[:, keys.index("hit_disagree_independent")]
    valid = indep[1:] > 0
    share = None
    if indep[0] > 0 and valid.any():
        share = [
            float(1 - same[0] / indep[0]),
            *np.percentile(
                1 - same[1:][valid] / indep[1:][valid], [2.5, 97.5]
            ).tolist(),
        ]
    return dict(
        n=len(x),
        estimate_lo_hi=dict(zip(keys, stats.tolist())),
        fraction_hit_variance=share,
        undefined_replicates=int((~valid).sum()),
    )


def audit(model):
    assert model in ("llada", "dream")
    tag = "" if model == "llada" else "_dream"
    folder = Path("headfork_dev" + tag)
    result = fork.score(tag, folder)
    if tag:
        tokdir = Path(
            "/dev/shm/dc_night_hf/models--Dream-org--Dream-v0-Instruct-7B/snapshots/05334cb9faaf763692dcf9d8737c642be2b2a6ae"
        )
        stops = {151643, 151645}
    else:
        tokdir = (
            Path.home()
            / "dc_hf/models--GSAI-ML--LLaDA-8B-Instruct/snapshots/08b83a6feb34df1a6011b80c3c00c7563e963b07"
        )
        stops = {126081, 126348}
    tok = AutoTokenizer.from_pretrained(
        str(tokdir), trust_remote_code=True, local_files_only=True
    )
    items = {
        r["id"]: r
        for r in load_frozen_dataset("coverageqa", allowed_ids=fork.manifest())
    }
    all_rows, rest = [], []
    n = 0

    def suffix(s):
        end = next((i for i, t in enumerate(s) if t in stops), len(s))
        return tuple(s[1:end])

    for q in sorted(fork.manifest()):
        a, _ = fork.source(tag, q)
        b = json.loads(
            (folder / f"dev50_chat_template_{fork.FRESH}_{q}_headfork.json").read_text()
        )
        x, y = a["groups"], b["groups"]
        z = measure(x, y, range(8))
        sx, sy = [[suffix(s) for s in c["ids"]] for c in (a, b)]
        z.update(
            suffix_changed_shared=np.mean([sx[i] != sy[i] for i in range(8)]),
            suffix_changed_independent=np.mean(
                [sx[i] != sy[j] for i in range(8) for j in range(8) if i != j]
            ),
            acc_a=np.mean([g is not None for g in x]),
            acc_b=np.mean([g is not None for g in y]),
        )
        z["suffix_gap"] = z["suffix_changed_independent"] - z["suffix_changed_shared"]
        all_rows.append(z)
        # Eligibility uses only the replayed token, before checking A or B's answer.
        keep = [
            i
            for i, s in enumerate(a["ids"])
            if s[0] not in stops
            and match_coverageqa_group(
                tok.decode(s[:1]), items[q]["answers"], items[q].get("category")
            )
            is None
        ]
        if len(keep) >= 2:
            n += len(keep)
            rest.append(measure(x, y, keep))
    result.update(full=aggregate(all_rows), unresolved=aggregate(rest), n_unresolved=n)
    assert np.isclose(
        result["estimate_lo_hi"]["gain_independent"][0],
        result["full"]["estimate_lo_hi"]["gain"][0],
    )
    return result


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1]), allow_nan=False))
