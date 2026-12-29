"""Offline smoke and regression tests, no download, no CUDA, no experiment writes."""
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import torch
from . import sdar, run, report
from experiments.reach_dev.pool.supplement_3090 import datasets, supplement_arms as mini
from src.data_utils import load_protocol


class Tok:
    pad_token_id = 0
    chat_template = "test"

    def apply_chat_template(self, *args, **kwargs):
        return "test"

    def __call__(self, s, **kwargs):
        if isinstance(s, list):
            x = torch.ones((len(s), 7), dtype=torch.long)
            return {"input_ids": x, "attention_mask": x}
        if s.strip().lower() in ("yes", "no"):
            return {"input_ids": [4 if s.strip().lower() == "yes" else 5]}
        return {"input_ids": [1, 2, 3]}

    def decode(self, ids, **kwargs):
        return "one two three"


class Toy(torch.nn.Module):
    device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.ones(1))
        self.short = False

    def forward(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep=0):
        b, n = input_ids.shape
        assert attention_mask.shape == (b, 1, n, n)
        logits = torch.full((b, logits_to_keep or n, 540), -30.)
        logits[..., 4:10] = 0.
        if self.short and n % 32 == 0:
            logits[:, 1::32, 533] = 15.
        return SimpleNamespace(logits=logits)


def main():
    torch.set_num_threads(1)
    tasks = run.plan()
    assert len(tasks) == 1170
    assert not any(t[:2] == ("mini","covtest") for t in tasks)
    a, p = sdar.layout(96, 11, "cpu")
    assert a[0,0,0,0] and not a[0,0,34,0] and a[0,0,32,63] and not a[0,0,32,64]
    assert p[0,11] == 0
    assert sdar.truncate([1,151643,2], 3) == [1] and sdar.truncate([151645,1], 3) == []
    kit = SimpleNamespace(model=Toy(), tok=Tok(), proto=load_protocol("configs/r6_protocol.yaml"),
                          mode="chat_template", name="llada2_mini")
    with patch.object(sdar, "MASK", 539), patch.object(sdar, "STOPS", (533,534)), \
         patch.object(mini, "LLADA2_STOP", 533), patch.object(mini, "LLADA2_MASK", 539):
        for d in ("covtest", "inftest"):
            item = datasets.load_dataset(d)[0]
            for arm in run.ARMS:
                r = sdar.generate(kit,item,404,arm,d)
                run.validate(("sdar",d,arm,404,item["id"]), r)
                assert all(539 not in seq for seq in r["ids"])
                assert all(sorted(o) == [i//2+1 for i in range(len(o))] for o in r["order"])
                if arm == "scout":
                    assert r["kind"] == "open"
                    assert sdar.generate(kit,item,404,arm,d)["ids"] == r["ids"]
                if d == "inftest":
                    name = "llada2_" + ("openfirst" if arm == "scout" else arm)
                    m = mini.generate(kit,item,404,name,d)
                    m.update(model="mini",arm=arm)
                    run.validate(("mini",d,arm,404,item["id"]), m)
        kit.model.short = True
        item = datasets.load_dataset("covtest")[0]
        r = sdar.generate(kit,item,404,"scout","covtest")
        assert r["kind"] == "closed" and r["options"]["odds"]
        run.validate(("sdar","covtest","scout",404,item["id"]), r)
    with TemporaryDirectory() as root, patch.object(run, "OUT", Path(root)):
        t = ("sdar","covtest","scout",404,item["id"])
        run.save(run.path(t), r)
        assert list(run.load_rows(tasks)) == [t]
        run.package()
        assert json.loads((Path(root)/"status.json").read_text())["finished"] == 1
    rows = {}
    for t in tasks:
        m,d,a,s,i = t
        if d != "covtest":
            continue
        groups = [0,1] if a == "scout" else [0,0]
        rows[t] = dict(r, groups=groups+[None]*6, gold_count=2)
    p = report.panel(rows, {}, "sdar", "covtest")
    assert p["means"]["scout"]["Acc"] == 25 and p["paired95"]["scout - det"]["MatchedAns"] == (1,1,1)
    print("PASS: both block backends, all arms, two stop IDs, closed/open checks, costs, resume, matched bootstrap.")


if __name__ == "__main__":
    main()
