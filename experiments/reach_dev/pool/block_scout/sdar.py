"""Fixed first-token SCOUT for SDAR-8B-Chat-b32. The three arms share the same
block mask, prompt, rank metric, nucleus sampler and number of denoising steps.
Verification is additional work, counted separately. No reference answers enter decoding.
"""
import time

import torch
from experiments.reach_dev.pool.lfcode import openfirst as cfg
from experiments.reach_dev.pool.m3plus.verdict import TAIL
from experiments.reach_dev.pool.supplement_3090.datasets import SIZE
from experiments.reach_dev.pool.supplement_3090.supplement_arms import (
    _det_seed, _sample_top_p, _yes_no_ids,
)
from src.data_utils import format_prompt, strip_generation_text
from src.llada_sampler import select_nonstop_positions
from src.metrics.knowledge import match_coverageqa_group

MASK, STOPS, BLOCK = 151669, (151645, 151643), 32


def layout(length, pad, device):
    # SDAR casts its mask to bool. True means visible (opposite to an additive mask).
    pos = torch.arange(length, device=device)
    block = pos // BLOCK
    valid = pos >= pad
    allowed = (block[:, None] >= block[None, :]) & valid[None, :]
    allowed |= (~valid[:, None]) & (pos[:, None] == pos[None, :])
    return allowed[None, None], (pos - pad).clamp_min(0)[None]


def truncate(row, limit):
    return row[:next((i for i, t in enumerate(row[:limit]) if t in STOPS), limit)]


class Batch:
    def __init__(self, kit, item):
        self.model, self.tok = kit.model, kit.tok
        self.device = self.model.device
        self.cost = dict(calls=0, sequences=0, tokens=0)
        self.prompt = self.encode(format_prompt(item, kit.proto, mode="chat_template", tokenizer=self.tok))
        self.pad = (-len(self.prompt)) % BLOCK
        self.prompt = [self.tok.pad_token_id] * self.pad + self.prompt
        self.question = (item.get("question") or item["query"]).replace(TAIL, "").strip().rstrip(".") + "."
        self.cache = {}

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def forward(self, x, pad, tail):
        b, length = x.shape
        if (length, pad) not in self.cache:
            self.cache[length, pad] = layout(length, pad, self.device)
        attn, pos = self.cache[length, pad]
        self.cost["calls"] += 1
        self.cost["sequences"] += b
        self.cost["tokens"] += x.numel()
        z = self.model(input_ids=x, attention_mask=attn.expand(b, -1, -1, -1),
                       position_ids=pos.expand(b, -1), use_cache=False, logits_to_keep=tail).logits
        return z[:, -tail:].float()

    def block(self, rows):
        x = torch.tensor([self.prompt + r for r in rows], device=self.device)
        z = self.forward(x, self.pad, BLOCK)
        z[..., MASK] = -torch.inf
        return z

    def finish(self, tokens):
        rows = [[t] + [MASK] * (BLOCK - 1) for t in tokens]
        for i in range(0, len(rows), 4):
            chunk = rows[i:i + 4]
            for row, t in zip(chunk, self.block(chunk)[:, 1].argmax(-1).tolist()):
                row[1] = t
            for row, rest in zip(chunk, self.block(chunk)[:, 2:cfg.LENGTH].argmax(-1).tolist()):
                row[2:cfg.LENGTH] = rest
        return [truncate(row, cfg.SHOWN) for row in rows]

    def check(self, answers):
        yes, no = _yes_no_ids(self.tok)
        if not yes or not no or set(yes) & set(no):
            raise ValueError("Missing or overlapping Yes/No token sets")
        say = [self.tok.decode(a, skip_special_tokens=True).strip().rstrip(".") or "-" for a in answers]

        def verdict(turns, names=None):
            text = self.tok.apply_chat_template([dict(role=r, content=c) for r, c in turns],
                                                tokenize=False, add_generation_prompt=True)
            ids = self.encode(text)
            suffix, at = [], []
            for i in range(len(names) if names else 1):
                if names:
                    suffix.extend(self.encode(("\n" if i else "") + f"{i+1}."))
                at.append(len(suffix))
                suffix.append(MASK)
            suffix.append(STOPS[0])
            pad = (-len(ids)) % BLOCK
            x = torch.tensor([[self.tok.pad_token_id] * pad + ids + suffix], device=self.device)
            z = self.forward(x, pad, len(suffix))[0, at]
            return (z[:, yes].logsumexp(-1) - z[:, no].logsumexp(-1)).tolist()

        def cut(x):
            return min(cfg.CAP, max(-cfg.CAP, x))

        total = [0.] * len(say)
        for template in cfg.ASK:
            for i, a in enumerate(say):
                turns = [(r, t.replace("{q}", self.question).replace("{a}", a)) for r, t in template]
                total[i] += cut(verdict(turns)[0])
        names = list(dict.fromkeys(say))
        both = dict.fromkeys(names, 0.)
        for order in (names, names[::-1]):
            listing = "\n".join(f"{i+1}. {a}" for i, a in enumerate(order))
            msg = cfg.LIST.replace("{q}", self.question).replace("{a}", listing)
            for a, v in zip(order, verdict([("user", msg)], order)):
                both[a] += v / 2
        return [(v + cut(both[a])) / 3 for v, a in zip(total, say)]

    def opening(self):
        p, ids = self.block([[MASK] * BLOCK])[0, 0].softmax(-1).topk(512)
        keep = [(t, w) for t, w, before in zip(ids.tolist(), p.tolist(), (p.cumsum(0)-p).tolist())
                if before < .95 and w > 0 and t not in STOPS][:cfg.MOST]
        if len(keep) < 2:
            return "decided", {}
        tokens, probs = map(list, zip(*keep))
        answers = self.finish(tokens[:cfg.OPEN])
        if 2 * sum(len(a) < cfg.SHOWN for a in answers) < len(answers):
            kind, odds = "open", []
            tokens, probs = tokens[:cfg.OPEN], probs[:cfg.OPEN]
        else:
            answers += self.finish(tokens[cfg.OPEN:])
            kind, odds = "closed", self.check(answers)
        w = torch.tensor(probs, dtype=torch.float64).log() / cfg.HEAT
        if odds:
            w += cfg.POWER * torch.tensor(odds, dtype=w.dtype)
        return kind, dict(tokens=tokens, p=probs, odds=odds, w=w.softmax(0).tolist(),
                          said=[self.tok.decode(a, skip_special_tokens=True) for a in answers])

    def draw(self, n, steps, seed, arm, options):
        dev, start = self.device, len(self.prompt)
        rng = torch.Generator(device=dev).manual_seed(seed)
        pos_rng = torch.Generator(device=dev).manual_seed(seed ^ 0x6A09E667)
        head_rng = torch.Generator(device=dev).manual_seed(seed ^ 0xBB67AE85)
        x = torch.tensor([self.prompt + [MASK] * n] * 8, device=dev)
        order = torch.zeros((8, n), device=dev, dtype=torch.long)
        stops = x.new_tensor(STOPS)
        assert n == steps * 2 and n % BLOCK == 0
        for offset in range(0, n, BLOCK):
            end = start + offset + BLOCK
            block = x[:, end-BLOCK:end]
            for j in range(BLOCK // 2):
                lg = self.forward(x[:, :end], self.pad, BLOCK)
                lg[..., MASK] = -torch.inf
                drawn, probs = _sample_top_p(lg.flatten(0, 1), .6, .95, rng)
                rank = probs.gather(1, drawn[:, None]).view(8, BLOCK)
                cand = drawn.view(8, BLOCK)
                masked = block == MASK
                if not offset and not j and options:
                    w = torch.tensor(options["w"], device=dev, dtype=torch.float64)
                    pick = torch.multinomial(w, 8, replacement=True, generator=head_rng)
                    cand[:, 0] = torch.where(torch.isin(cand[:, 0], stops), cand[:, 0],
                                             x.new_tensor(options["tokens"])[pick])
                if arm == "ord20":
                    stop = torch.isin(cand, stops)
                    sel = torch.stack([select_nonstop_positions(rank[i], masked[i], stop[i], 2, .2, pos_rng)[0]
                                       for i in range(8)])
                else:
                    rank.masked_fill_(~masked, -torch.inf)
                    if arm == "scout" and offset == 0:
                        active = ~torch.isin(block[:, :j], stops).any(dim=1)
                        rank[active, :cfg.LENGTH] = -torch.inf
                        rank[active, j] = 2.
                    sel = rank.topk(2, dim=1).indices
                block.scatter_(1, sel, cand.gather(1, sel))
                order.scatter_(1, sel + offset, offset // 2 + j + 1)
                del lg, probs
        if (order == 0).any() or (x[:, start:] == MASK).any():
            raise RuntimeError("Incomplete block")
        return x[:, start:].tolist(), order.tolist()


@torch.inference_mode()
def generate(kit, item, seed, arm, data):
    n, steps = SIZE[data]
    batch = Batch(kit, item)
    start = time.monotonic()
    kind, opts = batch.opening() if arm == "scout" else ("baseline", {})
    overhead = batch.cost["sequences"]
    ids, order = batch.draw(n, steps, _det_seed(item, seed), arm, opts)
    texts = [strip_generation_text(kit.tok.decode(truncate(r, n), skip_special_tokens=True),
                                   item["dataset"]) for r in ids]
    row = dict(model="sdar", data=data, arm=arm, seed=seed, id=item["id"], texts=texts,
               ids=ids, order=order, options=opts, kind=kind, look_rows=overhead,
               cost=batch.cost, seconds=round(time.monotonic()-start, 4), prompt_mode="chat_template")
    if data == "covtest":
        row.update(gold_count=len(item["answers"]), groups=[
            match_coverageqa_group(t, item["answers"], item.get("category")) if t else None for t in texts])
    return row
