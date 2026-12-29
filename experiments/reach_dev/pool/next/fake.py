"""A made-up model and tokenizer for the checks: they need no weights and no card. The model knows the answers of ANS with their chances and marks an answer Yes or No by a fixed hash of what it reads, so two programs get the
same marks only if they send it exactly the same rows. Nothing here says anything about real scores."""
import collections, hashlib, math, struct, types
import torch
KINDS = dict(llada=((126081, 126348), 126336, 126464), dream=((151643, 151645), 151666, 151936))


def make(family, answers):
    STOP, MASK, SIZE = KINDS[family]

    class Tok:  # one token for each character
        chat_template, name_or_path, all_special_ids, padding_side = 'x', 'made-up', list(STOP), 'left'
        eos_token_id = pad_token_id = STOP[0]; mask_token_id = MASK
        def one(self, s): return [198] if s.strip().lower() == 'yes' else [199] if s.strip().lower() == 'no' else [ord(c) % 197 for c in s]
        def __call__(self, s, add_special_tokens=False, return_tensors=None, padding=False, **k):
            if isinstance(s, str): return {'input_ids': self.one(s), 'attention_mask': [1] * len(s)}
            ids = [self.one(x) for x in s]; return {'input_ids': torch.tensor(ids), 'attention_mask': torch.ones(len(ids), len(ids[0]), dtype=torch.long)}
        def decode(self, ids, skip_special_tokens=False, **k): return ''.join(chr(i) for i in ([ids] if isinstance(ids, int) else [int(i) for i in ids]) if i < 197)
        def batch_decode(self, x, **k): return [self.decode(r) for r in x]
        def convert_ids_to_tokens(self, ids): return [chr(i) if i < 197 else '' for i in ids]
        def __len__(self): return SIZE
        def apply_chat_template(self, turns, **k): return ''.join(f"[{t['role'][0]}]{t['content']}" for t in turns) + '[a]'

    class Model(torch.nn.Module):
        def __init__(self): super().__init__(); self.w = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16)); self.config = types.SimpleNamespace(vocab_size=SIZE, mask_token_id=MASK)
        device, dtype = torch.device('cpu'), torch.bfloat16
        def forward(self, input_ids, attention_mask=None, position_ids=None, **k):
            z = torch.full((*input_ids.shape, SIZE), -30.)
            for r, row in enumerate(input_ids.tolist()):
                s = max(i for i in range(len(row) - 2) if row[i:i + 3] == [ord('['), ord('a'), ord(']')]) + 3; known = row[s:]
                fit = {a: p for a, p in answers.items() if all(t == MASK or (t == ord(a[i]) if i < len(a) else t in STOP) for i, t in enumerate(known))} or answers
                if len(known) > 3 and MASK in known:
                    for i, t in enumerate(known):
                        law = collections.Counter()
                        for a, p in fit.items(): law[ord(a[i]) if i < len(a) else STOP[1]] += p
                        total = sum(law.values())
                        for v, p in law.items(): z[r, s + i, v] = math.log(p / total)
                for i, t in enumerate(row):  # Yes and No
                    if t == MASK: h = struct.unpack('<I', hashlib.sha256(repr((row, i)).encode()).digest()[:4])[0] / 2 ** 32; z[r, i, 198], z[r, i, 199] = -20. + 6 * h, -20.
            return types.SimpleNamespace(logits=z.roll(-1, 1) if family == 'dream' else z)  # Dream reads token i at position i - 1

    return Model(), Tok()


def kit(family, answers):
    """the real set-up of a model family around the made-up model"""
    from src import model_loader as ml
    from experiments.reach_dev.pool.lfcode import b200_arms
    from experiments.reach_dev.pool.m3lf import run
    pair = make(family, answers); old = ml.load_model_and_tokenizer; ml.load_model_and_tokenizer = lambda *a, **k: pair; b200_arms.open_daedal = lambda: None
    try: k = b200_arms.setup(family, 'x')
    finally: ml.load_model_and_tokenizer = old
    k.tag = family; run.SIZE.update(dev50=(16, 8)); return k
