"""python stream.py JOB.py [GB]: runs one job with LLaDA on a card with little free memory. Some of the layers wait in the memory of the computer; each is copied to the card right before it is used. The weights and the
arithmetic are those of the whole model in bf16. GB: the most this process may take on the card."""
import os, runpy, sys, time
from pathlib import Path
import torch
from src import model_loader as ml
from experiments.reach_dev.pool.lfcode import b200_arms
GB = float(sys.argv[2]) if len(sys.argv) > 2 else 10.; ROOM = 3.  # ROOM: for the reads themselves


def load(path, *a, **k):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True); model = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval().requires_grad_(False)
    blocks = max((m for m in model.modules() if isinstance(m, torch.nn.ModuleList)), key=len); size = sum(p.numel() * 2 for p in blocks[0].parameters()) / 1e9; rest = sum(p.numel() * 2 for p in model.parameters()) / 1e9 - size * len(blocks)
    stay = max(0, min(len(blocks), int((GB - ROOM - rest) / size) - 1)); slot = [torch.empty_like(p, device='cuda') for p in blocks[0].parameters()]
    away = list(blocks)[stay:]; kept = [[p.data.pin_memory() for p in b.parameters()] for b in away]
    for b in away:
        for p in b.parameters(): p.data = torch.empty(0, dtype=p.dtype)
    model.to('cuda')
    for b, cpu in zip(away, kept):
        for p, s in zip(b.parameters(), slot): p.data = s  # all waiting layers share one place on the card
        def bring(module, args, cpu=cpu):
            for s, c in zip(slot, cpu): s.copy_(c, non_blocking=True)
        b.register_forward_pre_hook(bring)
    print(f'{stay} of {len(blocks)} layers stay on the card, {len(away)} are copied in; {torch.cuda.memory_allocated() / 1e9:.1f} GB', flush=True); return model, tok


torch.cuda.set_per_process_memory_fraction(GB * 1e9 / torch.cuda.get_device_properties(0).total_memory)
start = time.time(); ml.load_model_and_tokenizer = load; kit = b200_arms.setup('llada', Path(os.environ['LLADA'])); kit.tag = 'llada'; print('LOADED', round(time.time() - start), 's', flush=True)
runpy.run_path(sys.argv[1])['main'](kit, 'llada'); print('DONE', round(torch.cuda.max_memory_allocated() / 1e9, 2), 'GB at most', flush=True)
