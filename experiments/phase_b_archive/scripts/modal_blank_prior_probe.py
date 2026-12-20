#!/usr/bin/env python3
"""CPSC premise probe: log-probability of the already generated tokens under the all-[MASK] canvas.

One forward pass per question and model. Reads the saved `entropy` stop-exact trajectories from the Volume and writes
`results/phase_b_cpsc_premise/{dream,llada}.npz`. Analysis and the decision rule: scripts/analyze_blank_prior.py.

    modal run --detach scripts/modal_blank_prior_probe.py

Dream only reproduces the stored first-step probabilities under the original conditions:

    MODAL_GPU=A100-40GB modal run --detach scripts/modal_blank_prior_probe.py \
        --families dream --batch 8 --out-name phase_b_cpsc_premise_a100
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path("/workspace/diffusion_collapse")
CACHE_MOUNT = Path("/mnt/dc-cache")
RUNS = CACHE_MOUNT / "results" / "phase_b_stop_exact"
VOLUME = modal.Volume.from_name(os.environ.get("MODAL_VOLUME_NAME", "diffusion-collapse-bf16"))
MODELS = {"dream": "Dream-org/Dream-v0-Instruct-7B", "llada": "GSAI-ML/LLaDA-8B-Instruct"}
MAX_NEW = 128

# Same pins as scripts/modal_phase_a_bf16.py, so the probe reproduces the forward passes of the stored runs.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.57.6",
        "accelerate==1.13.0",
        "bitsandbytes==0.49.2",
        "pyyaml==6.0.3",
        "scipy==1.16.3",
        "scikit-learn==1.8.0",
        "numpy==2.3.4",
        "huggingface_hub==0.36.2",
        "einops==0.8.2",
        "matplotlib==3.10.7",
        "sentencepiece>=0.2.0",
        "protobuf>=5.29.0",
        "safetensors>=0.4.5",
    )
    .env(
        {
            "HF_HOME": f"{CACHE_MOUNT}/hf",
            "HF_HUB_CACHE": f"{CACHE_MOUNT}/hf/hub",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONPATH": str(REMOTE_ROOT),
        }
    )
    .add_local_dir(ROOT / "configs", remote_path=str(REMOTE_ROOT / "configs"))
    .add_local_dir(ROOT / "data", remote_path=str(REMOTE_ROOT / "data"))
    .add_local_dir(ROOT / "src", remote_path=str(REMOTE_ROOT / "src"))
)

app = modal.App("diffusion-collapse-cpsc-premise")


@app.function(image=image, gpu=os.environ.get("MODAL_GPU", "L4"), cpu=4, memory=32768, timeout=40 * 60, retries=0, volumes={str(CACHE_MOUNT): VOLUME})
def probe(families: str = "dream,llada", batch: int = 1, out_name: str = "phase_b_cpsc_premise") -> dict:
    import numpy as np
    import torch

    from src.data_utils import format_prompt, load_frozen_dataset, load_protocol
    from src.model_loader import _dream_canvas, load_model_and_tokenizer, unload_model

    proto = load_protocol(REMOTE_ROOT / "configs/r6_protocol.yaml")
    items = {r["id"]: r for r in load_frozen_dataset("infinity_chat100", pilot_only=True)}
    out_dir = CACHE_MOUNT / "results" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "start", "gpu": torch.cuda.get_device_name(0), "batch": batch}), flush=True)
    summary = {}
    for family in families.split(","):
        model_id = MODELS[family]
        run = RUNS / f"se_{family}_entropy_stopexact"
        ids = [json.loads(line)["id"] for line in (run / "predictions.jsonl").read_text().splitlines()]
        model, tok = load_model_and_tokenizer(model_id, proto, is_diffusion=True, precision="bf16")
        mask_id = int(getattr(model.config, "mask_token_id", None) or 126336)

        log_priors = []
        for qid in ids:
            prompt = format_prompt(items[qid], proto, mode="chat_template", tokenizer=tok)
            enc = tok([prompt] * batch, return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to(model.device)
            prompt_len = input_ids.shape[1]
            with torch.no_grad():
                if family == "dream":
                    x, attn_arg, tok_idx = _dream_canvas(model, input_ids, enc["attention_mask"].to(model.device), MAX_NEW)
                    logits = model(x, attention_mask=attn_arg, tok_idx=tok_idx).logits
                    # Dream predicts position i from output i-1 (same shift as the sampler).
                    logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
                else:
                    x = torch.full((batch, prompt_len + MAX_NEW), mask_id, dtype=torch.long, device=model.device)
                    x[:, :prompt_len] = input_ids
                    logits = model(x, attention_mask=None, use_cache=False).logits
                log_priors.append(torch.log_softmax(logits[0, prompt_len:].float(), dim=-1).cpu())

        own, other = [], []
        for n, qid in enumerate(ids):
            gen = torch.from_numpy(np.load(run / "trajectories" / f"{qid}.npz")["gen_ids"].astype(np.int64))  # (8, 128)
            gather = lambda lp: torch.gather(lp.unsqueeze(0).expand(gen.shape[0], -1, -1), 2, gen.unsqueeze(-1)).squeeze(-1)
            own.append(gather(log_priors[n]).numpy())
            other.append(gather(log_priors[n - 1]).numpy())  # prior of a different question (positional control)
        np.savez_compressed(out_dir / f"{family}.npz", ids=np.array(ids), own=np.stack(own), other=np.stack(other))
        VOLUME.commit()
        summary[family] = {"questions": len(ids), "shape": list(np.stack(own).shape)}
        print(json.dumps({"event": "done", "family": family, **summary[family]}), flush=True)
        del log_priors
        unload_model(model)
        del model
    return summary


@app.local_entrypoint()
def main(families: str = "dream,llada", batch: int = 1, out_name: str = "phase_b_cpsc_premise") -> None:
    call = probe.spawn(families=families, batch=batch, out_name=out_name)
    print(json.dumps({"spawned": True, "object_id": call.object_id}))
