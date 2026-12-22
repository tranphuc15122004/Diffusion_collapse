"""Shared LLaDA pilot generation. No cloud SDK or GPU allocation on import."""
import json

REV = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
MODEL = "GSAI-ML/LLaDA-8B-Instruct"


def save(dest, obj):
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    temp.replace(dest)


def generate(model, tok, proto, table, cfg, cell, item, arm, dest, *, backend, rank_chunk_size=None):
    import numpy as np
    from src.llada_sampler import generate_llada_batch
    from src.data_utils import format_prompt, strip_generation_text
    from src.metrics.knowledge import match_coverageqa_group
    prompt = format_prompt(item, proto, mode="unified_fewshot", tokenizer=tok)
    out = generate_llada_batch(model, tok, [prompt] * 8, max_new_tokens=64, steps=32,
        alg="strict_tpp", temperature=.6, top_p=.95, rank_temperature=.6,
        rank_apply_top_p=False, exclude_mask_logit=True, seed=cell["item_seed"],
        pcd_enable=True, pcd_config=cfg, rcd_role_table=table, rank_chunk_size=rank_chunk_size)
    ids = out["gen_ids"].tolist()
    if out["nfe"] != 32 or len(ids) != 8 or any(len(x) != 64 or 126336 in x for x in ids):
        raise RuntimeError("Invalid LLaDA schedule")
    texts = [strip_generation_text(x, "coverageqa") for x in out["texts"]]
    groups = [match_coverageqa_group(x, item["answers"], item.get("category")) for x in texts]
    trace, telemetry = out["pcd_step_trace"], out["stage2_telemetry"]
    if telemetry["pcd_nonfinite_steps"] or len(trace["step_idx"]) != 256:
        raise ArithmeticError("Bad PCD trace")
    if np.max(trace["exp_D_Q"] - trace["exp_D_P"]) > 1.e-6:
        raise ArithmeticError("STOP risk increased")
    np.savez_compressed(dest.with_suffix(".npz"), **trace)
    return dict(id=item["id"], arm=arm, seed=cell["seed"], item_seed=cell["item_seed"],
                revision=REV, groups=groups, texts=texts, ids=ids, gold_count=len(item["answers"]),
                nfe=32, order=out["unmask_steps"].tolist(), telemetry=telemetry,
                backend=backend)
