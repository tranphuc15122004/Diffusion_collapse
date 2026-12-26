"""Thin adapters calling unmodified official upstream baseline repositories in `third_party/`."""

from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import ModuleType
from typing import Any, Iterator, Sequence

import torch

from src.official_baselines.egi_paper import generate_egi_paper_batch
from src.official_baselines.proxies import ForwardCounterProxy, official_runtime_guards

ROOT = Path(__file__).resolve().parent.parent.parent
THIRD_PARTY_DIR = ROOT / "third_party"
MANIFEST_PATH = THIRD_PARTY_DIR / "MANIFEST.json"

OFFICIAL_BASELINE_ALGS: tuple[str, ...] = (
    "official_tlc",
    "official_tct",
    "official_srd",
    "official_daedal",
    "official_taps",
    "official_eoser",
    "egi_paper",
)

_ALG_TO_REPO: dict[str, str] = {
    "official_tlc": "2-temps-dLLM",
    "official_tct": "2-temps-dLLM",
    "official_srd": "Suppress-Release-Decoding",
    "official_daedal": "DAEDAL",
    "official_taps": "TAPS",
    "official_eoser": "EOSER-ASS-RL",
}

_MODULE_CACHE: dict[str, ModuleType] = {}

# Reference input-embedding weight std of GSAI-ML/LLaDA-8B-Instruct, to which
# upstream `third_party/TAPS/src/llada_generate.py` calibrates absolute Gaussian noise.
_LLADA_REF_EMB_WEIGHT_STD: float = 0.12331
_TAPS_EMB_STD_CACHE: dict[tuple[int, tuple[int, ...]], float] = {}


def _resolve_taps_effective_sigma(
    model: Any,
    arch: str,
    raw_sigma: float,
) -> tuple[float, float, float | None]:
    """Scale TAPS embedding noise std to match LLaDA-equivalent SNR across backbones.

    Returns `(eff_sigma, scale_factor, emb_weight_std)`. For `arch == "llada"`,
    returns `(raw_sigma, 1.0, None)` so upstream behavior is unmodified.
    Computes `emb_std` on CPU with caching so it consumes zero GPU VRAM.
    """
    raw = float(raw_sigma)
    if arch == "llada":
        return raw, 1.0, None
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    weight = getattr(emb, "weight", None) if emb is not None else None
    if weight is not None:
        cache_key = (int(weight.data_ptr()), tuple(int(d) for d in weight.shape))
        if cache_key in _TAPS_EMB_STD_CACHE:
            emb_std = _TAPS_EMB_STD_CACHE[cache_key]
        else:
            emb_std = float(weight.detach().to(device="cpu", dtype=torch.float32).std().item())
            if math.isfinite(emb_std) and emb_std > 0.0:
                _TAPS_EMB_STD_CACHE[cache_key] = emb_std
        if math.isfinite(emb_std) and emb_std > 0.0:
            scale = emb_std / _LLADA_REF_EMB_WEIGHT_STD
            return raw * scale, float(scale), emb_std
    return raw, 1.0, None


def load_third_party_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing third_party manifest: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def get_official_baseline_provenance(alg: str) -> dict[str, Any]:
    if alg == "egi_paper":
        return {
            "alg": "egi_paper",
            "source_type": "paper_faithful_no_official_repo",
            "paper": "Low-Confidence Remasking Traps Flexibility: Realizing Arbitrary-Order Potential for Diverse Rollouts in Diffusion LLMs (Jeon et al., 2026)",
            "arxiv_id": "2609.34509",
            "repo_url": None,
            "commit_sha": None,
            "entrypoint": "src/official_baselines/egi_paper.py",
        }
    repo_name = _ALG_TO_REPO.get(alg)
    if repo_name is None:
        raise ValueError(f"Unknown official baseline alg: {alg}")
    manifest = load_third_party_manifest()
    info = dict(manifest["repos"][repo_name])
    info["alg"] = alg
    info["source_type"] = "vendored_official_repo"
    return info


def _load_module_from_file(cache_key: str, file_path: Path) -> ModuleType:
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]
    if not file_path.exists():
        raise FileNotFoundError(f"Upstream baseline entrypoint not found: {file_path}")
    spec = importlib.util.spec_from_file_location(cache_key, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[cache_key] = mod
    spec.loader.exec_module(mod)
    _MODULE_CACHE[cache_key] = mod
    return mod


def _load_daedal_module() -> ModuleType:
    """Import upstream `third_party/DAEDAL/models/LLaDA_DAEDAL.py` without editing it.

    Only stubs unused `dllm_eval` base-class / registry imports (`sqlitedict`, `evaluate`)
    so the verbatim upstream `generate()` and `add_gumbel_noise()` execute cleanly.
    """
    cache_key = "_official_upstream_daedal"
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]

    ep = THIRD_PARTY_DIR / "DAEDAL" / "models" / "LLaDA_DAEDAL.py"
    if not ep.exists():
        raise FileNotFoundError(f"Upstream DAEDAL entrypoint not found: {ep}")

    stub_names = [
        "dllm_eval",
        "dllm_eval.api",
        "dllm_eval.api.instance",
        "dllm_eval.api.model",
        "dllm_eval.api.registry",
        "dllm_eval.models",
        "dllm_eval.models.utils",
        "dllm_eval.models.modeling_llada",
    ]
    saved_modules: dict[str, ModuleType | None] = {n: sys.modules.get(n) for n in stub_names}

    # Build minimal in-memory stubs strictly for unused class registration boilerplate.
    mod_root = ModuleType("dllm_eval")
    mod_api = ModuleType("dllm_eval.api")
    mod_inst = ModuleType("dllm_eval.api.instance")
    mod_inst.Instance = object  # type: ignore[attr-defined]
    mod_model = ModuleType("dllm_eval.api.model")
    mod_model.LM = object  # type: ignore[attr-defined]
    mod_model.TemplateLM = type("TemplateLM", (), {})  # type: ignore[attr-defined]
    mod_reg = ModuleType("dllm_eval.api.registry")
    mod_reg.register_model = lambda *names: (lambda cls: cls)  # type: ignore[attr-defined]
    mod_models = ModuleType("dllm_eval.models")
    mod_utils = ModuleType("dllm_eval.models.utils")
    mod_utils.get_dtype = lambda dt: dt  # type: ignore[attr-defined]
    mod_utils.configure_pad_token = lambda tok: tok  # type: ignore[attr-defined]
    mod_llada = ModuleType("dllm_eval.models.modeling_llada")
    mod_llada.LLaDAModelLM = object  # type: ignore[attr-defined]

    stub_map = {
        "dllm_eval": mod_root,
        "dllm_eval.api": mod_api,
        "dllm_eval.api.instance": mod_inst,
        "dllm_eval.api.model": mod_model,
        "dllm_eval.api.registry": mod_reg,
        "dllm_eval.models": mod_models,
        "dllm_eval.models.utils": mod_utils,
        "dllm_eval.models.modeling_llada": mod_llada,
    }
    try:
        sys.modules.update(stub_map)
        spec = importlib.util.spec_from_file_location(cache_key, str(ep))
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module spec from {ep}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[cache_key] = mod
        spec.loader.exec_module(mod)
        _MODULE_CACHE[cache_key] = mod
        return mod
    finally:
        for name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _resolve_device(model: Any) -> torch.device:
    dev = getattr(model, "device", None)
    if dev is not None:
        return torch.device(dev)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def _seed_torch(seed: int) -> None:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _resolve_primary_eos(tokenizer: Any, stop_token_ids: Sequence[int]) -> int:
    for sid in stop_token_ids:
        if sid is not None and int(sid) >= 0:
            return int(sid)
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        return int(eos)
    raise ValueError("Cannot resolve primary EOS token ID for official baseline adapter")


def _choose_block_length(max_new_tokens: int, block_length: int | None) -> int:
    if block_length is not None and int(block_length) > 0:
        blk = min(int(block_length), int(max_new_tokens))
    else:
        blk = min(32, int(max_new_tokens))
    if max_new_tokens % blk == 0:
        return blk
    # Largest divisor of max_new_tokens <= blk
    for cand in range(blk, 0, -1):
        if max_new_tokens % cand == 0:
            return cand
    return max_new_tokens


def _pack_standard_output(
    *,
    input_ids_cpu: torch.Tensor,
    gen_ids_cpu: torch.Tensor,
    tokenizer: Any,
    nfe: int,
    meta: dict[str, Any],
    final_gen_lengths: list[int] | None = None,
) -> dict[str, Any]:
    bsz, max_new = gen_ids_cpu.shape
    prompt_len = int(input_ids_cpu.shape[1])
    texts = [tokenizer.decode(gen_ids_cpu[b].tolist(), skip_special_tokens=False) for b in range(bsz)]
    out: dict[str, Any] = {
        "sequences": torch.cat([input_ids_cpu, gen_ids_cpu], dim=1),
        "gen_ids": gen_ids_cpu,
        "texts": texts,
        "prompt_len": prompt_len,
        "step_mask_entropy": torch.empty((bsz, 0), dtype=torch.float32),
        "unmask_steps": torch.zeros((bsz, max_new), dtype=torch.int32),
        "unmask_probs": torch.zeros((bsz, max_new), dtype=torch.float32),
        "nfe": int(nfe),
        "official_baseline_meta": meta,
    }
    if final_gen_lengths is not None:
        out["final_gen_lengths"] = final_gen_lengths
    return out


def _nucleus_filter_logits(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    """Apply top-p nucleus masking at `temperature` before upstream Gumbel-max sampling."""
    temp = float(temperature)
    p_cut = float(top_p)
    if temp <= 0.0 or not (0.0 < p_cut < 1.0):
        return logits
    logits_f = logits.float()
    scaled = logits_f / temp
    sorted_scaled, sorted_idx = torch.sort(scaled, dim=-1, descending=True)
    probs = torch.softmax(sorted_scaled, dim=-1)
    cum_before = probs.cumsum(dim=-1) - probs
    keep_sorted = cum_before < p_cut
    keep_sorted[..., 0] = True
    keep = torch.zeros_like(keep_sorted).scatter(-1, sorted_idx, keep_sorted)
    row_max = logits_f.masked_fill(~keep, -torch.inf).amax(dim=-1, keepdim=True)
    return (logits_f - row_max).masked_fill(~keep, -torch.inf)


@contextmanager
def _enforce_top_p_guard(
    upstream_module: Any | None,
    top_p: float,
    enabled: bool,
) -> Iterator[None]:
    """Optionally enforce nucleus top-p inside unmodified upstream `add_gumbel_noise`."""
    p_cut = float(top_p)
    if not enabled or not (0.0 < p_cut < 1.0) or upstream_module is None or not hasattr(upstream_module, "add_gumbel_noise"):
        yield
        return
    orig_fn = getattr(upstream_module, "add_gumbel_noise")

    def _wrapped_add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if float(temperature) <= 0.0:
            return orig_fn(logits, temperature)
        filtered = _nucleus_filter_logits(logits, temperature, p_cut)
        out = orig_fn(filtered, temperature)
        return out.masked_fill(filtered == -torch.inf, -torch.inf)

    setattr(upstream_module, "add_gumbel_noise", _wrapped_add_gumbel_noise)
    try:
        yield
    finally:
        setattr(upstream_module, "add_gumbel_noise", orig_fn)


@torch.no_grad()
def generate_official_baseline_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    alg: str,
    arch: str,
    max_new_tokens: int,
    steps: int,
    temperature: float = 0.6,
    top_p: float = 0.95,
    enforce_top_p: bool = False,
    rank_temperature: float = 0.6,
    block_length: int | None = None,
    tlc_tpos: float = 1.0,
    official_thres: float = 0.9,
    taps_sigma: float = 0.15,
    taps_psi: float = 1.0,
    taps_start: float = 0.05,
    taps_until: float = 0.95,
    taps_ban_special: bool = False,
    eoser_min_gamma: float = 0.4,
    egi_init_temp: float = 0.9,
    egi_entropy_temp: float = 1.0,
    exclude_mask_logit: bool = True,
    mask_token_id: int = 126336,
    stop_token_ids: Sequence[int] = (),
    seed: int = 42,
) -> dict[str, Any]:
    """Dispatch a generation batch to an unmodified official baseline or paper-faithful EGI."""
    if alg not in OFFICIAL_BASELINE_ALGS:
        raise ValueError(f"Unsupported official baseline alg='{alg}'. Expected one of {OFFICIAL_BASELINE_ALGS}")
    if alg == "egi_paper":
        return generate_egi_paper_batch(
            model,
            tokenizer,
            prompts,
            arch=arch,
            max_new_tokens=max_new_tokens,
            steps=steps,
            temperature=temperature,
            top_p=top_p,
            rank_temperature=rank_temperature,
            egi_init_temp=egi_init_temp,
            egi_entropy_temp=egi_entropy_temp,
            seed=seed,
            mask_token_id=mask_token_id,
            stop_token_ids=stop_token_ids,
            exclude_mask_logit=exclude_mask_logit,
        )

    device = _resolve_device(model)
    encoded = tokenizer(prompts, return_tensors="pt", padding=False, add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    input_ids_cpu = input_ids.detach().cpu()
    bsz, prompt_len = input_ids.shape
    primary_eos = _resolve_primary_eos(tokenizer, stop_token_ids)
    eff_block = _choose_block_length(max_new_tokens, block_length)

    _seed_torch(seed)

    if alg in ("official_tlc", "official_tct"):
        mod = _load_module_from_file(
            "_official_upstream_2temps",
            THIRD_PARTY_DIR / "2-temps-dLLM" / "common" / "generation" / "generation.py",
        )
        # generate_unified handles Dream's 1-token right shift natively when model_type == "Dream".
        proxy = ForwardCounterProxy(model, shift_logits=False, dream_attention=False)
        remasking = "TLC" if alg == "official_tlc" else "TCT"
        kwargs: dict[str, Any] = dict(
            model=proxy,
            prompt=input_ids,
            remasking=remasking,
            steps=int(steps) if alg == "official_tlc" else None,
            thres=float(official_thres) if alg == "official_tct" else None,
            temperature_pos=float(tlc_tpos),
            gen_length=int(max_new_tokens),
            block_length=int(eff_block),
            temperature=float(temperature),
            mask_id=int(mask_token_id),
            model_type="Dream" if arch == "dream" else "LLaDA",
            attention_mask=None,
        )
        with official_runtime_guards(mod, device), _enforce_top_p_guard(mod, top_p, enforce_top_p):
            res = mod.generate_unified(**kwargs)
        gen_ids_cpu = res.sequences[:, prompt_len : prompt_len + max_new_tokens].detach().cpu()
        return _pack_standard_output(
            input_ids_cpu=input_ids_cpu,
            gen_ids_cpu=gen_ids_cpu,
            tokenizer=tokenizer,
            nfe=proxy.nfe,
            meta={
                "alg": alg,
                "remasking": remasking,
                "block_length": int(eff_block),
                "temperature_pos": float(tlc_tpos),
                "thres": float(official_thres) if alg == "official_tct" else None,
                "enforce_top_p": bool(enforce_top_p),
                "upstream_steps_taken": [int(v) for v in res.steps_taken.detach().cpu().tolist()],
                "nfe": int(proxy.nfe),
            },
        )

    if alg == "official_srd":
        mod = _load_module_from_file(
            "_official_upstream_srd",
            THIRD_PARTY_DIR / "Suppress-Release-Decoding" / "srd" / "decoding.py",
        )
        proxy = ForwardCounterProxy(model, shift_logits=False, dream_attention=False)
        with official_runtime_guards(mod, device):
            canvas_np, srd_nfe, srd_ncommit = mod.srd(
                proxy,
                input_ids[:1],
                length=int(max_new_tokens),
                mask_id=int(mask_token_id),
                eos=int(primary_eos),
                config=None,
                shift=(arch == "dream"),
            )
        row_ids = torch.as_tensor(canvas_np, dtype=torch.long).reshape(1, -1)[:, :max_new_tokens]
        if row_ids.shape[1] < max_new_tokens:
            pad = torch.full((1, max_new_tokens - row_ids.shape[1]), int(primary_eos), dtype=torch.long)
            row_ids = torch.cat([row_ids, pad], dim=1)
        gen_ids_cpu = row_ids.expand(bsz, -1).clone()
        return _pack_standard_output(
            input_ids_cpu=input_ids_cpu,
            gen_ids_cpu=gen_ids_cpu,
            tokenizer=tokenizer,
            nfe=int(srd_nfe),
            meta={
                "alg": alg,
                "deterministic_replicated": True,
                "srd_nfe_per_seq": int(srd_nfe),
                "srd_ncommit_per_seq": int(srd_ncommit),
                "srd_config": dict(mod.SRD_CONFIG),
                "nfe": int(srd_nfe),
            },
        )

    if alg == "official_daedal":
        mod = _load_daedal_module()
        proxy = ForwardCounterProxy(
            model,
            shift_logits=(arch == "dream"),
            dream_attention=(arch == "dream"),
        )
        init_len = min(64, int(max_new_tokens))
        eos_chk = min(32, init_len)
        with official_runtime_guards(mod, device), _enforce_top_p_guard(mod, top_p, enforce_top_p):
            outputs = mod.generate(
                proxy,
                prompt=input_ids,
                tokenizer=tokenizer,
                initial_gen_length=int(init_len),
                max_gen_length=int(max_new_tokens),
                block_length=int(min(32, max_new_tokens)),
                temperature=float(temperature),
                mask_id=int(mask_token_id),
                eos_token_id=int(primary_eos),
                eos_check_tokens=int(eos_chk),
            )
        gen_ids_cpu = torch.full((bsz, max_new_tokens), int(primary_eos), dtype=torch.long)
        final_lens: list[int] = []
        for i in range(bsz):
            seq_i = outputs[i].detach().cpu()
            comp_i = seq_i[prompt_len:]
            final_lens.append(int(comp_i.numel()))
            take = min(int(max_new_tokens), int(comp_i.numel()))
            if take > 0:
                gen_ids_cpu[i, :take] = comp_i[:take]
        return _pack_standard_output(
            input_ids_cpu=input_ids_cpu,
            gen_ids_cpu=gen_ids_cpu,
            tokenizer=tokenizer,
            nfe=proxy.nfe,
            final_gen_lengths=final_lens,
            meta={
                "alg": alg,
                "initial_gen_length": int(init_len),
                "max_gen_length": int(max_new_tokens),
                "block_length": int(min(32, max_new_tokens)),
                "eos_check_tokens": int(eos_chk),
                "enforce_top_p": bool(enforce_top_p),
                "nfe": int(proxy.nfe),
            },
        )

    if alg == "official_taps":
        mod = _load_module_from_file(
            "_official_upstream_taps",
            THIRD_PARTY_DIR / "TAPS" / "src" / "llada_generate.py",
        )
        proxy = ForwardCounterProxy(
            model,
            shift_logits=(arch == "dream"),
            dream_attention=(arch == "dream"),
        )
        raw_sigma = float(taps_sigma) if float(taps_sigma) > 0.0 else 0.15
        eff_sigma, taps_scale, taps_emb_std = _resolve_taps_effective_sigma(model, arch, raw_sigma)
        with official_runtime_guards(mod, device), _enforce_top_p_guard(mod, top_p, enforce_top_p):
            seq = mod.generate(
                proxy,
                prompt_ids=input_ids,
                tokenizer=tokenizer,
                attention_mask=None,
                steps=int(steps),
                gen_length=int(max_new_tokens),
                block_length=int(eff_block),
                temperature=float(temperature),
                remasking="low_confidence",
                mask_id=int(mask_token_id),
                add_writer_instruction=False,
                ban_chat_special_tokens=bool(taps_ban_special),
                prompt_leak_guard=False,
                cond_noise_mode="embed_gaussian",
                cond_noise_anneal="cosine",
                cond_noise_start=float(taps_start),
                cond_noise_until=float(taps_until),
                cond_embed_noise_std=eff_sigma,
                cond_embed_enable_rescale=True,
                cond_embed_psi=float(taps_psi),
            )
        gen_ids_cpu = seq[:, prompt_len : prompt_len + max_new_tokens].detach().cpu()
        return _pack_standard_output(
            input_ids_cpu=input_ids_cpu,
            gen_ids_cpu=gen_ids_cpu,
            tokenizer=tokenizer,
            nfe=proxy.nfe,
            meta={
                "alg": alg,
                "block_length": int(eff_block),
                "cond_embed_noise_std": float(eff_sigma),
                "cond_embed_noise_std_raw": float(raw_sigma),
                "taps_emb_scale_factor": float(taps_scale),
                "taps_emb_weight_std": taps_emb_std,
                "cond_embed_psi": float(taps_psi),
                "cond_noise_start": float(taps_start),
                "cond_noise_until": float(taps_until),
                "ban_chat_special_tokens": bool(taps_ban_special),
                "enforce_top_p": bool(enforce_top_p),
                "nfe": int(proxy.nfe),
            },
        )

    if alg == "official_eoser":
        mod = _load_module_from_file(
            "_official_upstream_eoser",
            THIRD_PARTY_DIR / "EOSER-ASS-RL" / "eval" / "generate.py",
        )
        proxy = ForwardCounterProxy(
            model,
            shift_logits=(arch == "dream"),
            dream_attention=(arch == "dream"),
        )
        eff_gamma = float(eoser_min_gamma) if float(eoser_min_gamma) < 1.0 else 0.4
        with official_runtime_guards(mod, device), _enforce_top_p_guard(mod, top_p, enforce_top_p):
            seq = mod.eoser_generate(
                proxy,
                prompt=input_ids,
                tokenizer=tokenizer,
                steps=int(steps),
                gen_length=int(max_new_tokens),
                block_length=int(eff_block),
                temperature=float(temperature),
                remasking="low_confidence",
                mask_id=int(mask_token_id),
                eos_min_gamma=eff_gamma,
                eos_max_gamma=1.0,
            )
        gen_ids_cpu = seq[:, prompt_len : prompt_len + max_new_tokens].detach().cpu()
        return _pack_standard_output(
            input_ids_cpu=input_ids_cpu,
            gen_ids_cpu=gen_ids_cpu,
            tokenizer=tokenizer,
            nfe=proxy.nfe,
            meta={
                "alg": alg,
                "block_length": int(eff_block),
                "eos_min_gamma": eff_gamma,
                "eos_max_gamma": 1.0,
                "enforce_top_p": bool(enforce_top_p),
                "nfe": int(proxy.nfe),
            },
        )

    raise AssertionError(f"Unhandled official baseline alg: {alg}")
