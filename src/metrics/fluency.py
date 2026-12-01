"""External Perplexity (PPL) fluency guardrail supporting neutral judges & dual precision."""

from __future__ import annotations

import gc
import math
from typing import Any, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data_utils import get_hardware_profile
from src.metrics.stats import bootstrap_ci
from src.model_loader import build_bnb_config


def summarize_ppl_from_nlls(nlls: Sequence[float]) -> dict[str, float]:
    """Compute per-question PPL summaries (GeoMean PPL, Median PPL, Mean NLL, Mean PPL)."""
    valid = np.asarray([float(x) for x in nlls if np.isfinite(x)], dtype=np.float64)
    if valid.size == 0:
        return {
            "mean_nll": float("nan"),
            "geomean_ppl": float("nan"),
            "median_ppl": float("nan"),
            "mean_ppl": float("nan"),
            "n_valid": 0,
        }
    mean_nll = float(np.mean(valid))
    med_nll = float(np.median(valid))
    ppls = np.exp(np.minimum(valid, 20.0))
    return {
        "mean_nll": mean_nll,
        "geomean_ppl": float(math.exp(min(mean_nll, 20.0))),
        "median_ppl": float(math.exp(min(med_nll, 20.0))),
        "mean_ppl": float(np.mean(ppls)),
        "n_valid": int(valid.size),
    }


def summarize_corpus_ppl_from_nlls(
    per_question_nlls: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute true corpus-level GeoMean PPL = exp(mean(question_NLLs)) with NLL-space bootstrap CI."""
    nll_ci = bootstrap_ci(per_question_nlls, n_boot=n_boot, seed=seed)
    if nll_ci["n"] == 0 or not np.isfinite(nll_ci["mean"]):
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    return {
        "mean": float(math.exp(min(nll_ci["mean"], 20.0))),
        "ci_low": float(math.exp(min(nll_ci["ci_low"], 20.0))),
        "ci_high": float(math.exp(min(nll_ci["ci_high"], 20.0))),
        "n": int(nll_ci["n"]),
    }


class ExternalPPLScorer:
    """Computes response-level NLL and Perplexity using an independent AR reference model."""

    def __init__(
        self,
        model_id: str,
        protocol: dict[str, Any],
        device_index: int = 0,
        precision: str | None = None,
    ) -> None:
        self.model_id = model_id
        hw = get_hardware_profile(protocol, precision=precision)
        qcfg = hw.get("quantization", {})
        use_4bit = bool(qcfg.get("load_in_4bit", False))
        torch_dtype = getattr(torch, hw["torch_dtype"])
        attn_impl = hw.get("attn_implementation", "sdpa")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "attn_implementation": attn_impl,
            "device_map": {"": device_index},
        }
        if use_4bit:
            kwargs["quantization_config"] = build_bnb_config(protocol, precision=precision)

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()

    @torch.no_grad()
    def score_nlls(self, texts: Sequence[str], max_length: int = 256) -> list[float]:
        """Return per-response mean cross-entropy NLL (NaN for texts shorter than 2 tokens)."""
        scores: list[float] = []
        for txt in texts:
            if not txt or not txt.strip():
                scores.append(float("nan"))
                continue
            enc = self.tokenizer(
                txt,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
            ).to(self.model.device)
            input_ids = enc["input_ids"]
            if input_ids.shape[1] < 2:
                scores.append(float("nan"))
                continue
            out = self.model(input_ids=input_ids, labels=input_ids)
            scores.append(float(out.loss.detach().cpu().item()))
        return scores

    @torch.no_grad()
    def score_texts(self, texts: Sequence[str], max_length: int = 256) -> list[float]:
        """Return per-response perplexity (NaN for texts shorter than 2 tokens)."""
        nlls = self.score_nlls(texts, max_length=max_length)
        return [math.exp(min(v, 20.0)) if np.isfinite(v) else float("nan") for v in nlls]

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
