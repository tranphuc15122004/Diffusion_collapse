"""Transparent model wrapper & runtime guards for executing unmodified upstream baselines."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import inspect
from types import SimpleNamespace
from typing import Any, Iterator

import torch
import torch.distributed as dist


class ForwardCounterProxy:
    """Wraps a PyTorch/HF model to count exact forward passes (NFE) and adapt Dream logits when needed.

    Does NOT alter any upstream decoding logic. When `shift_logits=True`, applies Dream's canonical
    1-token right logit shift (position j predicts x[:, j] from logits[:, j-1]) and optionally
    converts a 2D padding attention mask into Dream's 4D boolean mask + `tok_idx`.
    """

    def __init__(
        self,
        model: Any,
        *,
        shift_logits: bool = False,
        dream_attention: bool = False,
    ) -> None:
        self._model = model
        self._shift_logits = bool(shift_logits)
        self._dream_attention = bool(dream_attention)
        self.nfe: int = 0
        self._accepts_tok_idx: bool | None = None
        if self._dream_attention:
            try:
                sig = inspect.signature(model.forward)
                self._accepts_tok_idx = (
                    "tok_idx" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            except (TypeError, ValueError):
                self._accepts_tok_idx = True

    def reset_nfe(self) -> None:
        self.nfe = 0

    @property
    def device(self) -> torch.device:
        dev = getattr(self._model, "device", None)
        if dev is not None:
            return dev
        try:
            return next(self._model.parameters()).device
        except (StopIteration, AttributeError):
            return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        dt = getattr(self._model, "dtype", None)
        if dt is not None:
            return dt
        try:
            return next(self._model.parameters()).dtype
        except (StopIteration, AttributeError):
            return torch.float32

    @property
    def config(self) -> Any:
        return getattr(self._model, "config", None)

    def get_input_embeddings(self) -> Any:
        return self._model.get_input_embeddings()

    def eval(self) -> "ForwardCounterProxy":
        self._model.eval()
        return self

    def parameters(self, recurse: bool = True) -> Iterator[torch.nn.Parameter]:
        return self._model.parameters(recurse=recurse)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.nfe += 1
        call_kwargs = dict(kwargs)

        if self._dream_attention:
            attn_mask = call_kwargs.pop("attention_mask", None)
            if isinstance(attn_mask, torch.Tensor) and attn_mask.ndim == 2 and bool(torch.any(attn_mask == 0)):
                tok_idx = attn_mask.long().cumsum(-1) - 1
                tok_idx.masked_fill_(attn_mask == 0, 1)
                attn_arg: Any = torch.logical_and(
                    attn_mask.unsqueeze(1).unsqueeze(-2),
                    attn_mask.unsqueeze(1).unsqueeze(-1),
                )
            else:
                tok_idx = None
                attn_arg = "full" if attn_mask is None or isinstance(attn_mask, torch.Tensor) else attn_mask
            call_kwargs["attention_mask"] = attn_arg
            if self._accepts_tok_idx:
                call_kwargs["tok_idx"] = tok_idx

        out = self._model(*args, **call_kwargs)
        if self._shift_logits:
            logits = out.logits
            shifted = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            return SimpleNamespace(logits=shifted)
        return out


@contextmanager
def official_runtime_guards(
    upstream_module: Any | None = None,
    device: torch.device | str | None = None,
) -> Iterator[None]:
    """Apply minimal non-algorithmic guards for single-process & CPU-test execution.

    1. Guards `dist.get_rank()` when torch.distributed is not initialized (required by
       unmodified `third_party/EOSER-ASS-RL/eval/generate.py` tqdm flag).
    2. When running strictly on CPU (e.g., unit tests; NEVER triggered on CUDA/B200),
       turns `torch.autocast(device_type='cuda', ...)` into a no-op context manager.
    """
    is_cpu = False
    if device is not None:
        is_cpu = torch.device(device).type == "cpu"

    orig_get_rank = None
    patched_dist_mod = None
    if upstream_module is not None and hasattr(upstream_module, "dist"):
        mod_dist = getattr(upstream_module, "dist")
        if hasattr(mod_dist, "get_rank") and not (dist.is_available() and dist.is_initialized()):
            patched_dist_mod = mod_dist
            orig_get_rank = mod_dist.get_rank
            mod_dist.get_rank = lambda: 0

    orig_autocast = None
    if is_cpu:
        orig_autocast = torch.autocast

        def _cpu_safe_autocast(device_type: str, *args: Any, **kwargs: Any) -> Any:
            if str(device_type).startswith("cuda"):
                return nullcontext()
            return orig_autocast(device_type, *args, **kwargs)

        torch.autocast = _cpu_safe_autocast  # type: ignore[assignment]

    try:
        yield
    finally:
        if orig_autocast is not None:
            torch.autocast = orig_autocast  # type: ignore[assignment]
        if patched_dist_mod is not None and orig_get_rank is not None:
            patched_dist_mod.get_rank = orig_get_rank
