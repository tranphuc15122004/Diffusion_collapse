"""Dataset loading and unified prompt construction utilities."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
_LINE_ID_RE = re.compile(r'"id"\s*:\s*"([^"]+)"')


def _get_test_unseen_ids(dataset_name: str) -> set[str]:
    manifest_path = ROOT / "configs" / "split_manifest.json"
    if not manifest_path.exists():
        return set()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return set(manifest.get("splits", {}).get(dataset_name, {}).get("test_unseen", []))


def load_protocol(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else ROOT / "configs" / "r0_protocol.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_hardware_profile(protocol: dict[str, Any], precision: str | None = None) -> dict[str, Any]:
    """Resolve hardware/quantization settings for 'nf4' (T4) or 'bf16' (RTX 3090)."""
    profiles = protocol.get("hardware_profiles")
    if profiles:
        if precision == "bf16":
            return dict(profiles["rtx3090_bf16"])
        if precision == "nf4":
            return dict(profiles["t4_nf4"])
        default_name = protocol.get("default_profile", "t4_nf4")
        return dict(profiles[default_name])

    hw = dict(protocol["hardware"])
    if precision == "bf16":
        hw["precision"] = "bf16"
        hw["torch_dtype"] = "bfloat16"
        hw["quantization"] = {"load_in_4bit": False}
    else:
        hw.setdefault("precision", "nf4")
    return hw


def resolve_model_spec(model_id: str, protocol: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return architecture metadata (arch, mask_token_id, stop_token_ids, shift_logits, lem_attention_mask)."""
    if protocol and isinstance(protocol.get("models"), dict):
        for entry in protocol["models"].values():
            if isinstance(entry, dict) and entry.get("id") == model_id:
                return dict(entry)

    low = model_id.lower()
    if "llada" in low:
        return {
            "id": model_id,
            "arch": "llada",
            "mask_token_id": 126336,
            "stop_token_ids": [126081, 126348],
            "shift_logits": False,
            "lem_attention_mask": "none",
        }
    if "dream" in low:
        return {
            "id": model_id,
            "arch": "dream",
            "mask_token_id": 151666,
            "stop_token_ids": [151643, 151645],
            "shift_logits": True,
            "lem_attention_mask": "full",
        }
    if "llama" in low:
        return {
            "id": model_id,
            "arch": "ar",
            "stop_token_ids": [128001, 128008, 128009],
        }
    return {
        "id": model_id,
        "arch": "ar",
        "stop_token_ids": [151643, 151645],
    }


def load_frozen_dataset(
    name: str,
    pilot_only: bool = False,
    core_105_only: bool = False,
    allowed_ids: set[str] | None = None,
    allow_test_unseen: bool = False,
) -> list[dict]:
    path_map = {
        "coverageqa": ROOT / "data" / "frozen" / "coverageqa.jsonl",
        "popqa": ROOT / "data" / "frozen" / "popqa_stratified.jsonl",
        "popqa_stratified": ROOT / "data" / "frozen" / "popqa_stratified.jsonl",
        "infinity_chat100": ROOT / "data" / "frozen" / "infinity_chat100.jsonl",
    }
    if name not in path_map:
        raise ValueError(f"Unknown dataset '{name}'. Expected one of {list(path_map)}")
    test_ids = _get_test_unseen_ids(name)
    if allowed_ids is not None and not allow_test_unseen and (allowed_ids & test_ids):
        overlap = sorted(allowed_ids & test_ids)[:5]
        raise PermissionError(
            f"Refusing to access sealed test_unseen IDs for '{name}' with allow_test_unseen=False: {overlap}"
        )
    records: list[dict] = []
    with open(path_map[name], "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            if allowed_ids is not None:
                m_id = _LINE_ID_RE.search(line)
                if m_id is not None:
                    rid = m_id.group(1)
                    if rid not in allowed_ids:
                        continue
            if pilot_only and '"pilot_split": true' not in line:
                continue
            rec = json.loads(line)
            if allowed_ids is not None and rec.get("id") not in allowed_ids:
                continue
            if not allow_test_unseen and allowed_ids is not None and rec.get("id") in test_ids:
                raise PermissionError(f"Sealed test_unseen record '{rec.get('id')}' blocked.")
            if pilot_only and not rec.get("pilot_split", False):
                continue
            if core_105_only and name == "coverageqa" and not rec.get("in_105_core", True):
                continue
            records.append(rec)
    return records


def format_prompt(
    record: dict,
    protocol: dict[str, Any],
    mode: str = "unified_fewshot",
    tokenizer: Any = None,
) -> str:
    """Build deterministic prompt string for QA or open-ended generation.

    Args:
        record: Frozen dataset item.
        protocol: Loaded r0_protocol.yaml dict.
        mode: 'unified_fewshot' (shared across Base and Instruct) or 'chat_template' (Instruct only).
        tokenizer: Required when mode == 'chat_template'.
    """
    dataset = record["dataset"]
    text = record["question"] if dataset in ("coverageqa", "popqa_stratified") else record["query"]

    if mode == "unified_fewshot":
        if dataset in ("coverageqa", "popqa_stratified"):
            prefix = protocol["prompts"]["qa_fewshot_prefix"].rstrip()
            return f"{prefix}\n\nQuestion: {text}\nAnswer:"
        return protocol["prompts"]["open_fewshot_prefix"].format(query=text).rstrip()

    if mode == "chat_template":
        if tokenizer is None or getattr(tokenizer, "chat_template", None) is None:
            raise ValueError("tokenizer with chat_template is required for mode='chat_template'")
        messages = [{"role": "user", "content": text}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    raise ValueError(f"Unknown prompt mode: {mode}")


def decode_ids_clipped_at_stop(
    tokenizer: Any,
    token_ids: list[int] | Any,
    stop_token_ids: tuple[int, ...] | list[int] | set[int],
    *,
    skip_special_tokens: bool = True,
) -> str:
    """Slice generated IDs strictly before the first STOP token before decoding."""
    ids = [int(t) for t in token_ids]
    stop_set = {int(s) for s in stop_token_ids}
    cut = len(ids)
    for idx, tid in enumerate(ids):
        if tid in stop_set:
            cut = idx
            break
    prefix = ids[:cut]
    if not prefix:
        return ""
    try:
        return str(tokenizer.decode(prefix, skip_special_tokens=skip_special_tokens, clean_up_tokenization_spaces=False))
    except TypeError:
        return str(tokenizer.decode(prefix, skip_special_tokens=skip_special_tokens))


def strip_generation_text(text: str, dataset: str) -> str:
    """Trim special markers and (for few-shot QA) trailing extra turns."""
    for marker in ("<|endoftext|>", "<|im_end|>", "<|eot_id|>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    if dataset in ("coverageqa", "popqa_stratified"):
        for stop in ("\nQuestion:", "\n\n"):
            if stop in text:
                text = text.split(stop, 1)[0]
        # Take first non-empty line for single-answer QA completion
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return lines[0] if lines else ""
    else:
        if "\nRequest:" in text:
            text = text.split("\nRequest:", 1)[0]
        return text.strip()


def classify_open_query(query: str) -> str:
    """Lightweight heuristic task classifier for INFINITY-CHAT100 open-ended queries."""
    q = query.lower()
    if any(k in q for k in ("story", "poem", "song", "verse", "joke", "letter", "dialogue", "scene", "write me", "fiction")):
        return "creative_writing"
    if any(k in q for k in ("ideas", "ways", "brainstorm", "suggest", "recommend", "list", "strategies", "alternatives", "options")):
        return "brainstorming_ideation"
    if any(k in q for k in ("how", "why", "explain", "compare", "benefit", "fit into", "analyze", "difference", "impact")):
        return "explanation_analysis"
    return "other"
