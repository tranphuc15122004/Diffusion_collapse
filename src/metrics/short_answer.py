"""Programmatic verifiers for the 24-prompt Short-Answer Constraint Suite."""

from __future__ import annotations

import re
from typing import Any

from src.metrics.knowledge import is_refusal

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def evaluate_short_answer_compliance(text: str, item: dict[str, Any]) -> dict[str, Any]:
    """Check prompt-specific length, structural, and factual constraints."""
    cleaned = (text or "").replace("\u200b", "").strip()
    words = cleaned.split()
    word_len = len(words)
    c = item.get("constraints", {})
    max_words = int(c.get("max_words", 40))

    if not cleaned or word_len == 0:
        return {"compliant": False, "overshoot": False, "word_len": 0, "reason": "empty"}
    if is_refusal(cleaned):
        return {"compliant": False, "overshoot": False, "word_len": word_len, "reason": "refusal"}

    overshoot = word_len > max_words
    if overshoot:
        return {"compliant": False, "overshoot": True, "word_len": word_len, "reason": f"overshoot>{max_words}w"}

    if "max_chars" in c and len(cleaned) > int(c["max_chars"]):
        return {"compliant": False, "overshoot": True, "word_len": word_len, "reason": f"chars>{c['max_chars']}"}

    if c.get("single_line"):
        non_empty_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        if len(non_empty_lines) != 1:
            return {"compliant": False, "overshoot": len(non_empty_lines) > 1, "word_len": word_len, "reason": "multi_line"}

    if "exact_sentences" in c:
        sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        if len(sents) != int(c["exact_sentences"]):
            return {"compliant": False, "overshoot": len(sents) > int(c["exact_sentences"]), "word_len": word_len, "reason": f"sentences={len(sents)}"}

    if "min_words_starting_with" in c:
        letter, min_cnt = c["min_words_starting_with"]
        toks = re.findall(r"[a-z]+", cleaned.lower())
        cnt = sum(1 for t in toks if t.startswith(str(letter).lower()))
        if cnt < int(min_cnt):
            return {"compliant": False, "overshoot": False, "word_len": word_len, "reason": f"starts_with_{letter}={cnt}"}

    if "expected_substrings" in c:
        low = cleaned.lower()
        ok = any(re.search(rf"\b{re.escape(sub.lower())}\b", low) for sub in c["expected_substrings"])
        if not ok:
            return {"compliant": False, "overshoot": False, "word_len": word_len, "reason": "missing_expected"}

    if "exact_items" in c:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        bullet_lines = [ln for ln in lines if _LIST_PREFIX_RE.match(ln)]
        n_items = len(bullet_lines) if bullet_lines else len(lines)
        if n_items != int(c["exact_items"]):
            return {"compliant": False, "overshoot": n_items > int(c["exact_items"]), "word_len": word_len, "reason": f"items={n_items}"}

    return {"compliant": True, "overshoot": False, "word_len": word_len, "reason": "ok"}
