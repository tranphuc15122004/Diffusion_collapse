"""Zero-dependency multi-provider blind LLM judge runner for Group A5.

Consumes `llm_judge_tasks.jsonl` produced by `blind_judge_prep.py prepare` and writes
`{"blind_id": ..., "score": 1-5, "reason": ..., "provider": ..., "model": ...}` JSONL
directly consumable by `blind_judge_prep.py score`.

Supported providers (stdlib urllib only, no extra SDK required):
  - openai:    Chat Completions API (also supports any OpenAI-compatible `--base-url`)
  - gemini:    Google Generative Language API (`generateContent`)
  - anthropic: Anthropic Messages API (`v1/messages`)
  - codex_cli: Local `codex exec` CLI (no API key needed, e.g. `--model gpt-6-luna`)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

CODEX_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "minimum": 1, "maximum": 5},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}


def parse_score_json(raw_text: str) -> tuple[int, str]:
    """Extract integer score in [1, 5] and concise reason from judge text output."""
    text = (raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and "score" in obj:
            sc = int(round(float(obj["score"])))
            if 1 <= sc <= 5:
                return sc, str(obj.get("reason", "")).strip()
    except (ValueError, TypeError):
        pass

    m = re.search(r"\{[^{}]*\"score\"\s*:\s*([1-5])[^{}]*\}", text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return int(obj["score"]), str(obj.get("reason", "")).strip()
        except (ValueError, TypeError, KeyError):
            pass

    m_sc = re.search(r"(?:score[\"']?\s*[:=]\s*|\b)([1-5])(?:\s*/\s*5)?\b", text, flags=re.IGNORECASE)
    if m_sc:
        return int(m_sc.group(1)), text[:180].replace("\n", " ")
    raise ValueError(f"Could not parse 1-5 score from judge response: {text[:200]!r}")


def _build_request(
    provider: str,
    model: str,
    api_key: str,
    prompt: str,
    base_url: str | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if provider == "openai":
        url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 160,
            "messages": [{"role": "user", "content": prompt}],
        }
        return url, headers, payload

    if provider == "gemini":
        root = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        url = f"{root}/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 200},
        }
        return url, headers, payload

    if provider == "anthropic":
        url = (base_url or "https://api.anthropic.com").rstrip("/") + "/v1/messages"
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
        payload = {
            "model": model,
            "max_tokens": 160,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        return url, headers, payload

    raise ValueError(f"Unsupported provider '{provider}'. Expected openai, gemini, or anthropic.")


def _extract_response_text(provider: str, data: dict[str, Any]) -> str:
    if provider == "openai":
        return str(data["choices"][0]["message"]["content"])
    if provider == "gemini":
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(str(p.get("text", "")) for p in parts)
    if provider == "anthropic":
        blocks = data.get("content", [])
        return "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
    raise ValueError(f"Unsupported provider '{provider}'")


def call_codex_cli(
    model: str,
    prompt: str,
    *,
    timeout: float = 90.0,
    max_retries: int = 3,
) -> tuple[int, str]:
    """Invoke local `codex exec` non-interactively in an isolated read-only /tmp sandbox."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            with tempfile.TemporaryDirectory(prefix="codex_judge_") as tmpdir:
                schema_p = Path(tmpdir) / "schema.json"
                out_p = Path(tmpdir) / "out.txt"
                schema_p.write_text(json.dumps(CODEX_JUDGE_SCHEMA), encoding="utf-8")
                cmd = [
                    "codex", "exec",
                    "-m", model,
                    "--ephemeral",
                    "--ignore-user-config",
                    "--ignore-rules",
                    "-s", "read-only",
                    "-C", "/tmp",
                    "--skip-git-repo-check",
                    "--output-schema", str(schema_p),
                    "-o", str(out_p),
                    "-",
                ]
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                )
                if proc.returncode == 0 and out_p.exists():
                    raw = out_p.read_text(encoding="utf-8").strip()
                    if raw:
                        return parse_score_json(raw)
                detail = (proc.stderr or proc.stdout or "").strip()[:240]
                raise RuntimeError(f"codex exec failed (rc={proc.returncode}): {detail}")
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(min(20.0, 2.0 ** (attempt + 1)))
                continue
            raise
    assert last_err is not None
    raise last_err


def call_judge(
    provider: str,
    model: str,
    api_key: str,
    prompt: str,
    *,
    base_url: str | None = None,
    timeout: float = 60.0,
    max_retries: int = 4,
) -> tuple[int, str]:
    if provider == "codex_cli":
        return call_codex_cli(model, prompt, timeout=max(timeout, 90.0), max_retries=min(max_retries, 3))
    url, headers, payload = _build_request(provider, model, api_key, prompt, base_url=base_url)
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = _extract_response_text(provider, data)
            return parse_score_json(raw)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(30.0, 2.0 ** (attempt + 1)))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(min(15.0, 1.5 ** (attempt + 1)))
                continue
            raise
    assert last_err is not None
    raise last_err


def _load_done(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("blind_id") and rec.get("score") is not None:
                    done.add(str(rec["blind_id"]))
            except ValueError:
                continue
    return done


def run_judge(
    tasks_path: Path,
    out_path: Path,
    provider: str,
    model: str,
    *,
    api_key: str | None = None,
    api_key_env: str | None = None,
    base_url: str | None = None,
    workers: int = 4,
    limit: int = 0,
    dry_run: bool = False,
) -> dict[str, int]:
    tasks = [json.loads(line) for line in open(tasks_path, "r", encoding="utf-8") if line.strip()]
    done = _load_done(out_path)
    pending = [t for t in tasks if str(t["blind_id"]) not in done]
    if limit > 0:
        pending = pending[:limit]

    if dry_run:
        print(f"Dry run: total={len(tasks)}, already_done={len(done)}, pending={len(pending)}, provider={provider}, model={model}")
        return {"total": len(tasks), "already_done": len(done), "pending": len(pending), "written": 0, "failed": 0}

    if provider == "codex_cli":
        key = ""
    else:
        key_var = api_key_env or DEFAULT_API_KEY_ENV[provider]
        key = api_key if api_key is not None else os.environ.get(key_var, "")
        if not key:
            raise RuntimeError(f"Missing API key. Set environment variable {key_var} (or pass --api-key-env).")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    written = 0
    failed = 0

    def _work(task: dict[str, Any]) -> None:
        nonlocal written, failed
        bid = str(task["blind_id"])
        try:
            sc, reason = call_judge(provider, model, key, task["judge_prompt"], base_url=base_url)
            rec = {"blind_id": bid, "score": sc, "reason": reason, "provider": provider, "model": model}
            with lock, open(out_path, "a", encoding="utf-8") as fout:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            with lock:
                written += 1
                if written % 25 == 0 or written == len(pending):
                    print(f"[{provider}/{model}] {written}/{len(pending)} rated (failed={failed})", flush=True)
        except Exception as exc:
            with lock:
                failed += 1
                print(f"WARN [{bid}]: {type(exc).__name__}: {str(exc)[:160]}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(_work, pending))

    return {"total": len(tasks), "already_done": len(done), "pending": len(pending), "written": written, "failed": failed}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Multi-provider blind LLM judge runner (Group A5)")
    ap.add_argument("--tasks", required=True, help="llm_judge_tasks.jsonl from blind_judge_prep.py prepare")
    ap.add_argument("--out", required=True, help="Output JSONL ratings path")
    ap.add_argument("--provider", choices=("openai", "gemini", "anthropic", "codex_cli"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None, help="Optional API base URL (e.g. OpenAI-compatible endpoint)")
    ap.add_argument("--api-key-env", default=None, help="Override API key environment variable name")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    stats = run_judge(
        Path(args.tasks),
        Path(args.out),
        args.provider,
        args.model,
        api_key_env=args.api_key_env,
        base_url=args.base_url,
        workers=args.workers,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
