#!/usr/bin/env bash
# Turnkey runner for OpenFirst supplement experiments (Groups A, B, C) on 1x RTX 3090 (24 GB) + 1x RTX A4000 (16 GB).
# Usage:
#   bash run_3090.sh smoke
#   bash run_3090.sh B1,B3,B2a,B2b,B4
#   bash run_3090.sh default                  # runs B1,B3,B2a,B2b,B2c,B4,C1,C3,C2a_abl
#   bash run_3090.sh C2b                      # runs LLaDA2.0-mini spanning 3090+A4000
#   bash run_3090.sh group_a [--merged PATH]  # runs overlap, noveltybench (A4000), and merged_audit
#   bash run_3090.sh dry-run [STAGES]
#   bash run_3090.sh status
#   bash run_3090.sh stop
#
# Environment overrides:
#   GEN_GPU=0  EMBED_GPU=1  MODELS_DIR=/path/to/models  NEWOPEN_PATH=/path/to/newopen.jsonl  MERGED_DIR=/path/to/merged  PYTHON=/path/to/python  NO_DOWNLOAD=1

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-$ROOT/experiments/reach_dev/pool/supplement_3090/outputs}"
mkdir -p "$OUT_DIR"
PID_FILE="$OUT_DIR/run_3090.pid"
LOG_FILE="$OUT_DIR/run_3090.log"
GEN_GPU="${GEN_GPU:-0}"
EMBED_GPU="${EMBED_GPU:-1}"
export PYTHONPATH="$ROOT" TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pick_python() {
  for p in "${PYTHON:-}" "$ROOT/.venv/bin/python" python3 python; do
    if [ -n "$p" ] && command -v "$p" >/dev/null 2>&1; then
      if "$p" -c "import torch, transformers, numpy, scipy, sklearn" >/dev/null 2>&1; then
        echo "$p"; return 0
      fi
    fi
  done
  echo "ERROR: Python >=3.10 with torch, transformers, numpy, scipy, sklearn not found. Set PYTHON=..." >&2
  exit 1
}

alive() { [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

CMD="${1:-default}"
shift || true

case "$CMD" in
  stop)
    if alive; then
      kill -TERM -- "-$(cat "$PID_FILE")" && rm -f "$PID_FILE" && echo "Stopped."
    else
      echo "No active run_3090.sh process."
    fi
    exit 0
    ;;
  status)
    if alive; then
      echo "RUNNING (pid $(cat "$PID_FILE")). Tail of $LOG_FILE:"
      tail -n 25 "$LOG_FILE"
    else
      echo "NOT RUNNING. Last log lines:"
      tail -n 25 "$LOG_FILE" 2>/dev/null || echo "(no log yet)"
    fi
    exit 0
    ;;
  dry-run)
    PY="$(pick_python)"
    STAGES="${1:-all}"
    "$PY" -m experiments.reach_dev.pool.supplement_3090.plan_3090 --stages "$STAGES" --dry-run
    exit 0
    ;;
  group_a)
    PY="$(pick_python)"
    MERGED="${MERGED_DIR:-}"
    if [ "${1:-}" = "--merged" ] && [ -n "${2:-}" ]; then
      MERGED="$2"
    fi
    echo "[Group A] Running overlap audit (0 GPU)..."
    "$PY" -m experiments.reach_dev.pool.supplement_3090.audit_group_a overlap --out "$OUT_DIR"
    echo "[Group A] Running NoveltyBench BGE-M3 ARI on GPU $EMBED_GPU..."
    CUDA_VISIBLE_DEVICES="$EMBED_GPU" "$PY" -m experiments.reach_dev.pool.supplement_3090.audit_group_a noveltybench --out "$OUT_DIR"
    if [ -n "$MERGED" ]; then
      echo "[Group A] Running merged_audit (A1/A2/A3) on $MERGED ..."
      "$PY" -m experiments.reach_dev.pool.supplement_3090.audit_group_a merged_audit --merged "$MERGED" --out "$OUT_DIR"
      echo "[Group A] Preparing blind evaluation kit (A5)..."
      "$PY" -m experiments.reach_dev.pool.supplement_3090.blind_judge_prep prepare --merged "$MERGED" --out "$OUT_DIR/blind_eval"
    else
      echo "[Group A] Skipped merged_audit & blind_judge_prep (pass --merged /path/to/merged when received from coauthor)."
    fi
    exit 0
    ;;
  inside)
    PY="$(pick_python)"
    STAGES="${1:-default}"
    shift || true
    echo "$$" > "$PID_FILE"
    trap 'rm -f "$PID_FILE"' EXIT
    if [ -f "$ROOT/SHA256SUMS" ]; then
      (cd "$ROOT" && sha256sum -c --quiet SHA256SUMS) && echo "$(date '+%d/%m %H:%M:%S') Package checksums OK."
    fi
    echo "$(date '+%d/%m %H:%M:%S') === Starting stages=$STAGES gen_gpu=$GEN_GPU embed_gpu=$EMBED_GPU"
    "$PY" -u -m experiments.reach_dev.pool.supplement_3090.runner_3090 "$OUT_DIR" \
      --stages "$STAGES" --gen-gpu "$GEN_GPU" --embed-gpu "$EMBED_GPU" "$@"
    echo "$(date '+%d/%m %H:%M:%S') === Completed stages=$STAGES"
    exit 0
    ;;
  *)
    if alive; then
      echo "Already running (pid $(cat "$PID_FILE")). Showing log:"
    else
      STAGES="$CMD"
      EXTRA=()
      if [ -n "${MERGED_DIR:-}" ]; then EXTRA+=(--merged "$MERGED_DIR"); fi
      setsid nohup bash "$0" inside "$STAGES" "${EXTRA[@]}" "$@" >> "$LOG_FILE" 2>&1 < /dev/null &
      for _ in 1 2 3 4 5; do sleep 1; alive && break; done
      if ! alive; then
        tail -n 30 "$LOG_FILE"
        echo "Failed to start. Check $LOG_FILE"
        exit 1
      fi
    fi
    echo "Log: $LOG_FILE   (Ctrl+C exits tail only; run 'bash run_3090.sh stop' to halt)"
    tail -n 30 -F "$LOG_FILE"
    ;;
esac
