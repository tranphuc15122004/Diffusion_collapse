#!/usr/bin/env bash
# One-command B200 (CUDA 13.0, 180GB) Phase C runner + confirmatory analysis.
# Usage:
#   bash scripts/run_b200_phase_c.sh
#   TIER=core WORKERS=3 bash scripts/run_b200_phase_c.sh
#   SPLIT_MODE=val_gaps WORKERS=2 bash scripts/run_b200_phase_c.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TIER="${TIER:-full}"
SPLIT_MODE="${SPLIT_MODE:-test}"
WORKERS="${WORKERS:-2}"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/$([ "$SPLIT_MODE" = "test" ] && echo "phase_c_test" || echo "phase_c_val_gaps")}"
mkdir -p "$OUT_ROOT"

echo "=== [1/4] Ensuring B200 Dual Environments ==="
bash "$ROOT/scripts/setup_b200_env.sh"

PY_MAIN="$ROOT/.venv_b200_main/bin/python"

echo "=== [2/4] Phase C Preflight Check (tier=$TIER split=$SPLIT_MODE) ==="
"$PY_MAIN" -u "$ROOT/scripts/run_phase_c_b200.py" \
  --tier "$TIER" --split-mode "$SPLIT_MODE" --out-root "$OUT_ROOT" --preflight "$@"

echo "=== [3/4] Running Phase C Experiments (workers=$WORKERS -> $OUT_ROOT) ==="
"$PY_MAIN" -u "$ROOT/scripts/run_phase_c_b200.py" \
  --tier "$TIER" --split-mode "$SPLIT_MODE" --out-root "$OUT_ROOT" --workers "$WORKERS" "$@" \
  2>&1 | tee "$OUT_ROOT/run_b200.log"

echo "=== [4/4] Running Confirmatory Analysis & Report ==="
"$PY_MAIN" -u "$ROOT/scripts/analyze_phase_c.py" --results-dir "$OUT_ROOT" --split-mode "$SPLIT_MODE"

echo "=== [ALL DONE] Phase C results & report ready at $OUT_ROOT ==="
