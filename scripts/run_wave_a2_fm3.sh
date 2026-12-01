#!/usr/bin/env bash
set -euo pipefail

PRECISION="${1:-nf4}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="$(dirname "$SCRIPT_DIR")"
PROTO="${WORKDIR}/configs/r6_protocol.yaml"
OUT_DIR="${WORKDIR}/results/phase_a_fm3_${PRECISION}"
mkdir -p "${OUT_DIR}"

echo "=== WAVE A2.1: FM-3 Full PopQA (200q, K=8, precision=${PRECISION}) ==="

for STEPS in 64 32 16; do
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" \
    --model Dream-org/Dream-v0-Instruct-7B \
    --arch dream \
    --precision "${PRECISION}" \
    --datasets popqa_stratified \
    --split full \
    --k 8 \
    --steps "${STEPS}" \
    --alg entropy \
    --prompt-mode unified_fewshot \
    --run-lem \
    --out-dir "${OUT_DIR}/dream_inst_popqa_full_s${STEPS}"
done

for STEPS in 64 32 16; do
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --arch llada \
    --precision "${PRECISION}" \
    --datasets popqa_stratified \
    --split full \
    --k 8 \
    --steps "${STEPS}" \
    --alg entropy \
    --prompt-mode unified_fewshot \
    --run-lem \
    --out-dir "${OUT_DIR}/llada_inst_popqa_full_s${STEPS}"
done

RUNS=(
  "${OUT_DIR}/dream_inst_popqa_full_s64"
  "${OUT_DIR}/dream_inst_popqa_full_s32"
  "${OUT_DIR}/dream_inst_popqa_full_s16"
  "${OUT_DIR}/llada_inst_popqa_full_s64"
  "${OUT_DIR}/llada_inst_popqa_full_s32"
  "${OUT_DIR}/llada_inst_popqa_full_s16"
)

python3 -u "${WORKDIR}/scripts/evaluate_run.py" \
  --protocol "${PROTO}" \
  --run-dirs "${RUNS[@]}" \
  --precision "${PRECISION}" \
  --out-json "${OUT_DIR}/fm3_full_eval.json" \
  --plot-dir "${OUT_DIR}/plots"

python3 -u "${WORKDIR}/scripts/analyze_phase_a.py" \
  --eval-json "${OUT_DIR}/fm3_full_eval.json" \
  --out-dir "${OUT_DIR}" \
  --run-dirs "${RUNS[@]}"

echo "=== WAVE A2.1 FM-3 FULL COMPLETE ==="
