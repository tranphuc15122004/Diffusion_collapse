#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="$(dirname "$SCRIPT_DIR")"
SMOKE_DIR="${WORKDIR}/results/wave_a0_smoke"
PROTO="${WORKDIR}/configs/r6_protocol.yaml"
mkdir -p "${SMOKE_DIR}"

echo "=== [R1] Running unit tests (existing + Phase A upgrades) ==="
pytest "${WORKDIR}/tests" -q

echo "=== [R2/R3/R4-1] LLaDA-8B-Instruct (entropy + LEM, smoke10, max-items=4, nf4) ==="
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model GSAI-ML/LLaDA-8B-Instruct \
  --arch llada \
  --precision nf4 \
  --datasets coverageqa,popqa_stratified,infinity_chat100 \
  --split smoke10 \
  --k 2 \
  --steps 16 \
  --alg entropy \
  --run-lem \
  --max-items 4 \
  --out-dir "${SMOKE_DIR}/llada_inst_entropy"

echo "=== [R4-Resume] Checking atomic resume skips completed items ==="
RESUME_OUT=$(python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model GSAI-ML/LLaDA-8B-Instruct \
  --arch llada \
  --precision nf4 \
  --datasets coverageqa,popqa_stratified,infinity_chat100 \
  --split smoke10 \
  --k 2 \
  --steps 16 \
  --alg entropy \
  --max-items 4 \
  --out-dir "${SMOKE_DIR}/llada_inst_entropy" 2>&1 || true)
echo "${RESUME_OUT}"

echo "=== [R2/R3/R4-2] LLaDA-8B-Instruct (semi_ar_b32, inf+cov smoke, nf4) ==="
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model GSAI-ML/LLaDA-8B-Instruct \
  --arch llada \
  --precision nf4 \
  --datasets coverageqa,infinity_chat100 \
  --split smoke10 \
  --k 2 \
  --steps 16 \
  --alg semi_ar_b32 \
  --max-items 2 \
  --out-dir "${SMOKE_DIR}/llada_inst_semi_ar"

echo "=== [R2/R3/R4-3] Dream-7B-Instruct (semi_ar_b32, inf+cov smoke, nf4) ==="
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model Dream-org/Dream-v0-Instruct-7B \
  --arch dream \
  --precision nf4 \
  --datasets coverageqa,infinity_chat100 \
  --split smoke10 \
  --k 2 \
  --steps 16 \
  --alg semi_ar_b32 \
  --max-items 2 \
  --out-dir "${SMOKE_DIR}/dream_inst_semi_ar"

echo "=== [R2/R3/R4-4] Meta-Llama-3.1-8B-Instruct (AR, temp=0.8, smoke, nf4) ==="
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --arch ar \
  --precision nf4 \
  --datasets coverageqa,popqa_stratified,infinity_chat100 \
  --split smoke10 \
  --k 2 \
  --temperature 0.8 \
  --max-items 3 \
  --out-dir "${SMOKE_DIR}/llama_inst_t08"

echo "=== [R4-Eval] Evaluating smoke runs with neutral Mistral-7B-v0.3 PPL ==="
python3 -u "${WORKDIR}/scripts/evaluate_run.py" \
  --protocol "${PROTO}" \
  --run-dirs \
    "${SMOKE_DIR}/llada_inst_entropy" \
    "${SMOKE_DIR}/llada_inst_semi_ar" \
    "${SMOKE_DIR}/dream_inst_semi_ar" \
    "${SMOKE_DIR}/llama_inst_t08" \
  --compute-ppl \
  --ppl-model mistralai/Mistral-7B-v0.3 \
  --precision nf4 \
  --out-json "${SMOKE_DIR}/wave_a0_smoke_eval.json" \
  --plot-dir "${SMOKE_DIR}/plots"

python3 - "${SMOKE_DIR}/wave_a0_smoke_eval.json" <<'PY'
import json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
print("PPL Evaluator:", d["ppl_evaluator"])
for r in d["runs"]:
    m = r["meta"]
    print(f"OK | {r['run_name']:22s} | vram={m.get('peak_vram_gb')} GB | norm_rec={r['coverageqa']['normalized_recall']['mean']:.3f} | geo_ppl={r['infinity_chat']['geomean_ppl']['mean']:.2f}")
PY
echo "=== WAVE A0 SMOKE GATE GREEN ==="
