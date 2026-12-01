#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="$(dirname "$SCRIPT_DIR")"
PROTO="${WORKDIR}/configs/r6_protocol.yaml"
PROBE_DIR="${WORKDIR}/results/deep_probes_t4"
mkdir -p "${PROBE_DIR}"

echo "================================================================="
echo "DEEP PROBES P3 & P4 (LLaDA-8B-Instruct) START: $(date -Is)"
echo "================================================================="

echo "--- PROBE 3 (LLaDA): Position Selection Noise (alg_temp=1.0 on entropy) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
  --datasets coverageqa,infinity_chat100 --split fm4_30 --k 8 --steps 0 --alg entropy --alg-temp 1.0 \
  --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe3_llada_entropy_algtemp10"

echo "--- PROBE 4 (LLaDA): Official Semi-AR B=32 under Step Compression (PopQA pilot T=16 + LEM) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
  --datasets popqa_stratified --split pilot --k 8 --steps 16 --alg semi_ar_b32 --run-lem \
  --prompt-mode unified_fewshot \
  --out-dir "${PROBE_DIR}/probe4_llada_semi_ar_popqa_s16"

echo "=== Evaluating ALL 12 Completed Deep Probes with neutral Mistral-7B-v0.3 PPL ==="
PROBE_RUNS=(
  "${PROBE_DIR}/probe1_dream_maskgit_eos35"
  "${PROBE_DIR}/probe1_dream_maskgit_eos70"
  "${PROBE_DIR}/probe1_llada_entropy_eos35"
  "${PROBE_DIR}/probe1_llada_maskgit_eos35"
  "${PROBE_DIR}/probe2_dream_maskgit_L32"
  "${PROBE_DIR}/probe2_dream_maskgit_L64"
  "${PROBE_DIR}/probe2_dream_maskgit_L256"
  "${PROBE_DIR}/probe2_llada_entropy_L32"
  "${PROBE_DIR}/probe2_llada_entropy_L64"
  "${PROBE_DIR}/probe2_llada_entropy_L256"
  "${PROBE_DIR}/probe3_llada_entropy_algtemp10"
  "${PROBE_DIR}/probe4_llada_semi_ar_popqa_s16"
)

python3 -u "${WORKDIR}/scripts/evaluate_run.py" \
  --protocol "${PROTO}" \
  --run-dirs "${PROBE_RUNS[@]}" \
  --compute-ppl \
  --ppl-model mistralai/Mistral-7B-v0.3 \
  --precision nf4 \
  --out-json "${PROBE_DIR}/deep_probes_all12_eval.json" \
  --plot-dir "${PROBE_DIR}/plots_all12"

python3 -u "${WORKDIR}/scripts/analyze_phase_a.py" \
  --eval-json "${PROBE_DIR}/deep_probes_all12_eval.json" \
  --out-dir "${PROBE_DIR}" \
  --run-dirs "${PROBE_RUNS[@]}"

echo "=== DEEP PROBES P3 & P4 COMPLETE: $(date -Is) ==="
