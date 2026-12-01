#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="$(dirname "$SCRIPT_DIR")"
PROTO="${WORKDIR}/configs/r6_protocol.yaml"
PROBE_DIR="${WORKDIR}/results/deep_probes_t4"
mkdir -p "${PROBE_DIR}"

echo "================================================================="
echo "DEEP MECHANISTIC PROBES (CAUSAL INTERVENTIONS BEFORE PROBLEM/METHOD FREEZE)"
echo "================================================================="

echo "--- PROBE 1: Early EOS Suppression Causal Probe (fm4_30: coverageqa + infinity_chat100) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 \
  --datasets coverageqa,infinity_chat100 --split fm4_30 --k 8 --steps 0 --alg maskgit_plus \
  --eos-suppress-frac 0.35 --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe1_dream_maskgit_eos35"

python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 \
  --datasets coverageqa,infinity_chat100 --split fm4_30 --k 8 --steps 0 --alg maskgit_plus \
  --eos-suppress-frac 0.70 --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe1_dream_maskgit_eos70"

python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
  --datasets coverageqa,infinity_chat100 --split fm4_30 --k 8 --steps 0 --alg entropy \
  --eos-suppress-frac 0.35 --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe1_llada_entropy_eos35"

python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
  --datasets coverageqa,infinity_chat100 --split fm4_30 --k 8 --steps 0 --alg maskgit_plus \
  --eos-suppress-frac 0.35 --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe1_llada_maskgit_eos35"

echo "--- PROBE 2: Canvas Length Sensitivity (L = T in {32, 64, 256} on fm4_30 InfChat) ---"
for L in 32 64; do
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 \
    --datasets infinity_chat100 --split fm4_30 --k 8 --steps 0 --max-new-tokens "${L}" --alg maskgit_plus \
    --prompt-mode unified_fewshot --open-prompt-mode chat_template \
    --out-dir "${PROBE_DIR}/probe2_dream_maskgit_L${L}"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
    --datasets infinity_chat100 --split fm4_30 --k 8 --steps 0 --max-new-tokens "${L}" --alg entropy \
    --prompt-mode unified_fewshot --open-prompt-mode chat_template \
    --out-dir "${PROBE_DIR}/probe2_llada_entropy_L${L}"
done

python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 \
  --datasets infinity_chat100 --split fm4_30 --k 8 --steps 0 --max-new-tokens 256 --max-items 5 --batch-size-open 2 --alg maskgit_plus \
  --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe2_dream_maskgit_L256"

python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
  --datasets infinity_chat100 --split fm4_30 --k 8 --steps 0 --max-new-tokens 256 --max-items 5 --batch-size-open 2 --alg entropy \
  --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe2_llada_entropy_L256"

echo "--- PROBE 3: Position Selection Noise (alg_temp=1.0 on entropy) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision nf4 \
  --datasets coverageqa,infinity_chat100 --split fm4_30 --k 8 --steps 0 --alg entropy --alg-temp 1.0 \
  --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe3_dream_entropy_algtemp10"

python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
  --datasets coverageqa,infinity_chat100 --split fm4_30 --k 8 --steps 0 --alg entropy --alg-temp 1.0 \
  --prompt-mode unified_fewshot --open-prompt-mode chat_template \
  --out-dir "${PROBE_DIR}/probe3_llada_entropy_algtemp10"

echo "--- PROBE 4: LLaDA Official Semi-AR B=32 under Step Compression (PopQA pilot T=16 + LEM) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision nf4 \
  --datasets popqa_stratified --split pilot --k 8 --steps 16 --alg semi_ar_b32 --run-lem \
  --prompt-mode unified_fewshot \
  --out-dir "${PROBE_DIR}/probe4_llada_semi_ar_popqa_s16"

echo "=== Evaluating ALL Deep Probes with neutral Mistral-7B-v0.3 PPL ==="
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
  "${PROBE_DIR}/probe3_dream_entropy_algtemp10"
  "${PROBE_DIR}/probe3_llada_entropy_algtemp10"
  "${PROBE_DIR}/probe4_llada_semi_ar_popqa_s16"
)

python3 -u "${WORKDIR}/scripts/evaluate_run.py" \
  --protocol "${PROTO}" \
  --run-dirs "${PROBE_RUNS[@]}" \
  --compute-ppl \
  --ppl-model mistralai/Mistral-7B-v0.3 \
  --precision nf4 \
  --out-json "${PROBE_DIR}/deep_probes_eval.json" \
  --plot-dir "${PROBE_DIR}/plots"

python3 -u "${WORKDIR}/scripts/analyze_phase_a.py" \
  --eval-json "${PROBE_DIR}/deep_probes_eval.json" \
  --out-dir "${PROBE_DIR}" \
  --run-dirs "${PROBE_RUNS[@]}"

echo "=== DEEP PROBES COMPLETE ==="
