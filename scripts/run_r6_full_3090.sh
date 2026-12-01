#!/usr/bin/env bash
set -euo pipefail

# Portable RTX 3090 (24 GB, native bfloat16) execution script.
# Usage:
#   bash scripts/run_r6_full_3090.sh audit   # Stage 1 (~5-6 GPU-h): matched bf16 audit vs T4 nf4
#   bash scripts/run_r6_full_3090.sh full    # Stage 2 (~45-50 GPU-h): Full 445q Paper-Ready suite

MODE="${1:-audit}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="$(dirname "$SCRIPT_DIR")"
PROTO="${WORKDIR}/configs/r6_protocol.yaml"
OUT_DIR="${WORKDIR}/results/r6_bf16_${MODE}"
mkdir -p "${OUT_DIR}"

if [[ "${MODE}" == "audit" ]]; then
  echo "=== RTX 3090 Stage 1: Native BF16 Audit (Matched Pilot + FM4 + PopQA T=16) ==="
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model Dream-org/Dream-v0-Base-7B --arch dream --precision bf16 \
    --split pilot --k 8 --steps 0 --alg entropy --prompt-mode unified_fewshot \
    --out-dir "${OUT_DIR}/dream_base_entropy"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision bf16 \
    --split pilot --k 8 --steps 0 --alg entropy --prompt-mode unified_fewshot --open-prompt-mode chat_template --run-lem \
    --out-dir "${OUT_DIR}/dream_inst_entropy"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision bf16 \
    --datasets popqa_stratified --split pilot --k 8 --steps 16 --alg entropy --prompt-mode unified_fewshot --run-lem \
    --out-dir "${OUT_DIR}/dream_inst_popqa_s16"

  for ALG in origin maskgit_plus semi_ar_b32; do
    python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
      --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision bf16 \
      --split fm4_30 --k 8 --steps 0 --alg "${ALG}" --prompt-mode unified_fewshot --open-prompt-mode chat_template \
      --out-dir "${OUT_DIR}/fm4_dream_inst_${ALG}"
  done

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 \
    --split pilot --k 8 --steps 0 --alg semi_ar_b32 --prompt-mode unified_fewshot --open-prompt-mode chat_template --run-lem \
    --out-dir "${OUT_DIR}/llada_inst_semi_ar"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 \
    --datasets popqa_stratified --split pilot --k 8 --steps 16 --alg entropy --prompt-mode unified_fewshot --run-lem \
    --out-dir "${OUT_DIR}/llada_inst_popqa_s16"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 \
    --split fm4_30 --k 8 --steps 0 --alg maskgit_plus --prompt-mode unified_fewshot --open-prompt-mode chat_template \
    --out-dir "${OUT_DIR}/fm4_llada_inst_maskgit_plus"
else
  echo "=== RTX 3090 Stage 2: Full 445q Native BF16 Diagnostic Suite ==="
  # 1. Twin controls (Full 445q)
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Dream-org/Dream-v0-Base-7B --arch dream --precision bf16 --split full --k 8 --alg entropy --prompt-mode unified_fewshot --out-dir "${OUT_DIR}/dream_base_entropy"
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision bf16 --split full --k 8 --alg entropy --prompt-mode unified_fewshot --open-prompt-mode chat_template --run-lem --out-dir "${OUT_DIR}/dream_inst_entropy"
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision bf16 --datasets infinity_chat100 --split full --k 8 --alg entropy --prompt-mode unified_fewshot --open-prompt-mode unified_fewshot --out-dir "${OUT_DIR}/dream_inst_open_fewshot"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Qwen/Qwen2.5-7B --arch ar --precision bf16 --split full --k 8 --prompt-mode unified_fewshot --out-dir "${OUT_DIR}/qwen_base_ar"
  for TEMP in 0.6 0.8 1.0; do
    TAG="${TEMP/./}"
    python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Qwen/Qwen2.5-7B-Instruct --arch ar --precision bf16 --split full --k 8 --temperature "${TEMP}" --prompt-mode unified_fewshot --open-prompt-mode chat_template --out-dir "${OUT_DIR}/qwen_inst_ar_t${TAG}"
  done
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Qwen/Qwen2.5-7B-Instruct --arch ar --precision bf16 --datasets infinity_chat100 --split full --k 8 --prompt-mode unified_fewshot --open-prompt-mode unified_fewshot --out-dir "${OUT_DIR}/qwen_inst_open_fewshot"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Base --arch llada --precision bf16 --split full --k 8 --alg entropy --prompt-mode unified_fewshot --out-dir "${OUT_DIR}/llada_base_entropy"
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 --split full --k 8 --alg semi_ar_b32 --prompt-mode unified_fewshot --open-prompt-mode chat_template --run-lem --out-dir "${OUT_DIR}/llada_inst_semi_ar"
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 --datasets coverageqa,infinity_chat100 --split full --k 8 --alg entropy --prompt-mode unified_fewshot --open-prompt-mode chat_template --out-dir "${OUT_DIR}/llada_inst_entropy"
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 --datasets infinity_chat100 --split full --k 8 --alg entropy --prompt-mode unified_fewshot --open-prompt-mode unified_fewshot --out-dir "${OUT_DIR}/llada_inst_open_fewshot"

  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model meta-llama/Meta-Llama-3.1-8B --arch ar --precision bf16 --split full --k 8 --prompt-mode unified_fewshot --out-dir "${OUT_DIR}/llama_base_ar"
  for TEMP in 0.6 0.8 1.0; do
    TAG="${TEMP/./}"
    python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model meta-llama/Meta-Llama-3.1-8B-Instruct --arch ar --precision bf16 --split full --k 8 --temperature "${TEMP}" --prompt-mode unified_fewshot --open-prompt-mode chat_template --out-dir "${OUT_DIR}/llama_inst_ar_t${TAG}"
  done
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model meta-llama/Meta-Llama-3.1-8B-Instruct --arch ar --precision bf16 --datasets infinity_chat100 --split full --k 8 --prompt-mode unified_fewshot --open-prompt-mode unified_fewshot --out-dir "${OUT_DIR}/llama_inst_open_fewshot"

  # 2. FM-3 Full PopQA (32, 16)
  for S in 32 16; do
    python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision bf16 --datasets popqa_stratified --split full --k 8 --steps "${S}" --alg entropy --prompt-mode unified_fewshot --run-lem --out-dir "${OUT_DIR}/dream_inst_popqa_s${S}"
    python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 --datasets popqa_stratified --split full --k 8 --steps "${S}" --alg entropy --prompt-mode unified_fewshot --run-lem --out-dir "${OUT_DIR}/llada_inst_popqa_s${S}"
  done

  # 3. FM-4 Full (CoverageQA + InfChat across remaining algs)
  for ALG in origin maskgit_plus topk_margin semi_ar_b32; do
    python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model Dream-org/Dream-v0-Instruct-7B --arch dream --precision bf16 --datasets coverageqa,infinity_chat100 --split full --k 8 --alg "${ALG}" --prompt-mode unified_fewshot --open-prompt-mode chat_template --out-dir "${OUT_DIR}/fm4_dream_inst_${ALG}"
  done
  for ALG in origin maskgit_plus topk_margin; do
    python3 -u "${WORKDIR}/scripts/run_benchmark.py" --protocol "${PROTO}" --model GSAI-ML/LLaDA-8B-Instruct --arch llada --precision bf16 --datasets coverageqa,infinity_chat100 --split full --k 8 --alg "${ALG}" --prompt-mode unified_fewshot --open-prompt-mode chat_template --out-dir "${OUT_DIR}/fm4_llada_inst_${ALG}"
  done
fi

RUN_DIRS=("${OUT_DIR}"/*/)
python3 -u "${WORKDIR}/scripts/evaluate_run.py" \
  --protocol "${PROTO}" \
  --run-dirs "${RUN_DIRS[@]%/}" \
  --compute-ppl \
  --ppl-model mistralai/Mistral-7B-v0.3 \
  --precision bf16 \
  --out-json "${OUT_DIR}/r6_bf16_eval.json" \
  --plot-dir "${OUT_DIR}/plots"

python3 -u "${WORKDIR}/scripts/analyze_phase_a.py" \
  --eval-json "${OUT_DIR}/r6_bf16_eval.json" \
  --out-dir "${OUT_DIR}" \
  --run-dirs "${RUN_DIRS[@]%/}"
