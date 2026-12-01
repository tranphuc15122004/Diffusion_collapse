#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKDIR="$(dirname "$SCRIPT_DIR")"
PROTO="${WORKDIR}/configs/r6_protocol.yaml"
R5_DIR="${WORKDIR}/results/r5_pilot"
OUT_DIR="${WORKDIR}/results/phase_a_r5"
mkdir -p "${OUT_DIR}"

echo "================================================================="
echo "WAVE A1.1: Dream/Qwen Confounder Fixes (Prompt, AR Temp, Semi-AR)"
echo "================================================================="

echo "--- A1.1a: Prompt Control (Dream-Inst unified_fewshot on INFINITY-CHAT100 pilot) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model Dream-org/Dream-v0-Instruct-7B \
  --arch dream \
  --precision nf4 \
  --datasets infinity_chat100 \
  --split pilot \
  --k 8 \
  --steps 0 \
  --alg entropy \
  --prompt-mode unified_fewshot \
  --open-prompt-mode unified_fewshot \
  --out-dir "${OUT_DIR}/dream_inst_open_fewshot"

echo "--- A1.1b: Prompt Control (Qwen-Inst unified_fewshot on INFINITY-CHAT100 pilot) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model Qwen/Qwen2.5-7B-Instruct \
  --arch ar \
  --precision nf4 \
  --datasets infinity_chat100 \
  --split pilot \
  --k 8 \
  --prompt-mode unified_fewshot \
  --open-prompt-mode unified_fewshot \
  --out-dir "${OUT_DIR}/qwen_inst_open_fewshot"

echo "--- A1.1c: Qwen2.5-7B-Instruct AR Temperature Sweep (0.8 and 1.0, pilot 100q) ---"
for TEMP in 0.8 1.0; do
  TAG="${TEMP/./}"
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" \
    --model Qwen/Qwen2.5-7B-Instruct \
    --arch ar \
    --precision nf4 \
    --split pilot \
    --k 8 \
    --temperature "${TEMP}" \
    --prompt-mode unified_fewshot \
    --open-prompt-mode chat_template \
    --out-dir "${OUT_DIR}/qwen_inst_ar_t${TAG}"
done

echo "--- A1.1d: Dream-7B-Instruct Semi-AR B=32 on fm4_30 ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model Dream-org/Dream-v0-Instruct-7B \
  --arch dream \
  --precision nf4 \
  --split fm4_30 \
  --k 8 \
  --steps 0 \
  --alg semi_ar_b32 \
  --prompt-mode unified_fewshot \
  --open-prompt-mode chat_template \
  --out-dir "${OUT_DIR}/fm4_dream_inst_semi_ar_b32"

echo "=== Intermediate Eval for Wave A1.1 (Dream/Qwen Confounders) ==="
A11_RUNS=(
  "${R5_DIR}/dream_base_entropy"
  "${R5_DIR}/dream_inst_entropy"
  "${R5_DIR}/qwen_base_ar"
  "${R5_DIR}/qwen_inst_ar"
  "${R5_DIR}/fm4_dream_inst_entropy"
  "${R5_DIR}/fm4_dream_inst_origin"
  "${R5_DIR}/fm4_dream_inst_maskgit_plus"
  "${R5_DIR}/fm4_dream_inst_topk_margin"
  "${OUT_DIR}/fm4_dream_inst_semi_ar_b32"
  "${OUT_DIR}/dream_inst_open_fewshot"
  "${OUT_DIR}/qwen_inst_open_fewshot"
  "${OUT_DIR}/qwen_inst_ar_t08"
  "${OUT_DIR}/qwen_inst_ar_t10"
)
python3 -u "${WORKDIR}/scripts/evaluate_run.py" \
  --protocol "${PROTO}" \
  --run-dirs "${A11_RUNS[@]}" \
  --compute-ppl \
  --ppl-model mistralai/Mistral-7B-v0.3 \
  --precision nf4 \
  --out-json "${OUT_DIR}/wave_a1_1_eval.json" \
  --plot-dir "${OUT_DIR}/plots_a1_1"
python3 -u "${WORKDIR}/scripts/analyze_phase_a.py" \
  --eval-json "${OUT_DIR}/wave_a1_1_eval.json" \
  --out-dir "${OUT_DIR}" \
  --run-dirs "${A11_RUNS[@]}"

echo "================================================================="
echo "WAVE A1.2: LLaDA-8B vs Llama-3.1-8B Cross-Architecture Contingency Gate"
echo "================================================================="

echo "--- A1.2a: LLaDA-8B-Base (pilot 100q, entropy) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model GSAI-ML/LLaDA-8B-Base \
  --arch llada \
  --precision nf4 \
  --split pilot \
  --k 8 \
  --steps 0 \
  --alg entropy \
  --prompt-mode unified_fewshot \
  --out-dir "${OUT_DIR}/llada_base_entropy"

echo "--- A1.2b: LLaDA-8B-Instruct (pilot 100q, global entropy + LEM) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model GSAI-ML/LLaDA-8B-Instruct \
  --arch llada \
  --precision nf4 \
  --split pilot \
  --k 8 \
  --steps 0 \
  --alg entropy \
  --prompt-mode unified_fewshot \
  --open-prompt-mode chat_template \
  --run-lem \
  --out-dir "${OUT_DIR}/llada_inst_entropy"

echo "--- A1.2c: LLaDA-8B-Instruct (pilot 100q, official semi_ar_b32 + LEM) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model GSAI-ML/LLaDA-8B-Instruct \
  --arch llada \
  --precision nf4 \
  --split pilot \
  --k 8 \
  --steps 0 \
  --alg semi_ar_b32 \
  --prompt-mode unified_fewshot \
  --open-prompt-mode chat_template \
  --run-lem \
  --out-dir "${OUT_DIR}/llada_inst_semi_ar"

echo "--- A1.2d: LLaDA-8B-Instruct Prompt Control (unified_fewshot on InfChat 30q) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model GSAI-ML/LLaDA-8B-Instruct \
  --arch llada \
  --precision nf4 \
  --datasets infinity_chat100 \
  --split pilot \
  --k 8 \
  --steps 0 \
  --alg entropy \
  --prompt-mode unified_fewshot \
  --open-prompt-mode unified_fewshot \
  --out-dir "${OUT_DIR}/llada_inst_open_fewshot"

echo "--- A1.2e: Llama-3.1-8B-Base (pilot 100q) ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model meta-llama/Meta-Llama-3.1-8B \
  --arch ar \
  --precision nf4 \
  --split pilot \
  --k 8 \
  --prompt-mode unified_fewshot \
  --out-dir "${OUT_DIR}/llama_base_ar"

echo "--- A1.2f: Llama-3.1-8B-Instruct AR Temp Sweep (0.6, 0.8, 1.0) + Open Fewshot ---"
python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --arch ar \
  --precision nf4 \
  --split pilot \
  --k 8 \
  --temperature 0.6 \
  --prompt-mode unified_fewshot \
  --open-prompt-mode chat_template \
  --out-dir "${OUT_DIR}/llama_inst_ar"

python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
  --protocol "${PROTO}" \
  --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --arch ar \
  --precision nf4 \
  --datasets infinity_chat100 \
  --split pilot \
  --k 8 \
  --temperature 0.6 \
  --prompt-mode unified_fewshot \
  --open-prompt-mode unified_fewshot \
  --out-dir "${OUT_DIR}/llama_inst_open_fewshot"

for TEMP in 0.8 1.0; do
  TAG="${TEMP/./}"
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" \
    --model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --arch ar \
    --precision nf4 \
    --split pilot \
    --k 8 \
    --temperature "${TEMP}" \
    --prompt-mode unified_fewshot \
    --open-prompt-mode chat_template \
    --out-dir "${OUT_DIR}/llama_inst_ar_t${TAG}"
done

echo "--- A1.2g: LLaDA-8B-Instruct FM-3 Step Compression (PopQA pilot, T=32, 16 + LEM) ---"
for S in 32 16; do
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --arch llada \
    --precision nf4 \
    --datasets popqa_stratified \
    --split pilot \
    --k 8 \
    --steps "${S}" \
    --alg entropy \
    --prompt-mode unified_fewshot \
    --run-lem \
    --out-dir "${OUT_DIR}/llada_inst_popqa_s${S}"
done

echo "--- A1.2h: LLaDA-8B-Instruct FM-4 Static Remasking on fm4_30 ---"
python3 - "${WORKDIR}" << 'PY'
import json
from pathlib import Path
import sys
workdir = Path(sys.argv[1])
sys.path.insert(0, str(workdir))
from scripts.run_benchmark import select_items
fm4_ids = {it["id"] for it in select_items(["coverageqa", "popqa_stratified", "infinity_chat100"], "fm4_30")}
out_base = workdir / "results/phase_a_r5"
for src_name, dst_name in [("llada_inst_entropy", "fm4_llada_inst_entropy"), ("llada_inst_semi_ar", "fm4_llada_inst_semi_ar_b32")]:
    src_dir = out_base / src_name
    dst_dir = out_base / dst_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "trajectories").mkdir(exist_ok=True)
    lines = [ln for ln in (src_dir / "predictions.jsonl").read_text().splitlines() if ln.strip() and json.loads(ln)["id"] in fm4_ids]
    (dst_dir / "predictions.jsonl").write_text("\n".join(lines) + "\n")
    if (src_dir / "run_meta.json").exists():
        (dst_dir / "run_meta.json").write_text((src_dir / "run_meta.json").read_text())
    for qid in fm4_ids:
        s_npz = src_dir / "trajectories" / f"{qid}.npz"
        d_npz = dst_dir / "trajectories" / f"{qid}.npz"
        if s_npz.exists() and not d_npz.exists():
            d_npz.symlink_to(s_npz)
PY

for ALG in origin maskgit_plus topk_margin; do
  python3 -u "${WORKDIR}/scripts/run_benchmark.py" \
    --protocol "${PROTO}" \
    --model GSAI-ML/LLaDA-8B-Instruct \
    --arch llada \
    --precision nf4 \
    --split fm4_30 \
    --k 8 \
    --steps 0 \
    --alg "${ALG}" \
    --prompt-mode unified_fewshot \
    --open-prompt-mode chat_template \
    --out-dir "${OUT_DIR}/fm4_llada_inst_${ALG}"
done

echo "=== Evaluating ALL R5 + Wave A1 runs with neutral Mistral-7B-v0.3 PPL ==="
ALL_RUNS=(
  "${R5_DIR}/dream_base_entropy"
  "${R5_DIR}/dream_inst_entropy"
  "${R5_DIR}/qwen_base_ar"
  "${R5_DIR}/qwen_inst_ar"
  "${R5_DIR}/dream_inst_popqa_s32"
  "${R5_DIR}/dream_inst_popqa_s16"
  "${R5_DIR}/fm4_dream_inst_entropy"
  "${R5_DIR}/fm4_dream_inst_origin"
  "${R5_DIR}/fm4_dream_inst_maskgit_plus"
  "${R5_DIR}/fm4_dream_inst_topk_margin"
  "${OUT_DIR}/fm4_dream_inst_semi_ar_b32"
  "${OUT_DIR}/dream_inst_open_fewshot"
  "${OUT_DIR}/qwen_inst_open_fewshot"
  "${OUT_DIR}/qwen_inst_ar_t08"
  "${OUT_DIR}/qwen_inst_ar_t10"
  "${OUT_DIR}/llada_base_entropy"
  "${OUT_DIR}/llada_inst_entropy"
  "${OUT_DIR}/llada_inst_semi_ar"
  "${OUT_DIR}/llada_inst_open_fewshot"
  "${OUT_DIR}/llama_base_ar"
  "${OUT_DIR}/llama_inst_ar"
  "${OUT_DIR}/llama_inst_open_fewshot"
  "${OUT_DIR}/llama_inst_ar_t08"
  "${OUT_DIR}/llama_inst_ar_t10"
  "${OUT_DIR}/llada_inst_popqa_s32"
  "${OUT_DIR}/llada_inst_popqa_s16"
  "${OUT_DIR}/fm4_llada_inst_entropy"
  "${OUT_DIR}/fm4_llada_inst_origin"
  "${OUT_DIR}/fm4_llada_inst_maskgit_plus"
  "${OUT_DIR}/fm4_llada_inst_topk_margin"
  "${OUT_DIR}/fm4_llada_inst_semi_ar_b32"
)

python3 -u "${WORKDIR}/scripts/evaluate_run.py" \
  --protocol "${PROTO}" \
  --run-dirs "${ALL_RUNS[@]}" \
  --compute-ppl \
  --ppl-model mistralai/Mistral-7B-v0.3 \
  --precision nf4 \
  --out-json "${OUT_DIR}/phase_a_r5_eval.json" \
  --plot-dir "${OUT_DIR}/plots"

python3 -u "${WORKDIR}/scripts/analyze_phase_a.py" \
  --eval-json "${OUT_DIR}/phase_a_r5_eval.json" \
  --out-dir "${OUT_DIR}" \
  --run-dirs "${ALL_RUNS[@]}"

echo "=== WAVE A1 COMPLETE ==="
