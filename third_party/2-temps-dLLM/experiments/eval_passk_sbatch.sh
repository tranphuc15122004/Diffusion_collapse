#!/bin/bash
#SBATCH --job-name=eval_passk
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#
# Thin SLURM wrapper around eval/run_passk.sh. Edit the SBATCH directives
# (partition / account / time / GPUs) for your cluster, then submit:
#   sbatch experiments/eval_passk_sbatch.sh

set -e

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"

# Activate your environment (edit to match your setup):
# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate rl-dllm

bash eval/run_passk.sh configs/llada_8b_instruct.yaml \
  "gsm8k,humaneval" \
  "AR,low_confidence-K256,random-K256,TLC,fast_dllm-t0.9,TCT-t0.9-tp0.5" \
  "0.0" \
  16
