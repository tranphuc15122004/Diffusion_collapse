#!/bin/bash
#SBATCH --job-name=passk_humaneval_llada
#SBATCH --partition=delta
#SBATCH --account=deltausers
#SBATCH --gres=gpu:2
#SBATCH --mem=80G
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#
# Pass@k on HumanEval with LLaDA-8B-Instruct, token-sampling temperature T=0.8.
#   TCT       (thres=0.6, T_pos=0.1)   over 96 seeds  (pass@k, k <= 96)
#   fast_dllm (thres=0.6)              over 96 seeds  (pass@k, k <= 96)
#   AR        (1 token / step)         over 32 seeds  (pass@k, k <= 32)
#
# Adjust the SBATCH partition/account/time and the conda env for your cluster.

set -e

cd ~/RL-dLLM-public

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rl-dllm   # env with the deps from pyproject.toml / env.yml

export EVAL_BATCH_SIZE=8
export EVAL_ACCELERATE_CONFIG="$PWD/accelerate_configs/2gpu_ddp.yaml"

CONFIG=configs/llada_8b_instruct.yaml
DATASET=humaneval
TTOKEN=0.8   # token-sampling temperature (--temperature)

# run_passk.sh args: <config> <datasets> <methods> <temperatures> <k = #seeds>
# Seeds are 0..k-1; each method runs once per seed for pass@k.
bash eval/run_passk.sh "$CONFIG" "$DATASET" "TCT-t0.6-tp0.1" "$TTOKEN" 96
bash eval/run_passk.sh "$CONFIG" "$DATASET" "fast_dllm-t0.6" "$TTOKEN" 96
bash eval/run_passk.sh "$CONFIG" "$DATASET" "AR" "$TTOKEN" 32
