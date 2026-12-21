# Tempered unmasking for diffusion language models

**Paper:** https://arxiv.org/abs/2604.09921

Companion code for [*A Tale of Two Temperatures: Simple, Efficient, and Diverse
Sampling from Diffusion Language Models*](https://arxiv.org/abs/2604.09921).
Diffusion LLMs are typically decoded with greedy, confidence-based unmasking,
which is fast but can harm sample diversity (in terms of pass@k).
We show that, alongside the usual *token* temperature, tempering
**where** to unmask — a second, *position* temperature over the
confidence-based remasking heuristics — restores diversity at essentially no
extra cost. The resulting tempered strategies (`TLC`, `TCT` below) close most
of the pass@k gap to autoregressive sampling while needing far fewer model
calls, and come out ahead once performance is normalised by compute
(pass@NFE).

This repo contains a minimal **pass@k / pass@NFE** evaluation of these
training-free decoding (unmasking) strategies for **LLaDA-8B-Instruct** and
**Dream-7B** on GSM8K, MATH, HumanEval and MBPP. The base models are loaded
from the HuggingFace Hub (`trust_remote_code=True`); no fine-tuning or
checkpoints are required.

## Results

![HumanEval pass@k for LLaDA-8B-Instruct](figures/passk_humaneval_llada.png)

pass@k on HumanEval for LLaDA-8B-Instruct. **Left:** pass@k vs `k` — the
tempered strategy `TCT` recovers the diversity (steep pass@k slope) of
autoregressive sampling. **Right:** pass@k vs NFEs — normalised by compute,
`TCT` and `fast_dllm` dominate autoregressive sampling, reaching the same
pass@k with far fewer model calls. Reproduce from the saved generations with
[`eval_results/plots.ipynb`](eval_results/plots.ipynb).

## Decoding strategies

Pass the strategy via `--remasking` (or a method tag to `run_passk.sh`):

| Strategy | Description | Extra parameters |
|---|---|---|
| `AR` | Autoregressive: one token per step, always the left-most masked position | – |
| `low_confidence` | Each step unmasks the K positions whose predicted token has the highest confidence | `--diffusion_steps` |
| `random` | Each step unmasks K random masked positions | `--diffusion_steps` |
| `TLC` | Stochastic unmasking: positions sampled with probability proportional to (tempered) confidence | `--temperature_pos` (opt. `--diffusion_steps`) |
| `fast_dllm` | Unmasks every position whose confidence exceeds a threshold | `--thres` |
| `TCT` | Stochastic variant of `fast_dllm`: thresholded *tempered-confidence* unmasking | `--thres`, `--temperature_pos` |

For the fixed-step strategies, `--diffusion_steps` is the number of denoising
steps `S`; the number of tokens unmasked per step is `K = gen_length / S`
(e.g. `gen_length 256` with `--diffusion_steps 256` unmasks one token per step).

All strategies live in [`common/generation/generation.py`](common/generation/generation.py).

## Install

```bash
# pip (Python 3.12)
pip install -e .

# or conda
conda env create -f env.yml && conda activate passk-dllm
```

## Run

The launcher runs every method across `k` seeds and the requested datasets, then
aggregates accuracy / NFEs / wall-time across seeds:

```bash
bash eval/run_passk.sh <config.yaml> [datasets] [methods] [temperatures] [k] [save_path]
```

Example — all six methods on GSM8K + HumanEval, 16 seeds, with LLaDA:

```bash
bash eval/run_passk.sh configs/llada_8b_instruct.yaml \
  "gsm8k,humaneval" \
  "AR,low_confidence-K256,random-K256,TLC,fast_dllm-t0.9,TCT-t0.9-tp0.5" \
  "0.0" 16
```

Method tags encode their hyper-parameters: `low_confidence-K256`, `fast_dllm-t0.9`,
`TCT-t0.9-tp0.5`, `TLC-tp0.5`, etc. Swap in `configs/dream_7b.yaml` for Dream.

Useful environment overrides:

- `EVAL_BATCH_SIZE` — dataloader batch size (default 8)
- `EVAL_ACCELERATE_CONFIG` — accelerate config (default `accelerate_configs/2gpu_ddp.yaml`)
- `EVAL_N_TEST` — cap the number of examples per dataset (handy for smoke tests)

A single run is just a direct call to `eval.eval`. The model is loaded once and
each of `--seeds` is evaluated in turn (one result dir per seed):

```bash
accelerate launch --config_file accelerate_configs/1gpu.yaml -m eval.eval \
  --config configs/llada_8b_instruct.yaml --dataset gsm8k \
  --remasking TLC --temperature_pos 0.5 \
  --seeds 0,1,2,3 --run_name TLC --output_dir eval_results/TLC
```

On a SLURM cluster, edit and submit the wrapper:

```bash
sbatch experiments/eval_passk_sbatch.sh
```

Each run writes `<dataset>_..._generations.json` under
`<save_path>/<method>/checkpoint-<method>_seed_<seed>_temp_policy_<t>/`;
`eval/aggregate_results.py` parses those into `detailed_results.csv`,
`summary_statistics.csv` and a printed table per dataset.

> HumanEval / MBPP execute model-generated code via HuggingFace's `code_eval`
> metric (`HF_ALLOW_CODE_EVAL=1`, set automatically by the launcher). Run in a
> sandboxed environment.

## Layout

```
common/generation/generation.py   # the six unmasking strategies + generate loop
common/config/                     # config schema + HF cache setup
common/parsing/                    # answer extraction / correctness checks
data/                              # GSM8K / MATH / HumanEval / MBPP loaders
eval/eval.py                       # single-run generation entry point
eval/run_passk.sh                  # multi-method × multi-seed launcher
eval/aggregate_results.py          # aggregate accuracy/NFEs/wall-time across seeds
configs/                           # LLaDA / Dream evaluation configs
accelerate_configs/                # 1-GPU and 2-GPU DDP accelerate configs
eval_results/plots.ipynb           # pass@k / pass@NFE plots from saved generations
```

## Built on

This code builds on:

- [apple/ml-rl-dllm](https://github.com/apple/ml-rl-dllm)
- [dllm-reasoning/d1](https://github.com/dllm-reasoning/d1)
