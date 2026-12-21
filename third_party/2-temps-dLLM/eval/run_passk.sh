#!/bin/bash
# Pass@k evaluation for masked diffusion LLMs (LLaDA / Dream).
#
# Runs each requested sampling method across K seeds and the given datasets,
# saving per-(method, seed, dataset) generations, then aggregates accuracy,
# NFEs and wall-time across seeds.
#
# Usage:
#   bash eval/run_passk.sh <config.yaml> [datasets] [methods] [temperatures] [k] [save_path]
#
# Methods (comma-separated). Hyper-parameters are encoded in the tag:
#   AR                         autoregressive, one token/step
#   low_confidence-K<steps>    fixed-step, highest-confidence first   (e.g. low_confidence-K256)
#   random-K<steps>            fixed-step, random positions           (e.g. random-K256)
#   TLC[-K<steps>][-tp<t>]     confidence-proportional, stochastic    (e.g. TLC, TLC-tp0.5)
#   fast_dllm-t<thres>         confidence-threshold                   (e.g. fast_dllm-t0.9)
#   TCT-t<thres>[-tp<t>]       stochastic confidence-threshold        (e.g. TCT-t0.9-tp0.5)
#
# Environment overrides:
#   EVAL_BATCH_SIZE          dataloader batch size (default 8)
#   EVAL_ACCELERATE_CONFIG   accelerate config file (default accelerate_configs/2gpu_ddp.yaml)
#   EVAL_N_TEST              cap #examples per dataset (handy for smoke tests)

set -e
set -f

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ $# -lt 1 ]; then
  sed -n '2,24p' "$0"
  exit 1
fi

CONFIG_PATH=$1
DATASETS=${2:-"gsm8k,humaneval"}
METHODS=${3:-"AR,low_confidence-K256,random-K256,TLC,fast_dllm-t0.9,TCT-t0.9-tp0.5"}
TEMPERATURES=${4:-"0.0"}
K=${5:-16}
SAVE_PATH=${6:-"./eval_results"}

BATCH_SIZE=${EVAL_BATCH_SIZE:-8}
ACCEL_CONFIG=${EVAL_ACCELERATE_CONFIG:-"$PROJECT_ROOT/accelerate_configs/2gpu_ddp.yaml"}

export HF_ALLOW_CODE_EVAL=1
export TOKENIZERS_PARALLELISM=false

# Seeds 0 .. K-1
SEEDS=$(seq -s, 0 $((K - 1)))

echo "=========================================="
echo "Pass@k evaluation"
echo "  config:       $CONFIG_PATH"
echo "  datasets:     $DATASETS"
echo "  methods:      $METHODS"
echo "  temperatures: $TEMPERATURES"
echo "  seeds:        $SEEDS (k=$K)"
echo "  save_path:    $SAVE_PATH"
echo "=========================================="

IFS=',' read -ra METHOD_ARR <<<"$METHODS"
IFS=',' read -ra DATASET_ARR <<<"$DATASETS"
IFS=',' read -ra TEMP_ARR <<<"$TEMPERATURES"

cd "$PROJECT_ROOT"

for METHOD in "${METHOD_ARR[@]}"; do
  # Parse the method tag into base + optional steps (K) / thres (t) / temperature_pos (tp).
  IFS='-' read -ra PARTS <<<"$METHOD"
  BASE="${PARTS[0]}"
  STEPS=""
  THRES=""
  TP=""
  for mod in "${PARTS[@]:1}"; do
    case "$mod" in
      K*) STEPS="${mod#K}" ;;
      tp*) TP="${mod#tp}" ;; # must precede t* (tp also matches t*)
      t*) THRES="${mod#t}" ;;
    esac
  done

  METHOD_ARGS=(--remasking "$BASE")
  case "$BASE" in
    AR) ;;
    low_confidence | random)
      [ -z "$STEPS" ] && {
        echo "ERROR: $BASE requires -K<steps> (e.g. ${BASE}-K256)"
        exit 1
      }
      METHOD_ARGS+=(--diffusion_steps "$STEPS")
      ;;
    TLC)
      [ -n "$STEPS" ] && METHOD_ARGS+=(--diffusion_steps "$STEPS")
      [ -n "$TP" ] && METHOD_ARGS+=(--temperature_pos "$TP")
      ;;
    fast_dllm)
      [ -z "$THRES" ] && {
        echo "ERROR: fast_dllm requires -t<thres> (e.g. fast_dllm-t0.9)"
        exit 1
      }
      METHOD_ARGS+=(--thres "$THRES")
      ;;
    TCT)
      [ -z "$THRES" ] && {
        echo "ERROR: TCT requires -t<thres> (e.g. TCT-t0.9-tp0.5)"
        exit 1
      }
      METHOD_ARGS+=(--thres "$THRES")
      [ -n "$TP" ] && METHOD_ARGS+=(--temperature_pos "$TP")
      ;;
    *)
      echo "ERROR: unknown method '$BASE' in tag '$METHOD'"
      exit 1
      ;;
  esac

  for TEMP in "${TEMP_ARR[@]}"; do
    for DATASET in "${DATASET_ARR[@]}"; do
      # One launch per (method, temp, dataset): eval.eval loads the model once and
      # evaluates every seed in-process (--seeds), writing one dir per seed named
      # so aggregate_results.py can parse it
      # (checkpoint-<tag>_seed_<seed>_temp_policy_<temp>).
      RUN_DIR="$SAVE_PATH/$METHOD"
      mkdir -p "$RUN_DIR"

      EVAL_ARGS=(-m eval.eval
        --config "$CONFIG_PATH"
        --dataset "$DATASET"
        --batch_size "$BATCH_SIZE"
        --output_dir "$RUN_DIR"
        --run_name "$METHOD"
        --seeds "$SEEDS"
        --temperature "$TEMP"
        "${METHOD_ARGS[@]}")
      [ -n "$EVAL_N_TEST" ] && EVAL_ARGS+=(--n_test "$EVAL_N_TEST")

      PORT=$((29500 + RANDOM % 1000))
      echo ">> method=$METHOD dataset=$DATASET seeds=0..$((K - 1)) temp=$TEMP (port=$PORT)"
      accelerate launch --config_file "$ACCEL_CONFIG" --main_process_port "$PORT" "${EVAL_ARGS[@]}"
    done
  done
done

echo ""
echo "Aggregating results in $SAVE_PATH ..."
python -m eval.aggregate_results --results_dir "$SAVE_PATH"
echo "Done."
