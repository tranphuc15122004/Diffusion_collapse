#!/usr/bin/env bash
# Deploy and run the frozen block_scout B200 bundle inside the isolated temp workspace.
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE_TAR="${BUNDLE_TAR:-$REPO_DIR/experiments/reach_dev/pool/block_scout/scout_block_b200.tar.gz}"
B200_WORK_DIR="${B200_WORK_DIR:-/workspace/storage-shared/nlp/users/phuctd8/temp}"
RUN_DIR="${RUN_DIR:-$B200_WORK_DIR/scout_block_b200}"
B200_MODELS_DIR="${B200_MODELS_DIR:-/workspace/storage-shared/nlp/users/phuctd8/models}"
PYTHON="${PYTHON:-$B200_WORK_DIR/diffu_venv/bin/python}"
OUT="${OUT:-$RUN_DIR/ket_qua_block}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
GPU="${GPU%%,*}"
B200_PROXY="${B200_PROXY-http://10.30.154.118:80}"

usage() {
    echo "Usage: bash scripts/run_block_scout_b200.sh [preflight|check|test|all|sdar|mini|report|pack]" >&2
}

cmd="${1:-all}"
case "$cmd" in
    preflight|check|test|all|sdar|mini|report|pack) ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        usage
        exit 2
        ;;
esac

# Keep all temp files, caches, and runtime libraries under B200_WORK_DIR.
mkdir -p "$B200_WORK_DIR/tmp" \
    "$B200_WORK_DIR/.cache"/{huggingface,pip,torch,triton,uv,matplotlib,cuda}
export TMPDIR="$B200_WORK_DIR/tmp"
export XDG_CACHE_HOME="$B200_WORK_DIR/.cache"
export HF_HOME="$B200_WORK_DIR/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export PIP_CACHE_DIR="$B200_WORK_DIR/.cache/pip"
export UV_CACHE_DIR="$B200_WORK_DIR/.cache/uv"
export TORCH_HOME="$B200_WORK_DIR/.cache/torch"
export TRITON_CACHE_DIR="$B200_WORK_DIR/.cache/triton"
export MPLCONFIGDIR="$B200_WORK_DIR/.cache/matplotlib"
export CUDA_CACHE_PATH="$B200_WORK_DIR/.cache/cuda"
export PYTHONNOUSERSITE=1

# Wire local models (offline) and optional proxy (for pip --target .runtime/{sdar,mini}).
export NO_DOWNLOAD="${NO_DOWNLOAD:-1}"
export MODELS_DIR="$B200_MODELS_DIR"
export SDAR_DIR="${SDAR_DIR:-$B200_MODELS_DIR/SDAR-8B-Chat-b32}"
export MINI_DIR="${MINI_DIR:-$B200_MODELS_DIR/LLaDA2.0-mini}"
export BGE_DIR="${BGE_DIR:-$B200_MODELS_DIR/bge-m3}"
export PYTHON OUT GPU

if [[ -n "$B200_PROXY" ]]; then
    export http_proxy="$B200_PROXY"
    export https_proxy="$B200_PROXY"
    export HTTP_PROXY="$B200_PROXY"
    export HTTPS_PROXY="$B200_PROXY"
fi

# Non-destructive extraction: never overwrite an existing RUN_DIR (preserves checkpoints & .runtime).
if [[ ! -f "$RUN_DIR/run_all.sh" ]]; then
    if [[ ! -f "$BUNDLE_TAR" ]]; then
        echo "Missing bundle archive: $BUNDLE_TAR" >&2
        exit 1
    fi
    echo "Extracting $BUNDLE_TAR -> $RUN_DIR"
    mkdir -p "$RUN_DIR"
    tar -xzf "$BUNDLE_TAR" --strip-components=1 -C "$RUN_DIR"
fi

if [[ "$cmd" != "preflight" ]]; then
    exec bash "$RUN_DIR/run_all.sh" "$cmd"
fi

# --- Preflight ---
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing or non-executable PYTHON: $PYTHON" >&2
    exit 1
fi
"$PYTHON" -m pip --version

bash "$RUN_DIR/run_all.sh" check

for pair in "SDAR_DIR:$SDAR_DIR" "MINI_DIR:$MINI_DIR" "BGE_DIR:$BGE_DIR"; do
    label="${pair%%:*}"
    dir="${pair#*:}"
    if [[ ! -d "$dir" ]]; then
        echo "Missing model directory ($label): $dir" >&2
        exit 1
    fi
    inc="$(find "$dir" -name '*.incomplete' -print)"
    if [[ -n "$inc" ]]; then
        echo "Found incomplete download files in $label ($dir):" >&2
        echo "$inc" >&2
        exit 1
    fi
    echo "OK $label: $dir (0 incomplete)"
done

(
    cd -- "$RUN_DIR"
    export CUDA_VISIBLE_DEVICES="$GPU"
    export PYTHONPATH="$RUN_DIR"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    "$PYTHON" - <<'PY'
import torch
from experiments.reach_dev.pool.block_scout.run import resolve

if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("CUDA with BF16 is required on the selected GPU.")

free_b, total_b = torch.cuda.mem_get_info(0)
free_gib = free_b / (2**30)
total_gib = total_b / (2**30)
auto_workers = 2 if free_gib >= 110 else 1
print(
    f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | "
    f"free {free_gib:.1f}/{total_gib:.1f} GiB | auto WORKERS={auto_workers}"
)
for name in ("sdar", "mini", "bge"):
    resolved = resolve(name)
    print(f"VERIFIED {name}: {resolved}")
PY
)

bash "$RUN_DIR/run_all.sh" test

echo "PREFLIGHT OK: ready to launch in tmux with GPU=$GPU bash scripts/run_block_scout_b200.sh all"
