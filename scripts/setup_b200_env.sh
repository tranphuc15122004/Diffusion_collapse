#!/usr/bin/env bash
# Idempotent setup for dual isolated B200 (Blackwell sm_100, CUDA 13.0, 180GB) environments:
#   - .venv_b200_main (transformers==4.57.6): Dream-7B, LLaDA-8B, LLaDA2.0-mini, + BGE/SciPy analysis
#   - .venv_b200_sdar (transformers==4.52.4): SDAR-8B-Chat-b32 (with native flash_attn OR verified PyTorch fallback)
#
# Optional env vars:
#   USE_SYSTEM_TORCH=1   Reuse container/system torch (creates venvs with --system-site-packages)
#   FORCE_REBUILD=1      Recreate both virtualenvs from scratch
#   PY_VER=3.12          Python version for uv venv (falls back to python3 if unavailable)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_MAIN="${VENV_MAIN:-$ROOT/.venv_b200_main}"
VENV_SDAR="${VENV_SDAR:-$ROOT/.venv_b200_sdar}"
USE_SYSTEM_TORCH="${USE_SYSTEM_TORCH:-0}"
FORCE_REBUILD="${FORCE_REBUILD:-0}"
PY_VER="${PY_VER:-3.12}"

echo "=== [B200 SETUP] Hardware & CUDA Inspection ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader || nvidia-smi || true
else
  echo "[WARN] nvidia-smi not found on PATH."
fi
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -n 2 || true
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "[B200 SETUP] Installing uv..."
  if command -v python3 >/dev/null 2>&1; then
    python3 -m pip install -q --upgrade uv || curl -LsSf https://astral.sh/uv/install.sh | sh
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

COMMON_DEPS=(
  "huggingface_hub==0.36.2"
  "accelerate==1.13.0"
  "einops==0.8.2"
  "pyyaml==6.0.3"
  "scipy==1.16.3"
  "scikit-learn==1.8.0"
  "numpy>=2.1.0,<3.0.0"
  "sentencepiece>=0.2.0"
  "protobuf>=5.29.0"
  "safetensors>=0.4.5"
  "matplotlib>=3.8.0"
  "pytest>=8.0.0"
)

install_torch_for_b200() {
  local venv_py="$1"
  if "$venv_py" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "[B200 SETUP] CUDA PyTorch already active in $venv_py"
    return 0
  fi
  echo "[B200 SETUP] Installing PyTorch cu130 (Blackwell sm_100) into $venv_py ..."
  if uv pip install --python "$venv_py" -q --index-url https://download.pytorch.org/whl/cu130 torch; then
    return 0
  fi
  echo "[WARN] cu130 index unavailable; trying cu128 PyTorch (Blackwell sm_100 compatible) ..."
  uv pip install --python "$venv_py" -q --index-url https://download.pytorch.org/whl/cu128 torch
}

smoke_check_venv() {
  local venv_py="$1"
  local expected_tf="$2"
  local check_sdar="${3:-0}"
  ROOT_DIR="$ROOT" EXPECTED_TF="$expected_tf" CHECK_SDAR="$check_sdar" "$venv_py" - << 'EOF'
import os, sys
sys.path.insert(0, os.environ["ROOT_DIR"])
import torch
import torch.nn.functional as F
import transformers

exp_tf = os.environ["EXPECTED_TF"]
assert transformers.__version__ == exp_tf, f"Expected transformers=={exp_tf}, got {transformers.__version__}"
assert torch.cuda.is_available(), "CUDA is not available in PyTorch!"

dev = torch.device("cuda:0")
cap = torch.cuda.get_device_capability(dev)
name = torch.cuda.get_device_name(dev)
a = torch.randn((8, 16, 64), device=dev, dtype=torch.bfloat16)
q = k = v = torch.randn((2, 4, 16, 64), device=dev, dtype=torch.bfloat16)
out_mm = a @ a.transpose(-1, -2)
out_sdpa = F.scaled_dot_product_attention(q, k, v)
assert torch.isfinite(out_mm).all() and torch.isfinite(out_sdpa).all()

mode_msg = ""
if os.environ.get("CHECK_SDAR") == "1":
    from src.model_loader import ensure_sdar_flash_attn_fallback
    used_fb = ensure_sdar_flash_attn_fallback()
    from flash_attn.ops.triton.layer_norm import rms_norm_fn
    w = torch.ones((64,), device=dev, dtype=torch.bfloat16)
    rn = rms_norm_fn(a, w, eps=1e-6)
    assert torch.isfinite(rn).all()
    mode_msg = f" | sdar_rms_norm={'pytorch_sdpa_fallback' if used_fb else 'native_flash_attn'}"

print(
    f"[SMOKE OK] GPU={name} (sm_{cap[0]}{cap[1]}) | torch={torch.__version__} "
    f"| cuda={torch.version.cuda} | transformers={transformers.__version__}{mode_msg}"
)
EOF
}

build_one_venv() {
  local venv_dir="$1"
  local tf_ver="$2"
  local check_sdar="${3:-0}"
  local venv_py="$venv_dir/bin/python"

  if [ "$FORCE_REBUILD" -eq 1 ] && [ -d "$venv_dir" ]; then
    rm -rf "$venv_dir"
  fi

  if [ -x "$venv_py" ] && smoke_check_venv "$venv_py" "$tf_ver" "$check_sdar" >/dev/null 2>&1; then
    echo "[SKIP] $venv_dir already ready (transformers==$tf_ver)"
    smoke_check_venv "$venv_py" "$tf_ver" "$check_sdar"
    return 0
  fi

  echo "[B200 SETUP] Creating $venv_dir (transformers==$tf_ver, USE_SYSTEM_TORCH=$USE_SYSTEM_TORCH)..."
  local sys_flag=()
  if [ "$USE_SYSTEM_TORCH" -eq 1 ]; then
    sys_flag=("--system-site-packages")
  fi
  if ! uv venv "$venv_dir" --python "$PY_VER" "${sys_flag[@]}" >/dev/null 2>&1; then
    uv venv "$venv_dir" --python "$(command -v python3)" "${sys_flag[@]}"
  fi

  if [ "$USE_SYSTEM_TORCH" -ne 1 ]; then
    install_torch_for_b200 "$venv_py"
  fi

  uv pip install --python "$venv_py" -q "transformers==${tf_ver}" "${COMMON_DEPS[@]}"
  smoke_check_venv "$venv_py" "$tf_ver" "$check_sdar"
}

build_one_venv "$VENV_MAIN" "4.57.6" "0"
build_one_venv "$VENV_SDAR" "4.52.4" "1"

echo "=== [B200 SETUP COMPLETE] Both environments verified ready ==="
