#!/usr/bin/env bash
# Foreground by design. Run in tmux or with nohup for an unattended B200 job.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_TELEMETRY=1
export OUT="${OUT:-ket_qua_block}"
P="${PYTHON:-python3}"
M=experiments.reach_dev.pool.block_scout
cmd="${1:-all}"
export PYTHONPATH="$PWD"
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS --quiet
else shasum -a 256 -c SHA256SUMS >/dev/null; fi
"$P" -m "$M.run" check
case "$cmd" in
  check) exit 0 ;;
  test) exec "$P" -m "$M.selftest" ;;
  all|sdar|mini|report|pack) ;;
  *) echo "Usage: bash run_all.sh [check|test|sdar|mini|report|pack]"; exit 2 ;;
esac
mkdir -p "$OUT"
exec 9>"$OUT/.lock"
flock -n 9 || { echo "Already running in $OUT. See $OUT/workers.log"; exit 2; }
if [ "$cmd" = pack ]; then exec "$P" -m "$M.run" pack; fi
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
"$P" -c 'import torch; assert tuple(map(int,torch.__version__.split(".")[:2])) >= (2,6), "Use PyTorch >=2.6 for BGE"; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires CUDA BF16 PyTorch"; print(torch.__version__, torch.cuda.get_device_name(0)); print(torch.ones(1,device="cuda").sum().item())'
trap '"$P" -m "$M.run" pack; exit 130' INT TERM
prepare() {
    local sub="$1" tf="$2" tok="$3"
    local dest="$PWD/.runtime/$sub"
    export PYTHONPATH="$PWD:$dest"
    if ! "$P" -c "import torch, transformers, accelerate, yaml, scipy, sentencepiece, sklearn, tokenizers; assert transformers.__version__ == '$tf'; import $M.sdar, $M.report" >/dev/null 2>&1; then
        if [ "${NO_INSTALL:-0}" = 1 ]; then echo "Missing runtime $sub / transformers==$tf"; return 1; fi
        echo "Preparing independent $sub runtime. Existing PyTorch stays unchanged."
        mkdir -p "$dest"
        "$P" -m pip install -q --target "$dest" --upgrade --no-deps "transformers==$tf" "tokenizers==$tok" \
            'huggingface-hub==0.36.0' 'accelerate==1.12.0' safetensors \
            sentencepiece protobuf PyYAML tqdm packaging filelock regex requests fsspec psutil \
            charset-normalizer urllib3 idna certifi hf-xet
        if ! "$P" -c 'import scipy, sklearn, jinja2, numpy' >/dev/null 2>&1; then
            "$P" -m pip install -q --target "$dest" --upgrade numpy scipy scikit-learn jinja2
        fi
    fi
    "$P" -c "import transformers; assert transformers.__version__ == '$tf'; import $M.sdar, $M.report"
}
if [ "$cmd" = all ] || [ "$cmd" = sdar ]; then
    prepare sdar 4.52.4 0.21.4
    "$P" -u -m "$M.run" sdar
fi
if [ "$cmd" != sdar ]; then
    prepare mini 4.57.6 0.22.1
    if [ "$cmd" != report ]; then "$P" -u -m "$M.run" mini; fi
    if [ "$cmd" != mini ]; then "$P" -u -m "$M.run" report; fi
fi
