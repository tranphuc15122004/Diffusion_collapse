set -e
cd /content && mkdir -p next && cd next && tar -xzf ../next.tar.gz && sha256sum -c --quiet SHA256SUMS && echo "code intact"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "cores $(nproc) | ram $(free -g | awk 'NR==2{print $2}') GB | disk $(df -BG --output=avail /content | tail -1)"
python3 -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'
[ -d deps/transformers ] || python3 -m pip install -q --no-deps --target deps transformers==4.52.4 tokenizers==0.21.4 huggingface_hub==0.36.2 2>&1 | tail -2
mkdir -p models jobs out
export PYTHONPATH=$PWD:$PWD/deps TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_MODULES_CACHE=$PWD/.hf_modules HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DOWNLOAD_TIMEOUT=90
python3 -c 'import transformers, tokenizers, scipy, yaml, accelerate, safetensors; print("transformers", transformers.__version__, "tokenizers", tokenizers.__version__)'
cat > fetch.py <<'P'
import sys, time
from pathlib import Path
from huggingface_hub import snapshot_download
from experiments.reach_dev.pool.lfcode.b200_plan import MODELS
n = sys.argv[1]
for k in range(6):
    try:
        snapshot_download(MODELS[n][0], revision=MODELS[n][1], local_dir=f'models/{n}', max_workers=8); Path(f'models/{n}.ok').touch(); print('FETCHED', n, flush=True); break
    except Exception as e: print(type(e).__name__, str(e)[:300], flush=True); time.sleep(10)
P
for n in llada dream; do [ -e models/$n.ok ] || pgrep -f "fetch.py $n" > /dev/null || setsid nohup python3 fetch.py $n >> fetch.log 2>&1 < /dev/null & done
sleep 1
if command -v nvidia-cuda-mps-control > /dev/null && ! pgrep -f "nvidia-cuda-mps-control -d" > /dev/null; then nvidia-cuda-mps-control -d && echo "MPS on"; fi
gb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$gb" -lt 36000 ]; then pgrep -f seq.sh > /dev/null || setsid nohup bash seq.sh > seq.log 2>&1 < /dev/null &
else { mv later/*.py jobs/ 2> /dev/null || true; }; for n in ${WORKERS:-llada dream}; do pgrep -f "serve.py $n\$" > /dev/null || setsid nohup python3 -u serve.py $n >> serve.log 2>&1 < /dev/null & done; fi
sleep 1; echo "STARTED on a card with $gb MB"
