#!/usr/bin/env bash
# Một lệnh chạy hết phần còn thiếu của bài (PREREG_B200.md). Gõ lại lúc nào cũng được: đang chạy thì chỉ hiện log, đã dừng thì chạy tiếp từ chỗ cũ.
#   bash run_all.sh         chạy ngầm rồi hiện log; Ctrl+C chỉ thoát màn hình log, việc chạy vẫn tiếp tục
#   bash run_all.sh stop    dừng hẳn
# Tuỳ chọn, đặt trước lệnh: GPUS=0,1  WORKERS=6  MODELS_DIR=/thư/mục/chứa/model  PYTHON=/đường/dẫn/python  NO_DOWNLOAD=1
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
PID=run_all.pid
alive() { [ -f $PID ] && kill -0 "$(cat $PID)" 2>/dev/null; }

if [ "${1:-}" = stop ]; then
  alive && kill -TERM -- "-$(cat $PID)" && echo "Đã dừng. Chạy lại lệnh cũ để tiếp tục." || echo "Không có gì đang chạy."
  exit
fi
if [ "${1:-}" != inside ]; then
  if alive; then echo "Đang chạy sẵn, chỉ hiện log."; else
    setsid nohup bash run_all.sh inside "$@" >> b200.log 2>&1 < /dev/null &
    for _ in 1 2 3 4 5; do sleep 1; alive && break; done
  fi
  if ! alive; then tail -n 30 b200.log; echo "Đã dừng ngay từ đầu, lý do ở mấy dòng trên."; exit 1; fi
  echo "Log: $PWD/b200.log   (Ctrl+C chỉ thoát xem log; dừng hẳn: bash run_all.sh stop)"
  tail -n 30 -F b200.log & T=$!; trap 'kill $T 2> /dev/null' EXIT; trap 'exit 130' INT TERM
  while alive; do sleep 2; done; sleep 1; exit  # not `tail --pid`: the program is a child of this shell, which has to collect it when it ends
fi

shift
echo $$ > $PID; trap 'rm -f $PID' EXIT
export PYTHONPATH="$PWD:$PWD/deps" HF_MODULES_CACHE="$PWD/.hf_modules" TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_TELEMETRY=1 PYTHONNOUSERSITE=
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
SHARED=/workspace/storage-shared/nlp/users/phuctd8
if [ -d $SHARED ] && [ -z "${https_proxy:-}" ]; then export https_proxy=http://10.30.154.118:80 http_proxy=http://10.30.154.118:80; fi  # máy B200 của nhóm chỉ ra mạng qua cổng này
say() { echo "$(date '+%d/%m %H:%M:%S') $*"; }
say "=== Bắt đầu trên $(hostname)"; sha256sum -c --quiet SHA256SUMS && say "Mã nguồn còn nguyên."

TORCH='import torch; x = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16); assert float((x @ x).sum()) > 0'
REST='import sys, transformers, scipy, sklearn, numpy, yaml, accelerate, safetensors, sentencepiece, huggingface_hub, google.protobuf, jinja2, tqdm, packaging
v = tuple(map(int, transformers.__version__.split(".")[:2])); assert (4, 51) <= v < (5, 0) and sys.version_info >= (3, 10)'
PY=
for p in "${PYTHON:-}" .venv/bin/python "$SHARED/temp/diffu_venv/bin/python" python3 python; do
  [ -n "$p" ] && command -v "$p" > /dev/null 2>&1 && "$p" -c "$TORCH
$REST" 2> /dev/null && { PY=$p; break; }
done
if [ -z "$PY" ]; then
  say "Chưa có môi trường Python phù hợp, đang tạo .venv trong thư mục này."
  for p in "${PYTHON:-}" python3.12 python3.11 python3.13 python3.10 python3; do [ -n "$p" ] && command -v "$p" > /dev/null 2>&1 && "$p" -c 'import sys, venv, ensurepip; assert sys.version_info >= (3, 10)' 2> /dev/null && { BASE=$p; break; }; done
  [ -n "${BASE:-}" ] || { say "LỖI: cần Python 3.10 trở lên có venv. Đặt PYTHON=/đường/dẫn/python rồi chạy lại."; exit 1; }
  if "$BASE" -c "$TORCH" 2> /dev/null; then "$BASE" -m venv --system-site-packages .venv; else "$BASE" -m venv .venv && .venv/bin/python -m pip install -q torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128; fi
  .venv/bin/python -m pip install -q -r requirements.txt || { say "LỖI: không cài được thư viện (máy không ra mạng?)."; exit 1; }
  PY=.venv/bin/python
  "$PY" -c "$TORCH
$REST" || { say "LỖI: môi trường vừa tạo không dùng được card."; exit 1; }
fi
say "Python: $PY ($("$PY" -c 'import sys, torch, transformers; print(sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)'))"
"$PY" -u -m experiments.reach_dev.pool.lfcode.b200 ket_qua "$@"; code=$?
[ $code = 0 ] && say "=== Kết thúc" || say "=== DỪNG vì lỗi (mã $code). Chạy lại lệnh cũ để tiếp tục, hoặc gửi b200.log và ket_qua/workers.log."
exit $code
