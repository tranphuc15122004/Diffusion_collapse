# MPS: the workers run side by side on the card instead of taking turns. Only on a machine that shows one card and where nobody else runs MPS; if it does not start, everything runs as before. Off: MPS=0
mps_off() {
  echo quit | timeout 30 nvidia-cuda-mps-control > /dev/null 2>&1
  rm -rf "${MPS_DIR:?}"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
}
if [ "${MPS:-1}" = 0 ]; then say "Không dùng MPS."
elif [ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ] && command -v nvidia-cuda-mps-control > /dev/null 2>&1 && [ "$(nvidia-smi -L 2> /dev/null | grep -c '^GPU ')" = 1 ] && ! pgrep -f nvidia-cuda-mps-control > /dev/null 2>&1; then
  MPS_DIR=$(mktemp -d /tmp/ofmps.XXXXXX)
  export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR CUDA_MPS_LOG_DIRECTORY=$MPS_DIR
  if timeout 60 nvidia-cuda-mps-control -d > /dev/null 2>&1 && timeout 120 "$PY" -c "$TORCH" > /dev/null 2>&1; then
    trap 'mps_off; rm -f $PID' EXIT
    say "Đã bật MPS, các tiến trình chạy chồng lên nhau trên card."
  else
    mps_off; say "Không bật được MPS, chạy như thường."
  fi
else say "Máy này không dùng được MPS, chạy như thường."; fi
