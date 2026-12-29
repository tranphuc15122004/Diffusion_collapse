# Inserted after cd in the original B200 launcher.
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/deps"
module=experiments.reach_dev.pool.next.b200
out=@OUT@
phase=@PHASE@
cli() { "${PYTHON:-python3}" -m "$module.checkpoint" "$out" "$@"; }
case "$1" in
  check|stop|status|pack|import)
    export BRANCH_MODE="$(cat .mode 2>/dev/null || echo full)"
    case "$1" in
      status|pack|import) cli "$@"; exit $? ;;
      check) export BRANCH_MODE=full ;;
    esac ;;
  fast|full|smoke|"")
    export BRANCH_MODE="${1:-full}"
    [ "$#" = 0 ] || shift
    if [ "$phase" = gop ]; then
      for f in ../b200_gop2/ket_qua_gop2/cells.jsonl ../ket_qua_gop2.tar.gz; do
        if [ -s "$f" ]; then echo "Có kết quả gop2. Dừng để tránh dùng lại A/B. Hãy chấm gop2 theo amendment 6."; exit 3; fi
      done
      if [ ! -s "$out/cells.jsonl" ]; then
        for f in ../b200_gop3/ket_qua_gop3/cells.jsonl ../ket_qua_gop3.tar.gz; do
          if [ -s "$f" ]; then echo "Có gop3 cũ. Dừng bản cũ rồi nhập bằng bash run_all.sh import $f"; exit 3; fi
        done
      fi
    fi
    if [ "$phase" = test ] && [ -z "$MODELS_DIR" ] && [ -d ../b200_branch/models ]; then export MODELS_DIR="$PWD/../b200_branch/models"; fi
    if [ -z "$MODELS_DIR" ] && [ -d ../b200_gop3/models ]; then export MODELS_DIR="$PWD/../b200_gop3/models"; fi
    ;;
  inside) : ;;
  *) echo "bash run_all.sh smoke|fast|full|check|stop|status|pack|import"; exit 2 ;;
esac
