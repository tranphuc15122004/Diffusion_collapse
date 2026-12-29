# Inserted after cd in the original B200 launcher.
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/deps"
module=experiments.reach_dev.pool.next.rift
out=@OUT@
phase=@PHASE@
cli() { "${PYTHON:-python3}" -m "$module.checkpoint" "$out" "$@"; }
case "$1" in
  check|stop|status|pack)
    export BRANCH_MODE="$(cat .mode 2>/dev/null || echo full)"
    case "$1" in
      status|pack) cli "$@"; exit $? ;;
      check) export BRANCH_MODE=full ;;
    esac ;;
  fast|full|smoke|"")
    export BRANCH_MODE="${1:-full}"
    [ "$#" = 0 ] || shift
    if [ -z "$MODELS_DIR" ]; then
      for d in ../b200_branch_test/models ../b200_gop3/models ../b200_branch/models; do
        if [ -d "$d" ]; then export MODELS_DIR="$PWD/$d"; break; fi
      done
    fi
    ;;
  inside) : ;;
  *) echo "bash run_all.sh smoke|fast|full|check|stop|status|pack"; exit 2 ;;
esac
