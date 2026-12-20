#!/usr/bin/env bash
# Colab only. The host submits allocations, transfers files and observes the job.
set -eo pipefail
cd "$(dirname "$0")/.."
COLAB="$HOME/bienkieu_env/bin/colab"
SESSION="${COLAB_SESSION:-pac18}"
MAX="${MAX_ATTEMPTS:-180}"
FIRST="${FIRST_ATTEMPT:-1}"
INTERVAL=10
PACKAGE="${PAC_PACKAGE:-/tmp/pac18.tar.gz}"
WORK="${PAC_OUTPUT:-$PWD/experiments/reach_dev/colab_runs/$(date +%Y%m%d_%H%M%S)}"
export COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=90
[[ "$MAX" =~ ^[1-9][0-9]{0,2}$ && "$MAX" -le 200 && "$SESSION" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ "$FIRST" =~ ^[1-9][0-9]{0,2}$ && "$FIRST" -le "$MAX" ]] || exit 2
[[ -x "$COLAB" ]] || { echo "Missing $COLAB"; exit 2; }
if [[ ! -s "$PACKAGE" ]]; then
    echo "Prepare the DEV-only upload archive with ~/bienkieu_env/bin/python -m experiments.reach_dev.package"
    exit 2
fi
mkdir -p "$WORK"
echo "Log $WORK/launcher.log"
exec > >(tee -a "$WORK/launcher.log") 2>&1
LOCK="${TMPDIR:-/tmp}/pac-colab-$SESSION.lock"
mkdir "$LOCK" || { echo "Another launcher owns $LOCK"; exit 2; }
echo "$$" > "$LOCK/pid"
owned=0
requests="$WORK/requests-$$"
mkdir -p "$requests"
cleanup() {
    touch "$requests/halt"
    for pid in ${pids[*]}; do wait "$pid" || true; done
    if [[ -s "$requests/winner" ]]; then
        read -r SESSION gpu < "$requests/winner"
        owned=1
    fi
    if [[ $owned == 1 ]]; then
        echo "Keeping Colab session $SESSION running as requested."
        "$COLAB" usage </dev/null || true
    fi
    rm "$LOCK/pid"
    rmdir "$LOCK"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
retry_cli() {
    for retry in 1 2 3 4 5; do
        if "$COLAB" "$@" </dev/null; then return 0; fi
        sleep 6
    done
    return 1
}
stamp() { date '+%F %T %Z'; }
status=$(retry_cli sessions)
if [[ "$status" == *"[$SESSION"* || "$status" == *"[?]"* ]]; then
    echo "Existing session or untracked assignment found. No extra GPU requested."
    exit 3
fi
submit_request() {
    local n="$1" gpu shape name="$SESSION-$1-$$" log="$requests/$1.log"
    case $((n%4)) in
        1) gpu=G4;   shape='' ;;
        2) gpu=A100; shape='' ;;
        3) gpu=G4;   shape='' ;;
        0) gpu=A100; shape=--high-mem ;;
    esac
    if [[ "${PAC_A100_ONLY:-0}" == 1 ]]; then gpu=A100; fi
    echo "$(stamp) attempt $n/$MAX $gpu $shape"
    if "$COLAB" new -s "$name" --gpu "$gpu" $shape </dev/null >"$log" 2>&1; then
        touch "$requests/halt"
        if mkdir "$requests/claimed" 2>/dev/null; then
            echo "$name $gpu" > "$requests/winner"
            echo "$(stamp) acquired $name $gpu"
        else
            echo "$(stamp) Additional assignment $name remains active."
            echo "$name $gpu" >> "$requests/additional"
        fi
    else
        echo "$(stamp) #$n $(tail -1 "$log" | cut -c1-85)"
        if grep -Eiq '401|403|412|429|quota exceeded|too many|rate limit|not authenticated|login required|read timeout|timed out' "$log"; then
            touch "$requests/halt"
        fi
    fi
}
pids=()
pending=()
for ((n=FIRST;n<=MAX;n++)); do
    # A late reply must not block a slot freed by a faster request.
    while (( ${#pending[@]} >= 4 )); do
        [[ ! -e "$requests/halt" ]] || break
        running=()
        for pid in "${pending[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then running+=("$pid"); fi
        done
        pending=("${running[@]}")
        if (( ${#pending[@]} >= 4 )); then sleep 1; fi
    done
    [[ ! -e "$requests/halt" ]] || break
    submit_request "$n" &
    pids[n]=$!
    pending+=("${pids[n]}")
    for ((second=0;second<INTERVAL;second++)); do
        [[ ! -e "$requests/halt" ]] || break
        sleep 1
    done
done
for pid in "${pids[@]}"; do wait "$pid" || true; done
pids=()
if [[ -s "$requests/winner" ]]; then
    read -r SESSION gpu < "$requests/winner"
    owned=1
elif [[ -e "$requests/halt" ]]; then
    echo 'Allocation paused. Check the individual request logs.'
    exit 4
fi
if [[ $owned != 1 ]]; then echo "$(stamp) Exhausted $MAX attempts"; exit 5; fi
if [[ "${PAC_PROVISION_ONLY:-0}" == 1 ]]; then
    echo "$(stamp) Session ready: $SESSION $gpu"
    exit 0
fi
echo "$(stamp) Acquired $gpu. Starting LLaDA."
retry_cli upload -s "$SESSION" "$PACKAGE" /content/pac18.tar.gz
retry_cli upload -s "$SESSION" experiments/reach_dev/compare.py /content/compare.py
retry_cli exec -s "$SESSION" -f experiments/reach_dev/colab_job.py --timeout 160
cat > "$WORK/status.py" <<'PY'
from pathlib import Path
import tarfile
base = Path('/content/pac18')
count = len(list((base/'cells').glob('*.json')))
state = 'DONE' if (base/'complete').exists() else 'FAILED' if (base/'failed').exists() else 'RUNNING'
print('PAC_STATUS', state, count)
print((base/'run.log').read_text(errors='replace')[-600:])
with tarfile.open('/content/pac18_results.tar.gz','w:gz') as out:
    for name in ['cells','run.log','rollout.json','fork.jsonl','fork_summary.json','complete','failed']:
        if (base/name).exists():
            out.add(base/name,arcname=name)
PY
for ((poll=1;poll<=480;poll++)); do
    sleep 30
    if ! retry_cli exec -s "$SESSION" -f "$WORK/status.py" --timeout 90 >"$WORK/status.log" 2>&1; then
        cat "$WORK/status.log"
        continue
    fi
    stamp
    tail -8 "$WORK/status.log"
    end=0
    if grep -Eq 'PAC_STATUS (DONE|FAILED)' "$WORK/status.log"; then end=1; fi
    if (( end || poll%10==0 || poll==480 )); then
        if retry_cli download -s "$SESSION" /content/pac18_results.tar.gz "$WORK/snapshot-$poll.tar.gz"; then
            mkdir -p "$WORK/results"
            tar -xzf "$WORK/snapshot-$poll.tar.gz" -C "$WORK/results"
            if [[ -e "$WORK/results/complete" ]]; then echo "Done $WORK/results"; exit 0; fi
            if grep -q 'PAC_STATUS FAILED' "$WORK/status.log"; then
                tail -32 "$WORK/results/run.log"
                echo "Remote error. Keeping $SESSION available for repair."
                exit 6
            fi
        fi
    fi
done
echo 'Reached monitoring timeout.'
exit 7
