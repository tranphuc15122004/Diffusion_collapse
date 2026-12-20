#!/usr/bin/env bash
# All generation and scoring stay on the active Colab. Local shell stages files only.
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=${LF_OPT_SESSION:-$(cat "$w/session")}
retry_clock(){
    for i in 1 2 3;do
        if "$cli" "$@" </dev/null;then return 0;fi
        sleep 4
    done
    return 1
}
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/optcode.tgz" "$d"/leftloop/adaptive_opt*.py
retry_clock upload -s "$s" "$w/optcode.tgz" /content/optcode.tgz
if [[ $1 == lock ]];then
    phase=$2
    [[ "$phase" =~ ^targets_adaptive[0-9]+$ ]]
    choices=$(echo "$3"|jq -ce 'select(type=="object" and length>0 and all(to_entries[];(.key|test("^[A-Za-z0-9_-]+$")) and (.value|type=="array" and length==2 and all(.[]; type=="number"))))')
    retry_clock ssh -s "$s" -- bash -c "set -e; cd /content/pac18; tar -xzf /content/optcode.tgz; OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_opt_screen lock $phase '$choices'"
    retry_clock download -s "$s" "/content/pac18/${phase}_lock.tgz" "$w/${phase}_lock.tgz"
    tar -xzf "$w/${phase}_lock.tgz" -C "$w"
    exit
fi
for t in "$@";do [[ "$t" =~ ^[0-9]+$ ]];done
retry_clock ssh -s "$s" -- bash -c "set -e; cd /content/pac18; tar -xzf /content/optcode.tgz; stages=\"$*\";"'for stage in $stages; do
    if test -s "clock$stage.pid" && kill -0 "$(cat "clock$stage.pid")" 2>/dev/null; then continue;fi
    nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -u -m experiments.reach_dev.leftloop.adaptive_opt_screen "$stage" > "clock$stage.log" 2>&1 </dev/null &
    echo $! > "clock$stage.pid"
done; sleep 1'
for t in "$@";do
    while true;do
        sleep 5
        if "$cli" download -s "$s" "/content/pac18/clock$t.tgz" "$w/clock$t.tmp" >/dev/null 2>&1 && tar -tzf "$w/clock$t.tmp" >/dev/null 2>&1;then
            mv "$w/clock$t.tmp" "$w/clock$t.tgz"
            tar -xzf "$w/clock$t.tgz" -C "$w/analysis"
            cat "$w/analysis/clock$t/counts.json";echo
            break
        fi
        if "$cli" download -s "$s" "/content/pac18/clock$t.log" "$w/clock$t.log" >/dev/null 2>&1 && grep -q Traceback "$w/clock$t.log";then tail -12 "$w/clock$t.log";exit 2;fi
    done
done
