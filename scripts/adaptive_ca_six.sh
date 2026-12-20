#!/usr/bin/env bash
# Extend only the exact locked winners after both three-seed audits.
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
r=$d/lf_research
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
phase=targets_adaptive_ca6all
retry_six(){
    for i in 1 2 3;do if "$cli" "$@" </dev/null;then return 0;fi;sleep 5;done
    return 1
}
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/ca_six_code.tgz" "$d/leftloop/"{adaptive_gpu,adaptive_ca_extend,adaptive_ca_six}.py
retry_six upload -s "$s" "$w/ca_six_code.tgz" /content/ca_six_code.tgz
while [[ $(jq -r .state "$w/lf19/targets_adaptive11/progress.json") != DONE ]];do
    if [[ $(jq -r .state "$w/lf19/targets_adaptive11/progress.json") == FAILED ]];then exit 1;fi
    sleep 10
done
for i in {1..45};do
    if "$cli" ls -s "$s" /content/pac18/lf19/targets_adaptive11/analysis >"$w/ca_analysis11.list" 2>/dev/null && grep -q 'audit.json' "$w/ca_analysis11.list";then break;fi
    sleep 6
done
retry_six ssh -s "$s" -- bash -c 'set -e;cd /content/pac18;tar -xzf /content/ca_six_code.tgz
OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_ca_extend; sleep 3'
retry_six download -s "$s" "/content/pac18/$phase.json" "$r/ca_six_locked.json"
while true;do
    sleep 20
    if "$cli" download -s "$s" "/content/pac18/lf19/$phase/snapshot.tar.gz" "$w/$phase.tmp" >/dev/null 2>&1 && tar -tzf "$w/$phase.tmp" >/dev/null 2>&1;then
        tar -xzf "$w/$phase.tmp" -C "$w"
        mv "$w/$phase.tmp" "$w/$phase.tar.gz"
        date;cat "$w/lf19/$phase/progress.json";echo
        state=$(jq -r .state "$w/lf19/$phase/progress.json")
        if [[ $state == DONE ]];then break;fi
        if [[ $state == FAILED ]];then exit 4;fi
    elif "$cli" download -s "$s" "/content/pac18/lf19/$phase/job.log" "$w/$phase.log" >/dev/null 2>&1;then
        tail -c 400 "$w/$phase.log"
        if grep -q Traceback "$w/$phase.log";then exit 2;fi
    else
        st=$("$cli" sessions) || continue
        if [[ $st != *"[$s]"* ]];then echo LOST;exit 3;fi
    fi
done
bash scripts/adaptive_ca_six_audit.sh
