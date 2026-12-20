#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w="$d/colab_runs/leftruns"
cli="$HOME/bienkieu_env/bin/colab"
s=$(cat "$w/session")
last=$1
[[ "$last" =~ ^[0-9]+$ ]]
phase=targets_adaptive$last
opt_retry(){
    for i in 1 2 3;do
        if "$cli" "$@" </dev/null;then return 0;fi
        sleep 5
    done
    return 1
}
COPYFILE_DISABLE=1 tar --no-xattrs -czf "$w/clock_analysis.tgz" "$d/leftloop/adaptive_report.py" "$d/leftloop/adaptive_opt_effect.py" "$d/leftloop/adaptive_effect.py"
opt_retry upload -s "$s" "$w/clock_analysis.tgz" /content/clock_analysis.tgz
if [[ ${2:-} == proxy ]];then
    opt_retry ssh -s "$s" -- bash -c "set -e; cd /content/pac18; tar -xzf /content/clock_analysis.tgz; OPENBLAS_NUM_THREADS=1 python3 -m experiments.reach_dev.leftloop.adaptive_opt_effect $phase"
    bundles=("${phase}_proxy")
else
    opt_retry ssh -s "$s" -- bash -c "set -e; cd /content/pac18; tar -xzf /content/clock_analysis.tgz; export OPENBLAS_NUM_THREADS=1; python3 -m experiments.reach_dev.leftloop.adaptive_effect $phase; python3 -m experiments.reach_dev.leftloop.adaptive_report $last"
    bundles=("${phase}_effects" "clock_report$last")
fi
for tag in "${bundles[@]}";do
    opt_retry download -s "$s" /content/pac18/"$tag".tgz "$w/$tag.tgz"
    tar -xzf "$w/$tag.tgz" -C "$w/analysis"
done
