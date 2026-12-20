#!/usr/bin/env bash
# Colab exec is used because the runtime can stay healthy while the SSH tunnel fails.
set -euo pipefail
cd "$(dirname "$0")/.."
d=experiments/reach_dev
w=$d/colab_runs/leftruns
r=$d/lf_research
cli=$HOME/bienkieu_env/bin/colab
s=$(cat "$w/session")
n=$1
[[ "$n" =~ ^[0-9]+$ ]]
phase=targets_adaptive$n
choices=$(echo "$2"|jq -ce 'select(type=="object" and length>0 and all(to_entries[];(.key|test("^[A-Za-z0-9_-]+$")) and (.value|type=="array" and length==2 and all(.[]; type=="number"))))')
retry_ca(){
    for i in 1 2 3;do if "$cli" "$@" </dev/null;then return 0;fi;sleep 4;done
    return 1
}
cat >"$w/ca_launch$n.py" <<PY
import os,json,sys,subprocess,pathlib,csv
os.chdir('/content/pac18')
phase='$phase'
choices=json.loads('$choices')
if phase=='targets_adaptive11':
    for stage,idx in choices.values():
        with open('clock%d/stress.csv'%stage) as f:
            row=next(r for r in csv.DictReader(f) if int(r['i'])==idx)
        assert int(row['pass7'])==8 and min(float(row['raw'+k]) for k in 'ARE')>1.e-10
dst=pathlib.Path('lf19')/phase
dst.mkdir(exist_ok=True)
env=dict(os.environ,PYTHONPATH='/content/pac18/deps',HF_HUB_OFFLINE='1',USE_TF='0',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
subprocess.run([sys.executable,'-m','experiments.reach_dev.leftloop.adaptive_opt_screen','lock',phase,'$choices'],env=env,check=True)
pid=dst/'pid'
active=pid.exists() and pathlib.Path('/proc/'+pid.read_text().strip()).is_dir()
if not active:
    with open(dst/'job.log','a') as log:
        p=subprocess.Popen([sys.executable,'-u','-m','experiments.reach_dev.leftloop.adaptive_compact',phase],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    pid.write_text(str(p.pid))
print(pid.read_text())
PY
retry_ca exec -s "$s" -f "$w/ca_launch$n.py" --timeout 180
retry_ca download -s "$s" "/content/pac18/${phase}_lock.tgz" "$w/${phase}_lock.tgz"
tar -xzf "$w/${phase}_lock.tgz" -C "$w"
cp "$w/plans/$phase.json" "$r/ca${n}_locked.json"
cp "$w/lf19/${phase}_dev/selection.json" "$r/ca${n}_selection.json"
while true;do
    sleep 24
    if "$cli" download -s "$s" "/content/pac18/lf19/$phase/snapshot.tar.gz" "$w/$phase.tmp" >/dev/null 2>&1 && tar -tzf "$w/$phase.tmp" >/dev/null 2>&1;then
        tar -xzf "$w/$phase.tmp" -C "$w"
        mv "$w/$phase.tmp" "$w/$phase.tar.gz"
        date;cat "$w/lf19/$phase/progress.json";echo
        state=$(jq -r .state "$w/lf19/$phase/progress.json")
        if [[ $state == DONE ]];then break;fi
        if [[ $state == FAILED ]];then exit 4;fi
    elif "$cli" download -s "$s" "/content/pac18/lf19/$phase/job.log" "$w/$phase.log" >/dev/null 2>&1;then
        tail -c 435 "$w/$phase.log";echo
        if grep -q Traceback "$w/$phase.log";then exit 2;fi
    else
        st=$("$cli" sessions) || continue
        if [[ $st != *"[$s]"* ]];then echo LOST;exit 3;fi
    fi
done
bash scripts/adaptive_ca_audit.sh "$n"
