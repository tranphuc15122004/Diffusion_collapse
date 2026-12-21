#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/rcd_v2_colab
if [[ ${1:-} == --finish-qctrl ]]; then out="$out/finish"; fi
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8 || exit 2
session=rcdv2
if [[ ${RCD_V2_GPU:-A100} == L4 ]]; then session=rcdv2-l4; fi
export COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=65
if [[ ${1:-} == --finish-qctrl ]]; then
  test ! -e "$out/results.tgz" || exit 2
  cp "$out/../code.tgz" "$out/code.tgz"
  test "$(tar tzf "$out/../snapshot.tgz" | grep -c /run_meta.json)" = 84
else
python - "$out" <<'FILTER'
import json, sys
from pathlib import Path
from src.data_utils import load_frozen_dataset
dest = Path(sys.argv[1]) / 'data/frozen'
dest.mkdir(parents=True, exist_ok=True)
splits = json.loads(Path('configs/split_manifest.json').read_text())['splits']
for ds in ('coverageqa', 'infinity_chat100'):
    ids = set(splits[ds]['dev_touched'])
    rows = load_frozen_dataset(ds, pilot_only=False, allowed_ids=ids)
    assert len(rows) == 30 and {r['id'] for r in rows} == ids
    (dest / (ds+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
FILTER
tar czf "$out/code.tgz" scripts/*.py scripts/overnight_rcd_v2.sh src/*.py src/metrics/*.py configs/*.yaml configs/split_manifest.json data/short_answer_suite.jsonl docs/v3.4.3*/check_rcd_v2_audit.py -C "$out" data/frozen/coverageqa.jsonl data/frozen/infinity_chat100.jsonl
fi
if [[ ${1:-} != --monitor ]]; then
if [[ ${1:-} != --attached ]]; then
  for ((i=1; ; i++)); do
    case $((i%2)) in
      1) spec=(--gpu A100 --high-mem);;
      0) spec=(--gpu A100);;
    esac
    if [[ ${RCD_V2_GPU:-A100} == L4 ]]; then spec=(--gpu L4); fi
    echo "$(date -u) attempt $i ${spec[*]}"
    if colab new -s "$session" "${spec[@]}" </dev/null >"$out/assign.log" 2>&1; then break; fi
    cat "$out/assign.log"
    if grep -Eqi '429|rate limit' "$out/assign.log"; then sleep 300
    elif grep -Eqi '50[234]|temporarily unavailable|capacity' "$out/assign.log"; then sleep 10
    else exit 1; fi
  done
fi
fi
remote=/content/rcdv2/results/rcd_v2_overnight
cat > "$out/probe.py" <<'PY'
from pathlib import Path
root = Path('/content/rcdv2')
base = root/'results/rcd_v2_overnight'
for path in [root/'setup.log', base/'status.log']:
    if path.exists(): print(path.read_text()[-500:])
if (root/'setup.exit').exists() and (root/'setup.exit').read_text().strip() != '0':
    print('SETUP_FAILED')
elif (base/'state.json').exists() and __import__('json').loads((base/'state.json').read_text())['phase'].startswith('ABORTED'):
    import subprocess
    subprocess.run(['bash','scripts/overnight_rcd_v2.sh','package'], cwd=root, check=True)
    print('RUN_FINISHED')
elif (base/'status.log').exists() and 'DEV_ONLY_STOP' in (base/'status.log').read_text():
    print('RUN_FINISHED')
elif (base/'dev/rollout').exists():
    import tarfile
    done = sorted(p.parent for p in (base/'dev/rollout').glob('*/run_meta.json'))
    print('ROLLOUT_META',len(done))
    snap = root/'snapshot.tgz'
    if done and (not snap.exists() or max((p/'run_meta.json').stat().st_mtime for p in done) > snap.stat().st_mtime):
        tmp = snap.with_suffix('.tmp')
        with tarfile.open(tmp,'w:gz',compresslevel=1) as archive:
            for folder in done + [base/'dev/f0_replay']:
                for item in folder.glob('*.json*'):
                    if item.is_file():
                        archive.add(item,arcname=str(item.relative_to(base)))
        tmp.replace(snap)
    if snap.exists(): print('SNAPSHOT',snap.stat().st_mtime_ns)
PY
if [[ ${1:-} != --monitor ]]; then
if [[ ${1:-} == --finish-qctrl ]]; then
  colab upload -s "$session" "$out/../snapshot.tgz" /content/resume84.tgz
fi
colab upload -s "$session" "$out/code.tgz" /content/rcdv2.tgz
if [[ ${RCD_V2_GPU:-A100} == L4 ]]; then
  colab upload -s "$session" scripts/analyze_rcd_v2.py /content/analyze_rcd_v2_l4.py
fi
colab exec -s "$session" -f scripts/bootstrap_rcd_v2_colab.py --timeout 120
fi
while sleep 45; do
  timeout -k 5 115 colab exec -s "$session" -f "$out/probe.py" --timeout 90 >"$out/probe.log" || continue
  cat "$out/probe.log"
  stamp=$(awk '/^SNAPSHOT [0-9]+$/ {print $2}' "$out/probe.log")
  if [[ -n "$stamp" && "$stamp" != "${saved_stamp:-}" ]]; then
    if timeout -k 5 180 colab download -s "$session" /content/rcdv2/snapshot.tgz "$out/snapshot.$stamp.part" &&
       tar tzf "$out/snapshot.$stamp.part" >/dev/null; then
      mv "$out/snapshot.$stamp.part" "$out/snapshot.tgz"
      saved_stamp=$stamp
    fi
  fi
  if grep -q SETUP_FAILED "$out/probe.log"; then
    colab download -s "$session" /content/rcdv2/setup.log "$out/setup.log"
    colab stop -s "$session"
    exit 1
  fi
  if grep -q RUN_FINISHED "$out/probe.log"; then
    colab download -s "$session" "$remote/rcd_v2_dev_results_bundle.tar.gz" "$out/results.tgz" || continue
    tar tzf "$out/results.tgz" >/dev/null || continue
    colab stop -s "$session"
    break
  fi
done
