#!/usr/bin/env bash
# Local, idempotent postprocessing. No Colab credentials or GPU requests.
set -euo pipefail
cd "$(dirname "$0")/.."
base=results/rcd_v2_colab
out="$base/finish"
exec 7>"$out/report.lock"
flock -n 7 || exit 0
render_report() {
    local dev=$1
    python scripts/report_rcd_v2_dev_vi.py "$dev"
    pandoc "$dev/RCD_V2_BAO_CAO.md" --standalone --metadata title="RCD v2 · Phase II DEV" -o "$dev/RCD_V2_BAO_CAO.html"
}
if [[ -s "$out/results.tgz" ]] && tar tzf "$out/results.tgz" >/dev/null 2>&1; then
    python - "$out" <<'PY'
import json,sys,tarfile
from pathlib import Path
out=Path(sys.argv[1])
with tarfile.open(out/'results.tgz') as archive:
    archive.extractall(out,filter='data')
dev=out/'dev'
data=json.loads((dev/'rcd_v2_dev_summary.json').read_text())
if data['completeness']['main_valid']!=88 or any(reason != 'mixed_hardware_qctrl_s202_l4_batch2' for reason in data['diagnostic_reasons']) or not data['completeness']['f0_complete']:
    raise ValueError("Inspect dev/rcd_v2_dev_summary.json before declaring completion")
with tarfile.open(out.parent/'snapshot.tgz') as old:
    for p in old.getnames():
        if p.endswith('/predictions.jsonl') and old.extractfile(p).read()!=(out/p).read_bytes():
            raise ValueError('Original predictions changed: '+p)
PY
    render_report "$out/dev"
    date -u > "$out/MAIN_88_VERIFIED"
    systemctl --user stop rcdv2-report.timer || true
elif [[ -s "$base/analysis84/dev/rcd_v2_dev_summary.json" && ! -e "$base/analysis84/dev/RCD_V2_BAO_CAO.html" ]] &&
     grep -q 'main=84/88' "$base/analysis84/mirror.log"; then
    render_report "$base/analysis84/dev"
fi
