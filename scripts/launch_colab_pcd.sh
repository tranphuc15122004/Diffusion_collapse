#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/pcd_colab
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8 || exit 2

session=pcd-a100
if [[ ${PCD_GPU:-A100} == L4 ]]; then session=pcd-l4; fi
export COLAB_CLI_ASSIGN_RETRIES=0 COLAB_CLI_REQUEST_TIMEOUT=65

python3 - "$out" <<'FILTER'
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
    (dest / (ds + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
FILTER

tar czf "$out/code.tgz" \
    --exclude='*/.git' \
    scripts/*.py scripts/overnight_pcd.sh \
    src/*.py src/metrics/*.py src/official_baselines/*.py \
    third_party \
    tests/test_pcd_*.py \
    configs/*.yaml configs/split_manifest.json \
    data/short_answer_suite.jsonl \
    docs/v3.4.3*/check_pcd_audit.py \
    -C "$out" data/frozen/coverageqa.jsonl data/frozen/infinity_chat100.jsonl

for ((i=1; ; i++)); do
    if [[ ${PCD_GPU:-A100} == L4 ]]; then
        spec=(--gpu L4)
    elif (( i % 2 == 1 )); then
        spec=(--gpu A100 --high-mem)
    else
        spec=(--gpu A100)
    fi
    echo "$(date -u) attempt $i ${spec[*]}"
    if colab new -s "$session" "${spec[@]}" </dev/null >"$out/assign.log" 2>&1; then break; fi
    cat "$out/assign.log"
    if grep -Eqi '429|rate limit' "$out/assign.log"; then sleep 300
    elif grep -Eqi '50[234]|temporarily unavailable|capacity' "$out/assign.log"; then sleep 10
    else exit 1; fi
done

colab upload -s "$session" "$out/code.tgz" /content/pcd.tgz
colab exec -s "$session" -f scripts/bootstrap_pcd_colab.py --timeout 120
echo "[PCD_COLAB] Uploaded and bootstrapped on session $session."
