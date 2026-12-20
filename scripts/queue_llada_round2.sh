#!/usr/bin/env bash
# Upload the next experiment and an independent audit to an already staged runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
s="${1:?session required}"
cli="$HOME/bienkieu_env/bin/colab"
experiment=experiments/reach_dev
for f in round2_policy.py round2.py paired_audit.py detail_colab.py; do
    "$cli" upload -s "$s" "$experiment/$f" "/content/pac18/$experiment/$f"
done
"$cli" exec -s "$s" -f "$experiment/start_round2_colab.py" --timeout 90
