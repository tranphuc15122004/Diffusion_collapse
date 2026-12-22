#!/usr/bin/env bash
# Join the three detached downloads, then render the comparison on Modal CPU.
set -eu
cd "$(dirname "$0")/.."
dir=results/modal_pcd101_v2
modal_cli="${MODAL_CLI:-$HOME/bienkieu_env/bin/modal}"
dest="$dir/report.md"
if [ -s "$dest" ]; then exit 0; fi
for check in {1..150}; do
    ready=yes
    for arm in reference wait nonstop; do
        if [ ! -s "$dir/$arm/complete.json" ]; then
            ready=no
            if grep -q 'Stopping app - uncaught exception' "$dir/logs/$arm.log"; then
                echo "Failed job $arm. Inspect $dir/logs/$arm.log" >&2
                exit 1
            fi
        fi
    done
    if [ "$ready" = yes ]; then
        "$modal_cli" run --profile modal-account-1 --name pcd101-v2-audit --write-result "$dir/report.partial" scripts/audit_modal_pcd_wait.py::report
        grep -q '^## wait' "$dir/report.partial"
        grep -q '^## nonstop' "$dir/report.partial"
        mv "$dir/report.partial" "$dest"
        echo "Saved $dest"
        exit 0
    fi
    sleep 15
done
echo "No complete downloads. Check the three fetch logs." >&2
exit 1
