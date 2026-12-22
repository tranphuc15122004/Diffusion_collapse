#!/usr/bin/env bash
# Fetch finished pilot outputs only. This never submits GPU work.
set -eu
cd "$(dirname "$0")/.."
modal_cli="${MODAL_CLI:-$HOME/bienkieu_env/bin/modal}"
base=results/modal_pcd101
version=v1
jobs="modal-account-1:partner modal-account-3:four modal-account-2:replay"
case "${1:-all}" in
    reference|nonstop|wait|paired)
        base=results/modal_pcd101_v2
        version=v2
        jobs="modal-account-1:reference modal-account-3:wait modal-account-2:nonstop"
        ;;
esac
mkdir -p "$base"
fetch_pcd_arm() {
    local profile=$1 arm=$2 dest="$base/$2" tmp remote="results/pcd_dev101_${version}/$2"
    if [ -f "$dest/complete.json" ]; then return; fi
    if [ -e "$dest" ]; then echo "Existing partial directory $dest" >&2; return 1; fi
    tmp=$(mktemp -d "$base/.$arm.XXXXXX")
    "$modal_cli" volume get --profile "$profile" diffusion-collapse-bf16 "$remote" "$tmp"
    if [ -f "$tmp/$arm/complete.json" ]; then tmp="$tmp/$arm"; fi
    test -s "$tmp/complete.json"
    test -s "$tmp/metadata.json"
    if [ "$arm" = replay ]; then
        test "$(find "$tmp" -name '101_*_replay.json.gz' | wc -l)" -eq 30
        test -s "$tmp/summary.csv"
    else
        test "$(find "$tmp" -name "101_*_$arm.json" | wc -l)" -eq 30
        test "$(find "$tmp" -name "101_*_$arm.npz" | wc -l)" -eq 30
    fi
    mv "$tmp" "$dest"
    echo "Downloaded $arm to $dest"
}
for pair in $jobs; do
    arm=${pair#*:}
    if [ "${1:-all}" = all ] || [ "$1" = paired ] || [ "$1" = "$arm" ]; then
        fetch_pcd_arm "${pair%:*}" "$arm"
    fi
done
