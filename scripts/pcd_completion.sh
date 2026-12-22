#!/usr/bin/env bash
# Manual stages only. With no arguments this prints the plan and exits.
set -euo pipefail
cd "$(dirname "$0")/.."
modal_cli="$HOME/bienkieu_env/bin/modal"
base=results/modal_pcd_v3
case "${1:-plan}" in
  plan)
    echo "Round 1: safe / collision / joint. Round 2: bound / boost / frontier."
    echo "Only explicit run contacts the GPU launcher. Commands: run|fetch|audit ARM [101|202|404]"
    echo "For audit use 101 for pilot, or pooled for all three seeds."
    exit 0 ;;
  run|fetch|audit) ;;
  *) echo "Unknown stage" >&2; exit 2 ;;
esac
stage=$1
arm=${2:?select one arm}
seed=${3:-101}
case "$arm" in
  safe|bound|boost) profile=modal-account-1 ;;
  collision) profile=modal-account-3 ;;
  joint|frontier) profile=modal-account-2 ;;
  *) echo "Unknown arm" >&2; exit 2 ;;
esac
case "$stage:$seed" in
  run:101|run:202|run:404|fetch:101|fetch:202|fetch:404|audit:101|audit:pooled) ;;
  *) echo "Unsupported seed or audit scope" >&2; exit 2 ;;
esac
# Keep follow-up seeds off the workspace closest to its monthly allowance.
case "$seed" in
  202) profile=modal-account-2 ;;
  404) profile=modal-account-1 ;;
esac
dest="$base/$seed/$arm"
mkdir -p "$base/logs" "$base/audits"
case "$stage" in
  run)
    # Fail closed. Metered total includes free storage/egress. Never subtract
    # compute credits here: those are the allowance we must protect.
    invoice="$base/logs/before_${seed}_${arm}_$profile.json"
    "$modal_cli" billing summary --profile "$profile" --json > "$invoice"
    jq -e '(.metered_cost|tonumber) +
           ((.adjustments.free_storage // "0")|tonumber) +
           ((.adjustments.network_egress_allowance // "0")|tonumber) < 29
           and (.billed_cost|tonumber)==0' "$invoice" >/dev/null || {
        echo "Insufficient verified credit margin on $profile. GPU not submitted." >&2
        exit 1
    }
    pilot=""
    if [ "$seed" != 101 ]; then
      pilot=$(jq -ce --arg arm "$arm" 'select(.arm==$arm and .seeds==[101] and .n_questions==30 and
        .promote==true and .gates.a3 and .gates.egi and .gates.tlc10) |
        {arm,seeds,n_questions,revision,promote,gates}' "$base/audits/101_$arm.json") || {
        echo "No successful 101 audit for $arm" >&2; exit 1; }
    fi
    "$modal_cli" run --profile "$profile" --detach --name "pcd-v3-$seed-$arm" \
      scripts/modal_pcd_dev.py::launch --arm "$arm" --seed "$seed" --pilot "$pilot" \
      2>&1 | tee -a "$base/logs/${seed}_$arm.log" ;;
  fetch)
    if [ -s "$dest/complete.json" ]; then echo "Already downloaded"; exit 0; fi
    if [ -e "$dest" ]; then echo "Inspect partial destination $dest" >&2; exit 1; fi
    mkdir -p "$base/$seed"
    tmp=$(mktemp -d "$base/$seed/.$arm.XXXXXX")
    "$modal_cli" volume get --profile "$profile" diffusion-collapse-bf16 \
        "results/pcd_dev${seed}_v3/$arm" "$tmp"
    if [ -d "$tmp/$arm" ]; then tmp="$tmp/$arm"; fi
    jq -e '.cells == 30' "$tmp/complete.json" >/dev/null
    jq -e --arg a "$arm" --argjson s "$seed" '.arm==$a and .seed==$s' "$tmp/metadata.json" >/dev/null
    for index in {0..29}; do
      j=$(printf '%02d' "$index")
      test -s "$tmp/${seed}_${j}_$arm.json"
      test -s "$tmp/${seed}_${j}_$arm.npz"
    done
    mv "$tmp" "$dest" ;;
  audit)
    args=(--arm "$arm")
    test -s "$base/101/$arm/complete.json"
    if [ "$seed" = pooled ]; then
      test -s "$base/202/$arm/complete.json"
      test -s "$base/404/$arm/complete.json"
      args+=(--pooled)
    fi
    out="$base/audits/${seed}_$arm.json"
    "$modal_cli" run --profile "$profile" --write-result "$out.partial" \
      scripts/audit_pcd_completion.py::audit "${args[@]}"
    jq -e --arg a "$arm" '.arm==$a and .n_questions==30 and .gates!=null' "$out.partial" >/dev/null
    mv "$out.partial" "$out"
    jq '{arm,seeds,absolute,gates,promote}' "$out" ;;
esac
