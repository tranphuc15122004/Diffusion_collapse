#!/usr/bin/env bash
# Stage independent frozen policy manifests for one compact BF16 pass.
set -euo pipefail
cd "$(dirname "$0")/.."
w=experiments/reach_dev/colab_runs/leftruns
a=targets_adaptive8
b=targets_adaptive9
dst="$w/batches/$a"
mkdir -p "$w/batches"
test ! -e "$dst"
tmp=$(mktemp -d "$w/batches/stage.XXXXXX")
d="$tmp/lf19/${a}_dev"
mkdir -p "$d/cells" "$tmp/plans"
for n in 8 9;do
    cmp "experiments/reach_dev/lf_research/edc${n}_locked.json" "$w/plans/targets_adaptive$n.json"
    cp "$w/lf19/targets_adaptive${n}_dev/cells/"*.json "$d/cells/"
done
jq -se '.[0] as $a | .[1] as $b | select(($a|del(.phase,.arms))==($b|del(.phase,.arms))) |
    $a | .arms+= $b.arms | select((.arms|length)==13 and all(.arms[];.edc==true)) |
    .sources=[$a.phase,$b.phase]' "$w/plans/$a.json" "$w/plans/$b.json" > "$tmp/plans/$a.json"
jq -se --slurpfile merged "$tmp/plans/$a.json" '.[0] as $a | .[1] as $b | $a | .plan.arms+=$b.plan.arms |
    .segments=[[$b.plan.phase,"404",$b.ver]] | select(.plan.arms==$merged[0].arms)' \
    "$w/lf19/${a}_dev/config.json" "$w/lf19/${b}_dev/config.json" > "$d/config.json"
jq -se '.[0]+.[1]|select(length==13)' "$w/lf19/${a}_dev/selection.json" "$w/lf19/${b}_dev/selection.json" > "$d/selection.json"
test "$(find "$d/cells" -name '*.json'|wc -l)" -eq 390
mv "$tmp" "$dst"
