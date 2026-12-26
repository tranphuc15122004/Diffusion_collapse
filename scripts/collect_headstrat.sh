#!/usr/bin/env bash
# Collect into a separate snapshot, without changing Claude's cells.
set -eu
cd "$(dirname "$0")/.."
dir=results/headstrat_audit
cli=modal
mkdir -p "$dir"/{logs,delta,cells}
shard=$1
case "$shard" in
  808_dev_touched) profile=modal-account-3; count=150 ;;
  909_dev_touched) profile=modal-account-2; count=150 ;;
  808_val_unseen|909_val_unseen) profile=modal-account-1; count=100 ;;
  1212_dev_touched) profile=modal-account-3; count=150 ;;
  1212_val_unseen) profile=modal-account-1; count=100 ;;
  1313_dev_touched) profile=modal-account-2; count=150 ;;
  1313_val_unseen) profile=modal-account-3; count=100 ;;
  *) exit 2 ;;
esac
for attempt in {1..70}; do
  if ! "$cli" volume ls --profile "$profile" diffusion-collapse-bf16 "results/headstrat/$shard" --json > "$dir/logs/$shard.json.tmp"; then
    sleep 60
    continue
  fi
  mv "$dir/logs/$shard.json.tmp" "$dir/logs/$shard.json"
  n=$(jq '[.[]|select(.filename|endswith(".json"))]|length' "$dir/logs/$shard.json")
  echo "$(date +%T) $shard $n/$count"
  if [ "$n" -eq "$count" ] && jq -e 'any(.[];.filename|endswith("/complete"))' "$dir/logs/$shard.json" >/dev/null; then
    known=""
    while read -r name; do
      have="experiments/reach_dev/headstrat/cells/$name"
      if [ -s "$have" ] && jq -e '.groups|length==8' "$have" >/dev/null; then
        cp -n "$have" "$dir/cells/$name" || test -s "$dir/cells/$name"
        known="$known,$name"
      fi
    done < <(jq -r '.[].filename|select(endswith(".json"))|split("/")[-1]' "$dir/logs/$shard.json")
    if [ "$(echo "$known" | tr -cd , | wc -c)" -lt "$count" ]; then
      if [[ "$shard" == 1212_* || "$shard" == 1313_* ]]; then
        tmp=$(mktemp -d "$dir/delta/$shard.XXXXXX")
        "$cli" volume get --profile "$profile" diffusion-collapse-bf16 "results/headstrat/$shard" "$tmp"
        if [ -d "$tmp/$shard" ]; then tmp="$tmp/$shard"; fi
        test -f "$tmp/complete"
        test "$(find "$tmp" -name '*.json' | wc -l)" -eq "$count"
        for f in "$tmp"/"${shard%%_*}"_covqa_*.json; do
          target="$dir/cells/${f##*/}"
          if [ -e "$target" ]; then cmp "$target" "$f"; else cp "$f" "$target"; fi
        done
        echo "COMPLETE $shard"
        exit 0
      fi
      "$cli" run --profile "$profile" --name "fetch-$shard" --write-result "$dir/delta/$shard.tgz" \
        scripts/export_headstrat_delta.py::export --shard "$shard" --known "$known"
      tar -xzf "$dir/delta/$shard.tgz" -C "$dir/cells"
    fi
    echo "COMPLETE $shard"
    exit 0
  fi
  sleep 60
done
exit 1
