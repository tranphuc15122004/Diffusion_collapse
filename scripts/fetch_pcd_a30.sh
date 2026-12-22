#!/usr/bin/env bash
# Download completed arms without touching server jobs. Run the CPU audit on Modal.
set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:?SSH host required}
root=${2:?Remote project path required}
profile=${3:?Modal profile for CPU scoring required}
[[ "$root" =~ ^/[A-Za-z0-9_./-]+$ ]] || exit 2
dest=results/a30_pcd
mkdir -p "$dest/101" "$dest/audits"
for arm in boost nonstop; do
  if [ -s "$dest/101/$arm/complete.json" ]; then continue; fi
  remote="$root/results/a30_pcd/101/$arm"
  ssh -o BatchMode=yes "$host" "test -s $remote/complete.json"
  mkdir -p "$dest/101/.$arm"
  rsync -rt "$host:$remote/" "$dest/101/.$arm/"
  for index in {0..29}; do
    i=$(printf '%02d' "$index")
    test -s "$dest/101/.$arm/101_${i}_$arm.json"
    test -s "$dest/101/.$arm/101_${i}_$arm.npz"
  done
  jq -e '.cells==30' "$dest/101/.$arm/complete.json"
  jq -e --arg arm "$arm" '.device=="NVIDIA A30" and .seed==101 and .arm==$arm' "$dest/101/.$arm/metadata.json"
  mv "$dest/101/.$arm" "$dest/101/$arm"
done
out="$dest/audits/101_boost.json"
"$HOME/bienkieu_env/bin/modal" run --profile "$profile" --write-result "$out.partial" \
  scripts/audit_pcd_completion.py::audit --arm boost --a30
jq -e '.device=="NVIDIA A30" and .arm=="boost" and .n_questions==30 and
       .nonstop_backend_differences!=null' "$out.partial"
mv "$out.partial" "$out"
jq '{gates,nonstop_backend_differences,absolute}' "$out"
