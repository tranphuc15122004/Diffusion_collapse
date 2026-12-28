#!/usr/bin/env bash
# Run from any directory. Requires Pandoc, XeLaTeX, Lato and DejaVu Sans Mono.
set -euo pipefail
cd "$(dirname "$0")/.."
name=16_M3_RAC_METHOD
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/{template,header,body}.tex "$tmp"/body.{aux,log,out,pdf} ; rmdir "$tmp"' EXIT
pandoc -D latex | sed 's/graphicx,grffile/graphicx/g' > "$tmp/template.tex"
sed -e 's/WORKING PAPER  \/  16.12.2026/M3 RAC  \/  METHOD 16/' \
    -e 's/Which Answers Remain Reachable?/Reachability-Aware Commitment  ·  Stage II-E/' \
    -e 's/arraystretch}{1.18}/arraystretch}{1.16}/' manuscript_header.tex > "$tmp/header.tex"
cat >> "$tmp/header.tex" <<'TEX'
\AtBeginDocument{\setlength{\parskip}{6pt plus 1pt}\raggedbottom}
\setlength{\tabcolsep}{4pt}
\setlength{\abovedisplayskip}{6pt}
\setlength{\belowdisplayskip}{6pt}
\hypersetup{pdftitle={M3 RAC(3,18) - Reachability-Aware Commitment}}
TEX
awk '/^# / && NR>1 {print "\\newpage\n"} {print}' "$name.md" |
  pandoc --template="$tmp/template.tex" -f markdown -t latex -V mainfont=Lato \
    -V monofont='DejaVu Sans Mono' -V geometry:margin=21mm -V papersize=a4 \
    -V fontsize=12pt -V colorlinks=true -H "$tmp/header.tex" -o "$tmp/body.tex"
for run in 1 2; do
    xelatex -halt-on-error -interaction=nonstopmode -output-directory="$tmp" "$tmp/body.tex" \
        > /dev/null || { tail -45 "$tmp/body.log"; exit 1; }
done
grep -E 'Overfull|Missing character|LaTeX Warning' "$tmp/body.log" || true
cp "$tmp/body.pdf" "$name.pdf"
