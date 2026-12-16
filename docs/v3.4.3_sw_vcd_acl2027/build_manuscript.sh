#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
p=MANUSCRIPT_V3.4.3_DRAFT
template=$(mktemp --suffix=.latex)
trap 'unlink "$template"' EXIT
pandoc -D latex | sed "s/graphicx,grffile/graphicx/g" > "$template"
awk '
  /^## [24567][.] / || /^### 4[.][23][.] / {print "\\newpage\n"}
  {print}
' "$p.md" |
  pandoc --template="$template" --from markdown --pdf-engine=xelatex -V mainfont=Lato -V monofont='DejaVu Sans Mono' \
    -V geometry:margin=21mm -V papersize=a4 -V fontsize=11pt -V colorlinks=true \
    -H manuscript_header.tex -o "$p.pdf"
