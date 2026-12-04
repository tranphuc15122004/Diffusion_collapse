# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pymupdf>=1.24",
# ]
# ///
"""Export PAPER_MANUSCRIPT_DRAFT_V3.3.md to clean A4 academic PDF via pandoc + xelatex and render page PNGs for QA."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
MD_IN = ROOT / "docs" / "current" / "PAPER_MANUSCRIPT_DRAFT_V3.3.md"
PDF_OUT_CUR = ROOT / "docs" / "current" / "PAPER_MANUSCRIPT_DRAFT_V3.3.pdf"
PDF_OUT_ROOT = ROOT / "docs" / "PAPER_MANUSCRIPT_DRAFT_V3.3.pdf"

SCRATCH = Path("/home/tuantb/.gemini/antigravity-cli/brain/938df2bd-c6ea-439c-b07c-013eacbd7cbd/scratch/pdf_export")
SCRATCH.mkdir(parents=True, exist_ok=True)
PAGES_DIR = SCRATCH / "pages"
PAGES_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATE_TEX = SCRATCH / "template.tex"
PROC_MD = SCRATCH / "PAPER_MANUSCRIPT_DRAFT_V3.3.proc.md"

TEMPLATE_CONTENT = r"""\documentclass[10pt,a4paper]{article}
\usepackage{geometry}
\geometry{a4paper, margin=0.65in, top=0.72in, bottom=0.72in}
\usepackage{amsmath,amssymb}
\usepackage{fontspec}
\setmainfont{DejaVu Serif}[Scale=0.94]
\setsansfont{DejaVu Sans}[Scale=0.94]
\setmonofont{DejaVu Sans Mono}[Scale=0.83]

\setcounter{secnumdepth}{-1}

\usepackage{xcolor}
\definecolor{aclblue}{HTML}{1E3A8A}
\definecolor{slate}{HTML}{334155}
\definecolor{bordergray}{HTML}{CBD5E1}

\usepackage{hyperref}
\hypersetup{
  colorlinks=true,
  linkcolor=aclblue,
  urlcolor=aclblue,
  citecolor=aclblue,
  pdftitle={Which Answers Remain Reachable? Decoding-Time Homogenization in Diffusion Language Models}
}

\usepackage{titlesec}
\titleformat{\section}{\sffamily\Large\bfseries\color{aclblue}}{}{0em}{}[\vspace{-0.45em}\color{bordergray}\rule{\linewidth}{0.6pt}]
\titleformat{\subsection}{\sffamily\large\bfseries\color{aclblue}}{}{0em}{}[\vspace{-0.4em}\color{bordergray}\rule{\linewidth}{0.5pt}]
\titleformat{\subsubsection}{\sffamily\normalsize\bfseries\color{slate}}{}{0em}{}
\titlespacing*{\section}{0pt}{11pt}{5pt}
\titlespacing*{\subsection}{0pt}{10pt}{5pt}
\titlespacing*{\subsubsection}{0pt}{8pt}{3pt}

\usepackage{enumitem}
\setlist[itemize]{leftmargin=1.35em, itemsep=2.0pt, topsep=2pt, parsep=1pt}
\setlist[enumerate]{leftmargin=1.45em, itemsep=2.0pt, topsep=2pt, parsep=1pt}
\providecommand{\tightlist}{\setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}}

\usepackage{float}
\usepackage{graphicx}
\makeatletter
\def\maxwidth{\ifdim\Gin@nat@width>\linewidth\linewidth\else\Gin@nat@width\fi}
\def\maxheight{\ifdim\Gin@nat@height>0.46\textheight 0.46\textheight\else\Gin@nat@height\fi}
\makeatother
\setkeys{Gin}{width=\maxwidth,height=\maxheight,keepaspectratio}

\let\origfigure\figure
\let\endorigfigure\endfigure
\renewenvironment{figure}[1][H]{\origfigure[H]\centering}{\endorigfigure}

\usepackage{caption}
\captionsetup[figure]{font={small,sf},labelfont=bf,labelformat=empty,skip=4pt}

\usepackage{longtable,booktabs,array,calc,etoolbox}
\AtBeginEnvironment{longtable}{\scriptsize\sffamily\setlength{\tabcolsep}{3.0pt}\renewcommand{\arraystretch}{1.15}}

\usepackage[normalem]{ulem}

\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\scriptsize\sffamily\color{gray} Decoding-Time Homogenization in Diffusion Language Models (V3.3 Working Draft)}
\fancyhead[R]{\scriptsize\sffamily\color{gray} ACL 2027 Special Theme Target}
\fancyfoot[C]{\small\sffamily\thepage}
\renewcommand{\headrulewidth}{0.3pt}

\usepackage{framed}
\renewenvironment{quote}{%
  \def\FrameCommand{\hspace{2pt}\vrule width 2.5pt \hspace{8pt}}%
  \MakeFramed{\advance\hsize-\width\FrameRestore}\small\sffamily\color{slate}%
}{\endMakeFramed}

\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\sloppy

\begin{document}
$body$
\end{document}
"""


def preprocess_markdown(text: str) -> str:
    # Rewrite relative figure links to absolute paths so xelatex always resolves them cleanly
    text = text.replace("](./figures/", f"]({ROOT / 'docs' / 'current' / 'figures'}/")
    # Emphasize Figure N: prefix inside image alt texts cleanly
    text = re.sub(r"!\[(Figure \d+:)", r"![**\1**", text)
    # Convert relative doc links to readable monospace refs
    text = re.sub(r"\[([A-Za-z0-9_.\-]+\.(?:md|json))\]\(\1\)", r"`\1`", text)
    # Remove markdown horizontal rules that create unwanted vertical gaps
    text = re.sub(r"^---\s*$", "", text, flags=re.MULTILINE)
    # Style H1 title cleanly as centered title banner
    text = re.sub(
        r"^# (.+)$",
        r"\\begin{center}\n{\\sffamily\\LARGE\\bfseries\\color{aclblue} \1}\n\\end{center}\n\\vspace{2pt}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    # Make column 1 of Table 1 explicitly wider than numeric columns so Pandoc proportions fit cleanly
    text = text.replace(
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| :----------------------------- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    )
    return text


def postprocess_tex(tex: str) -> str:
    # Convert the 10-column longtable + its preceding bold paragraph ("Table 1: ...") into a single crisp non-splitting table[H]
    pattern = re.compile(
        r"\\textbf\{(Table 1:.*?)\}\s*\\begin\{longtable\}\[\]\{@\{\}.*?@\{\}\}(.*?)\\end\{longtable\}",
        re.DOTALL,
    )

    def _convert_table1(m: re.Match) -> str:
        cap = m.group(1)
        body = m.group(2)
        if r"\endfirsthead" in body and r"\endhead" in body:
            body = re.sub(r"\\endfirsthead.*?\\endhead", "", body, flags=re.DOTALL)
        body = body.replace(r"\endhead", "").replace(r"\endlastfoot", "").replace(r"\endfoot", "")
        # Strip ALL minipage cell wrappers so columns size naturally inside resizebox
        body = re.sub(r"\\begin\{minipage\}\[[bt]\]\{[^}]+\}(?:\\raggedright|\\centering)?\s*", "", body)
        body = re.sub(r"\\strut\s*\\end\{minipage\}", "", body)
        body = body.replace(r"\strut", "").replace(r"\tabularnewline", r"\\")
        # Clean slightly shorter header labels for crisp alignment
        body = body.replace("SymValidPair", "SymValid")
        body = body.replace("CondDissim", "CondDiss")
        body = body.replace("SymClean\\%", "SymClean")
        return (
            "\\begin{table}[H]\n"
            "\\centering\n"
            f"\\caption*{{\\small\\sffamily\\textbf{{{cap}}}}}\n"
            "\\vspace{2pt}\n"
            "\\resizebox{\\linewidth}{!}{%\n"
            "\\sffamily\\small\\setlength{\\tabcolsep}{5pt}\\renewcommand{\\arraystretch}{1.18}\n"
            "\\begin{tabular}{@{}lccccccccc@{}}\n"
            f"{body.strip()}\n"
            "\\end{tabular}%\n"
            "}\n"
            "\\end{table}\n"
        )

    return pattern.sub(_convert_table1, tex)


def main() -> None:
    TEMPLATE_TEX.write_text(TEMPLATE_CONTENT, encoding="utf-8")
    raw_md = MD_IN.read_text(encoding="utf-8")
    PROC_MD.write_text(preprocess_markdown(raw_md), encoding="utf-8")

    env = os.environ.copy()
    env["PATH"] = f"/home/tuantb/bin:{env.get('PATH', '')}"

    out_tex = SCRATCH / "PAPER_MANUSCRIPT_DRAFT_V3.3.tex"
    cmd_pandoc = [
        "pandoc",
        str(PROC_MD),
        "-f", "markdown+tex_math_dollars+pipe_tables+strikeout",
        "-t", "latex",
        f"--template={TEMPLATE_TEX}",
        "-o", str(out_tex),
    ]
    p1 = subprocess.run(cmd_pandoc, env=env, capture_output=True, text=True)
    if p1.returncode != 0:
        print("PANDOC ERR:\n", p1.stderr)
        raise SystemExit(p1.returncode)

    out_tex.write_text(postprocess_tex(out_tex.read_text(encoding="utf-8")), encoding="utf-8")

    for pass_i in range(2):
        p2 = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", f"-output-directory={SCRATCH}", str(out_tex)],
            env=env,
            capture_output=True,
            text=True,
        )
        if p2.returncode != 0:
            print(f"XELATEX PASS {pass_i+1} ERR:\n", p2.stdout[-2500:])
            raise SystemExit(p2.returncode)

    built_pdf = SCRATCH / "PAPER_MANUSCRIPT_DRAFT_V3.3.pdf"
    pdf_bytes = built_pdf.read_bytes()
    PDF_OUT_CUR.write_bytes(pdf_bytes)
    PDF_OUT_ROOT.write_bytes(pdf_bytes)

    doc = pymupdf.open(PDF_OUT_CUR)
    print(f"PDF exported: {PDF_OUT_CUR} ({len(doc)} pages, {PDF_OUT_CUR.stat().st_size / 1024:.1f} KB)")
    for old in PAGES_DIR.glob("*.png"):
        old.unlink()
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=150)
        out_png = PAGES_DIR / f"page_{i+1:02d}.png"
        pix.save(out_png)
        print(f"  rendered {out_png.name} ({pix.width}x{pix.height})")


if __name__ == "__main__":
    main()
