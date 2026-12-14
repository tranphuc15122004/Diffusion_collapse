#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pymupdf>=1.24",
#   "pillow>=10.0",
# ]
# ///
"""Compile V3.4.2 manuscript & Wave 2 synthesis MD to clean A4 PDFs via pandoc + xelatex and render QA montages."""

from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
V342_DIR = ROOT / "docs" / "v3.4.2_acl2027_synchronized"
FIG_DIR = V342_DIR / "figures"
QA_DIR = Path("/home/tuantb/.gemini/antigravity-cli/brain/e37a5fcf-9cbc-48f8-9cae-57ba29a23dfc/scratch/v342_pdf_qa")
QA_DIR.mkdir(parents=True, exist_ok=True)


def make_template(doc_title: str, header_left: str) -> str:
    return rf"""\documentclass[10pt,a4paper]{{article}}
\usepackage{{geometry}}
\geometry{{a4paper, margin=0.62in, top=0.70in, bottom=0.70in}}
\usepackage{{amsmath,amssymb}}
\usepackage{{fontspec}}
\setmainfont{{DejaVu Serif}}[Scale=0.92]
\setsansfont{{DejaVu Sans}}[Scale=0.92]
\setmonofont{{DejaVu Sans Mono}}[Scale=0.80]

\setcounter{{secnumdepth}}{{-1}}

\usepackage{{xcolor}}
\definecolor{{aclblue}}{{HTML}}{{1E3A8A}}
\definecolor{{slate}}{{HTML}}{{334155}}
\definecolor{{bordergray}}{{HTML}}{{CBD5E1}}
\definecolor{{codebg}}{{HTML}}{{F8FAFC}}

\usepackage{{hyperref}}
\hypersetup{{
  colorlinks=true,
  linkcolor=aclblue,
  urlcolor=aclblue,
  citecolor=aclblue,
  pdftitle={{{doc_title}}}
}}

\usepackage{{titlesec}}
\titleformat{{\section}}{{\sffamily\Large\bfseries\color{{aclblue}}}}{{}}{{0em}}{{}}[\vspace{{-0.45em}}\color{{bordergray}}\rule{{\linewidth}}{{0.6pt}}]
\titleformat{{\subsection}}{{\sffamily\large\bfseries\color{{aclblue}}}}{{}}{{0em}}{{}}[\vspace{{-0.35em}}\color{{bordergray}}\rule{{\linewidth}}{{0.4pt}}]
\titleformat{{\subsubsection}}{{\sffamily\normalsize\bfseries\color{{slate}}}}{{}}{{0em}}{{}}
\titlespacing*{{\section}}{{0pt}}{{11pt}}{{5pt}}
\titlespacing*{{\subsection}}{{0pt}}{{9pt}}{{4pt}}
\titlespacing*{{\subsubsection}}{{0pt}}{{7pt}}{{3pt}}

\usepackage{{enumitem}}
\setlist[itemize]{{leftmargin=1.35em, itemsep=1.8pt, topsep=2pt, parsep=1pt}}
\setlist[enumerate]{{leftmargin=1.45em, itemsep=1.8pt, topsep=2pt, parsep=1pt}}
\providecommand{{\tightlist}}{{\setlength{{\itemsep}}{{2pt}}\setlength{{\parskip}}{{0pt}}}}

\usepackage{{float}}
\usepackage{{graphicx}}
\makeatletter
\def\maxwidth{{\ifdim\Gin@nat@width>\linewidth\linewidth\else\Gin@nat@width\fi}}
\def\maxheight{{\ifdim\Gin@nat@height>0.46\textheight 0.46\textheight\else\Gin@nat@height\fi}}
\makeatother
\setkeys{{Gin}}{{width=\maxwidth,height=\maxheight,keepaspectratio}}

\let\origfigure\figure
\let\endorigfigure\endfigure
\renewenvironment{{figure}}[1][H]{{\origfigure[H]\centering}}{{\endorigfigure}}

\usepackage{{caption}}
\captionsetup[figure]{{font={{small,sf}},labelfont=bf,labelformat=empty,skip=4pt}}

\usepackage{{longtable,booktabs,array,calc,etoolbox}}
\AtBeginEnvironment{{longtable}}{{\scriptsize\sffamily\setlength{{\tabcolsep}}{{3.2pt}}\renewcommand{{\arraystretch}}{{1.16}}}}

\usepackage[normalem]{{ulem}}

\usepackage{{fancyhdr}}
\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[L]{{\scriptsize\sffamily\color{{gray}} {header_left}}}
\fancyhead[R]{{\scriptsize\sffamily\color{{gray}} ACL 2027 Special Theme — V3.4.3 (Stage I Closed)}}
\fancyfoot[C]{{\small\sffamily\thepage}}
\renewcommand{{\headrulewidth}}{{0.3pt}}

\usepackage{{framed}}
\renewenvironment{{quote}}{{%
  \def\FrameCommand{{\hspace{{2pt}}\vrule width 2.5pt \hspace{{8pt}}}}%
  \MakeFramed{{\advance\hsize-\width\FrameRestore}}\small\sffamily\color{{slate}}%
}}{{\endMakeFramed}}

\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{4pt}}
\sloppy

\begin{{document}}
$body$
\end{{document}}
"""


def preprocess_markdown(text: str) -> str:
    # Rewrite relative figure paths cleanly
    text = text.replace("](./figures/", f"]({FIG_DIR}/")
    text = re.sub(r"!\[(Figure \d+:|Fig \d+:)", r"![**\1**", text)
    # Clean GitHub alert tag
    text = text.replace("> [!IMPORTANT]\n> ", "> **Important:** ")
    text = text.replace("[!IMPORTANT]", "**Important:**")
    # Convert relative markdown/json links to clean monospace filename refs
    text = re.sub(r"\[([^\]]+\.(?:md|json))\]\([^)]+\)", r"`\1`", text)
    # Remove horizontal rules that cause blank vertical spacing
    text = re.sub(r"^---\s*$", "", text, flags=re.MULTILINE)
    # Normalize special arrows/operators cleanly INSIDE backtick code spans & fenced blocks (never inject $...$ inside code!)
    def _clean_code(m: re.Match) -> str:
        inner = m.group(0)
        return (
            inner.replace("✓", "PASS")
            .replace("→", "->")
            .replace("×", "x")
            .replace("−", "-")
            .replace("↑", "^")
            .replace("↓", "v")
            .replace("≥", ">=")
            .replace("≤", "<=")
            .replace("│", "|")
            .replace("▼", "v")
        )

    text = re.sub(r"```.*?```", _clean_code, text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]+`", _clean_code, text)

    # Outside code spans, DejaVu handles → × − ≥ ≤ ↑ ↓ cleanly EXCEPT in math or missing-glyph checkmark:
    text = text.replace("✓", "PASS").replace("≥", ">=").replace("≤", "<=").replace("−", "-")

    # Style H1 as centered banner
    text = re.sub(
        r"^# (.+)$",
        r"\\begin{center}\n{\\sffamily\\LARGE\\bfseries\\color{aclblue} \1}\n\\end{center}\n\\vspace{2pt}",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    return text


def postprocess_tex(tex: str) -> str:
    # Wrap numeric tables (n_cols >= 6) into crisp scaled tabular; keep narrative tables (<= 5 cols, e.g. Table 1) wrapped naturally!
    lt_pat = re.compile(
        r"(?:\\textbf\{((?:Table|Bảng) [^\n\}]+)\}\s*)?\\begin\{longtable\}\[\]\{@\{\}([^@]+)@\{\}\}(.*?)\\end\{longtable\}",
        re.DOTALL,
    )

    def _convert_table(m: re.Match) -> str:
        cap = m.group(1)
        col_raw = m.group(2)
        body = m.group(3)
        aligns = re.findall(r"\\raggedright|\\centering|\\raggedleft", col_raw)
        if not aligns:
            aligns = list(re.sub(r"[^lcr]", "", col_raw))
        n_cols = len(aligns) if aligns else 1

        if n_cols <= 5:
            # Keep Pandoc's native multi-line wrapped longtable, just prepend caption cleanly if matched
            if cap:
                return f"\\noindent\\textbf{{{cap}}}\n\n\\begin{{longtable}}[]{{@{{}}{col_raw}@{{}}}}{body}\\end{{longtable}}"
            return m.group(0)

        if r"\endfirsthead" in body and r"\endhead" in body:
            body = re.sub(r"\\endfirsthead.*?\\endhead", "", body, flags=re.DOTALL)
        body = body.replace(r"\endhead", "").replace(r"\endlastfoot", "").replace(r"\endfoot", "")
        body = re.sub(r"\\begin\{minipage\}\[[bt]\]\{[^}]+\}(?:\\raggedright|\\centering|\\raggedleft)?\s*", "", body)
        body = re.sub(r"\\strut\s*\\end\{minipage\}", "", body)
        body = body.replace(r"\strut", "").replace(r"\tabularnewline", r"\\")
        body = re.sub(r"\\begin\{minipage\}[^\n]*", "", body)
        body = body.replace(r"\end{minipage}", "")

        col_spec = "l" + "c" * max(1, n_cols - 1) if n_cols >= 2 else "l"
        cap_block = f"\\caption*{{\\small\\sffamily\\textbf{{{cap}}}}}\n\\vspace{{2pt}}\n" if cap else ""
        return (
            "\\begin{table}[H]\n"
            "\\centering\n"
            f"{cap_block}"
            "\\resizebox{\\linewidth}{!}{%\n"
            "\\sffamily\\small\\setlength{\\tabcolsep}{4.0pt}\\renewcommand{\\arraystretch}{1.18}\n"
            f"\\begin{{tabular}}{{@{{}}{col_spec}@{{}}}}\n"
            f"{body.strip()}\n"
            "\\end{tabular}%\n"
            "}\n"
            "\\end{table}\n"
        )

    return lt_pat.sub(_convert_table, tex)


def build_montages(pdf_path: Path, tag: str) -> list[Path]:
    doc = pymupdf.open(pdf_path)
    page_imgs: list[Image.Image] = []
    pages_dir = QA_DIR / f"{tag}_pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    for old in pages_dir.glob("*.png"):
        old.unlink()

    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=130)
        p_png = pages_dir / f"page_{i+1:02d}.png"
        pix.save(p_png)
        img = Image.open(p_png).convert("RGB")
        # Draw subtle border & page number badge
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, img.width - 1, img.height - 1], outline="#94A3B8", width=2)
        page_imgs.append(img)

    montage_paths: list[Path] = []
    # 2x2 grids so every page is readable clearly in read_file
    for m_idx in range(math.ceil(len(page_imgs) / 4)):
        chunk = page_imgs[m_idx * 4 : (m_idx + 1) * 4]
        w = max(im.width for im in chunk)
        h = max(im.height for im in chunk)
        cols = 2
        rows = 2 if len(chunk) > 2 else 1
        pad = 24
        canvas = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), "#E2E8F0")
        for j, im in enumerate(chunk):
            r, c = divmod(j, cols)
            canvas.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
        out_m = QA_DIR / f"{tag}_montage_{m_idx+1}.png"
        canvas.save(out_m)
        montage_paths.append(out_m)

    print(f"PDF {pdf_path.name}: {len(doc)} pages ({pdf_path.stat().st_size / 1024:.1f} KB), {len(montage_paths)} montages")
    return montage_paths


def compile_doc(md_path: Path, pdf_out: Path, title: str, header_left: str, tag: str) -> None:
    tmpl = QA_DIR / f"{tag}_template.tex"
    proc_md = QA_DIR / f"{tag}.proc.md"
    out_tex = QA_DIR / f"{tag}.tex"

    tmpl.write_text(make_template(title, header_left), encoding="utf-8")
    raw_md = md_path.read_text(encoding="utf-8")
    proc_md.write_text(preprocess_markdown(raw_md), encoding="utf-8")

    env = os.environ.copy()
    env["PATH"] = f"/home/tuantb/bin:{env.get('PATH', '')}"

    p1 = subprocess.run(
        [
            "pandoc",
            str(proc_md),
            "-f", "markdown+tex_math_dollars+pipe_tables+strikeout",
            "-t", "latex",
            f"--template={tmpl}",
            "-o", str(out_tex),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if p1.returncode != 0:
        raise RuntimeError(f"pandoc error for {tag}: {p1.stderr}")

    out_tex.write_text(postprocess_tex(out_tex.read_text(encoding="utf-8")), encoding="utf-8")

    for pass_i in range(2):
        p2 = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", f"-output-directory={QA_DIR}", str(out_tex)],
            env=env,
            capture_output=True,
            text=True,
        )
        if p2.returncode != 0:
            raise RuntimeError(f"xelatex pass {pass_i+1} failed for {tag}:\n{p2.stdout[-2500:]}")

    built_pdf = QA_DIR / f"{tag}.pdf"
    pdf_out.write_bytes(built_pdf.read_bytes())
    build_montages(pdf_out, tag)


def main() -> None:
    compile_doc(
        md_path=V342_DIR / "MANUSCRIPT_V3.4.2_DRAFT.md",
        pdf_out=V342_DIR / "MANUSCRIPT_V3.4.2_DRAFT.pdf",
        title="Which Answers Remain Reachable? Confidence-Role Entanglement in Diffusion Language Models",
        header_left="Confidence-Role Entanglement in dLLMs (V3.4.3 Stage I Closed)",
        tag="manuscript_v343_stage1",
    )
    compile_doc(
        md_path=V342_DIR / "09_STAGE1_PREMETHOD_CLOSURE_REPORT.md",
        pdf_out=V342_DIR / "09_STAGE1_PREMETHOD_CLOSURE_REPORT.pdf",
        title="Stage I Pre-Method Closure Report (V3.4.3)",
        header_left="Stage I Pre-Method Closure (V3.4.3)",
        tag="stage1_closure_v343",
    )
    compile_doc(
        md_path=V342_DIR / "07_COMPLETE_RESULTS_SYNTHESIS_THROUGH_WAVE2_V3.4.2.md",
        pdf_out=V342_DIR / "07_COMPLETE_RESULTS_SYNTHESIS_THROUGH_WAVE2_V3.4.2.pdf",
        title="V3.4.2 Complete Results Synthesis Through Wave 2 (With Stage I Addendum)",
        header_left="V3.4.2 Synthesis + Stage I Addendum",
        tag="synthesis_wave2_v342",
    )


if __name__ == "__main__":
    main()
