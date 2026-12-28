#!/usr/bin/env python3
"""Deterministic pre-audit of the pulled Overleaf LaTeX manuscript (Round 2)."""
from __future__ import annotations

import pathlib
import re
from collections import Counter

PAPER_DIR = pathlib.Path("/home/tuantb/diffusion_collapse/overleaf_paper")
SCRATCH = pathlib.Path("/home/tuantb/.gemini/antigravity-cli/brain/d9060fbf-09ee-42bf-8b09-17ef5fe8376a/scratch/review_round2")
AUDIT_DIR = SCRATCH / "audit"
SNAP_DIR = SCRATCH / "snapshot"


def resolve_input(target: str) -> pathlib.Path | None:
    p = PAPER_DIR / target
    if p.exists() and p.is_file():
        return p
    if p.suffix == "" and (PAPER_DIR / f"{target}.tex").exists():
        return PAPER_DIR / f"{target}.tex"
    return None


def walk_inputs(entry: pathlib.Path, seen: list[pathlib.Path], missing: list[tuple[str, int, str]]) -> None:
    if entry in seen:
        return
    seen.append(entry)
    raw = entry.read_text(encoding="utf-8", errors="replace")
    for idx, line in enumerate(raw.splitlines(), 1):
        clean = re.sub(r"(?<!\\)%.*$", "", line)
        for m in re.finditer(r"\\(?:input|include)\{([^}]+)\}", clean):
            tgt = m.group(1).strip()
            resolved = resolve_input(tgt)
            if resolved is None:
                missing.append((str(entry.relative_to(PAPER_DIR)), idx, tgt))
            else:
                walk_inputs(resolved, seen, missing)


def resolve_graphic(g: str) -> pathlib.Path | None:
    for c in (
        PAPER_DIR / g,
        PAPER_DIR / "figures" / g,
        PAPER_DIR / "figures" / f"{g}.pdf",
        PAPER_DIR / "figures" / f"{g}.png",
    ):
        if c.exists() and c.is_file():
            return c
    return None


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)

    active_files: list[pathlib.Path] = []
    missing_inputs: list[tuple[str, int, str]] = []
    walk_inputs(PAPER_DIR / "main.tex", active_files, missing_inputs)

    all_tex = sorted(p for p in PAPER_DIR.rglob("*.tex") if ".olcli-base" not in p.parts)
    active_set = set(active_files)
    unused_tex = [p for p in all_tex if p not in active_set]

    labels: dict[str, list[str]] = {}
    refs: list[tuple[str, str, int, str]] = []
    cites: list[tuple[str, str, int]] = []
    graphics: list[tuple[str, str, int, pathlib.Path | None]] = []
    todos: list[tuple[str, int, str]] = []
    bundle_parts: list[str] = []

    for f in active_files:
        rel = str(f.relative_to(PAPER_DIR))
        raw = f.read_text(encoding="utf-8", errors="replace")
        numbered = "\n".join(f"{i:4d}: {ln}" for i, ln in enumerate(raw.splitlines(), 1))
        bundle_parts.append(f"=== FILE: {rel} ({len(raw.splitlines())} lines) ===\n{numbered}\n")
        for idx, line in enumerate(raw.splitlines(), 1):
            clean = re.sub(r"(?<!\\)%.*$", "", line)
            for m in re.finditer(r"\\label\{([^}]+)\}", clean):
                labels.setdefault(m.group(1).strip(), []).append(f"{rel}:{idx}")
            for m in re.finditer(r"\\(ref|eqref|autoref|cref|Cref|pageref)\{([^}]+)\}", clean):
                for key in m.group(2).split(","):
                    k = key.strip()
                    if k:
                        refs.append((k, rel, idx, m.group(1)))
            for m in re.finditer(r"\\cite[a-zA-Z*]*\{([^}]+)\}", clean):
                for key in m.group(1).split(","):
                    k = key.strip()
                    if k:
                        cites.append((k, rel, idx))
            for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
                g = m.group(1).strip()
                graphics.append((g, rel, idx, resolve_graphic(g)))
            if re.search(r"\b(TODO|FIXME|TBD|XXX|placeholder)\b|\\todo\{", clean, re.IGNORECASE):
                todos.append((rel, idx, line.strip()[:140]))

    # Parse refs.bib
    bib_path = PAPER_DIR / "refs.bib"
    bib_raw = bib_path.read_text(encoding="utf-8", errors="replace")
    bundle_parts.append(
        f"=== FILE: refs.bib ({len(bib_raw.splitlines())} lines) ===\n"
        + "\n".join(f"{i:4d}: {ln}" for i, ln in enumerate(bib_raw.splitlines(), 1))
        + "\n"
    )
    entries = re.findall(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,", bib_raw)
    bib_keys = [k for _, k in entries]
    bib_key_set = set(bib_keys)
    dup_bib = [k for k, c in Counter(bib_keys).items() if c > 1]

    raw_entries = re.split(r"\n(?=@)", "\n" + bib_raw)
    malformed_bib: list[str] = []
    arxiv_bib: list[str] = []
    year_2027: list[str] = []
    for block in raw_entries:
        m = re.match(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,", block.strip())
        if not m:
            continue
        etype, key = m.group(1).lower(), m.group(2)
        if etype in ("comment", "string", "preamble"):
            continue
        fields = {fm.group(1).lower() for fm in re.finditer(r"^\s*([a-zA-Z_]+)\s*=", block, re.M)}
        issues = []
        if "year" not in fields:
            issues.append("missing year")
        if "title" not in fields:
            issues.append("missing title")
        if "author" not in fields:
            issues.append("missing author")
        if etype == "inproceedings" and "booktitle" not in fields:
            issues.append("missing booktitle")
        if etype == "article" and "journal" not in fields:
            issues.append("missing journal")
        if issues:
            malformed_bib.append(f"`{key}` (@{etype}): {', '.join(issues)}")
        yr_m = re.search(r"year\s*=\s*[\"{]?(\d{4})", block, re.I)
        yr = yr_m.group(1) if yr_m else "?"
        if yr == "2027":
            year_2027.append(f"`{key}` (@{etype}, {yr})")
        if "arxiv" in block.lower() or "corr" in block.lower() or etype in ("misc", "unpublished"):
            arxiv_bib.append(f"`{key}` (@{etype}, {yr})")

    cited_keys = {k for k, _, _ in cites}
    missing_cites = sorted(set((k, rel, idx) for k, rel, idx in cites if k not in bib_key_set))
    unused_bib = sorted(bib_key_set - cited_keys)
    missing_refs = [(k, rel, idx, cmd) for k, rel, idx, cmd in refs if k not in labels]
    dup_labels = {k: v for k, v in labels.items() if len(v) > 1}
    missing_graphics = [(g, rel, idx) for g, rel, idx, p in graphics if p is None]

    # Parse build log
    log_path = AUDIT_DIR / "overleaf_build.log"
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    latex_errors = [ln for ln in log_text.splitlines() if ln.startswith("!") or "LaTeX Error" in ln]
    undef_warnings = [ln for ln in log_text.splitlines() if re.search(r"Reference `.*' on page .* undefined|Citation `.*' on page .* undefined|multiply-defined|There were undefined", ln)]
    overfull_hboxes = []
    for ln in log_text.splitlines():
        m = re.search(r"Overfull \\hbox \(([0-9.]+)pt too wide\)(.*)", ln)
        if m and float(m.group(1)) >= 5.0:
            overfull_hboxes.append(f"{m.group(1)}pt: {ln.strip()}")
    float_warnings = [ln.strip() for ln in log_text.splitlines() if re.search(r"Float too large|Underfull \\vbox|LaTeX Warning: Float|Package .* Warning", ln)]

    # Page breakdown from pdftotext
    paper_txt_path = AUDIT_DIR / "paper_text.txt"
    paper_txt = paper_txt_path.read_text(encoding="utf-8", errors="replace") if paper_txt_path.exists() else ""
    pages = paper_txt.split("\x0c")
    markers = ["Limitations", "Ethical Considerations", "Ethics Statement", "References", "Acknowledgments", "Acknowledgements"]
    marker_hits = []
    for i, p in enumerate(pages, 1):
        for mk in markers:
            for ln in p.splitlines():
                if ln.strip() == mk:
                    marker_hits.append(f"P{i}: `{mk}`")
        for ln in p.splitlines():
            if re.match(r"^A\s+[A-Z]", ln.strip()):
                marker_hits.append(f"P{i}: `{ln.strip()[:60]}` (possible Appendix A start)")
                break

    # Save bundle
    bundle_path = SNAP_DIR / "manuscript_bundle.txt"
    bundle_path.write_text("\n".join(bundle_parts), encoding="utf-8")

    # Save active graphic absolute paths for pdftoppm
    active_fig_paths = sorted({str(p) for _, _, _, p in graphics if p is not None})
    (AUDIT_DIR / "active_figures.txt").write_text("\n".join(active_fig_paths) + "\n", encoding="utf-8")

    # Save unused non-active pdf figures check
    all_pdfs = sorted(str(p.relative_to(PAPER_DIR)) for p in (PAPER_DIR / "figures").glob("*.pdf")) if (PAPER_DIR / "figures").exists() else []
    active_rel_pdfs = {str(p.relative_to(PAPER_DIR)) for _, _, _, p in graphics if p is not None}
    unused_pdfs = [p for p in all_pdfs if p not in active_rel_pdfs]

    # Build report
    total_pages = len(pages) - 1 if pages and not pages[-1].strip() else len(pages)
    report = [
        "# Deterministic Pre-Audit Summary (Round 2)",
        "",
        "## 1. Active File Graph (`main.tex`)",
        f"- Active `.tex` files ({len(active_files)}):",
    ]
    for f in active_files:
        nlines = len(f.read_text(encoding="utf-8", errors="replace").splitlines())
        report.append(f"  - `{f.relative_to(PAPER_DIR)}` ({nlines} lines)")
    report.append(f"- Unused `.tex` files in repo (DO NOT treat as manuscript): {[str(p.relative_to(PAPER_DIR)) for p in unused_tex]}")
    report.append(f"- Missing `\\input` targets: {missing_inputs if missing_inputs else 'None'}")
    report.append(f"- Graphics included ({len(graphics)}): {[(g[0], f'{g[1]}:{g[2]}', 'OK' if g[3] is not None else 'MISSING') for g in graphics]}")
    report.append(f"- Unique active figure PDFs ({len(active_fig_paths)}): {sorted(active_rel_pdfs)}")
    report.append(f"- Unused PDFs in `figures/` ({len(unused_pdfs)}): {unused_pdfs}")
    report.append(f"- Missing graphics: {missing_graphics if missing_graphics else 'None'}")
    report.append("")
    report.append("## 2. PDF Page Count & Key Section Boundaries")
    report.append(f"- Total pages: {total_pages}")
    for h in marker_hits:
        report.append(f"- {h}")
    report.append("")
    report.append("## 3. Cross-Reference, Citation & TODO Checks")
    report.append(f"- Total defined `\\label`s: {len(labels)}; Duplicate labels: {dup_labels if dup_labels else 'None'}")
    report.append(f"- Missing `\\ref`/`\\eqref`/`\\autoref` targets: {missing_refs if missing_refs else 'None'}")
    report.append(f"- Total BibTeX entries in `refs.bib`: {len(bib_keys)} ({len(bib_key_set)} unique); Duplicates: {dup_bib if dup_bib else 'None'}")
    report.append(f"- Unique cited keys: {len(cited_keys)}; Missing citation keys: {missing_cites if missing_cites else 'None'}")
    report.append(f"- Unused BibTeX entries ({len(unused_bib)}): {unused_bib}")
    report.append(f"- `year = 2027` entries ({len(year_2027)}): {year_2027}")
    report.append(f"- Malformed BibTeX entries ({len(malformed_bib)}):")
    for mb in malformed_bib:
        report.append(f"  - {mb}")
    report.append(f"- `@misc`/`@unpublished`/arXiv/CoRR entries ({len(arxiv_bib)}):")
    for ab in arxiv_bib:
        report.append(f"  - {ab}")
    report.append(f"- TODO/FIXME/TBD/placeholder hits ({len(todos)}):")
    for rel, idx, txt in todos[:30]:
        report.append(f"  - `{rel}:{idx}`: `{txt}`")
    report.append("")
    report.append("## 4. Overleaf LaTeX Build Log (`overleaf_build.log`)")
    report.append(f"- Errors ({len(latex_errors)}): {latex_errors[:15]}")
    report.append(f"- Undefined / multiply-defined warnings ({len(undef_warnings)}):")
    for w in undef_warnings[:30]:
        report.append(f"  - {w.strip()}")
    report.append(f"- Overfull `\\hbox` >= 5pt ({len(overfull_hboxes)}):")
    for oh in overfull_hboxes[:25]:
        report.append(f"  - {oh}")
    report.append(f"- Other package/float warnings ({len(float_warnings)}):")
    for fw in float_warnings[:25]:
        report.append(f"  - {fw}")

    out_md = AUDIT_DIR / "pre_audit.md"
    out_md.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))
    print(f"Bundle size: {bundle_path.stat().st_size:,} bytes ({sum(1 for _ in bundle_path.open('r', errors='replace'))} lines)")


if __name__ == "__main__":
    main()
