"""Typeset the report as a compact two-column PDF from the doc's Markdown export.

    python report/build_pdf.py report/report_from_doc.md      # -> report/report.pdf

The Markdown is the report doc exported as Markdown. Figures are taken from
../figures by figure number (FIGURES below); tables are the doc's pipe tables;
everything else is converted with pandoc. Needs pandoc and xelatex.
"""

import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGURES = {  # figure number in the doc -> file in ../figures, and width (fraction of the page)
    1: ("fig1_curves.png", 0.74),
    2: ("fig2_factorial.png", 0.70),
    3: ("fig3b_tuning_with_extra.png", 0.78),
    4: ("fig3c_stability_all_seeds.png", 0.78),
    5: ("fig2_weight_norm.png", 0.80),
}

PREAMBLE = r"""\documentclass[10pt,twocolumn]{article}
\usepackage[letterpaper,margin=0.7in,columnsep=0.24in]{geometry}
\usepackage{fontspec}
\setmainfont{Latin Modern Roman}
\setmonofont{Latin Modern Mono}[Scale=0.95]
\usepackage{newunicodechar}
\newunicodechar{λ}{\ensuremath{\lambda}}
\newunicodechar{α}{\ensuremath{\alpha}}
\newunicodechar{∈}{\ensuremath{\in}}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\newunicodechar{≤}{\ensuremath{\le}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{−}{\ensuremath{-}}
\newunicodechar{⁻}{\ensuremath{^{-}}}
\usepackage{amsmath,graphicx,booktabs,xcolor,enumitem}
\usepackage[font=small,labelfont=bf,skip=4pt]{caption}
\usepackage[colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue!55!black]{hyperref}
\setcounter{secnumdepth}{0}
\providecommand{\tightlist}{\setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}}
\setlist{leftmargin=1.3em,topsep=2pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\dbltextfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\abovecaptionskip}{3pt}
\renewcommand{\topfraction}{0.9}\renewcommand{\dbltopfraction}{0.9}
\renewcommand{\textfraction}{0.08}\renewcommand{\floatpagefraction}{0.8}
\renewcommand{\dblfloatpagefraction}{0.8}
\usepackage{titlesec}
\titlespacing*{\section}{0pt}{8pt plus 2pt}{3pt}
\titlespacing*{\subsection}{0pt}{6pt plus 2pt}{2pt}
\titleformat*{\section}{\large\bfseries}
\titleformat*{\subsection}{\normalsize\bfseries}
"""


def pandoc(md: str, inline: bool = False) -> str:
    out = subprocess.run(["pandoc", "-f", "markdown-auto_identifiers", "-t", "latex",
                          "--shift-heading-level-by=-1", "--wrap=none"],
                         input=md, capture_output=True, text=True, check=True).stdout.strip()
    if inline:
        out = out.replace("\n\n", " ").strip()
    return out


def fix_unicode_math(md: str) -> str:
    md = re.sub(r"10⁻³", r"10$^{-3}$", md)
    return md


def table_latex(caption_md: str, tables: list, idx: int) -> str:
    """Pipe tables -> booktabs tabular(s) inside one float."""
    blocks, widest = [], 0
    for rows in tables:
        cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
        header, body = cells[0], [r for r in cells[2:]]
        ncol = len(header)
        widest = max(widest, max(sum(len(c) for c in r) for r in cells))
        spec = "l" + "r" * (ncol - 1)
        lines = [r"\begin{tabular}{" + spec + "}", r"\toprule",
                 " & ".join(pandoc(c, True) for c in header) + r" \\", r"\midrule"]
        lines += [" & ".join(pandoc(c, True) for c in r) + r" \\" for r in body]
        lines += [r"\bottomrule", r"\end{tabular}"]
        blocks.append("\n".join(lines))
    wide = widest > 62
    env = "table*" if wide else "table"
    cap = pandoc(re.sub(r"^Table \d+\.\s*", "", caption_md), True)
    inner = "\n\\par\\medskip\n".join(blocks)
    return (f"\\begin{{{env}}}[t]\n\\centering\\footnotesize\n\\caption{{{cap}}}\n"
            f"{inner}\n\\end{{{env}}}")


def figure_latex(num: int, caption_md: str) -> str:
    fname, width = FIGURES[num]
    cap = pandoc(re.sub(r"^Figure \d+\.\s*", "", caption_md), True)
    return (f"\\begin{{figure*}}[t]\n\\centering\n"
            f"\\includegraphics[width={width}\\textwidth]{{../figures/{fname}}}\n"
            f"\\caption{{{cap}}}\n\\end{{figure*}}")


def raw(latex: str) -> str:
    return "\n```{=latex}\n" + latex + "\n```\n"


def main(src):
    text = fix_unicode_math(Path(src).read_text())
    lines = text.splitlines()

    title = lines[0].lstrip("# ").strip()
    body_start = 1
    while body_start < len(lines) and (not lines[body_start].strip() or "·" in lines[body_start]):
        body_start += 1
    paras = re.split(r"\n\s*\n", "\n".join(lines[body_start:]).strip())

    abstract, authors, code_line, out = "", "", "", []
    i = 0
    while i < len(paras):
        p = paras[i].strip()
        if p == "## Abstract":
            abstract = paras[i + 1]
            i += 2
            continue
        if p.startswith("**Team:**"):
            authors = re.sub(r"\s*\(individual.*$", "", p[len("**Team:**"):]).strip().rstrip(".")
            i += 1
            continue
        if p.startswith("**Code"):
            m = re.search(r"\((https?://[^)]+)\)", p)
            code_line = m.group(1) if m else ""
            i += 1
            continue
        if p.startswith("&#91;image:") or p.startswith("[image:"):
            i += 1
            continue
        m = re.match(r"^\*(Figure (\d+)\..*)\*$", p, re.S)
        if m:
            out.append(raw(figure_latex(int(m.group(2)), m.group(1))))
            i += 1
            continue
        m = re.match(r"^\*(Table (\d+)\..*)\*$", p, re.S)
        if m:
            tables, j = [], i + 1
            while j < len(paras) and paras[j].lstrip().startswith("|"):
                tables.append([ln for ln in paras[j].splitlines() if ln.strip()])
                j += 1
            out.append(raw(table_latex(m.group(1), tables, int(m.group(2)))))
            i = j
            continue
        m = re.match(r"^```latex\n(.*)\n```$", p, re.S)
        if m:
            out.append(raw("\\begin{equation*}\n" + m.group(1) + "\n\\end{equation*}"))
            i += 1
            continue
        out.append(p)
        i += 1

    body = pandoc("\n\n".join(out))
    author_tex = pandoc(authors, True) if authors else ""
    code_tex = f"\\\\[2pt]\\small Code, saved runs and notebooks: \\url{{{code_line}}}" if code_line else ""
    tex = (PREAMBLE + "\\title{\\vspace{-1.2em}\\Large\\bfseries " + pandoc(title, True) + "}\n"
           + "\\author{" + author_tex + code_tex + "}\n\\date{\\vspace{-1.2em}}\n"
           + "\\begin{document}\n\\makeatletter\n\\twocolumn[\\begin{@twocolumnfalse}\n\\maketitle\n"
           + "\\vspace{-1.2em}\\begin{abstract}\n" + pandoc(abstract) + "\n\\end{abstract}\n\\vspace{0.8em}\n"
           + "\\end{@twocolumnfalse}]\n\\makeatother\n\n" + body + "\n\\end{document}\n")
    tex_path = HERE / "report.tex"
    tex_path.write_text(tex)
    for _ in range(2):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                           cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            sys.exit("xelatex failed")
    log = (HERE / "report.log").read_text(errors="ignore")
    missing = sorted(set(re.findall(r"Missing character: There is no (.) ", log)))
    pages = re.search(r"Output written on report.pdf \((\d+) page", r.stdout)
    print(f"wrote {HERE / 'report.pdf'}: {pages.group(1) if pages else '?'} pages"
          + (f"; missing glyphs: {''.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "report_from_doc.md")
