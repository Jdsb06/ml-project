"""Render the submission Markdown as a paginated A4 PDF with figure captions."""

import base64
import re
from html import escape, unescape
from io import BytesIO
from pathlib import Path
from urllib.parse import quote, urlsplit

import markdown
from matplotlib.mathtext import math_to_image
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report/report.md"
REPOSITORY = "https://github.com/Jdsb06/ml-project"
SOURCE_REF = "main"

CSS = """
@page {
  size: A4;
  margin: 17mm 17mm 18mm;
  @bottom-left { content: "TEAM MORPHEUS  /  LENDINGCLUB"; color: #566273;
                 font-family: sans-serif; font-size: 8pt; letter-spacing: .05em; }
  @bottom-right { content: counter(page) " / " counter(pages); color: #566273;
                  font-family: sans-serif; font-size: 8pt; }
}
@page cover { @bottom-left { content: none } @bottom-right { content: none } }
body { font: 10.25pt/1.43 "DejaVu Serif", serif; color: #1d2733; }
.cover { page: cover; break-after: page; padding-top: 34mm; }
.cover h1 { border: 0; max-width: 158mm; color: #123b46; font-size: 32pt; line-height: 1.12;
             margin: 8mm 0 5mm; }
.eyebrow, .meta { color: #47616c; font: 10pt "DejaVu Sans", sans-serif; }
.eyebrow { letter-spacing: .09em; text-transform: uppercase; }
.cover-rule { width: 35mm; height: 1mm; border: 0; background: #12756e; margin: 10mm 0; }
.team { list-style: none; padding: 0; line-height: 1.9; }
.team strong { display: inline-block; width: 62mm; }
.contents { break-after: page; }
.contents ol { list-style: none; padding: 0; font-family: "DejaVu Sans", sans-serif; }
.contents a { display: block; padding: 2.5mm 0; border-bottom: 1px solid #d4dce0; }
.contents a::after { content: target-counter(attr(href), page); float: right; }
h1, h2, h3, h4 { font-family: "DejaVu Sans", sans-serif; line-height: 1.21; break-after: avoid; }
h2 { font-size: 16pt; margin: 7mm 0 3mm; color: #123b46; }
h3 { font-size: 12pt; margin: 5mm 0 2mm; }
h4 { font-size: 10.5pt; margin: 4mm 0 2mm; }
p, ol, ul { orphans: 3; widows: 3; margin: 2mm 0 3mm; }
li { margin-bottom: 1mm; }
a { color: #125b68; overflow-wrap: anywhere; }
hr { border: none; border-top: 1px solid #d4dce0; margin: 4mm 0; }
code { font: 87% "DejaVu Sans Mono", monospace; overflow-wrap: anywhere; }
table { width: 100%; border-collapse: collapse; font: 8.2pt/1.34 "DejaVu Sans", sans-serif;
        margin: 3mm 0 5mm; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th, td { padding: 1.7mm 1.3mm; border-bottom: 1px solid #d6dfe2;
         vertical-align: top; overflow-wrap: anywhere; }
th { background: #e6eef0; color: #143540; }
td[style*="right"] { white-space: nowrap; }
figure { margin: 4mm 0; break-inside: avoid; }
figure img { display: block; max-width: 100%; max-height: 105mm; margin: auto; }
figure img[src$="ranking_scorecard.png"] { max-height: 144mm; }
figcaption { color: #465467; margin: 2mm 0 0; text-align: center;
             font: 8.5pt/1.35 "DejaVu Sans", sans-serif; }
.math { max-height: 1.75em; vertical-align: -.25em; }
"""


def equation(match):
    latex = match[1]
    if latex == r"\rightarrow":
        return "→"
    plot_latex = (latex.replace(r"\lvert", "|").replace(r"\rvert", "|")
                  .replace(r"\tfrac", r"\frac").replace(r"\_", "_"))
    plot_latex = re.sub(r"\\(ge|le)\b", lambda match: match[0] + "q", plot_latex)
    graphic = BytesIO()
    math_to_image(f"${plot_latex}$", graphic, format="svg", color="#1d2733")
    encoded = base64.b64encode(graphic.getvalue()).decode("ascii")
    return f'<img class="math" src="data:image/svg+xml;base64,{encoded}" alt="{escape(latex)}">'


def evidence_link(match):
    label, url = match.groups()
    link = urlsplit(url)
    if link.scheme or not link.path:
        return match[0]
    target = (REPORT.parent / link.path).resolve()
    if not target.is_relative_to(ROOT):
        return match[0]
    path = quote(target.relative_to(ROOT).as_posix())
    view = "tree" if target.is_dir() else "blob"
    fragment = f"#{link.fragment}" if link.fragment else ""
    return f"[{label}]({REPOSITORY}/{view}/{SOURCE_REF}/{path}{fragment})"


def render():
    source = REPORT.read_text(encoding="utf-8")
    title = source.splitlines()[0].removeprefix("# ")
    date = re.search(r"^\*\*Date:\*\* (.+)$", source, re.M).group(1)
    members = re.findall(r"^\| \*\*(.+?)\*\* \| ([A-Z]{2,3}\d+) \|", source, re.M)
    names = "".join(f"<li><strong>{escape(name)}</strong>{escape(identifier)}</li>" for name, identifier in members)
    introduction = source.index("\n## ")
    body_source = source[introduction:]
    figure_count = 0

    def figure(match):
        nonlocal figure_count
        figure_count += 1
        caption, url = map(escape, match.groups())
        if not (REPORT.parent / match[2]).is_file():
            raise FileNotFoundError(match[2])
        return (f'<figure><img src="{url}" alt="{caption}">'
                f'<figcaption>Figure {figure_count}. {caption}</figcaption></figure>')

    body_source = re.sub(r"^!\[([^\]]+)\]\(([^)]+)\)$", figure, body_source, flags=re.M)
    body_source = re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", evidence_link, body_source)
    body_source = re.sub(r"\$([^$\n]+)\$", equation, body_source)
    parser = markdown.Markdown(extensions=["tables", "toc", "fenced_code", "sane_lists"])
    body = parser.convert(body_source)
    navigation = "".join(
        f'<li><a href="#{escape(item["id"])}">{escape(unescape(item["name"]))}</a></li>'
        for item in parser.toc_tokens if item["level"] == 2
    )
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
    <title>{escape(title)} · Team Morpheus</title><style>{CSS}</style></head><body>
    <section class="cover"><p class="eyebrow">IIIT Bangalore · Machine Learning · Topic 5</p>
    <h1>{escape(title)}</h1><p class="meta">Team Morpheus · Course project report · {escape(date)}</p>
    <hr class="cover-rule"><ul class="team">{names}</ul>
    <p class="meta"><a href="{REPOSITORY}">{REPOSITORY.removeprefix('https://')}</a></p></section>
    <nav class="contents"><h2>Contents</h2><ol>{navigation}</ol></nav>{body}</body></html>"""
    HTML(string=html, base_url=str(REPORT.parent)).write_pdf(REPORT.with_suffix(".pdf"))


if __name__ == "__main__":
    render()
