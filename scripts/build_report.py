"""Rebuild the three-page course report from report/report-YU.md and saved evidence."""
import argparse
from html import escape
from io import BytesIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from matplotlib import font_manager, mathtext
from PIL import Image as PILImage
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                               SimpleDocTemplate, Spacer, Table, TableStyle)


ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#17283D")
ACCENT = colors.HexColor("#246F86")
MUTED = colors.HexColor("#526273")


def build_report(source=None, output=None):
    source = Path(source) if source else ROOT / "report/report-YU.md"
    output = Path(output) if output else ROOT / "report/report-YU.pdf"
    regular = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    mono = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans Mono"))
    pdfmetrics.registerFont(TTFont("ReportSans", regular))
    pdfmetrics.registerFont(TTFont("ReportSansBold", bold))
    pdfmetrics.registerFont(TTFont("ReportMono", mono))
    pdfmetrics.registerFontFamily("ReportSans", normal="ReportSans", bold="ReportSansBold",
                                 italic="ReportSans", boldItalic="ReportSansBold")
    styles = {
        "title": ParagraphStyle("Title", fontName="ReportSansBold", fontSize=22, leading=26,
                                textColor=INK, spaceAfter=8),
        "body": ParagraphStyle("Body", fontName="ReportSans", fontSize=9.7, leading=13.6,
                               textColor=INK, spaceAfter=7),
        "heading": ParagraphStyle("Heading", fontName="ReportSansBold", fontSize=12.3, leading=16,
                                  textColor=ACCENT, spaceBefore=8, spaceAfter=6, keepWithNext=True),
        "caption": ParagraphStyle("Caption", fontName="ReportSans", fontSize=8.2, leading=11,
                                  textColor=MUTED, spaceBefore=4, spaceAfter=9),
        "cell": ParagraphStyle("Cell", fontName="ReportSans", fontSize=8.8, leading=12,
                               textColor=INK),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    width = letter[0] - 88
    story = []
    with TemporaryDirectory(prefix="stats607-report-") as temporary:
        math_files = {}

        def formula_image(formula, inline=False):
            formula = formula.replace(r"\mathbb R", r"\mathbb{R}").replace(r"\tfrac", r"\frac")
            formula = re.sub(r"\\frac([0-9])([0-9])", r"\\frac{\1}{\2}", formula)
            formula = re.sub(r"\\le(?![a-zA-Z])", r"\\leq", formula)
            key = (formula, inline)
            if key not in math_files:
                path = Path(temporary) / f"math-{len(math_files)}.png"
                mathtext.math_to_image("$" + formula + "$", path, dpi=240,
                                      prop=font_manager.FontProperties(size=9.7 if inline else 12),
                                      color="#17283D")
                with PILImage.open(path) as image:
                    w, h = image.size
                math_files[key] = (path, w * 72 / 240, h * 72 / 240)
            path, w, h = math_files[key]
            if inline:
                return f'<img src="{path}" width="{w:.3f}" height="{h:.3f}" valign="middle"/>'
            scale = min(1., width / w)
            return Image(str(path), width=w * scale, height=h * scale, hAlign="CENTER")

        def markup(text):
            pieces = re.split(r"(\\\(.*?\\\))", text)
            result = []
            for piece in pieces:
                if piece.startswith(r"\(") and piece.endswith(r"\)"):
                    result.append(formula_image(piece[2:-2], inline=True))
                else:
                    piece = escape(piece)
                    piece = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", piece)
                    piece = re.sub(r"`([^`]+)`", r'<font name="ReportMono" size="8.8">\1</font>', piece)
                    result.append(piece)
            return "".join(result)

        lines = source.read_text(encoding="utf-8").splitlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            if line.startswith("# "):
                story.append(Paragraph(escape(line[2:]), styles["title"]))
                i += 1
                continue
            if line.startswith("## "):
                if line.startswith("## 3."):
                    story.append(PageBreak())
                story.append(Paragraph(escape(line[3:]), styles["heading"]))
                i += 1
                continue
            if line == r"\[":
                end = lines.index(r"\]", i + 1)
                formula = " ".join(part.strip() for part in lines[i + 1:end])
                story.extend([Spacer(1, 4), formula_image(formula), Spacer(1, 10)])
                i = end + 1
                continue
            image_match = re.fullmatch(r"!\[(.*)\]\((.*)\)", line)
            if image_match:
                caption, relative = image_match.groups()
                image_path = (source.parent / relative).resolve()
                with PILImage.open(image_path) as picture:
                    w, h = picture.size
                display_width = min(width - 12, 460)
                story.append(KeepTogether([
                    Image(str(image_path), width=display_width, height=display_width * h / w),
                    Paragraph(markup(caption), styles["caption"]),
                ]))
                i += 1
                continue
            if line.startswith("|"):
                rows = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    if not all(re.fullmatch(r"[:\- ]+", c) for c in cells):
                        rows.append(cells)
                    i += 1
                cells = [[Paragraph(markup(("**" + c + "**") if r == 0 else c), styles["cell"])
                          for c in row] for r, row in enumerate(rows)]
                widths = ([width * .25, width * .20, width * .55]
                          if rows[0][0] == "Sample budget"
                          else [width * .56, width * .22, width * .22])
                table = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8F0F3")),
                    ("LINEBELOW", (0, 0), (-1, 0), .7, ACCENT),
                    ("LINEBELOW", (0, -1), (-1, -1), .6, colors.HexColor("#C8D3DD")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FB")]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]))
                story.extend([table, Spacer(1, 9)])
                continue
            paragraph = []
            while i < len(lines) and lines[i].strip():
                paragraph.append(lines[i].strip())
                i += 1
            text = " ".join(paragraph)
            if text.startswith("**Measured trade-off.**"):
                story.append(PageBreak())
            story.append(Paragraph(markup(text), styles["body"]))

        def footer(canvas, doc):
            canvas.saveState()
            canvas.setStrokeColor(colors.HexColor("#CAD5DD"))
            canvas.setLineWidth(.5)
            canvas.line(44, 35, letter[0] - 44, 35)
            canvas.setFillColor(MUTED)
            canvas.setFont("ReportSans", 7.6)
            canvas.drawString(44, 23, "Qingyuan Yu  |  STATS 607 Final Project  |  December 2026")
            canvas.drawRightString(letter[0] - 44, 23, str(doc.page))
            canvas.restoreState()

        doc = SimpleDocTemplate(str(output), pagesize=letter, rightMargin=44, leftMargin=44,
                                topMargin=37, bottomMargin=45,
                                title="Quadratic Network Learning Dynamics - STATS 607",
                                author="Qingyuan Yu")
        doc.build(story, onFirstPage=footer, onLaterPages=footer,
                  canvasmaker=lambda *args, **kwargs: Canvas(*args, **{**kwargs, "invariant": 1}))
    pages = len(PdfReader(output).pages)
    if not 1 <= pages <= 3:
        raise ValueError(f"Report has {pages} pages; the course requires one to three. Shorten the source.")
    return output, pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        output, pages = build_report(args.source, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {output} ({pages} pages)")


if __name__ == "__main__":
    main()
