"""Render the demo-document Markdown sources into PDFs.

ReportLab is used only by this one-off script and is NOT a project dependency.
Run it in an ephemeral environment so pyproject.toml / uv.lock stay unchanged:

    uv run --no-project --with reportlab python scripts/build_demo_documents.py

Supported Markdown subset: ``# title``, first paragraph (status line),
``## heading``, paragraphs, ``- bullets`` and ``1. numbered`` items.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = ROOT / "demo-documents" / "source"
OUTPUT_DIR = ROOT / "demo-documents"

NAVY = colors.HexColor("#16233B")
TEAL = colors.HexColor("#2C6E68")
INK = colors.HexColor("#25272B")
MUTED = colors.HexColor("#6B6F76")
RULE = colors.HexColor("#D9D4CA")
TINT = colors.HexColor("#EEF4F2")

STYLES = {
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=15.5, leading=20, textColor=NAVY, spaceAfter=6),
    "status": ParagraphStyle("status", fontName="Helvetica", fontSize=8.8, leading=12, textColor=TEAL),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.2, leading=16, textColor=NAVY, spaceBefore=11, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14.6, textColor=INK, spaceAfter=6, alignment=TA_LEFT),
    "item": ParagraphStyle("item", fontName="Helvetica", fontSize=10, leading=14.2, textColor=INK),
    "source": ParagraphStyle("source", fontName="Helvetica", fontSize=8.6, leading=12, textColor=MUTED),
}


class NumberedCanvas(pdf_canvas.Canvas):
    """Canvas that writes a running header and 'Page N of M' footer on every page."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_states = []

    def showPage(self):  # noqa: N802 (ReportLab API name)
        self._saved_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_states)
        for state in self._saved_states:
            self.__dict__.update(state)
            self._draw_furniture(total)
            super().showPage()
        super().save()

    def _draw_furniture(self, total: int) -> None:
        width, height = A4
        self.setStrokeColor(RULE)
        self.setLineWidth(0.6)
        self.line(22 * mm, height - 15 * mm, width - 22 * mm, height - 15 * mm)
        self.setFillColor(MUTED)
        self.setFont("Helvetica", 7.8)
        self.drawString(22 * mm, height - 12.5 * mm, "FieldSure AI - demonstration document, not official guidance")
        self.drawCentredString(width / 2, 11 * mm, f"Page {self._pageNumber} of {total}")


def inline(text: str) -> str:
    """Escape XML and convert **bold** to ReportLab markup."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))


def build_story(markdown: str) -> tuple[str, list]:
    lines = markdown.strip().splitlines()
    title = lines[0].lstrip("#").strip()
    story: list = [Paragraph(inline(title), STYLES["title"])]

    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines[1:]:
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(line.rstrip())
    if current:
        blocks.append(current)

    in_sources = False
    for position, block in enumerate(blocks):
        first = block[0].strip()
        if position == 0 and not first.startswith(("#", "-")):
            status = Table(
                [[Paragraph(inline(" ".join(block)), STYLES["status"])]],
                colWidths=[166 * mm],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), TINT),
                    ("LINEBEFORE", (0, 0), (0, -1), 2.2, TEAL),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]),
            )
            story.extend([status, Spacer(1, 4)])
            continue
        if first.startswith("## "):
            heading_text = first[3:].strip()
            in_sources = heading_text.lower() == "sources"
            heading = Paragraph(inline(heading_text), STYLES["h2"])
            rest = block[1:]
            if rest:
                story.append(KeepTogether([heading, *render_block(rest, in_sources)]))
            else:
                story.append(heading)
            continue
        story.extend(render_block(block, in_sources))
    return title, story


def render_block(block: list[str], in_sources: bool) -> list:
    item_style = STYLES["source"] if in_sources else STYLES["item"]
    if all(re.match(r"^\s*-\s+", line) for line in block):
        items = [ListItem(Paragraph(inline(re.sub(r"^\s*-\s+", "", line)), item_style), leftIndent=14) for line in block]
        return [ListFlowable(items, bulletType="bullet", start="•", leftIndent=14, bulletFontSize=8, spaceAfter=6)]
    if all(re.match(r"^\s*\d+\.\s+", line) for line in block):
        items = [ListItem(Paragraph(inline(re.sub(r"^\s*\d+\.\s+", "", line)), item_style), leftIndent=16) for line in block]
        return [ListFlowable(items, bulletType="1", bulletFormat="%s.", leftIndent=16, bulletFontSize=9.5, spaceAfter=6)]
    return [Paragraph(inline(" ".join(line.strip() for line in block)), STYLES["body"])]


def render(source: Path) -> Path:
    title, story = build_story(source.read_text(encoding="utf-8"))
    output = OUTPUT_DIR / f"{source.stem}.pdf"
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title=title,
        author="FieldSure AI demo materials",
        subject="Demonstration document for a public health RAG assistant (not official guidance)",
        creator="scripts/build_demo_documents.py",
    )
    doc.build(story, canvasmaker=NumberedCanvas)
    return output


def main() -> int:
    sources = sorted(SOURCE_DIR.glob("*.md"))
    if not sources:
        print(f"No Markdown sources found in {SOURCE_DIR}", file=sys.stderr)
        return 1
    for source in sources:
        print(f"Built {render(source).relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
