"""Генерация примеров корпоративных документов в форматах PDF и DOCX.

Исходники лежат в /data/src (markdown). На выходе в /data/docs получаем
смесь форматов, как в реальной компании: часть регламентов в PDF,
часть в DOCX, часть в Markdown. Именно эту папку читает ingest.py.
"""

import os
import shutil

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

SRC_DIR = os.environ.get("SRC_DIR", "/data/src")
OUT_DIR = os.environ.get("OUT_DIR", "/data/docs")

# Какой исходник в какой формат конвертируем
TARGETS = {
    "reglament_otpuska.md": "pdf",
    "politika_ib.md": "pdf",
    "reglament_komandirovok.md": "docx",
    "reglament_oborudovaniya.md": "docx",
    "instrukciya_vpn.md": "md",
    "reglament_onbordinga.md": "md",
}

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def parse_md(text):
    """Разбираем markdown на блоки (заголовок/абзац)."""
    blocks, buf = [], []
    for line in text.splitlines():
        line = line.rstrip()
        if not line.strip():
            if buf:
                blocks.append(("p", " ".join(buf)))
                buf = []
        elif line.startswith("#"):
            if buf:
                blocks.append(("p", " ".join(buf)))
                buf = []
            level = len(line) - len(line.lstrip("#"))
            blocks.append((f"h{level}", line.lstrip("# ").strip()))
        else:
            buf.append(line.strip())
    if buf:
        blocks.append(("p", " ".join(buf)))
    return blocks


def md_to_pdf(md_path, pdf_path):
    pdfmetrics.registerFont(TTFont("DejaVu", FONT_PATH))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", FONT_BOLD_PATH))
    with open(md_path, encoding="utf-8") as f:
        blocks = parse_md(f.read())

    c = canvas.Canvas(pdf_path, pagesize=A4)
    width, height = A4
    left, top, bottom = 20 * mm, height - 20 * mm, 20 * mm
    y = top

    def new_page():
        nonlocal y
        c.showPage()
        y = top

    def draw_wrapped(text, font, size, leading):
        nonlocal y
        c.setFont(font, size)
        words = text.split()
        line = ""
        for word in words:
            candidate = (line + " " + word).strip()
            if c.stringWidth(candidate, font, size) > width - 40 * mm:
                if y < bottom:
                    new_page()
                    c.setFont(font, size)
                c.drawString(left, y, line)
                y -= leading
                line = word
            else:
                line = candidate
        if line:
            if y < bottom:
                new_page()
                c.setFont(font, size)
            c.drawString(left, y, line)
            y -= leading

    for kind, text in blocks:
        if kind == "h1":
            y -= 4 * mm
            draw_wrapped(text, "DejaVu-Bold", 16, 9 * mm)
            y -= 2 * mm
        elif kind == "h2":
            y -= 3 * mm
            draw_wrapped(text, "DejaVu-Bold", 12, 7 * mm)
            y -= 1 * mm
        else:
            draw_wrapped(text, "DejaVu", 10, 5.5 * mm)
            y -= 2 * mm
    c.save()


def md_to_docx(md_path, docx_path):
    with open(md_path, encoding="utf-8") as f:
        blocks = parse_md(f.read())
    doc = Document()
    for kind, text in blocks:
        if kind == "h1":
            doc.add_heading(text, level=1)
        elif kind == "h2":
            doc.add_heading(text, level=2)
        else:
            doc.add_paragraph(text)
    doc.save(docx_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, fmt in TARGETS.items():
        src = os.path.join(SRC_DIR, name)
        base = os.path.splitext(name)[0]
        if fmt == "md":
            dst = os.path.join(OUT_DIR, name)
            shutil.copyfile(src, dst)
        elif fmt == "pdf":
            dst = os.path.join(OUT_DIR, base + ".pdf")
            md_to_pdf(src, dst)
        elif fmt == "docx":
            dst = os.path.join(OUT_DIR, base + ".docx")
            md_to_docx(src, dst)
        print(f"  создан {dst}")
    print(f"Готово: документы в {OUT_DIR}")


if __name__ == "__main__":
    main()
