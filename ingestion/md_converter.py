"""
ingestion/md_converter.py — Convert various file formats → Markdown before ingestion.

Supported formats:
    .pdf  → text via pdfplumber
    .docx → text via python-docx
    .html → text via BeautifulSoup
    .txt  → pass-through
    .md   → pass-through
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


# ── Optional heavy imports (graceful fallback) ────────────────────────────────
try:
    import pdfplumber  # type: ignore
    _PDF_OK = True
except ImportError:
    _PDF_OK = False

try:
    from docx import Document as DocxDocument  # type: ignore
    _DOCX_OK = True
except ImportError:
    _DOCX_OK = False

try:
    from bs4 import BeautifulSoup  # type: ignore
    _BS4_OK = True
except ImportError:
    _BS4_OK = False


# ── Public API ────────────────────────────────────────────────────────────────

def convert_to_markdown(file_path: str | Path) -> Optional[str]:
    """
    Convert a file at *file_path* to Markdown text.

    Returns
    -------
    str   — Markdown-formatted text content.
    None  — if the format is unsupported or conversion fails.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    converters = {
        ".pdf":  _pdf_to_markdown,
        ".docx": _docx_to_markdown,
        ".html": _html_to_markdown,
        ".htm":  _html_to_markdown,
        ".txt":  _txt_to_markdown,
        ".md":   _passthrough,
    }

    converter = converters.get(suffix)
    if converter is None:
        print(f"[md_converter] Unsupported format: {suffix}")
        return None

    try:
        return converter(path)
    except Exception as exc:
        print(f"[md_converter] Error converting {path.name}: {exc}")
        return None


# ── Private converters ────────────────────────────────────────────────────────

def _pdf_to_markdown(path: Path) -> str:
    if not _PDF_OK:
        raise ImportError("pdfplumber is not installed. Run: pip install pdfplumber")
    lines: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            lines.append(f"## Page {page_num}\n\n{text.strip()}")
    return "\n\n---\n\n".join(lines)


def _docx_to_markdown(path: Path) -> str:
    if not _DOCX_OK:
        raise ImportError("python-docx is not installed. Run: pip install python-docx")
    doc = DocxDocument(str(path))
    md_lines: list[str] = []
    for para in doc.paragraphs:
        style = para.style
        style_name = style.name.lower() if style is not None and style.name else ""
        text = para.text.strip()
        if not text:
            continue
        if "heading 1" in style_name:
            md_lines.append(f"# {text}")
        elif "heading 2" in style_name:
            md_lines.append(f"## {text}")
        elif "heading 3" in style_name:
            md_lines.append(f"### {text}")
        else:
            md_lines.append(text)
    return "\n\n".join(md_lines)


def _html_to_markdown(path: Path) -> str:
    if not _BS4_OK:
        raise ImportError("beautifulsoup4 is not installed. Run: pip install beautifulsoup4")
    html = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(html, "html.parser")
    # Remove scripts and styles
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # Collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _txt_to_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _passthrough(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")
