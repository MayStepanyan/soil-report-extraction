"""PDF pages: words from the text layer, page renders, and OCR for pages without text."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

import pymupdf
from PIL import Image

from soil_report_extraction.ingest.errors import CorruptFile, EncryptedPdf, TooManyPages
from soil_report_extraction.ingest.guard import IngestLimits
from soil_report_extraction.ingest.models import RawWord


def open_pdf(data: bytes, limits: IngestLimits) -> pymupdf.Document:
    """Open the PDF or raise an `IngestError` the uploader can read."""
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError) as error:  # pymupdf.FileDataError is a RuntimeError
        raise CorruptFile("The PDF is damaged and cannot be opened.") from error
    if document.needs_pass:
        document.close()
        raise EncryptedPdf("The PDF is password protected.")
    if document.page_count == 0:
        document.close()
        raise CorruptFile("The PDF has no pages.")
    if document.page_count > limits.max_pages:
        count = document.page_count
        document.close()
        raise TooManyPages(f"The PDF has {count} pages; the limit is {limits.max_pages}.")
    return document


def text_words(page: pymupdf.Page) -> list[RawWord]:
    """Words of the text layer, in the coordinates of the page as displayed (rotation applied)."""
    textpage = page.get_textpage()
    matrix = page.rotation_matrix
    upright_lines = _upright_lines(page, textpage, matrix)
    rect = page.rect
    words: list[RawWord] = []
    for x0, y0, x1, y1, text, block_no, line_no, _ in page.get_text("words", textpage=textpage):
        if not text.strip():
            continue
        box = pymupdf.Rect(x0, y0, x1, y1) * matrix
        box.normalize()
        clipped = (
            min(max((box.x0 - rect.x0) / rect.width, 0.0), 1.0),
            min(max((box.y0 - rect.y0) / rect.height, 0.0), 1.0),
            min(max((box.x1 - rect.x0) / rect.width, 0.0), 1.0),
            min(max((box.y1 - rect.y0) / rect.height, 0.0), 1.0),
        )
        upright = upright_lines.get((block_no, line_no), True)
        words.append(RawWord(text=text.strip(), bbox=clipped, upright=upright))
    return words


def _space_like(char: str) -> bool:
    return char == "\ufffd" or char.isspace() or unicodedata.category(char) in ("Cc", "Cf", "Co")


def clean_words(words: Sequence[RawWord]) -> tuple[list[RawWord], bool]:
    """Split words at broken glyphs some fonts print for spaces and hyphens ("SOIL�TEST").
    Each piece gets the share of the box its characters take. Also says whether any were found."""
    cleaned: list[RawWord] = []
    found = False
    for word in words:
        if not any(_space_like(c) for c in word.text):
            cleaned.append(word)
            continue
        found = True
        x0, y0, x1, y1 = word.bbox
        step = (x1 - x0) / len(word.text)
        for piece in re.finditer(
            r"[^\s\ufffd\x00-\x1f\x7f-\x9f\u200b-\u200f\ue000-\uf8ff]+", word.text
        ):
            box = (x0 + step * piece.start(), y0, x0 + step * piece.end(), y1)
            cleaned.append(
                RawWord(text=piece.group(), bbox=box, conf=word.conf, upright=word.upright)
            )
    return cleaned, found


def _tokens(words: Sequence[RawWord]) -> set[str]:
    return {t for w in words if len(t := re.sub(r"\W", "", w.text).casefold()) >= 2}


def confirmed(text_layer: Sequence[RawWord], ocr: Sequence[RawWord]) -> float:
    """Share of the text layer's words that OCR reads too. Low only when the text layer is wrong:
    OCR noise costs a good layer some, a broken encoding nearly all."""
    tokens = _tokens(text_layer)
    return len(tokens & _tokens(ocr)) / len(tokens) if tokens else 1.0


def _upright_lines(
    page: pymupdf.Page, textpage: pymupdf.TextPage, matrix: pymupdf.Matrix
) -> dict[tuple[int, int], bool]:
    """Whether each text line reads left to right on the displayed page."""
    result: dict[tuple[int, int], bool] = {}
    for block in page.get_text("dict", textpage=textpage)["blocks"]:
        for line_no, line in enumerate(block.get("lines", ())):
            dx, dy = line["dir"]
            shown_dx = dx * matrix.a + dy * matrix.c
            shown_dy = dx * matrix.b + dy * matrix.d
            result[(block["number"], line_no)] = shown_dx > 0.9 and abs(shown_dy) < 0.1
    return result


def render(page: pymupdf.Page, max_side: int) -> Image.Image:
    """Render the page so its longest side is `max_side` px, whatever the page size in points."""
    zoom = max_side / max(page.rect.width, page.rect.height)
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
