"""The page index: every word on every page with an ID and a normalised box (0-1, top-left)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from soil_report_extraction.ingest.guard import FileKind
from soil_report_extraction.schema import BBox
from soil_report_extraction.schema.models import Frozen

TextSource = Literal["pdf_text", "ocr", "none"]


@dataclass(frozen=True)
class RawWord:
    """A word before layout: no ID yet."""

    text: str
    bbox: tuple[float, float, float, float]
    conf: float | None = None
    upright: bool = True  # False for vertical or upside-down text; it never joins a row


class Word(Frozen):
    """A word with its ID, normalised box and OCR confidence."""

    id: str
    text: str
    bbox: BBox
    line_id: str
    conf: float | None = None


class Line(Frozen):
    """Word IDs of one visual row."""

    id: str
    word_ids: tuple[str, ...]
    bbox: BBox


class Page(Frozen):
    """Words and lines of one page; `text_source` says where the words came from."""

    number: int
    width: float
    height: float
    text_source: TextSource
    words: tuple[Word, ...] = ()
    lines: tuple[Line, ...] = ()


class DocumentIndex(Frozen):
    """Every page's words; the locate step and the checks cite their IDs."""

    sha256: str
    kind: FileKind
    pages: tuple[Page, ...]


def words_by_id(index: DocumentIndex) -> dict[str, Word]:
    return {word.id: word for page in index.pages for word in page.words}


@dataclass(frozen=True)
class PageImage:
    page: int
    png: bytes
    width: int
    height: int


@dataclass(frozen=True)
class Ingested:
    """The page index and the rendered page images."""

    index: DocumentIndex
    images: tuple[PageImage, ...]
