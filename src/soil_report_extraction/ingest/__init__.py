"""PDF, JPEG or PNG → page index (words with IDs and boxes) + page images. Scanned pages and
images are OCR'd."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

from soil_report_extraction.ingest import image as image_io
from soil_report_extraction.ingest import pdf
from soil_report_extraction.ingest.errors import (
    CorruptFile,
    EncryptedPdf,
    FileTooLarge,
    ImageTooLarge,
    ImageTooSmall,
    IngestError,
    TooManyPages,
    UnsupportedFileType,
)
from soil_report_extraction.ingest.guard import FileKind, IngestLimits, check_bytes, read_checked
from soil_report_extraction.ingest.layout import build_page
from soil_report_extraction.ingest.models import (
    DocumentIndex,
    Ingested,
    Line,
    Page,
    PageImage,
    TextSource,
    Word,
    words_by_id,
)
from soil_report_extraction.ingest.ocr import OcrEngine, RapidOcr, TesseractOcr, default_ocr

__all__ = [
    "CorruptFile",
    "DocumentIndex",
    "EncryptedPdf",
    "FileKind",
    "FileTooLarge",
    "ImageTooLarge",
    "ImageTooSmall",
    "IngestError",
    "IngestLimits",
    "Ingested",
    "Line",
    "OcrEngine",
    "Page",
    "PageImage",
    "RapidOcr",
    "TesseractOcr",
    "default_ocr",
    "TooManyPages",
    "UnsupportedFileType",
    "as_pdf",
    "read_checked",
    "Word",
    "ingest_bytes",
    "ingest_path",
    "words_by_id",
]


def ingest_path(
    path: Path, *, limits: IngestLimits | None = None, ocr: OcrEngine | None = None
) -> Ingested:
    """Ingest a file from disk, checking its size before reading it."""
    limits = limits or IngestLimits()
    return ingest_bytes(read_checked(path, limits), limits=limits, ocr=ocr)


def as_pdf(data: bytes, limits: IngestLimits | None = None) -> bytes:
    """The upload as a PDF: PDFs unchanged, a JPEG or PNG as a one-page PDF."""
    limits = limits or IngestLimits()
    kind = check_bytes(data, limits)
    return data if kind is FileKind.PDF else image_io.image_to_pdf(data, kind, limits)


def ingest_bytes(
    data: bytes, *, limits: IngestLimits | None = None, ocr: OcrEngine | None = None
) -> Ingested:
    """Without an OCR engine, scanned pages get no words (`text_source="none"`)."""
    limits = limits or IngestLimits()
    data = as_pdf(data, limits)
    kind = FileKind.PDF
    sha256 = hashlib.sha256(data).hexdigest()
    pages, images = _ingest_pdf(data, limits, ocr)
    return Ingested(
        index=DocumentIndex(sha256=sha256, kind=kind, pages=tuple(pages)), images=tuple(images)
    )


MIN_CONFIRMED = 0.2  # clean layers score 0.3-0.96 against OCR, broken encodings about 0


def _ingest_pdf(
    data: bytes, limits: IngestLimits, ocr: OcrEngine | None
) -> tuple[list[Page], list[PageImage]]:
    pages: list[Page] = []
    images: list[PageImage] = []
    with pdf.open_pdf(data, limits) as document:
        for number, pdf_page in enumerate(document, start=1):
            words, garbled = pdf.clean_words(pdf.text_words(pdf_page))
            source: TextSource = "pdf_text"
            if len(words) < limits.min_words_per_pdf_page:
                if ocr is not None:
                    words = ocr.read(pdf.render(pdf_page, limits.ocr_max_side))
                    source = "ocr"
                elif not words:
                    source = "none"
            elif garbled and ocr is not None:
                read = ocr.read(pdf.render(pdf_page, limits.ocr_max_side))
                if pdf.confirmed(words, read) < MIN_CONFIRMED:
                    words, source = read, "ocr"
            rect = pdf_page.rect
            pages.append(build_page(number, words, rect.width, rect.height, source))
            rendered = pdf.render(pdf_page, limits.render_max_side)
            images.append(_page_image(number, rendered))
    return pages, images


def _page_image(number: int, picture: Image.Image) -> PageImage:
    return PageImage(
        page=number, png=image_io.to_png(picture), width=picture.width, height=picture.height
    )
