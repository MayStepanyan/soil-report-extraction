"""Checks before a file is parsed: size, real file type (from its first bytes) and limits."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from soil_report_extraction.ingest.errors import FileTooLarge, UnsupportedFileType

_MB = 1024 * 1024


class FileKind(StrEnum):
    PDF = "pdf"
    JPEG = "jpeg"
    PNG = "png"


@dataclass(frozen=True)
class IngestLimits:
    """Size, page and rendering limits."""

    max_file_bytes: int = 20 * _MB
    max_pages: int = 50
    max_image_pixels: int = 40_000_000
    max_image_side: int = 12_000
    min_image_side: int = 500
    render_max_side: int = 2000
    ocr_max_side: int = 4000
    min_words_per_pdf_page: int = 5


_SIGNATURES: tuple[tuple[bytes, FileKind], ...] = (
    (b"%PDF-", FileKind.PDF),
    (b"\xff\xd8\xff", FileKind.JPEG),
    (b"\x89PNG\r\n\x1a\n", FileKind.PNG),
)


def sniff_kind(head: bytes) -> FileKind:
    """The file type from its first bytes, whatever its name."""
    for signature, kind in _SIGNATURES:
        if head.startswith(signature):
            return kind
    raise UnsupportedFileType("Only PDF, JPEG and PNG files are supported.")


def check_size(size: int, limits: IngestLimits) -> None:
    if size == 0:
        raise UnsupportedFileType("The file is empty.")
    if size > limits.max_file_bytes:
        raise FileTooLarge(
            f"The file is {size / _MB:.1f} MB; the limit is {limits.max_file_bytes / _MB:.0f} MB."
        )


def check_bytes(data: bytes, limits: IngestLimits) -> FileKind:
    check_size(len(data), limits)
    return sniff_kind(data[:16])


def read_checked(path: Path, limits: IngestLimits) -> bytes:
    """Read a file only after its size is known to be within limits."""
    check_size(path.stat().st_size, limits)
    data = path.read_bytes()
    check_bytes(data, limits)
    return data
