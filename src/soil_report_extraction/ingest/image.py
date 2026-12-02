"""Images: PNG encoding of page renders, and JPEG/PNG uploads turned into a one-page PDF."""

from __future__ import annotations

import io
import warnings

import pymupdf
from PIL import Image, ImageOps

from soil_report_extraction.ingest.errors import (
    CorruptFile,
    ImageTooLarge,
    ImageTooSmall,
    UnsupportedFileType,
)
from soil_report_extraction.ingest.guard import FileKind, IngestLimits

DPI = 200  # page size of an image wrapped as a PDF
_PIL_FORMAT = {FileKind.JPEG: "JPEG", FileKind.PNG: "PNG"}


def to_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def check_dimensions(width: int, height: int, limits: IngestLimits) -> None:
    if width * height > limits.max_image_pixels or max(width, height) > limits.max_image_side:
        raise ImageTooLarge(
            f"The image is {width}x{height} px; the limit is "
            f"{limits.max_image_pixels / 1e6:.0f} MP and {limits.max_image_side} px per side."
        )
    if min(width, height) < limits.min_image_side:
        raise ImageTooSmall(
            f"The image is {width}x{height} px; at least {limits.min_image_side} px per side is "
            "needed to read it."
        )


def load_image(data: bytes, kind: FileKind, limits: IngestLimits) -> Image.Image:
    """An RGB image with EXIF orientation applied; dimensions are checked before decoding."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(data)) as probe:  # lazy: reads the header only
                if probe.format != _PIL_FORMAT.get(kind):
                    raise UnsupportedFileType("The file content does not match its type.")
                if getattr(probe, "n_frames", 1) > 1:
                    raise UnsupportedFileType("Animated or multi-frame images are not supported.")
                check_dimensions(probe.width, probe.height, limits)
                probe.verify()
            image = Image.open(io.BytesIO(data))
            image.load()
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
            raise ImageTooLarge("The image is too large to open safely.") from error
        except (OSError, SyntaxError, ValueError) as error:
            raise CorruptFile("The image is damaged or truncated.") from error
    return ImageOps.exif_transpose(image).convert("RGB")


def image_to_pdf(data: bytes, kind: FileKind, limits: IngestLimits) -> bytes:
    """One PDF page holding only the image, so it takes the scanned-PDF path."""
    picture = load_image(data, kind, limits)
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=92)
    document = pymupdf.open()
    page = document.new_page(width=picture.width * 72 / DPI, height=picture.height * 72 / DPI)
    page.insert_image(page.rect, stream=buffer.getvalue())
    document.set_metadata({})  # no dates or random file id: the same image gives the same sha256
    return document.tobytes(garbage=3, deflate=True, no_new_id=True)
