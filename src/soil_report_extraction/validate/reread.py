"""Independent re-read of each value: Tesseract on a high-resolution crop of its box."""

from __future__ import annotations

from collections.abc import Callable

from soil_report_extraction.ingest.crop import CropError, PageRenderer
from soil_report_extraction.schema import BBox

ValueReader = Callable[[int, BBox], str | None]

TEXT_HEIGHT_PX = 64  # Tesseract reads best around 30-60 px glyphs
PAD_X, PAD_Y = 0.004, 0.002
_CONFIG = "--psm 7 -c tessedit_char_whitelist=0123456789.,<>=-"


def tesseract_reader(renderer: PageRenderer) -> ValueReader | None:
    """A reader backed by Tesseract, or None when it is not installed (the check is skipped)."""
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
    except Exception:  # not installed, or the binary is missing
        return None

    def read(page: int, box: BBox) -> str | None:
        x1, y1, x2, y2 = box
        padded = (
            max(0.0, x1 - PAD_X),
            max(0.0, y1 - PAD_Y),
            min(1.0, x2 + PAD_X),
            min(1.0, y2 + PAD_Y),
        )
        try:
            image = renderer.region(page, padded, height=TEXT_HEIGHT_PX)
        except CropError:
            return None
        text = pytesseract.image_to_string(image.convert("L"), config=_CONFIG)
        return " ".join(str(text).split()) or None

    return read
