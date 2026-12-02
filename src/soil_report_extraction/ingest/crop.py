"""High-resolution crops of a page region, re-rendered from the PDF at the zoom the crop needs
(small print stays sharp). Boxes are normalised, top-left origin, page as displayed. Used by the
dashboard zoom and by the value re-read in validate.
"""

from __future__ import annotations

from types import TracebackType

import pymupdf
from PIL import Image

MAX_ZOOM = 8.0
MAX_SIDE = 2400

Box = tuple[float, float, float, float]


class CropError(ValueError):
    pass


def check_box(box: Box) -> None:
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise CropError(f"box must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, got {box}")


class PageRenderer:
    """Opens the file once; renders any number of regions. Use as a context manager."""

    def __init__(self, data: bytes) -> None:
        self._pdf = pymupdf.open(stream=data, filetype="pdf")

    def __enter__(self) -> PageRenderer:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._pdf.close()

    def region(
        self, page: int, box: Box, *, width: int | None = None, height: int | None = None
    ) -> Image.Image:
        """The region scaled to `width` (or `height`) pixels, within the zoom and size caps."""
        check_box(box)
        x1, y1, x2, y2 = box
        if not 1 <= page <= self._pdf.page_count:
            raise CropError(f"no page {page}")
        pdf_page = self._pdf[page - 1]
        r = pdf_page.rect
        # clip in displayed coordinates: correct for rotated pages too (see tests)
        clip = pymupdf.Rect(
            r.x0 + x1 * r.width, r.y0 + y1 * r.height, r.x0 + x2 * r.width, r.y0 + y2 * r.height
        )
        zoom = _scale(clip.width, clip.height, width, height)
        pixmap = pdf_page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def _scale(w: float, h: float, width: int | None, height: int | None) -> float:
    wanted = width / w if width else (height / h if height else 1.0)
    return max(min(wanted, MAX_ZOOM, MAX_SIDE / w, MAX_SIDE / h), 0.01)
