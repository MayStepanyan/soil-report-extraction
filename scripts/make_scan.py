"""Scanned reports for the validation set: PDFs whose only page is an image, no text layer.

uv run python scripts/make_scan.py from-image PHOTO.jpg OUT.pdf
uv run python scripts/make_scan.py from-pdf REPORT.pdf GOLD.json OUT.pdf OUT_GOLD.json

from-image wraps a photo as one page (gold boxes are normalised, so they carry over unchanged).
from-pdf renders a one-page PDF tilted, tinted, noisy and blurred, and moves its gold boxes.
"""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image, ImageFilter

ANGLE = 1.3  # degrees, counter-clockwise
DPI = 170


def rotate_box(box: list[float], angle: float, width: int, height: int) -> list[float]:
    """Envelope of the box after rotating the page about its centre (y points down)."""
    theta = math.radians(angle)
    xs, ys = [], []
    for x, y in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])):
        dx, dy = (x - 0.5) * width, (y - 0.5) * height
        xs.append(0.5 + (dx * math.cos(theta) + dy * math.sin(theta)) / width)
        ys.append(0.5 + (-dx * math.sin(theta) + dy * math.cos(theta)) / height)
    return [min(max(v, 0.0), 1.0) for v in (min(xs), min(ys), max(xs), max(ys))]


def move_boxes(node: Any, transform: Any) -> None:
    if isinstance(node, dict):
        box = node.get("bbox")
        if isinstance(box, list) and len(box) == 4:
            node["bbox"] = transform(box)
        for value in node.values():
            move_boxes(value, transform)
    elif isinstance(node, list):
        for value in node:
            move_boxes(value, transform)


def render(pdf: Path) -> Image.Image:
    document = pymupdf.open(pdf)
    if document.page_count != 1:
        raise SystemExit(f"{pdf} has {document.page_count} pages; one image is one page")
    pixmap = document[0].get_pixmap(dpi=DPI)
    page = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    page = page.rotate(ANGLE, resample=Image.Resampling.BICUBIC, fillcolor=(236, 232, 222))
    tint = Image.new("RGB", page.size, (250, 244, 228))
    page = Image.blend(page, tint, 0.12)
    noise = Image.effect_noise(page.size, 18).convert("RGB")
    page = Image.blend(page, noise, 0.07)
    return page.filter(ImageFilter.GaussianBlur(0.7))


def save_scan(jpeg: bytes, out: Path) -> None:
    """One PDF page exactly the size of the image (at DPI), holding only the image."""
    with Image.open(io.BytesIO(jpeg)) as image:
        width, height = image.size
    document = pymupdf.open()
    page = document.new_page(width=width * 72 / DPI, height=height * 72 / DPI)
    page.insert_image(page.rect, stream=jpeg)
    document.save(out, garbage=3, deflate=True)


def from_pdf(pdf: Path, gold: Path, out: Path, out_gold: Path) -> None:
    image = render(pdf)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=68)
    save_scan(buffer.getvalue(), out)
    record = json.loads(gold.read_text(encoding="utf-8"))
    move_boxes(record, lambda box: rotate_box(box, ANGLE, *image.size))
    out_gold.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    mode, *paths = sys.argv[1:]
    if mode == "from-image":
        save_scan(Path(paths[0]).read_bytes(), Path(paths[1]))
    elif mode == "from-pdf":
        from_pdf(*(Path(p) for p in paths[:4]))
    else:
        raise SystemExit(__doc__)
