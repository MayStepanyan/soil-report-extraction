"""Crops for the dashboard's zoom: a thin wrapper over `ingest.crop` for a run folder."""

from __future__ import annotations

from soil_report_extraction.ingest.crop import MAX_SIDE, CropError, PageRenderer
from soil_report_extraction.ingest.image import to_png
from soil_report_extraction.runs import RunDir

__all__ = ["CropError", "render_crop"]


def render_crop(
    run: RunDir, page: int, box: tuple[float, float, float, float], width: int
) -> bytes:
    """PNG of `box` (normalised, top-left origin, page as displayed) about `width` px wide."""
    source = run.path / "input.pdf"
    if not source.is_file():
        raise CropError("the run has no input file")
    with PageRenderer(source.read_bytes()) as renderer:
        return to_png(renderer.region(page, box, width=max(50, min(width, MAX_SIDE))))
