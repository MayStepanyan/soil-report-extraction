"""Group words into visual rows and number them in reading order.

Rows come from geometry, not the PDF's block order, so a label and its value printed as separate
blocks share a line.
"""

from __future__ import annotations

from collections.abc import Sequence

from soil_report_extraction.ingest.models import Line, Page, RawWord, TextSource, Word

ROW_OVERLAP = 0.5


def _vertical_overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Overlap of two vertical spans as a share of the shorter one."""
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    shortest = min(a[1] - a[0], b[1] - b[0])
    if shortest <= 0:
        return 1.0 if overlap >= 0 else 0.0
    return max(overlap, 0.0) / shortest


def group_rows(words: Sequence[RawWord]) -> list[list[RawWord]]:
    """Upright words form rows; each non-upright word (margin labels, rotated headers) is its own
    line, because its tall box would otherwise chain unrelated rows together."""
    rows = _upright_rows([w for w in words if w.upright])
    rows += [[w] for w in words if not w.upright]
    return sorted(rows, key=lambda row: (min(w.bbox[1] for w in row), min(w.bbox[0] for w in row)))


def _upright_rows(words: Sequence[RawWord]) -> list[list[RawWord]]:
    rows: list[list[RawWord]] = []
    bands: list[tuple[float, float]] = []
    for word in sorted(words, key=lambda w: ((w.bbox[1] + w.bbox[3]) / 2, w.bbox[0])):
        span = (word.bbox[1], word.bbox[3])
        if bands and _vertical_overlap(bands[-1], span) >= ROW_OVERLAP:
            rows[-1].append(word)
            top, bottom = bands[-1]
            bands[-1] = (min(top, span[0]), max(bottom, span[1]))
        else:
            rows.append([word])
            bands.append(span)
    return [sorted(row, key=lambda w: w.bbox[0]) for row in rows]


def union_bbox(
    boxes: Sequence[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def build_page(
    number: int,
    words: Sequence[RawWord],
    width: float,
    height: float,
    text_source: TextSource,
) -> Page:
    """A page with word and line IDs in reading order."""
    page_words: list[Word] = []
    lines: list[Line] = []
    for line_number, row in enumerate(group_rows(words), start=1):
        line_id = f"p{number}_l{line_number}"
        ids: list[str] = []
        for word in row:
            word_id = f"p{number}_w{len(page_words) + 1}"
            page_words.append(
                Word(id=word_id, text=word.text, bbox=word.bbox, line_id=line_id, conf=word.conf)
            )
            ids.append(word_id)
        lines.append(Line(id=line_id, word_ids=tuple(ids), bbox=union_bbox([w.bbox for w in row])))
    return Page(
        number=number,
        width=width,
        height=height,
        text_source=text_source,
        words=tuple(page_words),
        lines=tuple(lines),
    )
