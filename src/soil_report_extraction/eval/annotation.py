"""Gold from hand annotations of real reports.

An annotation names what is printed, not where: each value is written as its printed label,
printed value and page, and the boxes are found in the document's own words. Writing the text
and letting the tool find it keeps annotations short, reviewable and tied to the page.

Annotation file (JSON), one per report:

    {
      "name": "real_05_larca",
      "source": "parsed_examples/05_LARCA_FR_fr.pdf",
      "url": "https://...", "status": "Real report", "language": "fr",
      "lab_name": {"raw": "LABORATOIRE ...", "page": 1, "value": "LARCA"},
      "report_id": {"raw": "15037133", "page": 1},
      "report_date": {"raw": "02/04/2015", "page": 1, "value": "2015-04-02"},
      "samples": [{"id": "S1"}, {"id": "Field 1", "page": 1}],
      "values": [
        ["S1", "ph", "pH Eau", "7.0", null, 1],
        ["S1", "clay", "Argile", "4.2", "%", 1, {"basis": "measured", "nth": 1}]
      ]
    }

A value row is `[sample, parameter, printed label, printed value, printed unit, page]` with an
optional dict: `method`, `basis`, `form` (chemical form, e.g. K2O), `nth` (which match of the
label on the page, from 1, when the label is printed more than once), `row` (other words on the
value's line, to tell rows with the same label apart), `col` (header text to find instead of
the label) and `x` (the column's centre, 0-1, for tables whose headers cannot be found). A
sample id that is not printed (single-sample reports) is written as "S1" without a page.
Personal data (client, address, parcel) is never annotated.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from soil_report_extraction.ingest.models import DocumentIndex, Page, Word
from soil_report_extraction.schema import (
    Approach,
    Basis,
    Evidence,
    Located,
    Measurement,
    Parameter,
    ReportExtraction,
    RunInfo,
    Sample,
)
from soil_report_extraction.schema.fields import FIELDS
from soil_report_extraction.validate.numbers import NumberError, parse_number
from soil_report_extraction.validate.units import clean_unit, conversion_factor


class AnnotationError(ValueError):
    pass


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u2010", "-").replace("\u2011", "-")
    text = text.replace("\ufffd", "")  # broken glyphs some PDFs put in place of spaces
    return "".join(text.split()).casefold()


def _union(words: list[Word]) -> tuple[float, float, float, float]:
    return (
        min(w.bbox[0] for w in words),
        min(w.bbox[1] for w in words),
        max(w.bbox[2] for w in words),
        max(w.bbox[3] for w in words),
    )


@dataclass(frozen=True)
class _Span:
    words: list[Word]

    @property
    def box(self) -> tuple[float, float, float, float]:
        return _union(self.words)

    def evidence(self, page: int) -> Evidence:
        return Evidence(
            page=page,
            bbox=self.box,
            word_ids=tuple(w.id for w in self.words),
            source_text=" ".join(w.text for w in self.words),
        )


def _glued(word: str, target: str) -> bool:
    """`target` printed inside one word with only a unit or punctuation attached:
    "2.00" in "2.00%" or "22ppm", but "c" not in "customer"."""
    if word.startswith(target):
        rest = word[len(target) :]
    elif word.endswith(target):
        rest = word[: -len(target)]
    else:
        return False
    numeric = any(ch.isdigit() for ch in target)
    return not any(ch.isalnum() for ch in rest) or (
        numeric and not any(ch.isdigit() for ch in rest) and len(rest) <= 6
    )


def _find(page: Page, text: str) -> list[_Span]:
    """Runs of consecutive words on one line whose joined text equals `text` (spacing,
    case and dash variants ignored). Also matches a run inside a single word's start or end
    ("2.00" in "2.00%") so units glued to numbers do not hide them."""
    target = _norm(text)
    if not target:
        return []
    spans: list[_Span] = []
    for line in page.lines:
        words = [w for w in page.words if w.line_id == line.id]
        order = {wid: i for i, wid in enumerate(line.word_ids)}
        words.sort(key=lambda w: order.get(w.id, 0))
        for start in range(len(words)):
            joined = ""
            for end in range(start, len(words)):
                joined += _norm(words[end].text)
                if joined == target:
                    spans.append(_Span(words[start : end + 1]))
                    break
                if not target.startswith(joined):
                    if end == start and _glued(joined, target):
                        spans.append(_Span([words[start]]))
                    break
    return spans


def _row_lines(page: Page, row: str) -> set[str]:
    """Lines on which `row` is printed word for word ("6 7" is not "67")."""
    tokens = [_norm(t) for t in row.split()]
    found: set[str] = set()
    for line in page.lines:
        order = {wid: i for i, wid in enumerate(line.word_ids)}
        words = sorted((w for w in page.words if w.line_id == line.id), key=lambda w: order[w.id])
        texts = [_norm(w.text) for w in words]
        if any(texts[i : i + len(tokens)] == tokens for i in range(len(texts))):
            found.add(line.id)
    return found


def _closest(values: list[_Span], label: _Span) -> _Span:
    """The value right of the label on its row, else the nearest below it, else nearest."""
    lx0, ly0, lx1, ly1 = label.box
    lmid = (ly0 + ly1) / 2

    def cost(span: _Span) -> tuple[int, float]:
        x0, y0, x1, y1 = span.box
        mid = (y0 + y1) / 2
        same_row = abs(mid - lmid) <= max(ly1 - ly0, y1 - y0) * 0.7
        if same_row and x0 >= lx0:
            return (0, x0 - lx1)
        centre, lcentre = (x0 + x1) / 2, (lx0 + lx1) / 2
        if y0 >= ly0 and abs(centre - lcentre) < 0.08:  # a column under a header
            return (1, (y0 - ly1) + 3 * abs(centre - lcentre))
        return (2, abs(mid - lmid) + abs(x0 - lx1))

    return min(values, key=cost)


def _page(index: DocumentIndex, number: int) -> Page:
    for page in index.pages:
        if page.number == number:
            return page
    raise AnnotationError(f"page {number} does not exist ({len(index.pages)} pages)")


def _locate_text(index: DocumentIndex, page_no: int, text: str, what: str) -> Evidence:
    page = _page(index, page_no)
    spans = _find(page, text) or _find(page, text.replace("-", ""))  # "23130-0000" as 23130�0000
    if not spans:
        raise AnnotationError(f"{what}: {text!r} is not on page {page_no}")
    return spans[0].evidence(page_no)


def _located_date(
    index: DocumentIndex, item: dict[str, Any] | None, what: str
) -> Located[date] | None:
    if not item:
        return None
    evidence = _locate_text(index, item["page"], item["raw"], what) if "page" in item else None
    value = date.fromisoformat(item["value"]) if item.get("value") else None
    return Located[date](raw=item["raw"], value=value, evidence=evidence)


def _located_str(
    index: DocumentIndex, item: dict[str, Any] | None, what: str
) -> Located[str] | None:
    if not item:
        return None
    evidence = _locate_text(index, item["page"], item["raw"], what) if "page" in item else None
    return Located[str](raw=item["raw"], value=item.get("value", item["raw"]), evidence=evidence)


def _measurement(index: DocumentIndex, number: int, row: list[Any]) -> Measurement:
    sample_id, parameter, label, raw_value, raw_unit, page_no = row[:6]
    extra: dict[str, Any] = row[6] if len(row) > 6 else {}
    where = f"value {number} ({parameter} {raw_value!r})"
    page = _page(index, page_no)

    values = _find(page, raw_value)
    if extra.get("row"):
        values = [s for s in values if s.words[0].line_id in _row_lines(page, extra["row"])]
    if not values:
        raise AnnotationError(f"{where}: not found on page {page_no}")
    labels = _find(page, extra.get("col", label)) if label and "x" not in extra else []
    label_span: _Span | None = None
    if "x" in extra:  # a column with no findable header: nearest to its x position
        value_span = min(values, key=lambda s: abs((s.box[0] + s.box[2]) / 2 - extra["x"]))
    elif labels:
        nth = int(extra.get("nth", 1))
        if nth > len(labels):
            raise AnnotationError(f"{where}: label {label!r} is printed {len(labels)} time(s)")
        label_span = labels[nth - 1]
        value_span = _closest(values, label_span)
    elif len(values) == 1:
        value_span = values[0]
    else:
        raise AnnotationError(
            f"{where}: printed {len(values)} times on page {page_no} and the label {label!r} "
            "is not, so the value cannot be placed; add a findable label or `row`"
        )

    try:  # "97.7%": the unit printed on the number stays in raw_value, not in the parse
        parsed = parse_number(raw_value.removesuffix("%").strip() or raw_value)
        operator, value = parsed.operator, parsed.value
    except NumberError:
        operator, value = "=", None
    key = Parameter(parameter)
    spec = FIELDS.get(key)
    unit = value_in_unit = None
    if spec is not None and spec.canonical_unit is not None:
        factor = None
        if raw_unit:
            factor = conversion_factor(clean_unit(raw_unit), spec.canonical_unit)
        elif spec.canonical_unit == "pH":
            factor = 1.0
        if factor is not None:
            unit = spec.canonical_unit
            value_in_unit = value * factor if value is not None else None
    return Measurement(
        id=f"g{number}",
        sample_id=sample_id,
        parameter=key,
        raw_label=label or "",
        operator=operator,
        raw_value=raw_value,
        value=value,
        raw_unit=raw_unit,
        unit=unit,
        value_in_unit=value_in_unit,
        method=extra.get("method"),
        basis=Basis(extra.get("basis", "measured")),
        chemical_form=extra.get("form"),
        evidence=value_span.evidence(page_no),
        label_evidence=label_span.evidence(page_no) if label_span else None,
    )


def from_annotation(annotation: dict[str, Any], index: DocumentIndex) -> ReportExtraction:
    """Gold for one annotated report; raises AnnotationError naming every row that cannot be
    placed on the page, so all of them can be fixed in one pass."""
    problems: list[str] = []
    measurements: list[Measurement] = []
    for number, row in enumerate(annotation.get("values", []), start=1):
        try:
            measurements.append(_measurement(index, number, row))
        except (AnnotationError, ValueError) as error:
            problems.append(str(error))
    samples: list[Sample] = []
    for item in annotation.get("samples", []):
        try:
            evidence = None
            if "page" in item:
                spans = _find(_page(index, item["page"]), item["id"])
                if item.get("row"):
                    lines = _row_lines(_page(index, item["page"]), item["row"])
                    spans = [x for x in spans if x.words[0].line_id in lines]
                if not spans:
                    raise AnnotationError(f"sample {item['id']!r} is not on page {item['page']}")
                evidence = spans[0].evidence(item["page"])
            samples.append(
                Sample(
                    sample_id=item["id"],
                    evidence=evidence,
                    sampling_date=_located_date(index, item.get("date"), "date"),
                )
            )
        except AnnotationError as error:
            problems.append(str(error))
    try:
        lab = _located_str(index, annotation.get("lab_name"), "lab_name")
        report_id = _located_str(index, annotation.get("report_id"), "report_id")
        report_date = _located_date(index, annotation.get("report_date"), "report_date")
    except AnnotationError as error:
        problems.append(str(error))
        lab = report_id = report_date = None
    if problems:
        raise AnnotationError(f"{annotation.get('name')}:\n  " + "\n  ".join(problems))
    return ReportExtraction(
        run=RunInfo(approach=Approach.GOLD, model="annotation"),
        lab_name=lab,
        report_id=report_id,
        report_date=report_date,
        languages=(annotation["language"],) if annotation.get("language") else (),
        samples=tuple(samples),
        measurements=tuple(measurements),
    )


def load_annotation(path: Path) -> dict[str, Any]:
    """Read an annotation file and check its required keys."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("name", path.stem)
    return data
