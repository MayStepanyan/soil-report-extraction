import json
from pathlib import Path

import pymupdf
import pytest

from soil_report_extraction.eval.annotation import AnnotationError, from_annotation
from soil_report_extraction.ingest import ingest_bytes


def _report() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    lines = [
        (60, "Lab Example Soil Lab  Report 2024-77  Date 09/04/2024"),
        (120, "Sample ID   pH   Olsen P   K"),
        (140, "A1   6.5   12   164"),
        (160, "A2   7.0   6   140"),
        (200, "Organic matter 2.00% (desirable 3.0)"),
        (220, "Notes: pH 6.5 is optimal"),
    ]
    for y, text in lines:
        page.insert_text((40, y), text, fontsize=10)
    data: bytes = doc.tobytes()
    return data


ANNOTATION = {
    "name": "real_test",
    "language": "en",
    "lab_name": {"raw": "Example Soil Lab", "page": 1},
    "report_id": {"raw": "2024-77", "page": 1},
    "report_date": {"raw": "09/04/2024", "page": 1, "value": "2024-04-09"},
    "samples": [{"id": "A1", "page": 1}, {"id": "A2", "page": 1}],
    "values": [
        ["A1", "ph", "pH", "6.5", None, 1, {"row": "A1"}],
        ["A2", "ph", "pH", "7.0", None, 1, {"row": "A2"}],
        ["A1", "p_available", "Olsen P", "12", "mg/kg", 1, {"row": "A1", "method": "Olsen"}],
        ["A2", "k_exchangeable", "K", "140", "mg/kg", 1, {"row": "A2"}],
        ["A1", "organic_matter", "Organic matter", "2.00", "%", 1],
    ],
}


def test_values_are_placed_on_their_rows_and_columns() -> None:
    index = ingest_bytes(_report()).index
    gold = from_annotation(ANNOTATION, index)
    by = {(m.sample_id, m.parameter.value): m for m in gold.measurements}
    a1, a2 = by[("A1", "ph")].evidence, by[("A2", "ph")].evidence
    assert a1.source_text == "6.5" and a2.source_text == "7.0" and a1.bbox[1] < a2.bbox[1]
    # the pH in the notes line is not the A1 result
    assert a1.bbox[1] < by[("A1", "organic_matter")].evidence.bbox[1]
    om = by[("A1", "organic_matter")]
    assert om.value == 2.0 and om.unit == "%" and om.evidence.source_text == "2.00%"
    assert by[("A1", "p_available")].method == "Olsen" and by[("A2", "k_exchangeable")].value == 140
    assert gold.report_date is not None and str(gold.report_date.value) == "2024-04-09"
    assert [s.sample_id for s in gold.samples] == ["A1", "A2"]


def test_every_unplaceable_row_is_reported_at_once() -> None:
    index = ingest_bytes(_report()).index
    bad = json.loads(json.dumps(ANNOTATION))
    bad["values"] += [["A1", "ph", "pH", "9.9", None, 1], ["A2", "ph", "pH", "7.0", None, 2]]
    with pytest.raises(AnnotationError) as error:
        from_annotation(bad, index)
    assert "'9.9'): not found on page 1" in str(error.value)
    assert "page 2 does not exist" in str(error.value)


def test_row_context_matches_whole_words() -> None:
    index = ingest_bytes(_report()).index
    tricky = {
        **ANNOTATION,
        "values": [["A2", "p_available", "Olsen P", "6", "mg/kg", 1, {"row": "A2 7.0"}]],
    }
    (m,) = from_annotation(tricky, index).measurements
    assert m.evidence.source_text == "6"  # in row A2, not the "6" of 6.5 or 164 in row A1


def test_shipped_annotations_are_well_formed() -> None:
    for path in sorted(Path("data/real/annotations").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["name"] == path.stem and data["url"].startswith("https://")
        assert data["values"] and all(len(row) in (6, 7) for row in data["values"])
