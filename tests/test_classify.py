import json
from pathlib import Path

import pymupdf
import pytest

from soil_report_extraction.classify import Verdict, classify_text
from soil_report_extraction.pipeline import run_bytes
from soil_report_extraction.runs import RunStore
from tests.test_extract import FakeClient, read_answer, segment_answer

FILLER = [" ".join(f"word{i}{j}" for j in range(8)) for i in range(5)]  # 40 words, fits the page


def pdf(*lines: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    for i, line in enumerate(lines):
        page.insert_text((60, 80 + 16 * i), line, fontsize=9)
    return document.tobytes()


SOIL_LINES = [
    "pH (water) 8,24",
    "Potassium K ppm 440",
    "Phosphorus P mg/kg 12",
    "CEC meq/100 g 11",
    *FILLER,
]
INVOICE_LINES = ["Invoice 2024-118", "Total due 1 250,00 EUR", *FILLER]
WATER_LINES = ["Nitrate mg/L 12", "Turbidity NTU 0,4", "Chloride mg/L 31", "pH 7,4", *FILLER]


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        (" ".join(SOIL_LINES), Verdict.SOIL),
        (" ".join(INVOICE_LINES), Verdict.NOT_SOIL),
        (" ".join(WATER_LINES), Verdict.UNSURE),  # pH appears in water reports too: ask the model
        ("pH 7 ppm", Verdict.UNSURE),  # too little text to decide
    ],
)
def test_rules(text: str, verdict: Verdict) -> None:
    assert classify_text(text).verdict is verdict


def test_rules_use_no_words_of_any_language() -> None:
    # the same report in another language scores the same: only units and symbols count
    italian = "Fosforo P ppm 12 Potassio K ppm 440 pH 8,24 " + " ".join(FILLER)
    english = "Phosphorus P ppm 12 Potassium K ppm 440 pH 8,24 " + " ".join(FILLER)
    assert classify_text(italian).soil_hits == classify_text(english).soil_hits


def run(data: bytes, client: FakeClient | None, tmp_path: Path) -> tuple[str, dict[str, object]]:
    result = run_bytes(data, "doc.pdf", client=client, store=RunStore(tmp_path))
    assert result.run is not None
    return result.status, result.run.read_json("classification.json")


def fake(segment: str) -> FakeClient:
    return FakeClient(json.dumps(read_answer()), segment=segment)


def test_rules_reject_without_any_model_call(tmp_path: Path) -> None:
    client = fake(json.dumps(segment_answer()))
    status, kind = run(pdf(*INVOICE_LINES), client, tmp_path)
    assert status == "rejected" and kind["decided_by"] == "rules" and client.requests == []


def test_segmentation_decides_and_lists_the_documents(tmp_path: Path) -> None:
    client = fake(json.dumps(segment_answer((1, 1, "water_report"))))
    status, kind = run(pdf(*WATER_LINES), client, tmp_path)
    assert status == "rejected" and kind["decided_by"] == "model"
    documents = kind["documents"]
    assert isinstance(documents, list) and documents[0]["document_type"] == "water_report"
    assert len(client.requests) == 1


def test_unreadable_segmentation_falls_back_to_one_soil_report(tmp_path: Path) -> None:
    client = fake("not json")
    status, kind = run(pdf(*SOIL_LINES), client, tmp_path)
    assert kind["decided_by"] == "default" and kind["is_soil"] is True
    assert (
        len(client.requests) == 4
    )  # segmentation, read, read again (2 values, many numbers), locate
    assert status in {"ok", "failed"}  # the canned extraction may not fit this page; it ran


def test_dry_run_uses_rules_only(tmp_path: Path) -> None:
    status, kind = run(pdf(*INVOICE_LINES), None, tmp_path)
    assert status == "rejected"
    status, kind = run(pdf(*WATER_LINES), None, tmp_path)
    assert status == "dry_run" and kind["decided_by"] == "default"
