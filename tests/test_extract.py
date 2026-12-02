"""Extract layer, fully offline: a fake client stands in for the provider."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest

from soil_report_extraction.classify.segment import SYSTEM as SEGMENT_SYSTEM
from soil_report_extraction.cli import main
from soil_report_extraction.export import Canonical, SoilReportProposal
from soil_report_extraction.extract import (
    CachedClient,
    CallBudgetExceeded,
    ImagePart,
    LLMError,
    LLMRequest,
    LLMResponse,
    ResponseParseError,
    TextPart,
    parse_response,
)
from soil_report_extraction.extract.client import DEFAULT_MODEL
from soil_report_extraction.extract.extractor import _read, merge_drafts
from soil_report_extraction.extract.gemini import GeminiClient
from soil_report_extraction.extract.llm_schema import ReadReport, read_to_draft, response_schema
from soil_report_extraction.extract.prompt import (
    LOCATE_SYSTEM,
    ExtractionCall,
    build_locate_calls,
    build_read_calls,
    system_prompt,
)
from soil_report_extraction.extract.refine import search
from soil_report_extraction.ingest import ingest_bytes
from soil_report_extraction.pipeline import run_bytes
from soil_report_extraction.runs import RunStore
from soil_report_extraction.schema import (
    MeasurementDraft,
    Parameter,
    ReportDraft,
    SampleDraft,
    Status,
)


def report_pdf() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    for y, label, value in [(100, "pH (water)", "8,24"), (130, "Potassium ppm", "440")]:
        page.insert_text((72, y), label, fontsize=11)
        page.insert_text((300, y), value, fontsize=11)
    page.insert_text((400, 130), "150-250", fontsize=11)
    return document.tobytes()


def where(*numbers: int) -> dict[str, Any]:
    return {"word_ids": list(numbers)}


def read_answer() -> dict[str, Any]:
    """A read answer for report_pdf(). Words: pH (water) 8,24 / Potassium ppm 440 150-250."""
    measurement = {
        "sample_id": "S1",
        "method": None,
        "basis": "measured",
        "chemical_form": None,
    }
    return {
        "lab_name": None,
        "report_id": None,
        "report_date": None,
        "languages": ["en"],
        "samples": [
            {
                "sample_id": "S1",
                "printed": False,
                "depth_cm": None,
                "sampling_date": None,
                "field_or_plot": None,
            }
        ],
        "measurements": [
            {
                **measurement,
                "ref": "m1",
                "parameter": "ph",
                "raw_label": "pH (water)",
                "raw_value": "8,24",
                "raw_unit": None,
            },
            {
                **measurement,
                "ref": "m2",
                "parameter": "k_exchangeable",
                "raw_label": "Potassium",
                "raw_value": "440",
                "raw_unit": "ppm",
            },
        ],
        "interpretations": [
            {
                "kind": "target_range",
                "sample_id": "S1",
                "related_ref": "m2",
                "text": "150-250",
                "crop": None,
            }
        ],
        "notes": [],
    }


def locate_answer(**overrides: tuple[list[int], list[int]]) -> dict[str, Any]:
    """The locate answer for page 1 of report_pdf()."""
    found = {"m1": ([3], [1, 2]), "m2": ([6], [4]), "i1": ([7], []), **overrides}
    return {
        "items": [
            {"key": key, "value_word_ids": value, "label_word_ids": label}
            for key, (value, label) in found.items()
        ]
    }


def segment_answer(*documents: tuple[int, int, str]) -> dict[str, Any]:
    """A segmentation answer: (first page, last page, document type) per document."""
    found = documents or ((1, 50, "soil_lab_report"),)
    return {
        "documents": [
            {
                "first_page": first,
                "last_page": last,
                "document_type": kind,
                "lab_name": None,
                "report_id": None,
                "sample_ids": ["S1"],
                "table_header": None,
            }
            for first, last, kind in found
        ]
    }


@dataclass
class FakeClient:
    """Answers segmentation with `segment` (default: one soil report), locate calls with
    `locate` (default: locate_answer()), a read asked again with `retry` (default: `answer`) and every
    other call with `answer`."""

    answer: str
    provider: str = "fake"
    model: str = "fake-1"
    locate: str | None = None
    segment: str | None = None
    retry: str | None = None
    requests: list[LLMRequest] = field(default_factory=list)

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        text = self.answer
        if request.system == LOCATE_SYSTEM:
            text = self.locate if self.locate is not None else json.dumps(locate_answer())
        elif request.system == SEGMENT_SYSTEM:
            text = self.segment if self.segment is not None else json.dumps(segment_answer())
        elif self.retry is not None and getattr(request.parts[-1], "text", "").startswith(
            "A previous answer"
        ):
            text = self.retry
        return LLMResponse(text=text, model=self.model, input_tokens=100, output_tokens=50)


# schema and prompt


def test_response_schema_has_no_refs_or_titles() -> None:
    text = json.dumps(response_schema(ReadReport))
    assert "$ref" not in text and '"title"' not in text and "$defs" not in text
    assert "k_exchangeable" in text and "measured" in text


def test_prompts_are_ascii_english() -> None:
    # held-out languages must not leak into prompts
    assert system_prompt().isascii() and LOCATE_SYSTEM.isascii() and SEGMENT_SYSTEM.isascii()


def two_page_pdf() -> bytes:
    document = pymupdf.open()
    for lines in (["Report AR-1 Sample YZ-9", "pH (water) 8,24"], ["Potassium ppm 440"]):
        page = document.new_page(width=595, height=842)
        for i, line in enumerate(lines):
            page.insert_text((72, 100 + 20 * i), line, fontsize=11)
    return document.tobytes()


def test_read_calls_are_per_page_with_the_documents_context() -> None:
    from soil_report_extraction.extract.llm_schema import Segmentation, documents_by_page

    ingested = ingest_bytes(two_page_pdf())
    answer = segment_answer((1, 2, "soil_lab_report"))
    answer["documents"][0].update(report_id="AR-1", sample_ids=["YZ-9"])
    documents = documents_by_page(Segmentation.model_validate(answer), 2)
    first, second = build_read_calls(ingested, [1, 2], documents)
    assert (first.step, first.pages, second.pages) == ("read", (1,), (2,))
    texts = " ".join(p.text for p in second.request.parts if isinstance(p, TextPart))
    assert "Report id: AR-1" in texts and "Sample codes, in order: YZ-9" in texts
    assert "Potassium ppm 440" in texts and "pH (water)" not in texts and "[1]" not in texts
    assert any(isinstance(p, ImagePart) for p in second.request.parts)

    (fallback,) = build_read_calls(ingested, [2], {})  # no segmentation: page 1's first lines
    texts = " ".join(p.text for p in fallback.request.parts if isinstance(p, TextPart))
    assert "Context, first lines of page 1" in texts and "YZ-9" in texts


def test_pages_outside_every_document_join_the_nearest_one() -> None:
    from soil_report_extraction.extract.llm_schema import Segmentation, documents_by_page

    answer = Segmentation.model_validate(segment_answer((1, 2, "soil_lab_report"), (5, 6, "other")))
    kinds = {p: d.document_type.value for p, d in documents_by_page(answer, 6).items()}
    assert kinds == {
        1: "soil_lab_report",
        2: "soil_lab_report",
        3: "soil_lab_report",
        4: "other",
        5: "other",
        6: "other",
    }


def test_locate_calls_list_the_pages_items_with_numbered_words() -> None:
    ingested = ingest_bytes(report_pdf())
    (call,) = build_locate_calls(
        ingested, read_to_draft(ReadReport.model_validate(read_answer()), 1)
    )
    texts = " ".join(p.text for p in call.request.parts if isinstance(p, TextPart))
    assert call.step == "locate" and call.pages == (1,) and call.word_ids[3] == "p1_w3"
    assert "[3]8,24" in texts and 'm1: sample "S1", label "pH (water)", value "8,24"' in texts
    assert [i.key for i in call.items] == ["m1", "m2", "i1"]  # the sample has no page
    key = call.request.response_schema["properties"]["items"]["items"]["properties"]["key"]
    assert key["enum"] == ["m1", "m2", "i1"]
    assert any(isinstance(p, ImagePart) for p in call.request.parts)


# parsing


def test_parse_read_answer() -> None:
    draft = parse_response(json.dumps(read_answer()), 1)
    assert [m.parameter for m in draft.measurements] == [Parameter.PH, Parameter.K_EXCHANGEABLE]
    first = draft.measurements[0]
    assert (first.page, first.value.word_ids) == (1, ())
    assert draft.interpretations[0].related_ref == "m2"


@pytest.mark.parametrize("text", ["not json", '{"measurements": "nope"}'])
def test_bad_answers_raise(text: str) -> None:
    with pytest.raises(ResponseParseError):
        parse_response(text, 1)


# cache and budget


def test_cache_answers_repeat_requests_without_calls(tmp_path: Path) -> None:
    fake = FakeClient(json.dumps(read_answer()))
    (call,) = build_read_calls(ingest_bytes(report_pdf()), [1], {})
    request = call.request
    cached = CachedClient(tmp_path, fake, max_calls=1)
    first = cached.generate(request)
    second = cached.generate(request)
    assert len(fake.requests) == 1 and not first.cached and second.cached
    assert second.text == first.text


def test_without_a_cache_dir_every_call_is_live() -> None:
    fake = FakeClient("{}")
    request = LLMRequest(system="a", parts=(TextPart("x"),), response_schema={})
    client = CachedClient(None, fake, max_calls=2)
    assert not client.generate(request).cached and not client.generate(request).cached
    assert len(fake.requests) == 2


def test_call_budget_raises(tmp_path: Path) -> None:
    fake = FakeClient("{}")
    one = LLMRequest(system="a", parts=(TextPart("x"),), response_schema={})
    two = LLMRequest(system="b", parts=(TextPart("x"),), response_schema={})
    cached = CachedClient(tmp_path, fake, max_calls=1)
    cached.generate(one)
    with pytest.raises(CallBudgetExceeded):
        cached.generate(two)


# gemini adapter (no network: the SDK client is faked)


def test_gemini_adapter_builds_the_call_and_reads_usage() -> None:
    calls: list[dict[str, Any]] = []

    def generate_content(**kwargs: Any) -> Any:
        calls.append(kwargs)
        usage = SimpleNamespace(
            prompt_token_count=1200, candidates_token_count=300, thoughts_token_count=40
        )
        return SimpleNamespace(
            text='{"ok": true}',
            model_version="gemini-test-001",
            usage_metadata=usage,
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    fake_sdk = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    client = GeminiClient("gemini-test", client=fake_sdk)
    request = LLMRequest(
        system="sys",
        parts=(TextPart("hello"), ImagePart(b"\x89PNG fake", "image/png")),
        response_schema={"type": "object"},
    )
    response = client.generate(request)
    assert (response.text, response.input_tokens, response.output_tokens) == (
        '{"ok": true}',
        1200,
        340,
    )
    config = calls[0]["config"]
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == {"type": "object"}
    assert config.system_instruction == "sys"
    assert len(calls[0]["contents"][0].parts) == 2


def test_gemini_without_key_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from soil_report_extraction.extract import LLMError

    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiClient("gemini-test")


# pipeline and run store


def test_pipeline_end_to_end_writes_the_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    fake = FakeClient(json.dumps(read_answer()))
    result = run_bytes(report_pdf(), "lab report.pdf", client=fake, store=store)
    assert result.status == "ok" and result.extraction is not None and result.run is not None
    ph, k = result.extraction.measurements
    assert (ph.value, ph.status) == (8.24, Status.PROPOSED)
    assert ph.evidence.word_ids == ("p1_w3",) and ph.label_evidence is not None
    assert (k.value_in_unit, k.unit) == (440.0, "mg/kg")
    assert result.extraction.lab_interpretation[0].related_measurement_id == "m2"
    assert result.extraction.run.model == "fake:fake-1"

    run = result.run
    for name in [
        "meta.json",
        "input.pdf",
        "pages/p1.png",
        "words.json",
        "prompt.txt",
        "response.json",
        "draft.json",
        "extraction.json",
    ]:
        assert run.has(name), name
    meta = run.read_json("meta.json")
    assert meta["status"] == "ok" and meta["counts"]["measurements"] == 2
    assert meta["classification"]["decided_by"] == "model"
    assert [r["step"] for r in run.read_json("response.json")] == ["read", "locate"]
    assert "(locate, page 1)" in (run.path / "prompt.txt").read_text()
    assert store.list()[0].run_id == run.run_id
    assert store.get(run.run_id) is not None
    assert store.get("../etc") is None


def test_dry_run_makes_no_call_but_writes_the_prompt(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    result = run_bytes(report_pdf(), "r.pdf", client=None, store=store)
    assert result.status == "dry_run" and result.run is not None
    assert result.run.has("prompt.txt") and not result.run.has("response.json")


def test_bad_model_answer_is_a_failed_run_not_a_crash(tmp_path: Path) -> None:
    result = run_bytes(
        report_pdf(),
        "r.pdf",
        client=FakeClient("oops"),
        store=RunStore(tmp_path),
    )
    assert result.status == "failed" and result.run is not None
    assert result.run.read_json("meta.json")["error"]


def test_rejected_file_makes_no_run(tmp_path: Path) -> None:
    result = run_bytes(b"GIF89a", "x.gif", client=None, store=RunStore(tmp_path))
    assert result.status == "rejected" and result.run is None and not list(tmp_path.iterdir())


def test_cli_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = tmp_path / "r.pdf"
    report.write_bytes(report_pdf())
    code = main(["extract", str(report), "--dry-run", "--runs-dir", str(tmp_path / "runs")])
    assert code == 0 and capsys.readouterr().out.startswith("dry_run")


def test_cli_defaults_to_the_small_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # no key: the default model's client is built and refuses before any call
    monkeypatch.setattr("soil_report_extraction.cli._load_dotenv", lambda: None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    report = tmp_path / "r.pdf"
    report.write_bytes(report_pdf())
    args = ["extract", str(report), "--runs-dir", str(tmp_path / "runs")]
    assert DEFAULT_MODEL == "anthropic:claude-haiku-5-5"
    assert main(args) == 2 and "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_gemini_client_uses_v1beta(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    seen: dict[str, Any] = {}

    class FakeGenaiClient:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(genai, "Client", FakeGenaiClient)
    GeminiClient("gemini-test", api_key="not-a-real-key")
    assert seen["http_options"].api_version == "v1beta"


def test_cited_words_are_fitted_to_the_value_read(tmp_path: Path) -> None:
    # the model cites the label with the value and only half of the label
    fake = FakeClient(
        json.dumps(read_answer()),
        locate=json.dumps(locate_answer(m1=([2, 3], [1]), m2=([6, 7], [4, 5]))),
    )
    result = run_bytes(report_pdf(), "r.pdf", client=fake)
    assert result.extraction is not None
    ph, k = result.extraction.measurements
    assert ph.evidence.word_ids == ("p1_w3",) and ph.status is Status.PROPOSED
    assert ph.label_evidence is not None and ph.label_evidence.word_ids == ("p1_w1", "p1_w2")
    assert k.evidence.word_ids == ("p1_w6",)


def test_values_a_page_could_not_locate_are_found_by_text(tmp_path: Path) -> None:
    fake = FakeClient(json.dumps(read_answer()), locate="not json")
    result = run_bytes(report_pdf(), "r.pdf", client=fake)
    assert result.status == "ok" and result.extraction is not None
    ph, k = result.extraction.measurements
    assert ph.evidence.word_ids == ("p1_w3",) and k.evidence.word_ids == ("p1_w6",)
    warnings = result.extraction.warnings
    assert any("values not located" in w for w in warnings)
    assert any("2 value(s) the model did not cite were found by text search" in w for w in warnings)


def test_text_search_needs_one_match_or_the_label_on_its_line() -> None:
    lines = [[("a", "pH"), ("b", "7.0")], [("c", "Ca"), ("d", "7.0")], [("e", "K"), ("f", "8,")]]
    assert search(lines, "7.0", "Ca") == ["d"]
    assert search(lines, "7.0", "Mg") == []
    assert search(lines, "8,", "") == ["f"]
    assert search(lines, "9", "pH") == []


def test_unknown_parameter_key_becomes_other_not_a_lost_page() -> None:
    answer = read_answer()
    answer["measurements"][1]["parameter"] = "cd_placeholder"
    draft = parse_response(json.dumps(answer), 1)
    assert [m.parameter for m in draft.measurements] == [Parameter.PH, Parameter.OTHER]
    assert any("cd_placeholder" in w for w in draft.warnings)


def test_a_page_without_words_is_read_but_flagged(tmp_path: Path) -> None:
    import io as _io

    from PIL import Image

    picture = _io.BytesIO()
    Image.new("RGB", (1200, 1600), "white").save(picture, format="PNG")
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)
    page.insert_image(page.rect, stream=picture.getvalue())
    fake = FakeClient(json.dumps(read_answer()))
    result = run_bytes(document.tobytes(), "scan.pdf", client=fake, ocr=None)
    assert result.status == "ok" and result.extraction is not None
    assert any("have no words" in w for w in result.extraction.warnings)
    assert not any(r.system == LOCATE_SYSTEM for r in fake.requests)


def test_segments_the_pdf_itself_then_reads_page_images(tmp_path: Path) -> None:
    from soil_report_extraction.extract import PdfPart

    pdf = report_pdf()
    gemini = FakeClient(json.dumps(read_answer()), provider="gemini")
    result = run_bytes(pdf, "r.pdf", client=gemini, store=RunStore(tmp_path))
    assert result.status == "ok" and result.run is not None
    segment, read, locate = gemini.requests
    assert segment.system == SEGMENT_SYSTEM
    assert [p.data for p in segment.parts if isinstance(p, PdfPart)] == [pdf]
    assert not any(isinstance(p, PdfPart) for p in read.parts)
    assert any(isinstance(p, ImagePart) for p in read.parts)
    assert locate.system == LOCATE_SYSTEM


def test_reports_in_one_file_are_read_per_page_and_merged(tmp_path: Path) -> None:
    document = pymupdf.open()
    for _ in range(4):
        page = document.new_page(width=595, height=842)
        for i, line in enumerate(["pH (water) 8,24", "Potassium ppm 440", "Phosphorus P mg/kg 12"]):
            page.insert_text((72, 100 + 20 * i), line, fontsize=11)
    segment = segment_answer((1, 2, "soil_lab_report"), (3, 3, "soil_lab_report"), (4, 4, "other"))
    segment["documents"][0]["report_id"] = "R1"
    segment["documents"][1]["report_id"] = "R2"
    fake = FakeClient(
        json.dumps(read_answer()), locate=json.dumps({"items": []}), segment=json.dumps(segment)
    )
    result = run_bytes(
        document.tobytes(),
        "r.pdf",
        client=fake,
        store=RunStore(tmp_path),
        concurrency=3,
    )
    assert result.status == "ok" and result.extraction is not None and result.run is not None
    assert result.usage is not None and result.usage["calls"] == 7  # segment, 3 reads, 3 locates
    steps = [(r["step"], r["pages"]) for r in result.run.read_json("response.json")]
    assert steps == [("read", [p]) for p in (1, 2, 3)] + [("locate", [p]) for p in (1, 2, 3)]
    extraction = result.extraction
    assert [s.sample_id for s in extraction.samples] == ["R1 / S1", "R2 / S1"]
    assert [m.evidence.page for m in extraction.measurements] == [1, 1, 2, 2, 3, 3]
    assert {i.related_measurement_id for i in extraction.lab_interpretation} == {"m2", "m4", "m6"}


def test_one_report_split_into_documents_per_sample_keeps_its_sample_codes(
    tmp_path: Path,
) -> None:
    document = pymupdf.open()
    for _ in range(2):
        document.new_page(width=595, height=842).insert_text((72, 100), "pH (water) 8,24")
    segment = segment_answer((1, 1, "soil_lab_report"), (2, 2, "soil_lab_report"))
    segment["documents"][0]["report_id"] = "R1"
    fake = FakeClient(
        json.dumps(read_answer()), locate=json.dumps({"items": []}), segment=json.dumps(segment)
    )
    result = run_bytes(document.tobytes(), "r.pdf", client=fake, store=RunStore(tmp_path))
    assert result.extraction is not None
    assert [s.sample_id for s in result.extraction.samples] == ["S1"]


def test_a_file_without_a_soil_report_is_rejected_by_the_segmentation(tmp_path: Path) -> None:
    fake = FakeClient(
        json.dumps(read_answer()), segment=json.dumps(segment_answer((1, 1, "water_report")))
    )
    result = run_bytes(report_pdf(), "r.pdf", client=fake)
    assert result.status == "rejected" and "water_report" in str(result.error)
    assert len(fake.requests) == 1


def test_gemini_network_failure_is_a_page_error_not_a_crash(tmp_path: Path) -> None:
    def generate_content(**kwargs: Any) -> Any:
        raise ConnectionError("[Errno -3] Temporary failure in name resolution")

    fake_sdk = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    client = GeminiClient("gemini-test", client=fake_sdk)
    request = LLMRequest(system="s", parts=(TextPart("x"),), response_schema={"type": "object"})
    with pytest.raises(LLMError, match="cannot reach Gemini.*name resolution"):
        client.generate(request)

    result = run_bytes(report_pdf(), "r.pdf", client=client)
    assert result.status == "failed" and "cannot reach Gemini" in str(result.error)


# merging pages


def _page(*samples: str) -> ReportDraft:
    return ReportDraft(
        samples=tuple(SampleDraft(sample_id=s) for s in samples),
        measurements=tuple(
            MeasurementDraft(
                ref=f"m{n}", sample_id=s, parameter=Parameter.PH, raw_label="pH", raw_value="6.8"
            )
            for n, s in enumerate(samples, 1)
        ),
    )


def test_short_sample_code_on_a_later_page_joins_its_sample() -> None:
    merged = merge_drafts([((1,), _page("N4: A6")), ((7,), _page("A6"))])
    assert [s.sample_id for s in merged.samples] == ["N4: A6"]
    assert {m.sample_id for m in merged.measurements} == {"N4: A6"}
    assert "sample 'A6' read as 'N4: A6'" in merged.warnings


def test_codes_printed_together_on_a_page_stay_apart() -> None:
    merged = merge_drafts([((1,), _page("12", "12 2")), ((2,), _page("12"))])
    assert [s.sample_id for s in merged.samples] == ["12", "12 2"]


def test_code_inside_two_longer_codes_stays_apart() -> None:
    merged = merge_drafts([((1,), _page("N4 A6", "N5 A6")), ((2,), _page("A6"))])
    assert [s.sample_id for s in merged.samples] == ["N4 A6", "N5 A6", "A6"]


def test_run_writes_the_backend_proposal(tmp_path: Path) -> None:
    fake = FakeClient(json.dumps(read_answer()), locate=json.dumps(locate_answer()))
    result = run_bytes(report_pdf(), "r.pdf", client=fake, store=RunStore(tmp_path))
    assert result.run is not None
    proposal = SoilReportProposal.model_validate_json(
        (result.run.path / "proposal.json").read_text()
    )
    ph, k = proposal.measurements
    assert (k.printed.value, k.value.number, k.canonical) == (
        "440",
        440.0,
        Canonical(number=440.0, unit="mg/kg"),
    )
    assert k.evidence.unit_bbox is not None and ph.evidence.unit_bbox is None
    assert proposal.document.pages[0].width > 0 and proposal.document.kind == "pdf"
    reasons = [r for m in proposal.measurements for r in m.review.reasons]
    assert all(r.severity in ("warn", "error") for r in reasons)


# reading a page again


def _one_read_call() -> ExtractionCall:
    (call,) = build_read_calls(ingest_bytes(report_pdf()), [1], {})
    return call


def _answer_with(n: int) -> str:
    answer = read_answer()
    answer["measurements"] = answer["measurements"][:n]
    return json.dumps(answer)


def test_lazy_page_is_read_again_and_the_fuller_answer_kept() -> None:
    fake = FakeClient(_answer_with(1), retry=_answer_with(2))
    first, second = _read(_one_read_call(), fake, numbers=30)
    note = fake.requests[1].parts[-1]
    assert isinstance(note, TextPart) and "prints 30 numbers" in note.text
    assert first.draft is None and first.error is None and first.response is not None
    assert second.draft is not None and len(second.draft.measurements) == 2
    assert any("read again" in w for w in second.draft.warnings)


def test_page_with_few_numbers_is_not_read_again() -> None:
    fake = FakeClient(_answer_with(1), retry=_answer_with(2))
    (only,) = _read(_one_read_call(), fake, numbers=5)
    assert len(fake.requests) == 1 and only.draft is not None


def test_unparseable_answer_is_read_again() -> None:
    fake = FakeClient("not json", retry=_answer_with(2))
    results = _read(_one_read_call(), fake, numbers=0)
    assert [r.error for r in results] == [None, None]
    assert results[1].draft is not None and len(results[1].draft.measurements) == 2


def test_page_failing_twice_reports_one_error() -> None:
    fake = FakeClient("not json", retry="still not json")
    results = _read(_one_read_call(), fake, numbers=0)
    assert len(fake.requests) == 2 and [r.error is not None for r in results] == [False, True]


def test_gemini_waits_out_a_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.genai import errors

    waits: list[float] = []
    monkeypatch.setattr("soil_report_extraction.extract.gemini.time.sleep", waits.append)
    answer = SimpleNamespace(
        candidates=[SimpleNamespace(finish_reason="STOP")],
        text="{}",
        usage_metadata=None,
        model_version="gemini-test",
    )
    calls = iter([errors.APIError(429, {"error": {"message": "Please retry in 3.2s."}}), answer])

    def generate_content(**_: Any) -> Any:
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    client = GeminiClient("gemini-test", client=fake)
    request = LLMRequest(system="s", parts=(TextPart("x"),), response_schema={})
    assert client.generate(request).text == "{}" and waits == [pytest.approx(4.2)]
