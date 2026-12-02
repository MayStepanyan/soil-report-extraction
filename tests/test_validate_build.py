"""End-to-end assembly on a small AGRI-like page: label + value on one row, unit in the label."""

import shutil
from collections.abc import Sequence

import pytest

from soil_report_extraction.ingest import DocumentIndex, FileKind
from soil_report_extraction.ingest.layout import build_page
from soil_report_extraction.ingest.models import RawWord
from soil_report_extraction.schema import (
    Approach,
    Basis,
    Grounding,
    InterpretationDraft,
    Measurement,
    MeasurementDraft,
    MetadataDraft,
    Parameter,
    ReportDraft,
    ReportExtraction,
    RunInfo,
    SampleDraft,
    Severity,
    Status,
)
from soil_report_extraction.validate import Rule, assemble

ROW = 0.03


def row(y: float, *cells: tuple[float, str], conf: float | None = None) -> list[RawWord]:
    return [RawWord(text, (x, y, x + 0.05, y + ROW), conf) for x, text in cells]


# p1_w1..: built in reading order by build_page
WORDS = [
    *row(0.05, (0.1, "IT30415"), (0.5, "10/02/2022")),  # w1 w2
    *row(0.10, (0.1, "pH"), (0.15, "(Acqua)"), (0.6, "8,24")),  # w3 w4 w5
    *row(0.15, (0.1, "Sabbia"), (0.15, "%"), (0.6, "51,0")),  # w6 w7 w8
    *row(0.20, (0.1, "Limo"), (0.15, "%"), (0.6, "34,0")),  # w9 w10 w11
    *row(0.25, (0.1, "Argilla"), (0.15, "%"), (0.6, "15,0")),  # w12 w13 w14
    *row(0.30, (0.1, "Potassio"), (0.15, "ppm"), (0.6, "440"), (0.8, "150-250")),  # w15-18
    *row(0.35, (0.1, "Ferro"), (0.15, "ppm"), (0.6, "3,8"), conf=0.4),  # w19 w20 w21
]
TEXT = {n: w.text for n, w in enumerate(WORDS, start=1)}
INDEX = DocumentIndex(
    sha256="x", kind=FileKind.PDF, pages=(build_page(1, WORDS, 595, 842, "pdf_text"),)
)
RUN = RunInfo(approach=Approach.READ_LOCATE, model="test")


def ids(*numbers: int) -> Grounding:
    return Grounding(word_ids=tuple(f"p1_w{n}" for n in numbers))


def measurement(
    ref: str,
    parameter: Parameter,
    raw_value: str,
    value: Sequence[int],
    label: Sequence[int],
    raw_unit: str | None = None,
    box: Grounding | None = None,
    **extra: object,
) -> MeasurementDraft:
    return MeasurementDraft.model_validate(
        {
            "ref": ref,
            "sample_id": "S1",
            "parameter": parameter,
            "raw_label": " ".join(TEXT[n] for n in label) or "label",
            "raw_value": raw_value,
            "raw_unit": raw_unit,
            "value": box or ids(*value),
            "label": ids(*label),
            **extra,
        }
    )


GOOD = [
    measurement("ph", Parameter.PH, "8,24", [5], [3, 4]),
    measurement("sand", Parameter.SAND, "51,0", [8], [6, 7], "%"),
    measurement("silt", Parameter.SILT, "34,0", [11], [9, 10], "%"),
    measurement("clay", Parameter.CLAY, "15,0", [14], [12, 13], "%"),
    measurement("k", Parameter.K_EXCHANGEABLE, "440", [17], [15, 16], "ppm"),
]


def run(measurements: Sequence[MeasurementDraft], **extra: object) -> ReportExtraction:
    draft = ReportDraft.model_validate(
        {
            "samples": [SampleDraft(sample_id="S1")],
            "measurements": list(measurements),
            **extra,
        }
    )
    return assemble(draft, INDEX, RUN)


def rules_of(m: Measurement) -> set[str]:
    return {c.rule for c in m.checks}


def by_ref(result: ReportExtraction, number: int) -> Measurement:
    return result.measurements[number - 1]


def test_clean_report_is_all_proposed() -> None:
    result = run(GOOD)
    assert [m.status for m in result.measurements] == [Status.PROPOSED] * 5
    ph = result.measurements[0]
    assert (ph.id, ph.value, ph.unit, ph.value_in_unit) == ("m1", 8.24, "pH", 8.24)
    assert ph.evidence.word_ids == ("p1_w5",)
    assert ph.evidence.source_text == "8,24"
    assert ph.label_evidence is not None and ph.label_evidence.word_ids == ("p1_w3", "p1_w4")
    k = result.measurements[4]
    assert (k.unit, k.value_in_unit) == ("mg/kg", 440.0)
    assert all(not m.checks for m in result.measurements)


def test_hallucinated_word_id_is_an_error() -> None:
    m = by_ref(run([measurement("ph", Parameter.PH, "8,24", [99], [3])]), 1)
    assert Rule.UNKNOWN_WORD_ID in rules_of(m)
    assert m.status is Status.NEEDS_REVIEW and m.confidence == 0.0


def test_altered_digits_are_an_error() -> None:
    m = by_ref(run([measurement("ph", Parameter.PH, "8,42", [5], [3, 4])]), 1)
    assert Rule.VALUE_TEXT_MISMATCH in rules_of(m)
    assert m.status is Status.NEEDS_REVIEW


def test_shifted_row_is_a_warning() -> None:
    # label of pH, value of the sand row
    m = by_ref(run([measurement("ph", Parameter.PH, "51,0", [8], [3, 4])]), 1)
    assert Rule.LABEL_VALUE_MISALIGNED in rules_of(m)


def test_physical_bounds_are_an_error() -> None:
    page = build_page(1, row(0.1, (0.1, "pH"), (0.6, "82,4")), 595, 842, "pdf_text")
    index = INDEX.model_copy(update={"pages": (page,)})
    draft = ReportDraft(
        samples=(SampleDraft(sample_id="S1"),),
        measurements=(measurement("ph", Parameter.PH, "82,4", [2], [1]),),
    )
    m = assemble(draft, index, RUN).measurements[0]
    assert Rule.OUT_OF_PHYSICAL_BOUNDS in rules_of(m)


def test_low_ocr_confidence_and_implausible_are_warnings() -> None:
    m = by_ref(run([measurement("fe", Parameter.FE_AVAILABLE, "3,8", [21], [19, 20], "ppm")]), 1)
    assert Rule.LOW_OCR_CONFIDENCE in rules_of(m)
    assert all(c.severity is Severity.WARN for c in m.checks)


def test_texture_sum_warns_on_all_three() -> None:
    sand, silt, clay = GOOD[1:4]
    assert not any(Rule.TEXTURE_SUM in rules_of(m) for m in run([sand, silt, clay]).measurements)

    sand_in_g_per_kg = sand.model_copy(update={"raw_unit": "g/kg"})  # 51 g/kg = 5.1 %
    result = run([sand_in_g_per_kg, silt, clay])
    assert all(Rule.TEXTURE_SUM in rules_of(m) for m in result.measurements)


def test_value_inside_a_target_range_is_advice_leakage() -> None:
    leaked = measurement("k", Parameter.K_EXCHANGEABLE, "150-250", [18], [15, 16], "ppm")
    advice = InterpretationDraft(kind="target_range", text="150-250", grounding=ids(18))
    m = by_ref(run([leaked], interpretations=[advice]), 1)
    assert {Rule.VALUE_IN_ADVICE, Rule.UNPARSEABLE} <= rules_of(m)


def test_interpretation_links_to_its_measurement() -> None:
    advice = InterpretationDraft(
        kind="target_range", text="150-250", related_ref="k", grounding=ids(18)
    )
    result = run(GOOD, interpretations=[advice])
    item = result.lab_interpretation[0]
    assert (item.id, item.related_measurement_id) == ("i1", "m5")
    assert item.evidence.word_ids == ("p1_w18",)


def test_duplicates_with_different_values_warn() -> None:
    twice = [GOOD[0], measurement("ph2", Parameter.PH, "51,0", [8], [6])]
    result = run(twice)
    assert all(Rule.DUPLICATE_VALUE in rules_of(m) for m in result.measurements)


def test_area_value_is_not_converted_and_flagged_when_concentration_exists() -> None:
    area = measurement(
        "k_area", Parameter.K_EXCHANGEABLE, "440", [17], [15], "kg/ha", basis=Basis.CALCULATED
    )
    result = run([GOOD[4], area])
    concentration, per_area = result.measurements
    assert per_area.unit is None and per_area.value == 440.0
    assert {Rule.AREA_BASED, Rule.AREA_WITH_CONCENTRATION} <= rules_of(per_area)
    assert Rule.AREA_WITH_CONCENTRATION not in rules_of(concentration)


def test_unknown_and_unconvertible_units_warn() -> None:
    unknown = measurement("k", Parameter.K_EXCHANGEABLE, "440", [17], [15], "furlongs")
    meq = measurement("k2", Parameter.K_EXCHANGEABLE, "440", [17], [15], "meq/100 g")
    first, second = run([unknown, meq]).measurements
    assert Rule.UNKNOWN_UNIT in rules_of(first)
    assert Rule.UNIT_MISMATCH in rules_of(second) and second.unit is None


def test_element_in_unit_becomes_chemical_form() -> None:
    m = by_ref(run([measurement("k", Parameter.K_EXCHANGEABLE, "440", [17], [15], "mg K/kg")]), 1)
    assert (m.chemical_form, m.unit, m.value_in_unit) == ("K", "mg/kg", 440.0)


def test_ungrounded_value_is_an_error_but_does_not_crash() -> None:
    m = by_ref(run([measurement("ph", Parameter.PH, "8,24", [], [])]), 1)
    assert Rule.UNGROUNDED in rules_of(m)
    assert m.evidence.bbox == (0.0, 0.0, 0.0, 0.0)


def test_unknown_sample_and_refs_become_warnings() -> None:
    stray = GOOD[0].model_copy(update={"sample_id": "S9"})
    advice = InterpretationDraft(kind="rating", text="high", related_ref="nope", grounding=ids(18))
    result = run([stray], interpretations=[advice])
    assert {s.sample_id for s in result.samples} == {"S1", "S9"}
    assert any("S9" in w for w in result.warnings)
    assert any("nope" in w for w in result.warnings)
    assert result.lab_interpretation[0].related_measurement_id is None


def test_metadata_dates_and_depth() -> None:
    result = run(
        GOOD,
        report_id=MetadataDraft(raw="IT30415", grounding=ids(1)),
        report_date=MetadataDraft(raw="10/02/2022", normalized="2022-02-10", grounding=ids(2)),
        samples=[
            SampleDraft(
                sample_id="S1",
                depth_cm=MetadataDraft(raw="45cm", normalized="0-45"),
                sampling_date=MetadataDraft(raw="10/02/2022", normalized="10/02/2022"),
            )
        ],
    )
    assert result.report_date is not None and str(result.report_date.value) == "2022-02-10"
    assert result.report_id is not None and result.report_id.evidence is not None
    sample = result.samples[0]
    assert sample.depth_cm is not None and sample.depth_cm.value is not None
    assert sample.depth_cm.value.bottom_cm == 45.0 and sample.depth_cm.evidence is None
    assert sample.sampling_date is not None and sample.sampling_date.value is None
    assert any("sampling date" in w for w in result.warnings)


@pytest.mark.parametrize("raw", ["n.d.", "< LOD"])
def test_not_a_number_warns(raw: str) -> None:
    page = build_page(1, row(0.1, (0.1, "B"), (0.6, raw)), 595, 842, "pdf_text")
    index = INDEX.model_copy(update={"pages": (page,)})
    draft = ReportDraft(
        samples=(SampleDraft(sample_id="S1"),),
        measurements=(measurement("b", Parameter.B_AVAILABLE, raw, [2], [1], "ppm"),),
    )
    m = assemble(draft, index, RUN).measurements[0]
    assert Rule.NOT_A_NUMBER in rules_of(m) and m.value is None


# confidence signals


def test_label_words_must_read_like_the_label() -> None:
    wrong_label = measurement("ph", Parameter.PH, "8,24", [5], [6, 7]).model_copy(
        update={"raw_label": "pH (Acqua)"}
    )
    m = run([wrong_label]).measurements[0]
    assert Rule.LABEL_TEXT_MISMATCH in rules_of(m)


def test_repeated_value_warns_on_the_repeat_without_lowering_it() -> None:
    header_copy = measurement("ph2", Parameter.PH, "8,24", [5], [3, 4], method="header")
    first, repeat = run([GOOD[0], header_copy]).measurements
    assert Rule.DUPLICATE_SAME_VALUE not in rules_of(first)
    assert Rule.DUPLICATE_SAME_VALUE in rules_of(repeat)
    assert (repeat.status, repeat.confidence) == (Status.PROPOSED, 1.0)


@pytest.mark.parametrize(
    ("seen", "rule", "status"),
    [
        ("8,24", Rule.REREAD_AGREES, Status.PROPOSED),
        ("8,42", Rule.REREAD_MISMATCH, Status.NEEDS_REVIEW),
        (None, None, Status.PROPOSED),
        ("~~", None, Status.PROPOSED),
    ],
)
def test_reread_of_the_value(seen: str | None, rule: Rule | None, status: Status) -> None:
    calls: list[tuple[int, object]] = []

    def reader(page: int, box: object) -> str | None:
        calls.append((page, box))
        return seen

    draft = ReportDraft(samples=(SampleDraft(sample_id="S1"),), measurements=(GOOD[0],))
    m = assemble(draft, INDEX, RUN, reader=reader).measurements[0]
    assert calls and calls[0][0] == 1
    rereads = {c.rule for c in m.checks} & {Rule.REREAD_AGREES, Rule.REREAD_MISMATCH}
    assert rereads == ({rule} if rule else set())
    assert m.status is status


def test_ambiguous_date_takes_the_order_of_an_unambiguous_one() -> None:
    result = run(
        GOOD,
        report_date=MetadataDraft(raw="06/11/2014", normalized="2014-11-06"),
        samples=[
            SampleDraft(
                sample_id="S1", sampling_date=MetadataDraft(raw="05/28/2014", normalized=None)
            )
        ],
    )
    assert result.report_date is not None and str(result.report_date.value) == "2014-06-11"
    assert result.samples[0].sampling_date is not None
    assert str(result.samples[0].sampling_date.value) == "2014-05-28"


def test_ambiguous_date_on_a_us_report_is_month_first() -> None:
    page = build_page(1, row(0.1, (0.1, "University Park, PA 16802")), 595, 842, "pdf_text")
    draft = ReportDraft(
        samples=(SampleDraft(sample_id="S1"),),
        report_date=MetadataDraft(raw="06/11/2014", normalized="2014-11-06"),
    )
    result = assemble(draft, INDEX.model_copy(update={"pages": (page,)}), RUN)
    assert result.report_date is not None and str(result.report_date.value) == "2014-06-11"
    assert any("mdy" in w for w in result.warnings)


def test_ambiguous_date_without_evidence_keeps_the_model_reading() -> None:
    result = run(GOOD, report_date=MetadataDraft(raw="10/02/2022", normalized="2022-02-10"))
    assert result.report_date is not None and str(result.report_date.value) == "2022-02-10"


def test_a_dash_cell_is_not_a_measurement() -> None:
    result = run([*GOOD, measurement("b", Parameter.B_AVAILABLE, "-", [], [], "ppm")])
    assert [m.parameter for m in result.measurements] == [m.parameter for m in GOOD]
    assert any("no result left out" in w for w in result.warnings)


def test_unit_box_comes_from_the_value_line() -> None:
    result = run(GOOD)
    by_parameter = {m.parameter: m for m in result.measurements}
    k = by_parameter[Parameter.K_EXCHANGEABLE]
    assert k.unit_evidence is not None and k.unit_evidence.word_ids == ("p1_w16",)
    assert by_parameter[Parameter.PH].unit_evidence is None


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
def test_tesseract_rereads_a_value_from_a_pdf() -> None:
    from soil_report_extraction.ingest import ingest_bytes
    from soil_report_extraction.ingest.crop import PageRenderer
    from soil_report_extraction.validate.reread import tesseract_reader
    from tests.test_ingest import TABLE, make_pdf

    data = make_pdf(TABLE)
    word = next(w for w in ingest_bytes(data).index.pages[0].words if w.text == "8,24")
    with PageRenderer(data) as renderer:
        reader = tesseract_reader(renderer)
        assert reader is not None
        assert reader(1, word.bbox) == "8,24"
